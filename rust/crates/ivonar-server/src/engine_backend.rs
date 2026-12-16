use crate::backend::{tokens_per_second, Backend, GenerationResult, ModelInfo, RunEvent, RunResult};
use crate::registry::{LoadOptions, Loader};
use crate::settings::model_defaults;
use crate::tooling::{self, Toolbox};
use anyhow::{bail, Result};
use ivonar_engine::clock::Now;
use ivonar_engine::{load_engine, ChatMessage, Engine, Settings, StreamEvent};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct EngineBackend {
    engine: Engine,
    info: ModelInfo,
    defaults: Mutex<Settings>,
    gate: Mutex<()>,
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

impl EngineBackend {
    pub fn new(engine: Engine, options: &LoadOptions) -> Self {
        let described = engine.describe();
        let lineup = if described.lineup.is_empty() { None } else { Some(described.lineup.clone()) };
        let info = ModelInfo {
            model_id: options.model_id.clone(),
            context_tokens: described.context_tokens,
            device: described.device.clone(),
            backend: described.backend.clone(),
            graph: described.graph,
            speculative: described.draft && options.speculative,
            cache_mode: described.cache_mode.clone(),
            lineup: lineup.clone(),
            stage: described.stage.clone(),
            step: described.step,
            notes: Vec::new(),
            cache_note: None,
        };
        let defaults = model_defaults(lineup.as_deref(), Some(&options.defaults), Some(&options.chosen));
        Self { engine, info, defaults: Mutex::new(defaults), gate: Mutex::new(()) }
    }
}

pub fn loader() -> Arc<Loader> {
    Arc::new(|path: &Path, options: &LoadOptions| {
        if !path.is_file() {
            bail!("model file does not exist: {}", path.display());
        }
        let mut engine = load_engine(path, options.tokenizer.as_deref(), &options.device, &options.cache_mode)?;
        engine.speculative = options.speculative;
        Ok(Arc::new(EngineBackend::new(engine, options)) as Arc<dyn Backend>)
    })
}

impl Backend for EngineBackend {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn defaults(&self) -> Settings {
        self.defaults.lock().unwrap().clone()
    }

    fn set_defaults(&self, settings: Settings) {
        *self.defaults.lock().unwrap() = settings;
    }

    fn fit(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>) -> Result<()> {
        let (lines, prefix) = match toolbox {
            Some(toolbox) => (tooling::lines(toolbox), tooling::prefix(toolbox)),
            None => (Vec::new(), String::new()),
        };
        self.engine.fit_messages(messages, settings, &lines, &prefix, &Now::read().moment()).map(|_| ())
    }

    fn stream(&self, messages: &[ChatMessage], settings: &Settings, forbid_tool_calls: bool, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<GenerationResult> {
        let _guard = self.gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.engine.stream(messages, settings, &[], "", false, forbid_tool_calls, &mut |event| match event {
            StreamEvent::Text(delta) => on_delta(delta),
            StreamEvent::Reading { .. } => on_delta(""),
        })
    }

    fn run(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>, on_event: &mut dyn FnMut(RunEvent) -> bool) -> Result<RunResult> {
        let _guard = self.gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.engine.run(messages, settings, toolbox, on_event)
    }

    fn aside(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>) -> Result<String> {
        let _guard = self.gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        self.engine.aside(messages, settings, toolbox)
    }

    fn benchmark(&self, prompt: &str, tokens: usize, system: Option<&str>) -> Result<Vec<String>> {
        let _guard = self.gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut messages = Vec::new();
        if let Some(system) = system {
            messages.push(ChatMessage { role: "system".into(), content: system.to_string() });
        }
        messages.push(ChatMessage { role: "user".into(), content: prompt.to_string() });
        let settings = Settings { max_tokens: tokens, ..Settings::default() }.validated(self.engine.context_tokens)?;
        let (_, text, prompt_tokens, _) = self.engine.fit_messages(&messages, &settings, &[], "", &Now::read().moment())?;
        let ids = self.engine.tokenizer.encode(&text)?;
        let budget = self.engine.context_tokens as i64 - ids.len() as i64 - 2;
        if budget < 4 {
            bail!("the prompt leaves no room to benchmark decoding");
        }
        let budget = budget as usize;
        let warmup = (budget / 4).min(8);
        let steps = tokens.min(budget - warmup).max(1);
        let model = &self.engine.model;
        let mut warm = model.session()?;
        model.forward(&mut warm, &ids, false)?;
        drop(warm);
        let mut session = model.session()?;
        let started = Instant::now();
        let prefill = model.forward(&mut session, &ids, false)?;
        let prefill_seconds = started.elapsed().as_secs_f64();
        let mut speculative_steps = 0usize;
        let started_steps;
        match (model, &mut session) {
            (ivonar_engine::backend::Model::Cuda(cuda), ivonar_engine::backend::Session::Cuda(gpu)) => {
                cuda.configure_sampling(gpu, settings.temperature, settings.top_k, settings.repetition_penalty, &[])?;
                cuda.sample(gpu)?;
                let burst = |gpu: &mut ivonar_cuda::CudaSession, count: usize| -> Result<Vec<u32>> {
                    if self.engine.speculative {
                        cuda.advance_many(gpu, count, &[])
                    } else {
                        cuda.advance_many_single(gpu, count, &[])
                    }
                };
                burst(gpu, warmup.max(1))?;
                let before = gpu.speculation_stats().map(|(steps, _)| steps).unwrap_or(0);
                started_steps = Instant::now();
                let mut done = 0usize;
                while done < steps {
                    done += burst(gpu, (steps - done).min(16))?.len();
                }
                speculative_steps = gpu.speculation_stats().map(|(steps, _)| steps).unwrap_or(0).saturating_sub(before);
            }
            _ => {
                let mut logits = prefill.logits.last().cloned().unwrap_or_default();
                for _ in 0..warmup {
                    let next = argmax(&logits);
                    logits = model.forward(&mut session, &[next], false)?.logits.pop().unwrap_or_default();
                }
                started_steps = Instant::now();
                for _ in 0..steps {
                    let next = argmax(&logits);
                    logits = model.forward(&mut session, &[next], false)?.logits.pop().unwrap_or_default();
                }
            }
        }
        let started = started_steps;
        let step_seconds = started.elapsed().as_secs_f64();
        drop(session);
        self.engine.complete(&messages, &settings)?;
        self.engine.forget();
        let result = self.engine.complete(&messages, &settings)?;
        let threads = ivonar_cpu::pool::pool().threads();
        let mut lines = vec![
            format!("prompt: {prompt_tokens} tokens, prefill {:.1} ms", prefill_seconds * 1000.0),
            format!(
                "decode: {steps} steps, {:.3} ms per token, {:.0} tokens per second",
                step_seconds / steps as f64 * 1000.0,
                if step_seconds > 0.0 { steps as f64 / step_seconds } else { 0.0 }
            ),
            format!(
                "end to end: {} tokens in {:.2} s, {:.0} tokens per second, first token after {:.0} ms",
                result.completion_tokens,
                result.seconds,
                tokens_per_second(&result),
                result.first_token_seconds * 1000.0
            ),
            format!("device: {}, {threads} threads", self.info.device),
        ];
        if speculative_steps > 0 {
            lines.push(format!(
                "speculation: {speculative_steps} steps, {:.2} tokens per step",
                steps as f64 / speculative_steps as f64
            ));
        }
        Ok(lines)
    }
}
