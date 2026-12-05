use crate::clock::{fill_date, Moment};
use crate::generate::{Rng, StopCut, ToolCut};
use crate::stream::{stream_text, StreamOptions};
use anyhow::{bail, Result};
use crate::backend::Model;
use ivonar_cuda::CudaModel;
use ivonar_model::tokenizer::{format_chat, Message, Tokenizer};
use std::time::Instant;

pub const ANSWER_STOP_TOKENS: [&str; 6] = ["<|im_end|>", "<|im_start|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool_call|>"];

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub stop: Vec<String>,
    pub no_repeat_ngram_size: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { max_tokens: 512, temperature: 0.5, top_k: 40, repetition_penalty: 1.15, stop: Vec::new(), no_repeat_ngram_size: 0 }
    }
}

impl Settings {
    pub fn mini() -> Self {
        Self { max_tokens: 1024, temperature: 0.7, top_k: 1, repetition_penalty: 1.1, ..Self::default() }
    }

    pub fn validated(&self, context_tokens: usize) -> Result<Self> {
        if self.max_tokens == 0 {
            bail!("max_tokens must be positive");
        }
        if self.temperature <= 0.0 {
            bail!("temperature must be positive");
        }
        if self.repetition_penalty <= 0.0 {
            bail!("repetition_penalty must be positive");
        }
        if self.stop.iter().any(|item| item.is_empty()) {
            bail!("stop strings cannot be empty");
        }
        if self.no_repeat_ngram_size > 64 {
            bail!("no_repeat_ngram_size must lie between 0 (off) and 64");
        }
        let mut checked = self.clone();
        let ceiling = context_tokens.saturating_sub(1).max(1);
        if checked.max_tokens > ceiling {
            checked.max_tokens = ceiling;
        }
        Ok(checked)
    }
}

#[derive(Clone, Debug, Default)]
pub struct GenerationResult {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub seconds: f64,
    pub text: String,
    pub dropped_messages: usize,
    pub first_token_seconds: f64,
    pub stop_hit: Option<String>,
}

#[derive(Clone, Debug)]
pub struct EngineInfo {
    pub model_id: String,
    pub path: std::path::PathBuf,
    pub context_tokens: usize,
    pub device: String,
    pub backend: String,
    pub stage: String,
    pub step: i64,
    pub draft: bool,
    pub lineup: String,
    pub cache_mode: String,
    pub graph: bool,
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct Engine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub context_tokens: usize,
    pub defaults: Settings,
    pub seed: Option<u64>,
    pub speculative: bool,
    pub gpu_session: std::sync::Mutex<Option<ivonar_cuda::CudaSession>>,
    pub prompt_cache: std::sync::Mutex<Option<crate::stream::PromptCache>>,
    pub base_cache: std::sync::Mutex<Option<crate::stream::PromptCache>>,
    pub clock_anchor: std::sync::Mutex<Option<i64>>,
    pub path: std::path::PathBuf,
    pub stage: String,
    pub step: i64,
    pub lineup: String,
}

fn last_user_index(messages: &[ChatMessage]) -> usize {
    messages.iter().enumerate().filter(|(_, m)| m.role == "user").map(|(i, _)| i).max().unwrap_or(0)
}

impl Engine {
    pub fn new(model: Model, tokenizer: Tokenizer, defaults: Settings) -> Self {
        let context_tokens = model.config().seq_len;
        Self { model, tokenizer, context_tokens, defaults, seed: None, speculative: true, gpu_session: std::sync::Mutex::new(None), prompt_cache: std::sync::Mutex::new(None), base_cache: std::sync::Mutex::new(None), clock_anchor: std::sync::Mutex::new(None), path: std::path::PathBuf::new(), stage: String::new(), step: 0, lineup: String::new() }
    }

    pub fn describe(&self) -> EngineInfo {
        let id = self.path.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "ivonar".into());
        EngineInfo {
            model_id: id,
            path: self.path.clone(),
            context_tokens: self.context_tokens,
            device: self.model.device().to_string(),
            backend: self.model.backend(),
            stage: self.stage.clone(),
            step: self.step,
            draft: self.model.config().draft_depth > 0,
            lineup: self.lineup.clone(),
            cache_mode: self.model.cache_mode(),
            graph: self.model.graph(),
        }
    }

    pub fn prompt_moment(&self) -> Moment {
        let seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut anchor = self.clock_anchor.lock().unwrap_or_else(|p| p.into_inner());
        let keep = anchor.filter(|start| seconds - start < 3600 && start.div_euclid(86_400) == seconds.div_euclid(86_400));
        let chosen = keep.unwrap_or(seconds);
        *anchor = Some(chosen);
        Moment::from_unix(chosen)
    }

    fn base_tokens(&self, prompt: &str) -> usize {
        const HEAD: &str = "<|im_start|><|system|>";
        const END: &str = "<|im_end|>";
        if !prompt.starts_with(HEAD) {
            return 0;
        }
        match prompt.find(END) {
            Some(index) => self.count_tokens(&prompt[..index + END.len()]),
            None => 0,
        }
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            0
        } else {
            self.tokenizer.encode(text).map(|ids| ids.len()).unwrap_or(0)
        }
    }

    pub fn fit_messages(
        &self,
        messages: &[ChatMessage],
        settings: &Settings,
        tools: &[String],
        prefix: &str,
        now: &Moment,
    ) -> Result<(Vec<ChatMessage>, String, usize, usize)> {
        let mut kept: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                content: if m.role == "system" { fill_date(&m.content, now) } else { m.content.clone() },
            })
            .collect();
        let mut dropped = 0;
        loop {
            let rendered: Vec<Message> = kept.iter().map(|m| Message { role: m.role.clone(), content: m.content.clone() }).collect();
            let prompt = format_chat(&rendered, tools, prefix)?;
            let prompt_tokens = self.count_tokens(&prompt);
            if prompt_tokens + settings.max_tokens <= self.context_tokens {
                return Ok((kept, prompt, prompt_tokens, dropped));
            }
            let newest = last_user_index(&kept);
            let droppable: Vec<usize> = (0..newest).filter(|i| kept[*i].role != "system").collect();
            if droppable.is_empty() {
                if prompt_tokens < self.context_tokens {
                    return Ok((kept, prompt, prompt_tokens, dropped));
                }
                bail!(
                    "the last message alone needs {prompt_tokens} tokens, which leaves no room for {} answer tokens in a {}-token context",
                    settings.max_tokens,
                    self.context_tokens
                );
            }
            let first = droppable[0];
            kept.remove(first);
            dropped += 1;
            while first < last_user_index(&kept) && (kept[first].role == "assistant" || kept[first].role == "tool") {
                kept.remove(first);
                dropped += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stream(
        &self,
        messages: &[ChatMessage],
        settings: &Settings,
        tools: &[String],
        prefix: &str,
        tool_calls: bool,
        forbid_tool_calls: bool,
        on_delta: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerationResult> {
        let active = settings.validated(self.context_tokens)?;
        let now = self.prompt_moment();
        let (kept, prompt, prompt_tokens, dropped) = self.fit_messages(messages, &active, tools, prefix, &now)?;
        let stop_ids: Vec<u32> = ANSWER_STOP_TOKENS.iter().filter_map(|t| self.tokenizer.special_id(t)).collect();
        let earlier = &kept[..last_user_index(&kept)];
        let previous = earlier.iter().rev().find(|m| m.role == "assistant").map(|m| m.content.clone()).unwrap_or_default();
        let penalized: String = previous.chars().take(2000).collect();
        let mut result = GenerationResult { prompt_tokens, dropped_messages: dropped, finish_reason: "stop".into(), ..Default::default() };
        let started = Instant::now();
        let mut pieces: Vec<String> = Vec::new();
        let mut tool_cut = ToolCut::default();
        let mut stop_cut = StopCut::new(&active.stop);
        let mut stopped = false;
        let mut emit = |piece: &str, pieces: &mut Vec<String>, result: &mut GenerationResult| -> bool {
            if pieces.is_empty() {
                result.first_token_seconds = started.elapsed().as_secs_f64();
            }
            pieces.push(piece.to_string());
            on_delta(piece)
        };
        let options = StreamOptions {
            prompt: &prompt,
            max_new_tokens: active.max_tokens,
            temperature: active.temperature,
            top_k: active.top_k,
            repetition_penalty: active.repetition_penalty,
            stop_ids: &stop_ids,
            penalized_text: &penalized,
            no_repeat_ngram_size: active.no_repeat_ngram_size,
            tool_calls,
            answer_prefix: prefix,
            forbid_tool_calls,
        };
        let rng = self.seed.map(Rng::seeded).unwrap_or_else(Rng::from_time);
        let base_tokens = self.base_tokens(&prompt);
        let mut route = |delta: &str, pieces: &mut Vec<String>, result: &mut GenerationResult| -> bool {
            let mut first_stage = Vec::new();
            let mut halt = false;
            if tool_calls {
                halt = tool_cut.push(delta, &mut first_stage);
            } else {
                first_stage.push(delta.to_string());
            }
            for item in first_stage {
                let mut second = Vec::new();
                let stop_now = stop_cut.push(&item, &mut second);
                for out in second {
                    if !emit(&out, pieces, result) {
                        return false;
                    }
                }
                if stop_now {
                    return false;
                }
            }
            !halt
        };
        stream_text(&self.model, &self.tokenizer, &options, rng, self.seed, self.speculative, &self.gpu_session, &self.prompt_cache, Some((&self.base_cache, base_tokens)), &mut |delta| {
            let keep = route(delta, &mut pieces, &mut result);
            if !keep {
                stopped = true;
            }
            keep
        })?;
        if !stopped {
            let mut tail = Vec::new();
            if tool_calls {
                tool_cut.finish(&mut tail);
            }
            for item in tail {
                let mut second = Vec::new();
                if stop_cut.push(&item, &mut second) {
                    for out in second {
                        emit(&out, &mut pieces, &mut result);
                    }
                    stopped = true;
                    break;
                }
                for out in second {
                    emit(&out, &mut pieces, &mut result);
                }
            }
            if !stopped {
                let mut rest = Vec::new();
                stop_cut.finish(&mut rest);
                for out in rest {
                    emit(&out, &mut pieces, &mut result);
                }
            }
        }
        result.seconds = started.elapsed().as_secs_f64();
        result.text = pieces.concat();
        result.completion_tokens = self.count_tokens(&result.text);
        result.stop_hit = if tool_cut.hit { Some(crate::generate::TOOL_CLOSE.to_string()) } else { stop_cut.hit.clone() };
        if result.stop_hit.is_none() && result.completion_tokens >= active.max_tokens {
            result.finish_reason = "length".into();
        }
        Ok(result)
    }

    pub fn complete(&self, messages: &[ChatMessage], settings: &Settings) -> Result<GenerationResult> {
        self.stream(messages, settings, &[], "", false, true, &mut |_| true)
    }
}

pub fn load_engine(model: &std::path::Path, tokenizer: Option<&std::path::Path>, device: &str, cache_mode: &str) -> Result<Engine> {
    let tokenizer_path = tokenizer
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| model.parent().map(|p| p.join("tokenizer.json")).unwrap_or_else(|| "tokenizer.json".into()));
    let mut loaded = ivonar_model::load(model, &tokenizer_path)?;
    let lineup = loaded.lineup.clone();
    let mode = if cache_mode.is_empty() { "latent8" } else { cache_mode };
    let wants_gpu = match device {
        "cpu" => false,
        "cuda" | "gpu" => true,
        "auto" => ivonar_cuda::available() && ivonar_cuda::kernel_variants() > 0,
        other => bail!("unknown device {other}; use auto, cpu or cuda"),
    };
    let backend = if wants_gpu {
        match CudaModel::load(loaded.weights, 0, mode) {
            Ok(model) => Model::Cuda(model),
            Err(error) => {
                if device != "auto" {
                    return Err(error);
                }
                eprintln!("[WARN] the GPU could not be used ({error:#}); running on the CPU");
                loaded = ivonar_model::load(model, &tokenizer_path)?;
                Model::Cpu(ivonar_cpu::CpuModel::new(loaded.weights))
            }
        }
    } else {
        Model::Cpu(ivonar_cpu::CpuModel::new(loaded.weights))
    };
    let defaults = if lineup == "mini" { Settings::mini() } else { Settings::default() };
    let mut engine = Engine::new(backend, loaded.tokenizer, defaults);
    engine.path = model.to_path_buf();
    engine.stage = loaded.stage;
    engine.step = loaded.step;
    engine.lineup = lineup;
    Ok(engine)
}
