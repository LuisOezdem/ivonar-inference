use anyhow::Result;
use ivonar_engine::tools::Toolbox;
use ivonar_engine::{ChatMessage, Settings};

pub use ivonar_engine::{GenerationResult, RunEvent, RunResult};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelInfo {
    pub model_id: String,
    pub context_tokens: usize,
    pub device: String,
    pub backend: String,
    pub graph: bool,
    pub speculative: bool,
    pub cache_mode: String,
    pub lineup: Option<String>,
    pub stage: String,
    pub step: i64,
    pub notes: Vec<String>,
    pub cache_note: Option<String>,
}

pub trait Backend: Send + Sync {
    fn info(&self) -> ModelInfo;
    fn defaults(&self) -> Settings;
    fn set_defaults(&self, settings: Settings);
    fn fit(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>) -> Result<()>;
    fn stream(&self, messages: &[ChatMessage], settings: &Settings, forbid_tool_calls: bool, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<GenerationResult>;
    fn run(
        &self,
        messages: &[ChatMessage],
        settings: &Settings,
        toolbox: Option<&Toolbox>,
        on_event: &mut dyn FnMut(RunEvent) -> bool,
    ) -> Result<RunResult>;
    fn aside(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>) -> Result<String> {
        self.run(messages, settings, toolbox, &mut |_| true).map(|run| run.result.text)
    }
    fn benchmark(&self, prompt: &str, tokens: usize, system: Option<&str>) -> Result<Vec<String>> {
        let _ = (prompt, tokens, system);
        anyhow::bail!("the engine has no decoder to benchmark")
    }
}

pub fn tokens_per_second(result: &GenerationResult) -> f64 {
    if result.seconds > 0.0 {
        result.completion_tokens as f64 / result.seconds
    } else {
        0.0
    }
}

pub fn decode_tokens_per_second(result: &GenerationResult) -> f64 {
    let remaining = result.seconds - result.first_token_seconds;
    if result.completion_tokens > 1 && remaining > 0.0 {
        (result.completion_tokens - 1) as f64 / remaining
    } else {
        tokens_per_second(result)
    }
}

pub fn literal_reasoning_delimiters(text: &str) -> String {
    text.replace("<|think|>", "<think>").replace("<|/think|>", "</think>")
}
