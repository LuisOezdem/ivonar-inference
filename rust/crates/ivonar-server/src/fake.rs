use crate::backend::{Backend, GenerationResult, ModelInfo, RunEvent, RunResult};
use crate::tooling::{self, ToolCall, Toolbox};
use anyhow::{bail, Result};
use ivonar_engine::{ChatMessage, Settings, StreamEvent};
use ivonar_model::tokenizer::{format_chat, Message};
use std::sync::Mutex;
use std::time::Duration;

pub const ANSWER: &str = "Paris is the capital of France and it is lovely in spring.";

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub prompt: String,
    pub settings: Settings,
}

pub enum Script {
    Words,
    Answers(Vec<String>),
}

pub struct FakeEngine {
    pub info: ModelInfo,
    pub defaults: Mutex<Settings>,
    pub calls: Mutex<Vec<Call>>,
    pub script: Mutex<Script>,
    pub pace: Mutex<Option<(usize, Duration)>>,
    pub unread: Mutex<Vec<usize>>,
}

pub fn words(text: &str) -> usize {
    text.split_whitespace().count()
}

fn last_user_index(messages: &[ChatMessage]) -> usize {
    messages.iter().rposition(|m| m.role == "user").unwrap_or(0)
}

fn render(messages: &[ChatMessage], tools: &[String], prefix: &str) -> Result<String> {
    let rendered: Vec<Message> = messages.iter().map(|m| Message { role: m.role.clone(), content: m.content.clone() }).collect();
    format_chat(&rendered, tools, prefix)
}

pub fn fit_words(messages: &[ChatMessage], settings: &Settings, tools: &[String], prefix: &str, context: usize) -> Result<(Vec<ChatMessage>, String, usize, usize)> {
    let mut kept = messages.to_vec();
    let mut dropped = 0;
    loop {
        let prompt = render(&kept, tools, prefix)?;
        let prompt_tokens = words(&prompt);
        if prompt_tokens + settings.max_tokens <= context {
            return Ok((kept, prompt, prompt_tokens, dropped));
        }
        let newest = last_user_index(&kept);
        let droppable: Vec<usize> = (0..newest).filter(|i| kept[*i].role != "system").collect();
        if droppable.is_empty() {
            bail!(
                "the last message alone needs {prompt_tokens} tokens, which leaves no room for {} answer tokens in a {context}-token context",
                settings.max_tokens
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

impl FakeEngine {
    pub fn new(model_id: &str, context_tokens: usize, defaults: Settings, script: Script) -> Self {
        let info = ModelInfo {
            model_id: model_id.to_string(),
            context_tokens,
            device: "cpu".into(),
            backend: "fake".into(),
            cache_mode: "full".into(),
            stage: "sft".into(),
            step: 1,
            ..Default::default()
        };
        Self { info, defaults: Mutex::new(defaults), calls: Mutex::new(Vec::new()), script: Mutex::new(script), pace: Mutex::new(None), unread: Mutex::new(Vec::new()) }
    }

    pub fn with_lineup(mut self, lineup: &str) -> Self {
        self.info.lineup = Some(lineup.to_string());
        self
    }

    pub fn prompts(&self) -> Vec<String> {
        self.calls.lock().unwrap().iter().map(|call| call.prompt.clone()).collect()
    }

    pub fn last(&self) -> Call {
        self.calls.lock().unwrap().last().cloned().expect("the engine was never called")
    }

    pub fn set_answers(&self, answers: &[&str]) {
        *self.script.lock().unwrap() = Script::Answers(answers.iter().map(|a| a.to_string()).collect());
    }

    pub fn set_pace(&self, pace: Option<(usize, Duration)>) {
        *self.pace.lock().unwrap() = pace;
    }

    pub fn unread(&self) -> Vec<usize> {
        self.unread.lock().unwrap().clone()
    }

    fn read(&self, total: usize, on_event: &mut dyn FnMut(StreamEvent) -> bool) -> bool {
        let Some((step, pause)) = *self.pace.lock().unwrap() else {
            return true;
        };
        let mut done = 0;
        while done < total && on_event(StreamEvent::Reading { done, total }) {
            std::thread::sleep(pause);
            done += step;
        }
        self.unread.lock().unwrap().push(total.saturating_sub(done));
        done >= total
    }

    fn pieces(&self, settings: &Settings) -> Vec<String> {
        let mut script = self.script.lock().unwrap();
        match &mut *script {
            Script::Words => ANSWER
                .split(' ')
                .take(settings.max_tokens)
                .enumerate()
                .map(|(index, word)| if index == 0 { word.to_string() } else { format!(" {word}") })
                .collect(),
            Script::Answers(answers) => {
                let text = if answers.is_empty() { "Nothing more.".to_string() } else { answers.remove(0) };
                let chars: Vec<char> = text.chars().collect();
                chars.chunks(5).map(|chunk| chunk.iter().collect()).collect()
            }
        }
    }

    fn generate(&self, messages: &[ChatMessage], settings: &Settings, tools: &[String], prefix: &str, cut_calls: bool, on_event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerationResult> {
        let active = settings.validated(self.info.context_tokens)?;
        let (_, prompt, prompt_tokens, dropped) = fit_words(messages, &active, tools, prefix, self.info.context_tokens)?;
        self.calls.lock().unwrap().push(Call { prompt, settings: active.clone() });
        let mut text = String::new();
        let mut stop_hit = None;
        let pieces = if self.read(prompt_tokens, on_event) { self.pieces(&active) } else { Vec::new() };
        for piece in pieces {
            let mut piece = piece;
            if cut_calls {
                let joined = format!("{text}{piece}");
                if let Some(index) = joined.find("</tool_call>") {
                    let end = index + "</tool_call>".len();
                    piece = joined[text.len().min(end)..end].to_string();
                    stop_hit = Some("</tool_call>".to_string());
                }
            }
            if !piece.is_empty() {
                text.push_str(&piece);
                if !on_event(StreamEvent::Text(&piece)) {
                    break;
                }
            }
            if stop_hit.is_some() {
                break;
            }
        }
        let completion_tokens = words(&text);
        let finish_reason = if stop_hit.is_none() && completion_tokens >= active.max_tokens { "length" } else { "stop" };
        Ok(GenerationResult {
            prompt_tokens,
            completion_tokens,
            finish_reason: finish_reason.into(),
            seconds: 0.5,
            text,
            dropped_messages: dropped,
            first_token_seconds: 0.1,
            stop_hit,
        })
    }
}

impl Backend for FakeEngine {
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
        fit_words(messages, settings, &lines, &prefix, self.info.context_tokens).map(|_| ())
    }

    fn stream(&self, messages: &[ChatMessage], settings: &Settings, _forbid_tool_calls: bool, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<GenerationResult> {
        self.generate(messages, settings, &[], "", false, &mut |event| match event {
            StreamEvent::Text(delta) => on_delta(delta),
            StreamEvent::Reading { .. } => on_delta(""),
        })
    }

    fn run(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>, on_event: &mut dyn FnMut(RunEvent) -> bool) -> Result<RunResult> {
        let Some(toolbox) = toolbox.filter(|t| tooling::active(t)) else {
            let result = self.generate(messages, settings, &[], "", false, &mut |event| on_event(event.into()))?;
            return Ok(RunResult { result, tool_calls: Vec::new(), final_answer: None, turns: Vec::new(), rounds: 1 });
        };
        let mut conversation = messages.to_vec();
        let lines = tooling::lines(toolbox);
        let mut prefix = tooling::prefix(toolbox);
        let mut total = RunResult { result: GenerationResult { finish_reason: "stop".into(), ..Default::default() }, tool_calls: Vec::new(), final_answer: None, turns: Vec::new(), rounds: 0 };
        let rounds = tooling::max_rounds_of(toolbox);
        for round in 0..=rounds {
            let last = round == rounds;
            let mut text = prefix.clone();
            if !prefix.is_empty() && !on_event(RunEvent::Delta(prefix.clone())) {
                break;
            }
            let mut open = true;
            let part = self.generate(&conversation, settings, &lines, &prefix, !last, &mut |event| {
                if let StreamEvent::Text(delta) = event {
                    text.push_str(delta);
                }
                open = on_event(event.into());
                open
            })?;
            prefix.clear();
            total.result.prompt_tokens += part.prompt_tokens;
            total.result.completion_tokens += part.completion_tokens;
            total.result.seconds += part.seconds;
            if round == 0 {
                total.result.first_token_seconds = part.first_token_seconds;
                total.result.dropped_messages = part.dropped_messages;
            }
            total.rounds = round + 1;
            if part.stop_hit.is_none() || !open {
                total.result.text = text.clone();
                total.result.finish_reason = part.finish_reason.clone();
                if !text.trim().is_empty() {
                    total.turns.push(ChatMessage { role: "assistant".into(), content: text.clone() });
                }
                break;
            }
            let mut calls: Vec<ToolCall> = tooling::parse_tool_calls(&text).into_iter().map(|call| tooling::prepare(toolbox, call)).collect();
            if calls.is_empty() {
                calls.push(tooling::broken_call("the tool call has no opening <tool_call> tag"));
            }
            conversation.push(ChatMessage { role: "assistant".into(), content: text.clone() });
            total.turns.push(ChatMessage { role: "assistant".into(), content: text.clone() });
            total.result.text = text.clone();
            let client: Vec<ToolCall> = calls.iter().filter(|c| c.error.is_none() && tooling::is_client(toolbox, &c.name)).cloned().collect();
            if !client.is_empty() {
                total.tool_calls = client.clone();
                total.result.finish_reason = "tool_calls".into();
                on_event(RunEvent::ToolCalls { calls: client, text: text.clone(), pending: true });
                break;
            }
            on_event(RunEvent::ToolCalls { calls: calls.clone(), text: text.clone(), pending: false });
            if let Some(call) = calls.iter().find(|c| c.error.is_none() && tooling::is_final(toolbox, &c.name)) {
                total.final_answer = Some(tooling::final_answer_text(call));
                total.result.finish_reason = "stop".into();
                break;
            }
            for call in calls {
                let content = tooling::execute(toolbox, &call);
                conversation.push(ChatMessage { role: "tool".into(), content: content.clone() });
                total.turns.push(ChatMessage { role: "tool".into(), content: content.clone() });
                on_event(RunEvent::ToolResult { call, content });
            }
        }
        Ok(total)
    }

    fn benchmark(&self, prompt: &str, tokens: usize, _system: Option<&str>) -> Result<Vec<String>> {
        Ok(vec![format!("prompt: {} tokens", words(prompt)), format!("decode: {tokens} steps")])
    }
}
