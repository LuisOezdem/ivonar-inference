use crate::clock::{fill_date, Moment};
use crate::documents::question;
use crate::engine::{ChatMessage, Engine, GenerationResult, Settings};
use crate::generate::{TOOL_CLOSE, TOOL_OPEN};
use crate::repair::{completed, corrected};
use crate::stream::StreamEvent;
use crate::tools::{error_result, final_answer_text, has_open_call, is_failed_result, parse_tool_calls, tool_call_text, Json, ToolCall, Toolbox, DATETIME_TOOL};
use anyhow::Result;
use std::collections::HashMap;

pub const REPEATED_FAILURES: usize = 2;
pub const EMPTY_ANSWER: &str = "I could not complete the answer with the tools available.";

pub enum RunEvent {
    Reading { done: usize, total: usize },
    Delta(String),
    ToolCalls { calls: Vec<ToolCall>, text: String, pending: bool },
    ToolResult { call: ToolCall, content: String },
}

impl From<StreamEvent<'_>> for RunEvent {
    fn from(event: StreamEvent) -> Self {
        match event {
            StreamEvent::Reading { done, total } => RunEvent::Reading { done, total },
            StreamEvent::Text(delta) => RunEvent::Delta(delta.to_string()),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RunResult {
    pub result: GenerationResult,
    pub tool_calls: Vec<ToolCall>,
    pub final_answer: Option<String>,
    pub turns: Vec<ChatMessage>,
    pub rounds: usize,
}

fn repeated_call_error(count: usize) -> String {
    format!(
        "this exact call already failed {count} times and does not run again; do not call any tool now, answer the user with what you already know"
    )
}

fn repeated_call_note(name: &str) -> String {
    format!(
        "You already called {name} with these arguments; here is the same result again. The tools are now closed: answer the user from the results above.\n"
    )
}

pub fn literal_reasoning(text: &str) -> String {
    text.replace("<|think|>", "<think>").replace("<|/think|>", "</think>")
}

fn canonical(value: &Json) -> String {
    fn walk(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::String(text) => serde_json::Value::String(text.split_whitespace().collect::<Vec<_>>().join(" ")),
            serde_json::Value::Array(items) => serde_json::Value::Array(items.iter().map(walk).collect()),
            serde_json::Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut sorted = serde_json::Map::new();
                for key in keys {
                    sorted.insert(key.clone(), walk(&map[key]));
                }
                serde_json::Value::Object(sorted)
            }
            other => other.clone(),
        }
    }
    serde_json::to_string(&walk(&value.to_serde())).unwrap_or_default()
}

fn call_key(call: &ToolCall) -> String {
    let shown = match (&call.error, &call.raw_arguments) {
        (Some(_), Some(raw)) => raw.clone(),
        _ => canonical(&Json::Object(call.arguments.clone())),
    };
    [call.name.as_str(), shown.as_str(), call.error.as_deref().unwrap_or("")].join("\n")
}

fn last_user_index(messages: &[ChatMessage]) -> usize {
    messages.iter().enumerate().filter(|(_, m)| m.role == "user").map(|(i, _)| i).max().unwrap_or(0)
}

fn rewritten(text: &str, calls: &[ToolCall]) -> String {
    let before = text.find(TOOL_OPEN).map_or("", |start| &text[..start]);
    let calls: Vec<String> = calls.iter().map(|call| tool_call_text(&call.name, &Json::Object(call.arguments.clone()))).collect();
    format!("{before}{}", calls.join("\n"))
}

impl Engine {
    fn shrink_tool_results(&self, conversation: &mut [ChatMessage], settings: &Settings, tools: &[String], now: &Moment) -> Result<()> {
        let checked = settings.validated(self.context_tokens)?;
        for _ in 0..8 {
            match self.fit_messages(conversation, &checked, tools, "", now) {
                Ok(_) => return Ok(()),
                Err(error) => {
                    let newest = last_user_index(conversation);
                    let mut changed = false;
                    for message in conversation[newest + 1..].iter_mut() {
                        if message.role == "tool" && message.content.chars().count() > 64 {
                            let half: String = message.content.chars().take(message.content.chars().count() / 2).collect();
                            message.content = format!("{}\n..._truncated_...", half.trim_end());
                            changed = true;
                        }
                    }
                    if !changed {
                        return Err(error);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn aside(&self, messages: &[ChatMessage], settings: &Settings, toolbox: Option<&Toolbox>) -> Result<String> {
        let kept = self.prompt_cache.lock().unwrap_or_else(|p| p.into_inner()).take();
        let run = self.run(messages, settings, toolbox, &mut |_| true);
        *self.prompt_cache.lock().unwrap_or_else(|p| p.into_inner()) = kept;
        Ok(run?.result.text)
    }

    pub fn run(
        &self,
        messages: &[ChatMessage],
        settings: &Settings,
        toolbox: Option<&Toolbox>,
        on_event: &mut dyn FnMut(RunEvent) -> bool,
    ) -> Result<RunResult> {
        let toolbox = match toolbox {
            Some(toolbox) if toolbox.active() => toolbox,
            _ => {
                let result = self.stream(messages, settings, &[], "", false, true, &mut |event| on_event(event.into()))?;
                return Ok(RunResult { result, rounds: 1, ..Default::default() });
            }
        };
        let now = self.prompt_moment();
        let mut conversation: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                content: if m.role == "system" { fill_date(&m.content, &now) } else { m.content.clone() },
            })
            .collect();
        let lines = toolbox.lines();
        let asked: Vec<String> = messages.iter().filter(|m| m.role == "user").map(|m| question(&m.content).to_string()).collect();
        let latest = asked.last().map(String::as_str).unwrap_or_default();
        let mut total = RunResult::default();
        total.result.finish_reason = "stop".into();
        let mut prefix = toolbox.prefix.clone();
        let mut failures: HashMap<String, usize> = HashMap::new();
        let mut successes: HashMap<String, String> = HashMap::new();
        let mut answer_now = false;
        let mut cancelled = false;
        for round_index in 0..=toolbox.max_rounds {
            let last = answer_now || round_index == toolbox.max_rounds;
            if round_index > 0 {
                self.shrink_tool_results(&mut conversation, settings, &lines, &now)?;
            }
            let mut round_settings = settings.clone();
            if last {
                round_settings.stop.push(TOOL_OPEN.to_string());
            }
            let mut pieces: Vec<String> = Vec::new();
            if !prefix.is_empty() {
                pieces.push(prefix.clone());
                if !on_event(RunEvent::Delta(prefix.clone())) {
                    cancelled = true;
                }
            }
            let part = if cancelled {
                GenerationResult { finish_reason: "stop".into(), ..Default::default() }
            } else {
                let mut collected: Vec<String> = Vec::new();
                let part = self.stream(&conversation, &round_settings, &lines, &prefix, !last, last, &mut |event| {
                    if let StreamEvent::Text(delta) = event {
                        collected.push(delta.to_string());
                    }
                    let keep = on_event(event.into());
                    if !keep {
                        cancelled = true;
                    }
                    keep
                })?;
                pieces.extend(collected);
                part
            };
            prefix.clear();
            if round_index == 0 {
                total.result.first_token_seconds = part.first_token_seconds;
                total.result.dropped_messages = part.dropped_messages;
            }
            total.result.prompt_tokens += part.prompt_tokens;
            total.result.completion_tokens += part.completion_tokens;
            total.result.seconds += part.seconds;
            total.rounds = round_index + 1;
            let mut text = pieces.concat();
            let mut called = part.stop_hit.as_deref() == Some(TOOL_CLOSE);
            if !called && !last && part.finish_reason != "length" && has_open_call(&text) && !cancelled {
                let unclosed = parse_tool_calls(&text, true);
                if unclosed.last().map(|c| c.error.is_none()).unwrap_or(false) {
                    let closing = format!("{}{}", if text.ends_with('\n') { "" } else { "\n" }, TOOL_CLOSE);
                    on_event(RunEvent::Delta(closing.clone()));
                    text.push_str(&closing);
                    called = true;
                }
            }
            if !called || cancelled {
                if last && text.trim().is_empty() && !cancelled {
                    on_event(RunEvent::Delta(EMPTY_ANSWER.to_string()));
                    text = EMPTY_ANSWER.to_string();
                }
                total.result.text = text.clone();
                total.result.finish_reason = part.finish_reason.clone();
                if !text.trim().is_empty() {
                    total.turns.push(ChatMessage { role: "assistant".into(), content: literal_reasoning(&text) });
                }
                break;
            }
            let mut turn = literal_reasoning(&text);
            let mut calls: Vec<ToolCall> = parse_tool_calls(&turn, false)
                .iter()
                .map(|call| match toolbox.prepare(call) {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        let mut failed = call.clone();
                        failed.error = Some(error);
                        failed
                    }
                })
                .collect();
            let mut changed = false;
            for call in calls.iter_mut().filter(|call| !toolbox.is_client(&call.name)) {
                if let Some(better) = corrected(call, &asked) {
                    *call = better;
                    changed = true;
                }
            }
            if changed && calls.iter().all(|call| !call.name.is_empty()) {
                turn = rewritten(&turn, &calls);
            }
            if calls.is_empty() {
                let mut missing = ToolCall::new("", Default::default());
                missing.error = Some("the tool call has no opening <tool_call> tag".to_string());
                calls.push(missing);
            }
            conversation.push(ChatMessage { role: "assistant".into(), content: turn.clone() });
            total.turns.push(ChatMessage { role: "assistant".into(), content: turn.clone() });
            total.result.text = text.clone();
            let client_calls: Vec<ToolCall> =
                calls.iter().filter(|c| c.error.is_none() && toolbox.is_client(&c.name)).cloned().collect();
            if !client_calls.is_empty() {
                total.tool_calls = client_calls.clone();
                total.result.finish_reason = "tool_calls".into();
                on_event(RunEvent::ToolCalls { calls: client_calls, text: turn, pending: true });
                break;
            }
            on_event(RunEvent::ToolCalls { calls: calls.clone(), text: turn, pending: false });
            if let Some(final_call) = calls.iter().find(|c| c.error.is_none() && toolbox.is_final(&c.name)) {
                total.final_answer = Some(final_answer_text(final_call));
                total.result.finish_reason = "stop".into();
                break;
            }
            let mut handled: HashMap<String, String> = HashMap::new();
            for call in &calls {
                let key = call_key(call);
                let mut succeeded = false;
                let content = if let Some(content) = handled.get(&key) {
                    content.clone()
                } else if failures.get(&key).copied().unwrap_or(0) >= REPEATED_FAILURES {
                    answer_now = true;
                    error_result(&repeated_call_error(failures[&key]))
                } else if let Some(previous) = successes.get(&key) {
                    answer_now = true;
                    format!("{}{}", repeated_call_note(&call.name), previous)
                } else {
                    let content = match toolbox.execute(call) {
                        Ok(content) if call.name == DATETIME_TOOL => completed(content, latest),
                        Ok(content) => content,
                        Err(error) => error_result(&error),
                    };
                    if call.error.is_some() || is_failed_result(&content) {
                        *failures.entry(key.clone()).or_insert(0) += 1;
                    } else {
                        succeeded = true;
                    }
                    content
                };
                handled.insert(key.clone(), content.clone());
                if succeeded {
                    successes.insert(key.clone(), content.clone());
                }
                conversation.push(ChatMessage { role: "tool".into(), content: content.clone() });
                total.turns.push(ChatMessage { role: "tool".into(), content: content.clone() });
                if !on_event(RunEvent::ToolResult { call: call.clone(), content }) {
                    cancelled = true;
                }
            }
            if cancelled {
                break;
            }
        }
        Ok(total)
    }
}
