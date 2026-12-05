use crate::store::{random_hex, unix_now};
use crate::validate::{self, at, loc, Errors};
use crate::tooling::{definition_name, normalized_definition, openai, tool_call_text, ToolCall};
use ivonar_engine::{ChatMessage, GenerationResult, Settings};
use serde_json::{json, Map, Value};

pub const ROLES: [&str; 6] = ["system", "developer", "user", "assistant", "tool", "function"];

#[derive(Clone, Debug, PartialEq)]
pub struct RequestToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RequestMessage {
    pub role: String,
    pub content: Option<String>,
    pub tool_calls: Vec<RequestToolCall>,
}

impl RequestMessage {
    pub fn rendered(&self) -> ChatMessage {
        let mut content = self.content.clone().unwrap_or_default();
        let role = match self.role.as_str() {
            "developer" => "system",
            "function" => "tool",
            other => other,
        }
        .to_string();
        if role == "assistant" && !self.tool_calls.is_empty() {
            let blocks: Vec<String> = self.tool_calls.iter().map(|call| tool_call_text(&call.name, &call.arguments)).collect();
            let blocks = blocks.join("\n");
            content = if content.trim().is_empty() { blocks } else { format!("{}\n{blocks}", content.trim()) };
        }
        ChatMessage { role, content }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    Mode(String),
    Function(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Numbers {
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub repetition_penalty: Option<f64>,
    pub no_repeat_ngram_size: Option<i64>,
    pub stop: Option<Vec<String>>,
}

pub fn checked_settings(numbers: &Numbers, defaults: &Settings) -> Result<Settings, String> {
    let max_tokens = numbers.max_tokens.unwrap_or(defaults.max_tokens as i64);
    let temperature = numbers.temperature.unwrap_or(defaults.temperature as f64);
    let top_k = numbers.top_k.unwrap_or(defaults.top_k as i64);
    let repetition_penalty = numbers.repetition_penalty.unwrap_or(defaults.repetition_penalty as f64);
    let stop = match &numbers.stop {
        Some(items) if !items.is_empty() => items.clone(),
        _ => defaults.stop.clone(),
    };
    let ngram = numbers.no_repeat_ngram_size.unwrap_or(defaults.no_repeat_ngram_size as i64);
    if max_tokens <= 0 {
        return Err("max_tokens must be positive".into());
    }
    if temperature.is_nan() || temperature <= 0.0 {
        return Err("temperature must be positive".into());
    }
    if top_k < 0 {
        return Err("top_k cannot be negative".into());
    }
    if repetition_penalty.is_nan() || repetition_penalty <= 0.0 {
        return Err("repetition_penalty must be positive".into());
    }
    if stop.iter().any(|item| item.is_empty()) {
        return Err("stop strings cannot be empty".into());
    }
    if !(0..=64).contains(&ngram) {
        return Err("no_repeat_ngram_size must lie between 0 (off) and 64".into());
    }
    Ok(Settings {
        max_tokens: max_tokens as usize,
        temperature: temperature.max(1e-3) as f32,
        top_k: top_k as usize,
        repetition_penalty: repetition_penalty.max(0.1) as f32,
        stop,
        no_repeat_ngram_size: ngram as usize,
    })
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<RequestMessage>,
    pub numbers: Numbers,
    pub stream: bool,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<ToolChoice>,
    pub builtin_tools: Option<Vec<String>>,
}

fn content_text(value: &Value, place: validate::Loc, errors: &mut Errors) -> Option<Option<String>> {
    match value {
        Value::Null => Some(None),
        Value::String(text) => Some(Some(text.clone())),
        Value::Array(parts) => {
            let mut text = String::new();
            for (index, part) in parts.iter().enumerate() {
                let Some(map) = part.as_object() else {
                    errors.add("dict_type", at(&place, index as i64), "Input should be a valid dictionary", part);
                    return None;
                };
                if map.get("type").and_then(Value::as_str) != Some("text") {
                    errors.add("value_error", place.clone(), "Value error, only text content parts are supported", value);
                    return None;
                }
                match map.get("text") {
                    None => {}
                    Some(Value::String(piece)) => text.push_str(piece),
                    Some(other) => text.push_str(&crate::pyjson::dumps(other)),
                }
            }
            Some(Some(text))
        }
        other => {
            errors.add("string_type", place, "Input should be a valid string", other);
            None
        }
    }
}

fn tool_call_item(value: &Value, place: validate::Loc, errors: &mut Errors) -> Option<RequestToolCall> {
    let map = match value.as_object() {
        Some(map) => map,
        None => {
            errors.add("model_type", place, "Input should be a valid dictionary or instance of ToolCallItem", value);
            return None;
        }
    };
    validate::string(map, "id", at(&place, "id"), true, errors);
    if let Some(kind) = map.get("type") {
        if kind != "function" {
            errors.add("literal_error", at(&place, "type"), "Input should be 'function'", kind);
        }
    }
    let Some(function) = map.get("function") else {
        errors.add("missing", at(&place, "function"), "Field required", value);
        return None;
    };
    let Some(function) = function.as_object() else {
        errors.add("model_type", at(&place, "function"), "Input should be a valid dictionary or instance of ToolFunction", function);
        return None;
    };
    let name = match function.get("name") {
        Some(Value::String(name)) => name.clone(),
        Some(other) => {
            errors.add("string_type", at(&at(&place, "function"), "name"), "Input should be a valid string", other);
            return None;
        }
        None => {
            errors.add("missing", at(&at(&place, "function"), "name"), "Field required", &Value::Object(function.clone()));
            return None;
        }
    };
    let arguments = match function.get("arguments") {
        None => Value::from("{}"),
        Some(value @ (Value::String(_) | Value::Object(_))) => value.clone(),
        Some(other) => {
            errors.add("string_type", at(&at(&place, "function"), "arguments"), "Input should be a valid string", other);
            return None;
        }
    };
    Some(RequestToolCall { name, arguments })
}

fn message(value: &Value, place: validate::Loc, errors: &mut Errors) -> Option<RequestMessage> {
    let Some(map) = value.as_object() else {
        errors.add("model_type", place, "Input should be a valid dictionary or instance of ChatMessage", value);
        return None;
    };
    let before = errors.0.len();
    let role = match map.get("role") {
        Some(Value::String(role)) if ROLES.contains(&role.as_str()) => Some(role.clone()),
        Some(other) => {
            errors.add(
                "literal_error",
                at(&place, "role"),
                "Input should be 'system', 'developer', 'user', 'assistant', 'tool' or 'function'",
                other,
            );
            None
        }
        None => {
            errors.add("missing", at(&place, "role"), "Field required", value);
            None
        }
    };
    let content = match map.get("content") {
        None => Some(None),
        Some(value) => content_text(value, at(&place, "content"), errors),
    };
    let mut tool_calls = Vec::new();
    match map.get("tool_calls") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                if let Some(call) = tool_call_item(item, at(&at(&place, "tool_calls"), index as i64), errors) {
                    tool_calls.push(call);
                }
            }
        }
        Some(other) => errors.add("list_type", at(&place, "tool_calls"), "Input should be a valid list", other),
    }
    validate::string(map, "tool_call_id", at(&place, "tool_call_id"), true, errors);
    validate::string(map, "name", at(&place, "name"), true, errors);
    if errors.0.len() != before {
        return None;
    }
    let role = role?;
    let content = content?;
    if content.is_none() && !(role == "assistant" && !tool_calls.is_empty()) {
        errors.add("value_error", place, "Value error, a message needs content", value);
        return None;
    }
    Some(RequestMessage { role, content, tool_calls })
}

pub fn parse_completion(body: &Value) -> Result<CompletionRequest, Errors> {
    let mut errors = Errors::default();
    let Some(map) = validate::object(body, &mut errors) else {
        return Err(errors);
    };
    let mut request = CompletionRequest { model: validate::string(map, "model", loc(&["model"]), true, &mut errors), ..Default::default() };
    match map.get("messages") {
        None => errors.add("missing", loc(&["messages"]), "Field required", body),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                errors.add("too_short", loc(&["messages"]), "List should have at least 1 item after validation, not 0", &Value::Array(Vec::new()));
            }
            for (index, item) in items.iter().enumerate() {
                if let Some(parsed) = message(item, at(&loc(&["messages"]), index as i64), &mut errors) {
                    request.messages.push(parsed);
                }
            }
        }
        Some(other) => errors.add("list_type", loc(&["messages"]), "Input should be a valid list", other),
    }
    request.numbers.temperature = validate::float(map, "temperature", loc(&["temperature"]), true, &mut errors);
    request.numbers.top_k = validate::integer(map, "top_k", loc(&["top_k"]), true, &mut errors);
    let max_tokens = validate::integer(map, "max_tokens", loc(&["max_tokens"]), true, &mut errors);
    let max_completion = validate::integer(map, "max_completion_tokens", loc(&["max_completion_tokens"]), true, &mut errors);
    request.numbers.max_tokens = max_tokens.or(max_completion);
    request.stream = validate::boolean(map, "stream", loc(&["stream"]), false, &mut errors).unwrap_or(false);
    request.numbers.repetition_penalty = validate::float(map, "repetition_penalty", loc(&["repetition_penalty"]), true, &mut errors);
    let ngram = validate::integer(map, "no_repeat_ngram_size", loc(&["no_repeat_ngram_size"]), true, &mut errors);
    let ngram = validate::at_least(ngram.map(|v| v as f64), 0.0, loc(&["no_repeat_ngram_size"]), &mut errors);
    request.numbers.no_repeat_ngram_size = validate::at_most(ngram, 64.0, loc(&["no_repeat_ngram_size"]), &mut errors).map(|v| v as i64);
    match map.get("stop") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => request.numbers.stop = Some(vec![text.clone()]),
        Some(Value::Array(items)) => {
            let mut stops = Vec::new();
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(text) => stops.push(text.clone()),
                    other => errors.add("string_type", at(&loc(&["stop"]), index as i64), "Input should be a valid string", other),
                }
            }
            if stops.len() > 4 {
                errors.add("value_error", loc(&["stop"]), "Value error, at most four stop strings are supported", &map["stop"]);
            }
            request.numbers.stop = Some(stops);
        }
        Some(other) => errors.add("string_type", loc(&["stop"]), "Input should be a valid string", other),
    }
    match map.get("tools") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            let mut names = Vec::new();
            let mut fine = true;
            for (index, item) in items.iter().enumerate() {
                if !item.is_object() {
                    errors.add("dict_type", at(&loc(&["tools"]), index as i64), "Input should be a valid dictionary", item);
                    fine = false;
                    continue;
                }
                match normalized_definition(item).and_then(|definition| definition_name(&definition)) {
                    Ok(name) => names.push(name),
                    Err(error) => {
                        errors.add("value_error", loc(&["tools"]), &format!("Value error, {error}"), &map["tools"]);
                        fine = false;
                        break;
                    }
                }
            }
            if fine {
                let unique: std::collections::HashSet<&String> = names.iter().collect();
                if unique.len() != names.len() {
                    errors.add("value_error", loc(&["tools"]), "Value error, tool names must be unique", &map["tools"]);
                }
            }
            request.tools = Some(items.clone());
        }
        Some(other) => errors.add("list_type", loc(&["tools"]), "Input should be a valid list", other),
    }
    match map.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(mode)) => {
            if ["none", "auto", "required"].contains(&mode.as_str()) {
                request.tool_choice = Some(ToolChoice::Mode(mode.clone()));
            } else {
                errors.add(
                    "value_error",
                    loc(&["tool_choice"]),
                    "Value error, tool_choice must be \"none\", \"auto\", \"required\" or a function",
                    &map["tool_choice"],
                );
            }
        }
        Some(Value::Object(choice)) => {
            let name = choice.get("function").and_then(Value::as_object).and_then(|f| f.get("name")).filter(|n| truthy(n));
            match (choice.get("type").and_then(Value::as_str), name) {
                (Some("function"), Some(name)) => {
                    let shown = name.as_str().map(str::to_string).unwrap_or_else(|| crate::pyjson::dumps(name));
                    request.tool_choice = Some(ToolChoice::Function(shown));
                }
                _ => errors.add(
                    "value_error",
                    loc(&["tool_choice"]),
                    "Value error, a tool_choice object needs {\"type\": \"function\", \"function\": {\"name\": ...}}",
                    &map["tool_choice"],
                ),
            }
        }
        Some(other) => errors.add("string_type", loc(&["tool_choice"]), "Input should be a valid string", other),
    }
    match map.get("builtin_tools") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            let mut names = Vec::new();
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(text) => names.push(text.clone()),
                    other => errors.add("string_type", at(&loc(&["builtin_tools"]), index as i64), "Input should be a valid string", other),
                }
            }
            request.builtin_tools = Some(names);
        }
        Some(other) => errors.add("list_type", loc(&["builtin_tools"]), "Input should be a valid list", other),
    }
    if errors.is_empty() {
        Ok(request)
    } else {
        Err(errors)
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|v| v != 0.0).unwrap_or(true),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

impl CompletionRequest {
    pub fn settings(&self, defaults: &Settings) -> Result<Settings, String> {
        checked_settings(&self.numbers, defaults)
    }

    fn choice_is(&self, mode: &str) -> bool {
        matches!(&self.tool_choice, Some(ToolChoice::Mode(m)) if m == mode)
    }

    pub fn builtin(&self) -> Vec<String> {
        if self.choice_is("none") {
            Vec::new()
        } else {
            self.builtin_tools.clone().unwrap_or_default()
        }
    }

    pub fn client_tools(&self) -> Vec<Value> {
        if self.choice_is("none") {
            Vec::new()
        } else {
            self.tools.clone().unwrap_or_default()
        }
    }

    pub fn tool_prefix(&self) -> String {
        let has_tools = self.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false) || self.builtin_tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
        if self.choice_is("none") || !has_tools {
            return String::new();
        }
        match &self.tool_choice {
            Some(ToolChoice::Mode(mode)) if mode == "required" => "<tool_call>\n".to_string(),
            Some(ToolChoice::Function(name)) => {
                format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", serde_json::to_string(name).unwrap_or_default())
            }
            _ => String::new(),
        }
    }

    pub fn rendered_messages(&self) -> Vec<ChatMessage> {
        let rendered: Vec<ChatMessage> = self.messages.iter().map(RequestMessage::rendered).collect();
        let system: Vec<String> = rendered.iter().filter(|m| m.role == "system").map(|m| m.content.trim().to_string()).collect();
        let others: Vec<ChatMessage> = rendered.into_iter().filter(|m| m.role != "system").collect();
        if system.is_empty() {
            return others;
        }
        let joined = system.into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("\n\n");
        let mut out = vec![ChatMessage { role: "system".into(), content: joined }];
        out.extend(others);
        out
    }
}

pub fn completion_id() -> String {
    format!("chatcmpl-{}", random_hex(24))
}

pub fn now_seconds() -> i64 {
    unix_now() as i64
}

pub fn model_card(model_id: &str) -> Value {
    json!({"id": model_id, "object": "model", "created": now_seconds(), "owned_by": "ivonar"})
}

pub fn completion_payload(request_id: &str, model_id: &str, result: &GenerationResult, content: Option<&str>, tool_calls: &[ToolCall]) -> Value {
    let text = content.map(str::to_string).unwrap_or_else(|| result.text.clone());
    let mut message = Map::new();
    message.insert("role".into(), Value::from("assistant"));
    message.insert("content".into(), Value::from(text.clone()));
    if !tool_calls.is_empty() {
        if text.is_empty() {
            message.insert("content".into(), Value::Null);
        }
        message.insert("tool_calls".into(), Value::Array(tool_calls.iter().map(openai).collect()));
    }
    json!({
        "id": request_id,
        "object": "chat.completion",
        "created": now_seconds(),
        "model": model_id,
        "choices": [{"index": 0, "message": Value::Object(message), "finish_reason": result.finish_reason}],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
    })
}

pub fn tool_call_deltas(calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                let mut entry = Map::new();
                entry.insert("index".into(), Value::from(index));
                if let Value::Object(fields) = openai(call) {
                    entry.extend(fields);
                }
                Value::Object(entry)
            })
            .collect(),
    )
}

pub fn chunk_payload(request_id: &str, model_id: &str, created: i64, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(body: Value) -> CompletionRequest {
        parse_completion(&body).unwrap()
    }

    #[test]
    fn request_maps_onto_settings_with_defaults() {
        let request = parsed(json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.7, "stop": "END"}));
        let defaults = Settings { max_tokens: 100, top_k: 10, ..Settings::default() };
        let settings = request.settings(&defaults).unwrap();
        assert_eq!(settings, Settings { max_tokens: 100, temperature: 0.7, top_k: 10, stop: vec!["END".into()], ..Settings::default() });
        let request = parsed(json!({"messages": [{"role": "user", "content": "hi"}], "stop": ["a", "b"], "max_tokens": 8}));
        assert_eq!(request.settings(&Settings::default()).unwrap().stop, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(request.settings(&Settings::default()).unwrap().max_tokens, 8);
        let request = parsed(json!({"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 9}));
        assert_eq!(request.settings(&Settings::default()).unwrap().max_tokens, 9);
        let request = parsed(json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0}));
        assert_eq!(request.settings(&Settings::default()).unwrap_err(), "temperature must be positive");
    }

    #[test]
    fn request_rejects_bad_roles_empty_lists_and_too_many_stops() {
        assert!(parse_completion(&json!({"messages": []})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "narrator", "content": "x"}]})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user", "content": "x"}], "stop": ["1", "2", "3", "4", "5"]})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user"}]})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user", "content": "x"}], "tool_choice": "sometimes"})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "function"}})).is_err());
        assert!(parse_completion(&json!({"messages": [{"role": "user", "content": "x"}], "no_repeat_ngram_size": 65})).is_err());
        let errors = parse_completion(&json!({"messages": [{"role": "user", "content": "x"}], "temperature": "hot"})).unwrap_err();
        assert_eq!(errors.0[0]["loc"], json!(["body", "temperature"]));
    }

    #[test]
    fn content_parts_and_roles_render_like_python() {
        let request = parsed(json!({"messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "system", "content": "  Pirate.  "},
            {"role": "user", "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]},
            {"role": "function", "content": "42"}
        ]}));
        let rendered = request.rendered_messages();
        assert_eq!(rendered[0].content, "Be brief.\n\nPirate.");
        assert_eq!((rendered[1].role.as_str(), rendered[1].content.as_str()), ("user", "Hello"));
        assert_eq!(rendered[2].role, "tool");
    }

    #[test]
    fn tool_choice_builds_the_answer_prefix() {
        let tool = json!({"type": "function", "function": {"name": "get_weather"}});
        let named = parsed(json!({"messages": [{"role": "user", "content": "x"}], "tools": [tool], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}));
        assert_eq!(named.tool_prefix(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ");
        let required = parsed(json!({"messages": [{"role": "user", "content": "x"}], "builtin_tools": ["calculator"], "tool_choice": "required"}));
        assert_eq!(required.tool_prefix(), "<tool_call>\n");
        let none = parsed(json!({"messages": [{"role": "user", "content": "x"}], "tools": [tool], "builtin_tools": ["calculator"], "tool_choice": "none"}));
        assert_eq!(none.tool_prefix(), "");
        assert!(none.client_tools().is_empty() && none.builtin().is_empty());
        let duplicate = json!({"messages": [{"role": "user", "content": "x"}], "tools": [tool, tool]});
        assert!(parse_completion(&duplicate).is_err());
        let bad = json!({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]});
        assert!(parse_completion(&bad).is_err());
    }

    #[test]
    fn payloads_follow_the_chat_completion_shapes() {
        let request_id = completion_id();
        assert!(request_id.starts_with("chatcmpl-") && request_id.len() == 33);
        let result = GenerationResult { prompt_tokens: 4, completion_tokens: 6, finish_reason: "stop".into(), text: "hello".into(), ..Default::default() };
        let payload = completion_payload(&request_id, "ivonar-mini", &result, None, &[]);
        assert_eq!(payload["object"], "chat.completion");
        assert_eq!(payload["choices"][0]["message"], json!({"role": "assistant", "content": "hello"}));
        assert_eq!(payload["usage"], json!({"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}));
        let chunk = chunk_payload(&request_id, "ivonar-mini", 1, json!({"content": "he"}), None);
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["choices"][0]["delta"], json!({"content": "he"}));
        assert_eq!(chunk["choices"][0]["finish_reason"], Value::Null);
        assert_eq!(model_card("ivonar-mini")["id"], "ivonar-mini");
    }
}
