use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::path::Path;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const ROLE_SYSTEM: &str = "<|system|>";
pub const ROLE_USER: &str = "<|user|>";
pub const ROLE_ASSISTANT: &str = "<|assistant|>";
pub const TOOL_CALL: &str = "<|tool_call|>";
pub const THINK_OPEN: &str = "<|think|>";
pub const THINK_CLOSE: &str = "<|/think|>";
const RESERVED: [&str; 10] = [
    "<|pad|>",
    "<|endoftext|>",
    IM_START,
    IM_END,
    ROLE_SYSTEM,
    ROLE_USER,
    ROLE_ASSISTANT,
    TOOL_CALL,
    THINK_OPEN,
    THINK_CLOSE,
];

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    pub special: Vec<(String, u32)>,
    pub vocab_size: usize,
    pub sha256: String,
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        let payload: serde_json::Value = serde_json::from_str(&text)?;
        if payload.get("backend").and_then(|v| v.as_str()) != Some("hf_tokenizers_bpe") {
            bail!("{} is not an Ivonar tokenizer with the tokenizers backend", path.display());
        }
        let inner_json = payload.get("tokenizer_json").ok_or_else(|| anyhow!("tokenizer_json is missing"))?;
        let inner = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(inner_json)?)
            .map_err(|e| anyhow!("cannot build the tokenizer: {e}"))?;
        let mut special = Vec::new();
        if let Some(map) = payload.get("special_tokens").and_then(|v| v.as_object()) {
            for (name, id) in map {
                special.push((name.clone(), id.as_u64().ok_or_else(|| anyhow!("special token id"))? as u32));
            }
        }
        let vocab_size = payload.get("next_id").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        Ok(Self { inner, special, vocab_size, sha256: format!("{:x}", Sha256::digest(text.as_bytes())) })
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special.iter().find(|(token, _)| token == name).map(|(_, id)| *id)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self.inner.encode(text, false).map_err(|e| anyhow!("encode failed: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("decode failed: {e}"))
    }
}

pub fn sanitize(text: &str) -> String {
    let mut out = text.to_string();
    for token in RESERVED {
        if out.contains(token) {
            out = out.replace(token, &format!("[{}]", &token[2..token.len() - 2]));
        }
    }
    out
}

pub fn render_reasoning(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        let bytes = tail.as_bytes();
        if bytes.get(..7).is_some_and(|head| head.eq_ignore_ascii_case(b"<think>")) {
            out.push_str(THINK_OPEN);
            rest = &tail[7..];
        } else if bytes.get(..8).is_some_and(|head| head.eq_ignore_ascii_case(b"</think>")) {
            out.push_str(THINK_CLOSE);
            rest = &tail[8..];
        } else {
            out.push('<');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

pub struct Message {
    pub role: String,
    pub content: String,
}

pub fn format_chat(messages: &[Message], tools: &[String], prefix: &str) -> Result<String> {
    if messages.is_empty() {
        bail!("chat messages cannot be empty");
    }
    let tool_block = if tools.is_empty() { String::new() } else { sanitize(&format!("XML tools:\n{}", tools.join("\n"))) };
    let mut parts: Vec<String> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let role = message.role.trim().to_lowercase();
        let mut content = render_reasoning(&sanitize(&message.content)).trim().to_string();
        match role.as_str() {
            "system" => {
                if index != 0 {
                    bail!("a system message must come first");
                }
                if !tool_block.is_empty() {
                    content = if content.is_empty() { tool_block.clone() } else { format!("{content}\n\n{tool_block}") };
                }
                if !content.is_empty() {
                    parts.push(format!("{IM_START}{ROLE_SYSTEM}{content}{IM_END}"));
                }
            }
            "user" => {
                if content.is_empty() {
                    bail!("a user message cannot be empty");
                }
                parts.push(format!("{IM_START}{ROLE_USER}{content}{IM_END}"));
            }
            "assistant" => parts.push(format!("{IM_START}{ROLE_ASSISTANT}{content}{IM_END}")),
            "tool" => parts.push(format!("{IM_START}{TOOL_CALL}{content}{IM_END}")),
            other => bail!("unsupported chat role: {other:?}"),
        }
    }
    if !tool_block.is_empty() && messages[0].role.trim().to_lowercase() != "system" {
        parts.insert(0, format!("{IM_START}{ROLE_SYSTEM}{tool_block}{IM_END}"));
    }
    let last = messages[messages.len() - 1].role.trim().to_lowercase();
    if last != "user" && last != "tool" {
        bail!("the last chat message must come from the user or a tool");
    }
    parts.push(format!("{IM_START}{ROLE_ASSISTANT}{}", render_reasoning(&sanitize(prefix))));
    Ok(parts.concat())
}
