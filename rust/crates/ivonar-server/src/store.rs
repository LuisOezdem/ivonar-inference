use ivonar_engine::documents::{attachments, question};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const NEW_CHAT: &str = "New chat";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<String>,
}

impl StoredMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.to_string(), content: content.to_string(), search: None }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Chat {
    pub id: String,
    pub title: String,
    pub created: f64,
    pub updated: f64,
    pub messages: Vec<StoredMessage>,
}

impl Chat {
    pub fn summary(&self) -> Value {
        json!({
            "id": self.id,
            "title": self.title,
            "created": self.created,
            "updated": self.updated,
            "messages": self.messages.len(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownChat;

impl std::fmt::Display for UnknownChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unknown chat")
    }
}

impl std::error::Error for UnknownChat {}

pub fn random_hex(chars: usize) -> String {
    let mut bytes = vec![0u8; chars.div_ceil(2)];
    if getrandom::fill(&mut bytes).is_err() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (nanos >> ((index % 16) * 8)) as u8 ^ (index as u8).wrapping_mul(151);
        }
    }
    let mut text: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    text.truncate(chars);
    text
}

pub fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub struct ChatStore {
    pub root: PathBuf,
    state: Mutex<f64>,
}

fn number(value: Option<&Value>) -> f64 {
    match value {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

fn title_of(content: &str) -> String {
    let typed = question(content);
    let first = if typed.is_empty() { attachments(content).0.first().map_or("", |file| file.name) } else { typed.lines().next().unwrap_or("") };
    first.chars().take(48).collect()
}

impl ChatStore {
    pub fn new(root: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        Ok(Self { root, state: Mutex::new(0.0) })
    }

    fn now(last: &mut f64) -> f64 {
        let now = unix_now().max(*last + 1e-6);
        *last = now;
        now
    }

    fn path(&self, chat_id: &str) -> Result<PathBuf, UnknownChat> {
        if chat_id.is_empty() || !chat_id.chars().all(|ch| ch.is_alphanumeric()) {
            return Err(UnknownChat);
        }
        Ok(self.root.join(format!("{chat_id}.json")))
    }

    fn read(&self, chat_id: &str) -> anyhow::Result<Chat> {
        let path = self.path(chat_id)?;
        if !path.is_file() {
            return Err(UnknownChat.into());
        }
        let payload: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        let id = payload.get("id").ok_or_else(|| anyhow::anyhow!("chat file {} has no id", path.display()))?;
        let mut messages = Vec::new();
        if let Some(Value::Array(items)) = payload.get("messages") {
            for item in items {
                let role = item.get("role").ok_or_else(|| anyhow::anyhow!("a stored message has no role"))?;
                let content = item.get("content").ok_or_else(|| anyhow::anyhow!("a stored message has no content"))?;
                messages.push(StoredMessage { role: text(role), content: text(content), search: item.get("search").and_then(Value::as_str).map(str::to_string) });
            }
        }
        Ok(Chat {
            id: text(id),
            title: payload.get("title").map(text).unwrap_or_default(),
            created: number(payload.get("created")),
            updated: number(payload.get("updated")),
            messages,
        })
    }

    fn write(&self, chat: &Chat) -> anyhow::Result<()> {
        let path = self.path(&chat.id)?;
        let temporary = self.root.join(format!("{}.json.tmp", chat.id));
        std::fs::write(&temporary, serde_json::to_string_pretty(chat)?)?;
        std::fs::rename(&temporary, &path)?;
        Ok(())
    }

    pub fn list(&self) -> anyhow::Result<Vec<Value>> {
        let _guard = self.state.lock().unwrap();
        let mut chats = Vec::new();
        for entry in std::fs::read_dir(&self.root)? {
            let path = entry?.path();
            if path.extension().map(|ext| ext == "json").unwrap_or(false) && path.is_file() {
                let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                if let Ok(chat) = self.read(&stem) {
                    chats.push(chat);
                }
            }
        }
        chats.sort_by(|a, b| b.updated.partial_cmp(&a.updated).unwrap_or(std::cmp::Ordering::Equal));
        Ok(chats.iter().map(Chat::summary).collect())
    }

    pub fn create(&self, title: &str) -> anyhow::Result<Chat> {
        let mut last = self.state.lock().unwrap();
        let now = Self::now(&mut last);
        let title = title.trim();
        let chat = Chat {
            id: random_hex(12),
            title: if title.is_empty() { NEW_CHAT.to_string() } else { title.to_string() },
            created: now,
            updated: now,
            messages: Vec::new(),
        };
        self.write(&chat)?;
        Ok(chat)
    }

    pub fn get(&self, chat_id: &str) -> anyhow::Result<Chat> {
        let _guard = self.state.lock().unwrap();
        self.read(chat_id)
    }

    pub fn rename(&self, chat_id: &str, title: &str) -> anyhow::Result<Chat> {
        let mut last = self.state.lock().unwrap();
        let mut chat = self.read(chat_id)?;
        let title = title.trim();
        if !title.is_empty() {
            chat.title = title.to_string();
        }
        chat.updated = Self::now(&mut last);
        self.write(&chat)?;
        Ok(chat)
    }

    pub fn append(&self, chat_id: &str, role: &str, content: &str) -> anyhow::Result<Chat> {
        self.add(chat_id, StoredMessage::new(role, content))
    }

    pub fn add(&self, chat_id: &str, message: StoredMessage) -> anyhow::Result<Chat> {
        let mut last = self.state.lock().unwrap();
        let mut chat = self.read(chat_id)?;
        if chat.title == NEW_CHAT && message.role == "user" && !message.content.trim().is_empty() {
            chat.title = title_of(&message.content);
        }
        chat.messages.push(message);
        chat.updated = Self::now(&mut last);
        self.write(&chat)?;
        Ok(chat)
    }

    pub fn drop_answer(&self, chat_id: &str, search: Option<String>) -> anyhow::Result<Chat> {
        let mut last = self.state.lock().unwrap();
        let mut chat = self.read(chat_id)?;
        while chat.messages.last().map(|m| m.role == "assistant" || m.role == "tool").unwrap_or(false) {
            chat.messages.pop();
        }
        if let Some(last) = chat.messages.last_mut() {
            last.search = search;
        }
        chat.updated = Self::now(&mut last);
        self.write(&chat)?;
        Ok(chat)
    }

    pub fn delete(&self, chat_id: &str) -> anyhow::Result<()> {
        let _guard = self.state.lock().unwrap();
        let path = self.path(chat_id)?;
        if !path.is_file() {
            return Err(UnknownChat.into());
        }
        std::fs::remove_file(path)?;
        Ok(())
    }
}

pub fn is_unknown(error: &anyhow::Error) -> bool {
    error.downcast_ref::<UnknownChat>().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch() -> PathBuf {
        std::env::temp_dir().join(format!("ivonar-store-test-{}", random_hex(12)))
    }

    #[test]
    fn store_creates_lists_appends_renames_and_deletes() {
        let dir = scratch();
        let store = ChatStore::new(dir.join("chats")).unwrap();
        let first = store.create(NEW_CHAT).unwrap();
        let second = store.create("Planning").unwrap();
        assert_eq!(first.title, "New chat");
        assert_eq!(second.title, "Planning");
        assert_eq!(first.id.len(), 12);
        store.append(&first.id, "user", "Where is Paris?\nsecond line").unwrap();
        store.append(&first.id, "assistant", "In France.").unwrap();
        let chat = store.get(&first.id).unwrap();
        assert_eq!(chat.title, "Where is Paris?");
        assert_eq!(
            chat.messages,
            vec![StoredMessage::new("user", "Where is Paris?\nsecond line"), StoredMessage::new("assistant", "In France.")]
        );
        let listed = store.list().unwrap();
        assert_eq!(listed[0]["id"], first.id.as_str());
        assert_eq!(listed[0]["messages"], 2);
        store.drop_answer(&first.id, Some("Wo ist Paris?".into())).unwrap();
        assert_eq!(store.get(&first.id).unwrap().messages, [StoredMessage { search: Some("Wo ist Paris?".into()), ..StoredMessage::new("user", "Where is Paris?\nsecond line") }]);
        store.rename(&first.id, "  Paris  ").unwrap();
        assert_eq!(store.get(&first.id).unwrap().title, "Paris");
        store.delete(&second.id).unwrap();
        let ids: Vec<Value> = store.list().unwrap().iter().map(|item| item["id"].clone()).collect();
        assert_eq!(ids, vec![Value::from(first.id.clone())]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_chat_about_a_file_is_named_after_the_question() {
        let file = "[File: handbook.pdf]\ntext\n[End of file]\n\n";
        assert_eq!(title_of(&format!("{file}Where is the key?\nThanks")), "Where is the key?");
        assert_eq!(title_of(file), "handbook.pdf");
        assert_eq!(title_of("  Hello\nthere "), "Hello");
    }

    #[test]
    fn store_persists_across_instances_and_rejects_bad_ids() {
        let dir = scratch();
        let root = dir.join("chats");
        let chat = ChatStore::new(&root).unwrap().create("Kept").unwrap();
        let again = ChatStore::new(&root).unwrap();
        assert_eq!(again.get(&chat.id).unwrap().title, "Kept");
        assert!(is_unknown(&again.get("missing").unwrap_err()));
        assert!(is_unknown(&again.get("../escape").unwrap_err()));
        assert!(is_unknown(&again.delete("missing").unwrap_err()));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn files_use_the_python_layout() {
        let dir = scratch();
        let store = ChatStore::new(&dir).unwrap();
        let chat = store.create("Layout").unwrap();
        store.append(&chat.id, "user", "Grüße").unwrap();
        let written = std::fs::read_to_string(dir.join(format!("{}.json", chat.id))).unwrap();
        assert!(written.starts_with(&format!("{{\n  \"id\": \"{}\",\n  \"title\": \"Layout\",\n  \"created\": ", chat.id)));
        assert!(written.contains("\"messages\": [\n    {\n      \"role\": \"user\",\n      \"content\": \"Grüße\"\n    }\n  ]"));
        assert!(!dir.join(format!("{}.json.tmp", chat.id)).exists());
        let python = format!(
            "{{\"id\": \"{}\", \"title\": \"Old\", \"created\": 1.5, \"updated\": 2.5, \"messages\": [{{\"role\": \"user\", \"content\": \"hi\"}}]}}",
            "abc123abc123"
        );
        std::fs::write(dir.join("abc123abc123.json"), python).unwrap();
        let old = store.get("abc123abc123").unwrap();
        assert_eq!((old.title.as_str(), old.created, old.updated, old.messages.len()), ("Old", 1.5, 2.5, 1));
        let _ = std::fs::remove_dir_all(dir);
    }
}
