use crate::backend::Backend;
use crate::download::{FetchModel, Progress, PullJob, DEFAULT_MODEL};
use crate::fake::{FakeEngine, Script, ANSWER};
use crate::paths::testing::Isolated;
use crate::paths::{MODEL_FILE, TOKENIZER_FILE};
use crate::registry::{LoadOptions, Loader, ModelRegistry, RegistryOptions};
use crate::server::{create_app, AppConfig};
use crate::settings::model_defaults;
use crate::store::ChatStore;
use crate::tooling;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use ivonar_engine::clock::{default_system, BASE_SYSTEM};
use ivonar_engine::Settings;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tower::ServiceExt;

pub struct Reply {
    pub status: StatusCode,
    pub content_type: String,
    pub headers: axum::http::HeaderMap,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn lines(&self) -> Vec<String> {
        self.text().lines().filter(|line| line.starts_with("data: ")).map(str::to_string).collect()
    }

    pub fn events(&self) -> Vec<Value> {
        self.lines().iter().filter(|line| *line != "data: [DONE]").map(|line| serde_json::from_str(&line[6..]).unwrap()).collect()
    }
}

pub async fn call(router: &Router, method: &str, path: &str, body: Option<Value>) -> Reply {
    let mut request = Request::builder().method(method).uri(path);
    let body = match body {
        Some(value) => {
            request = request.header("content-type", "application/json");
            Body::from(serde_json::to_vec(&value).unwrap())
        }
        None => Body::empty(),
    };
    let response = router.clone().oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let content_type = headers.get("content-type").map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
    let body = response.into_body().collect().await.unwrap().to_bytes().to_vec();
    Reply { status, content_type, headers, body }
}

async fn get(router: &Router, path: &str) -> Reply {
    call(router, "GET", path, None).await
}

async fn post(router: &Router, path: &str, body: Value) -> Reply {
    call(router, "POST", path, Some(body)).await
}

fn engine() -> Arc<FakeEngine> {
    Arc::new(FakeEngine::new("ivonar-mini", 64, Settings { max_tokens: 32, ..Settings::default() }, Script::Words).with_lineup("nano"))
}

fn scripted(answers: &[&str]) -> Arc<FakeEngine> {
    let fake = FakeEngine::new("ivonar-mini", 4096, Settings { max_tokens: 64, ..Settings::default() }, Script::Answers(Vec::new()));
    fake.set_answers(answers);
    Arc::new(fake)
}

fn app_with(engine: Arc<FakeEngine>, system: Option<&str>, store: Option<PathBuf>, tools: Option<tooling::ToolConfig>) -> Router {
    create_app(AppConfig {
        engine: Some(engine as Arc<dyn Backend>),
        default_system: system.map(str::to_string),
        store: store.map(|root| Arc::new(ChatStore::new(root).unwrap())),
        tools,
        ..Default::default()
    })
}

#[tokio::test]
async fn health_and_models() {
    let _env = Isolated::new();
    let router = app_with(engine(), Some("Be brief."), None, None);
    let health = get(&router, "/health").await.json();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "ivonar-mini");
    assert_eq!(health["chats"], false);
    let models = get(&router, "/v1/models").await.json();
    assert_eq!(models["data"][0]["id"], "ivonar-mini");
    assert_eq!(models["object"], "list");
}

#[tokio::test]
async fn index_serves_the_chat_page_and_the_logo() {
    let _env = Isolated::new();
    let router = app_with(engine(), None, None, None);
    let page = get(&router, "/").await;
    assert_eq!(page.status, StatusCode::OK);
    assert!(page.content_type.starts_with("text/html"));
    assert!(page.text().contains("<title>Ivonar</title>"));
    assert!(page.text().contains("src=\"/assets/ivonar-logo.png\""));
    for path in ["/assets/ivonar-logo.png", "/favicon.ico"] {
        let logo = get(&router, path).await;
        assert_eq!(logo.status, StatusCode::OK);
        assert_eq!(logo.content_type, "image/png");
        assert_eq!(&logo.body[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(logo.headers["cache-control"], "max-age=86400");
    }
}

#[tokio::test]
async fn chat_completion_without_streaming() {
    let _env = Isolated::new();
    let fake = engine();
    let router = app_with(fake.clone(), Some("Be brief."), None, None);
    let reply = post(&router, "/v1/chat/completions", json!({"model": "ivonar-mini", "messages": [{"role": "user", "content": "Where is Paris?"}]})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let payload = reply.json();
    assert_eq!(payload["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(payload["choices"][0]["finish_reason"], "stop");
    assert_eq!(payload["usage"]["completion_tokens"], ANSWER.split_whitespace().count());
    assert!(fake.last().prompt.starts_with("<|im_start|><|system|>Be brief.<|im_end|>"));
}

#[tokio::test]
async fn client_system_message_is_kept() {
    let _env = Isolated::new();
    let fake = engine();
    let router = app_with(fake.clone(), Some("Be brief."), None, None);
    post(&router, "/v1/chat/completions", json!({"messages": [{"role": "system", "content": "Pirate."}, {"role": "user", "content": "Hi"}]})).await;
    let prompt = fake.last().prompt;
    assert!(prompt.starts_with("<|im_start|><|system|>Pirate.<|im_end|>"));
    assert!(!prompt.contains("Be brief."));
}

#[tokio::test]
async fn chat_completion_streams_server_sent_events() {
    let _env = Isolated::new();
    let router = app_with(engine(), None, None, None);
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Where is Paris?"}], "stream": true, "max_tokens": 3})).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.content_type.starts_with("text/event-stream"));
    assert_eq!(reply.headers["cache-control"], "no-cache");
    let lines = reply.lines();
    assert_eq!(lines.last().unwrap(), "data: [DONE]");
    let chunks = reply.events();
    assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
    let text: String = chunks.iter().map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, "Paris is the");
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "length");
    assert!(reply.text().starts_with("data: {\"id\": \"chatcmpl-"));
}

#[tokio::test]
async fn unknown_model_and_bad_requests_are_rejected() {
    let _env = Isolated::new();
    let router = app_with(engine(), None, None, None);
    let reply = post(&router, "/v1/chat/completions", json!({"model": "gpt-4", "messages": [{"role": "user", "content": "Hi"}]})).await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert_eq!(reply.json()["detail"], "unknown model: gpt-4");
    let reply = post(&router, "/v1/chat/completions", json!({"messages": []})).await;
    assert_eq!(reply.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(reply.json()["detail"].is_array());
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Hi"}], "temperature": 0})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(reply.json()["detail"], "temperature must be positive");
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "word ".repeat(80)}]})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let reply = call(&router, "POST", "/v1/chat/completions", None).await;
    assert_eq!(reply.status, StatusCode::UNPROCESSABLE_ENTITY);
    let missing = get(&router, "/nothing/here").await;
    assert_eq!((missing.status, missing.json()["detail"].clone()), (StatusCode::NOT_FOUND, json!("Not Found")));
}

#[tokio::test]
async fn app_without_store_has_no_chat_routes() {
    let _env = Isolated::new();
    let router = app_with(engine(), None, None, None);
    assert_eq!(get(&router, "/api/chats").await.status, StatusCode::NOT_FOUND);
}

fn chats_app(env: &Isolated) -> (Router, Arc<FakeEngine>) {
    let fake = engine();
    (app_with(fake.clone(), Some("Be brief."), Some(env.path("chats")), None), fake)
}

#[tokio::test]
async fn chat_lifecycle_through_the_api() {
    let env = Isolated::new();
    let (router, fake) = chats_app(&env);
    let created = post(&router, "/api/chats", json!({"title": "Trip"})).await;
    assert_eq!(created.status, StatusCode::CREATED);
    let chat_id = created.json()["id"].as_str().unwrap().to_string();
    assert_eq!(get(&router, "/api/chats").await.json()["chats"][0]["title"], "Trip");

    let reply = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Where is Paris?"})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let events = reply.events();
    let text: String = events.iter().map(|e| e["delta"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, ANSWER);
    let done = events.last().unwrap();
    assert_eq!(done["done"], true);
    assert_eq!(done["finish_reason"], "stop");
    assert_eq!(done["completion_tokens"], ANSWER.split_whitespace().count());
    assert_eq!(done["seconds"], 0.5);
    assert_eq!(done["rounds"], 1);
    assert!(fake.last().prompt.starts_with("<|im_start|><|system|>Be brief.<|im_end|>"));
    assert!(reply.text().starts_with("data: {\"delta\": \"Paris\"}\n\n"));

    let chat = get(&router, &format!("/api/chats/{chat_id}")).await.json();
    let roles: Vec<&str> = chat["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant"]);
    assert_eq!(chat["messages"][1]["content"], ANSWER);

    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "And Berlin?", "system": "Pirate."})).await;
    let prompt = fake.last().prompt;
    assert!(prompt.starts_with("<|im_start|><|system|>Pirate.<|im_end|>"));
    assert!(prompt.contains("<|user|>Where is Paris?<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|><|user|>And Berlin?<|im_end|><|im_start|><|assistant|>"));

    let renamed = call(&router, "PATCH", &format!("/api/chats/{chat_id}"), Some(json!({"title": "Cities"}))).await;
    assert_eq!(renamed.json()["title"], "Cities");
    assert_eq!(call(&router, "PATCH", &format!("/api/chats/{chat_id}"), Some(json!({"title": ""}))).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    let deleted = call(&router, "DELETE", &format!("/api/chats/{chat_id}"), None).await;
    assert_eq!(deleted.status, StatusCode::NO_CONTENT);
    assert!(deleted.body.is_empty());
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.status, StatusCode::NOT_FOUND);
    assert_eq!(get(&router, "/api/chats").await.json()["chats"], json!([]));
}

#[tokio::test]
async fn new_chat_is_titled_from_the_first_message() {
    let env = Isolated::new();
    let (router, _) = chats_app(&env);
    let chat_id = call(&router, "POST", "/api/chats", None).await.json()["id"].as_str().unwrap().to_string();
    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Plan my week please"})).await;
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["title"], "Plan my week please");
}

#[tokio::test]
async fn bad_turns_are_rejected_and_nothing_is_stored() {
    let env = Isolated::new();
    let (router, _) = chats_app(&env);
    let chat_id = call(&router, "POST", "/api/chats", None).await.json()["id"].as_str().unwrap().to_string();
    assert_eq!(post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": ""})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "x", "temperature": 0})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(post(&router, "/api/chats/missing/messages", json!({"content": "x"})).await.status, StatusCode::NOT_FOUND);
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"], json!([]));
}

#[tokio::test]
async fn regenerate_replaces_the_last_answer() {
    let env = Isolated::new();
    let (router, fake) = chats_app(&env);
    let chat_id = call(&router, "POST", "/api/chats", None).await.json()["id"].as_str().unwrap().to_string();
    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Where is Paris?"})).await;
    let reply = post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let events = reply.events();
    let text: String = events.iter().map(|e| e["delta"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, ANSWER);
    assert_eq!(events.last().unwrap()["done"], true);
    let prompt = fake.last().prompt;
    assert!(prompt.ends_with("<|im_start|><|user|>Where is Paris?<|im_end|><|im_start|><|assistant|>"));
    assert!(!prompt.contains(ANSWER));
    let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
    assert_eq!(messages.as_array().unwrap().len(), 2);
    assert_eq!(messages[1]["content"], ANSWER);
}

#[tokio::test]
async fn regenerate_samples_when_the_chat_is_greedy() {
    let env = Isolated::new();
    let (router, fake) = chats_app(&env);
    post(&router, "/api/settings", json!({"top_k": 1})).await;
    let chat_id = call(&router, "POST", "/api/chats", None).await.json()["id"].as_str().unwrap().to_string();
    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Where is Paris?"})).await;
    assert_eq!(fake.last().settings.top_k, 1);
    post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({})).await;
    assert_eq!(fake.last().settings.top_k, 8);
    post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({"top_k": 5})).await;
    assert_eq!(fake.last().settings.top_k, 5);
}

#[tokio::test]
async fn regenerate_checks_before_it_drops_anything() {
    let env = Isolated::new();
    let (router, _) = chats_app(&env);
    let chat_id = call(&router, "POST", "/api/chats", None).await.json()["id"].as_str().unwrap().to_string();
    let refused = call(&router, "POST", &format!("/api/chats/{chat_id}/regenerate"), None).await;
    assert_eq!(refused.status, StatusCode::CONFLICT);
    assert_eq!(refused.json()["detail"], "there is no message to answer again");
    assert_eq!(call(&router, "POST", "/api/chats/missing/regenerate", None).await.status, StatusCode::NOT_FOUND);
    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Where is Paris?"})).await;
    assert_eq!(post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({"temperature": 0})).await.status, StatusCode::BAD_REQUEST);
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].as_array().unwrap().len(), 2);
}

struct FakeRegistry {
    registry: Arc<ModelRegistry>,
    loads: Arc<Mutex<usize>>,
}

fn install(folder: &Path) -> PathBuf {
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(folder.join(MODEL_FILE), b"weights").unwrap();
    std::fs::write(folder.join(TOKENIZER_FILE), "{}").unwrap();
    folder.to_path_buf()
}

fn engines_registry(env: &Isolated, engines: Vec<(&str, usize)>, current: &str) -> FakeRegistry {
    let root = env.path("work");
    for (name, _) in &engines {
        install(&root.join("models").join(name));
    }
    let table: Vec<(String, Arc<FakeEngine>)> = engines
        .iter()
        .map(|(name, context)| (name.to_string(), Arc::new(FakeEngine::new(name, *context, Settings { max_tokens: 32, ..Settings::default() }, Script::Words))))
        .collect();
    let loads = Arc::new(Mutex::new(0usize));
    let counter = loads.clone();
    let lookup = table.clone();
    let loader: Arc<Loader> = Arc::new(move |path: &Path, _options: &LoadOptions| {
        let name = path.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        *counter.lock().unwrap() += 1;
        let found = lookup.iter().find(|(n, _)| *n == name).map(|(_, e)| e.clone()).ok_or_else(|| anyhow::anyhow!("model not found: {name}"))?;
        Ok(found as Arc<dyn Backend>)
    });
    let start = table.iter().find(|(n, _)| n == current).unwrap().1.clone();
    let registry = ModelRegistry::new(
        RegistryOptions { root: Some(root.clone()), defaults: Some(start.defaults()), ..Default::default() },
        loader,
    )
    .with_engine(start as Arc<dyn Backend>, root.join("models").join(current).join(MODEL_FILE));
    FakeRegistry { registry: Arc::new(registry), loads }
}

fn registry_app(env: &Isolated, registry: &Arc<ModelRegistry>, system: Option<String>, tools: Option<tooling::ToolConfig>) -> Router {
    create_app(AppConfig {
        engine: registry.engine(),
        default_system: system,
        store: Some(Arc::new(ChatStore::new(env.path("chats")).unwrap())),
        registry: Some(registry.clone()),
        tools,
        ..Default::default()
    })
}

#[tokio::test]
async fn registry_lists_every_model_and_marks_the_loaded_one() {
    let env = Isolated::new();
    let fixture = engines_registry(&env, vec![("nano", 64), ("mini", 56)], "nano");
    let registry = &fixture.registry;
    let names: Vec<String> = registry.entries().into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["mini", "nano"]);
    assert_eq!(registry.entries().iter().map(|e| e.loaded).collect::<Vec<_>>(), [false, true]);
    assert_eq!(registry.current().as_deref(), Some("nano"));
    registry.switch("mini").unwrap();
    assert_eq!(registry.current().as_deref(), Some("mini"));
    assert_eq!(registry.entries().iter().map(|e| e.loaded).collect::<Vec<_>>(), [true, false]);
}

#[tokio::test]
async fn status_reports_models_settings_and_switches() {
    let env = Isolated::new();
    let fixture = engines_registry(&env, vec![("nano", 64), ("mini", 56)], "nano");
    let router = registry_app(&env, &fixture.registry, Some(default_system()), None);
    let status = get(&router, "/api/status").await.json();
    assert_eq!(status["model"], "nano");
    assert_eq!(status["system"], default_system());
    let names: Vec<&str> = status["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["mini", "nano"]);
    assert_eq!(status["defaults"]["max_tokens"], 32);
    assert_eq!(status["chats"], true);
    assert_eq!(get(&router, "/v1/models").await.json()["data"][0]["id"], "mini");

    let switched = post(&router, "/api/model", json!({"name": "mini"})).await.json();
    assert_eq!(switched["model"], "mini");
    assert_eq!(switched["context_tokens"], 56);
    assert_eq!(*fixture.loads.lock().unwrap(), 1);
    let missing = post(&router, "/api/model", json!({"name": "nope"})).await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert!(missing.json()["detail"].as_str().unwrap().starts_with("model not found: nope"));
    assert_eq!(post(&router, "/api/model", json!({"name": ""})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn settings_change_the_system_message_and_defaults() {
    let env = Isolated::new();
    let fixture = engines_registry(&env, vec![("nano", 64), ("mini", 56)], "nano");
    let router = registry_app(&env, &fixture.registry, Some(default_system()), None);
    let status = post(&router, "/api/settings", json!({"system": "Answer in one line.", "temperature": 0.9, "top_k": 5})).await.json();
    assert_eq!(status["system"], "Answer in one line.");
    assert_eq!(status["defaults"]["temperature"], 0.9);
    assert_eq!(status["defaults"]["top_k"], 5);
    let engine = fixture.registry.engine().unwrap();
    assert_eq!(engine.defaults().temperature, 0.9);
    let chat = post(&router, "/api/chats", json!({})).await.json();
    let id = chat["id"].as_str().unwrap();
    post(&router, &format!("/api/chats/{id}/messages"), json!({"content": "hi"})).await;
    assert!(get(&router, &format!("/api/chats/{id}")).await.json()["messages"].as_array().unwrap().len() == 2);
    assert_eq!(post(&router, "/api/settings", json!({"temperature": 0})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(post(&router, "/api/settings", json!({"temperature": 6})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(post(&router, "/api/settings", json!({"no_repeat_ngram_size": -1})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn a_request_may_switch_the_model() {
    let env = Isolated::new();
    let fixture = engines_registry(&env, vec![("nano", 64), ("mini", 56)], "nano");
    let router = registry_app(&env, &fixture.registry, Some("Be brief.".into()), None);
    let body = post(&router, "/v1/chat/completions", json!({"model": "mini", "messages": [{"role": "user", "content": "hi"}]})).await.json();
    assert_eq!(body["model"], "mini");
    assert_eq!(fixture.registry.current().as_deref(), Some("mini"));
    let ghost = post(&router, "/v1/chat/completions", json!({"model": "ghost", "messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(ghost.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_stream_reports_context_use_and_drops_old_turns() {
    let env = Isolated::new();
    let fixture = engines_registry(&env, vec![("nano", 64), ("mini", 56)], "nano");
    let router = registry_app(&env, &fixture.registry, Some("Be brief.".into()), None);
    let chat = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let send = |content: &str| {
        let router = router.clone();
        let path = format!("/api/chats/{chat}/messages");
        let content = content.to_string();
        async move { post(&router, &path, json!({"content": content})).await.events().last().cloned().unwrap() }
    };
    let first = send("one two three").await;
    assert_eq!(first["done"], true);
    assert_eq!(first["context_tokens"], 64);
    assert_eq!(first["dropped_messages"], 0);
    assert!(first["prompt_tokens"].as_u64().unwrap() > 0);
    let mut dropped = 0;
    for _ in 0..6 {
        dropped += send("another question about the topic").await["dropped_messages"].as_u64().unwrap();
    }
    assert!(dropped > 0);
    assert_eq!(post(&router, &format!("/api/chats/{chat}/messages"), json!({"content": "word ".repeat(60)})).await.status, StatusCode::BAD_REQUEST);
}

fn lineup_loader() -> Arc<Loader> {
    Arc::new(|path: &Path, options: &LoadOptions| {
        let lineup = if options.model_id.contains("mini") { "mini" } else { "nano" };
        let defaults = model_defaults(Some(lineup), Some(&options.defaults), Some(&options.chosen));
        let _ = path;
        Ok(Arc::new(FakeEngine::new(&options.model_id, 4096, defaults, Script::Words).with_lineup(lineup)) as Arc<dyn Backend>)
    })
}

fn two_models(root: &Path, date: bool) -> Arc<ModelRegistry> {
    for name in ["ivonar-mini", "ivonar-nano"] {
        install(&root.join("models").join(name));
    }
    let registry = ModelRegistry::new(RegistryOptions { root: Some(root.to_path_buf()), date, ..Default::default() }, lineup_loader());
    registry.load_first(None).unwrap();
    Arc::new(registry)
}

async fn switch(router: &Router, name: &str) -> Value {
    let status = post(router, "/api/model", json!({"name": name})).await.json();
    assert_eq!(status["model"], name);
    status
}

#[tokio::test]
async fn a_tool_switch_does_not_carry_the_current_models_settings_over() {
    let env = Isolated::new();
    let registry = two_models(&env.path("work"), true);
    assert_eq!(registry.current().as_deref(), Some("ivonar-mini"));
    assert_eq!(registry.engine().unwrap().defaults(), Settings::mini());
    let router = create_app(AppConfig { registry: Some(registry.clone()), tools: Some(tooling::config(true, true, 5)), ..Default::default() });
    let status = post(&router, "/api/settings", json!({"calculator": false})).await.json();
    assert_eq!(status["tools"]["calculator"], false);
    assert_eq!(registry.engine().unwrap().defaults(), Settings::mini());
    let nano = switch(&router, "ivonar-nano").await;
    assert_eq!(nano["defaults"], json!({"temperature": 0.5, "top_k": 40, "max_tokens": 512, "repetition_penalty": 1.15, "no_repeat_ngram_size": 0}));
    assert_eq!(registry.engine().unwrap().defaults(), Settings::default());
    assert_eq!(switch(&router, "ivonar-mini").await["defaults"]["temperature"], 0.7);
}

#[tokio::test]
async fn a_changed_setting_follows_to_the_next_model_alone() {
    let env = Isolated::new();
    let registry = two_models(&env.path("work"), true);
    let router = create_app(AppConfig { registry: Some(registry.clone()), tools: Some(tooling::config(true, true, 5)), ..Default::default() });
    post(&router, "/api/settings", json!({"temperature": 0.9})).await;
    assert_eq!(registry.engine().unwrap().defaults(), Settings { temperature: 0.9, ..Settings::mini() });
    switch(&router, "ivonar-nano").await;
    assert_eq!(registry.engine().unwrap().defaults(), Settings { temperature: 0.9, ..Settings::default() });
    post(&router, "/api/settings", json!({"temperature": 0.5})).await;
    assert!(registry.chosen().is_empty());
    switch(&router, "ivonar-mini").await;
    assert_eq!(registry.engine().unwrap().defaults(), Settings::mini());
}

#[tokio::test]
async fn status_recommends_the_loaded_models_values() {
    let env = Isolated::new();
    let registry = two_models(&env.path("work"), true);
    let router = create_app(AppConfig { registry: Some(registry.clone()), default_system: Some(registry.system()), ..Default::default() });
    post(&router, "/api/settings", json!({"system": "Be brief.", "max_tokens": 64})).await;
    let status = get(&router, "/api/status").await.json();
    assert_eq!(status["system"], "Be brief.");
    assert_eq!(status["defaults"]["max_tokens"], 64);
    assert_eq!(
        status["recommended"],
        json!({"system": default_system(), "temperature": 0.7, "top_k": 1, "max_tokens": 1024, "repetition_penalty": 1.1, "no_repeat_ngram_size": 0})
    );
    let recommended = switch(&router, "ivonar-nano").await["recommended"].clone();
    assert_eq!((recommended["temperature"].clone(), recommended["max_tokens"].clone(), recommended["repetition_penalty"].clone()), (json!(0.5), json!(512), json!(1.15)));
    let plain = two_models(&env.path("plain"), false);
    let plain_router = create_app(AppConfig { registry: Some(plain), ..Default::default() });
    assert_eq!(get(&plain_router, "/api/status").await.json()["recommended"]["system"], BASE_SYSTEM);
}

fn setup_loader() -> Arc<Loader> {
    Arc::new(|_path: &Path, options: &LoadOptions| Ok(Arc::new(FakeEngine::new(&options.model_id, 64, options.defaults.clone(), Script::Words)) as Arc<dyn Backend>))
}

fn pull_for(registry: &Arc<ModelRegistry>, fetch: Arc<FetchModel>) -> Arc<PullJob> {
    let installed = registry.clone();
    let loading = registry.clone();
    Arc::new(PullJob::new(Arc::new(move || installed.installed()), Arc::new(move |folder: Option<&Path>| loading.load_first(folder).map(|_| ())), Some(fetch)))
}

async fn wait_for(router: &Router, phase: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let state = get(router, "/api/download").await.json();
        if state["phase"] == phase {
            return state;
        }
        assert!(Instant::now() < deadline, "download never reached {phase}: {state}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn setup(env: &Isolated) -> (Arc<ModelRegistry>, Router) {
    let registry = Arc::new(ModelRegistry::new(
        RegistryOptions { root: Some(env.path("work")), defaults: Some(Settings { max_tokens: 32, ..Settings::default() }), ..Default::default() },
        setup_loader(),
    ));
    let home = env.home.clone();
    let fetch: Arc<FetchModel> = Arc::new(move |name: &str, _repo: Option<&str>, progress: Progress| {
        progress(MODEL_FILE, 3, 7);
        progress(TOKENIZER_FILE, 7, 7);
        Ok(install(&home.join("models").join(name)))
    });
    let pull = pull_for(&registry, fetch);
    let router = create_app(AppConfig { registry: Some(registry.clone()), store: Some(Arc::new(ChatStore::new(env.path("chats")).unwrap())), pull: Some(pull), ..Default::default() });
    (registry, router)
}

#[tokio::test]
async fn server_starts_without_a_model_and_explains_what_to_do() {
    let env = Isolated::new();
    let (_, router) = setup(&env);
    let status = get(&router, "/api/status").await.json();
    assert_eq!(status["ready"], false);
    assert_eq!(status["model"], Value::Null);
    assert_eq!(status["models"], json!([]));
    assert_eq!(status["download"]["phase"], "idle");
    assert_eq!(status["catalog"]["name"], DEFAULT_MODEL);
    assert_eq!(status["catalog"]["size_mb"], 550);
    assert_eq!(status["catalog"]["folder"], env.home.join("models").to_string_lossy().as_ref());
    assert_eq!(get(&router, "/v1/models").await.json()["data"], json!([]));
    let refused = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(refused.status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(refused.json()["detail"].as_str().unwrap().contains("Download"));
    let chat = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    assert_eq!(post(&router, &format!("/api/chats/{chat}/messages"), json!({"content": "hi"})).await.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(call(&router, "POST", &format!("/api/chats/{chat}/regenerate"), None).await.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(get(&router, "/api/chats").await.json()["chats"][0]["id"], chat.as_str());
    assert_eq!(post(&router, "/api/settings", json!({"temperature": 0.9})).await.json()["defaults"]["temperature"], 0.9);
}

#[tokio::test]
async fn download_button_fetches_loads_and_then_refuses_a_second_download() {
    let env = Isolated::new();
    let (registry, router) = setup(&env);
    let started = call(&router, "POST", "/api/download", None).await;
    assert_eq!(started.status, StatusCode::ACCEPTED);
    assert!(["downloading", "loading", "ready"].contains(&started.json()["phase"].as_str().unwrap()));
    let state = wait_for(&router, "ready").await;
    assert_eq!((state["done"].clone(), state["total"].clone()), (json!(7), json!(7)));
    let status = get(&router, "/api/status").await.json();
    assert_eq!(status["ready"], true);
    assert_eq!(status["model"], DEFAULT_MODEL);
    assert_eq!(status["models"][0]["name"], DEFAULT_MODEL);
    assert_eq!(registry.defaults().max_tokens, 32);
    assert_eq!(post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}]})).await.status, StatusCode::OK);
    assert_eq!(call(&router, "POST", "/api/download", None).await.status, StatusCode::CONFLICT);
}

#[tokio::test]
async fn a_failed_download_can_be_retried() {
    let env = Isolated::new();
    let registry = Arc::new(ModelRegistry::new(RegistryOptions { root: Some(env.path("work")), ..Default::default() }, setup_loader()));
    let attempts = Arc::new(Mutex::new(0));
    let home = env.home.clone();
    let counter = attempts.clone();
    let fetch: Arc<FetchModel> = Arc::new(move |name: &str, _repo: Option<&str>, _progress: Progress| {
        *counter.lock().unwrap() += 1;
        if *counter.lock().unwrap() == 1 {
            anyhow::bail!("connection reset");
        }
        Ok(install(&home.join("models").join(name)))
    });
    let router = create_app(AppConfig { registry: Some(registry.clone()), pull: Some(pull_for(&registry, fetch)), ..Default::default() });
    call(&router, "POST", "/api/download", None).await;
    let failed = wait_for(&router, "error").await;
    assert!(failed["error"].as_str().unwrap().contains("connection reset"));
    assert_eq!(get(&router, "/api/status").await.json()["ready"], false);
    call(&router, "POST", "/api/download", None).await;
    wait_for(&router, "ready").await;
    assert_eq!(get(&router, "/api/status").await.json()["ready"], true);
}

#[tokio::test]
async fn the_page_loads_a_model_copied_in_without_downloading() {
    let env = Isolated::new();
    let registry = Arc::new(ModelRegistry::new(RegistryOptions { root: Some(env.path("work")), ..Default::default() }, setup_loader()));
    let fetch: Arc<FetchModel> = Arc::new(|_: &str, _: Option<&str>, _: Progress| panic!("a copied model must not be downloaded again"));
    let router = create_app(AppConfig { registry: Some(registry.clone()), pull: Some(pull_for(&registry, fetch)), ..Default::default() });
    assert_eq!(get(&router, "/api/status").await.json()["models"], json!([]));
    install(&env.home.join("models").join("my-model"));
    assert_eq!(get(&router, "/api/status").await.json()["models"][0]["name"], "my-model");
    assert_eq!(call(&router, "POST", "/api/download", None).await.json()["phase"], "loading");
    wait_for(&router, "ready").await;
    assert_eq!(get(&router, "/api/status").await.json()["model"], "my-model");
}

#[tokio::test]
async fn a_model_that_fails_to_load_is_reported_as_such() {
    let env = Isolated::new();
    let broken: Arc<Loader> = Arc::new(|_: &Path, _: &LoadOptions| anyhow::bail!("checkpoint is damaged"));
    let registry = Arc::new(ModelRegistry::new(RegistryOptions { root: Some(env.path("work")), ..Default::default() }, broken));
    let fetch: Arc<FetchModel> = Arc::new(|_: &str, _: Option<&str>, _: Progress| anyhow::bail!("not used"));
    let router = create_app(AppConfig { registry: Some(registry.clone()), pull: Some(pull_for(&registry, fetch)), ..Default::default() });
    install(&env.home.join("models").join("broken"));
    call(&router, "POST", "/api/download", None).await;
    let failed = wait_for(&router, "error").await;
    assert_eq!(failed["failed"], "loading");
    assert!(failed["error"].as_str().unwrap().contains("checkpoint is damaged"));
    assert_eq!(get(&router, "/api/status").await.json()["ready"], false);
}

#[tokio::test]
async fn a_server_without_a_pull_job_or_registry_refuses_those_routes() {
    let _env = Isolated::new();
    let router = app_with(engine(), None, None, None);
    let download = get(&router, "/api/download").await;
    assert_eq!((download.status, download.json()["detail"].clone()), (StatusCode::NOT_FOUND, json!("this server does not download models")));
    let model = post(&router, "/api/model", json!({"name": "x"})).await;
    assert_eq!((model.status, model.json()["detail"].clone()), (StatusCode::NOT_FOUND, json!("this server serves a single model")));
}

const CALL_2: &str = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"84 + 16\"}}\n</tool_call>";
const TOOL_ANSWER: &str = "The result is 100.";

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    })
}

fn api_client() -> (Router, Arc<FakeEngine>) {
    let fake = scripted(&[]);
    (app_with(fake.clone(), Some(""), None, Some(tooling::config(true, true, 5))), fake)
}

#[tokio::test]
async fn api_returns_client_tool_calls() {
    let _env = Isolated::new();
    let (router, fake) = api_client();
    fake.set_answers(&["Checking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"]);
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": [weather_tool()]})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let choice = reply.json()["choices"][0].clone();
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Checking.");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["function"], json!({"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}));
    let expected = format!("<|im_start|><|system|>XML tools:\n{}<|im_end|>", crate::pyjson::dumps(&weather_tool()));
    assert!(fake.prompts()[0].starts_with(&expected), "{}", fake.prompts()[0]);
}

#[tokio::test]
async fn api_renders_tool_results_from_the_client() {
    let _env = Isolated::new();
    let (router, fake) = api_client();
    fake.set_answers(&["It is sunny in Paris."]);
    let reply = post(
        &router,
        "/v1/chat/completions",
        json!({
            "tools": [weather_tool()],
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"sky\": \"sunny\"}"},
            ],
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let choice = reply.json()["choices"][0].clone();
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(choice["message"], json!({"role": "assistant", "content": "It is sunny in Paris."}));
    assert!(fake.prompts()[0].ends_with(
        "<|im_start|><|assistant|><tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|><|im_start|><|tool_call|>{\"sky\": \"sunny\"}<|im_end|><|im_start|><|assistant|>"
    ));
}

#[tokio::test]
async fn api_streams_tool_calls_as_deltas() {
    let _env = Isolated::new();
    let (router, fake) = api_client();
    fake.set_answers(&["<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>"]);
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Rome?"}], "tools": [weather_tool()], "stream": true})).await;
    assert_eq!(reply.lines().last().unwrap(), "data: [DONE]");
    let chunks = reply.events();
    let text: String = chunks.iter().map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, "");
    let deltas: Vec<Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"].get("tool_calls").cloned()).collect();
    assert_eq!(deltas[0][0]["index"], 0);
    assert_eq!(deltas[0][0]["function"], json!({"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}));
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn api_runs_named_builtin_tools_on_the_server() {
    let _env = Isolated::new();
    let (router, fake) = api_client();
    fake.set_answers(&[CALL_2, TOOL_ANSWER]);
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "84 + 16?"}], "builtin_tools": ["calculator"]})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let choice = reply.json()["choices"][0].clone();
    assert_eq!(choice["message"], json!({"role": "assistant", "content": TOOL_ANSWER}));
    assert_eq!(choice["finish_reason"], "stop");
    assert!(fake.prompts()[1].contains("<|tool_call|>{\"result\": \"100\"}<|im_end|>"), "{}", fake.prompts()[1]);
    let plain = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Hi"}]})).await;
    assert_eq!(plain.status, StatusCode::OK);
    assert!(!fake.prompts().last().unwrap().contains("XML tools"));
}

#[tokio::test]
async fn api_refuses_unknown_builtin_tools() {
    let _env = Isolated::new();
    let (router, _) = api_client();
    let reply = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "News?"}], "builtin_tools": ["web_search"]})).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert!(reply.json()["detail"].as_str().unwrap().contains("unknown built-in tool: web_search"));
    let bad = post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "bad name"}}]})).await;
    assert_eq!(bad.status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn tool_choice_shapes_the_prompt() {
    let _env = Isolated::new();
    let (router, fake) = api_client();
    fake.set_answers(&["{\"city\": \"Oslo\"}}\n</tool_call>", "Plain answer."]);
    let reply = post(
        &router,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "Oslo?"}], "tools": [weather_tool()], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
    )
    .await;
    assert!(fake.prompts()[0].ends_with("<|im_start|><|assistant|><tool_call>\n{\"name\": \"get_weather\", \"arguments\": "));
    assert_eq!(reply.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Oslo\"}");
    post(&router, "/v1/chat/completions", json!({"messages": [{"role": "user", "content": "Oslo?"}], "tools": [weather_tool()], "tool_choice": "none"})).await;
    assert!(!fake.prompts().last().unwrap().contains("XML tools"));
}

#[tokio::test]
async fn chat_page_answers_show_and_store_tool_rounds() {
    let env = Isolated::new();
    let fake = scripted(&[CALL_2, TOOL_ANSWER]);
    let router = app_with(fake.clone(), Some("Be brief."), Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let status = get(&router, "/api/status").await.json();
    assert_eq!(status["tools"], json!({"calculator": true, "clock": true, "max_rounds": 5, "enabled": ["calculator", "get_current_datetime"]}));
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let events = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "84 + 16?"})).await.events();
    let kinds: Vec<String> = events.iter().map(|e| e.as_object().unwrap().keys().next().unwrap().clone()).collect();
    assert!(kinds.contains(&"tool_call".to_string()) && kinds.contains(&"tool_result".to_string()));
    assert_eq!(events.last().unwrap()["done"], true);
    let call = events.iter().find(|e| e.get("tool_call").is_some()).unwrap();
    assert_eq!(call["tool_call"]["name"], "calculator");
    assert_eq!(call["tool_call"]["arguments"], json!({"expression": "84 + 16"}));
    assert_eq!(call["tool_call"]["final"], false);
    let result = events.iter().find(|e| e.get("tool_result").is_some()).unwrap();
    assert_eq!(result["tool_result"]["content"], "{\"result\": \"100\"}");
    assert_eq!(events.last().unwrap()["rounds"], 2);
    assert!(fake.prompts()[0].starts_with("<|im_start|><|system|>Be brief.\n\nXML tools:\n"));
    let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
    let roles: Vec<&str> = messages.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    assert_eq!(messages[1]["content"], CALL_2);
    assert_eq!(messages[3]["content"], TOOL_ANSWER);

    fake.set_answers(&["Again: 100."]);
    post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({})).await;
    let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
    let roles: Vec<&str> = messages.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant"]);
    assert_eq!(messages[1]["content"], "Again: 100.");
}

#[tokio::test]
async fn a_final_answer_the_engine_refused_is_not_shown_as_the_answer() {
    let env = Isolated::new();
    let turn = "<tool_call>\n{\"name\": \"final_answer\", \"arguments\": {\"answer\": \"Paris\"}}\n</tool_call>";
    let fake = scripted(&[turn, "Paris."]);
    let router = app_with(fake, None, Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let events = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Capital of France?"})).await.events();
    let calls: Vec<Value> = events.iter().filter_map(|e| e.get("tool_call").cloned()).collect();
    assert!(calls[0]["error"].as_str().unwrap().starts_with("unknown tool \"final_answer\""));
    assert!(calls[0].get("answer").is_none());
    let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
    let roles: Vec<&str> = messages.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    assert!(messages.as_array().unwrap().iter().all(|m| m.get("answer").is_none()));
}

#[test]
fn stored_final_answers_are_shown_with_the_message() {
    use crate::store::StoredMessage;
    let text = "<tool_call>\n{\"name\": \"final_answer\", \"arguments\": {\"answer\": \"Paris\"}}\n</tool_call>";
    let shown = crate::server::shown_messages(&[StoredMessage::new("user", "Capital?"), StoredMessage::new("assistant", text)]);
    assert_eq!(shown[1]["answer"], "Paris");
    let followed = crate::server::shown_messages(&[StoredMessage::new("assistant", text), StoredMessage::new("tool", "{}")]);
    assert!(followed[0].get("answer").is_none());
}

#[tokio::test]
async fn settings_switch_tools_and_the_ngram_block() {
    let env = Isolated::new();
    let fake = scripted(&[]);
    let router = app_with(fake.clone(), None, Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let status = post(&router, "/api/settings", json!({"calculator": false, "no_repeat_ngram_size": 3})).await.json();
    assert_eq!(status["tools"]["enabled"], json!(["get_current_datetime"]));
    assert_eq!(status["defaults"]["no_repeat_ngram_size"], 3);
    assert_eq!(fake.defaults().no_repeat_ngram_size, 3);
    assert_eq!(post(&router, "/api/settings", json!({"no_repeat_ngram_size": -1})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn a_closed_stream_still_keeps_the_partial_answer() {
    let env = Isolated::new();
    let fake = engine();
    let router = app_with(fake, None, Some(env.path("chats")), None);
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let request = Request::builder()
        .method("POST")
        .uri(format!("/api/chats/{chat_id}/messages"))
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&json!({"content": "Where is Paris?"})).unwrap()))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let mut body = response.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert!(String::from_utf8_lossy(&first).starts_with("data: {\"delta\": \"Paris\"}"));
    drop(body);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
        if messages.as_array().unwrap().len() == 2 {
            assert!(messages[1]["content"].as_str().unwrap().starts_with("Paris"));
            break;
        }
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn reading_a_prompt_is_reported_to_the_chat_page_alone() {
    let env = Isolated::new();
    let fake = scripted(&["Paris."]);
    fake.set_pace(Some((4, Duration::ZERO)));
    let router = app_with(fake.clone(), Some("Be brief."), Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let reply = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "Where is Paris?"})).await;
    let events = reply.events();
    let total = events.last().unwrap()["prompt_tokens"].as_u64().unwrap();
    let read = events.iter().take_while(|e| e.get("reading").is_some()).count();
    assert_eq!(read as u64, total.div_ceil(4));
    for (index, event) in events[..read].iter().enumerate() {
        assert_eq!(event["reading"], json!({"done": index * 4, "total": total}));
    }
    assert!(events[read..].iter().all(|e| e.get("reading").is_none()));
    assert_eq!(events[read]["delta"], "Paris");
    assert_eq!(events.last().unwrap()["done"], true);
    assert!(reply.text().starts_with(&format!("data: {{\"reading\": {{\"done\": 0, \"total\": {total}}}}}\n\n")));
    assert_eq!(fake.unread(), [0]);
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"][1]["content"], "Paris.");

    fake.set_answers(&["Rome.", "Oslo."]);
    for (extra, answer) in [(json!({}), "Rome."), (json!({"builtin_tools": ["calculator"]}), "Oslo.")] {
        let mut body = json!({"messages": [{"role": "user", "content": "Where?"}], "stream": true});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let chunks = post(&router, "/v1/chat/completions", body).await.events();
        assert!(chunks.iter().all(|c| c.get("choices").is_some() && c.get("reading").is_none()));
        let text: String = chunks.iter().map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap_or("").to_string()).collect();
        assert_eq!(text, answer);
    }
}

#[tokio::test]
async fn a_closed_stream_stops_the_reading_and_stores_no_answer() {
    let env = Isolated::new();
    let fake = Arc::new(FakeEngine::new("ivonar-mini", 4096, Settings { max_tokens: 32, ..Settings::default() }, Script::Words));
    fake.set_pace(Some((1, Duration::from_millis(10))));
    let router = app_with(fake.clone(), None, Some(env.path("chats")), None);
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let request = Request::builder()
        .method("POST")
        .uri(format!("/api/chats/{chat_id}/messages"))
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&json!({"content": "word ".repeat(600)})).unwrap()))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let mut body = response.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert!(String::from_utf8_lossy(&first).starts_with("data: {\"reading\": {\"done\": 0, \"total\": "));
    drop(body);
    let deadline = Instant::now() + Duration::from_secs(5);
    while fake.unread().is_empty() {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(fake.unread()[0] > 0);
    let roles = |chat: Value| -> Vec<String> { chat["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap().to_string()).collect() };
    assert_eq!(roles(get(&router, &format!("/api/chats/{chat_id}")).await.json()), ["user"]);

    fake.set_pace(None);
    let events = post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({})).await.events();
    let text: String = events.iter().map(|e| e["delta"].as_str().unwrap_or("").to_string()).collect();
    assert_eq!(text, ANSWER);
    assert_eq!(events.last().unwrap()["done"], true);
    assert_eq!(post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "And Berlin?"})).await.events().last().unwrap()["done"], true);
    assert_eq!(roles(get(&router, &format!("/api/chats/{chat_id}")).await.json()), ["user", "assistant", "user", "assistant"]);
}

#[tokio::test]
async fn a_dropped_api_stream_stops_the_reading() {
    let _env = Isolated::new();
    let fake = Arc::new(FakeEngine::new("ivonar-mini", 4096, Settings { max_tokens: 32, ..Settings::default() }, Script::Words));
    fake.set_pace(Some((1, Duration::from_millis(10))));
    let router = app_with(fake.clone(), None, None, Some(tooling::config(true, true, 5)));
    for (count, extra) in [(1, json!({})), (2, json!({"builtin_tools": ["calculator"]}))] {
        let mut body = json!({"messages": [{"role": "user", "content": "word ".repeat(600)}], "stream": true});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let request = Request::builder().method("POST").uri("/v1/chat/completions").header("content-type", "application/json").body(Body::from(serde_json::to_vec(&body).unwrap())).unwrap();
        let mut body = router.clone().oneshot(request).await.unwrap().into_body();
        assert!(body.frame().await.unwrap().is_ok());
        drop(body);
        let deadline = Instant::now() + Duration::from_secs(5);
        while fake.unread().len() < count {
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(fake.unread()[count - 1] > 0);
    }
}

#[tokio::test]
async fn only_local_and_allowed_names_are_served() {
    let env = Isolated::new();
    let router = create_app(AppConfig {
        engine: Some(engine() as Arc<dyn Backend>),
        store: Some(Arc::new(ChatStore::new(env.path("chats")).unwrap())),
        hosts: vec!["127.0.0.1".into(), "chat.example.com".into()],
        ..Default::default()
    });
    let ask = async |method: &str, host: &str| {
        let request = Request::builder().method(method).uri("/api/chats").header("host", host).body(Body::empty()).unwrap();
        router.clone().oneshot(request).await.unwrap().status()
    };
    for host in ["127.0.0.1:8000", "localhost:8000", "[::1]:8000", "192.168.178.20", "my-pc:8000", "My-PC.local.", "my-pc.fritz.box:8000", "Chat.Example.com"] {
        assert_eq!((ask("GET", host).await, ask("POST", host).await), (StatusCode::OK, StatusCode::CREATED), "{host}");
    }
    let from = async |origin: &str| {
        let request = Request::builder().method("POST").uri("/api/chats").header("host", "127.0.0.1:8000").header("origin", origin).body(Body::empty()).unwrap();
        router.clone().oneshot(request).await.unwrap().status()
    };
    assert_eq!(from("https://chat.example.com").await, StatusCode::CREATED);
    for origin in ["https://example.com", "http://127.0.0.1:9000", "https://chat.example.com.evil.com", "null"] {
        assert_eq!(from(origin).await, StatusCode::FORBIDDEN, "{origin}");
    }
    for host in ["example.com", "example.com:8000", "localhost.example.com:8000", "127.0.0.1.example.com", "fritz.box.example.com"] {
        assert_eq!((ask("GET", host).await, ask("POST", host).await), (StatusCode::FORBIDDEN, StatusCode::FORBIDDEN), "{host}");
    }
}

fn handbook() -> String {
    let mut parts: Vec<String> = (0..80).map(|index| format!("Section {index} describes the general safety rules and how machines are cleaned after use.")).collect();
    parts[30] = "All employees receive 28 days of paid vacation per year.".into();
    format!("[File: handbook.pdf]\n{}\n[End of file]\n\n", parts.join("\n\n"))
}

#[tokio::test]
async fn a_question_about_a_file_is_answered_from_passages_or_the_whole_file() {
    let env = Isolated::new();
    let fake = scripted(&["28 days.", "Still 28 days."]);
    let router = app_with(fake.clone(), None, Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let content = format!("{}How many vacation days do employees get?", handbook());
    let events = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": content})).await.events();
    assert_eq!(events.last().unwrap()["read"], "passages");
    assert!(fake.last().prompt.contains("28 days of paid vacation") && !fake.last().prompt.contains("Section 70"));
    let chat = get(&router, &format!("/api/chats/{chat_id}")).await.json();
    assert_eq!((&chat["messages"][0]["content"], &chat["title"]), (&json!(content), &json!("How many vacation days do employees get?")));
    let events = post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({"whole": true})).await.events();
    assert_eq!(events.last().unwrap()["read"], "everything");
    assert!(fake.last().prompt.contains("Section 70"));
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"][1]["content"], "Still 28 days.");
}

#[tokio::test]
async fn a_question_in_another_language_is_translated_for_the_search() {
    let env = Isolated::new();
    let fake = scripted(&["How many vacation days do employees get?", "28 Tage.", "Es sind 28 Tage."]);
    let router = app_with(fake.clone(), None, Some(env.path("chats")), Some(tooling::config(true, true, 5)));
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    let question = "Wie viele Tage Urlaub gibt es im Jahr?";
    let events = post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": format!("{}{question}", handbook())})).await.events();
    assert_eq!((&events[0]["delta"], &events.last().unwrap()["read"]), (&json!("28 Ta"), &json!("passages")));
    assert!(fake.prompts()[0].contains(&format!("Translate this question into English. Reply only with the translation.\n\n{question}")));
    assert!(fake.last().prompt.contains("28 days of paid vacation") && fake.last().prompt.contains(question));
    post(&router, &format!("/api/chats/{chat_id}/regenerate"), json!({})).await;
    assert_eq!(fake.prompts().len(), 3);
    assert_eq!(get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"][1]["content"], "Es sind 28 Tage.");
}

#[tokio::test]
async fn an_answer_stays_until_a_new_one_begins() {
    let env = Isolated::new();
    let fake = Arc::new(FakeEngine::new("ivonar-mini", 4096, Settings { max_tokens: 32, ..Settings::default() }, Script::Words));
    let router = app_with(fake.clone(), None, Some(env.path("chats")), None);
    let chat_id = post(&router, "/api/chats", json!({})).await.json()["id"].as_str().unwrap().to_string();
    post(&router, &format!("/api/chats/{chat_id}/messages"), json!({"content": "word ".repeat(600)})).await;
    let read = fake.unread().len();
    fake.set_pace(Some((1, Duration::from_millis(10))));
    let request = Request::builder().method("POST").uri(format!("/api/chats/{chat_id}/regenerate")).body(Body::empty()).unwrap();
    let mut body = router.clone().oneshot(request).await.unwrap().into_body();
    assert!(body.frame().await.unwrap().is_ok());
    drop(body);
    let deadline = Instant::now() + Duration::from_secs(5);
    while fake.unread().len() == read {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let messages = get(&router, &format!("/api/chats/{chat_id}")).await.json()["messages"].clone();
    assert_eq!((messages.as_array().unwrap().len(), &messages[1]["content"]), (2, &json!(ANSWER)));
}
