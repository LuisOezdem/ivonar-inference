use crate::backend::{decode_tokens_per_second, literal_reasoning_delimiters, tokens_per_second, Backend, RunEvent};
use crate::download::{PullJob, DEFAULT_MODEL, DEFAULT_SIZE_MB, DEFAULT_TITLE};
use crate::paths::{user_models_dir, NotFound};
use crate::protocol::{checked_settings, chunk_payload, completion_id, completion_payload, model_card, now_seconds, parse_completion, tool_call_deltas, Numbers};
use crate::pyjson::{rounded, sse};
use crate::registry::{system_for, ModelRegistry};
use crate::settings::{lineup_defaults, settings_json, Given};
use crate::store::{is_unknown, ChatStore, StoredMessage, NEW_CHAT};
use crate::tooling::{self, ToolCall, ToolConfig, Toolbox, VisibleText};
use crate::validate::{self, loc, Errors};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as UrlPath, State};
use axum::http::{header, HeaderValue, Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use ivonar_engine::clock::BASE_SYSTEM;
use ivonar_engine::documents::{self, Reading};
use ivonar_engine::{ChatMessage, Settings};
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;

pub const LOGO_PATH: &str = "/assets/ivonar-logo.png";
pub const NO_MODEL: &str = "No model is installed yet. Open the chat page and click Download, or run 'ivonar pull'.";
pub const UNBOUNDED_CONTEXT: usize = 1 << 20;
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const EXCERPT_CHARS: usize = 100_000;
pub const CPU_EXCERPT_CHARS: usize = 16_000;
pub const LEAST_FILE_CHARS: usize = 2_000;
pub const CHARS_PER_TOKEN: usize = 5;
pub const TRANSLATION_TOKENS: usize = 100;
const LOCAL_NAMES: [&str; 8] = [".localhost", ".local", ".lan", ".home", ".internal", ".home.arpa", ".fritz.box", ".speedport.ip"];
pub const INDEX_HTML: &str = include_str!("../web/index.html");
pub const LOGO_PNG: &[u8] = include_bytes!("../web/assets/ivonar-logo.png");

#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub detail: Value,
}

impl ApiError {
    pub fn new(status: u16, detail: impl Into<String>) -> Self {
        Self { status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), detail: Value::from(detail.into()) }
    }

    fn invalid(errors: Errors) -> Self {
        Self { status: StatusCode::UNPROCESSABLE_ENTITY, detail: errors.detail() }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        json_response(self.status, &json!({"detail": self.detail}))
    }
}

type Reply = Result<Response, ApiError>;

fn json_response(status: StatusCode, payload: &Value) -> Response {
    let mut response = Response::new(Body::from(serde_json::to_vec(payload).unwrap_or_default()));
    *response.status_mut() = status;
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn ok(payload: Value) -> Reply {
    Ok(json_response(StatusCode::OK, &payload))
}

pub fn failure_text(error: &anyhow::Error) -> String {
    let text = error.to_string();
    if text.is_empty() {
        "Error".into()
    } else {
        text
    }
}

#[derive(Default)]
pub struct AppConfig {
    pub engine: Option<Arc<dyn Backend>>,
    pub default_system: Option<String>,
    pub store: Option<Arc<ChatStore>>,
    pub registry: Option<Arc<ModelRegistry>>,
    pub pull: Option<Arc<PullJob>>,
    pub tools: Option<ToolConfig>,
    pub warm: bool,
    pub hosts: Vec<String>,
}

pub struct App {
    engine: Option<Arc<dyn Backend>>,
    registry: Option<Arc<ModelRegistry>>,
    store: Option<Arc<ChatStore>>,
    pull: Option<Arc<PullJob>>,
    system: Mutex<String>,
    tools: Mutex<ToolConfig>,
    warm: bool,
}

type Shared = Arc<App>;

pub fn create_app(config: AppConfig) -> Router {
    let app = Arc::new(App {
        engine: config.engine,
        registry: config.registry,
        store: config.store.clone(),
        pull: config.pull,
        system: Mutex::new(config.default_system.unwrap_or_else(|| system_for(true))),
        tools: Mutex::new(config.tools.unwrap_or_else(tooling::disabled_config)),
        warm: config.warm,
    });
    if app.warm {
        warm(&app);
    }
    let mut router = Router::new()
        .route("/health", get(status_route))
        .route("/api/status", get(status_route))
        .route("/api/settings", post(update_settings))
        .route("/api/download", get(download_state).post(start_download))
        .route("/v1/models", get(models))
        .route("/api/model", post(switch_model))
        .route("/api/extract", post(extract_file))
        .route("/", get(index))
        .route(LOGO_PATH, get(logo))
        .route("/favicon.ico", get(logo))
        .route("/v1/chat/completions", post(chat_completions));
    if config.store.is_some() {
        router = router
            .route("/api/chats", get(list_chats).post(create_chat))
            .route("/api/chats/{chat_id}", get(get_chat).patch(rename_chat).delete(delete_chat))
            .route("/api/chats/{chat_id}/messages", post(send_message))
            .route("/api/chats/{chat_id}/regenerate", post(regenerate));
    }
    router
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(axum::middleware::from_fn_with_state(Arc::new(config.hosts), trusted))
        .with_state(app)
}

async fn not_found() -> Response {
    ApiError::new(404, "Not Found").into_response()
}

async fn method_not_allowed() -> Response {
    ApiError::new(405, "Method Not Allowed").into_response()
}

impl App {
    fn active(&self) -> Option<Arc<dyn Backend>> {
        match &self.registry {
            Some(registry) => registry.engine(),
            None => self.engine.clone(),
        }
    }

    fn require(&self) -> Result<Arc<dyn Backend>, ApiError> {
        self.active().ok_or_else(|| ApiError::new(503, NO_MODEL))
    }

    fn base_settings(&self) -> Settings {
        if let Some(current) = self.active() {
            return current.defaults();
        }
        self.registry.as_ref().map(|registry| registry.defaults()).unwrap_or_default()
    }

    fn recommended_settings(&self) -> Settings {
        let lineup = self.active().and_then(|current| current.info().lineup);
        lineup_defaults(lineup.as_deref())
    }

    fn system(&self) -> String {
        self.system.lock().unwrap().clone()
    }

    fn tool_config(&self) -> ToolConfig {
        self.tools.lock().unwrap().clone()
    }

    fn prepared(&self, current: &Arc<dyn Backend>, messages: &[ChatMessage], settings: Result<Settings, String>, toolbox: Option<&Toolbox>) -> Result<Settings, ApiError> {
        let settings = settings.map_err(|message| ApiError::new(400, message))?;
        let checked = settings.validated(current.info().context_tokens).map_err(|error| ApiError::new(400, failure_text(&error)))?;
        current.fit(messages, &checked, toolbox).map_err(|error| ApiError::new(400, failure_text(&error)))?;
        Ok(checked)
    }

    fn chat_toolbox(&self) -> Option<Toolbox> {
        let config = self.tool_config();
        if tooling::enabled(&config).is_empty() {
            return None;
        }
        tooling::toolbox(&config, None, &[], "").ok()
    }

    fn with_system(&self, mut messages: Vec<ChatMessage>, system: Option<&str>) -> Vec<ChatMessage> {
        let text = match system {
            Some(text) => text.to_string(),
            None => self.system(),
        };
        if !text.trim().is_empty() && messages.first().map(|m| m.role != "system").unwrap_or(true) {
            messages.insert(0, ChatMessage { role: "system".into(), content: text.trim().to_string() });
        }
        messages
    }

    pub fn status(&self) -> Value {
        let current = self.active();
        let settings = self.base_settings();
        let advised = self.recommended_settings();
        let config = self.tool_config();
        let mut recommended = settings_json(&advised);
        let system = if self.registry.as_ref().map(|r| !r.date).unwrap_or(false) { BASE_SYSTEM.to_string() } else { system_for(true) };
        let mut advice = Map::new();
        advice.insert("system".into(), Value::from(system));
        if let Value::Object(fields) = recommended.take() {
            advice.extend(fields);
        }
        let mut payload = json!({
            "status": "ok",
            "ready": current.is_some(),
            "model": Value::Null,
            "device": self.registry.as_ref().map(|r| Value::from(r.device())).unwrap_or(Value::Null),
            "backend": Value::Null,
            "graph": false,
            "speculative": false,
            "cache_mode": Value::Null,
            "context_tokens": 0,
            "system": self.system(),
            "defaults": settings_json(&settings),
            "recommended": Value::Object(advice),
            "tools": {
                "calculator": tooling::calculator_on(&config),
                "clock": tooling::clock_on(&config),
                "max_rounds": tooling::max_rounds(&config),
                "enabled": tooling::enabled(&config),
            },
            "models": self.registry.as_ref().map(|r| r.entries().iter().map(|e| e.as_json()).collect::<Vec<_>>()).unwrap_or_default(),
            "chats": self.store.is_some(),
            "download": self.pull.as_ref().map(|p| p.snapshot()).unwrap_or(Value::Null),
            "catalog": {
                "name": self.pull.as_ref().map(|p| p.name().to_string()).unwrap_or_else(|| DEFAULT_MODEL.to_string()),
                "title": DEFAULT_TITLE,
                "size_mb": DEFAULT_SIZE_MB,
                "folder": user_models_dir().to_string_lossy(),
            },
        });
        if let Some(current) = current {
            let info = current.info();
            payload["model"] = Value::from(info.model_id);
            payload["device"] = Value::from(info.device);
            payload["backend"] = Value::from(info.backend);
            payload["graph"] = Value::from(info.graph);
            payload["speculative"] = Value::from(info.speculative);
            payload["cache_mode"] = Value::from(info.cache_mode);
            payload["context_tokens"] = Value::from(info.context_tokens);
        }
        payload
    }

    fn switched(&self, name: &str) -> Result<Arc<dyn Backend>, ApiError> {
        let Some(registry) = &self.registry else {
            return Err(ApiError::new(404, "this server serves a single model"));
        };
        registry.switch(name).map_err(|error| {
            if let Some(missing) = error.downcast_ref::<NotFound>() {
                ApiError::new(404, missing.to_string())
            } else {
                ApiError::new(400, format!("{name} could not be loaded: {}", failure_text(&error)))
            }
        })
    }

    fn store(&self) -> &Arc<ChatStore> {
        self.store.as_ref().expect("chat routes exist only with a store")
    }

    fn translated(&self, current: &Arc<dyn Backend>, question: &str, language: &str, system: Option<&str>, toolbox: Option<&Toolbox>) -> Option<String> {
        let request = format!("Translate this question into {language}. Reply only with the translation.\n\n{question}");
        let messages = self.with_system(vec![ChatMessage { role: "user".into(), content: request }], system);
        let settings = Settings { max_tokens: TRANSLATION_TOKENS, top_k: 1, ..current.defaults() };
        let toolbox = toolbox.map(|toolbox| Toolbox { max_rounds: 0, ..toolbox.clone() });
        current.aside(&messages, &settings, toolbox.as_ref()).ok().filter(|text| !text.trim().is_empty())
    }

    fn started(&self, current: Arc<dyn Backend>, chat_id: String, mut stored: Vec<StoredMessage>, turn: &Turn) -> Result<Started, ApiError> {
        let info = current.info();
        let settings = checked_settings(&turn.numbers, &current.defaults()).map_err(|message| ApiError::new(400, message))?;
        let settings = settings.validated(info.context_tokens).map_err(|error| ApiError::new(400, failure_text(&error)))?;
        let latest = stored.len() - 1;
        let question = documents::question(&stored[latest].content).to_string();
        let attached = stored.iter().any(|m| m.role == "user" && !documents::attachments(&m.content).0.is_empty());
        let mut toolbox = self.chat_toolbox();
        if let Some(toolbox) = toolbox.as_mut().filter(|_| attached && !documents::tools_may_help(&question)) {
            toolbox.max_rounds = 0;
        }
        let total: usize = stored.iter().map(|m| m.content.len()).sum();
        let mut most = match info.device.as_str() {
            _ if turn.whole && total <= info.context_tokens.saturating_mul(CHARS_PER_TOKEN) => total,
            "cpu" if !turn.whole => CPU_EXCERPT_CHARS,
            _ => EXCERPT_CHARS,
        };
        loop {
            let turns: Vec<documents::Turn> = stored.iter().map(|m| documents::Turn { role: &m.role, content: &m.content, search: m.search.as_deref() }).collect();
            let prompted = documents::prompted(&turns, turn.whole, most);
            if let Some(language) = prompted.foreign {
                let translated = self.translated(&current, &question, language, turn.system.as_deref(), toolbox.as_ref());
                stored[latest].search = Some(translated.unwrap_or_else(|| question.clone()));
                continue;
            }
            let history = self.with_system(prompted.messages, turn.system.as_deref());
            match current.fit(&history, &settings, toolbox.as_ref()) {
                Ok(()) => {
                    let search = stored.swap_remove(latest).search;
                    return Ok(Started { store: self.store().clone(), current, chat_id, messages: history, settings, toolbox, reading: prompted.reading, search, replaces: false });
                }
                Err(_) if attached && most > LEAST_FILE_CHARS => most = (most.min(total) / 4 * 3).clamp(LEAST_FILE_CHARS, EXCERPT_CHARS),
                Err(error) => return Err(ApiError::new(400, failure_text(&error))),
            }
        }
    }

    fn chat_or_404(&self, chat_id: &str) -> Result<crate::store::Chat, ApiError> {
        self.store().get(chat_id).map_err(|error| if is_unknown(&error) { ApiError::new(404, "unknown chat") } else { ApiError::new(500, failure_text(&error)) })
    }
}

fn warm(app: &Shared) {
    let app = app.clone();
    let _ = std::thread::Builder::new().name("ivonar-warm".into()).spawn(move || {
        let Some(current) = app.active() else { return };
        let messages = app.with_system(vec![ChatMessage { role: "user".into(), content: "Hi".into() }], None);
        let toolbox = app.chat_toolbox();
        let mut settings = current.defaults();
        settings.max_tokens = 1;
        let _ = current.run(&messages, &settings, toolbox.as_ref(), &mut |_| true);
    });
}

fn host_of(value: &str) -> &str {
    let rest = value.split("://").nth(1).unwrap_or(value);
    rest.split('/').next().unwrap_or(rest)
}

fn is_local_name(host: &str, allowed: &[String]) -> bool {
    let name = match host.strip_prefix('[').and_then(|rest| rest.split_once(']')) {
        Some((address, _)) => address,
        None => host.split(':').next().unwrap_or(host),
    };
    let name = name.trim_end_matches('.').to_lowercase();
    name.parse::<IpAddr>().is_ok() || !name.contains('.') || LOCAL_NAMES.iter().any(|ending| name.ends_with(ending)) || allowed.iter().any(|known| known.eq_ignore_ascii_case(&name))
}

async fn trusted(State(allowed): State<Arc<Vec<String>>>, request: Request<Body>, next: Next) -> Response {
    let headers = request.headers();
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    if let Some(name) = host.filter(|host| !is_local_name(host, &allowed)) {
        let name = name.split(':').next().unwrap_or(name);
        return ApiError::new(403, format!("requests for {name} are not accepted; start Ivonar with --allow-host {name} to use this name")).into_response();
    }
    let changes = !matches!(*request.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    if changes {
        let origin = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok());
        if let Some(origin) = origin {
            let origin = host_of(origin);
            let name = origin.split(':').next().unwrap_or(origin);
            let proxied = name.contains('.') && name.parse::<IpAddr>().is_err() && allowed.iter().any(|known| known.eq_ignore_ascii_case(name));
            if !proxied && !host.is_some_and(|host| origin.eq_ignore_ascii_case(host)) {
                return ApiError::new(403, "requests from other websites are not accepted").into_response();
            }
        }
    }
    next.run(request).await
}

fn parse_body(body: &Bytes, optional: bool) -> Result<Option<Value>, ApiError> {
    if body.is_empty() {
        if optional {
            return Ok(None);
        }
        let mut errors = Errors::default();
        errors.add("missing", vec![Value::from("body")], "Field required", &Value::Null);
        return Err(ApiError::invalid(errors));
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Null) if optional => Ok(None),
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            let mut errors = Errors::default();
            errors.add("json_invalid", vec![Value::from("body"), Value::from(error.column())], "JSON decode error", &json!({}));
            Err(ApiError::invalid(errors))
        }
    }
}

async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work).await.map_err(|error| ApiError::new(500, error.to_string()))
}

async fn status_route(State(app): State<Shared>) -> Reply {
    let status = blocking(move || app.status()).await?;
    ok(status)
}

async fn update_settings(State(app): State<Shared>, body: Bytes) -> Reply {
    let body = parse_body(&body, false)?.unwrap_or(Value::Null);
    let mut errors = Errors::default();
    let Some(map) = validate::object(&body, &mut errors) else {
        return Err(ApiError::invalid(errors));
    };
    let system = validate::length(validate::string(map, "system", loc(&["system"]), true, &mut errors), 0, Some(4000), loc(&["system"]), &mut errors);
    let temperature = validate::float(map, "temperature", loc(&["temperature"]), true, &mut errors);
    let temperature = validate::at_most(validate::greater_than(temperature, 0.0, loc(&["temperature"]), &mut errors), 5.0, loc(&["temperature"]), &mut errors);
    let top_k = validate::integer(map, "top_k", loc(&["top_k"]), true, &mut errors).map(|v| v as f64);
    let top_k = validate::at_most(validate::at_least(top_k, 0.0, loc(&["top_k"]), &mut errors), 100000.0, loc(&["top_k"]), &mut errors);
    let max_tokens = validate::integer(map, "max_tokens", loc(&["max_tokens"]), true, &mut errors).map(|v| v as f64);
    let max_tokens = validate::greater_than(max_tokens, 0.0, loc(&["max_tokens"]), &mut errors);
    let penalty = validate::float(map, "repetition_penalty", loc(&["repetition_penalty"]), true, &mut errors);
    let penalty = validate::at_most(validate::greater_than(penalty, 0.0, loc(&["repetition_penalty"]), &mut errors), 5.0, loc(&["repetition_penalty"]), &mut errors);
    let ngram = validate::integer(map, "no_repeat_ngram_size", loc(&["no_repeat_ngram_size"]), true, &mut errors).map(|v| v as f64);
    let ngram = validate::at_most(validate::at_least(ngram, 0.0, loc(&["no_repeat_ngram_size"]), &mut errors), 64.0, loc(&["no_repeat_ngram_size"]), &mut errors);
    let calculator = validate::boolean(map, "calculator", loc(&["calculator"]), true, &mut errors);
    let clock = validate::boolean(map, "clock", loc(&["clock"]), true, &mut errors);
    if !errors.is_empty() {
        return Err(ApiError::invalid(errors));
    }
    let given = Given {
        max_tokens: max_tokens.map(|v| v as usize),
        temperature: temperature.map(|v| v as f32),
        top_k: top_k.map(|v| v as usize),
        repetition_penalty: penalty.map(|v| v as f32),
        no_repeat_ngram_size: ngram.map(|v| v as usize),
    };
    let status = blocking(move || -> Result<Value, ApiError> {
        let current = app.active();
        let base = app.base_settings();
        if let Some(text) = system {
            *app.system.lock().unwrap() = text.trim().to_string();
        }
        {
            let mut tools = app.tools.lock().unwrap();
            if let Some(flag) = calculator {
                tooling::set_calculator(&mut tools, flag);
            }
            if let Some(flag) = clock {
                tooling::set_clock(&mut tools, flag);
            }
        }
        if !given.is_empty() {
            let context = current.as_ref().map(|c| c.info().context_tokens).unwrap_or(UNBOUNDED_CONTEXT);
            let checked = given.applied(&base).validated(context).map_err(|error| ApiError::new(400, failure_text(&error)))?;
            if let Some(current) = &current {
                current.set_defaults(checked);
            }
            if let Some(registry) = &app.registry {
                registry.choose(&given, Some(&app.recommended_settings()));
            }
        }
        if let Some(registry) = &app.registry {
            registry.set_system(&app.system());
        }
        Ok(app.status())
    })
    .await??;
    ok(status)
}

async fn download_state(State(app): State<Shared>) -> Reply {
    match &app.pull {
        None => Err(ApiError::new(404, "this server does not download models")),
        Some(pull) => ok(pull.snapshot()),
    }
}

async fn start_download(State(app): State<Shared>) -> Reply {
    let Some(pull) = app.pull.clone() else {
        return Err(ApiError::new(404, "this server does not download models"));
    };
    if app.active().is_some() {
        return Err(ApiError::new(409, "a model is already installed"));
    }
    let state = blocking(move || pull.start()).await?;
    Ok(json_response(StatusCode::ACCEPTED, &state))
}

async fn models(State(app): State<Shared>) -> Reply {
    let data = blocking(move || -> Vec<Value> {
        match &app.registry {
            None => app.active().map(|current| vec![model_card(&current.info().model_id)]).unwrap_or_default(),
            Some(registry) => registry.entries().iter().map(|entry| model_card(&entry.name)).collect(),
        }
    })
    .await?;
    ok(json!({"object": "list", "data": data}))
}

async fn switch_model(State(app): State<Shared>, body: Bytes) -> Reply {
    let body = parse_body(&body, false)?.unwrap_or(Value::Null);
    let mut errors = Errors::default();
    let name = validate::object(&body, &mut errors).and_then(|map| {
        let name = validate::string(map, "name", loc(&["name"]), false, &mut errors);
        if name.is_none() && !map.contains_key("name") {
            errors.add("missing", loc(&["name"]), "Field required", &body);
        }
        validate::length(name, 1, Some(200), loc(&["name"]), &mut errors)
    });
    let Some(name) = name.filter(|_| errors.is_empty()) else {
        return Err(ApiError::invalid(errors));
    };
    if app.registry.is_none() {
        return Err(ApiError::new(404, "this server serves a single model"));
    }
    let status = blocking(move || -> Result<Value, ApiError> {
        app.switched(&name)?;
        if app.warm {
            warm(&app);
        }
        Ok(app.status())
    })
    .await??;
    ok(status)
}

async fn extract_file(request: Request<Body>) -> Response {
    let name = crate::extract::file_name(request.headers().get("x-filename").and_then(|v| v.to_str().ok()).unwrap_or(""));
    let outcome = match axum::body::to_bytes(request.into_body(), crate::extract::MAX_BYTES).await {
        Ok(bytes) => tokio::task::spawn_blocking(move || crate::extract::extract(&name, &bytes)).await.unwrap_or_else(|_| Err(crate::extract::Failure { status: 500, message: "The file could not be read.".into() })),
        Err(_) => Err(crate::extract::Failure { status: 413, message: "The file is larger than 20 MB.".into() }),
    };
    match outcome {
        Ok(file) => json_response(StatusCode::OK, &json!({"name": file.name, "text": file.text, "chars": file.chars, "truncated": file.truncated})),
        Err(failure) => json_response(StatusCode::from_u16(failure.status).unwrap_or(StatusCode::UNPROCESSABLE_ENTITY), &json!({"error": failure.message})),
    }
}

async fn index() -> Response {
    let mut response = Response::new(Body::from(INDEX_HTML));
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
    response
}

async fn logo() -> Response {
    let mut response = Response::new(Body::from(LOGO_PNG));
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("max-age=86400"));
    response
}

fn event_stream(rx: tokio::sync::mpsc::UnboundedReceiver<String>) -> Response {
    let stream = UnboundedReceiverStream::new(rx).map(Ok::<String, Infallible>);
    let mut response = Response::new(Body::from_stream(stream));
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("X-Accel-Buffering", HeaderValue::from_static("no"));
    response
}

fn final_call(calls: &[ToolCall], toolbox: &Toolbox) -> Option<usize> {
    calls.iter().position(|call| call.error.is_none() && tooling::is_final(toolbox, &call.name))
}

fn visible_delta(event: &RunEvent, visible: &mut VisibleText, toolbox: &Toolbox) -> String {
    match event {
        RunEvent::Delta(delta) => visible.feed(delta),
        RunEvent::ToolCalls { calls, pending, .. } => {
            let mut shown = visible.next_round();
            if let Some(index) = final_call(calls, toolbox) {
                if !*pending {
                    shown.push_str(&visible.add(&tooling::final_answer_text(&calls[index])));
                }
            }
            shown
        }
        _ => String::new(),
    }
}

async fn chat_completions(State(app): State<Shared>, body: Bytes) -> Reply {
    let body = parse_body(&body, false)?.unwrap_or(Value::Null);
    let request = parse_completion(&body).map_err(ApiError::invalid)?;
    let streaming = request.stream;
    let prepared = blocking(move || -> Result<_, ApiError> {
        let mut current = app.require()?;
        let mut known: Vec<String> = app.registry.as_ref().map(|r| r.entries().into_iter().map(|e| e.name).collect()).unwrap_or_default();
        known.push(current.info().model_id);
        if let Some(model) = &request.model {
            if !known.contains(model) {
                return Err(ApiError::new(404, format!("unknown model: {model}")));
            }
            if let Some(registry) = &app.registry {
                if registry.current().as_deref() != Some(model.as_str()) {
                    current = app.switched(model)?;
                }
            }
        }
        let messages = app.with_system(request.rendered_messages(), None);
        let toolbox = tooling::toolbox(&app.tool_config(), Some(&request.builtin()), &request.client_tools(), &request.tool_prefix()).map_err(|message| ApiError::new(400, message))?;
        let toolbox = if tooling::active(&toolbox) { Some(toolbox) } else { None };
        let settings = app.prepared(&current, &messages, request.settings(&current.defaults()), toolbox.as_ref())?;
        Ok((current, messages, settings, toolbox))
    })
    .await??;
    let (current, messages, settings, toolbox) = prepared;
    let request_id = completion_id();
    let model_id = current.info().model_id;
    if streaming {
        let (tx, rx) = unbounded_channel();
        std::thread::spawn(move || stream_chunks(current, tx, request_id, model_id, messages, settings, toolbox));
        return Ok(event_stream(rx));
    }
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _hangup = Hangup(gone.clone());
    let payload = blocking(move || -> Result<Value, ApiError> {
        let alive = || !gone.load(std::sync::atomic::Ordering::Relaxed);
        match &toolbox {
            None => {
                let result = current.stream(&messages, &settings, true, &mut |_| alive()).map_err(|error| ApiError::new(500, failure_text(&error)))?;
                Ok(completion_payload(&request_id, &model_id, &result, None, &[]))
            }
            Some(toolbox) => {
                let mut visible = VisibleText::new();
                let run = current
                    .run(&messages, &settings, Some(toolbox), &mut |event| {
                        visible_delta(&event, &mut visible, toolbox);
                        alive()
                    })
                    .map_err(|error| ApiError::new(500, failure_text(&error)))?;
                visible.next_round();
                let shown = visible.shown.trim().to_string();
                Ok(completion_payload(&request_id, &model_id, &run.result, Some(&shown), &run.tool_calls))
            }
        }
    })
    .await??;
    ok(payload)
}

struct Hangup(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Hangup {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn stream_chunks(current: Arc<dyn Backend>, tx: UnboundedSender<String>, request_id: String, model_id: String, messages: Vec<ChatMessage>, settings: Settings, toolbox: Option<Toolbox>) {
    let created = now_seconds();
    let chunk = |delta: Value, finish: Option<&str>| sse(&chunk_payload(&request_id, &model_id, created, delta, finish));
    if tx.send(chunk(json!({"role": "assistant", "content": ""}), None)).is_err() {
        return;
    }
    let say = |text: &str| if text.is_empty() { !tx.is_closed() } else { tx.send(chunk(json!({"content": text}), None)).is_ok() };
    let outcome = match &toolbox {
        None => current.stream(&messages, &settings, false, &mut |delta| say(delta)).map(|result| (result, Vec::new())),
        Some(toolbox) => {
            let mut visible = VisibleText::new();
            let run = current.run(&messages, &settings, Some(toolbox), &mut |event| {
                say(&visible_delta(&event, &mut visible, toolbox))
            });
            let rest = visible.next_round();
            if !rest.is_empty() && run.is_ok() {
                let _ = tx.send(chunk(json!({"content": rest}), None));
            }
            run.map(|run| (run.result, run.tool_calls))
        }
    };
    let (result, tool_calls) = match outcome {
        Ok(found) => found,
        Err(error) => {
            let _ = tx.send(sse(&json!({"error": {"message": failure_text(&error), "type": "server_error"}})));
            let _ = tx.send("data: [DONE]\n\n".to_string());
            return;
        }
    };
    if toolbox.is_some() && !tool_calls.is_empty() {
        let _ = tx.send(chunk(json!({"tool_calls": tool_call_deltas(&tool_calls)}), None));
    }
    let _ = tx.send(chunk(json!({}), Some(&result.finish_reason)));
    let _ = tx.send("data: [DONE]\n\n".to_string());
}

async fn list_chats(State(app): State<Shared>) -> Reply {
    let chats = blocking(move || app.store().list()).await?.map_err(|error| ApiError::new(500, failure_text(&error)))?;
    ok(json!({"chats": chats}))
}

async fn create_chat(State(app): State<Shared>, body: Bytes) -> Reply {
    let body = parse_body(&body, true)?;
    let mut title = NEW_CHAT.to_string();
    if let Some(body) = body {
        let mut errors = Errors::default();
        if let Some(map) = validate::object(&body, &mut errors) {
            if let Some(given) = validate::string(map, "title", loc(&["title"]), false, &mut errors) {
                title = given;
            }
        }
        if !errors.is_empty() {
            return Err(ApiError::invalid(errors));
        }
    }
    let chat = blocking(move || app.store().create(&title)).await?.map_err(|error| ApiError::new(500, failure_text(&error)))?;
    Ok(json_response(StatusCode::CREATED, &chat.summary()))
}

fn final_answer_of(text: &str) -> Option<String> {
    let only = tooling::final_only();
    for call in tooling::parse_tool_calls(text) {
        let prepared = tooling::prepare(&only, call);
        if prepared.error.is_none() && tooling::is_final(&only, &prepared.name) {
            return Some(tooling::final_answer_text(&prepared));
        }
    }
    None
}

pub fn shown_messages(messages: &[StoredMessage]) -> Vec<Value> {
    let mut shown = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let mut entry = json!({"role": message.role, "content": message.content});
        let following = messages.get(index + 1).map(|next| next.role.as_str());
        if message.role == "assistant" && following != Some("tool") {
            if let Some(answer) = final_answer_of(&message.content) {
                entry["answer"] = Value::from(answer);
            }
        }
        shown.push(entry);
    }
    shown
}

async fn get_chat(State(app): State<Shared>, UrlPath(chat_id): UrlPath<String>) -> Reply {
    let payload = blocking(move || -> Result<Value, ApiError> {
        let chat = app.chat_or_404(&chat_id)?;
        let mut payload = chat.summary();
        payload["messages"] = Value::Array(shown_messages(&chat.messages));
        Ok(payload)
    })
    .await??;
    ok(payload)
}

async fn rename_chat(State(app): State<Shared>, UrlPath(chat_id): UrlPath<String>, body: Bytes) -> Reply {
    let body = parse_body(&body, false)?.unwrap_or(Value::Null);
    let mut errors = Errors::default();
    let title = validate::object(&body, &mut errors).and_then(|map| {
        let title = validate::string(map, "title", loc(&["title"]), false, &mut errors);
        if title.is_none() && !map.contains_key("title") {
            errors.add("missing", loc(&["title"]), "Field required", &body);
        }
        validate::length(title, 1, Some(120), loc(&["title"]), &mut errors)
    });
    let Some(title) = title.filter(|_| errors.is_empty()) else {
        return Err(ApiError::invalid(errors));
    };
    let payload = blocking(move || -> Result<Value, ApiError> {
        app.chat_or_404(&chat_id)?;
        let chat = app.store().rename(&chat_id, &title).map_err(|error| ApiError::new(500, failure_text(&error)))?;
        Ok(chat.summary())
    })
    .await??;
    ok(payload)
}

async fn delete_chat(State(app): State<Shared>, UrlPath(chat_id): UrlPath<String>) -> Reply {
    blocking(move || -> Result<(), ApiError> {
        app.chat_or_404(&chat_id)?;
        app.store().delete(&chat_id).map_err(|error| ApiError::new(500, failure_text(&error)))
    })
    .await??;
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::NO_CONTENT;
    Ok(response)
}

const REGENERATE_TOP_K: usize = 8;

#[derive(Default)]
struct Turn {
    system: Option<String>,
    numbers: Numbers,
    whole: bool,
}

fn parse_turn(body: Option<&Value>, need_content: bool) -> Result<(Turn, Option<String>), ApiError> {
    let mut errors = Errors::default();
    let mut turn = Turn::default();
    let mut content = None;
    if let Some(body) = body {
        if let Some(map) = validate::object(body, &mut errors) {
            turn.system = validate::string(map, "system", loc(&["system"]), true, &mut errors);
            turn.numbers.temperature = validate::float(map, "temperature", loc(&["temperature"]), true, &mut errors);
            turn.numbers.top_k = validate::integer(map, "top_k", loc(&["top_k"]), true, &mut errors);
            turn.numbers.max_tokens = validate::integer(map, "max_tokens", loc(&["max_tokens"]), true, &mut errors);
            turn.numbers.repetition_penalty = validate::float(map, "repetition_penalty", loc(&["repetition_penalty"]), true, &mut errors);
            turn.numbers.no_repeat_ngram_size = validate::integer(map, "no_repeat_ngram_size", loc(&["no_repeat_ngram_size"]), true, &mut errors);
            turn.whole = validate::boolean(map, "whole", loc(&["whole"]), true, &mut errors).unwrap_or(false);
            if need_content {
                let text = validate::string(map, "content", loc(&["content"]), false, &mut errors);
                if text.is_none() && !map.contains_key("content") {
                    errors.add("missing", loc(&["content"]), "Field required", body);
                }
                content = validate::length(text, 1, None, loc(&["content"]), &mut errors);
            }
        }
    }
    if errors.is_empty() {
        Ok((turn, content))
    } else {
        Err(ApiError::invalid(errors))
    }
}

async fn send_message(State(app): State<Shared>, UrlPath(chat_id): UrlPath<String>, body: Bytes) -> Reply {
    let body = parse_body(&body, false)?;
    let (turn, content) = parse_turn(body.as_ref(), true)?;
    let content = content.unwrap_or_default();
    let started = blocking(move || -> Result<_, ApiError> {
        let chat = app.chat_or_404(&chat_id)?;
        let current = app.require()?;
        let mut messages = chat.messages;
        messages.push(StoredMessage::new("user", &content));
        let started = app.started(current, chat_id, messages, &turn)?;
        app.store().add(&started.chat_id, StoredMessage { search: started.search.clone(), ..StoredMessage::new("user", &content) }).map_err(|error| ApiError::new(500, failure_text(&error)))?;
        Ok(started)
    })
    .await??;
    Ok(stream_answer(started))
}

async fn regenerate(State(app): State<Shared>, UrlPath(chat_id): UrlPath<String>, body: Bytes) -> Reply {
    let body = parse_body(&body, true)?;
    let (turn, _) = parse_turn(body.as_ref(), false)?;
    let started = blocking(move || -> Result<_, ApiError> {
        let chat = app.chat_or_404(&chat_id)?;
        let current = app.require()?;
        let mut messages = chat.messages;
        while messages.last().map(|m| m.role == "assistant" || m.role == "tool").unwrap_or(false) {
            messages.pop();
        }
        if messages.is_empty() {
            return Err(ApiError::new(409, "there is no message to answer again"));
        }
        let mut started = app.started(current, chat_id, messages, &turn)?;
        if started.settings.top_k == 1 && !turn.whole {
            started.settings.top_k = REGENERATE_TOP_K;
        }
        started.replaces = true;
        Ok(started)
    })
    .await??;
    Ok(stream_answer(started))
}

struct Started {
    store: Arc<ChatStore>,
    current: Arc<dyn Backend>,
    chat_id: String,
    messages: Vec<ChatMessage>,
    settings: Settings,
    toolbox: Option<Toolbox>,
    reading: Option<Reading>,
    search: Option<String>,
    replaces: bool,
}

fn stream_answer(started: Started) -> Response {
    let (tx, rx) = unbounded_channel();
    std::thread::spawn(move || stream_turn(started, tx));
    event_stream(rx)
}

fn stream_turn(started: Started, tx: UnboundedSender<String>) {
    let Started { store, current, chat_id, messages, settings, toolbox, reading, search, mut replaces } = started;
    let mut save = |role: &str, content: &str| {
        if std::mem::take(&mut replaces) {
            let _ = store.drop_answer(&chat_id, search.clone());
        }
        let _ = store.append(&chat_id, role, content);
    };
    let mut pieces: Vec<String> = Vec::new();
    let outcome = current.run(&messages, &settings, toolbox.as_ref(), &mut |event| match event {
        RunEvent::Reading { done, total } => tx.send(sse(&json!({"reading": {"done": done, "total": total}}))).is_ok(),
        RunEvent::Delta(delta) => {
            pieces.push(delta.clone());
            tx.send(sse(&json!({"delta": delta}))).is_ok()
        }
        RunEvent::ToolCalls { calls, text, pending } => {
            pieces.clear();
            save("assistant", &text);
            let ending = match &toolbox {
                Some(toolbox) if !pending => final_call(&calls, toolbox),
                _ => None,
            };
            let mut open = true;
            for (index, call) in calls.iter().enumerate() {
                let final_tool = toolbox.as_ref().map(|t| tooling::is_final(t, &call.name)).unwrap_or(false);
                let mut shown = json!({
                    "id": call.id,
                    "name": call.name,
                    "arguments": tooling::arguments_value(call),
                    "error": call.error,
                    "final": final_tool,
                });
                if ending == Some(index) {
                    shown["answer"] = Value::from(tooling::final_answer_text(call));
                }
                open = tx.send(sse(&json!({"tool_call": shown}))).is_ok() && open;
            }
            open
        }
        RunEvent::ToolResult { call, content } => {
            save("tool", &content);
            tx.send(sse(&json!({"tool_result": {"id": call.id, "name": call.name, "content": content}}))).is_ok()
        }
    });
    let answer = literal_reasoning_delimiters(&pieces.concat());
    if !answer.trim().is_empty() {
        save("assistant", &answer);
    }
    let run = match outcome {
        Ok(run) => run,
        Err(error) => {
            let _ = tx.send(sse(&json!({"error": failure_text(&error)})));
            return;
        }
    };
    let result = &run.result;
    let _ = tx.send(sse(&json!({
        "done": true,
        "finish_reason": result.finish_reason,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "context_tokens": current.info().context_tokens,
        "dropped_messages": result.dropped_messages,
        "seconds": rounded(result.seconds, 2),
        "tokens_per_second": rounded(tokens_per_second(result), 1),
        "first_token_seconds": rounded(result.first_token_seconds, 3),
        "decode_tokens_per_second": rounded(decode_tokens_per_second(result), 1),
        "rounds": run.rounds,
        "read": reading.map(|reading| match reading {
            Reading::Everything => "everything",
            Reading::Excerpt => "excerpt",
            Reading::Passages => "passages",
            Reading::Nothing => "nothing",
        }),
    })));
}
