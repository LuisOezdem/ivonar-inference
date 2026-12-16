use crate::backend::{decode_tokens_per_second, tokens_per_second, Backend, RunEvent};
use crate::download::{pull_model, FetchModel, Progress, PullJob, DEFAULT_MODEL, DEFAULT_SIZE_MB, DEFAULT_TITLE};
use crate::protocol::{checked_settings, Numbers};
use crate::paths::{available_models, ivonar_home, resolve_model_path, user_models_dir};
use crate::registry::{Loader, ModelRegistry, RegistryOptions};
use crate::server::{create_app, AppConfig};
use crate::settings::{settings_line, Chosen, Given};
use crate::store::ChatStore;
use crate::tooling::{self, ToolConfig, Toolbox, VisibleText};
use anyhow::{anyhow, Result};
use clap::{Args, Subcommand};
use ivonar_engine::clock::{fill_date, Now};
use ivonar_engine::{ChatMessage, Settings};
use std::io::{BufRead, IsTerminal, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const PORT_ATTEMPTS: u16 = 20;
pub const CACHE_MODES: [&str; 3] = ["full", "latent", "latent8"];
pub const DEFAULT_CACHE_MODE: &str = "latent8";
pub const DEFAULT_PROMPT: &str = "Explain how a car engine works and why oil matters.";
pub const DEFAULT_TOOL_ROUNDS: usize = 5;

#[derive(Args, Clone, Debug, Default)]
pub struct ModelArgs {
    #[arg(long, help = "Model file, a folder holding one, or the name of an installed model. Without it an installed Ivonar Mini is used, otherwise the first installed model.")]
    pub model: Option<String>,
    #[arg(long, help = "tokenizer.json; defaults to the file next to the model.")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "auto", help = "auto, cpu or cuda.")]
    pub device: String,
    #[arg(long, help = "Run the decode step eagerly instead of replaying it as CUDA graphs.")]
    pub no_graph: bool,
    #[arg(long, help = "Use the torch decoder instead of the ternary CUDA kernels.")]
    pub no_kernels: bool,
    #[arg(long, help = "Decode one token per step even where the model's draft head could speculate.")]
    pub no_speculation: bool,
    #[arg(long, default_value = DEFAULT_CACHE_MODE, value_parser = CACHE_MODES, help = "What the GPU kernels cache per position: latent keeps the INT8 latent and the float16 rotary keys, latent8 also keeps the rotary keys as INT8 codes with float16 group scales, full keeps every head's key and value.")]
    pub cache_mode: String,
    #[arg(long, allow_hyphen_values = true, help = "System message placed before every conversation. Pass an empty string to send none. The default asks for answers with the important details and ends with the current date and time.")]
    pub system: Option<String>,
    #[arg(long, help = "Leave the line with the current date and time out of the default system message.")]
    pub no_date: bool,
    #[arg(long, help = "Answer tokens (default 1024 for Ivonar Mini, 512 for other models).")]
    pub max_tokens: Option<usize>,
    #[arg(long, help = "Sampling temperature (default 0.7 for Ivonar Mini, 0.5 for other models).")]
    pub temperature: Option<f32>,
    #[arg(long, help = "Sample from the k likeliest tokens (default 1 for Ivonar Mini, which answers greedily so the temperature has no effect until top-k is raised; 40 for other models).")]
    pub top_k: Option<usize>,
    #[arg(long, help = "Default 1.1 for Ivonar Mini, 1.15 for other models.")]
    pub repetition_penalty: Option<f32>,
    #[arg(long, help = "Forbid any run of this many tokens from appearing twice in an answer; 0, the default, turns it off.")]
    pub no_repeat_ngram: Option<usize>,
}

#[derive(Args, Clone, Debug)]
pub struct ToolArgs {
    #[arg(long, help = "Do not offer the calculator tool to the model.")]
    pub no_calculator: bool,
    #[arg(long, help = "Do not offer the get_current_datetime tool to the model.")]
    pub no_datetime: bool,
    #[arg(long, default_value_t = DEFAULT_TOOL_ROUNDS, help = "Rounds of tool calls one answer may run before it must answer (default 5).")]
    pub max_tool_rounds: usize,
}

impl Default for ToolArgs {
    fn default() -> Self {
        Self { no_calculator: false, no_datetime: false, max_tool_rounds: DEFAULT_TOOL_ROUNDS }
    }
}

#[derive(Args, Clone, Debug)]
pub struct ServeArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 8000, help = "Preferred port; the next free one is used if busy.")]
    pub port: u16,
    #[arg(long, value_name = "NAME", help = "Accept requests for this host name, for example behind a reverse proxy; may be given more than once. Addresses and names of the local network always work.")]
    pub allow_host: Vec<String>,
    #[arg(long, help = "Do not open the chat page in a browser.")]
    pub no_browser: bool,
    #[arg(long, help = "Directory that keeps the chat history of the web page (default ~/.ivonar/chats).")]
    pub data_dir: Option<PathBuf>,
    #[command(flatten)]
    pub tools: ToolArgs,
}

#[derive(Args, Clone, Debug, Default)]
pub struct ChatArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(flatten)]
    pub tools: ToolArgs,
}

#[derive(Args, Clone, Debug)]
pub struct PullArgs {
    #[arg(default_value = DEFAULT_MODEL, help = "Release name on Hugging Face; by default the current Ivonar release.")]
    pub model: String,
    #[arg(long, help = "Hugging Face repository; by default Ivonar/<model>.")]
    pub repo: Option<String>,
}

#[derive(Args, Clone, Debug)]
pub struct VerifyArgs {
    #[arg(long, help = "Model file, folder, or installed model name; optional with one model.")]
    pub model: Option<String>,
    #[arg(long, help = "tokenizer.json; defaults to the file next to the model.")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "auto", help = "auto, cpu or cuda.")]
    pub device: String,
    #[arg(long, help = "Check the eager decoder instead of the graphs.")]
    pub no_graph: bool,
    #[arg(long, help = "Check the torch decoder instead of the ternary kernels.")]
    pub no_kernels: bool,
    #[arg(long, default_value = DEFAULT_CACHE_MODE, value_parser = CACHE_MODES)]
    pub cache_mode: String,
}

#[derive(Args, Clone, Debug)]
pub struct BenchArgs {
    #[command(flatten)]
    pub model: ModelArgs,
    #[arg(long, default_value_t = 256, help = "Decode steps to time.")]
    pub tokens: usize,
    #[arg(long, default_value = DEFAULT_PROMPT, help = "Prompt to time.")]
    pub prompt: String,
}

#[derive(Subcommand, Clone, Debug)]
pub enum Command {
    #[command(about = "Start the chat page and the OpenAI-compatible API.")]
    Serve(ServeArgs),
    #[command(about = "Chat in the terminal.")]
    Chat(ChatArgs),
    #[command(about = "List the installed models.")]
    Models,
    #[command(about = "Download a model release from Hugging Face.")]
    Pull(PullArgs),
    #[command(about = "Compare the served decoder against the single-precision reference on a fixed answer.")]
    Verify(VerifyArgs),
    #[command(about = "Measure prefill and decode speed of the served decoder.")]
    Bench(BenchArgs),
}

pub type Verifier = dyn Fn(&VerifyArgs, &Path) -> Result<(Vec<String>, bool)>;

pub struct Runtime {
    pub loader: Arc<Loader>,
    pub fetch: Arc<FetchModel>,
    pub verify: Option<Box<Verifier>>,
}

impl Runtime {
    pub fn with_loader(loader: Arc<Loader>) -> Self {
        Self { loader, fetch: Arc::new(|name: &str, repo: Option<&str>, progress: Progress| pull_model(name, repo, Some(progress))), verify: None }
    }
}

pub struct Console<'a> {
    pub input: &'a mut dyn BufRead,
    pub out: &'a mut dyn Write,
    pub live: bool,
}

impl Console<'_> {
    pub fn say(&mut self, text: &str) {
        let _ = writeln!(self.out, "{text}");
        let _ = self.out.flush();
    }

    pub fn show(&mut self, text: &str) {
        let _ = write!(self.out, "{text}");
        let _ = self.out.flush();
    }

    fn read_line(&mut self) -> Option<String> {
        self.show("\nuser> ");
        let mut raw = Vec::new();
        match self.input.read_until(b'\n', &mut raw) {
            Ok(0) | Err(_) => {
                self.say("");
                None
            }
            Ok(_) => Some(repair_input(&raw).trim().to_string()),
        }
    }
}

pub fn repair_input(raw: &[u8]) -> String {
    match std::str::from_utf8(raw) {
        Ok(text) => text.to_string(),
        Err(_) => raw.iter().map(|byte| cp1252(*byte)).collect(),
    }
}

fn cp1252(byte: u8) -> char {
    const HIGH: [char; 32] = [
        '\u{20ac}', '\u{fffd}', '\u{201a}', '\u{0192}', '\u{201e}', '\u{2026}', '\u{2020}', '\u{2021}', '\u{02c6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{fffd}', '\u{017d}', '\u{fffd}',
        '\u{fffd}', '\u{2018}', '\u{2019}', '\u{201c}', '\u{201d}', '\u{2022}', '\u{2013}', '\u{2014}', '\u{02dc}', '\u{2122}', '\u{0161}', '\u{203a}', '\u{0153}', '\u{fffd}', '\u{017e}', '\u{0178}',
    ];
    if (0x80..0xa0).contains(&byte) {
        HIGH[(byte - 0x80) as usize]
    } else {
        byte as char
    }
}

pub fn tool_config(args: &ToolArgs) -> ToolConfig {
    tooling::config(!args.no_calculator, !args.no_datetime, args.max_tool_rounds)
}

pub fn tools_line(tools: &ToolConfig) -> String {
    let enabled = tooling::enabled(tools);
    let shown = if enabled.is_empty() { "none".to_string() } else { enabled.join(", ") };
    format!("[INFO] Tools: {shown}")
}

pub fn given_settings(args: &ModelArgs) -> Given {
    Given {
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_k: args.top_k,
        repetition_penalty: args.repetition_penalty,
        no_repeat_ngram_size: args.no_repeat_ngram,
    }
}

pub fn requested_settings(args: &ModelArgs) -> Settings {
    given_settings(args).applied(&Settings::default())
}

fn python_bool(flag: bool) -> &'static str {
    if flag {
        "True"
    } else {
        "False"
    }
}

pub fn build_registry(args: &ModelArgs, loader: Arc<Loader>, root: Option<PathBuf>) -> (ModelRegistry, Option<String>, Result<()>) {
    let chosen: Chosen = given_settings(args).names().into_iter().map(str::to_string).collect();
    let registry = ModelRegistry::new(
        RegistryOptions {
            root,
            device: args.device.trim().to_lowercase(),
            graph: !args.no_graph,
            kernels: !args.no_kernels,
            speculative: !args.no_speculation,
            cache_mode: args.cache_mode.clone(),
            date: !args.no_date,
            defaults: Some(requested_settings(args)),
            chosen: Some(chosen),
            system: args.system.clone(),
        },
        loader,
    );
    if args.model.is_none() && !registry.installed() {
        return (registry, None, Ok(()));
    }
    let target = match resolve_model_path(args.model.as_deref(), Some(&registry.root)) {
        Ok(target) => target,
        Err(error) => {
            if args.model.is_some() {
                return (registry, None, Err(error.into()));
            }
            let text = error.to_string();
            return (registry, Some(text), Ok(()));
        }
    };
    match registry.load(&target, args.tokenizer.as_deref()) {
        Ok(_) => (registry, None, Ok(())),
        Err(error) => {
            if args.model.is_some() {
                return (registry, None, Err(error));
            }
            let text = error.to_string();
            (registry, Some(if text.is_empty() { "Error".into() } else { text }), Ok(()))
        }
    }
}

pub fn report(registry: &ModelRegistry, console: &mut Console) {
    let Some(engine) = registry.engine() else {
        return;
    };
    let info = engine.info();
    for note in registry.notes() {
        console.say(&format!("[WARN] {note}"));
    }
    let stage = if info.stage.is_empty() { "None".to_string() } else { info.stage.clone() };
    console.say(&format!(
        "[INFO] {}: stage={stage} step={} context={} device={} backend={} graph={} speculative={} cache={}",
        registry.current().unwrap_or_default(),
        info.step,
        info.context_tokens,
        info.device,
        info.backend,
        python_bool(info.graph),
        python_bool(info.speculative),
        info.cache_mode
    ));
    for note in &info.notes {
        console.say(&format!("[WARN] {note}"));
    }
    if let Some(note) = &info.cache_note {
        console.say(&format!("[INFO] {note}"));
    }
    let others: Vec<String> = registry.entries().into_iter().filter(|entry| !entry.loaded).map(|entry| entry.name).collect();
    if !others.is_empty() {
        console.say(&format!("[INFO] also installed: {} (switch with /model, or in the app)", others.join(", ")));
    }
}

pub fn download(name: &str, repo: Option<&str>, fetch: &FetchModel, console: &mut Console) -> Result<PathBuf> {
    let shown = if name == DEFAULT_MODEL && repo.is_none() { DEFAULT_TITLE } else { name };
    console.say(&format!("[INFO] Downloading {shown} from Hugging Face into {}", user_models_dir().display()));
    let live = console.live;
    let mut fetched = false;
    let folder = {
        let out = &mut *console.out;
        let mut show = |_file: &str, done: u64, total: u64| {
            fetched = true;
            if live {
                let amount = if total > 0 {
                    format!("{:5.1} of {:.1} MB", done as f64 / 1e6, total as f64 / 1e6)
                } else {
                    format!("{:5.1} MB", done as f64 / 1e6)
                };
                let _ = write!(out, "\r  {amount}");
                let _ = out.flush();
            }
        };
        fetch(name, repo, &mut show)?
    };
    if live && fetched {
        console.say("");
    }
    if fetched {
        console.say(&format!("[INFO] Saved to {}", folder.display()));
    } else {
        console.say(&format!("[INFO] Already up to date in {}; every file matches its published checksum", folder.display()));
    }
    Ok(folder)
}

pub fn free_port(host: &str, preferred: u16) -> Result<(TcpListener, u16)> {
    let last = preferred.saturating_add(PORT_ATTEMPTS - 1);
    for port in preferred..=last {
        if let Ok(listener) = TcpListener::bind((host, port)) {
            return Ok((listener, port));
        }
    }
    Err(anyhow!("no free port between {preferred} and {last}"))
}

pub fn open_browser(url: &str) {
    #[cfg(windows)]
    let result = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let result = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let result = std::process::Command::new("xdg-open").arg(url).spawn();
    let _ = result;
}

fn open_when_ready(url: String) {
    let _ = std::thread::Builder::new().name("ivonar-browser".into()).spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(60);
        let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(1)).build();
        while Instant::now() < deadline {
            if agent.get(&format!("{url}health")).call().is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        open_browser(&url);
    });
}

pub fn serve(args: &ServeArgs, runtime: &Runtime, console: &mut Console) -> Result<i32> {
    let tools = tool_config(&args.tools);
    let (registry, failure, loaded) = build_registry(&args.model, runtime.loader.clone(), None);
    loaded?;
    if failure.is_none() {
        report(&registry, console);
    }
    let registry = Arc::new(registry);
    let data_dir = args.data_dir.clone().unwrap_or_else(|| ivonar_home().join("chats"));
    let store = Arc::new(ChatStore::new(&data_dir)?);
    let installed = registry.clone();
    let loading = registry.clone();
    let pull = Arc::new(PullJob::new(
        Arc::new(move || installed.installed()),
        Arc::new(move |folder: Option<&Path>| loading.load_first(folder).map(|_| ())),
        Some(runtime.fetch.clone()),
    ));
    if let Some(failure) = &failure {
        console.say(&format!("[WARN] The installed model could not be loaded: {failure}"));
        pull.fail(failure);
    }
    let app = create_app(AppConfig {
        engine: registry.engine(),
        default_system: Some(registry.system()),
        store: Some(store.clone()),
        registry: Some(registry.clone()),
        pull: Some(pull),
        tools: Some(tools.clone()),
        warm: true,
        hosts: args.allow_host.iter().chain([&args.host]).cloned().collect(),
    });
    let (listener, port) = free_port(&args.host, args.port)?;
    let shown = if args.host == "0.0.0.0" || args.host == "::" { "127.0.0.1" } else { args.host.as_str() };
    let url = format!("http://{shown}:{port}/");
    if port != args.port {
        console.say(&format!("[INFO] Port {} is busy, using {port}", args.port));
    }
    if !registry.ready() && failure.is_none() {
        console.say(&format!("[INFO] No model is installed yet; the page offers to download {DEFAULT_TITLE} (about {DEFAULT_SIZE_MB} MB)"));
    }
    console.say(&tools_line(&tools));
    console.say(&format!("[INFO] Ivonar is running at {url} (API under /v1, chats in {}); press Ctrl+C to stop", store.root.display()));
    if !args.no_browser {
        open_when_ready(url);
    }
    listener.set_nonblocking(true)?;
    let tokio_runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let served = tokio_runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        tokio::select! {
            served = axum::serve(listener, app) => served.map_err(anyhow::Error::from),
            _ = tokio::signal::ctrl_c() => Ok(()),
        }
    });
    tokio_runtime.shutdown_timeout(Duration::from_millis(200));
    served?;
    Ok(0)
}

pub const HELP: &str = "commands:
  /help              show this list
  /new               start a new conversation
  /system [text]     show or set the system message, /system off removes it
  /models            list the installed models
  /model <name>      switch to another model
  /set k=v ...       change temperature, top_k, max_tokens, repetition_penalty, no_repeat_ngram_size
  /stats             show the current settings
  /exit              quit";

pub fn setup_help() -> String {
    format!("commands:\n  /download          download {DEFAULT_TITLE} (about {DEFAULT_SIZE_MB} MB) and start chatting\n  /exit              quit")
}

pub fn apply_set(engine: &dyn Backend, assignments: &[&str]) -> String {
    let mut numbers = Numbers::default();
    for item in assignments {
        let (key, raw) = item.split_once('=').unwrap_or((item, ""));
        let key = key.trim();
        let floats = ["temperature", "repetition_penalty"];
        let integers = ["top_k", "max_tokens", "no_repeat_ngram_size"];
        if raw.is_empty() || !(floats.contains(&key) || integers.contains(&key)) {
            return format!("unknown setting: {item}");
        }
        if floats.contains(&key) {
            let Ok(value) = raw.trim().parse::<f64>() else {
                return format!("{key} needs a float value");
            };
            if key == "temperature" {
                numbers.temperature = Some(value);
            } else {
                numbers.repetition_penalty = Some(value);
            }
        } else {
            let Ok(value) = raw.trim().parse::<i64>() else {
                return format!("{key} needs a int value");
            };
            match key {
                "top_k" => numbers.top_k = Some(value),
                "max_tokens" => numbers.max_tokens = Some(value),
                _ => numbers.no_repeat_ngram_size = Some(value),
            }
        }
    }
    let checked = checked_settings(&numbers, &engine.defaults()).map_err(anyhow::Error::msg).and_then(|settings| settings.validated(engine.info().context_tokens));
    match checked {
        Ok(checked) => {
            engine.set_defaults(checked);
            settings_line(&engine.defaults())
        }
        Err(error) => error.to_string(),
    }
}

fn load_model(registry: &ModelRegistry, folder: Option<&Path>, console: &mut Console) -> bool {
    console.say("[INFO] Preparing the model; the first start also compiles the GPU kernels");
    if let Err(error) = registry.load_first(folder) {
        console.say(&format!("[ERROR] {error}"));
        return false;
    }
    report(registry, console);
    true
}

fn setup_chat(registry: &ModelRegistry, runtime: &Runtime, console: &mut Console) -> (bool, Option<String>) {
    console.say(&format!(
        "[INFO] No model is installed yet. Type /download to get {DEFAULT_TITLE} (about {DEFAULT_SIZE_MB} MB), or copy a model folder into {}.",
        user_models_dir().display()
    ));
    loop {
        let Some(line) = console.read_line() else {
            return (false, None);
        };
        if line == "/exit" || line == "/quit" {
            return (false, None);
        }
        if line == "/help" {
            console.say(&setup_help());
        } else if line != "/download" && registry.installed() {
            if load_model(registry, None, console) {
                let pending = if !line.is_empty() && !line.starts_with('/') { Some(line) } else { None };
                return (true, pending);
            }
        } else if line == "/download" {
            match download(DEFAULT_MODEL, None, runtime.fetch.as_ref(), console) {
                Ok(folder) => {
                    if load_model(registry, Some(&folder), console) {
                        return (true, None);
                    }
                }
                Err(error) => console.say(&format!("\n[ERROR] {error}")),
            }
        } else if !line.is_empty() {
            console.say(&format!("[INFO] There is no model yet; type /download, or copy a model folder into {}.", user_models_dir().display()));
        }
    }
}

fn fits(engine: &dyn Backend, messages: &[ChatMessage], toolbox: &Toolbox) -> bool {
    let Ok(checked) = engine.defaults().validated(engine.info().context_tokens) else {
        return false;
    };
    engine.fit(messages, &checked, Some(toolbox)).is_ok()
}

pub static ANSWERING: AtomicBool = AtomicBool::new(false);
pub static STOP: AtomicBool = AtomicBool::new(false);

fn answer_in_terminal(engine: &dyn Backend, messages: &[ChatMessage], toolbox: Option<&Toolbox>, console: &mut Console) -> Result<(String, crate::backend::RunResult)> {
    let mut visible = VisibleText::new();
    let settings = engine.defaults();
    STOP.store(false, Ordering::SeqCst);
    ANSWERING.store(true, Ordering::SeqCst);
    let run = engine.run(messages, &settings, toolbox, &mut |event| {
        let shown = match event {
            RunEvent::Reading { .. } => String::new(),
            RunEvent::Delta(delta) => {
                if toolbox.is_some() {
                    visible.feed(&delta)
                } else {
                    visible.add(&delta)
                }
            }
            RunEvent::ToolCalls { calls, .. } => {
                let shown = visible.next_round();
                console.show(&shown);
                for call in &calls {
                    let detail = call.error.clone().unwrap_or_else(|| crate::pyjson::dumps(&tooling::arguments_value(call)));
                    let name = if call.name.is_empty() { "?" } else { call.name.as_str() };
                    console.say(&format!("\n[tool] {name} {detail}"));
                }
                String::new()
            }
            RunEvent::ToolResult { content, .. } => {
                let cut: String = content.chars().take(300).collect();
                console.say(&format!("[tool] -> {cut}"));
                String::new()
            }
        };
        if !shown.is_empty() {
            console.show(&shown);
        }
        !STOP.load(Ordering::SeqCst)
    });
    ANSWERING.store(false, Ordering::SeqCst);
    let run = run?;
    let rest = visible.next_round();
    if !rest.is_empty() {
        console.show(&rest);
    }
    if let Some(answer) = &run.final_answer {
        let shown = visible.add(answer);
        console.show(&shown);
    }
    if STOP.swap(false, Ordering::SeqCst) {
        return Err(anyhow!(Interrupted));
    }
    Ok((visible.shown.trim().to_string(), run))
}

#[derive(Debug)]
struct Interrupted;

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("interrupted")
    }
}

impl std::error::Error for Interrupted {}

pub fn chat(args: &ChatArgs, runtime: &Runtime, console: &mut Console, root: Option<PathBuf>) -> Result<i32> {
    let tools = tool_config(&args.tools);
    let (registry, failure, loaded) = build_registry(&args.model, runtime.loader.clone(), root);
    loaded?;
    if let Some(failure) = &failure {
        console.say(&format!("[ERROR] The installed model could not be loaded: {failure}"));
    } else {
        report(&registry, console);
    }
    let mut pending = None;
    if !registry.ready() {
        let (ready, line) = setup_chat(&registry, runtime, console);
        if !ready {
            return Ok(0);
        }
        pending = line;
    }
    let mut system = registry.system();
    console.say(&tools_line(&tools));
    let mut turns: Vec<ChatMessage> = Vec::new();
    console.say("[INFO] Type a message, /help lists the commands.");
    loop {
        let line = match pending.take() {
            Some(line) => line,
            None => match console.read_line() {
                Some(line) => line,
                None => return Ok(0),
            },
        };
        if line.is_empty() {
            continue;
        }
        if line.starts_with('/') {
            let (command, rest) = line.split_once(' ').unwrap_or((line.as_str(), ""));
            let rest = rest.trim();
            match command {
                "/exit" | "/quit" => return Ok(0),
                "/help" => console.say(HELP),
                "/new" => {
                    turns.clear();
                    console.say("[INFO] New conversation.");
                }
                "/system" => {
                    if rest.is_empty() {
                        let filled = fill_date(&system, &Now::read().moment());
                        console.say(&format!("[INFO] system: {}", if filled.is_empty() { "(none)" } else { filled.as_str() }));
                    } else if rest == "off" {
                        system.clear();
                        console.say("[INFO] System message removed.");
                    } else {
                        system = rest.to_string();
                        console.say("[INFO] System message set.");
                    }
                }
                "/models" => {
                    for entry in registry.entries() {
                        console.say(&format!("  {} {}", if entry.loaded { "*" } else { " " }, entry.name));
                    }
                }
                "/model" => {
                    if rest.is_empty() {
                        console.say("[INFO] usage: /model <name>");
                        continue;
                    }
                    if registry.current().as_deref() == Some(rest) {
                        console.say(&format!("[INFO] Already using {rest}."));
                        continue;
                    }
                    if let Err(error) = registry.switch(rest) {
                        console.say(&format!("[ERROR] {error}"));
                        if !registry.ready() {
                            return Ok(1);
                        }
                        console.say(&format!("[INFO] Still on {}.", registry.current().unwrap_or_default()));
                        continue;
                    }
                    turns.clear();
                    report(&registry, console);
                    console.say("[INFO] New conversation on the new model.");
                }
                "/set" => {
                    if let Some(engine) = registry.engine() {
                        let parts: Vec<&str> = rest.split_whitespace().collect();
                        console.say(&format!("[INFO] {}", apply_set(engine.as_ref(), &parts)));
                    }
                }
                "/stats" => {
                    if let Some(engine) = registry.engine() {
                        console.say(&format!("[INFO] {}: {}", registry.current().unwrap_or_default(), settings_line(&engine.defaults())));
                    }
                }
                "/download" => console.say("[INFO] A model is already installed; 'ivonar pull <name>' downloads others."),
                _ => console.say("[INFO] unknown command, /help lists them"),
            }
            continue;
        }
        let Some(engine) = registry.engine() else {
            return Ok(1);
        };
        let mut messages = Vec::new();
        if !system.trim().is_empty() {
            messages.push(ChatMessage { role: "system".into(), content: system.clone() });
        }
        messages.extend(turns.iter().cloned());
        messages.push(ChatMessage { role: "user".into(), content: line.clone() });
        console.show("\nassistant> ");
        let mut toolbox = if tooling::enabled(&tools).is_empty() { None } else { tooling::toolbox(&tools, None, &[], "").ok() };
        if let Some(found) = &toolbox {
            if !fits(engine.as_ref(), &messages, found) {
                toolbox = None;
            }
        }
        let (answer, run) = match answer_in_terminal(engine.as_ref(), &messages, toolbox.as_ref(), console) {
            Ok(found) => found,
            Err(error) if error.downcast_ref::<Interrupted>().is_some() => {
                console.say("\n[INFO] Answer stopped.");
                continue;
            }
            Err(error) => {
                console.say(&format!("\n[ERROR] {error}"));
                continue;
            }
        };
        let result = &run.result;
        turns.push(ChatMessage { role: "user".into(), content: line.clone() });
        if toolbox.is_some() && !run.turns.is_empty() {
            turns.extend(run.turns.iter().cloned());
        } else {
            turns.push(ChatMessage { role: "assistant".into(), content: answer });
        }
        let used = result.prompt_tokens + result.completion_tokens;
        let note = if result.dropped_messages > 0 { format!(" dropped_turns={}", result.dropped_messages) } else { String::new() };
        console.say(&format!(
            "\n[INFO] tokens={} seconds={:.2} first_token_ms={:.0} decode_tokens_per_s={:.0} tokens_per_s={:.0} context={used}/{}{note}",
            result.completion_tokens,
            result.seconds,
            result.first_token_seconds * 1000.0,
            decode_tokens_per_second(result),
            tokens_per_second(result),
            engine.info().context_tokens
        ));
    }
}

pub fn models(console: &mut Console) -> i32 {
    let found = available_models(None);
    if found.is_empty() {
        console.say("[INFO] No model is installed yet. Run 'ivonar pull', or start 'ivonar serve' and click Download.");
        return 1;
    }
    for path in found {
        let parent = path.parent().unwrap_or(Path::new(""));
        let name = parent.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        console.say(&format!("  {name}  ({})", parent.display()));
    }
    0
}

pub fn pull(args: &PullArgs, runtime: &Runtime, console: &mut Console) -> Result<i32> {
    download(&args.model, args.repo.as_deref(), runtime.fetch.as_ref(), console)?;
    console.say("[INFO] Run 'ivonar serve' for the chat page or 'ivonar chat' for the terminal.");
    Ok(0)
}

pub fn bench(args: &BenchArgs, runtime: &Runtime, console: &mut Console) -> Result<i32> {
    resolve_model_path(args.model.model.as_deref(), None)?;
    let (registry, failure, loaded) = build_registry(&args.model, runtime.loader.clone(), None);
    loaded?;
    if let Some(failure) = failure {
        return Err(anyhow!(failure));
    }
    report(&registry, console);
    let engine = registry.engine().ok_or_else(|| anyhow!("no model is loaded"))?;
    let system = registry.system();
    let system = if system.is_empty() { None } else { Some(system.as_str()) };
    for line in engine.benchmark(&args.prompt, args.tokens, system)? {
        console.say(&format!("[INFO] {line}"));
    }
    Ok(0)
}

pub fn verify(args: &VerifyArgs, runtime: &Runtime, console: &mut Console) -> Result<i32> {
    let target = resolve_model_path(args.model.as_deref(), None)?;
    let Some(verifier) = &runtime.verify else {
        return Err(anyhow!("this build cannot verify models"));
    };
    let (lines, passed) = verifier(args, &target)?;
    for line in lines {
        console.say(&format!("[INFO] {line}"));
    }
    Ok(if passed { 0 } else { 1 })
}

pub fn install_interrupt_handler() {
    let _ = std::thread::Builder::new().name("ivonar-interrupt".into()).spawn(|| {
        let Ok(runtime) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
            return;
        };
        runtime.block_on(async {
            loop {
                if tokio::signal::ctrl_c().await.is_err() {
                    return;
                }
                if ANSWERING.load(Ordering::SeqCst) {
                    STOP.store(true, Ordering::SeqCst);
                } else {
                    println!();
                    std::process::exit(0);
                }
            }
        });
    });
}

pub fn run(command: &Command, runtime: &Runtime) -> i32 {
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut stdout = std::io::stdout();
    let live = stdout.is_terminal();
    let mut console = Console { input: &mut input, out: &mut stdout, live };
    let outcome = match command {
        Command::Serve(args) => serve(args, runtime, &mut console),
        Command::Chat(args) => {
            install_interrupt_handler();
            chat(args, runtime, &mut console, None)
        }
        Command::Models => Ok(models(&mut console)),
        Command::Pull(args) => pull(args, runtime, &mut console),
        Command::Verify(args) => verify(args, runtime, &mut console),
        Command::Bench(args) => bench(args, runtime, &mut console),
    };
    match outcome {
        Ok(code) => code,
        Err(error) => {
            eprintln!("[ERROR] {error}");
            1
        }
    }
}
