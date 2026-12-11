use crate::backend::Backend;
use crate::cli::{self, ChatArgs, Command, Console, ModelArgs, Runtime};
use crate::download::{FetchModel, Progress, DEFAULT_MODEL};
use crate::fake::{FakeEngine, Script};
use crate::paths::testing::Isolated;
use crate::paths::{MODEL_FILE, TOKENIZER_FILE};
use crate::registry::{LoadOptions, Loader};
use crate::settings::model_defaults;
use crate::tooling;
use clap::Parser;
use ivonar_engine::Settings;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(name = "ivonar")]
struct TestCli {
    #[command(subcommand)]
    command: Command,
}

fn parsed(argv: &[&str]) -> Result<Command, clap::Error> {
    let mut all = vec!["ivonar"];
    all.extend_from_slice(argv);
    TestCli::try_parse_from(all).map(|cli| cli.command)
}

fn tool_args(command: &Command) -> crate::cli::ToolArgs {
    match command {
        Command::Serve(args) => args.tools.clone(),
        Command::Chat(args) => args.tools.clone(),
        _ => panic!("no tool flags"),
    }
}

#[test]
fn serve_and_chat_share_the_tool_flags() {
    for command in ["serve", "chat"] {
        let config = cli::tool_config(&tool_args(&parsed(&[command, "--no-calculator", "--max-tool-rounds", "3"]).unwrap()));
        assert_eq!(tooling::max_rounds(&config), 3);
        assert!(!tooling::calculator_on(&config));
        assert_eq!(tooling::enabled(&config), vec!["get_current_datetime".to_string()]);
        let plain = cli::tool_config(&tool_args(&parsed(&[command]).unwrap()));
        assert_eq!(tooling::enabled(&plain), vec!["calculator".to_string(), "get_current_datetime".to_string()]);
        assert!(parsed(&[command, "--max-tool-rounds", "-1"]).is_err());
    }
}

#[test]
fn the_internet_flags_are_gone() {
    for argv in [vec!["chat", "--internet"], vec!["chat", "--search-provider", "x"], vec!["chat", "--wikipedia-language", "x"]] {
        assert!(parsed(&argv).is_err());
    }
}

#[test]
fn the_enabled_tools_are_printed() {
    assert_eq!(cli::tools_line(&tooling::config(true, true, 5)), "[INFO] Tools: calculator, get_current_datetime");
    assert_eq!(cli::tools_line(&tooling::config(false, false, 5)), "[INFO] Tools: none");
}

#[test]
fn serve_defaults_match_python() {
    let Command::Serve(args) = parsed(&["serve"]).unwrap() else { panic!() };
    assert_eq!((args.host.as_str(), args.port, args.no_browser), ("127.0.0.1", 8000, false));
    assert_eq!(args.model.device, "auto");
    assert_eq!(args.model.cache_mode, "latent8");
    assert!(parsed(&["serve", "--cache-mode", "huge"]).is_err());
    let Command::Pull(pull) = parsed(&["pull"]).unwrap() else { panic!() };
    assert_eq!(pull.model, DEFAULT_MODEL);
    let Command::Bench(bench) = parsed(&["bench", "--tokens", "16"]).unwrap() else { panic!() };
    assert_eq!(bench.tokens, 16);
    let Command::Chat(chat) = parsed(&["chat", "--system", "", "--no-date", "--temperature", "0.6"]).unwrap() else { panic!() };
    assert_eq!(chat.model.system.as_deref(), Some(""));
    assert!(chat.model.no_date);
    assert_eq!(chat.model.temperature, Some(0.6));
}

fn install(folder: &Path) -> PathBuf {
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(folder.join(MODEL_FILE), b"weights").unwrap();
    std::fs::write(folder.join(TOKENIZER_FILE), "{}").unwrap();
    folder.to_path_buf()
}

struct Fakes {
    made: Arc<Mutex<Vec<Arc<FakeEngine>>>>,
}

impl Fakes {
    fn last(&self) -> Arc<FakeEngine> {
        self.made.lock().unwrap().last().cloned().unwrap()
    }
}

fn runtime(fetch: Arc<FetchModel>) -> (Runtime, Fakes) {
    let made: Arc<Mutex<Vec<Arc<FakeEngine>>>> = Arc::new(Mutex::new(Vec::new()));
    let store = made.clone();
    let loader: Arc<Loader> = Arc::new(move |_path: &Path, options: &LoadOptions| {
        let lineup = if options.model_id.contains("mini") { "mini" } else { "nano" };
        let defaults = model_defaults(Some(lineup), Some(&options.defaults), Some(&options.chosen));
        let engine = Arc::new(FakeEngine::new(&options.model_id, 4096, defaults, Script::Words).with_lineup(lineup));
        store.lock().unwrap().push(engine.clone());
        Ok(engine as Arc<dyn Backend>)
    });
    let mut runtime = Runtime::with_loader(loader);
    runtime.fetch = fetch;
    (runtime, Fakes { made })
}

fn no_fetch() -> Arc<FetchModel> {
    Arc::new(|_: &str, _: Option<&str>, _: Progress| panic!("nothing should be downloaded"))
}

fn run_chat(runtime: &Runtime, argv: &[&str], lines: &[&str], root: &Path) -> (i32, String) {
    let Command::Chat(args) = parsed(&[&["chat", "--device", "cpu"], argv].concat()).unwrap() else { panic!() };
    let mut input = Cursor::new(lines.iter().map(|l| format!("{l}\n")).collect::<String>().into_bytes());
    let mut out: Vec<u8> = Vec::new();
    let code = {
        let mut console = Console { input: &mut input, out: &mut out, live: false };
        cli::chat(&args, runtime, &mut console, Some(root.to_path_buf())).unwrap()
    };
    (code, String::from_utf8(out).unwrap())
}

#[test]
fn command_line_flags_replace_only_their_own_settings() {
    let cases: Vec<(Vec<&str>, Settings)> = vec![
        (vec![], Settings::mini()),
        (vec!["--temperature", "0.5"], Settings { temperature: 0.5, ..Settings::mini() }),
        (vec!["--temperature", "0.6"], Settings { temperature: 0.6, ..Settings::mini() }),
        (vec!["--max-tokens", "2048"], Settings { max_tokens: 2048, ..Settings::mini() }),
        (vec!["--repetition-penalty", "1.15", "--no-repeat-ngram", "3"], Settings { repetition_penalty: 1.15, no_repeat_ngram_size: 3, ..Settings::mini() }),
    ];
    for (argv, expected) in cases {
        let env = Isolated::new();
        let root = env.path("work");
        for name in ["ivonar-mini", "ivonar-nano"] {
            install(&root.join("models").join(name));
        }
        let Command::Chat(args) = parsed(&[&["chat", "--device", "cpu"], argv.as_slice()].concat()).unwrap() else { panic!() };
        let (runtime, _) = runtime(no_fetch());
        let (registry, failure, loaded) = cli::build_registry(&args.model, runtime.loader.clone(), Some(root));
        loaded.unwrap();
        assert!(failure.is_none());
        assert_eq!(registry.current().as_deref(), Some("ivonar-mini"));
        assert_eq!(registry.engine().unwrap().defaults(), expected);
        registry.switch("ivonar-nano").unwrap();
        let chosen = cli::given_settings(&args.model).names().into_iter().map(str::to_string).collect();
        assert_eq!(registry.engine().unwrap().defaults(), model_defaults(Some("nano"), Some(&expected), Some(&chosen)));
    }
}

#[test]
fn terminal_chat_offers_the_download_only_without_a_model() {
    let env = Isolated::new();
    let root = env.path("work");
    let home = env.home.clone();
    let fetch: Arc<FetchModel> = Arc::new(move |name: &str, _: Option<&str>, progress: Progress| {
        progress(MODEL_FILE, 5, 5);
        Ok(install(&home.join("models").join(name)))
    });
    let (runtime, _) = runtime(fetch);
    let (code, output) = run_chat(&runtime, &[], &["hello", "/download", "hello", "/download", "/exit"], &root);
    assert_eq!(code, 0);
    assert!(output.contains("No model is installed yet. Type /download"));
    assert!(output.contains("There is no model yet; type /download, or copy a model folder into"));
    assert!(output.contains(&format!("Saved to {}", env.home.join("models").join(DEFAULT_MODEL).display())));
    assert!(output.contains("assistant>"));
    assert!(output.contains("A model is already installed"));

    let (_, output) = run_chat(&runtime, &[], &["/download", "/exit"], &root);
    assert!(!output.contains("No model is installed yet"));
    assert!(output.contains("A model is already installed"));
}

#[test]
fn terminal_chat_picks_up_a_model_copied_in_while_it_waits() {
    let env = Isolated::new();
    let root = env.path("work");
    let (runtime, fakes) = runtime(no_fetch());
    let Command::Chat(args) = parsed(&["chat", "--device", "cpu", "--max-tokens", "16"]).unwrap() else { panic!() };
    struct Lines {
        lines: Vec<String>,
        home: PathBuf,
        buffer: Vec<u8>,
    }
    impl std::io::Read for Lines {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.buffer.is_empty() && !self.lines.is_empty() {
                let mut line = self.lines.remove(0);
                if line == "copy" {
                    install(&self.home.join("models").join("my-model"));
                    line = "Where is Paris?".into();
                }
                self.buffer = format!("{line}\n").into_bytes();
            }
            let count = buf.len().min(self.buffer.len());
            buf[..count].copy_from_slice(&self.buffer[..count]);
            self.buffer.drain(..count);
            Ok(count)
        }
    }
    let lines = Lines { lines: vec!["hello".into(), "copy".into(), "/exit".into()], home: env.home.clone(), buffer: Vec::new() };
    let mut input = std::io::BufReader::with_capacity(1, lines);
    let mut out: Vec<u8> = Vec::new();
    let code = {
        let mut console = Console { input: &mut input, out: &mut out, live: false };
        cli::chat(&args, &runtime, &mut console, Some(root)).unwrap()
    };
    let output = String::from_utf8(out).unwrap();
    assert_eq!(code, 0);
    assert!(output.contains("There is no model yet"));
    assert!(output.contains("Preparing the model"));
    assert!(output.contains("my-model"));
    assert_eq!(output.matches("assistant>").count(), 1);
    assert!(fakes.last().last().prompt.trim_end().ends_with("Where is Paris?<|im_end|><|im_start|><|assistant|>"));
}

#[test]
fn switching_to_the_model_in_use_keeps_the_conversation() {
    let env = Isolated::new();
    install(&env.home.join("models").join("ivonar-mini"));
    let (runtime, _) = runtime(no_fetch());
    let (_, output) = run_chat(&runtime, &[], &["/model ivonar-mini", "/exit"], &env.path("work"));
    assert!(output.contains("Already using ivonar-mini."));
    assert!(!output.contains("New conversation"));
}

#[test]
fn terminal_chat_can_quit_before_downloading() {
    let env = Isolated::new();
    let (runtime, _) = runtime(no_fetch());
    let (code, output) = run_chat(&runtime, &[], &["/help", "/exit"], &env.path("work"));
    assert_eq!(code, 0);
    assert!(output.contains("/download"));
}

#[test]
fn terminal_chat_answers_runs_commands_and_keeps_turns() {
    let env = Isolated::new();
    install(&env.home.join("models").join("ivonar-mini"));
    let (runtime, fakes) = runtime(no_fetch());
    let lines = ["Where is Paris?", "/set temperature=0.9 top_k=3", "/set top_k=x", "/stats", "/system", "/system Be brief.", "And Berlin?", "/new", "/models", "/bogus", "/exit"];
    let (code, output) = run_chat(&runtime, &["--no-calculator", "--no-datetime"], &lines, &env.path("work"));
    assert_eq!(code, 0);
    assert!(output.contains("[INFO] Tools: none"));
    assert!(output.contains("assistant> Paris is the capital of France"));
    assert!(output.contains("[INFO] tokens=12 seconds=0.50"));
    assert!(output.contains("[INFO] max_tokens=1024 temperature=0.9 top_k=3 repetition_penalty=1.1 no_repeat_ngram_size=0"));
    assert!(output.contains("[INFO] top_k needs a int value"));
    assert!(output.contains("[INFO] ivonar-mini: max_tokens=1024 temperature=0.9"));
    assert!(output.contains("[INFO] system: You are a friendly, helpful assistant."));
    assert!(output.contains("[INFO] System message set."));
    assert!(output.contains("  * ivonar-mini"));
    assert!(output.contains("[INFO] unknown command, /help lists them"));
    let prompt = fakes.last().last().prompt;
    assert!(prompt.starts_with("<|im_start|><|system|>Be brief.<|im_end|><|im_start|><|user|>Where is Paris?"));
    assert!(prompt.ends_with("<|user|>And Berlin?<|im_end|><|im_start|><|assistant|>"));
}

#[test]
fn commands_that_need_a_model_say_how_to_get_one() {
    let _env = Isolated::new();
    let mut input = Cursor::new(Vec::new());
    let mut out: Vec<u8> = Vec::new();
    let mut console = Console { input: &mut input, out: &mut out, live: false };
    assert_eq!(cli::models(&mut console), 1);
    let (runtime, _) = runtime(no_fetch());
    let args = crate::cli::BenchArgs { model: ModelArgs { device: "cpu".into(), cache_mode: "latent8".into(), ..Default::default() }, tokens: 4, prompt: "x".into() };
    let error = cli::bench(&args, &runtime, &mut console).unwrap_err().to_string();
    assert!(error.contains("no model is installed yet"));
    drop(console);
    assert!(String::from_utf8(out).unwrap().contains("ivonar pull"));
}

#[test]
fn pull_says_when_everything_is_already_there() {
    let env = Isolated::new();
    let home = env.home.clone();
    let fetch: Arc<FetchModel> = Arc::new(move |name: &str, _: Option<&str>, _: Progress| Ok(install(&home.join("models").join(name))));
    let (runtime, _) = runtime(fetch);
    let mut input = Cursor::new(Vec::new());
    let mut out: Vec<u8> = Vec::new();
    {
        let mut console = Console { input: &mut input, out: &mut out, live: false };
        let Command::Pull(args) = parsed(&["pull"]).unwrap() else { panic!() };
        assert_eq!(cli::pull(&args, &runtime, &mut console).unwrap(), 0);
    }
    let output = String::from_utf8(out).unwrap();
    assert!(output.contains("Already up to date"));
    assert!(!output.contains("Saved to"));
}

#[test]
fn serve_picks_the_next_free_port() {
    let busy = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let taken = busy.local_addr().unwrap().port();
    let (_, port) = cli::free_port("127.0.0.1", taken).unwrap();
    assert_ne!(port, taken);
}

#[test]
fn input_that_is_not_utf8_is_read_as_cp1252() {
    assert_eq!(cli::repair_input("Grüße".as_bytes()), "Grüße");
    assert_eq!(cli::repair_input(&[0x47, 0x72, 0xfc, 0xdf, 0x65, 0x80]), "Grüße€");
}

#[test]
fn chat_args_default_like_python() {
    let args = ChatArgs::default();
    assert!(args.model.model.is_none());
}
