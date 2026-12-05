use crate::paths::{user_models_dir, MODEL_FILE, TOKENIZER_FILE};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub const DEFAULT_MODEL: &str = "ivonar-mini";
pub const DEFAULT_TITLE: &str = "Ivonar";
pub const DEFAULT_SIZE_MB: u64 = 550;
pub const DEFAULT_OWNER: &str = "Ivonar";
pub const CHECKSUM_FILE: &str = "SHA256SUMS.txt";
pub const REQUIRED_FILES: [&str; 2] = [MODEL_FILE, TOKENIZER_FILE];
pub const RELEASE_FILES: [&str; 6] = [MODEL_FILE, TOKENIZER_FILE, "config.json", "LICENSE", "README.md", "attribution_bundle.md"];
pub const HUB: &str = "https://huggingface.co";
const BLOCK: usize = 1 << 20;

pub type Progress<'a> = &'a mut dyn FnMut(&str, u64, u64);

pub trait Fetch: Send + Sync {
    fn open(&self, url: &str, timeout: Duration) -> Result<Box<dyn Read + Send>>;
}

pub struct HttpFetch;

impl Fetch for HttpFetch {
    fn open(&self, url: &str, timeout: Duration) -> Result<Box<dyn Read + Send>> {
        let agent = ureq::AgentBuilder::new().timeout_connect(timeout).timeout_read(timeout).build();
        let response = agent.get(url).set("User-Agent", "ivonar-inference").call().map_err(|error| match error {
            ureq::Error::Status(code, response) => anyhow!("HTTP Error {code}: {}", response.status_text()),
            ureq::Error::Transport(transport) => anyhow!("{transport}"),
        })?;
        Ok(Box::new(response.into_reader()))
    }
}

#[derive(Clone)]
pub struct Hub {
    pub base: String,
    pub fetch: Arc<dyn Fetch>,
}

impl Default for Hub {
    fn default() -> Self {
        Self { base: HUB.to_string(), fetch: Arc::new(HttpFetch) }
    }
}

pub fn file_url(repo: &str, name: &str) -> String {
    format!("{HUB}/{repo}/resolve/main/{name}")
}

impl Hub {
    pub fn file_url(&self, repo: &str, name: &str) -> String {
        format!("{}/{repo}/resolve/main/{name}", self.base.trim_end_matches('/'))
    }

    fn read_all(&self, url: &str, timeout: Duration) -> Result<Vec<u8>> {
        let mut reader = self.fetch.open(url, timeout)?;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub fn published_checksums(&self, repo: &str) -> HashMap<String, String> {
        let Ok(bytes) = self.read_all(&self.file_url(repo, CHECKSUM_FILE), Duration::from_secs(30)) else {
            return HashMap::new();
        };
        let mut sums = HashMap::new();
        for line in String::from_utf8_lossy(&bytes).lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 2 {
                sums.insert(parts[1].trim_start_matches('*').to_string(), parts[0].to_lowercase());
            }
        }
        sums
    }

    pub fn published_sizes(&self, repo: &str) -> HashMap<String, u64> {
        let url = format!("{}/api/models/{repo}/tree/main", self.base.trim_end_matches('/'));
        let Ok(bytes) = self.read_all(&url, Duration::from_secs(30)) else {
            return HashMap::new();
        };
        let Ok(Value::Array(entries)) = serde_json::from_slice::<Value>(&bytes) else {
            return HashMap::new();
        };
        let mut sizes = HashMap::new();
        for entry in entries {
            if let Some(path) = entry.get("path") {
                let name = path.as_str().map(str::to_string).unwrap_or_else(|| path.to_string());
                sizes.insert(name, entry.get("size").and_then(Value::as_u64).unwrap_or(0));
            }
        }
        sizes
    }

    pub fn download_file(&self, url: &str, destination: &Path, expected: Option<&str>, advance: &mut dyn FnMut(u64)) -> Result<()> {
        let name = destination.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let temporary = destination.with_file_name(format!("{name}.part"));
        let mut digest = Sha256::new();
        let copied = (|| -> Result<()> {
            let mut reader = self.fetch.open(url, Duration::from_secs(60))?;
            let mut handle = std::fs::File::create(&temporary)?;
            let mut buffer = vec![0u8; BLOCK];
            loop {
                let count = reader.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                handle.write_all(&buffer[..count])?;
                digest.update(&buffer[..count]);
                advance(count as u64);
            }
            handle.flush()?;
            Ok(())
        })();
        if let Err(error) = copied {
            let _ = std::fs::remove_file(&temporary);
            bail!("download failed for {url}: {error}");
        }
        let found = hex(&digest.finalize());
        if let Some(expected) = expected.filter(|e| !e.is_empty()) {
            if found != expected {
                let _ = std::fs::remove_file(&temporary);
                bail!("checksum mismatch for {name}; the download was discarded");
            }
        }
        std::fs::rename(&temporary, destination)?;
        Ok(())
    }

    pub fn pull_model(&self, name: &str, repo: Option<&str>, models_dir: Option<&Path>, progress: Option<Progress>) -> Result<PathBuf> {
        let source = repo.map(str::to_string).unwrap_or_else(|| format!("{DEFAULT_OWNER}/{name}"));
        let base = models_dir.map(Path::to_path_buf).unwrap_or_else(user_models_dir);
        let target = base.join(name);
        let work = if target.is_dir() { target.clone() } else { base.join(format!(".{name}.partial")) };
        std::fs::create_dir_all(&work)?;
        let sums = self.published_checksums(&source);
        let sizes = self.published_sizes(&source);
        let mut plan = Vec::new();
        for item in RELEASE_FILES {
            let destination = work.join(item);
            if let Some(expected) = sums.get(item) {
                if destination.is_file() && file_sha256(&destination)? == *expected {
                    continue;
                }
            }
            plan.push(item);
        }
        let total: u64 = plan.iter().map(|item| sizes.get(*item).copied().unwrap_or(0)).sum();
        let mut done = 0u64;
        let mut progress = progress;
        for item in plan {
            let mut advance = |count: u64| {
                done += count;
                if let Some(report) = progress.as_mut() {
                    report(item, done, total);
                }
            };
            let result = self.download_file(&self.file_url(&source, item), &work.join(item), sums.get(item).map(String::as_str), &mut advance);
            if let Err(error) = result {
                if REQUIRED_FILES.contains(&item) {
                    return Err(error);
                }
            }
        }
        let missing: Vec<&str> = REQUIRED_FILES.iter().copied().filter(|item| !work.join(item).is_file()).collect();
        if !missing.is_empty() {
            bail!("{source} is missing {}", missing.join(", "));
        }
        if work != target {
            std::fs::rename(&work, &target)?;
        }
        Ok(target)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let mut handle = std::fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; BLOCK];
    loop {
        let count = handle.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(hex(&digest.finalize()))
}

pub fn pull_model(name: &str, repo: Option<&str>, progress: Option<Progress>) -> Result<PathBuf> {
    Hub::default().pull_model(name, repo, None, progress)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PullState {
    pub phase: String,
    pub name: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    pub error: String,
    pub failed: String,
    pub folder: String,
}

impl PullState {
    fn fresh(phase: &str, name: &str) -> Self {
        Self { phase: phase.to_string(), name: name.to_string(), ..Default::default() }
    }

    pub fn as_json(&self) -> Value {
        json!({
            "phase": self.phase,
            "name": self.name,
            "file": self.file,
            "done": self.done,
            "total": self.total,
            "error": self.error,
            "failed": self.failed,
            "folder": self.folder,
        })
    }
}

pub type FetchModel = dyn Fn(&str, Option<&str>, Progress) -> Result<PathBuf> + Send + Sync;
pub type LoadModel = dyn Fn(Option<&Path>) -> Result<()> + Send + Sync;
pub type Installed = dyn Fn() -> bool + Send + Sync;

pub struct PullJob {
    installed: Arc<Installed>,
    load: Arc<LoadModel>,
    fetch: Arc<FetchModel>,
    name: String,
    repo: Option<String>,
    state: Arc<Mutex<PullState>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

const ACTIVE: [&str; 2] = ["downloading", "loading"];

impl PullJob {
    pub fn new(installed: Arc<Installed>, load: Arc<LoadModel>, fetch: Option<Arc<FetchModel>>) -> Self {
        let fetch = fetch.unwrap_or_else(|| Arc::new(|name: &str, repo: Option<&str>, progress: Progress| pull_model(name, repo, Some(progress))));
        Self {
            installed,
            load,
            fetch,
            name: DEFAULT_MODEL.to_string(),
            repo: None,
            state: Arc::new(Mutex::new(PullState::fresh("idle", DEFAULT_MODEL))),
            thread: Mutex::new(None),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn snapshot(&self) -> Value {
        self.state.lock().unwrap().as_json()
    }

    pub fn state(&self) -> PullState {
        self.state.lock().unwrap().clone()
    }

    pub fn start(&self) -> Value {
        let mut state = self.state.lock().unwrap();
        if !ACTIVE.contains(&state.phase.as_str()) {
            let phase = if (self.installed)() { "loading" } else { "downloading" };
            *state = PullState::fresh(phase, &self.name);
            let shared = Arc::clone(&self.state);
            let installed = Arc::clone(&self.installed);
            let load = Arc::clone(&self.load);
            let fetch = Arc::clone(&self.fetch);
            let name = self.name.clone();
            let repo = self.repo.clone();
            let handle = std::thread::Builder::new()
                .name("ivonar-pull".into())
                .spawn(move || run_job(shared, installed, load, fetch, name, repo))
                .ok();
            *self.thread.lock().unwrap() = handle;
        }
        state.as_json()
    }

    pub fn fail(&self, error: &str) {
        let mut state = self.state.lock().unwrap();
        if !ACTIVE.contains(&state.phase.as_str()) {
            *state = PullState { error: error.to_string(), failed: "loading".into(), ..PullState::fresh("error", &self.name) };
        }
    }

    pub fn wait(&self) {
        let handle = self.thread.lock().unwrap().take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

fn run_job(state: Arc<Mutex<PullState>>, installed: Arc<Installed>, load: Arc<LoadModel>, fetch: Arc<FetchModel>, name: String, repo: Option<String>) {
    let outcome = (|| -> Result<()> {
        let mut folder = None;
        if !installed() {
            let mut report = |file: &str, done: u64, total: u64| {
                let mut current = state.lock().unwrap();
                current.file = file.to_string();
                current.done = done;
                current.total = total;
            };
            let fetched = fetch(&name, repo.as_deref(), &mut report)?;
            state.lock().unwrap().folder = fetched.to_string_lossy().into_owned();
            folder = Some(fetched);
        }
        {
            let mut current = state.lock().unwrap();
            current.phase = "loading".into();
            current.file = String::new();
        }
        load(folder.as_deref())?;
        state.lock().unwrap().phase = "ready".into();
        Ok(())
    })();
    if let Err(error) = outcome {
        let mut current = state.lock().unwrap();
        current.failed = current.phase.clone();
        current.phase = "error".into();
        let text = error.to_string();
        current.error = if text.is_empty() { "Error".into() } else { text };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::available_models;
    use crate::paths::testing::Isolated;
    use std::collections::HashSet;
    use std::io::{BufRead, BufReader, Cursor};
    use std::net::TcpListener;

    struct Files {
        files: HashMap<String, Vec<u8>>,
        fetched: Mutex<Vec<String>>,
        fail: HashSet<String>,
    }

    impl Fetch for Files {
        fn open(&self, url: &str, _timeout: Duration) -> Result<Box<dyn Read + Send>> {
            if url.ends_with("/tree/main") {
                let listing: Vec<Value> = self.files.iter().map(|(name, data)| json!({"type": "file", "path": name, "size": data.len()})).collect();
                return Ok(Box::new(Cursor::new(serde_json::to_vec(&listing)?)));
            }
            let name = url.rsplit('/').next().unwrap_or("").to_string();
            if !self.files.contains_key(&name) || self.fail.contains(&name) {
                bail!("404 for {name}");
            }
            self.fetched.lock().unwrap().push(name.clone());
            Ok(Box::new(Cursor::new(self.files[&name].clone())))
        }
    }

    fn release() -> HashMap<String, Vec<u8>> {
        let mut files: HashMap<String, Vec<u8>> = HashMap::new();
        files.insert(MODEL_FILE.into(), b"packed weights".repeat(100));
        files.insert(TOKENIZER_FILE.into(), b"{\"format\": \"tiny\"}".to_vec());
        files.insert("config.json".into(), b"{}".to_vec());
        files.insert("LICENSE".into(), b"Apache-2.0".to_vec());
        files.insert("README.md".into(), b"# Tiny".to_vec());
        files.insert("attribution_bundle.md".into(), b"# sources".to_vec());
        with_sums(files)
    }

    fn with_sums(mut files: HashMap<String, Vec<u8>>) -> HashMap<String, Vec<u8>> {
        files.remove(CHECKSUM_FILE);
        let lines: Vec<String> = files.iter().map(|(name, data)| format!("{} *{name}", hex(&Sha256::digest(data)))).collect();
        files.insert(CHECKSUM_FILE.into(), (lines.join("\n") + "\n").into_bytes());
        files
    }

    fn hub(files: HashMap<String, Vec<u8>>, fail: &[&str]) -> (Hub, Arc<Files>) {
        let served = Arc::new(Files { files, fetched: Mutex::new(Vec::new()), fail: fail.iter().map(|s| s.to_string()).collect() });
        (Hub { base: HUB.into(), fetch: served.clone() }, served)
    }

    #[test]
    fn pull_downloads_verifies_and_then_reuses() {
        let env = Isolated::new();
        let models = env.path("models");
        let files = release();
        let (hub, served) = hub(files.clone(), &[]);
        let mut updates: Vec<(String, u64, u64)> = Vec::new();
        let mut record = |file: &str, done: u64, total: u64| updates.push((file.to_string(), done, total));
        let folder = hub.pull_model("tiny", Some("owner/tiny"), Some(&models), Some(&mut record)).unwrap();
        assert_eq!(folder, models.join("tiny"));
        for name in RELEASE_FILES {
            assert_eq!(std::fs::read(folder.join(name)).unwrap(), files[name]);
        }
        let total: u64 = RELEASE_FILES.iter().map(|name| files[*name].len() as u64).sum();
        let last = updates.last().unwrap();
        assert_eq!((last.1, last.2), (total, total));
        assert!(std::fs::read_dir(&models).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with('.')));

        served.fetched.lock().unwrap().clear();
        hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap();
        assert_eq!(*served.fetched.lock().unwrap(), vec![CHECKSUM_FILE.to_string()]);

        std::fs::write(folder.join(TOKENIZER_FILE), b"damaged").unwrap();
        served.fetched.lock().unwrap().clear();
        hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap();
        let fetched = served.fetched.lock().unwrap().clone();
        assert!(fetched.contains(&TOKENIZER_FILE.to_string()) && !fetched.contains(&MODEL_FILE.to_string()));
        assert_eq!(std::fs::read(folder.join(TOKENIZER_FILE)).unwrap(), files[TOKENIZER_FILE]);
    }

    #[test]
    fn an_interrupted_download_is_not_installed_and_resumes() {
        let env = Isolated::new();
        let root = env.path("work");
        let models = root.join("models");
        let files = release();
        let (failing, _) = hub(files.clone(), &[TOKENIZER_FILE]);
        let error = failing.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap_err().to_string();
        assert!(error.contains("download failed"), "{error}");
        assert!(!models.join("tiny").exists());
        assert!(models.join(".tiny.partial").join(MODEL_FILE).is_file());
        assert!(available_models(Some(&root)).is_empty());

        let (working, served) = hub(files.clone(), &[]);
        let folder = working.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap();
        let fetched = served.fetched.lock().unwrap().clone();
        assert!(!fetched.contains(&MODEL_FILE.to_string()) && fetched.contains(&TOKENIZER_FILE.to_string()));
        assert_eq!(std::fs::read(folder.join(TOKENIZER_FILE)).unwrap(), files[TOKENIZER_FILE]);
        assert!(!models.join(".tiny.partial").exists());
        assert_eq!(available_models(Some(&root)), vec![folder.join(MODEL_FILE)]);
    }

    #[test]
    fn pull_refuses_content_that_fails_its_checksum() {
        let env = Isolated::new();
        let models = env.path("models");
        let mut files = release();
        files.insert(MODEL_FILE.into(), b"replaced after the checksums were written".to_vec());
        let (hub, _) = hub(files, &[]);
        let error = hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap_err().to_string();
        assert!(error.contains("checksum mismatch"), "{error}");
        assert!(!models.join("tiny").exists());
    }

    #[test]
    fn pull_reports_a_release_without_the_model() {
        let env = Isolated::new();
        let models = env.path("models");
        let mut files = HashMap::new();
        files.insert(CHECKSUM_FILE.to_string(), Vec::new());
        let (hub, _) = hub(files, &[]);
        let error = hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap_err().to_string();
        assert!(error.contains("download failed") && error.contains(MODEL_FILE), "{error}");
        assert!(!models.join("tiny").exists());
    }

    #[test]
    fn optional_files_may_be_absent() {
        let env = Isolated::new();
        let models = env.path("models");
        let mut files = release();
        files.remove("LICENSE");
        let (hub, _) = hub(with_sums(files), &[]);
        let folder = hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap();
        assert!(folder.join(MODEL_FILE).is_file());
        assert!(!folder.join("LICENSE").exists());
    }

    #[test]
    fn pull_goes_to_the_user_model_folder_by_default() {
        let env = Isolated::new();
        let (hub, _) = hub(release(), &[]);
        let folder = hub.pull_model("tiny", Some("owner/tiny"), None, None).unwrap();
        assert_eq!(folder, env.home.join("models").join("tiny"));
    }

    #[test]
    fn file_url_points_at_the_published_release() {
        assert_eq!(
            file_url("Ivonar/ivonar-mini", MODEL_FILE),
            format!("https://huggingface.co/Ivonar/ivonar-mini/resolve/main/{MODEL_FILE}")
        );
        assert_eq!(Hub::default().file_url("Ivonar/ivonar-mini", "x"), file_url("Ivonar/ivonar-mini", "x"));
    }

    fn serve_http(files: HashMap<String, Vec<u8>>, requests: usize) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for stream in listener.incoming().take(requests) {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                reader.read_line(&mut request).unwrap();
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    if header.trim().is_empty() {
                        break;
                    }
                }
                let path = request.split_whitespace().nth(1).unwrap_or("").to_string();
                seen.push(path.clone());
                let name = path.rsplit('/').next().unwrap_or("");
                let body = if path.ends_with("/tree/main") {
                    let listing: Vec<Value> = files.iter().map(|(n, d)| json!({"path": n, "size": d.len()})).collect();
                    Some(serde_json::to_vec(&listing).unwrap())
                } else {
                    files.get(name).cloned()
                };
                let response = match body {
                    Some(body) => {
                        let mut head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).into_bytes();
                        head.extend(body);
                        head
                    }
                    None => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
                };
                stream.write_all(&response).unwrap();
            }
            seen
        });
        (base, handle)
    }

    #[test]
    fn pull_works_over_real_http() {
        let env = Isolated::new();
        let models = env.path("models");
        let mut files = release();
        files.remove("README.md");
        let files = with_sums(files);
        let (base, server) = serve_http(files.clone(), 8);
        let hub = Hub { base, fetch: Arc::new(HttpFetch) };
        let folder = hub.pull_model("tiny", Some("owner/tiny"), Some(&models), None).unwrap();
        assert_eq!(std::fs::read(folder.join(MODEL_FILE)).unwrap(), files[MODEL_FILE]);
        assert!(!folder.join("README.md").exists());
        let seen = server.join().unwrap();
        assert_eq!(seen[0], "/owner/tiny/resolve/main/SHA256SUMS.txt");
        assert_eq!(seen[1], "/api/models/owner/tiny/tree/main");
    }

    #[test]
    fn pull_job_downloads_then_loads_and_reports_errors() {
        let env = Isolated::new();
        let base = env.path("fetched");
        let calls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let fetch_calls = calls.clone();
        let fetch_base = base.clone();
        let fetch: Arc<FetchModel> = Arc::new(move |name: &str, _repo: Option<&str>, progress: Progress| {
            fetch_calls.lock().unwrap().push("fetch".into());
            progress(MODEL_FILE, 50, 100);
            progress(MODEL_FILE, 100, 100);
            Ok(fetch_base.join(name))
        });
        let load_calls = calls.clone();
        let load: Arc<LoadModel> = Arc::new(move |folder: Option<&Path>| {
            load_calls.lock().unwrap().push(format!("load {:?}", folder));
            Ok(())
        });
        let job = PullJob::new(Arc::new(|| false), load.clone(), Some(fetch.clone()));
        assert_eq!(job.snapshot()["phase"], "idle");
        job.start();
        job.wait();
        let state = job.state();
        assert_eq!(*calls.lock().unwrap(), vec!["fetch".to_string(), format!("load {:?}", Some(base.join(DEFAULT_MODEL).as_path()))]);
        assert_eq!((state.phase.as_str(), state.done, state.total), ("ready", 100, 100));
        assert_eq!(state.folder, base.join(DEFAULT_MODEL).to_string_lossy());

        calls.lock().unwrap().clear();
        let installed = PullJob::new(Arc::new(|| true), load, Some(fetch));
        assert_eq!(installed.start()["phase"], "loading");
        installed.wait();
        assert_eq!(*calls.lock().unwrap(), vec!["load None".to_string()]);

        let broken: Arc<FetchModel> = Arc::new(|_: &str, _: Option<&str>, _: Progress| bail!("network unreachable"));
        let failing = PullJob::new(Arc::new(|| false), Arc::new(|_: Option<&Path>| Ok(())), Some(broken));
        failing.start();
        failing.wait();
        let state = failing.state();
        assert_eq!(state.phase, "error");
        assert_eq!(state.failed, "downloading");
        assert!(state.error.contains("network unreachable"));
    }
}
