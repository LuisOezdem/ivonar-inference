use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

pub const MODEL_FILE: &str = "packed_inference_checkpoint.pt";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const MODELS_DIR: &str = "models";
const ZIP_START: &[u8] = b"PK\x03\x04";
const ZIP_END: &[u8] = b"PK\x05\x06";
const ZIP_TAIL: u64 = 65557;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotFound(pub String);

impl fmt::Display for NotFound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotFound {}

pub fn home_dir() -> PathBuf {
    for key in ["HOME", "USERPROFILE"] {
        if let Some(value) = std::env::var_os(key) {
            if !value.is_empty() {
                return PathBuf::from(value);
            }
        }
    }
    match (std::env::var_os("HOMEDRIVE"), std::env::var_os("HOMEPATH")) {
        (Some(drive), Some(path)) => {
            let mut joined = PathBuf::from(drive);
            joined.push(path);
            joined
        }
        _ => PathBuf::from("."),
    }
}

fn expand_user(text: &str) -> PathBuf {
    if text == "~" {
        return home_dir();
    }
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\")) {
        return home_dir().join(rest);
    }
    PathBuf::from(text)
}

pub fn ivonar_home() -> PathBuf {
    let configured = std::env::var("IVONAR_HOME").unwrap_or_default();
    let configured = configured.trim();
    if configured.is_empty() {
        home_dir().join(".ivonar")
    } else {
        expand_user(configured)
    }
}

pub fn user_models_dir() -> PathBuf {
    ivonar_home().join(MODELS_DIR)
}

pub fn checkout_above(start: &Path) -> Option<PathBuf> {
    for folder in start.ancestors() {
        if folder.join("rust").join("crates").join("ivonar-server").join("Cargo.toml").is_file() {
            return Some(folder.to_path_buf());
        }
    }
    None
}

#[cfg(not(test))]
pub fn source_checkout() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let exe = std::env::current_exe().ok()?;
            let exe = exe.canonicalize().unwrap_or(exe);
            checkout_above(exe.parent()?)
        })
        .clone()
}

#[cfg(test)]
pub static TEST_CHECKOUT: Mutex<Option<PathBuf>> = Mutex::new(None);

#[cfg(test)]
pub fn source_checkout() -> Option<PathBuf> {
    TEST_CHECKOUT.lock().unwrap().clone()
}

fn absolute(path: &Path) -> PathBuf {
    if let Ok(real) = path.canonicalize() {
        return real;
    }
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map(|cwd| cwd.join(path)).unwrap_or_else(|_| path.to_path_buf())
    }
}

pub fn current_root(root: Option<&Path>) -> PathBuf {
    match root {
        Some(path) => path.to_path_buf(),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    }
}

pub fn model_roots(root: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = vec![current_root(root).join(MODELS_DIR)];
    if let Some(checkout) = source_checkout() {
        candidates.push(checkout.join(MODELS_DIR));
    }
    candidates.push(user_models_dir());
    let mut roots = Vec::new();
    let mut seen = HashSet::new();
    for candidate in candidates {
        if seen.insert(absolute(&candidate)) {
            roots.push(candidate);
        }
    }
    roots
}

pub fn model_file_in(directory: &Path) -> Option<PathBuf> {
    let candidate = directory.join(MODEL_FILE);
    if candidate.is_file() {
        return Some(candidate);
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(directory)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_file() && path.extension().map(|ext| ext == "pt").unwrap_or(false))
        .collect();
    files.sort();
    if files.len() == 1 {
        files.pop()
    } else {
        None
    }
}

fn finished_checkpoint(path: &Path) -> bool {
    let Ok(mut handle) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = Vec::new();
    if handle.by_ref().take(ZIP_START.len() as u64).read_to_end(&mut head).is_err() {
        return false;
    }
    if head != ZIP_START {
        return head.iter().any(|byte| *byte != 0);
    }
    let Ok(size) = handle.seek(SeekFrom::End(0)) else {
        return false;
    };
    if handle.seek(SeekFrom::Start(size.saturating_sub(ZIP_TAIL))).is_err() {
        return false;
    }
    let mut tail = Vec::new();
    if handle.read_to_end(&mut tail).is_err() {
        return false;
    }
    tail.windows(ZIP_END.len()).any(|window| window == ZIP_END)
}

type Signature = (u64, Option<SystemTime>);

fn tokenizer_checks() -> &'static Mutex<HashMap<PathBuf, (Signature, bool)>> {
    static CHECKS: OnceLock<Mutex<HashMap<PathBuf, (Signature, bool)>>> = OnceLock::new();
    CHECKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn finished_tokenizer(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let signature = (meta.len(), meta.modified().ok());
    if let Some((seen, finished)) = tokenizer_checks().lock().unwrap().get(path) {
        if *seen == signature {
            return *finished;
        }
    }
    let finished = std::fs::read(path)
        .map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).is_ok())
        .unwrap_or(false);
    tokenizer_checks().lock().unwrap().insert(path.to_path_buf(), (signature, finished));
    finished
}

pub fn is_complete(model_file: &Path) -> bool {
    let tokenizer = model_file.parent().map(|parent| parent.join(TOKENIZER_FILE)).unwrap_or_else(|| PathBuf::from(TOKENIZER_FILE));
    finished_checkpoint(model_file) && finished_tokenizer(&tokenizer)
}

fn models_in(base: &Path) -> Vec<PathBuf> {
    if !base.is_dir() {
        return Vec::new();
    }
    let mut candidates = vec![model_file_in(base)];
    let mut children: Vec<PathBuf> = std::fs::read_dir(base)
        .map(|entries| entries.filter_map(|entry| entry.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    children.sort();
    for child in children {
        let hidden = child.file_name().map(|name| name.to_string_lossy().starts_with('.')).unwrap_or(true);
        if child.is_dir() && !hidden {
            candidates.push(model_file_in(&child));
        }
    }
    candidates.into_iter().flatten().filter(|file| is_complete(file)).collect()
}

pub fn available_models(root: Option<&Path>) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut names = HashSet::new();
    for base in model_roots(root) {
        for model_file in models_in(&base) {
            if names.insert(model_name(&model_file, root)) {
                found.push(model_file);
            }
        }
    }
    found
}

pub fn preferred_model(found: &[PathBuf], root: Option<&Path>) -> PathBuf {
    found
        .iter()
        .find(|path| model_name(path, root).to_lowercase().contains("mini"))
        .unwrap_or(&found[0])
        .clone()
}

fn relative_name(parent: &Path, base: &Path) -> Option<String> {
    let relative = parent.strip_prefix(base).ok()?;
    let parts: Vec<String> = relative.components().map(|part| part.as_os_str().to_string_lossy().into_owned()).collect();
    Some(if parts.is_empty() { ".".to_string() } else { parts.join("/") })
}

pub fn model_name(path: &Path, root: Option<&Path>) -> String {
    let parent = path.parent().unwrap_or(Path::new(""));
    for base in model_roots(root) {
        if let Some(name) = relative_name(parent, &base) {
            return name;
        }
    }
    match parent.file_name() {
        Some(name) if !name.is_empty() => name.to_string_lossy().into_owned(),
        _ => path.to_string_lossy().into_owned(),
    }
}

pub fn resolve_model_path(spec: Option<&str>, root: Option<&Path>) -> Result<PathBuf, NotFound> {
    let spec = spec.unwrap_or("");
    if spec.trim().is_empty() {
        let found = available_models(root);
        if !found.is_empty() {
            return Ok(preferred_model(&found, root));
        }
        return Err(NotFound(
            "no model is installed yet; start 'ivonar serve' and click Download, type /download in 'ivonar chat', or run 'ivonar pull'"
                .to_string(),
        ));
    }
    let path = PathBuf::from(spec);
    if path.is_file() {
        return Ok(path);
    }
    if path.is_dir() {
        return model_file_in(&path).ok_or_else(|| NotFound(format!("folder holds no model file: {}", path.display())));
    }
    for base in model_roots(root) {
        let named = base.join(spec);
        if named.is_dir() {
            if let Some(model_file) = model_file_in(&named) {
                return Ok(model_file);
            }
        }
    }
    let available = available_models(root);
    let hint = if available.is_empty() {
        String::new()
    } else {
        format!("; available: {}", available.iter().map(|item| model_name(item, root)).collect::<Vec<_>>().join(", "))
    };
    Err(NotFound(format!("model not found: {spec}{hint}")))
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());

    pub struct Isolated {
        pub dir: PathBuf,
        pub home: PathBuf,
        _guard: MutexGuard<'static, ()>,
    }

    impl Isolated {
        pub fn new() -> Self {
            let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut bytes = [0u8; 8];
            getrandom::fill(&mut bytes).unwrap();
            let tag: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
            let dir = std::env::temp_dir().join(format!("ivonar-server-test-{tag}"));
            let home = dir.join("ivonar-home");
            std::fs::create_dir_all(&home).unwrap();
            std::env::set_var("IVONAR_HOME", &home);
            *super::TEST_CHECKOUT.lock().unwrap() = None;
            Self { dir, home, _guard: guard }
        }

        pub fn path(&self, name: &str) -> PathBuf {
            self.dir.join(name)
        }
    }

    impl Drop for Isolated {
        fn drop(&mut self) {
            *super::TEST_CHECKOUT.lock().unwrap() = None;
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    pub fn release(root: &Path, name: &str, file_name: &str) -> PathBuf {
        let folder = root.join("models").join(name);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(file_name), b"x").unwrap();
        std::fs::write(folder.join("tokenizer.json"), "{}").unwrap();
        folder.join(file_name)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{release, Isolated};
    use super::*;

    #[test]
    fn single_model_is_found_without_a_spec() {
        let env = Isolated::new();
        let root = env.path("work");
        let model = release(&root, "nano", MODEL_FILE);
        let r = Some(root.as_path());
        assert_eq!(available_models(r), vec![model.clone()]);
        assert_eq!(resolve_model_path(None, r).unwrap(), model);
        assert_eq!(resolve_model_path(Some("nano"), r).unwrap(), model);
        assert_eq!(resolve_model_path(Some(model.parent().unwrap().to_str().unwrap()), r).unwrap(), model);
        assert_eq!(resolve_model_path(Some(model.to_str().unwrap()), r).unwrap(), model);
    }

    #[test]
    fn several_models_start_with_the_first_and_stay_switchable() {
        let env = Isolated::new();
        let root = env.path("work");
        let nano = release(&root, "nano", MODEL_FILE);
        let other = release(&root, "mini", "mini.pt");
        let r = Some(root.as_path());
        assert_eq!(available_models(r), vec![other.clone(), nano.clone()]);
        assert_eq!(resolve_model_path(None, r).unwrap(), other);
        assert_eq!(resolve_model_path(Some("nano"), r).unwrap(), nano);
    }

    #[test]
    fn mini_is_preferred_when_no_model_is_named() {
        let env = Isolated::new();
        let root = env.path("work");
        let nano = release(&env.home.join("elsewhere"), "ivonar-nano", MODEL_FILE);
        let early = release(&root, "a-model", MODEL_FILE);
        let r = Some(root.as_path());
        assert_eq!(resolve_model_path(None, r).unwrap(), early);
        let mini = release(&env.home, "ivonar-mini", MODEL_FILE);
        assert_eq!(available_models(r)[0], early);
        assert_eq!(resolve_model_path(None, r).unwrap(), mini);
        assert_eq!(preferred_model(&[nano.clone(), mini.clone()], None), mini);
        assert_eq!(preferred_model(&[nano.clone()], None), nano);
    }

    #[test]
    fn missing_models_explain_what_to_do() {
        let env = Isolated::new();
        let root = env.path("work");
        let r = Some(root.as_path());
        assert!(resolve_model_path(None, r).unwrap_err().0.contains("ivonar pull"));
        release(&root, "nano", MODEL_FILE);
        assert!(resolve_model_path(Some("missing"), r).unwrap_err().0.contains("available: nano"));
        let empty = root.join("models").join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(resolve_model_path(Some(empty.to_str().unwrap()), r).unwrap_err().0.contains("holds no model file"));
    }

    #[test]
    fn the_user_folder_is_searched_after_the_local_one() {
        let env = Isolated::new();
        let root = env.path("work");
        let r = Some(root.as_path());
        let user_copy = release(&env.home, "nano", MODEL_FILE);
        assert_eq!(available_models(r), vec![user_copy.clone()]);
        assert_eq!(resolve_model_path(Some("nano"), r).unwrap(), user_copy);
        let local_copy = release(&root, "nano", MODEL_FILE);
        assert_eq!(available_models(r), vec![local_copy.clone()]);
        assert_eq!(resolve_model_path(Some("nano"), r).unwrap(), local_copy);
    }

    #[test]
    fn hidden_folders_such_as_unfinished_downloads_are_ignored() {
        let env = Isolated::new();
        let root = env.path("work");
        let staging = env.home.join("models").join(".nano.partial");
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::write(staging.join(MODEL_FILE), b"x").unwrap();
        assert!(available_models(Some(&root)).is_empty());
        assert!(resolve_model_path(None, Some(&root)).unwrap_err().0.contains("ivonar pull"));
    }

    #[test]
    fn ivonar_home_can_be_moved() {
        let env = Isolated::new();
        let elsewhere = env.path("elsewhere");
        std::env::set_var("IVONAR_HOME", &elsewhere);
        assert_eq!(ivonar_home(), elsewhere);
        assert_eq!(user_models_dir(), elsewhere.join("models"));
    }

    #[test]
    fn a_model_still_being_copied_in_is_not_picked_up() {
        let env = Isolated::new();
        let root = env.path("work");
        let folder = root.join("models").join("copied");
        std::fs::create_dir_all(&folder).unwrap();
        let checkpoint = folder.join(MODEL_FILE);
        let tokenizer = folder.join("tokenizer.json");
        std::fs::write(&checkpoint, vec![0u8; 4096]).unwrap();
        std::fs::write(&tokenizer, "{\"model\": {").unwrap();
        let r = Some(root.as_path());
        assert!(available_models(r).is_empty());
        let mut zipped = b"PK\x03\x04".to_vec();
        zipped.extend(vec![0u8; 4096]);
        std::fs::write(&checkpoint, &zipped).unwrap();
        assert!(available_models(r).is_empty());
        zipped.extend(b"PK\x05\x06");
        zipped.extend(vec![0u8; 18]);
        std::fs::write(&checkpoint, &zipped).unwrap();
        assert!(available_models(r).is_empty());
        std::fs::write(&tokenizer, "{\"model\": {}}").unwrap();
        assert_eq!(available_models(r), vec![checkpoint.clone()]);
        assert_eq!(resolve_model_path(None, r).unwrap(), checkpoint);
    }

    #[test]
    fn a_folder_without_tokenizer_is_not_listed_but_can_be_named() {
        let env = Isolated::new();
        let root = env.path("work");
        let folder = root.join("models").join("bare");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(MODEL_FILE), b"x").unwrap();
        assert!(available_models(Some(&root)).is_empty());
        assert_eq!(resolve_model_path(Some("bare"), Some(&root)).unwrap(), folder.join(MODEL_FILE));
    }

    #[test]
    fn the_checkout_models_folder_is_searched_from_anywhere() {
        let env = Isolated::new();
        let checkout = env.path("checkout");
        let model = release(&checkout, "nano", MODEL_FILE);
        *TEST_CHECKOUT.lock().unwrap() = Some(checkout.clone());
        let elsewhere = env.path("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        assert_eq!(available_models(Some(&elsewhere)), vec![model]);
        assert_eq!(model_roots(Some(&checkout)), vec![checkout.join("models"), user_models_dir()]);
    }

    #[test]
    fn this_repository_is_recognised_as_a_checkout() {
        let env = Isolated::new();
        let checkout = env.path("checkout");
        let deep = checkout.join("rust").join("target").join("release");
        std::fs::create_dir_all(&deep).unwrap();
        assert_eq!(checkout_above(&deep), None);
        let marker = checkout.join("rust").join("crates").join("ivonar-server");
        std::fs::create_dir_all(&marker).unwrap();
        std::fs::write(marker.join("Cargo.toml"), "[package]
").unwrap();
        assert_eq!(checkout_above(&deep), Some(checkout.clone()));
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        if let Some(found) = checkout_above(here) {
            assert!(found.join("rust").join("Cargo.toml").is_file() && here.starts_with(&found));
        }
    }
}
