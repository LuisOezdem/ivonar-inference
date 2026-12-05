use crate::backend::Backend;
use crate::paths::{available_models, model_name, resolve_model_path};
use crate::settings::{changed_settings, copy_field, same_field, Chosen, Given};
use anyhow::Result;
use ivonar_engine::clock::{default_system, without_date, BASE_SYSTEM};
use ivonar_engine::Settings;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub fn system_for(date: bool) -> String {
    if date {
        default_system()
    } else {
        BASE_SYSTEM.to_string()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub loaded: bool,
}

impl ModelEntry {
    pub fn as_json(&self) -> Value {
        json!({"name": self.name, "path": self.path.to_string_lossy(), "loaded": self.loaded})
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub tokenizer: Option<PathBuf>,
    pub model_id: String,
    pub device: String,
    pub defaults: Settings,
    pub chosen: Chosen,
    pub graph: bool,
    pub kernels: bool,
    pub speculative: bool,
    pub cache_mode: String,
}

pub type Loader = dyn Fn(&Path, &LoadOptions) -> Result<Arc<dyn Backend>> + Send + Sync;

#[derive(Clone)]
pub struct RegistryOptions {
    pub root: Option<PathBuf>,
    pub device: String,
    pub graph: bool,
    pub kernels: bool,
    pub speculative: bool,
    pub cache_mode: String,
    pub date: bool,
    pub defaults: Option<Settings>,
    pub chosen: Option<Chosen>,
    pub system: Option<String>,
}

impl Default for RegistryOptions {
    fn default() -> Self {
        Self {
            root: None,
            device: "cpu".into(),
            graph: true,
            kernels: true,
            speculative: true,
            cache_mode: "latent8".into(),
            date: true,
            defaults: None,
            chosen: None,
            system: None,
        }
    }
}

struct Loaded {
    engine: Option<Arc<dyn Backend>>,
    path: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
}

struct Choices {
    defaults: Settings,
    chosen: Chosen,
    device: String,
    notes: Vec<String>,
    system: String,
}

pub struct ModelRegistry {
    pub root: PathBuf,
    pub graph: bool,
    pub kernels: bool,
    pub speculative: bool,
    pub cache_mode: String,
    pub date: bool,
    loaded: Mutex<Loaded>,
    choices: Mutex<Choices>,
    load_lock: Mutex<()>,
    loader: Arc<Loader>,
}

impl ModelRegistry {
    pub fn new(options: RegistryOptions, loader: Arc<Loader>) -> Self {
        let root = options.root.clone().unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let chosen = match (&options.chosen, &options.defaults) {
            (Some(chosen), _) => chosen.clone(),
            (None, Some(defaults)) => changed_settings(defaults),
            (None, None) => Chosen::new(),
        };
        let text = options.system.clone().unwrap_or_else(|| system_for(options.date));
        let system = if options.date { text } else { without_date(&text) };
        Self {
            root,
            graph: options.graph,
            kernels: options.kernels,
            speculative: options.speculative,
            cache_mode: options.cache_mode.clone(),
            date: options.date,
            loaded: Mutex::new(Loaded { engine: None, path: None, tokenizer: None }),
            choices: Mutex::new(Choices { defaults: options.defaults.unwrap_or_default(), chosen, device: options.device, notes: Vec::new(), system }),
            load_lock: Mutex::new(()),
            loader,
        }
    }

    pub fn with_engine(self, engine: Arc<dyn Backend>, path: PathBuf) -> Self {
        {
            let mut loaded = self.loaded.lock().unwrap();
            loaded.engine = Some(engine);
            loaded.path = Some(path);
        }
        self
    }

    pub fn engine(&self) -> Option<Arc<dyn Backend>> {
        self.loaded.lock().unwrap().engine.clone()
    }

    pub fn ready(&self) -> bool {
        self.engine().is_some()
    }

    pub fn current(&self) -> Option<String> {
        let path = self.loaded.lock().unwrap().path.clone();
        path.map(|path| self.name_of(&path))
    }

    pub fn device(&self) -> String {
        self.choices.lock().unwrap().device.clone()
    }

    pub fn defaults(&self) -> Settings {
        self.choices.lock().unwrap().defaults.clone()
    }

    pub fn chosen(&self) -> Chosen {
        self.choices.lock().unwrap().chosen.clone()
    }

    pub fn notes(&self) -> Vec<String> {
        self.choices.lock().unwrap().notes.clone()
    }

    pub fn add_note(&self, note: String) {
        self.choices.lock().unwrap().notes.push(note);
    }

    pub fn system(&self) -> String {
        self.choices.lock().unwrap().system.clone()
    }

    pub fn set_system(&self, text: &str) {
        self.choices.lock().unwrap().system = text.to_string();
    }

    fn name_of(&self, path: &Path) -> String {
        model_name(path, Some(&self.root))
    }

    pub fn installed(&self) -> bool {
        !available_models(Some(&self.root)).is_empty()
    }

    pub fn entries(&self) -> Vec<ModelEntry> {
        let mut found: std::collections::BTreeMap<String, PathBuf> = std::collections::BTreeMap::new();
        for path in available_models(Some(&self.root)) {
            found.entry(self.name_of(&path)).or_insert(path);
        }
        let current_path = self.loaded.lock().unwrap().path.clone();
        let current = current_path.as_ref().map(|path| self.name_of(path));
        if let (Some(name), Some(path)) = (&current, &current_path) {
            found.entry(name.clone()).or_insert(path.clone());
        }
        found.into_iter().map(|(name, path)| ModelEntry { loaded: Some(&name) == current.as_ref(), name, path }).collect()
    }

    pub fn load(&self, target: &Path, tokenizer: Option<&Path>) -> Result<Arc<dyn Backend>> {
        let _guard = self.load_lock.lock().unwrap();
        let (previous, previous_tokenizer) = {
            let mut loaded = self.loaded.lock().unwrap();
            if let (Some(engine), Some(path)) = (&loaded.engine, &loaded.path) {
                if path == target {
                    return Ok(engine.clone());
                }
            }
            let previous = (loaded.path.take(), loaded.tokenizer.clone());
            loaded.engine = None;
            previous
        };
        match self.load_on_device(target, tokenizer) {
            Ok(engine) => {
                let mut loaded = self.loaded.lock().unwrap();
                loaded.engine = Some(engine.clone());
                loaded.path = Some(target.to_path_buf());
                loaded.tokenizer = tokenizer.map(Path::to_path_buf);
                Ok(engine)
            }
            Err(error) => {
                if let Some(previous) = previous {
                    if let Ok(engine) = self.load_on_device(&previous, previous_tokenizer.as_deref()) {
                        let mut loaded = self.loaded.lock().unwrap();
                        loaded.engine = Some(engine);
                        loaded.path = Some(previous);
                    }
                }
                Err(error)
            }
        }
    }

    pub fn load_first(&self, preferred: Option<&Path>) -> Result<Arc<dyn Backend>> {
        let spec = preferred.map(|path| path.to_string_lossy().into_owned());
        let target = resolve_model_path(spec.as_deref(), Some(&self.root))?;
        self.load(&target, None)
    }

    pub fn switch(&self, name: &str) -> Result<Arc<dyn Backend>> {
        let target = resolve_model_path(Some(name), Some(&self.root))?;
        self.load(&target, None)
    }

    pub fn choose(&self, given: &Given, recommended: Option<&Settings>) {
        let mut choices = self.choices.lock().unwrap();
        choices.defaults = given.applied(&choices.defaults);
        let values = given.applied(&choices.defaults);
        for name in given.names() {
            let matches = recommended.map(|r| same_field(r, &values, name)).unwrap_or(false);
            if matches {
                choices.chosen.remove(name);
            } else {
                choices.chosen.insert(name.to_string());
            }
        }
    }

    fn options(&self, target: &Path, tokenizer: Option<&Path>, device: &str) -> LoadOptions {
        let choices = self.choices.lock().unwrap();
        LoadOptions {
            tokenizer: tokenizer.map(Path::to_path_buf),
            model_id: self.name_of(target),
            device: device.to_string(),
            defaults: choices.defaults.clone(),
            chosen: choices.chosen.clone(),
            graph: self.graph,
            kernels: self.kernels,
            speculative: self.speculative,
            cache_mode: self.cache_mode.clone(),
        }
    }

    fn load_on_device(&self, target: &Path, tokenizer: Option<&Path>) -> Result<Arc<dyn Backend>> {
        let device = self.device();
        let failure = match (self.loader)(target, &self.options(target, tokenizer, &device)) {
            Ok(engine) => return Ok(engine),
            Err(error) => {
                if device == "cpu" || error.downcast_ref::<crate::paths::NotFound>().is_some() {
                    return Err(error);
                }
                error
            }
        };
        let engine = (self.loader)(target, &self.options(target, tokenizer, "cpu"))?;
        let mut choices = self.choices.lock().unwrap();
        choices.notes.push(format!("{device} did not work ({failure}); running on the CPU"));
        choices.device = "cpu".into();
        Ok(engine)
    }
}

pub fn copy_chosen(target: &mut Settings, source: &Settings, chosen: &Chosen) {
    for name in chosen {
        copy_field(target, source, name);
    }
}
