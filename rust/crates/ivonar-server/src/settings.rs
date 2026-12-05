use crate::pyjson::float;
use ivonar_engine::Settings;
use serde_json::{json, Value};
use std::collections::BTreeSet;

pub const SETTING_FIELDS: [&str; 5] = ["max_tokens", "temperature", "top_k", "repetition_penalty", "no_repeat_ngram_size"];

pub type Chosen = BTreeSet<String>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Given {
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub no_repeat_ngram_size: Option<usize>,
}

impl Given {
    pub fn is_empty(&self) -> bool {
        self.names().is_empty()
    }

    pub fn names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.max_tokens.is_some() {
            names.push("max_tokens");
        }
        if self.temperature.is_some() {
            names.push("temperature");
        }
        if self.top_k.is_some() {
            names.push("top_k");
        }
        if self.repetition_penalty.is_some() {
            names.push("repetition_penalty");
        }
        if self.no_repeat_ngram_size.is_some() {
            names.push("no_repeat_ngram_size");
        }
        names
    }

    pub fn applied(&self, base: &Settings) -> Settings {
        Settings {
            max_tokens: self.max_tokens.unwrap_or(base.max_tokens),
            temperature: self.temperature.unwrap_or(base.temperature),
            top_k: self.top_k.unwrap_or(base.top_k),
            repetition_penalty: self.repetition_penalty.unwrap_or(base.repetition_penalty),
            stop: base.stop.clone(),
            no_repeat_ngram_size: self.no_repeat_ngram_size.unwrap_or(base.no_repeat_ngram_size),
        }
    }
}

pub fn same_field(a: &Settings, b: &Settings, name: &str) -> bool {
    match name {
        "max_tokens" => a.max_tokens == b.max_tokens,
        "temperature" => a.temperature == b.temperature,
        "top_k" => a.top_k == b.top_k,
        "repetition_penalty" => a.repetition_penalty == b.repetition_penalty,
        "no_repeat_ngram_size" => a.no_repeat_ngram_size == b.no_repeat_ngram_size,
        _ => true,
    }
}

pub fn copy_field(target: &mut Settings, source: &Settings, name: &str) {
    match name {
        "max_tokens" => target.max_tokens = source.max_tokens,
        "temperature" => target.temperature = source.temperature,
        "top_k" => target.top_k = source.top_k,
        "repetition_penalty" => target.repetition_penalty = source.repetition_penalty,
        "no_repeat_ngram_size" => target.no_repeat_ngram_size = source.no_repeat_ngram_size,
        _ => {}
    }
}

pub fn changed_settings(settings: &Settings) -> Chosen {
    let generic = Settings::default();
    SETTING_FIELDS.iter().filter(|name| !same_field(settings, &generic, name)).map(|name| name.to_string()).collect()
}

pub fn is_mini(lineup: Option<&str>) -> bool {
    lineup.map(|text| text.trim().to_lowercase() == "mini").unwrap_or(false)
}

pub fn lineup_defaults(lineup: Option<&str>) -> Settings {
    if is_mini(lineup) {
        Settings::mini()
    } else {
        Settings::default()
    }
}

pub fn model_defaults(lineup: Option<&str>, requested: Option<&Settings>, chosen: Option<&Chosen>) -> Settings {
    let mut base = lineup_defaults(lineup);
    let Some(requested) = requested else {
        return base;
    };
    let names: Chosen = match chosen {
        Some(chosen) => chosen.iter().filter(|name| SETTING_FIELDS.contains(&name.as_str())).cloned().collect(),
        None => changed_settings(requested),
    };
    base.stop = requested.stop.clone();
    for name in names {
        copy_field(&mut base, requested, &name);
    }
    base
}

pub fn settings_json(settings: &Settings) -> Value {
    json!({
        "temperature": float(settings.temperature),
        "top_k": settings.top_k,
        "max_tokens": settings.max_tokens,
        "repetition_penalty": float(settings.repetition_penalty),
        "no_repeat_ngram_size": settings.no_repeat_ngram_size,
    })
}

pub fn settings_line(settings: &Settings) -> String {
    format!(
        "max_tokens={} temperature={} top_k={} repetition_penalty={} no_repeat_ngram_size={}",
        settings.max_tokens,
        py_float(settings.temperature),
        settings.top_k,
        py_float(settings.repetition_penalty),
        settings.no_repeat_ngram_size
    )
}

pub fn py_float(value: f32) -> String {
    let shown = format!("{value}");
    if shown.contains('.') || shown.contains('e') || shown.contains("inf") || shown.contains("NaN") {
        shown
    } else {
        format!("{shown}.0")
    }
}

pub fn validated(settings: &Settings, context_tokens: usize) -> anyhow::Result<Settings> {
    settings.validated(context_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_defaults_follow_the_lineup_and_the_chosen_fields() {
        assert_eq!(model_defaults(Some("mini"), None, None), Settings::mini());
        assert_eq!(model_defaults(Some("nano"), None, None), Settings::default());
        let requested = Settings { temperature: 0.9, ..Settings::default() };
        let mini = model_defaults(Some("Mini"), Some(&requested), None);
        assert_eq!(mini, Settings { temperature: 0.9, ..Settings::mini() });
        let chosen: Chosen = ["max_tokens".to_string()].into_iter().collect();
        let picked = model_defaults(Some("mini"), Some(&Settings { max_tokens: 64, ..Settings::default() }), Some(&chosen));
        assert_eq!(picked, Settings { max_tokens: 64, ..Settings::mini() });
        assert!(changed_settings(&Settings::default()).is_empty());
    }

    #[test]
    fn settings_render_like_python() {
        assert_eq!(settings_line(&Settings::mini()), "max_tokens=1024 temperature=0.7 top_k=1 repetition_penalty=1.1 no_repeat_ngram_size=0");
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(settings_json(&Settings::default())["repetition_penalty"].to_string(), "1.15");
    }
}
