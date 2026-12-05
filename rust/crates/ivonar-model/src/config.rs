use crate::pickle::Value;
use anyhow::{anyhow, bail, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Mamba,
    Mla,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScaling {
    Linear,
    YarnLike,
    None,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub name: String,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub state_dim: usize,
    pub layer_types: Vec<LayerKind>,
    pub dense_dim: usize,
    pub latent_dim: usize,
    pub base_context: usize,
    pub final_context: usize,
    pub rope_base: f32,
    pub rope_scaling: RopeScaling,
    pub architecture_version: i64,
    pub rope_keys: usize,
    pub draft_depth: usize,
}

const CONTRACT: [(&str, &str); 8] = [
    ("architecture", "ivonar_native_ternary"),
    ("ternary_storage", "q2_g128"),
    ("activation_quantization", "int8_per_token"),
    ("output_head_type", "tied_ternary_embedding_head"),
    ("mla_rope_layout", "decoupled_direct_rope"),
    ("mamba_implementation", "ivonar_mamba3_conv_et_mimo"),
    ("mamba_variant", "MIMO"),
    ("ternary_group_size", "128"),
];

fn text(value: &Value) -> String {
    match value {
        Value::Str(text) => text.clone(),
        Value::Int(number) => number.to_string(),
        Value::Bool(flag) => if *flag { "True".into() } else { "False".into() },
        Value::Float(number) => number.to_string(),
        _ => String::new(),
    }
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_heads
    }

    pub fn rope_dim(&self) -> usize {
        ((self.head_dim() / 2) / 2 * 2).max(2)
    }

    pub fn nope_dim(&self) -> usize {
        self.head_dim() - self.rope_dim()
    }

    pub fn from_value(config: &Value) -> Result<Self> {
        let int = |key: &str| config.get(key).and_then(|v| v.as_i64());
        let required = |key: &str| int(key).map(|v| v as usize).ok_or_else(|| anyhow!("config misses {key}"));
        let mut mismatches = Vec::new();
        for (key, expected) in CONTRACT {
            let found = config.get(key).map(|v| text(&v)).unwrap_or_default();
            if found != expected {
                mismatches.push(format!("{key}={found:?}"));
            }
        }
        if config.get("tie_embeddings").and_then(|v| v.as_i64()) != Some(1) {
            mismatches.push("tie_embeddings".to_string());
        }
        let version = int("architecture_version").unwrap_or(0);
        if !(version == 1 || version == 2) {
            mismatches.insert(0, format!("architecture_version={version}"));
        }
        if !mismatches.is_empty() {
            bail!("incompatible Ivonar checkpoint: {}", mismatches.join(", "));
        }
        if int("num_experts").unwrap_or(0) > 0 {
            bail!("mixture-of-experts checkpoints are not supported");
        }
        let hidden_dim = required("hidden_dim")?;
        let num_layers = required("num_layers")?;
        let mut layer_types = Vec::new();
        if let Some(list) = config.get("layer_types").and_then(|v| v.elements()) {
            for item in list {
                layer_types.push(match item.as_str() {
                    Some("mamba") => LayerKind::Mamba,
                    Some("mla") => LayerKind::Mla,
                    _ => bail!("layer_types must name mamba or mla for every layer"),
                });
            }
        }
        if layer_types.is_empty() {
            layer_types = vec![LayerKind::Mamba; num_layers];
        }
        if layer_types.len() != num_layers {
            bail!("layer_types must name mamba or mla for every layer");
        }
        let num_heads = required("num_heads")?;
        let rope_keys = match int("mla_rope_keys").unwrap_or(0) {
            0 => num_heads,
            keys => keys as usize,
        };
        if num_heads % rope_keys != 0 {
            bail!("mla_rope_keys must be 0 or divide num_heads");
        }
        let draft_depth = if version >= 2 { int("mtp_depth").unwrap_or(0) as usize } else { 0 };
        if draft_depth > 1 {
            bail!("mtp_depth must be 0 or 1");
        }
        let dense_dim = match int("dense_intermediate_dim").unwrap_or(0) {
            0 => (int("intermediate_dim").unwrap_or(0) as usize).max(4 * hidden_dim),
            value => value as usize,
        };
        let latent_dim = match int("mla_latent_dim").unwrap_or(0) {
            0 => (hidden_dim / 4).max(128),
            value => value as usize,
        };
        let scaling = config
            .get("longrope_scaling")
            .and_then(|v| v.as_str().map(str::to_lowercase))
            .unwrap_or_else(|| "linear".into());
        Ok(Self {
            name: config.get("name").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default(),
            vocab_size: required("vocab_size")?,
            seq_len: required("seq_len")?,
            hidden_dim,
            num_layers,
            num_heads,
            state_dim: required("state_dim")?,
            layer_types,
            dense_dim,
            latent_dim,
            base_context: int("base_context").unwrap_or(8192) as usize,
            final_context: int("final_context").unwrap_or(8192) as usize,
            rope_base: config.get("rope_base").and_then(|v| v.as_f64()).unwrap_or(10000.0) as f32,
            rope_scaling: match scaling.trim() {
                "linear" => RopeScaling::Linear,
                "yarn_like" => RopeScaling::YarnLike,
                "none" => RopeScaling::None,
                other => bail!("unsupported rope scaling {other}"),
            },
            architecture_version: version,
            rope_keys,
            draft_depth,
        })
    }
}
