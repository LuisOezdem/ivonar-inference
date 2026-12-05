use crate::checkpoint::{Checkpoint, RawTensor};
use crate::config::{Config, LayerKind};
use crate::pickle::DType;
use anyhow::{anyhow, bail, Result};
use std::collections::{HashMap, HashSet};

pub const GROUP: usize = 128;

pub struct Ternary {
    pub in_features: usize,
    pub out_features: usize,
    pub row_bytes: usize,
    pub groups: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl Ternary {
    pub fn code(&self, row: usize, column: usize) -> u8 {
        (self.packed[row * self.row_bytes + (column >> 2)] >> ((column & 3) * 2)) & 3
    }

    pub fn dequantized_row(&self, row: usize) -> Vec<f32> {
        (0..self.in_features)
            .map(|column| (self.code(row, column) as f32 - 1.0) * self.scales[row * self.groups + column / GROUP])
            .collect()
    }
}

pub struct Mamba {
    pub in_proj: Ternary,
    pub bc_dt_proj: Ternary,
    pub out_proj: Ternary,
    pub decay: Vec<f32>,
    pub theta: Vec<f32>,
    pub skip: Vec<f32>,
    pub conv_taps: Vec<f32>,
    pub conv_bias: Vec<f32>,
    pub conv_width: usize,
}

pub struct Mla {
    pub q_proj: Ternary,
    pub kv_down_proj: Ternary,
    pub k_nope_up_proj: Ternary,
    pub k_rope_proj: Ternary,
    pub v_up_proj: Ternary,
    pub out_proj: Ternary,
}

pub enum Mixer {
    Mamba(Mamba),
    Mla(Mla),
}

pub struct Ffn {
    pub gate_proj: Ternary,
    pub up_proj: Ternary,
    pub down_proj: Ternary,
}

pub struct Block {
    pub mixer_norm: Vec<f32>,
    pub mixer: Mixer,
    pub ffn_norm: Vec<f32>,
    pub ffn: Ffn,
}

pub struct Draft {
    pub hidden_norm: Vec<f32>,
    pub embedding_norm: Vec<f32>,
    pub combine: Ternary,
    pub block: Block,
    pub final_norm: Vec<f32>,
}

pub struct Weights {
    pub config: Config,
    pub token_io: Ternary,
    pub blocks: Vec<Block>,
    pub final_norm: Vec<f32>,
    pub draft: Option<Draft>,
}

struct Reader {
    state: HashMap<String, RawTensor>,
    used: HashSet<String>,
}

impl Reader {
    fn raw(&mut self, key: &str) -> Result<RawTensor> {
        let tensor = self.state.remove(key).ok_or_else(|| anyhow!("model_state misses {key}"))?;
        self.used.insert(key.to_string());
        Ok(tensor)
    }

    fn floats(&mut self, key: &str, numel: usize) -> Result<Vec<f32>> {
        let tensor = self.raw(key)?;
        if tensor.numel() != numel {
            bail!("{key} has {} values, expected {numel}", tensor.numel());
        }
        let values = tensor.to_f32()?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("{key} holds non-finite values");
        }
        Ok(values)
    }

    fn linear(&mut self, prefix: &str, in_features: usize) -> Result<Ternary> {
        let packed = self.raw(&format!("{prefix}.packed_weight"))?;
        if packed.dtype != DType::U8 || packed.shape.len() != 2 {
            bail!("{prefix}.packed_weight must be a two-dimensional uint8 tensor");
        }
        let out_features = packed.shape[0];
        let row_bytes = in_features.div_ceil(4);
        if packed.shape[1] != row_bytes {
            bail!("{prefix}.packed_weight has {} bytes per row, expected {row_bytes}", packed.shape[1]);
        }
        if packed.bytes.iter().any(|byte| (0..4).any(|slot| (byte >> (slot * 2)) & 3 == 3)) {
            bail!("{prefix}.packed_weight holds an invalid ternary code");
        }
        let groups = in_features.div_ceil(GROUP);
        let scales = self.floats(&format!("{prefix}.weight_scales"), out_features * groups)?;
        if scales.iter().any(|v| *v <= 0.0) {
            bail!("{prefix}.weight_scales must be positive");
        }
        let bias_key = format!("{prefix}.bias");
        let bias = if self.state.contains_key(&bias_key) { Some(self.floats(&bias_key, out_features)?) } else { None };
        Ok(Ternary { in_features, out_features, row_bytes, groups, packed: packed.bytes, scales, bias })
    }

    fn expect(&self, layer: &Ternary, name: &str, out: usize) -> Result<()> {
        if layer.out_features != out {
            bail!("{name} has {} outputs, expected {out}", layer.out_features);
        }
        Ok(())
    }

    fn mla(&mut self, prefix: &str, config: &Config) -> Result<Mla> {
        let hidden = config.hidden_dim;
        let mla = Mla {
            q_proj: self.linear(&format!("{prefix}.q_proj"), hidden)?,
            kv_down_proj: self.linear(&format!("{prefix}.kv_down_proj"), hidden)?,
            k_nope_up_proj: self.linear(&format!("{prefix}.k_nope_up_proj"), config.latent_dim)?,
            k_rope_proj: self.linear(&format!("{prefix}.k_rope_proj"), hidden)?,
            v_up_proj: self.linear(&format!("{prefix}.v_up_proj"), config.latent_dim)?,
            out_proj: self.linear(&format!("{prefix}.out_proj"), hidden)?,
        };
        self.expect(&mla.q_proj, "q_proj", hidden)?;
        self.expect(&mla.kv_down_proj, "kv_down_proj", config.latent_dim)?;
        self.expect(&mla.k_nope_up_proj, "k_nope_up_proj", config.num_heads * config.nope_dim())?;
        self.expect(&mla.k_rope_proj, "k_rope_proj", config.rope_keys * config.rope_dim())?;
        self.expect(&mla.v_up_proj, "v_up_proj", hidden)?;
        self.expect(&mla.out_proj, "out_proj", hidden)?;
        Ok(mla)
    }

    fn ffn(&mut self, prefix: &str, config: &Config) -> Result<Ffn> {
        let ffn = Ffn {
            gate_proj: self.linear(&format!("{prefix}.gate_proj"), config.hidden_dim)?,
            up_proj: self.linear(&format!("{prefix}.up_proj"), config.hidden_dim)?,
            down_proj: self.linear(&format!("{prefix}.down_proj"), config.dense_dim)?,
        };
        self.expect(&ffn.gate_proj, "gate_proj", config.dense_dim)?;
        self.expect(&ffn.up_proj, "up_proj", config.dense_dim)?;
        self.expect(&ffn.down_proj, "down_proj", config.hidden_dim)?;
        Ok(ffn)
    }

    fn mamba(&mut self, prefix: &str, config: &Config) -> Result<Mamba> {
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let state = config.state_dim;
        let in_proj = self.linear(&format!("{prefix}.in_proj"), hidden)?;
        let bc_dt_proj = self.linear(&format!("{prefix}.bc_dt_proj"), hidden)?;
        let out_proj = self.linear(&format!("{prefix}.out_proj"), hidden)?;
        self.expect(&in_proj, "in_proj", 2 * hidden)?;
        self.expect(&bc_dt_proj, "bc_dt_proj", 3 * heads * state)?;
        self.expect(&out_proj, "out_proj", hidden)?;
        let log_decay = self.floats(&format!("{prefix}.log_decay"), heads * state)?;
        let decay = log_decay
            .iter()
            .map(|v| {
                let x = *v as f64;
                let softplus = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                -(softplus as f32)
            })
            .collect();
        let theta = self.floats(&format!("{prefix}.theta"), heads * state)?;
        let skip = self.floats(&format!("{prefix}.skip"), hidden)?;
        let conv = self.raw(&format!("{prefix}.conv_weight"))?;
        if conv.shape.len() != 3 || conv.shape[0] != hidden || conv.shape[1] != 1 {
            bail!("{prefix}.conv_weight must have shape [hidden, 1, width]");
        }
        let conv_width = conv.shape[2];
        let conv_taps = conv.to_f32()?;
        let conv_bias = self.floats(&format!("{prefix}.conv_bias"), hidden)?;
        Ok(Mamba { in_proj, bc_dt_proj, out_proj, decay, theta, skip, conv_taps, conv_bias, conv_width })
    }

    fn norm(&mut self, key: &str, hidden: usize) -> Result<Vec<f32>> {
        self.floats(key, hidden)
    }
}

impl Weights {
    pub fn from_checkpoint(checkpoint: Checkpoint) -> Result<Self> {
        let config_value = checkpoint.top.get("config").ok_or_else(|| anyhow!("checkpoint has no config"))?;
        let config = Config::from_value(&config_value)?;
        let mut reader = Reader { state: checkpoint.state, used: HashSet::new() };
        let hidden = config.hidden_dim;
        let token_io = reader.linear("token_io.projection", hidden)?;
        if token_io.out_features != config.vocab_size {
            bail!("token weight has {} rows, config says {}", token_io.out_features, config.vocab_size);
        }
        let mut blocks = Vec::new();
        for (index, kind) in config.layer_types.iter().enumerate() {
            let prefix = format!("blocks.{index}");
            let mixer = match kind {
                LayerKind::Mamba => Mixer::Mamba(reader.mamba(&format!("{prefix}.mixer"), &config)?),
                LayerKind::Mla => Mixer::Mla(reader.mla(&format!("{prefix}.mixer"), &config)?),
            };
            blocks.push(Block {
                mixer_norm: reader.norm(&format!("{prefix}.mixer_norm.weight"), hidden)?,
                mixer,
                ffn_norm: reader.norm(&format!("{prefix}.ffn_norm.weight"), hidden)?,
                ffn: reader.ffn(&format!("{prefix}.ffn"), &config)?,
            });
        }
        let final_norm = reader.norm("final_norm.weight", hidden)?;
        let has_draft = reader.state.keys().any(|key| key.starts_with("mtp."));
        if config.draft_depth > 0 && !has_draft {
            bail!("the config names a draft head but model_state has no mtp entries");
        }
        let draft = if has_draft {
            if config.draft_depth == 0 {
                bail!("model_state carries a draft head that the config does not name");
            }
            let combine = reader.linear("mtp.combine", 2 * hidden)?;
            reader.expect(&combine, "mtp.combine", hidden)?;
            Some(Draft {
                hidden_norm: reader.norm("mtp.hidden_norm.weight", hidden)?,
                embedding_norm: reader.norm("mtp.embedding_norm.weight", hidden)?,
                combine,
                block: Block {
                    mixer_norm: reader.norm("mtp.block.mixer_norm.weight", hidden)?,
                    mixer: Mixer::Mla(reader.mla("mtp.block.mixer", &config)?),
                    ffn_norm: reader.norm("mtp.block.ffn_norm.weight", hidden)?,
                    ffn: reader.ffn("mtp.block.ffn", &config)?,
                },
                final_norm: reader.norm("mtp.final_norm.weight", hidden)?,
            })
        } else {
            None
        };
        if !reader.state.is_empty() {
            let mut left: Vec<_> = reader.state.keys().cloned().collect();
            left.sort();
            left.truncate(5);
            bail!("model_state has entries the model does not use: {}", left.join(", "));
        }
        Ok(Self { config, token_io, blocks, final_norm, draft })
    }
}
