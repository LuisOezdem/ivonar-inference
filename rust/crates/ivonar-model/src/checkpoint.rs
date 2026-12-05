use crate::pickle::{self, DType, TensorRef, Value};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const FORMAT: &str = "ivonar_packed_ternary_inference";
pub const SCHEMA_VERSION: i64 = 1;

pub struct RawTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl RawTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            DType::F32 => self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::F16 => self
                .bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            DType::BF16 => self
                .bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => bail!("tensor of type {other:?} is not floating point"),
        })
    }
}

pub struct Checkpoint {
    pub top: Value,
    pub state: HashMap<String, RawTensor>,
}

fn contiguous(tensor: &TensorRef) -> bool {
    let mut expected = 1usize;
    for (size, stride) in tensor.shape.iter().zip(tensor.stride.iter()).rev() {
        if *size != 1 && *stride != expected {
            return false;
        }
        expected *= size;
    }
    true
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut archive = zip::ZipArchive::new(file).with_context(|| format!("{} is not a checkpoint archive", path.display()))?;
        let pickle_name = (0..archive.len())
            .filter_map(|index| archive.name_for_index(index).map(str::to_string))
            .find(|name| name.ends_with("data.pkl"))
            .ok_or_else(|| anyhow!("{} has no data.pkl", path.display()))?;
        let prefix = pickle_name.trim_end_matches("data.pkl").to_string();
        let mut pickle_bytes = Vec::new();
        archive.by_name(&pickle_name)?.read_to_end(&mut pickle_bytes)?;
        let top = pickle::load(&pickle_bytes)?;
        let format = top.get("format").and_then(|v| v.as_str().map(str::to_string));
        if format.as_deref() != Some(FORMAT) {
            bail!("{} is not an Ivonar packed inference checkpoint", path.display());
        }
        if top.get("schema_version").and_then(|v| v.as_i64()) != Some(SCHEMA_VERSION) {
            bail!("unsupported checkpoint schema version");
        }
        let model_state = top.get("model_state").ok_or_else(|| anyhow!("checkpoint has no model_state"))?;
        let mut storages: HashMap<String, Vec<u8>> = HashMap::new();
        let mut state = HashMap::new();
        for (name, value) in model_state.items().ok_or_else(|| anyhow!("model_state is not a dict"))? {
            let name = name.as_str().ok_or_else(|| anyhow!("model_state key is not a string"))?.to_string();
            let Value::Tensor(tensor) = value else {
                bail!("model_state entry {name} is not a tensor");
            };
            if !contiguous(&tensor) {
                bail!("model_state entry {name} is not contiguous");
            }
            if !storages.contains_key(&tensor.key) {
                let mut bytes = Vec::new();
                archive
                    .by_name(&format!("{prefix}data/{}", tensor.key))
                    .with_context(|| format!("storage {} is missing", tensor.key))?
                    .read_to_end(&mut bytes)?;
                storages.insert(tensor.key.clone(), bytes);
            }
            let storage = &storages[&tensor.key];
            let size = tensor.dtype.size();
            let numel: usize = tensor.shape.iter().product();
            let start = tensor.offset * size;
            let end = start + numel * size;
            if end > storage.len() {
                bail!("model_state entry {name} runs past its storage");
            }
            state.insert(
                name,
                RawTensor { dtype: tensor.dtype, shape: tensor.shape.clone(), bytes: storage[start..end].to_vec() },
            );
        }
        Ok(Self { top, state })
    }

    pub fn meta_str(&self, key: &str) -> Option<String> {
        self.top.get(key).and_then(|v| v.as_str().map(str::to_string))
    }

    pub fn meta_i64(&self, key: &str) -> Option<i64> {
        self.top.get(key).and_then(|v| v.as_i64())
    }
}
