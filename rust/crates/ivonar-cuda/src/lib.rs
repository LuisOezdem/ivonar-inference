mod driver;
pub mod plan;

mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}

use anyhow::{anyhow, bail, Context, Result};
use driver::{Buffer, Function, Gpu, GraphHandle, HostBuffer, Module, Ptr, StreamHandle};
use flate2::read::ZlibDecoder;
use half::f16;
use ivonar_model::config::Config;
use ivonar_model::reference::{Rope, DT_MAX, DT_MIN, NORM_CLIP, NORM_EPS};
use ivonar_model::weights::{Block, Mixer, Ternary, Weights};
use plan::{Plan, Shape, TILE};
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Read;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

const THREADS: usize = 256;
const CHUNK: usize = 64;
const NARROW_WIDTH: usize = 4 * THREADS;
const MID_WIDTH: usize = 8 * THREADS;
const BLOCKS_PER_SM: usize = 4;
const INITIAL_CACHE_ROWS: usize = 4096;
const ATTENTION_THREADS: usize = 64;
const RECURRENT_DIMS: usize = 16;
const ROW_ALIGNMENT: usize = 16;
const DEFAULT_SPLITS: usize = 4;
const TARGET_THREADS: usize = 5120;
const WIDE_CHUNKS: usize = NARROW_WIDTH / CHUNK;
const HEAD_LANES: usize = 4;
const TILE_SPLITS: usize = 1;
const LATENT_THREADS: usize = 128;
const LATENT_BLOCKS_PER_SM: usize = 3;
const LATENT_TILE_SPLITS: usize = 16;
const SWEEP_ROWS: usize = 16;
const MMA_ROWS: usize = 16;
const MMA_STACKS: usize = 2;
const WIDE_FEATURES: usize = 4096;
const WIDE_PARTS: usize = 4;
const WIDE_STACKS: usize = 3;
const SAMPLE_THREADS: usize = 1024;
const BURST: usize = 16;
const SPECULATION_BURSTS: [usize; 4] = [1, 2, 4, 8];
const QUANT_PAIR_THREADS: usize = 1024;
const BOUND_GROUP: usize = 64;
const VERIFY_THREADS: usize = plan::MAX_TOP_K.div_ceil(32) * 32;
const TOP_LIST: usize = 1 + 2 * plan::MAX_TOP_K;
const NEG_INF_BITS: u32 = 0xff80_0000;

pub fn available() -> bool {
    match driver::api() {
        Ok(api) => {
            let mut count = 0;
            unsafe { (api.device_count)(&mut count) == 0 && count > 0 }
        }
        Err(_) => false,
    }
}

pub fn kernel_variants() -> usize {
    kernels::VARIANTS.len()
}

pub struct Forward {
    pub hidden: Vec<f32>,
    pub logits: Vec<Vec<f32>>,
}

fn width_suffix(width: usize) -> &'static str {
    if width <= NARROW_WIDTH {
        ""
    } else if width <= MID_WIDTH {
        "_mid"
    } else {
        "_wide"
    }
}

fn lanes_for(chunks: usize, rows: usize, max_lanes: usize) -> usize {
    let mut lanes = 2;
    while lanes < max_lanes && (rows * lanes < TARGET_THREADS || (chunks > WIDE_CHUNKS && chunks > 2 * lanes)) {
        lanes *= 2;
    }
    lanes
}

fn host_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inverse = 1.0 / (mean + NORM_EPS).sqrt();
    x.iter().zip(weight).map(|(v, w)| (v * inverse).clamp(-NORM_CLIP, NORM_CLIP) * w).collect()
}

#[derive(Clone, Copy)]
struct Matrix {
    packed: Ptr,
    scales: Ptr,
    bias: Ptr,
    rows: usize,
    in_features: usize,
    row_bytes: usize,
    groups: usize,
    lanes: usize,
    bytes: usize,
}

impl Matrix {
    fn grid(&self) -> usize {
        self.rows.div_ceil(THREADS / self.lanes)
    }

    fn wide(&self) -> bool {
        self.in_features > NARROW_WIDTH
    }
}

struct MambaMats {
    entry: Matrix,
    out: Matrix,
    decay: Ptr,
    theta: Ptr,
    skip: Ptr,
    conv_weight: Ptr,
    conv_bias: Ptr,
    width: usize,
    dims: usize,
}

struct MlaMats {
    entry: Matrix,
    uk: Option<Matrix>,
    uv: Option<Matrix>,
    up: Option<Matrix>,
    out: Matrix,
}

enum MixerMats {
    Mamba(MambaMats),
    Mla(MlaMats),
}

struct Layer {
    mixer_norm: Ptr,
    ffn_norm: Ptr,
    mixer: MixerMats,
    gate_up: Matrix,
    down: Matrix,
}

struct DraftMats {
    combine: Matrix,
    mla: MlaMats,
    gate_up: Matrix,
    down: Matrix,
    hidden_norm: Ptr,
    embedding_norm: Ptr,
    mixer_norm: Ptr,
    ffn_norm: Ptr,
    final_norm: Ptr,
}

struct Uploader {
    gpu: Arc<Gpu>,
    storage: Vec<Buffer>,
    arena: Option<Buffer>,
    used: usize,
}

impl Uploader {
    fn place<T: Copy>(&mut self, values: &[T]) -> Result<Ptr> {
        let bytes = std::mem::size_of_val(values);
        if let Some(arena) = &self.arena {
            let start = self.used.div_ceil(256) * 256;
            if start + bytes <= arena.bytes {
                arena.write_at(start, values)?;
                self.used = start + bytes;
                return Ok(arena.ptr + start as u64);
            }
        }
        self.plain(values)
    }

    fn plain<T: Copy>(&mut self, values: &[T]) -> Result<Ptr> {
        let buffer = self.gpu.upload(values)?;
        let ptr = buffer.ptr;
        self.storage.push(buffer);
        Ok(ptr)
    }

    fn matrix(&mut self, layers: &[&Ternary], interleave: bool, max_lanes: usize, lanes: usize) -> Result<Matrix> {
        let first = layers[0];
        let in_features = first.in_features;
        for layer in layers {
            if layer.in_features != in_features {
                bail!("fused projections must share their input width");
            }
            if interleave && layer.out_features != first.out_features {
                bail!("interleaved projections must share their output width");
            }
        }
        let row_bytes = first.row_bytes;
        let padded = row_bytes.div_ceil(ROW_ALIGNMENT) * ROW_ALIGNMENT;
        let groups = first.groups;
        let order: Vec<(usize, usize)> = if interleave {
            (0..first.out_features).flat_map(|row| (0..layers.len()).map(move |which| (which, row))).collect()
        } else {
            layers.iter().enumerate().flat_map(|(which, layer)| (0..layer.out_features).map(move |row| (which, row))).collect()
        };
        let rows = order.len();
        let mut packed = vec![0u8; rows * padded];
        let mut scales = vec![f16::ZERO; rows * groups];
        let with_bias = layers.iter().filter(|layer| layer.bias.is_some()).count();
        if with_bias != 0 && with_bias != layers.len() {
            bail!("fused projections must all carry a bias or none");
        }
        let mut bias = if with_bias > 0 { vec![0.0f32; rows] } else { Vec::new() };
        for (index, (which, row)) in order.iter().enumerate() {
            let layer = layers[*which];
            packed[index * padded..index * padded + row_bytes]
                .copy_from_slice(&layer.packed[row * row_bytes..(row + 1) * row_bytes]);
            for group in 0..groups {
                scales[index * groups + group] = f16::from_f32(layer.scales[row * groups + group]);
            }
            if let Some(values) = &layer.bias {
                bias[index] = values[*row];
            }
        }
        let packed_ptr = self.place(packed.as_slice())?;
        let scales_ptr = self.place(scales.as_slice())?;
        let bias_ptr = if bias.is_empty() { 0 } else { self.place(bias.as_slice())? };
        let chunks = in_features.div_ceil(CHUNK);
        Ok(Matrix {
            packed: packed_ptr,
            scales: scales_ptr,
            bias: bias_ptr,
            rows,
            in_features,
            row_bytes: padded,
            groups,
            lanes: if lanes > 0 { lanes } else { lanes_for(chunks, rows, max_lanes) },
            bytes: packed.len(),
        })
    }
}

#[derive(Clone, Copy)]
enum Arg {
    P(Ptr),
    I(i64),
    F(f32),
}

struct Launch {
    function: Function,
    name: String,
    grid: [u32; 3],
    block: [u32; 3],
    values: Box<[u64]>,
    params: Box<[*mut c_void]>,
    prefetch: Option<usize>,
    matrix: Option<(Ptr, usize)>,
}

unsafe impl Send for Launch {}
unsafe impl Sync for Launch {}

impl Launch {
    fn run(&self, gpu: &Gpu, stream: &StreamHandle) -> Result<()> {
        let status = unsafe {
            (gpu.api.launch)(
                self.function,
                self.grid[0],
                self.grid[1],
                self.grid[2],
                self.block[0],
                self.block[1],
                self.block[2],
                0,
                stream.stream,
                self.params.as_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            )
        };
        driver::check(status, &format!("launching {}", self.name))
    }
}

struct Inner {
    gpu: Arc<Gpu>,
    module: Module,
    functions: Mutex<HashMap<String, Function>>,
    config: Config,
    shape: Shape,
    plan: Plan,
    token: Matrix,
    layers: Vec<Layer>,
    final_norm: Ptr,
    final_norm_host: Vec<f32>,
    rope: Ptr,
    ones: Ptr,
    seen: Ptr,
    _storage: Vec<Buffer>,
    arena: Option<(Ptr, usize)>,
    persisting: bool,
    sms: usize,
    max_blocks: usize,
    latent_splits: usize,
    max_len: usize,
    capability: (i32, i32),
    max_shared: usize,
    arch: u32,
    device_name: String,
    weight_bytes: usize,
    mixer_width: usize,
    kv_width: usize,
    attention_scale: f32,
    tile_ok: Mutex<Option<bool>>,
    draft: Option<DraftMats>,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

pub struct CudaModel {
    inner: Arc<Inner>,
}

fn unpacked(ptx: &[u8]) -> Result<String> {
    let mut text = String::new();
    ZlibDecoder::new(ptx).read_to_string(&mut text).context("unpacking the CUDA kernels")?;
    Ok(text)
}

fn shape_of(weights: &Weights) -> Shape {
    let config = &weights.config;
    let conv_width = weights
        .blocks
        .iter()
        .find_map(|block| match &block.mixer {
            Mixer::Mamba(m) => Some(m.conv_width),
            Mixer::Mla(_) => None,
        })
        .unwrap_or(4);
    Shape {
        hidden: config.hidden_dim,
        heads: config.num_heads,
        head_dim: config.head_dim(),
        rope_dim: config.rope_dim(),
        latent: config.latent_dim,
        rope_keys: config.rope_keys,
        dense: config.dense_dim,
        state: config.state_dim,
        conv_width,
        attention: weights.blocks.iter().any(|block| matches!(block.mixer, Mixer::Mla(_))),
        draft: weights.draft.is_some(),
    }
}

fn rope_table(config: &Config, head_dim: usize, rope_dim: usize) -> Vec<f32> {
    let rope = Rope::new(config);
    let half = head_dim / 2;
    let nope_pairs = (head_dim - rope_dim) / 2;
    let max_len = config.seq_len;
    let mut table = vec![0.0f32; max_len * half * 2];
    let mut unit = vec![0.0f32; rope_dim];
    for position in 0..max_len {
        let row = &mut table[position * half * 2..(position + 1) * half * 2];
        for pair in 0..nope_pairs {
            row[2 * pair] = 1.0;
        }
        for pair in 0..rope_dim / 2 {
            unit[2 * pair] = 1.0;
            unit[2 * pair + 1] = 0.0;
        }
        rope.rotate(&mut unit, position);
        row[nope_pairs * 2..].copy_from_slice(&unit);
    }
    table
}

impl CudaModel {
    pub fn load(weights: Weights, device: usize, cache_mode: &str) -> Result<CudaModel> {
        let gpu = Gpu::open(device)?;
        let config = weights.config.clone();
        let shape = shape_of(&weights);
        if !shape.head_dim.is_multiple_of(2) {
            bail!("ternary kernels need an even head_dim");
        }
        let capability = (gpu.attribute(driver::ATTR_CAPABILITY_MAJOR)?, gpu.attribute(driver::ATTR_CAPABILITY_MINOR)?);
        let max_shared = gpu.attribute(driver::ATTR_MAX_SHARED_PER_BLOCK)? as usize;
        let sms = gpu.attribute(driver::ATTR_MULTIPROCESSOR_COUNT)? as usize;
        let planned = plan::plan(&shape, cache_mode, capability.0 >= 8).map_err(|e| anyhow!(e))?;
        for block in &weights.blocks {
            if let Mixer::Mamba(m) = &block.mixer {
                if config.state_dim * shape.head_dim > 1024 || config.state_dim > 512 {
                    bail!("ternary kernels need state_dim times head_dim of at most 1024");
                }
                if m.conv_width < 2 {
                    bail!("ternary kernels need a convolution of at least two taps");
                }
            }
        }
        let key = plan::define_key(&planned.defines);
        let device_arch = (capability.0 * 10 + capability.1) as u32;
        let variant = kernels::VARIANTS
            .iter()
            .filter(|variant| variant.defines == key && variant.arch <= device_arch)
            .max_by_key(|variant| variant.arch)
            .ok_or_else(|| {
                if kernels::VARIANTS.is_empty() {
                    anyhow!("ivonar-cuda was built without CUDA kernels (no nvcc at build time); rebuild with IVONAR_NVCC pointing to nvcc")
                } else {
                    anyhow!(
                        "ivonar-cuda carries no kernels for this model and GPU (sm_{device_arch}, {} cache, defines {key})",
                        planned.mode
                    )
                }
            })?;
        let module = gpu.load_module(&unpacked(variant.ptx)?)?;
        let persisting_capacity = {
            let limit = gpu.attribute(driver::ATTR_MAX_PERSISTING_L2).unwrap_or(0);
            let window = gpu.attribute(driver::ATTR_MAX_ACCESS_WINDOW).unwrap_or(0);
            limit.min(window).max(0) as usize
        };
        let before = gpu.allocated.load(Ordering::Relaxed);
        let arena = if persisting_capacity > 0 { Some(gpu.alloc(persisting_capacity)?) } else { None };
        let mut up = Uploader { gpu: gpu.clone(), storage: Vec::new(), arena, used: 0 };
        let latent = planned.mode != "full";
        let token = up.matrix(&[&weights.token_io], false, 32, HEAD_LANES)?;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = shape.head_dim;
        let mut mixer_width = hidden;
        let mut kv_width = 0;
        let mut layers = Vec::new();
        let rope_group = planned.rope_group;
        for block in weights.blocks.iter() {
            let Block { mixer_norm, mixer, ffn_norm, ffn } = block;
            let mixer = match mixer {
                Mixer::Mamba(m) => {
                    mixer_width = mixer_width.max(2 * hidden + 3 * heads * config.state_dim);
                    let entry = up.matrix(&[&m.in_proj, &m.bc_dt_proj], false, 32, 0)?;
                    let mut dims = head_dim;
                    while dims > RECURRENT_DIMS && dims.is_multiple_of(2) && (dims / 2) * config.state_dim >= 32 {
                        dims /= 2;
                    }
                    let decay = up.plain(m.decay.as_slice())?;
                    let theta = up.plain(m.theta.as_slice())?;
                    let skip = up.plain(m.skip.as_slice())?;
                    let conv_weight = up.plain(m.conv_taps.as_slice())?;
                    let conv_bias = up.plain(m.conv_bias.as_slice())?;
                    let out = up.matrix(&[&m.out_proj], false, 32, 0)?;
                    MixerMats::Mamba(MambaMats { entry, out, decay, theta, skip, conv_weight, conv_bias, width: m.conv_width, dims })
                }
                Mixer::Mla(m) => {
                    if heads / config.rope_keys != rope_group {
                        bail!("ternary kernels need the same number of heads per rotary key in every attention block");
                    }
                    mixer_width = mixer_width.max(hidden + config.latent_dim + config.rope_keys * shape.rope_dim);
                    kv_width = kv_width.max(heads * config.nope_dim() + hidden);
                    let entry = up.matrix(&[&m.q_proj, &m.kv_down_proj, &m.k_rope_proj], false, 32, 0)?;
                    if latent {
                        let uk = up.matrix(&[&m.k_nope_up_proj], false, 32, 0)?;
                        let uv = up.matrix(&[&m.v_up_proj], false, 32, 0)?;
                        let out = up.matrix(&[&m.out_proj], false, 32, 0)?;
                        MixerMats::Mla(MlaMats { entry, uk: Some(uk), uv: Some(uv), up: None, out })
                    } else {
                        let up_matrix = up.matrix(&[&m.k_nope_up_proj, &m.v_up_proj], false, 32, 0)?;
                        let out = up.matrix(&[&m.out_proj], false, 32, 0)?;
                        MixerMats::Mla(MlaMats { entry, uk: None, uv: None, up: Some(up_matrix), out })
                    }
                }
            };
            let gate_up = up.matrix(&[&ffn.gate_proj, &ffn.up_proj], true, 16, 0)?;
            let down = up.matrix(&[&ffn.down_proj], false, 32, 0)?;
            let mixer_norm = up.plain(mixer_norm.as_slice())?;
            let ffn_norm = up.plain(ffn_norm.as_slice())?;
            layers.push(Layer { mixer_norm, ffn_norm, mixer, gate_up, down });
        }
        let draft = match (&weights.draft, latent) {
            (Some(d), true) => {
                let Mixer::Mla(m) = &d.block.mixer else { bail!("the draft block must be an attention block") };
                let combine = up.matrix(&[&d.combine], false, 32, 0)?;
                let entry = up.matrix(&[&m.q_proj, &m.kv_down_proj, &m.k_rope_proj], false, 32, 0)?;
                let out = up.matrix(&[&m.out_proj], false, 32, 0)?;
                let gate_up = up.matrix(&[&d.block.ffn.gate_proj, &d.block.ffn.up_proj], true, 16, 0)?;
                let down = up.matrix(&[&d.block.ffn.down_proj], false, 32, 0)?;
                let uk = up.matrix(&[&m.k_nope_up_proj], false, 32, 0)?;
                let uv = up.matrix(&[&m.v_up_proj], false, 32, 0)?;
                Some(DraftMats {
                    combine,
                    mla: MlaMats { entry, uk: Some(uk), uv: Some(uv), up: None, out },
                    gate_up,
                    down,
                    hidden_norm: up.plain(d.hidden_norm.as_slice())?,
                    embedding_norm: up.plain(d.embedding_norm.as_slice())?,
                    mixer_norm: up.plain(d.block.mixer_norm.as_slice())?,
                    ffn_norm: up.plain(d.block.ffn_norm.as_slice())?,
                    final_norm: up.plain(d.final_norm.as_slice())?,
                })
            }
            _ => None,
        };
        let final_norm = up.plain(weights.final_norm.as_slice())?;
        let max_len = config.seq_len;
        let rope = if shape.attention { up.plain(rope_table(&config, head_dim, shape.rope_dim).as_slice())? } else { 0 };
        let ones = up.plain(&[1.0f32, 1.0, 1.0, 1.0][..])?;
        let seen = up.plain(vec![0u8; config.vocab_size.div_ceil(4) * 4].as_slice())?;
        let used = up.used;
        let Uploader { storage: mut stored, arena, .. } = up;
        let mut arena_info = None;
        let mut persisting = false;
        if let Some(buffer) = arena {
            if used > 0 {
                arena_info = Some((buffer.ptr, used));
                persisting = gpu.reserve_persisting(used).is_ok();
            }
            stored.push(buffer);
        }
        let weight_bytes = gpu.allocated.load(Ordering::Relaxed) - before;
        let latent_splits = if latent {
            (LATENT_BLOCKS_PER_SM * sms / planned.head_split).clamp(1, plan::LATENT_MAX_SPLITS)
        } else {
            1
        };
        let inner = Inner {
            device_name: gpu.name(),
            gpu,
            module,
            functions: Mutex::new(HashMap::new()),
            final_norm_host: weights.final_norm.clone(),
            config,
            shape,
            plan: planned,
            token,
            layers,
            final_norm,
            rope,
            ones,
            seen,
            _storage: stored,
            arena: arena_info,
            persisting,
            sms,
            max_blocks: (sms * BLOCKS_PER_SM).max(1),
            latent_splits,
            max_len,
            capability,
            max_shared,
            arch: variant.arch,
            weight_bytes,
            mixer_width,
            kv_width: kv_width.max(1),
            attention_scale: 1.0 / (head_dim as f32).sqrt(),
            tile_ok: Mutex::new(None),
            draft,
        };
        Ok(CudaModel { inner: Arc::new(inner) })
    }

    pub fn config(&self) -> &Config {
        &self.inner.config
    }

    pub fn cache_mode(&self) -> &str {
        &self.inner.plan.mode
    }

    pub fn cache_note(&self) -> Option<&str> {
        self.inner.plan.note.as_deref()
    }

    pub fn weight_bytes(&self) -> usize {
        self.inner.weight_bytes
    }

    pub fn allocated_bytes(&self) -> usize {
        self.inner.gpu.allocated.load(Ordering::Relaxed)
    }

    pub fn device_memory(&self) -> Result<(usize, usize)> {
        self.inner.gpu.bind()?;
        self.inner.gpu.memory()
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let config = &self.inner.config;
        let attention = self.inner.layers.iter().filter(|layer| matches!(layer.mixer, MixerMats::Mla(_))).count()
            + usize::from(self.inner.draft.is_some());
        let keys = config.rope_keys * self.inner.shape.rope_dim;
        let per_layer = match self.inner.plan.mode.as_str() {
            "latent8" => config.latent_dim + keys + 4 + 2 * (keys / plan::LATENT8_GROUP),
            "latent" => config.latent_dim + 2 * keys + 4,
            _ => 4 * config.num_heads * self.inner.shape.head_dim,
        };
        attention * per_layer
    }

    pub fn describe(&self) -> String {
        let inner = &self.inner;
        let persisted = match inner.arena {
            Some((_, used)) if inner.persisting => format!(", {:.1} MiB of weights pinned in L2", used as f64 / 1048576.0),
            _ => String::new(),
        };
        let note = inner.plan.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default();
        format!(
            "CUDA {} (sm_{}{}, {} SMs), PTX compute_{} from {}, {} cache{}, {:.1} MiB on the GPU for weights{}, prompts read on {} cores",
            inner.device_name,
            inner.capability.0,
            inner.capability.1,
            inner.sms,
            inner.arch,
            if kernels::NVCC_VERSION.is_empty() { "nvcc" } else { kernels::NVCC_VERSION },
            inner.plan.mode,
            note,
            inner.weight_bytes as f64 / 1048576.0,
            persisted,
            if inner.plan.tensor { "tensor" } else { "CUDA" },
        )
    }

    pub fn session(&self) -> Result<CudaSession> {
        CudaSession::new(self.inner.clone())
    }

    fn check_session(&self, session: &CudaSession) -> Result<()> {
        if !Arc::ptr_eq(&session.inner, &self.inner) {
            bail!("the session belongs to another model");
        }
        self.inner.gpu.bind()
    }

    fn check_tokens(&self, session: &CudaSession, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            bail!("forward needs at least one token");
        }
        let vocab = self.inner.config.vocab_size;
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= vocab) {
            bail!("token {bad} lies outside the vocabulary of {vocab}");
        }
        if session.position + tokens.len() > self.inner.max_len {
            bail!("the session has no room for {} more tokens", tokens.len());
        }
        Ok(())
    }

    pub fn forward(&self, session: &mut CudaSession, tokens: &[u32], all_logits: bool) -> Result<Forward> {
        self.check_session(session)?;
        self.check_tokens(session, tokens)?;
        if tokens.len() == 1 {
            session.step(tokens[0])
        } else {
            session.prefill(tokens, all_logits)
        }
    }

    pub fn read(&self, session: &mut CudaSession, tokens: &[u32], next: Option<u32>) -> Result<()> {
        self.check_session(session)?;
        self.check_tokens(session, tokens)?;
        session.read(tokens, next)
    }

    pub fn configure_sampling(&self, session: &mut CudaSession, temperature: f32, top_k: usize, penalty: f32, penalized_ids: &[u32]) -> Result<()> {
        self.check_session(session)?;
        session.configure_sampling(temperature, top_k, penalty, penalized_ids)
    }

    pub fn set_penalty(&self, session: &mut CudaSession, value: f32) -> Result<()> {
        self.check_session(session)?;
        session.set_penalty(value)
    }

    pub fn sample(&self, session: &mut CudaSession) -> Result<u32> {
        self.check_session(session)?;
        session.sample()
    }

    pub fn advance(&self, session: &mut CudaSession, token: u32) -> Result<u32> {
        self.check_session(session)?;
        if token as usize >= self.inner.config.vocab_size {
            bail!("token {token} lies outside the vocabulary");
        }
        session.advance(token)
    }

    pub fn advance_many(&self, session: &mut CudaSession, count: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.check_session(session)?;
        session.advance_many(count, stop_ids, true)
    }

    pub fn advance_many_single(&self, session: &mut CudaSession, count: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.check_session(session)?;
        session.advance_many(count, stop_ids, false)
    }

    pub fn resample_without(&self, session: &mut CudaSession, banned: &[u32]) -> Result<Option<u32>> {
        self.check_session(session)?;
        session.resample_without(banned)
    }

    pub fn logits(&self, session: &mut CudaSession) -> Result<Vec<f32>> {
        self.check_session(session)?;
        session.logits()
    }

    pub fn has_draft(&self) -> bool {
        self.inner.draft.is_some()
    }

    pub fn greedy_speculative(&self, session: &mut CudaSession, first_token: u32, max_tokens: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.check_session(session)?;
        if first_token as usize >= self.inner.config.vocab_size {
            bail!("token {first_token} lies outside the vocabulary");
        }
        session.greedy_speculative(first_token, max_tokens, stop_ids)
    }

    pub fn greedy(&self, session: &mut CudaSession, first_token: u32, max_tokens: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.check_session(session)?;
        if first_token as usize >= self.inner.config.vocab_size {
            bail!("token {first_token} lies outside the vocabulary");
        }
        session.greedy(first_token, max_tokens, stop_ids)
    }
}

impl Inner {
    fn function(&self, name: &str) -> Result<Function> {
        let mut functions = self.functions.lock().map_err(|_| anyhow!("kernel table poisoned"))?;
        if let Some(function) = functions.get(name) {
            return Ok(*function);
        }
        let function = self.gpu.function(self.module, name)?;
        functions.insert(name.to_string(), function);
        Ok(function)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        name: &str,
        grid: [usize; 3],
        block: [usize; 3],
        args: &[Arg],
        prefetch: bool,
        matrix: Option<&Matrix>,
    ) -> Result<Launch> {
        let function = self.function(name)?;
        let mut values: Vec<u64> = args
            .iter()
            .map(|arg| match arg {
                Arg::P(ptr) => *ptr,
                Arg::I(value) => (*value as i32) as u32 as u64,
                Arg::F(value) => value.to_bits() as u64,
            })
            .collect();
        let slot = if prefetch {
            values.push(0);
            values.push(0);
            Some(values.len() - 2)
        } else {
            None
        };
        let values = values.into_boxed_slice();
        let params: Box<[*mut c_void]> = values.iter().map(|value| value as *const u64 as *mut c_void).collect();
        Ok(Launch {
            function,
            name: name.to_string(),
            grid: grid.map(|v| v as u32),
            block: block.map(|v| v as u32),
            values,
            params,
            prefetch: slot,
            matrix: matrix.map(|m| (m.packed, m.bytes)),
        })
    }

    fn pinned(&self, ptr: Ptr) -> bool {
        match self.arena {
            Some((base, used)) if used > 0 => base <= ptr && ptr < base + used as u64,
            _ => false,
        }
    }

    fn link_prefetch(&self, launches: &mut [Launch]) {
        let mut upcoming: Option<(Ptr, usize)> = None;
        for launch in launches.iter_mut().rev() {
            if let (Some(slot), Some((ptr, bytes))) = (launch.prefetch, upcoming) {
                if !self.pinned(ptr) {
                    launch.values[slot] = ptr;
                    launch.values[slot + 1] = (bytes as i32) as u32 as u64;
                }
            }
            if launch.matrix.is_some() {
                upcoming = launch.matrix;
            }
        }
    }

    fn fits(&self, launches: &[Launch]) -> Result<bool> {
        for launch in launches {
            let static_shared = self.gpu.function_attribute(launch.function, driver::FUNC_STATIC_SHARED)? as usize;
            let max_threads = self.gpu.function_attribute(launch.function, driver::FUNC_MAX_THREADS)? as usize;
            let threads = (launch.block[0] * launch.block[1] * launch.block[2]) as usize;
            if static_shared > self.max_shared || threads > max_threads {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn blocks(&self, tiles: usize) -> usize {
        let per_block = tiles.div_ceil(self.max_blocks);
        tiles.div_ceil(per_block)
    }

    fn tile_splits(&self) -> usize {
        if self.plan.sweep {
            (self.sms / 4).clamp(4, 32)
        } else {
            LATENT_TILE_SPLITS
        }
    }
}

struct Buffers {
    token: Buffer,
    position: Buffer,
    zero: Buffer,
    scratch: Buffer,
    residual: Buffer,
    mixer_in: Buffer,
    mixer_out: Buffer,
    kv: Buffer,
    ffn_mid: Buffer,
    partials: Buffer,
    q8: Buffer,
    q8sum: Buffer,
    q8scale: Buffer,
    logits: Buffer,
    lat_values: Buffer,
    lat_partials: Buffer,
    attn_out: Buffer,
    tile_tokens: Buffer,
    tile_valid: Buffer,
    tile_extra: Buffer,
    residual_tile: Buffer,
    mixer_in_tile: Buffer,
    mixer_out_tile: Buffer,
    kv_tile: Buffer,
    ffn_tile: Buffer,
    partials_tile: Buffer,
    q8_tile: Buffer,
    xsum_tile: Buffer,
    scale_tile: Buffer,
    lat_values_tile: Buffer,
    lat_queries_tile: Buffer,
    lat_partials_tile: Buffer,
    attn_out_tile: Buffer,
}

enum LayerState {
    Mamba { ssm: Buffer, prev: Buffer, conv: Buffer },
    Attention { slot: usize, caches: Vec<Buffer> },
}

struct Spec {
    pair_tokens: Buffer,
    draft_tokens: Buffer,
    accepted: Buffer,
    emitted: Buffer,
    spec_uniform: Buffer,
    target_list: Buffer,
    draft_list: Buffer,
    bonus: Buffer,
    discarded: Buffer,
    residual_pair: Buffer,
    mixer_in_pair: Buffer,
    mixer_out_pair: Buffer,
    lat_values_pair: Buffer,
    lat_partials_pair: Buffer,
    attn_out_pair: Buffer,
    ffn_pair: Buffer,
    q8_pair: Buffer,
    xsum_pair: Buffer,
    scale_pair: Buffer,
    logits_pair: Buffer,
    combine_pair: Buffer,
    draft_residual_pair: Buffer,
    draft_logits: Buffer,
    tile_next: Buffer,
    combine_tile: Buffer,
    draft_residual_tile: Buffer,
    mids: Vec<Option<[Buffer; 3]>>,
    slot: usize,
    trunk: Vec<Launch>,
    verify: Vec<Launch>,
    body: Vec<Launch>,
    greedy: Vec<Launch>,
    sampled: Vec<Vec<Launch>>,
    tails: Vec<Vec<Launch>>,
    graphs: HashMap<(bool, usize), Option<GraphHandle>>,
    draft_graphs: HashMap<bool, Option<GraphHandle>>,
    live: Option<bool>,
    accepted_host: i64,
    last: u32,
    steps: usize,
    tokens: usize,
}

struct SpecLists {
    trunk: Vec<Launch>,
    verify: Vec<Launch>,
    body: Vec<Launch>,
    greedy: Vec<Launch>,
    sampled: Vec<Vec<Launch>>,
    tails: Vec<Vec<Launch>>,
}

struct Sampling {
    temperature: Buffer,
    penalty: Buffer,
    inverse: Buffer,
    top_k: Buffer,
    seen: Buffer,
    bounds: Buffer,
    uniform: Buffer,
    masked: Buffer,
    sample: Vec<Launch>,
    resample: Vec<Launch>,
    advance_graph: Option<Option<GraphHandle>>,
    greedy: bool,
    rng: u64,
}

impl Spec {
    fn buffers(&self) -> Vec<&Buffer> {
        let mut all = vec![
            &self.pair_tokens, &self.draft_tokens, &self.accepted, &self.emitted, &self.spec_uniform, &self.target_list,
            &self.draft_list, &self.bonus, &self.discarded, &self.residual_pair,
            &self.mixer_in_pair, &self.mixer_out_pair, &self.lat_values_pair, &self.lat_partials_pair, &self.attn_out_pair,
            &self.ffn_pair, &self.q8_pair, &self.xsum_pair, &self.scale_pair, &self.logits_pair, &self.combine_pair,
            &self.draft_residual_pair, &self.draft_logits, &self.tile_next, &self.combine_tile, &self.draft_residual_tile,
        ];
        for mid in self.mids.iter().flatten() {
            all.extend(mid.iter());
        }
        all
    }
}

pub struct Snapshot {
    position: usize,
    storage: Buffer,
}

pub struct CudaSession {
    inner: Arc<Inner>,
    stream: StreamHandle,
    position: usize,
    b: Buffers,
    states: Vec<LayerState>,
    cache_table: Buffer,
    table_width: usize,
    cache_rows: usize,
    decode: Vec<Launch>,
    greedy_tail: Vec<Launch>,
    tile: Option<Vec<Launch>>,
    tile_head: Option<(Buffer, Vec<Launch>)>,
    decode_graph: Option<GraphHandle>,
    greedy_graph: Option<GraphHandle>,
    tile_graph: Option<GraphHandle>,
    graphs_tried: [bool; 3],
    hidden_all: Option<Buffer>,
    pinned: HostBuffer,
    staging: HostBuffer,
    spec: Option<Spec>,
    smp: Sampling,
    token: Option<u32>,
}

impl CudaSession {
    fn new(inner: Arc<Inner>) -> Result<Self> {
        inner.gpu.bind()?;
        let gpu = inner.gpu.clone();
        let stream = gpu.stream()?;
        let config = &inner.config;
        let shape = &inner.shape;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = shape.head_dim;
        let dense = config.dense_dim;
        let vocab = config.vocab_size;
        let max_chunks = inner.plan.max_chunks;
        let mixer_width = inner.mixer_width;
        let kv_width = inner.kv_width;
        let latent = inner.plan.mode != "full";
        let latent_dim = config.latent_dim;
        let rope_dim = shape.rope_dim;
        let query_stride = latent_dim + rope_dim;
        let partial_floats = latent_dim + plan::LATENT_LEAD;
        let f = |count: usize| gpu.alloc(4 * count.max(1));
        let partial_stride = heads * TILE_SPLITS * (head_dim + 2);
        let sweep = inner.plan.sweep;
        let b = Buffers {
            token: gpu.alloc(16)?,
            position: gpu.alloc(8)?,
            zero: gpu.alloc(8)?,
            scratch: gpu.alloc(8)?,
            residual: f(hidden)?,
            mixer_in: f(mixer_width)?,
            mixer_out: f(hidden)?,
            kv: f(kv_width)?,
            ffn_mid: f(dense)?,
            partials: f(heads * DEFAULT_SPLITS * (head_dim + 2))?,
            q8: gpu.alloc(max_chunks * CHUNK)?,
            q8sum: f(max_chunks)?,
            q8scale: f(1)?,
            logits: f(vocab.div_ceil(4) * 4)?,
            lat_values: f(if latent { heads * query_stride } else { 1 })?,
            lat_partials: f(if latent { inner.latent_splits * heads * partial_floats } else { 1 })?,
            attn_out: f(hidden)?,
            tile_tokens: gpu.alloc(8 * TILE)?,
            tile_valid: gpu.alloc(8)?,
            tile_extra: gpu.alloc(8)?,
            residual_tile: f(TILE * hidden)?,
            mixer_in_tile: f(TILE * mixer_width)?,
            mixer_out_tile: f(TILE * hidden)?,
            kv_tile: f(TILE * kv_width)?,
            ffn_tile: f(TILE * dense)?,
            partials_tile: f(TILE * partial_stride)?,
            q8_tile: gpu.alloc(TILE * max_chunks * CHUNK)?,
            xsum_tile: f(TILE * max_chunks)?,
            scale_tile: f(TILE)?,
            lat_values_tile: f(if latent && !sweep { TILE * heads * query_stride } else { 1 })?,
            lat_queries_tile: gpu.alloc(if sweep { TILE * heads * plan::sweep_record(latent_dim, rope_dim) } else { 4 })?,
            lat_partials_tile: f(if latent { TILE * inner.tile_splits() * heads * partial_floats } else { 1 })?,
            attn_out_tile: f(TILE * hidden)?,
        };
        let zeroed: [&Buffer; 31] = [
            &b.token, &b.position, &b.zero, &b.scratch, &b.residual, &b.mixer_in, &b.mixer_out, &b.kv, &b.ffn_mid,
            &b.q8, &b.q8sum, &b.q8scale, &b.logits, &b.lat_values, &b.lat_partials, &b.attn_out, &b.tile_tokens,
            &b.tile_valid, &b.tile_extra, &b.residual_tile, &b.mixer_in_tile, &b.mixer_out_tile, &b.kv_tile,
            &b.ffn_tile, &b.q8_tile, &b.xsum_tile, &b.scale_tile, &b.lat_values_tile, &b.lat_partials_tile,
            &b.attn_out_tile, &b.lat_queries_tile,
        ];
        for buffer in zeroed {
            stream.zero(buffer.ptr, buffer.bytes)?;
        }
        stream.fill32(b.partials.ptr, NEG_INF_BITS, b.partials.bytes / 4)?;
        stream.fill32(b.partials_tile.ptr, NEG_INF_BITS, b.partials_tile.bytes / 4)?;
        let rows = inner.max_len.min(INITIAL_CACHE_ROWS);
        let table_width = if inner.plan.mode == "latent8" { 4 } else { 3 };
        let mut states = Vec::new();
        let mut slots = 0;
        for layer in &inner.layers {
            match &layer.mixer {
                MixerMats::Mamba(m) => {
                    let cells = heads * config.state_dim * head_dim;
                    let ssm = f(2 * cells)?;
                    let prev = f(cells)?;
                    let conv = f(hidden * (m.width - 1))?;
                    for buffer in [&ssm, &prev, &conv] {
                        stream.zero(buffer.ptr, buffer.bytes)?;
                    }
                    states.push(LayerState::Mamba { ssm, prev, conv });
                }
                MixerMats::Mla(_) => {
                    let caches = Self::cache_buffers(&inner, rows)?;
                    for buffer in &caches {
                        stream.zero(buffer.ptr, buffer.bytes)?;
                    }
                    states.push(LayerState::Attention { slot: slots, caches });
                    slots += 1;
                }
            }
        }
        let spec = if inner.draft.is_some() {
            let caches = Self::cache_buffers(&inner, rows)?;
            for buffer in &caches {
                stream.zero(buffer.ptr, buffer.bytes)?;
            }
            let slot = slots;
            states.push(LayerState::Attention { slot, caches });
            slots += 1;
            let vocab_stride = vocab.div_ceil(4) * 4;
            let mut mids = Vec::new();
            for layer in &inner.layers {
                mids.push(match &layer.mixer {
                    MixerMats::Mamba(m) => {
                        let cells = heads * config.state_dim * head_dim;
                        Some([f(2 * cells)?, f(cells)?, f(hidden * (m.width - 1))?])
                    }
                    MixerMats::Mla(_) => None,
                });
            }
            let spec = Spec {
                pair_tokens: gpu.alloc(16)?,
                draft_tokens: gpu.alloc(16)?,
                accepted: gpu.alloc(8)?,
                emitted: gpu.alloc(8 * (1 + 2 * SPECULATION_BURSTS[3]))?,
                spec_uniform: f(4 * SPECULATION_BURSTS[3])?,
                target_list: f(TOP_LIST)?,
                draft_list: f(TOP_LIST)?,
                bonus: gpu.alloc(8)?,
                discarded: gpu.alloc(8)?,
                residual_pair: f(2 * hidden)?,
                mixer_in_pair: f(2 * mixer_width)?,
                mixer_out_pair: f(2 * hidden)?,
                lat_values_pair: f(2 * heads * query_stride)?,
                lat_partials_pair: f(2 * inner.latent_splits * heads * partial_floats)?,
                attn_out_pair: f(2 * hidden)?,
                ffn_pair: f(2 * dense)?,
                q8_pair: gpu.alloc(2 * max_chunks * CHUNK)?,
                xsum_pair: f(2 * max_chunks)?,
                scale_pair: f(2)?,
                logits_pair: f(2 * vocab_stride)?,
                combine_pair: f(4 * hidden)?,
                draft_residual_pair: f(2 * hidden)?,
                draft_logits: f(vocab_stride)?,
                tile_next: gpu.alloc(8 * TILE)?,
                combine_tile: f(2 * TILE * hidden)?,
                draft_residual_tile: f(TILE * hidden)?,
                mids,
                slot,
                trunk: Vec::new(),
                verify: Vec::new(),
                body: Vec::new(),
                greedy: Vec::new(),
                sampled: Vec::new(),
                tails: Vec::new(),
                graphs: HashMap::new(),
                draft_graphs: HashMap::new(),
                live: None,
                accepted_host: 1,
                last: 0,
                steps: 0,
                tokens: 0,
            };
            for buffer in spec.buffers() {
                stream.zero(buffer.ptr, buffer.bytes)?;
            }
            Some(spec)
        } else {
            None
        };
        let cache_table = gpu.alloc(8 * table_width * slots.max(1))?;
        stream.zero(cache_table.ptr, cache_table.bytes)?;
        let pinned = HostBuffer::new(&gpu, 8 * 32)?;
        let staging = HostBuffer::new(&gpu, 4 * 64)?;
        let vocab_stride = vocab.div_ceil(4) * 4;
        let smp = Sampling {
            temperature: gpu.upload(&[1.0f32][..])?,
            penalty: gpu.upload(&[1.0f32][..])?,
            inverse: gpu.upload(&[1.0f32][..])?,
            top_k: gpu.upload(&[plan::MAX_TOP_K as i64][..])?,
            seen: gpu.upload(vec![0u8; vocab_stride].as_slice())?,
            bounds: f(vocab.div_ceil(BOUND_GROUP))?,
            uniform: f(1)?,
            masked: f(vocab_stride)?,
            sample: Vec::new(),
            resample: Vec::new(),
            advance_graph: None,
            greedy: false,
            rng: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0x9e37_79b9),
        };
        stream.zero(smp.bounds.ptr, smp.bounds.bytes)?;
        stream.zero(smp.uniform.ptr, smp.uniform.bytes)?;
        stream.zero(smp.masked.ptr, smp.masked.bytes)?;
        let mut session = Self {
            inner: inner.clone(),
            stream,
            position: 0,
            b,
            states,
            cache_table,
            table_width,
            cache_rows: rows,
            decode: Vec::new(),
            greedy_tail: Vec::new(),
            tile: None,
            tile_head: None,
            decode_graph: None,
            greedy_graph: None,
            tile_graph: None,
            graphs_tried: [false; 3],
            hidden_all: None,
            pinned,
            staging,
            spec,
            smp,
            token: None,
        };
        session.write_table()?;
        session.build()?;
        if let Some((base, used)) = inner.arena {
            if inner.persisting {
                let _ = session.stream.persist(base, used);
            }
        }
        session.stream.sync()?;
        Ok(session)
    }

    fn cache_buffers(inner: &Inner, rows: usize) -> Result<Vec<Buffer>> {
        let gpu = &inner.gpu;
        let config = &inner.config;
        let keys = config.rope_keys * inner.shape.rope_dim;
        Ok(match inner.plan.mode.as_str() {
            "latent8" => vec![
                gpu.alloc(rows * config.latent_dim)?,
                gpu.alloc(rows * keys)?,
                gpu.alloc(4 * rows)?,
                gpu.alloc(2 * rows * (keys / plan::LATENT8_GROUP))?,
            ],
            "latent" => vec![gpu.alloc(rows * config.latent_dim)?, gpu.alloc(2 * rows * keys)?, gpu.alloc(4 * rows)?],
            _ => {
                let bytes = 2 * config.num_heads * rows * inner.shape.head_dim;
                vec![gpu.alloc(bytes)?, gpu.alloc(bytes)?]
            }
        })
    }

    fn write_table(&mut self) -> Result<()> {
        let slots = self.cache_table.bytes / (8 * self.table_width);
        let mut table = vec![0u64; slots * self.table_width];
        for state in &self.states {
            if let LayerState::Attention { slot, caches } = state {
                let row = &mut table[slot * self.table_width..(slot + 1) * self.table_width];
                if self.inner.plan.mode == "full" {
                    row[0] = caches[0].ptr;
                    row[1] = caches[1].ptr;
                    row[2] = self.cache_rows as u64;
                } else {
                    for (target, cache) in row.iter_mut().zip(caches) {
                        *target = cache.ptr;
                    }
                }
            }
        }
        self.stream.upload(self.cache_table.ptr, &table)?;
        self.stream.sync()
    }

    fn ensure_positions(&mut self, positions: usize) -> Result<()> {
        if positions <= self.cache_rows {
            return Ok(());
        }
        let max_len = self.inner.max_len;
        if positions > max_len {
            bail!("the session has no free position left");
        }
        let mut rows = self.cache_rows;
        while rows < positions {
            rows = (2 * rows).min(max_len);
        }
        self.stream.sync()?;
        let old_rows = self.cache_rows;
        let full = self.inner.plan.mode == "full";
        let heads = self.inner.config.num_heads;
        let head_dim = self.inner.shape.head_dim;
        for state in self.states.iter_mut() {
            if let LayerState::Attention { caches, .. } = state {
                let grown = Self::cache_buffers(&self.inner, rows)?;
                for (old, new) in caches.iter().zip(&grown) {
                    self.stream.zero(new.ptr, new.bytes)?;
                    if full {
                        let run = 2 * old_rows * head_dim;
                        for head in 0..heads {
                            self.stream.copy(new.ptr + (2 * head * rows * head_dim) as u64, old.ptr + (head * run) as u64, run)?;
                        }
                    } else {
                        self.stream.copy(new.ptr, old.ptr, old.bytes)?;
                    }
                }
                self.stream.sync()?;
                *caches = grown;
            }
        }
        self.cache_rows = rows;
        self.write_table()
    }

    fn cache_entry(&self, slot: usize) -> Ptr {
        self.cache_table.ptr + (8 * self.table_width * slot) as u64
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, name: &str, matrix: &Matrix, source: Ptr, aux: Ptr, output: Ptr, splits: usize, prequant: bool) -> Result<Launch> {
        let inner = &self.inner;
        let b = &self.b;
        let args = [
            Arg::P(source),
            Arg::P(aux),
            Arg::P(if prequant { b.q8.ptr } else { 0 }),
            Arg::P(if prequant { b.q8sum.ptr } else { 0 }),
            Arg::P(if prequant { b.q8scale.ptr } else { 0 }),
            Arg::P(matrix.packed),
            Arg::P(matrix.scales),
            Arg::P(matrix.bias),
            Arg::P(output),
            Arg::I(matrix.rows as i64),
            Arg::I(matrix.in_features as i64),
            Arg::I(matrix.row_bytes as i64),
            Arg::I(matrix.groups as i64),
            Arg::I(matrix.lanes as i64),
            Arg::I(splits as i64),
            Arg::F(NORM_EPS),
        ];
        let full_name = if prequant { name.to_string() } else { format!("{name}{}", width_suffix(matrix.in_features)) };
        inner.launch(&full_name, [inner.blocks(matrix.grid()), 1, 1], [THREADS, 1, 1], &args, true, Some(matrix))
    }

    fn quantize_tile(&self, mode: &str, source: Ptr, width: usize, in_stride: usize, aux: Ptr, splits: usize) -> Result<Launch> {
        let b = &self.b;
        let layout = if self.inner.plan.tensor { "lane" } else { "tile" };
        let args = [
            Arg::P(source),
            Arg::I(in_stride as i64),
            Arg::P(aux),
            Arg::I(width as i64),
            Arg::F(NORM_EPS),
            Arg::I(splits as i64),
            Arg::P(b.q8_tile.ptr),
            Arg::P(b.xsum_tile.ptr),
            Arg::P(b.scale_tile.ptr),
        ];
        self.inner.launch(&format!("quantize_{layout}_{mode}{}", width_suffix(width)), [TILE, 1, 1], [THREADS, 1, 1], &args, false, None)
    }

    fn gemm_tile(&self, epilogue: &str, matrix: &Matrix, output: Ptr, out_stride: usize) -> Result<Launch> {
        let b = &self.b;
        let args = [
            Arg::P(b.q8_tile.ptr),
            Arg::P(b.xsum_tile.ptr),
            Arg::P(b.scale_tile.ptr),
            Arg::P(matrix.packed),
            Arg::P(matrix.scales),
            Arg::P(matrix.bias),
            Arg::P(output),
            Arg::I(matrix.rows as i64),
            Arg::I(matrix.in_features as i64),
            Arg::I(matrix.row_bytes as i64),
            Arg::I(matrix.groups as i64),
            Arg::I(matrix.lanes as i64),
            Arg::I(out_stride as i64),
            Arg::I(TILE as i64),
        ];
        if !self.inner.plan.tensor {
            let name = format!("gemm_tile_{epilogue}{}", if matrix.wide() { "_wide" } else { "" });
            return self.inner.launch(&name, [matrix.grid(), 1, 1], [THREADS, 1, 1], &args, false, None);
        }
        let (name, stacks, parts) = if matrix.in_features > WIDE_FEATURES && epilogue != "silu_pair" {
            let share = MMA_ROWS * self.inner.sms;
            (format!("gemm_mma_{epilogue}_wide"), ((matrix.rows + share / 2) / share).clamp(1, WIDE_STACKS), WIDE_PARTS)
        } else {
            (format!("gemm_mma_{epilogue}"), MMA_STACKS, 1)
        };
        self.inner.launch(&name, [matrix.rows.div_ceil(MMA_ROWS * stacks), 1, 1], [32 * stacks * parts, 1, 1], &args, false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn latent_launches(
        &self,
        mats: &MlaMats,
        slot: usize,
        source: Ptr,
        source_stride: usize,
        rows: usize,
        values: Ptr,
        sweep: Ptr,
        partials: Ptr,
        output: Ptr,
        splits: usize,
        valid: Ptr,
    ) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let config = &inner.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let uk = mats.uk.as_ref().ok_or_else(|| anyhow!("latent cache without uk"))?;
        let uv = mats.uv.as_ref().ok_or_else(|| anyhow!("latent cache without uv"))?;
        let cache = self.cache_entry(slot);
        let position = self.b.position.ptr;
        let prepare = inner.launch(
            "latent_prepare",
            [heads + 1, rows, 1],
            [LATENT_THREADS, 1, 1],
            &[
                Arg::P(source),
                Arg::I(source_stride as i64),
                Arg::P(inner.rope),
                Arg::P(position),
                Arg::P(cache),
                Arg::P(uk.packed),
                Arg::P(uk.scales),
                Arg::I(uk.row_bytes as i64),
                Arg::I(uk.groups as i64),
                Arg::I(hidden as i64),
                Arg::I((hidden + config.latent_dim) as i64),
                Arg::F(inner.attention_scale),
                Arg::P(values),
                Arg::P(sweep),
                Arg::I(rows as i64),
                Arg::P(valid),
            ],
            true,
            Some(uk),
        )?;
        let (name, queries, grid, threads) = if sweep == 0 {
            ("latent_attention", values, [splits * inner.plan.head_split, rows, 1], LATENT_THREADS)
        } else {
            ("latent_attention_sweep", sweep, [heads * rows.div_ceil(SWEEP_ROWS), splits, 1], config.latent_dim / 64 * 32)
        };
        let attend = inner.launch(
            name,
            grid,
            [threads, 1, 1],
            &[
                Arg::P(queries),
                Arg::P(position),
                Arg::P(cache),
                Arg::P(partials),
                Arg::I(splits as i64),
                Arg::I(rows as i64),
                Arg::P(valid),
            ],
            true,
            None,
        )?;
        let merge = inner.launch(
            "latent_output",
            [heads, rows, 1],
            [LATENT_THREADS, 1, 1],
            &[
                Arg::P(partials),
                Arg::I(splits as i64),
                Arg::P(position),
                Arg::P(uv.packed),
                Arg::P(uv.scales),
                Arg::P(uv.bias),
                Arg::I(uv.row_bytes as i64),
                Arg::I(uv.groups as i64),
                Arg::P(output),
                Arg::I(hidden as i64),
                Arg::I(rows as i64),
                Arg::P(valid),
                Arg::I(i64::from(sweep != 0)),
            ],
            true,
            Some(uv),
        )?;
        Ok(vec![prepare, attend, merge])
    }

    fn latent_tile(&self, mats: &MlaMats, slot: usize) -> Result<Vec<Launch>> {
        let b = &self.b;
        let (values, sweep) = if self.inner.plan.sweep { (0, b.lat_queries_tile.ptr) } else { (b.lat_values_tile.ptr, 0) };
        self.latent_launches(
            mats,
            slot,
            b.mixer_in_tile.ptr,
            self.inner.mixer_width,
            TILE,
            values,
            sweep,
            b.lat_partials_tile.ptr,
            b.attn_out_tile.ptr,
            self.inner.tile_splits(),
            b.tile_valid.ptr,
        )
    }

    fn head(&self, source: Ptr) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let b = &self.b;
        let hidden = inner.config.hidden_dim;
        Ok(vec![
            inner.launch(
                &format!("quantize_norm{}", width_suffix(hidden)),
                [1, 1, 1],
                [THREADS, 1, 1],
                &[
                    Arg::P(source),
                    Arg::P(inner.final_norm),
                    Arg::I(hidden as i64),
                    Arg::F(NORM_EPS),
                    Arg::I(1),
                    Arg::P(b.q8.ptr),
                    Arg::P(b.q8sum.ptr),
                    Arg::P(b.q8scale.ptr),
                ],
                false,
                None,
            )?,
            self.gemv("gemv_prequant_store", &inner.token, 0, 0, b.logits.ptr, 1, true)?,
        ])
    }

    fn build_decode(&self) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let config = &inner.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let head_dim = inner.shape.head_dim;
        let nope = config.nope_dim();
        let latent = inner.plan.mode != "full";
        let b = &self.b;
        let mut launches = vec![inner.launch(
            "embed_token",
            [hidden.div_ceil(THREADS), 1, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(b.token.ptr + 8),
                Arg::P(inner.token.packed),
                Arg::P(inner.token.scales),
                Arg::P(b.residual.ptr),
                Arg::I(hidden as i64),
                Arg::I(inner.token.row_bytes as i64),
                Arg::I(inner.token.groups as i64),
            ],
            false,
            None,
        )?];
        for (layer, state) in inner.layers.iter().zip(&self.states) {
            match (&layer.mixer, state) {
                (MixerMats::Mamba(m), LayerState::Mamba { ssm, prev, conv }) => {
                    launches.push(self.gemv("gemv_norm_store", &m.entry, b.residual.ptr, layer.mixer_norm, b.mixer_in.ptr, 1, false)?);
                    launches.push(inner.launch(
                        "recurrent_step",
                        [heads, head_dim / m.dims, 1],
                        [config.state_dim * m.dims, 1, 1],
                        &[
                            Arg::P(b.mixer_in.ptr),
                            Arg::P(m.conv_weight),
                            Arg::P(m.conv_bias),
                            Arg::P(conv.ptr),
                            Arg::P(m.decay),
                            Arg::P(m.theta),
                            Arg::P(m.skip),
                            Arg::P(ssm.ptr),
                            Arg::P(prev.ptr),
                            Arg::P(b.mixer_out.ptr),
                            Arg::I(hidden as i64),
                            Arg::I(config.state_dim as i64),
                            Arg::I(head_dim as i64),
                            Arg::I(m.width as i64),
                            Arg::F(0.5 * DT_MIN),
                            Arg::F(0.5 * (DT_MAX - DT_MIN)),
                            Arg::I(m.dims as i64),
                        ],
                        true,
                        None,
                    )?);
                    launches.push(self.gemv("gemv_plain_residual", &m.out, b.mixer_out.ptr, 0, b.residual.ptr, 1, false)?);
                }
                (MixerMats::Mla(m), LayerState::Attention { slot, .. }) => {
                    launches.push(self.gemv("gemv_norm_store", &m.entry, b.residual.ptr, layer.mixer_norm, b.mixer_in.ptr, 1, false)?);
                    if latent {
                        launches.extend(self.latent_launches(
                            m,
                            *slot,
                            b.mixer_in.ptr,
                            inner.mixer_width,
                            1,
                            b.lat_values.ptr,
                            0,
                            b.lat_partials.ptr,
                            b.attn_out.ptr,
                            inner.latent_splits,
                            0,
                        )?);
                        launches.push(self.gemv("gemv_plain_residual", &m.out, b.attn_out.ptr, 0, b.residual.ptr, 1, false)?);
                    } else {
                        let up = m.up.as_ref().ok_or_else(|| anyhow!("full cache without the up projection"))?;
                        launches.push(self.gemv("gemv_plain_store", up, b.mixer_in.ptr + 4 * hidden as u64, 0, b.kv.ptr, 1, false)?);
                        launches.push(inner.launch(
                            "attention_step",
                            [heads, DEFAULT_SPLITS, 1],
                            [ATTENTION_THREADS, 1, 1],
                            &[
                                Arg::P(b.mixer_in.ptr),
                                Arg::P(b.kv.ptr),
                                Arg::P(inner.rope),
                                Arg::P(b.position.ptr),
                                Arg::P(self.cache_entry(*slot)),
                                Arg::P(b.partials.ptr),
                                Arg::I((hidden + config.latent_dim) as i64),
                                Arg::I(nope as i64),
                                Arg::I(inner.shape.rope_dim as i64),
                                Arg::I((heads * nope) as i64),
                                Arg::I(DEFAULT_SPLITS as i64),
                                Arg::F(inner.attention_scale),
                            ],
                            true,
                            None,
                        )?);
                        launches.push(self.gemv("gemv_attn_residual", &m.out, b.partials.ptr, 0, b.residual.ptr, DEFAULT_SPLITS, false)?);
                    }
                }
                _ => bail!("layer state does not match its mixer"),
            }
            launches.push(self.gemv("gemv_norm_silu_pair", &layer.gate_up, b.residual.ptr, layer.ffn_norm, b.ffn_mid.ptr, 1, false)?);
            launches.push(self.gemv("gemv_plain_residual", &layer.down, b.ffn_mid.ptr, 0, b.residual.ptr, 1, false)?);
        }
        launches.extend(self.head(b.residual.ptr)?);
        inner.link_prefetch(&mut launches);
        launches.push(inner.launch("advance_position", [1, 1, 1], [32, 1, 1], &[Arg::P(b.position.ptr), Arg::P(b.zero.ptr)], false, None)?);
        Ok(launches)
    }

    fn build_tile(&self) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let config = &inner.config;
        let hidden = config.hidden_dim;
        let heads = config.num_heads;
        let dense = config.dense_dim;
        let head_dim = inner.shape.head_dim;
        let nope = config.nope_dim();
        let latent = inner.plan.mode != "full";
        let mixer_width = inner.mixer_width;
        let kv_width = inner.kv_width;
        let b = &self.b;
        let token = &inner.token;
        let partial_stride = heads * TILE_SPLITS * (head_dim + 2);
        let mut list = vec![inner.launch(
            "embed_tile",
            [hidden.div_ceil(THREADS), TILE, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(b.tile_tokens.ptr),
                Arg::P(token.packed),
                Arg::P(token.scales),
                Arg::P(b.residual_tile.ptr),
                Arg::I(hidden as i64),
                Arg::I(token.row_bytes as i64),
                Arg::I(token.groups as i64),
                Arg::I(TILE as i64),
            ],
            false,
            None,
        )?];
        for (layer, state) in inner.layers.iter().zip(&self.states) {
            list.push(self.quantize_tile("norm", b.residual_tile.ptr, hidden, hidden, layer.mixer_norm, 1)?);
            match (&layer.mixer, state) {
                (MixerMats::Mamba(m), LayerState::Mamba { ssm, prev, conv }) => {
                    list.push(self.gemm_tile("store", &m.entry, b.mixer_in_tile.ptr, mixer_width)?);
                    list.push(inner.launch(
                        "recurrent_tile",
                        [heads, 1, 1],
                        [config.state_dim * head_dim, 1, 1],
                        &[
                            Arg::P(b.mixer_in_tile.ptr),
                            Arg::I(mixer_width as i64),
                            Arg::P(m.conv_weight),
                            Arg::P(m.conv_bias),
                            Arg::P(conv.ptr),
                            Arg::P(m.decay),
                            Arg::P(m.theta),
                            Arg::P(m.skip),
                            Arg::P(ssm.ptr),
                            Arg::P(prev.ptr),
                            Arg::P(b.mixer_out_tile.ptr),
                            Arg::I(hidden as i64),
                            Arg::I(config.state_dim as i64),
                            Arg::I(head_dim as i64),
                            Arg::I(m.width as i64),
                            Arg::F(0.5 * DT_MIN),
                            Arg::F(0.5 * (DT_MAX - DT_MIN)),
                            Arg::I(TILE as i64),
                            Arg::P(b.tile_valid.ptr),
                        ],
                        false,
                        None,
                    )?);
                    list.push(self.quantize_tile("plain", b.mixer_out_tile.ptr, hidden, hidden, 0, 1)?);
                    list.push(self.gemm_tile("residual", &m.out, b.residual_tile.ptr, hidden)?);
                }
                (MixerMats::Mla(m), LayerState::Attention { slot, .. }) => {
                    list.push(self.gemm_tile("store", &m.entry, b.mixer_in_tile.ptr, mixer_width)?);
                    if latent {
                        list.extend(self.latent_tile(m, *slot)?);
                        list.push(self.quantize_tile("plain", b.attn_out_tile.ptr, hidden, hidden, 0, 1)?);
                        list.push(self.gemm_tile("residual", &m.out, b.residual_tile.ptr, hidden)?);
                    } else {
                        let up = m.up.as_ref().ok_or_else(|| anyhow!("full cache without the up projection"))?;
                        list.push(self.quantize_tile(
                            "plain",
                            b.mixer_in_tile.ptr + 4 * hidden as u64,
                            config.latent_dim,
                            mixer_width,
                            0,
                            1,
                        )?);
                        list.push(self.gemm_tile("store", up, b.kv_tile.ptr, kv_width)?);
                        let cache = self.cache_entry(*slot);
                        list.push(inner.launch(
                            "kv_write_tile",
                            [heads, TILE, 1],
                            [ATTENTION_THREADS, 1, 1],
                            &[
                                Arg::P(b.mixer_in_tile.ptr),
                                Arg::I(mixer_width as i64),
                                Arg::P(b.kv_tile.ptr),
                                Arg::I(kv_width as i64),
                                Arg::P(inner.rope),
                                Arg::P(b.position.ptr),
                                Arg::P(cache),
                                Arg::I((hidden + config.latent_dim) as i64),
                                Arg::I(nope as i64),
                                Arg::I(inner.shape.rope_dim as i64),
                                Arg::I((heads * nope) as i64),
                                Arg::I(TILE as i64),
                                Arg::P(b.tile_valid.ptr),
                            ],
                            false,
                            None,
                        )?);
                        list.push(inner.launch(
                            "attention_tile",
                            [heads, TILE_SPLITS, TILE],
                            [ATTENTION_THREADS, 1, 1],
                            &[
                                Arg::P(b.mixer_in_tile.ptr),
                                Arg::I(mixer_width as i64),
                                Arg::P(inner.rope),
                                Arg::P(b.position.ptr),
                                Arg::P(cache),
                                Arg::P(b.partials_tile.ptr),
                                Arg::I(partial_stride as i64),
                                Arg::I(TILE_SPLITS as i64),
                                Arg::F(inner.attention_scale),
                                Arg::I(TILE as i64),
                                Arg::P(b.tile_valid.ptr),
                            ],
                            false,
                            None,
                        )?);
                        list.push(self.quantize_tile("attn", b.partials_tile.ptr, hidden, partial_stride, 0, TILE_SPLITS)?);
                        list.push(self.gemm_tile("residual", &m.out, b.residual_tile.ptr, hidden)?);
                    }
                }
                _ => bail!("layer state does not match its mixer"),
            }
            list.push(self.quantize_tile("norm", b.residual_tile.ptr, hidden, hidden, layer.ffn_norm, 1)?);
            list.push(self.gemm_tile("silu_pair", &layer.gate_up, b.ffn_tile.ptr, dense)?);
            list.push(self.quantize_tile("plain", b.ffn_tile.ptr, dense, dense, 0, 1)?);
            list.push(self.gemm_tile("residual", &layer.down, b.residual_tile.ptr, hidden)?);
        }
        if let (Some(spec), Some(d)) = (&self.spec, &inner.draft) {
            let residual = spec.draft_residual_tile.ptr;
            list.push(inner.launch(
                "draft_combine",
                [TILE, 1, 1],
                [THREADS, 1, 1],
                &self.combine_args(b.residual_tile.ptr, spec.tile_next.ptr, spec.combine_tile.ptr, TILE, b.tile_valid.ptr),
                false,
                None,
            )?);
            list.push(self.quantize_tile("plain", spec.combine_tile.ptr, 2 * hidden, 2 * hidden, 0, 1)?);
            list.push(self.gemm_tile("store", &d.combine, residual, hidden)?);
            list.push(self.quantize_tile("norm", residual, hidden, hidden, d.mixer_norm, 1)?);
            list.push(self.gemm_tile("store", &d.mla.entry, b.mixer_in_tile.ptr, mixer_width)?);
            list.extend(self.latent_tile(&d.mla, spec.slot)?);
            list.push(self.quantize_tile("plain", b.attn_out_tile.ptr, hidden, hidden, 0, 1)?);
            list.push(self.gemm_tile("residual", &d.mla.out, residual, hidden)?);
            list.push(self.quantize_tile("norm", residual, hidden, hidden, d.ffn_norm, 1)?);
            list.push(self.gemm_tile("silu_pair", &d.gate_up, b.ffn_tile.ptr, dense)?);
            list.push(self.quantize_tile("plain", b.ffn_tile.ptr, dense, dense, 0, 1)?);
            list.push(self.gemm_tile("residual", &d.down, residual, hidden)?);
        }
        list.push(inner.launch(
            "gather_token",
            [hidden.div_ceil(THREADS), 1, 1],
            [THREADS, 1, 1],
            &[Arg::P(b.residual_tile.ptr), Arg::P(b.residual.ptr), Arg::I(hidden as i64), Arg::P(b.tile_valid.ptr)],
            false,
            None,
        )?);
        list.extend(self.head(b.residual.ptr)?);
        list.push(inner.launch("advance_position", [1, 1, 1], [32, 1, 1], &[Arg::P(b.position.ptr), Arg::P(b.tile_extra.ptr)], false, None)?);
        Ok(list)
    }

    fn combine_args(&self, residual: Ptr, tokens: Ptr, out: Ptr, rows: usize, valid: Ptr) -> Vec<Arg> {
        let inner = &self.inner;
        let token = &inner.token;
        let d = inner.draft.as_ref().expect("draft head");
        vec![
            Arg::P(residual),
            Arg::P(tokens),
            Arg::P(token.packed),
            Arg::P(token.scales),
            Arg::I(token.row_bytes as i64),
            Arg::I(token.groups as i64),
            Arg::P(inner.final_norm),
            Arg::F(NORM_EPS),
            Arg::P(d.hidden_norm),
            Arg::F(NORM_EPS),
            Arg::P(d.embedding_norm),
            Arg::F(NORM_EPS),
            Arg::P(out),
            Arg::I(inner.config.hidden_dim as i64),
            Arg::I(rows as i64),
            Arg::P(valid),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_pair(&self, name: &str, matrix: &Matrix, source: Ptr, output: Ptr, in_stride: usize, out_stride: usize, prequant: bool) -> Result<Launch> {
        let inner = &self.inner;
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        let args = [
            Arg::P(source),
            Arg::P(0),
            Arg::P(if prequant { spec.q8_pair.ptr } else { 0 }),
            Arg::P(if prequant { spec.xsum_pair.ptr } else { 0 }),
            Arg::P(if prequant { spec.scale_pair.ptr } else { 0 }),
            Arg::P(matrix.packed),
            Arg::P(matrix.scales),
            Arg::P(matrix.bias),
            Arg::P(output),
            Arg::I(matrix.rows as i64),
            Arg::I(matrix.in_features as i64),
            Arg::I(matrix.row_bytes as i64),
            Arg::I(matrix.groups as i64),
            Arg::I(matrix.lanes as i64),
            Arg::I(1),
            Arg::F(NORM_EPS),
            Arg::I(in_stride as i64),
            Arg::I(out_stride as i64),
        ];
        let full_name = if prequant { name.to_string() } else { format!("{name}{}", width_suffix(matrix.in_features)) };
        inner.launch(&full_name, [inner.blocks(matrix.grid()), 1, 1], [THREADS, 1, 1], &args, true, Some(matrix))
    }

    fn quantize_pair(&self, name: &str, source: Ptr, width: usize, in_stride: usize) -> Result<Launch> {
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        self.inner.launch(
            name,
            [2, 1, 1],
            [QUANT_PAIR_THREADS, 1, 1],
            &[
                Arg::P(source),
                Arg::I(in_stride as i64),
                Arg::I(width as i64),
                Arg::I(1),
                Arg::P(spec.q8_pair.ptr),
                Arg::P(spec.xsum_pair.ptr),
                Arg::P(spec.scale_pair.ptr),
            ],
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_pair(&self, matrix: &Matrix, source: Ptr, norm: Ptr, output: Ptr, in_stride: usize, out_stride: usize, epilogue: &str) -> Result<Vec<Launch>> {
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        let width = matrix.in_features;
        let quantize = self.inner.launch(
            &format!("quantize_tile_norm{}", width_suffix(width)),
            [2, 1, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(source),
                Arg::I(in_stride as i64),
                Arg::P(norm),
                Arg::I(width as i64),
                Arg::F(NORM_EPS),
                Arg::I(1),
                Arg::P(spec.q8_pair.ptr),
                Arg::P(spec.xsum_pair.ptr),
                Arg::P(spec.scale_pair.ptr),
            ],
            false,
            None,
        )?;
        let gemv = self.gemv_pair(&format!("gemv_pair_prequant_{epilogue}"), matrix, 0, output, 0, out_stride, true)?;
        Ok(vec![quantize, gemv])
    }

    fn plain_pair(&self, matrix: &Matrix, source: Ptr, output: Ptr, in_stride: usize, out_stride: usize, residual: bool) -> Result<Vec<Launch>> {
        let epilogue = if residual { "residual" } else { "store" };
        if width_suffix(matrix.in_features) == "_wide" {
            return Ok(vec![
                self.quantize_pair("quantize_pair_plain", source, matrix.in_features, in_stride)?,
                self.gemv_pair(&format!("gemv_pair_prequant_{epilogue}"), matrix, 0, output, 0, out_stride, true)?,
            ]);
        }
        Ok(vec![self.gemv_pair(&format!("gemv_pair_plain_{epilogue}"), matrix, source, output, in_stride, out_stride, false)?])
    }

    #[allow(clippy::too_many_arguments)]
    fn block_pair(
        &self,
        mixer: &MixerMats,
        state: &LayerState,
        mid: Option<&[Buffer; 3]>,
        mixer_norm: Ptr,
        ffn_norm: Ptr,
        gate_up: &Matrix,
        down: &Matrix,
        residual: Ptr,
    ) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let config = &inner.config;
        let hidden = config.hidden_dim;
        let dense = config.dense_dim;
        let width = inner.mixer_width;
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        let entry = match mixer {
            MixerMats::Mamba(m) => &m.entry,
            MixerMats::Mla(m) => &m.entry,
        };
        let mut launches = self.norm_pair(entry, residual, mixer_norm, spec.mixer_in_pair.ptr, hidden, width, "store")?;
        match (mixer, state) {
            (MixerMats::Mamba(m), LayerState::Mamba { ssm, prev, conv }) => {
                let [ssm_mid, prev_mid, conv_mid] = mid.ok_or_else(|| anyhow!("recurrent layer without a middle state"))?;
                launches.push(inner.launch(
                    "recurrent_pair",
                    [config.num_heads, inner.shape.head_dim / m.dims, 1],
                    [config.state_dim * m.dims, 1, 1],
                    &[
                        Arg::P(spec.mixer_in_pair.ptr),
                        Arg::I(width as i64),
                        Arg::P(m.conv_weight),
                        Arg::P(m.conv_bias),
                        Arg::P(conv.ptr),
                        Arg::P(conv_mid.ptr),
                        Arg::P(m.decay),
                        Arg::P(m.theta),
                        Arg::P(m.skip),
                        Arg::P(ssm.ptr),
                        Arg::P(ssm_mid.ptr),
                        Arg::P(prev.ptr),
                        Arg::P(prev_mid.ptr),
                        Arg::P(spec.mixer_out_pair.ptr),
                        Arg::I(hidden as i64),
                        Arg::I(config.state_dim as i64),
                        Arg::I(inner.shape.head_dim as i64),
                        Arg::I(m.width as i64),
                        Arg::F(0.5 * DT_MIN),
                        Arg::F(0.5 * (DT_MAX - DT_MIN)),
                        Arg::I(m.dims as i64),
                        Arg::P(spec.accepted.ptr),
                    ],
                    true,
                    None,
                )?);
                launches.push(self.gemv_pair("gemv_pair_plain_residual", &m.out, spec.mixer_out_pair.ptr, residual, hidden, hidden, false)?);
            }
            (MixerMats::Mla(m), LayerState::Attention { slot, .. }) => {
                launches.extend(self.latent_launches(
                    m,
                    *slot,
                    spec.mixer_in_pair.ptr,
                    width,
                    2,
                    spec.lat_values_pair.ptr,
                    0,
                    spec.lat_partials_pair.ptr,
                    spec.attn_out_pair.ptr,
                    inner.latent_splits,
                    0,
                )?);
                launches.push(self.quantize_pair("quantize_pair_plain", spec.attn_out_pair.ptr, hidden, hidden)?);
                launches.push(self.gemv_pair("gemv_pair_prequant_residual", &m.out, 0, residual, 0, hidden, true)?);
            }
            _ => bail!("layer state does not match its mixer"),
        }
        launches.extend(self.norm_pair(gate_up, residual, ffn_norm, spec.ffn_pair.ptr, hidden, dense, "silu_pair")?);
        launches.extend(self.plain_pair(down, spec.ffn_pair.ptr, residual, dense, hidden, true)?);
        Ok(launches)
    }

    #[allow(clippy::too_many_arguments)]
    fn sampler(&self, logits: Ptr, uniform: Ptr, token: Ptr, history: Ptr, extra: Ptr, mark: bool, top_list: Ptr) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let smp = &self.smp;
        let vocab = inner.config.vocab_size;
        Ok(vec![
            inner.launch(
                "logit_bounds",
                [vocab.div_ceil(BOUND_GROUP), 1, 1],
                [BOUND_GROUP, 1, 1],
                &[
                    Arg::P(logits),
                    Arg::P(smp.temperature.ptr),
                    Arg::P(smp.penalty.ptr),
                    Arg::P(smp.inverse.ptr),
                    Arg::P(smp.seen.ptr),
                    Arg::P(smp.bounds.ptr),
                    Arg::I(vocab as i64),
                    Arg::P(extra),
                ],
                false,
                None,
            )?,
            inner.launch(
                "sample_token",
                [1, 1, 1],
                [SAMPLE_THREADS, 1, 1],
                &[
                    Arg::P(logits),
                    Arg::P(smp.bounds.ptr),
                    Arg::P(smp.temperature.ptr),
                    Arg::P(smp.penalty.ptr),
                    Arg::P(smp.inverse.ptr),
                    Arg::P(smp.seen.ptr),
                    Arg::P(smp.top_k.ptr),
                    Arg::P(uniform),
                    Arg::P(token),
                    Arg::P(history),
                    Arg::I(vocab as i64),
                    Arg::P(extra),
                    Arg::I(i64::from(mark)),
                    Arg::P(top_list),
                ],
                false,
                None,
            )?,
        ])
    }

    fn draft_body(&self) -> Result<Vec<Launch>> {
        let inner = &self.inner;
        let hidden = inner.config.hidden_dim;
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        let d = inner.draft.as_ref().ok_or_else(|| anyhow!("no draft head"))?;
        let b = &self.b;
        let mut launches = vec![inner.launch(
            "draft_combine",
            [2, 1, 1],
            [THREADS, 1, 1],
            &self.combine_args(spec.residual_pair.ptr, spec.draft_tokens.ptr, spec.combine_pair.ptr, 2, 0),
            false,
            None,
        )?];
        launches.extend(self.plain_pair(&d.combine, spec.combine_pair.ptr, spec.draft_residual_pair.ptr, 2 * hidden, hidden, false)?);
        let state = self.states.last().ok_or_else(|| anyhow!("no draft cache"))?;
        let mixer = MixerMats::Mla(MlaMats { entry: d.mla.entry, uk: d.mla.uk, uv: d.mla.uv, up: None, out: d.mla.out });
        launches.extend(self.block_pair(&mixer, state, None, d.mixer_norm, d.ffn_norm, &d.gate_up, &d.down, spec.draft_residual_pair.ptr)?);
        launches.push(inner.launch(
            &format!("quantize_norm_select{}", width_suffix(hidden)),
            [1, 1, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(spec.draft_residual_pair.ptr),
                Arg::I(hidden as i64),
                Arg::P(d.final_norm),
                Arg::I(hidden as i64),
                Arg::F(NORM_EPS),
                Arg::P(spec.accepted.ptr),
                Arg::P(b.q8.ptr),
                Arg::P(b.q8sum.ptr),
                Arg::P(b.q8scale.ptr),
            ],
            false,
            None,
        )?);
        launches.push(self.gemv("gemv_prequant_store", &inner.token, 0, 0, spec.draft_logits.ptr, 1, true)?);
        Ok(launches)
    }

    fn build_spec(&self) -> Result<SpecLists> {
        let inner = &self.inner;
        let config = &inner.config;
        let hidden = config.hidden_dim;
        let vocab = config.vocab_size;
        let vocab_stride = vocab.div_ceil(4) * 4;
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation buffers"))?;
        let smp = &self.smp;
        let token = &inner.token;
        let mut all = vec![inner.launch(
            "embed_tile",
            [hidden.div_ceil(THREADS), 2, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(spec.pair_tokens.ptr),
                Arg::P(token.packed),
                Arg::P(token.scales),
                Arg::P(spec.residual_pair.ptr),
                Arg::I(hidden as i64),
                Arg::I(token.row_bytes as i64),
                Arg::I(token.groups as i64),
                Arg::I(2),
            ],
            false,
            None,
        )?];
        for ((layer, state), mid) in inner.layers.iter().zip(&self.states).zip(&spec.mids) {
            all.extend(self.block_pair(
                &layer.mixer,
                state,
                mid.as_ref(),
                layer.mixer_norm,
                layer.ffn_norm,
                &layer.gate_up,
                &layer.down,
                spec.residual_pair.ptr,
            )?);
        }
        all.push(inner.launch(
            &format!("quantize_tile_norm{}", width_suffix(hidden)),
            [2, 1, 1],
            [THREADS, 1, 1],
            &[
                Arg::P(spec.residual_pair.ptr),
                Arg::I(hidden as i64),
                Arg::P(inner.final_norm),
                Arg::I(hidden as i64),
                Arg::F(NORM_EPS),
                Arg::I(1),
                Arg::P(spec.q8_pair.ptr),
                Arg::P(spec.xsum_pair.ptr),
                Arg::P(spec.scale_pair.ptr),
            ],
            false,
            None,
        )?);
        all.push(self.gemv_pair("gemv_pair_prequant_store", token, 0, spec.logits_pair.ptr, hidden, vocab_stride, true)?);
        let trunk_len = all.len();
        all.push(inner.launch(
            "verify_greedy",
            [1, 1, 1],
            [SAMPLE_THREADS, 1, 1],
            &[
                Arg::P(spec.logits_pair.ptr),
                Arg::I(vocab_stride as i64),
                Arg::I(vocab as i64),
                Arg::P(smp.temperature.ptr),
                Arg::P(smp.penalty.ptr),
                Arg::P(smp.inverse.ptr),
                Arg::P(smp.seen.ptr),
                Arg::P(spec.pair_tokens.ptr),
                Arg::P(spec.draft_tokens.ptr),
                Arg::P(spec.accepted.ptr),
                Arg::P(spec.emitted.ptr),
            ],
            false,
            None,
        )?);
        let body = self.draft_body()?;
        let body_len = body.len();
        all.extend(body);
        all.push(inner.launch(
            "draft_greedy",
            [1, 1, 1],
            [SAMPLE_THREADS, 1, 1],
            &[
                Arg::P(spec.draft_logits.ptr),
                Arg::I(vocab as i64),
                Arg::P(smp.temperature.ptr),
                Arg::P(smp.penalty.ptr),
                Arg::P(smp.inverse.ptr),
                Arg::P(smp.seen.ptr),
                Arg::P(spec.pair_tokens.ptr),
                Arg::P(self.b.position.ptr),
                Arg::P(spec.accepted.ptr),
            ],
            false,
            None,
        )?);
        inner.link_prefetch(&mut all);
        let greedy = all.split_off(trunk_len + 1 + body_len);
        let body = all.split_off(trunk_len + 1);
        let verify = all.split_off(trunk_len);
        let trunk = all;
        let first = spec.logits_pair.ptr;
        let second = spec.logits_pair.ptr + 4 * vocab_stride as u64;
        let guess = spec.pair_tokens.ptr + 8;
        let mut sampled = Vec::new();
        let mut tails = Vec::new();
        for slot in 0..SPECULATION_BURSTS[3] {
            let uniform = spec.spec_uniform.ptr + 16 * slot as u64;
            let mut list = self.sampler(first, uniform + 12, spec.discarded.ptr, 0, 0, false, spec.target_list.ptr)?;
            list.extend(self.sampler(second, uniform + 12, spec.bonus.ptr, 0, guess, false, 0)?);
            list.push(inner.launch(
                "verify_sampled",
                [1, 1, 1],
                [VERIFY_THREADS, 1, 1],
                &[
                    Arg::P(spec.target_list.ptr),
                    Arg::P(spec.draft_list.ptr),
                    Arg::P(spec.bonus.ptr),
                    Arg::P(uniform),
                    Arg::P(smp.seen.ptr),
                    Arg::P(spec.pair_tokens.ptr),
                    Arg::P(spec.draft_tokens.ptr),
                    Arg::P(spec.accepted.ptr),
                    Arg::P(spec.emitted.ptr),
                ],
                false,
                None,
            )?);
            sampled.push(list);
            let mut tail = self.sampler(spec.draft_logits.ptr, uniform + 8, guess, 0, 0, false, spec.draft_list.ptr)?;
            tail.push(inner.launch(
                "advance_position",
                [1, 1, 1],
                [32, 1, 1],
                &[Arg::P(self.b.position.ptr), Arg::P(spec.accepted.ptr)],
                false,
                None,
            )?);
            tails.push(tail);
        }
        Ok(SpecLists { trunk, verify, body, greedy, sampled, tails })
    }

    fn build(&mut self) -> Result<()> {
        let inner = self.inner.clone();
        let config = &inner.config;
        let head_dim = inner.shape.head_dim;
        let decode = self.build_decode()?;
        if !inner.fits(&decode)? {
            bail!("the decode kernels for this model shape exceed this GPU's per-block limits");
        }
        let b = &self.b;
        let sample = self.sampler(b.logits.ptr, self.smp.uniform.ptr, b.token.ptr + 8, 0, 0, true, 0)?;
        let resample = self.sampler(self.smp.masked.ptr, self.smp.uniform.ptr, b.token.ptr + 8, 0, 0, true, 0)?;
        if !inner.fits(&sample)? {
            bail!("the sampling kernels exceed this GPU's per-block limits");
        }
        self.smp.sample = sample;
        self.smp.resample = resample;
        if self.spec.is_some() {
            let lists = self.build_spec()?;
            let fits = inner.fits(&lists.trunk)?
                && inner.fits(&lists.verify)?
                && inner.fits(&lists.body)?
                && inner.fits(&lists.greedy)?
                && inner.fits(&lists.sampled[0])?
                && inner.fits(&lists.tails[0])?;
            if fits {
                let spec = self.spec.as_mut().expect("spec");
                spec.trunk = lists.trunk;
                spec.verify = lists.verify;
                spec.body = lists.body;
                spec.greedy = lists.greedy;
                spec.sampled = lists.sampled;
                spec.tails = lists.tails;
            } else {
                self.spec = None;
            }
        }
        let b = &self.b;
        let greedy_tail = vec![inner.launch(
            "draft_greedy",
            [1, 1, 1],
            [SAMPLE_THREADS, 1, 1],
            &[
                Arg::P(b.logits.ptr),
                Arg::I(config.vocab_size as i64),
                Arg::P(inner.ones),
                Arg::P(inner.ones + 4),
                Arg::P(inner.ones + 8),
                Arg::P(inner.seen),
                Arg::P(b.token.ptr),
                Arg::P(b.scratch.ptr),
                Arg::P(b.zero.ptr),
            ],
            false,
            None,
        )?];
        let tile_shapes_fit = inner.layers.iter().all(|layer| match &layer.mixer {
            MixerMats::Mamba(m) => config.state_dim <= plan::TILE_STATE && head_dim <= plan::TILE_HEAD && m.width <= plan::TILE_TAPS,
            MixerMats::Mla(_) => head_dim <= plan::TILE_HEAD,
        });
        let mut tile = None;
        if tile_shapes_fit {
            let list = self.build_tile()?;
            let ok = {
                let mut cached = inner.tile_ok.lock().map_err(|_| anyhow!("tile check poisoned"))?;
                match *cached {
                    Some(ok) => ok,
                    None => {
                        let ok = inner.fits(&list)?;
                        *cached = Some(ok);
                        ok
                    }
                }
            };
            if ok {
                tile = Some(list);
            }
        }
        self.decode = decode;
        self.greedy_tail = greedy_tail;
        self.tile = tile;
        Ok(())
    }

    fn run_list(&self, launches: &[Launch]) -> Result<()> {
        for launch in launches {
            launch.run(&self.inner.gpu, &self.stream)?;
        }
        Ok(())
    }

    fn capture(&self, lists: &[&[Launch]]) -> Option<GraphHandle> {
        if std::env::var_os("IVONAR_CUDA_NO_GRAPHS").is_some() {
            return None;
        }
        if self.stream.begin_capture().is_err() {
            return None;
        }
        let ok = lists.iter().all(|list| self.run_list(list).is_ok());
        let graph = self.stream.end_capture();
        if ok {
            graph.ok()
        } else {
            None
        }
    }

    fn launch_decode(&mut self) -> Result<()> {
        if !self.graphs_tried[0] {
            self.graphs_tried[0] = true;
            self.decode_graph = self.capture(&[&self.decode]);
        }
        match &self.decode_graph {
            Some(graph) => graph.launch(&self.stream),
            None => self.run_list(&self.decode),
        }
    }

    fn launch_greedy(&mut self) -> Result<()> {
        if !self.graphs_tried[1] {
            self.graphs_tried[1] = true;
            self.greedy_graph = self.capture(&[&self.decode, &self.greedy_tail]);
        }
        match &self.greedy_graph {
            Some(graph) => graph.launch(&self.stream),
            None => {
                self.run_list(&self.decode)?;
                self.run_list(&self.greedy_tail)
            }
        }
    }

    fn launch_tile(&mut self) -> Result<()> {
        let Some(tile) = &self.tile else { bail!("tile prefill is not available") };
        if !self.graphs_tried[2] {
            self.graphs_tried[2] = true;
            self.tile_graph = self.capture(&[tile]);
        }
        match (&self.tile_graph, &self.tile) {
            (Some(graph), _) => graph.launch(&self.stream),
            (None, Some(tile)) => self.run_list(tile),
            (None, None) => bail!("tile prefill is not available"),
        }
    }

    fn sync_position(&self) -> Result<()> {
        self.stream.upload(self.b.position.ptr, &[self.position as i64])
    }

    fn step(&mut self, token: u32) -> Result<Forward> {
        self.settle()?;
        self.token = None;
        self.ensure_positions(self.position + 1)?;
        self.sync_position()?;
        self.stream.upload(self.b.token.ptr + 8, &[token as i64])?;
        self.launch_decode()?;
        self.position += 1;
        let config = &self.inner.config;
        let mut logits = vec![0.0f32; config.vocab_size];
        let mut residual = vec![0.0f32; config.hidden_dim];
        self.stream.download(self.b.logits.ptr, &mut logits)?;
        self.stream.download(self.b.residual.ptr, &mut residual)?;
        self.stream.sync()?;
        Ok(Forward { hidden: host_norm(&residual, &self.inner.final_norm_host), logits: vec![logits] })
    }

    fn logits_head(&mut self) -> Result<Ptr> {
        if self.tile_head.is_none() {
            let (hidden, vocab) = (self.inner.config.hidden_dim, self.inner.config.vocab_size);
            let logits = self.inner.gpu.alloc(4 * TILE * vocab)?;
            let launches = vec![
                self.quantize_tile("norm", self.b.residual_tile.ptr, hidden, hidden, self.inner.final_norm, 1)?,
                self.gemm_tile("store", &self.inner.token, logits.ptr, vocab)?,
            ];
            self.tile_head = Some((logits, launches));
        }
        Ok(self.tile_head.as_ref().map(|(logits, _)| logits.ptr).unwrap_or(0))
    }

    fn run_tile(&mut self, tokens: &[u32], next: Option<u32>) -> Result<usize> {
        let count = tokens.len().min(TILE);
        let mut staged = [0i64; TILE + 2];
        for (slot, token) in tokens.iter().take(TILE).enumerate() {
            staged[slot] = *token as i64;
        }
        staged[TILE] = count as i64;
        staged[TILE + 1] = count as i64 - 1;
        self.stream.upload(self.b.tile_tokens.ptr, &staged[..TILE])?;
        self.stream.upload(self.b.tile_valid.ptr, &staged[TILE..TILE + 1])?;
        self.stream.upload(self.b.tile_extra.ptr, &staged[TILE + 1..])?;
        if let Some(spec) = &self.spec {
            let mut following = [0i64; TILE];
            for (slot, token) in tokens[1..].iter().copied().chain(next).take(TILE).enumerate() {
                following[slot] = token as i64;
            }
            self.stream.upload(spec.tile_next.ptr, &following)?;
        }
        self.launch_tile()?;
        self.position += count;
        Ok(count)
    }

    fn read(&mut self, tokens: &[u32], next: Option<u32>) -> Result<()> {
        if self.tile.is_none() {
            for token in tokens {
                self.step(*token)?;
            }
            return Ok(());
        }
        self.settle()?;
        self.token = None;
        self.ensure_positions((self.position + tokens.len() + 1).min(self.inner.max_len))?;
        self.sync_position()?;
        for offset in (0..tokens.len()).step_by(TILE) {
            self.run_tile(&tokens[offset..], next)?;
        }
        self.stream.sync()
    }

    fn prefill(&mut self, tokens: &[u32], all_logits: bool) -> Result<Forward> {
        self.settle()?;
        self.token = None;
        let hidden = self.inner.config.hidden_dim;
        let vocab = self.inner.config.vocab_size;
        self.ensure_positions((self.position + tokens.len() + 1).min(self.inner.max_len))?;
        if self.tile.is_none() {
            let mut hidden_rows = Vec::with_capacity(tokens.len() * hidden);
            let mut logits = Vec::new();
            for (index, token) in tokens.iter().enumerate() {
                let out = self.step(*token)?;
                hidden_rows.extend(out.hidden);
                if all_logits || index + 1 == tokens.len() {
                    logits.extend(out.logits);
                }
            }
            return Ok(Forward { hidden: hidden_rows, logits });
        }
        let needed = 4 * tokens.len() * hidden;
        if self.hidden_all.as_ref().is_none_or(|buffer| buffer.bytes < needed) {
            self.hidden_all = None;
            self.hidden_all = Some(self.inner.gpu.alloc(needed.next_power_of_two())?);
        }
        let hidden_all = self.hidden_all.as_ref().map(|buffer| buffer.ptr).unwrap_or(0);
        let head = if all_logits { Some(self.logits_head()?) } else { None };
        self.sync_position()?;
        let mut all = if all_logits { vec![0.0f32; tokens.len() * vocab] } else { Vec::new() };
        for offset in (0..tokens.len()).step_by(TILE) {
            let count = self.run_tile(&tokens[offset..], None)?;
            self.stream.copy(hidden_all + (4 * offset * hidden) as u64, self.b.residual_tile.ptr, 4 * count * hidden)?;
            if let Some(logits) = head {
                if let Some((_, launches)) = &self.tile_head {
                    self.run_list(launches)?;
                }
                self.stream.download(logits, &mut all[offset * vocab..(offset + count) * vocab])?;
                self.stream.sync()?;
            }
        }
        let mut residual = vec![0.0f32; tokens.len() * hidden];
        self.stream.download(hidden_all, &mut residual)?;
        let mut last = Vec::new();
        if !all_logits {
            last = vec![0.0f32; vocab];
            self.stream.download(self.b.logits.ptr, &mut last)?;
        }
        self.stream.sync()?;
        let norm = &self.inner.final_norm_host;
        let hidden_rows: Vec<f32> = residual.chunks(hidden).flat_map(|row| host_norm(row, norm)).collect();
        let logits = if all_logits { all.chunks(vocab).map(|row| row.to_vec()).collect() } else { vec![last] };
        Ok(Forward { hidden: hidden_rows, logits })
    }

    fn greedy(&mut self, first_token: u32, max_tokens: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.settle()?;
        self.token = None;
        let mut out = Vec::new();
        if max_tokens == 0 || stop_ids.contains(&first_token) {
            return Ok(out);
        }
        out.push(first_token);
        self.sync_position()?;
        self.stream.upload(self.b.token.ptr + 8, &[first_token as i64])?;
        while out.len() < max_tokens && self.position < self.inner.max_len {
            let burst = (max_tokens - out.len()).min(BURST).min(self.inner.max_len - self.position);
            self.ensure_positions(self.position + burst)?;
            for slot in 0..burst {
                self.launch_greedy()?;
                self.stream.download_raw((self.pinned.ptr as *mut u8).wrapping_add(8 * slot) as *mut c_void, self.b.token.ptr + 8, 8)?;
            }
            self.stream.sync()?;
            let produced: Vec<i64> = self.pinned.as_slice::<i64>(burst).to_vec();
            for (index, token) in produced.iter().enumerate() {
                let token = *token as u32;
                if stop_ids.contains(&token) {
                    self.position += index + 1;
                    return Ok(out);
                }
                out.push(token);
            }
            self.position += burst;
        }
        Ok(out)
    }

    fn capture_spec(&self, sampled: bool, steps: usize) -> Option<GraphHandle> {
        if std::env::var_os("IVONAR_CUDA_NO_GRAPHS").is_some() {
            return None;
        }
        self.spec.as_ref()?;
        if self.stream.begin_capture().is_err() {
            return None;
        }
        let ok = self.run_spec(sampled, steps).is_ok();
        let graph = self.stream.end_capture();
        if ok {
            graph.ok()
        } else {
            None
        }
    }

    fn run_spec(&self, sampled: bool, steps: usize) -> Result<()> {
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation"))?;
        self.stream.zero(spec.emitted.ptr, 8)?;
        for slot in 0..steps {
            self.run_list(&spec.trunk)?;
            self.run_list(if sampled { &spec.sampled[slot] } else { &spec.verify })?;
            self.run_list(&spec.body)?;
            self.run_list(if sampled { &spec.tails[slot] } else { &spec.greedy })?;
        }
        Ok(())
    }

    fn run_draft(&self, sampled: bool) -> Result<()> {
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation"))?;
        self.run_list(&spec.body)?;
        self.run_list(if sampled { &spec.tails[0] } else { &spec.greedy })
    }

    fn launch_spec(&mut self, sampled: bool, steps: usize) -> Result<()> {
        let known = self.spec.as_ref().is_some_and(|spec| spec.graphs.contains_key(&(sampled, steps)));
        if !known {
            let graph = self.capture_spec(sampled, steps);
            if let Some(spec) = self.spec.as_mut() {
                spec.graphs.insert((sampled, steps), graph);
            }
        }
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation"))?;
        match spec.graphs.get(&(sampled, steps)) {
            Some(Some(graph)) => graph.launch(&self.stream),
            _ => self.run_spec(sampled, steps),
        }
    }

    fn launch_draft(&mut self, sampled: bool) -> Result<()> {
        let known = self.spec.as_ref().is_some_and(|spec| spec.draft_graphs.contains_key(&sampled));
        if !known {
            let graph = if std::env::var_os("IVONAR_CUDA_NO_GRAPHS").is_some() || self.stream.begin_capture().is_err() {
                None
            } else {
                let ok = self.run_draft(sampled).is_ok();
                let graph = self.stream.end_capture();
                if ok {
                    graph.ok()
                } else {
                    None
                }
            };
            if let Some(spec) = self.spec.as_mut() {
                spec.draft_graphs.insert(sampled, graph);
            }
        }
        let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation"))?;
        match spec.draft_graphs.get(&sampled) {
            Some(Some(graph)) => graph.launch(&self.stream),
            _ => self.run_draft(sampled),
        }
    }

    fn launch_advance(&mut self) -> Result<()> {
        if self.smp.advance_graph.is_none() {
            let graph = self.capture(&[&self.decode, &self.smp.sample]);
            self.smp.advance_graph = Some(graph);
        }
        match &self.smp.advance_graph {
            Some(Some(graph)) => graph.launch(&self.stream),
            _ => {
                self.run_list(&self.decode)?;
                self.run_list(&self.smp.sample)
            }
        }
    }

    fn uniform(&mut self) -> f32 {
        self.smp.rng = self.smp.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.smp.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / 16_777_216.0
    }

    fn stage_uniforms(&mut self, count: usize) {
        let values: Vec<f32> = (0..count).map(|_| self.uniform()).collect();
        self.staging.as_mut_slice::<f32>(count).copy_from_slice(&values);
    }

    fn staged(&self, index: usize, count: usize) -> &[f32] {
        &self.staging.as_slice::<f32>(index + count)[index..]
    }

    fn settle(&mut self) -> Result<()> {
        let Some(spec) = self.spec.as_mut() else { return Ok(()) };
        if spec.live.is_none() {
            return Ok(());
        }
        spec.live = None;
        let accepted = spec.accepted_host;
        let last = spec.last;
        let spec = self.spec.as_ref().expect("spec");
        if accepted == 0 {
            for (state, mid) in self.states.iter().zip(&spec.mids) {
                if let (LayerState::Mamba { ssm, prev, conv }, Some([ssm_mid, prev_mid, conv_mid])) = (state, mid) {
                    self.stream.copy(ssm.ptr, ssm_mid.ptr, ssm.bytes)?;
                    self.stream.copy(prev.ptr, prev_mid.ptr, prev.bytes)?;
                    self.stream.copy(conv.ptr, conv_mid.ptr, conv.bytes)?;
                }
            }
        }
        let hidden = self.inner.config.hidden_dim;
        let row = if accepted != 0 { 4 * hidden as u64 } else { 0 };
        self.stream.copy(self.b.residual.ptr, spec.residual_pair.ptr + row, 4 * hidden)?;
        self.stream.copy(self.b.token.ptr + 8, spec.pair_tokens.ptr, 8)?;
        self.stream.sync()?;
        self.token = Some(last);
        Ok(())
    }

    fn speculation_ready(&self) -> bool {
        match &self.spec {
            Some(spec) if spec.live.is_some() => true,
            Some(_) => self.position >= 1 && self.position + 3 <= self.inner.max_len && self.token.is_some(),
            None => false,
        }
    }

    fn bootstrap(&mut self, sampled: bool) -> Result<()> {
        let current = self.token.ok_or_else(|| anyhow!("speculation needs a sampled token to continue from"))?;
        self.ensure_positions(self.position + 2)?;
        if sampled {
            self.stage_uniforms(4);
        }
        {
            let spec = self.spec.as_ref().ok_or_else(|| anyhow!("no speculation"))?;
            let hidden = self.inner.config.hidden_dim;
            self.stream.copy(spec.residual_pair.ptr, self.b.residual.ptr, 4 * hidden)?;
            self.stream.copy(spec.draft_tokens.ptr, self.b.token.ptr + 8, 8)?;
            self.stream.upload(spec.accepted.ptr, &[0i64])?;
            self.stream.upload(self.b.position.ptr, &[(self.position - 1) as i64])?;
            if sampled {
                self.stream.upload(spec.spec_uniform.ptr, self.staged(0, 4))?;
            }
        }
        self.launch_draft(sampled)?;
        let spec = self.spec.as_mut().ok_or_else(|| anyhow!("no speculation"))?;
        self.stream.copy(spec.pair_tokens.ptr, self.b.token.ptr + 8, 8)?;
        self.stream.upload(spec.accepted.ptr, &[1i64])?;
        spec.live = Some(sampled);
        spec.accepted_host = 1;
        spec.last = current;
        self.token = None;
        Ok(())
    }

    fn speculate(&mut self, count: usize, stop_ids: &[u32], sampled: bool) -> Result<Vec<u32>> {
        if self.spec.as_ref().and_then(|spec| spec.live).is_some_and(|mode| mode != sampled) {
            self.settle()?;
        }
        if self.spec.as_ref().is_some_and(|spec| spec.live.is_none()) {
            self.bootstrap(sampled)?;
        }
        let mut out = Vec::new();
        while out.len() < count {
            let room = self.inner.max_len.saturating_sub(self.position + 1);
            let wanted = count - out.len();
            let mut steps = SPECULATION_BURSTS.iter().copied().filter(|size| 2 * size <= wanted.min(room)).max().unwrap_or(0);
            if steps == 0 {
                if room < 2 {
                    self.settle()?;
                    let rest = self.single_steps(wanted, stop_ids)?;
                    out.extend(rest);
                    return Ok(out);
                }
                steps = 1;
            }
            self.ensure_positions(self.position + 2 * steps + 1)?;
            if sampled {
                self.stage_uniforms(4 * steps);
                let target = self.spec.as_ref().expect("spec").spec_uniform.ptr;
                self.stream.upload(target, self.staged(0, 4 * steps))?;
            }
            self.launch_spec(sampled, steps)?;
            let (emitted, accepted) = {
                let spec = self.spec.as_ref().expect("spec");
                (spec.emitted.ptr, spec.accepted.ptr)
            };
            self.stream.download_raw(self.pinned.ptr, emitted, 8 * (1 + 2 * steps))?;
            self.stream.download_raw((self.pinned.ptr as *mut u8).wrapping_add(8 * 24) as *mut c_void, accepted, 8)?;
            self.stream.sync()?;
            let values: Vec<i64> = self.pinned.as_slice::<i64>(25).to_vec();
            let kept = (values[0].max(0) as usize).min(2 * steps);
            self.position += kept;
            let spec = self.spec.as_mut().expect("spec");
            spec.accepted_host = values[24];
            spec.steps += steps;
            spec.tokens += kept;
            if kept > 0 {
                spec.last = values[kept] as u32;
            }
            for value in &values[1..1 + kept] {
                let token = *value as u32;
                out.push(token);
                if stop_ids.contains(&token) {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    fn single_steps(&mut self, count: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        if self.token.is_none() {
            bail!("sample a token before advancing");
        }
        let mut out = Vec::new();
        self.sync_position()?;
        while out.len() < count {
            let burst = (count - out.len()).min(BURST).min(self.inner.max_len - self.position);
            if burst == 0 {
                break;
            }
            self.ensure_positions(self.position + burst)?;
            self.stage_uniforms(burst);
            for slot in 0..burst {
                self.stream.upload(self.smp.uniform.ptr, self.staged(slot, 1))?;
                self.launch_advance()?;
                self.stream.download_raw((self.pinned.ptr as *mut u8).wrapping_add(8 * slot) as *mut c_void, self.b.token.ptr + 8, 8)?;
            }
            self.stream.sync()?;
            let produced: Vec<i64> = self.pinned.as_slice::<i64>(burst).to_vec();
            self.position += burst;
            self.token = produced.last().map(|t| *t as u32);
            for value in produced {
                let token = value as u32;
                out.push(token);
                if stop_ids.contains(&token) {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    fn configure_sampling(&mut self, temperature: f32, top_k: usize, penalty: f32, penalized: &[u32]) -> Result<()> {
        if !(temperature > 0.0 && temperature.is_finite() && penalty > 0.0 && penalty.is_finite()) {
            bail!("temperature and repetition penalty must be positive");
        }
        self.settle()?;
        let effective = if top_k > 0 && top_k <= plan::MAX_TOP_K { top_k } else { plan::MAX_TOP_K };
        let vocab = self.inner.config.vocab_size;
        let mut seen = vec![0u8; self.smp.seen.bytes];
        for id in penalized {
            if (*id as usize) < vocab {
                seen[*id as usize] = 1;
            }
        }
        self.stream.upload(self.smp.temperature.ptr, &[temperature])?;
        self.stream.upload(self.smp.penalty.ptr, &[penalty])?;
        self.stream.upload(self.smp.inverse.ptr, &[1.0 / penalty])?;
        self.stream.upload(self.smp.top_k.ptr, &[effective as i64])?;
        self.stream.upload(self.smp.seen.ptr, &seen)?;
        self.stream.sync()?;
        self.smp.greedy = effective == 1;
        Ok(())
    }

    fn set_penalty(&mut self, value: f32) -> Result<()> {
        if !(value > 0.0 && value.is_finite()) {
            bail!("the repetition penalty must be positive");
        }
        self.stream.upload(self.smp.penalty.ptr, &[value])?;
        self.stream.upload(self.smp.inverse.ptr, &[1.0 / value])
    }

    fn read_token(&mut self) -> Result<u32> {
        self.stream.download_raw(self.pinned.ptr, self.b.token.ptr + 8, 8)?;
        self.stream.sync()?;
        let token = self.pinned.as_slice::<i64>(1)[0] as u32;
        Ok(token)
    }

    fn sample(&mut self) -> Result<u32> {
        self.settle()?;
        self.stage_uniforms(1);
        self.stream.upload(self.smp.uniform.ptr, self.staged(0, 1))?;
        self.run_list(&self.smp.sample)?;
        let token = self.read_token()?;
        self.token = Some(token);
        Ok(token)
    }

    fn feed(&mut self, token: u32) -> Result<()> {
        if self.token != Some(token) {
            self.stream.upload(self.b.token.ptr + 8, &[token as i64])?;
            self.stream.fill8(self.smp.seen.ptr + token as u64, 1, 1)?;
            self.token = Some(token);
        }
        Ok(())
    }

    fn advance(&mut self, token: u32) -> Result<u32> {
        self.settle()?;
        if self.position + 1 > self.inner.max_len {
            bail!("the session has no free position left");
        }
        self.feed(token)?;
        self.ensure_positions(self.position + 1)?;
        self.sync_position()?;
        self.stage_uniforms(1);
        self.stream.upload(self.smp.uniform.ptr, self.staged(0, 1))?;
        self.launch_advance()?;
        self.position += 1;
        let next = self.read_token()?;
        self.token = Some(next);
        Ok(next)
    }

    fn advance_many(&mut self, count: usize, stop_ids: &[u32], speculate: bool) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if speculate && self.speculation_ready() {
            let sampled = !self.smp.greedy;
            return self.speculate(count, stop_ids, sampled);
        }
        self.settle()?;
        self.single_steps(count, stop_ids)
    }

    fn resample_without(&mut self, banned: &[u32]) -> Result<Option<u32>> {
        self.settle()?;
        let previous = self.token;
        let vocab = self.inner.config.vocab_size;
        self.stream.copy(self.smp.masked.ptr, self.b.logits.ptr, 4 * vocab)?;
        for id in banned {
            if (*id as usize) < vocab {
                self.stream.fill32(self.smp.masked.ptr + 4 * *id as u64, NEG_INF_BITS, 1)?;
            }
        }
        self.stage_uniforms(1);
        self.stream.upload(self.smp.uniform.ptr, self.staged(0, 1))?;
        self.run_list(&self.smp.resample)?;
        let token = self.read_token()?;
        if banned.contains(&token) {
            if let Some(previous) = previous {
                self.stream.upload(self.b.token.ptr + 8, &[previous as i64])?;
                self.stream.sync()?;
            }
            return Ok(None);
        }
        self.token = Some(token);
        Ok(Some(token))
    }

    fn logits(&mut self) -> Result<Vec<f32>> {
        let mut logits = vec![0.0f32; self.inner.config.vocab_size];
        self.stream.download(self.b.logits.ptr, &mut logits)?;
        self.stream.sync()?;
        Ok(logits)
    }

    fn greedy_speculative(&mut self, first_token: u32, max_tokens: usize, stop_ids: &[u32]) -> Result<Vec<u32>> {
        self.settle()?;
        if max_tokens == 0 || stop_ids.contains(&first_token) {
            return Ok(Vec::new());
        }
        if self.spec.is_none() || self.position == 0 || self.position + 3 > self.inner.max_len {
            return self.greedy(first_token, max_tokens, stop_ids);
        }
        self.stream.upload(self.b.token.ptr + 8, &[first_token as i64])?;
        self.token = Some(first_token);
        let mut out = vec![first_token];
        let mut rest = self.speculate(max_tokens - 1, stop_ids, false)?;
        if rest.last().is_some_and(|token| stop_ids.contains(token)) {
            rest.pop();
        }
        rest.truncate(max_tokens - 1);
        out.extend(rest);
        self.settle()?;
        self.token = None;
        Ok(out)
    }

    pub fn seed(&mut self, seed: u64) {
        self.smp.rng = seed;
    }

    pub fn speculation_stats(&self) -> Option<(usize, usize)> {
        self.spec.as_ref().map(|spec| (spec.steps, spec.tokens))
    }

    pub fn speculative(&self) -> bool {
        self.spec.is_some()
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) -> Result<()> {
        self.inner.gpu.bind()?;
        for state in &self.states {
            if let LayerState::Mamba { ssm, prev, conv } = state {
                for buffer in [ssm, prev, conv] {
                    self.stream.zero(buffer.ptr, buffer.bytes)?;
                }
            }
        }
        if let Some(spec) = self.spec.as_mut() {
            spec.live = None;
        }
        self.token = None;
        self.position = 0;
        self.stream.sync()
    }

    fn lasting(&self) -> Vec<&Buffer> {
        let mut buffers = vec![&self.b.logits, &self.b.residual];
        for state in &self.states {
            if let LayerState::Mamba { ssm, prev, conv } = state {
                buffers.extend([ssm, prev, conv]);
            }
        }
        buffers
    }

    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.inner.gpu.bind()?;
        self.settle()?;
        let buffers = self.lasting();
        let storage = self.inner.gpu.alloc(buffers.iter().map(|buffer| buffer.bytes).sum())?;
        let mut offset = 0;
        for buffer in buffers {
            self.stream.copy(storage.ptr + offset as u64, buffer.ptr, buffer.bytes)?;
            offset += buffer.bytes;
        }
        self.stream.sync()?;
        Ok(Snapshot { position: self.position, storage })
    }

    pub fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
        self.inner.gpu.bind()?;
        let mut offset = 0;
        for buffer in self.lasting() {
            self.stream.copy(buffer.ptr, snapshot.storage.ptr + offset as u64, buffer.bytes)?;
            offset += buffer.bytes;
        }
        if let Some(spec) = self.spec.as_mut() {
            spec.live = None;
        }
        self.token = None;
        self.position = snapshot.position;
        self.stream.sync()
    }

    pub fn tile_prefill(&self) -> bool {
        self.tile.is_some()
    }

    pub fn graphs(&self) -> bool {
        self.decode_graph.is_some() || self.greedy_graph.is_some()
    }
}
