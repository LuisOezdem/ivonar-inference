pub const TILE: usize = 32;
pub const THREADS: usize = 256;
pub const CHUNK: usize = 64;
pub const MAX_TOP_K: usize = 256;
pub const SAMPLE_THREADS: usize = 1024;
pub const TILE_HEAD: usize = 128;
pub const TILE_STATE: usize = 16;
pub const TILE_TAPS: usize = 8;
pub const LATENT_TILE: usize = 32;
pub const LATENT_SHARED_LIMIT: usize = 46 * 1024;
pub const LATENT_MAX_SPLITS: usize = 1024;
pub const LATENT_MIN_TILES: usize = 1;
pub const LATENT8_GROUP: usize = 8;

pub struct Variant {
    pub arch: u32,
    pub defines: &'static str,
    pub ptx: &'static str,
}

#[derive(Clone, Debug)]
pub struct Shape {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub latent: usize,
    pub rope_keys: usize,
    pub dense: usize,
    pub state: usize,
    pub conv_width: usize,
    pub attention: bool,
    pub draft: bool,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub mode: String,
    pub note: Option<String>,
    pub defines: Vec<(String, i64)>,
    pub max_chunks: usize,
    pub rope_group: usize,
    pub head_split: usize,
    pub mma: Option<(usize, usize)>,
    pub mma_shared: (usize, usize),
    pub mma_threads: (usize, usize),
}

impl Shape {
    pub fn rope_group(&self) -> usize {
        if self.attention {
            self.heads / self.rope_keys
        } else {
            1
        }
    }

    pub fn max_chunks(&self) -> usize {
        let mut widths = vec![self.hidden, self.dense];
        if self.attention {
            widths.push(self.latent);
        }
        if self.draft {
            widths.push(self.latent);
            widths.push(2 * self.hidden);
        }
        widths.iter().max().copied().unwrap_or(0).div_ceil(CHUNK)
    }

    fn tile_fits(&self) -> bool {
        self.state <= TILE_STATE && self.head_dim <= TILE_HEAD && self.conv_width <= TILE_TAPS
    }
}

pub fn latent_shared_bytes(heads: usize, latent: usize, rope: usize) -> usize {
    let floats = heads * latent + heads * rope + LATENT_TILE * heads + 5 * LATENT_TILE * (heads + 1) + 3 * heads;
    4 * floats + LATENT_TILE * (latent + 16)
}

pub fn latent_head_split(heads: usize, rope_group: usize, latent: usize, rope: usize) -> Option<usize> {
    (1..=heads).find(|split| {
        heads.is_multiple_of(*split)
            && (heads / split).is_multiple_of(rope_group)
            && latent_shared_bytes(heads / split, latent, rope) <= LATENT_SHARED_LIMIT
    })
}

pub fn mma_shared_bytes(
    rows: usize,
    split: usize,
    heads: usize,
    rope_group: usize,
    latent: usize,
    rope: usize,
    key_group: Option<usize>,
) -> usize {
    let block_heads = heads / split;
    let head_rows = rows * block_heads;
    let padded = head_rows.div_ceil(8) * 8;
    let query_row = latent + rope.div_ceil(16) * 16 + 8;
    let keys = block_heads / rope_group;
    let mut fields: Vec<(usize, usize)> = vec![(2 * padded * query_row * 2, 2), (16 * (latent + 16), 16)];
    match key_group {
        None => fields.push((16 * keys * rope * 2, 16)),
        Some(group) => {
            fields.push((16 * keys * rope, 16));
            fields.push((16 * keys * (rope / group) * 4, 4));
        }
    }
    fields.extend([(2 * padded * 24 * 2, 2), (16 * 4, 4), (padded * 4, 4), (padded * 2 * 4, 4)]);
    let mut size: usize = 0;
    for (bytes, align) in fields {
        size = size.div_ceil(align) * align + bytes;
    }
    size.div_ceil(16) * 16
}

pub fn latent_mma_splits(
    heads: usize,
    rope_group: usize,
    latent: usize,
    rope: usize,
    limit: usize,
    key_group: Option<usize>,
) -> Option<(usize, usize)> {
    let fits = |rows: usize, split: usize| {
        heads.is_multiple_of(split)
            && (heads / split).is_multiple_of(rope_group)
            && mma_shared_bytes(rows, split, heads, rope_group, latent, rope, key_group) <= limit
    };
    let one = (1..=heads).find(|split| fits(1, *split))?;
    let two = (2 * one..=heads).find(|split| fits(2, *split)).or_else(|| (1..=heads).find(|split| fits(2, *split)))?;
    Some((one, two))
}

fn latent_problem(shape: &Shape) -> Option<String> {
    if !shape.attention {
        return Some("the model has no attention block".into());
    }
    if !shape.latent.is_multiple_of(16) {
        return Some(format!("its latent width {} is not a multiple of 16", shape.latent));
    }
    if shape.head_dim > TILE_HEAD {
        return Some(format!("its head width {} exceeds {TILE_HEAD}", shape.head_dim));
    }
    if latent_head_split(shape.heads, shape.rope_group(), shape.latent, shape.rope_dim).is_none() {
        return Some("the latent attention queries do not fit the shared memory of a block".into());
    }
    if !shape.tile_fits() {
        return Some("the tile prefill does not take its shape".into());
    }
    None
}

fn latent8_problem(rope_dim: usize, group: usize) -> Option<String> {
    if group != 8 && (group == 0 || !group.is_multiple_of(16)) {
        return Some(format!("the kernels take groups of 8 or a multiple of 16 dimensions, not {group}"));
    }
    if !rope_dim.is_multiple_of(16) {
        return Some(format!("its rotary width {rope_dim} is not a multiple of 16"));
    }
    if !rope_dim.is_multiple_of(group) {
        return Some(format!("its rotary width {rope_dim} is not a multiple of the group of {group}"));
    }
    None
}

pub fn resolve_mode(shape: &Shape, requested: &str) -> Result<(String, Option<String>), String> {
    match requested {
        "full" => Ok(("full".into(), None)),
        "latent" | "latent8" => {
            if let Some(problem) = latent_problem(shape) {
                return Ok((
                    "full".into(),
                    Some(format!("the latent cache does not fit this model ({problem}), so the caches keep full keys and values")),
                ));
            }
            if requested == "latent8" {
                if let Some(problem) = latent8_problem(shape.rope_dim, LATENT8_GROUP) {
                    return Ok((
                        "latent".into(),
                        Some(format!("the INT8 rotary keys do not fit this model ({problem}), so they stay float16")),
                    ));
                }
            }
            Ok((requested.into(), None))
        }
        other => Err(format!("cache mode must be one of: full, latent, latent8 (not {other})")),
    }
}

pub fn plan(shape: &Shape, requested: &str, mma_limit: Option<usize>) -> Result<Plan, String> {
    let (mode, note) = resolve_mode(shape, requested)?;
    let rope_group = shape.rope_group();
    let max_chunks = shape.max_chunks();
    let mut defines: Vec<(String, i64)> = vec![
        ("HEAD_DIM".into(), shape.head_dim as i64),
        ("MAX_CHUNKS".into(), max_chunks as i64),
        ("MAX_TOPK".into(), MAX_TOP_K.min(SAMPLE_THREADS) as i64),
        ("TILE".into(), TILE as i64),
        ("ROPE_GROUP".into(), rope_group as i64),
    ];
    let mut head_split = 1;
    let mut mma = None;
    let mut mma_shared = (0, 0);
    let mut mma_threads = (0, 0);
    if mode != "full" {
        let int8 = mode == "latent8";
        let key_group = if int8 { Some(LATENT8_GROUP) } else { None };
        if let Some(limit) = mma_limit {
            mma = latent_mma_splits(shape.heads, rope_group, shape.latent, shape.rope_dim, limit, key_group);
        }
        if let Some((one, two)) = mma {
            mma_shared = (
                mma_shared_bytes(1, one, shape.heads, rope_group, shape.latent, shape.rope_dim, key_group),
                mma_shared_bytes(2, two, shape.heads, rope_group, shape.latent, shape.rope_dim, key_group),
            );
            mma_threads = (32 * (shape.heads / one).div_ceil(8), 32 * (2 * shape.heads / two).div_ceil(8));
            defines.push(("LATENT_MMA".into(), 1));
            defines.push(("MMA_SPLIT_ONE".into(), one as i64));
            defines.push(("MMA_SPLIT_TWO".into(), two as i64));
        }
        head_split = latent_head_split(shape.heads, rope_group, shape.latent, shape.rope_dim)
            .ok_or_else(|| "the latent attention queries do not fit the shared memory of a block".to_string())?;
        defines.push(("LATENT_SIMT".into(), 1));
        defines.push(("HEAD_SPLIT".into(), head_split as i64));
        if int8 {
            defines.push(("ROPE_INT8".into(), 1));
            defines.push(("ROPE_QG".into(), LATENT8_GROUP as i64));
        }
        defines.push(("LATENT_CACHE".into(), 1));
        defines.push(("LAT_DIM".into(), shape.latent as i64));
        defines.push(("NUM_HEADS".into(), shape.heads as i64));
        defines.push(("ROPE_DIM".into(), shape.rope_dim as i64));
        defines.push(("LAT_MAX_SPLITS".into(), LATENT_MAX_SPLITS as i64));
        defines.push(("LAT_MIN_TILES".into(), LATENT_MIN_TILES as i64));
    }
    defines.sort();
    Ok(Plan { mode, note, defines, max_chunks, rope_group, head_split, mma, mma_shared, mma_threads })
}

pub fn define_key(defines: &[(String, i64)]) -> String {
    let mut sorted = defines.to_vec();
    sorted.sort();
    sorted.iter().map(|(name, value)| format!("{name}={value}")).collect::<Vec<_>>().join(" ")
}
