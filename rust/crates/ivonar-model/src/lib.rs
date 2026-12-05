pub mod checkpoint;
pub mod config;
pub mod pickle;
pub mod reference;
pub mod tokenizer;
pub mod weights;

use anyhow::{bail, Result};
use std::path::Path;

pub struct Loaded {
    pub weights: weights::Weights,
    pub tokenizer: tokenizer::Tokenizer,
    pub stage: String,
    pub step: i64,
    pub lineup: String,
}

pub fn load(model: &Path, tokenizer_path: &Path) -> Result<Loaded> {
    let tokenizer = tokenizer::Tokenizer::load(tokenizer_path)?;
    let checkpoint = checkpoint::Checkpoint::open(model)?;
    let expected = checkpoint.meta_str("tokenizer_sha256").unwrap_or_default();
    if expected != tokenizer.sha256 {
        bail!("{} does not belong to this model (tokenizer sha256 mismatch)", tokenizer_path.display());
    }
    let stage = checkpoint.meta_str("stage").unwrap_or_default();
    let step = checkpoint.meta_i64("step").unwrap_or(0);
    let lineup = checkpoint.meta_str("lineup").unwrap_or_default().trim().to_lowercase();
    let weights = weights::Weights::from_checkpoint(checkpoint)?;
    if tokenizer.vocab_size != 0 && tokenizer.vocab_size != weights.config.vocab_size {
        bail!("tokenizer vocabulary {} does not match the model's {}", tokenizer.vocab_size, weights.config.vocab_size);
    }
    Ok(Loaded { weights, tokenizer, stage, step, lineup })
}
