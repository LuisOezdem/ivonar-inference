use crate::backend::{Model, Session};
use crate::generate::{CallBan, NgramBlocker, Rng, Sampler, SpanGuard, MAX_REDRAWS, TOOL_CLOSE};
use anyhow::{bail, Result};
use ivonar_model::tokenizer::Tokenizer;
use std::collections::{HashSet, VecDeque};

pub const BURST: usize = 16;

pub struct PromptCache {
    pub ids: Vec<u32>,
    pub session: Session,
    pub logits: Vec<f32>,
}
const CALL_WINDOW: usize = 48;

pub struct StreamOptions<'a> {
    pub prompt: &'a str,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub stop_ids: &'a [u32],
    pub penalized_text: &'a str,
    pub no_repeat_ngram_size: usize,
    pub tool_calls: bool,
    pub answer_prefix: &'a str,
    pub forbid_tool_calls: bool,
}

enum Driver<'a> {
    Host { model: &'a Model, session: Session, sampler: Sampler, logits: Vec<f32> },
    Device { model: &'a ivonar_cuda::CudaModel, session: ivonar_cuda::CudaSession, speculate: bool },
}

impl Driver<'_> {
    fn sample(&mut self) -> Result<Option<u32>> {
        match self {
            Driver::Host { sampler, logits, .. } => Ok(sampler.draw(logits, &HashSet::new())),
            Driver::Device { model, session, .. } => Ok(Some(model.sample(session)?)),
        }
    }

    fn resample(&mut self, banned: &HashSet<u32>) -> Result<Option<u32>> {
        match self {
            Driver::Host { sampler, logits, .. } => Ok(sampler.draw(logits, banned)),
            Driver::Device { model, session, .. } => {
                let list: Vec<u32> = banned.iter().copied().collect();
                model.resample_without(session, &list)
            }
        }
    }

    fn plain(&mut self, plain: bool, penalty: f32) -> Result<()> {
        match self {
            Driver::Host { sampler, .. } => {
                sampler.plain(plain);
                Ok(())
            }
            Driver::Device { model, session, .. } => model.set_penalty(session, if plain { 1.0 } else { penalty }),
        }
    }

    fn advance(&mut self, token: u32) -> Result<Option<u32>> {
        match self {
            Driver::Host { model, session, sampler, logits } => {
                let step = model.forward(session, &[token], false)?;
                *logits = step.logits.into_iter().last().unwrap_or_default();
                Ok(sampler.draw(logits, &HashSet::new()))
            }
            Driver::Device { model, session, .. } => Ok(Some(model.advance(session, token)?)),
        }
    }

    fn advance_many(&mut self, token: u32, count: usize, stops: &[u32]) -> Result<Vec<u32>> {
        match self {
            Driver::Device { model, session, speculate } => {
                if *speculate {
                    model.advance_many(session, count, stops)
                } else {
                    model.advance_many_single(session, count, stops)
                }
            }
            Driver::Host { .. } => Ok(self.advance(token)?.into_iter().collect()),
        }
    }
}

fn piece(tokenizer: &Tokenizer, token: u32) -> String {
    tokenizer.decode(&[token]).unwrap_or_default()
}

fn checked(driver: &mut Driver, tokenizer: &Tokenizer, guard: &SpanGuard, blocker: &NgramBlocker, calls: Option<&CallBan>, token: u32) -> Result<u32> {
    let mut token = token;
    if let Some(ban) = calls {
        let mut banned: HashSet<u32> = HashSet::new();
        while ban.rejects(guard, token, &piece(tokenizer, token)) && banned.len() < MAX_REDRAWS {
            banned.insert(token);
            match driver.resample(&banned)? {
                Some(replacement) => token = replacement,
                None => return Ok(token),
            }
        }
    }
    if !blocker.active() || guard.inside() {
        return Ok(token);
    }
    let banned = blocker.banned();
    if !banned.contains(&token) || guard.exempts(&piece(tokenizer, token)) {
        return Ok(token);
    }
    let replacement = driver.resample(&banned)?.unwrap_or(token);
    if let Some(ban) = calls {
        if replacement != token && ban.rejects(guard, replacement, &piece(tokenizer, replacement)) {
            return Ok(token);
        }
    }
    Ok(replacement)
}

fn guard_single(guard: &SpanGuard, generated: usize) -> bool {
    if !guard.tool_calls {
        return false;
    }
    let lower = guard.text.to_lowercase();
    let in_call = match lower.rfind("<tool_call") {
        Some(opened) => !lower[opened..].contains(TOOL_CLOSE),
        None => false,
    };
    if in_call || lower.trim_end().ends_with(TOOL_CLOSE) {
        return true;
    }
    generated < CALL_WINDOW && !lower.contains("<tool_call")
}

fn calls_single(guard: &SpanGuard) -> bool {
    if guard.text.trim().is_empty() {
        return true;
    }
    let lower = guard.text.to_lowercase();
    match lower.rfind('<') {
        None => false,
        Some(index) => {
            let tail: String = lower[index..].chars().take("<tool_call".len()).collect();
            "<tool_call".starts_with(tail.as_str())
        }
    }
}

pub fn stream_text(
    model: &Model,
    tokenizer: &Tokenizer,
    options: &StreamOptions,
    rng: Rng,
    seed: Option<u64>,
    speculate: bool,
    cache: &std::sync::Mutex<Option<ivonar_cuda::CudaSession>>,
    prompt_cache: &std::sync::Mutex<Option<PromptCache>>,
    on_piece: &mut dyn FnMut(&str) -> bool,
) -> Result<usize> {
    if options.max_new_tokens == 0 {
        bail!("max_new_tokens must be positive");
    }
    let endoftext = tokenizer.special_id("<|endoftext|>").unwrap_or(1);
    let mut token_ids = tokenizer.encode(options.prompt)?;
    if token_ids.is_empty() {
        token_ids.push(endoftext);
    }
    let max_context = model.config().seq_len;
    if token_ids.len() > max_context {
        token_ids = token_ids[token_ids.len() - max_context..].to_vec();
    }
    let mut stop_ids: HashSet<u32> = options.stop_ids.iter().copied().collect();
    stop_ids.insert(endoftext);
    let stop_list: Vec<u32> = stop_ids.iter().copied().collect();
    let penalized = if options.penalized_text.is_empty() { Vec::new() } else { tokenizer.encode(options.penalized_text)? };
    let mut driver = match model {
        Model::Cuda(cuda) => {
            let cached = cache.lock().unwrap_or_else(|p| p.into_inner()).take();
            let mut session = match cached {
                Some(mut session) => {
                    session.reset()?;
                    session
                }
                None => cuda.session()?,
            };
            if let Some(seed) = seed {
                session.seed(seed);
            }
            cuda.forward(&mut session, &token_ids, false)?;
            cuda.configure_sampling(&mut session, options.temperature, options.top_k, options.repetition_penalty, &penalized)?;
            Driver::Device { model: cuda, session, speculate }
        }
        other => {
            let cached = prompt_cache.lock().unwrap_or_else(|p| p.into_inner()).take();
            let reuse = cached.filter(|c| token_ids.len() >= c.ids.len() && token_ids[..c.ids.len()] == c.ids[..]);
            let (session, last_logits) = match reuse.and_then(|c| c.session.try_clone().map(|s| (s, c))) {
                Some((mut session, cache)) if token_ids.len() > cache.ids.len() => {
                    let step = other.forward(&mut session, &token_ids[cache.ids.len()..], false)?;
                    (session, step.logits.into_iter().last().unwrap_or_default())
                }
                Some((session, cache)) => (session, cache.logits),
                None => {
                    let mut session = other.session()?;
                    let prefill = other.forward(&mut session, &token_ids, false)?;
                    (session, prefill.logits.into_iter().last().unwrap_or_default())
                }
            };
            if let Some(snapshot) = session.try_clone() {
                *prompt_cache.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some(PromptCache { ids: token_ids.clone(), session: snapshot, logits: last_logits.clone() });
            }
            let sampler = Sampler::new(
                other.config().vocab_size,
                options.temperature,
                options.top_k,
                options.repetition_penalty,
                &penalized,
                rng,
            );
            Driver::Host { model: other, session, sampler, logits: last_logits }
        }
    };
    let outcome = drive(&mut driver, tokenizer, options, &token_ids, max_context, endoftext, &stop_ids, &stop_list, on_piece);
    if let Driver::Device { session, .. } = driver {
        if outcome.is_ok() {
            *cache.lock().unwrap_or_else(|p| p.into_inner()) = Some(session);
        }
    }
    outcome
}

#[allow(clippy::too_many_arguments)]
fn drive(
    driver: &mut Driver,
    tokenizer: &Tokenizer,
    options: &StreamOptions,
    token_ids: &[u32],
    max_context: usize,
    endoftext: u32,
    stop_ids: &HashSet<u32>,
    stop_list: &[u32],
    on_piece: &mut dyn FnMut(&str) -> bool,
) -> Result<usize> {
    let mut blocker = NgramBlocker::new(options.no_repeat_ngram_size);
    let mut guard = SpanGuard::new(options.answer_prefix, options.tool_calls);
    let penalty_active = options.repetition_penalty != 1.0;
    let mut plain = false;
    if penalty_active && guard.inside() {
        driver.plain(true, options.repetition_penalty)?;
        plain = true;
    }
    let calls = if options.forbid_tool_calls { Some(CallBan::new(stop_ids)) } else { None };
    let first = driver.sample()?.unwrap_or(endoftext);
    let mut pending: VecDeque<u32> = VecDeque::from([checked(driver, tokenizer, &guard, &blocker, calls.as_ref(), first)?]);
    let mut generated: Vec<u32> = Vec::new();
    let mut prefix_offset = 0usize;
    let mut read_offset = 0usize;
    let mut context_tokens = token_ids.len();
    for token_index in 0..options.max_new_tokens {
        let Some(next) = pending.pop_front() else { break };
        if context_tokens >= max_context || stop_ids.contains(&next) {
            break;
        }
        generated.push(next);
        blocker.add(next);
        context_tokens += 1;
        let shown = tokenizer.decode(&generated[prefix_offset..read_offset])?;
        let text = tokenizer.decode(&generated[prefix_offset..])?;
        let shown_chars = shown.chars().count();
        if text.chars().count() > shown_chars && !text.ends_with('\u{FFFD}') {
            let piece: String = text.chars().skip(shown_chars).collect();
            guard.feed(&piece);
            if !on_piece(&piece) {
                return Ok(generated.len());
            }
            prefix_offset = read_offset;
            read_offset = generated.len();
        }
        let remaining = (options.max_new_tokens - token_index - 1).min(max_context.saturating_sub(context_tokens));
        if remaining == 0 {
            break;
        }
        if pending.is_empty() {
            let inside = guard.inside();
            if penalty_active && inside != plain {
                driver.plain(inside, options.repetition_penalty)?;
                plain = inside;
            }
            let single = blocker.active()
                || (penalty_active && guard_single(&guard, generated.len()))
                || (calls.is_some() && calls_single(&guard));
            if single {
                let sampled = driver.advance(next)?.unwrap_or(endoftext);
                pending.push_back(checked(driver, tokenizer, &guard, &blocker, calls.as_ref(), sampled)?);
            } else {
                pending.extend(driver.advance_many(next, BURST.min(remaining), stop_list)?);
            }
        }
    }
    let shown = tokenizer.decode(&generated[prefix_offset..read_offset])?;
    let text = tokenizer.decode(&generated[prefix_offset..])?;
    if text.starts_with(&shown) && text.len() > shown.len() {
        on_piece(&text[shown.len()..]);
    }
    Ok(generated.len())
}
