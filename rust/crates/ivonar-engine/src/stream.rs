use crate::backend::{Model, Session};
use crate::generate::{CallBan, NgramBlocker, Rng, Sampler, SpanGuard, MAX_REDRAWS, TOOL_CLOSE};
use anyhow::{bail, Result};
use ivonar_cuda::{CudaModel, CudaSession, Snapshot};
use ivonar_model::tokenizer::Tokenizer;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub const BURST: usize = 16;
pub static DRAFT_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DRAFT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub const DRAFT_BACKLOG: usize = 256;
pub const READING_MIN: usize = 512;
pub const READING_PAUSE: Duration = Duration::from_millis(500);
pub const BASE_MIN: usize = 16;
pub const GPU_SLICE: usize = 256;
pub const GPU_TILE: usize = 64;
pub const GPU_MARKS: usize = 4;

#[derive(Clone, Copy)]
pub enum StreamEvent<'a> {
    Reading { done: usize, total: usize },
    Text(&'a str),
}

#[derive(Clone, Default)]
pub struct DraftSync {
    pub hidden: Vec<f32>,
    pub tokens: Vec<u32>,
    pub last: Vec<f32>,
}

impl DraftSync {
    pub fn absorb(&mut self, tokens: &[u32], hidden: &[f32], width: usize) {
        let count = tokens.len();
        if count == 0 || hidden.len() < count * width {
            return;
        }
        if !self.last.is_empty() {
            self.hidden.extend_from_slice(&self.last);
            self.tokens.push(tokens[0]);
        }
        self.hidden.extend_from_slice(&hidden[..(count - 1) * width]);
        self.tokens.extend_from_slice(&tokens[1..]);
        self.last.clear();
        self.last.extend_from_slice(&hidden[(count - 1) * width..count * width]);
    }

    fn queue(&mut self, token: u32) {
        self.hidden.extend_from_slice(&self.last);
        self.tokens.push(token);
    }

    fn flush(&mut self, model: &Model, session: &mut Session) -> Result<Option<Vec<f32>>> {
        if self.tokens.is_empty() {
            return Ok(None);
        }
        let logits = model.draft(session, &self.hidden, &self.tokens)?;
        self.hidden.clear();
        self.tokens.clear();
        Ok(Some(logits))
    }

    fn matches(&self, session: &Session) -> bool {
        match (session.position(), session.draft_position()) {
            (Some(position), Some(seen)) => !self.last.is_empty() && seen + self.tokens.len() + 1 == position,
            _ => false,
        }
    }
}

struct GpuMark {
    ids: Vec<u32>,
    snapshot: Snapshot,
}

pub struct GpuCache {
    session: CudaSession,
    marks: Vec<GpuMark>,
}

impl GpuCache {
    pub fn forget(&mut self) {
        self.marks.clear();
    }

    fn new(model: &CudaModel) -> Result<Self> {
        Ok(Self { session: model.session()?, marks: Vec::new() })
    }

    fn mark(&mut self, ids: &[u32]) {
        if ids.is_empty() || self.marks.last().is_some_and(|mark| mark.ids.len() == ids.len()) {
            return;
        }
        if let Ok(snapshot) = self.session.snapshot() {
            if self.marks.len() == GPU_MARKS {
                self.marks.remove(1);
            }
            self.marks.push(GpuMark { ids: ids.to_vec(), snapshot });
        }
    }

    fn rewind(&mut self, tokens: &[u32]) -> Result<usize> {
        self.marks.retain(|mark| tokens.starts_with(&mark.ids));
        match self.marks.last() {
            Some(mark) => {
                self.session.restore(&mark.snapshot)?;
                Ok(mark.ids.len())
            }
            None => {
                self.session.reset()?;
                Ok(0)
            }
        }
    }

    fn read(&mut self, model: &CudaModel, tokens: &[u32], base_len: usize, on_event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<bool> {
        let start = self.rewind(tokens)?;
        let total = tokens.len() - start;
        let aligned = base_len + (tokens.len() - 1 - base_len) / GPU_TILE * GPU_TILE;
        let mut due = (total >= READING_MIN).then(Instant::now);
        let mut done = start;
        while done < tokens.len() {
            if due.is_some_and(|due| Instant::now() >= due) {
                due = Some(Instant::now() + READING_PAUSE);
                if !on_event(StreamEvent::Reading { done: done - start, total }) {
                    self.mark(&tokens[..done]);
                    return Ok(false);
                }
            }
            let stop = [base_len, aligned].into_iter().find(|stop| done < *stop).unwrap_or(tokens.len());
            let end = (done + GPU_SLICE).min(stop);
            model.read(&mut self.session, &tokens[done..end], tokens.get(end).copied())?;
            done = end;
            if done == base_len || done == aligned {
                self.mark(&tokens[..done]);
            }
        }
        Ok(true)
    }
}

pub struct PromptCache {
    pub ids: Vec<u32>,
    pub session: Session,
    pub logits: Vec<f32>,
    pub draft: Option<DraftSync>,
    pub answer: Option<Box<PromptCache>>,
}

struct Ahead {
    token: u32,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    position: usize,
}

struct Lookahead {
    sync: DraftSync,
    ahead: Option<Ahead>,
    width: usize,
}

struct Host<'a> {
    model: &'a Model,
    session: Session,
    sampler: Sampler,
    logits: Vec<f32>,
    lookahead: Option<Lookahead>,
    fed: Vec<u32>,
}

fn prefill(
    model: &Model,
    session: &mut Session,
    tokens: &[u32],
    mut sync: Option<&mut DraftSync>,
    width: usize,
    logits: &mut Vec<f32>,
    around: (usize, usize),
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<usize> {
    let total = around.0 + tokens.len() + around.1;
    let mut due = (total >= READING_MIN).then(Instant::now);
    let mut done = 0;
    for slice in tokens.chunks(ivonar_cpu::PREFILL_SLICE) {
        if due.is_some_and(|due| Instant::now() >= due) {
            due = Some(Instant::now() + READING_PAUSE);
            if !on_event(StreamEvent::Reading { done: around.0 + done, total }) {
                break;
            }
        }
        let step = model.forward(session, slice, false)?;
        if let Some(sync) = sync.as_mut() {
            sync.absorb(slice, &step.hidden, width);
            sync.flush(model, session)?;
        }
        *logits = step.logits.into_iter().last().unwrap_or_default();
        done += slice.len();
    }
    Ok(done)
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

impl Host<'_> {
    fn step(&mut self, token: u32, pair: bool) -> Result<()> {
        self.fed.push(token);
        let Some(state) = self.lookahead.as_mut() else {
            let step = self.model.forward(&mut self.session, &[token], false)?;
            self.logits = step.logits.into_iter().last().unwrap_or_default();
            return Ok(());
        };
        if let Some(ahead) = state.ahead.take() {
            if ahead.token == token {
                self.session.keep_second();
                state.sync.queue(token);
                state.sync.last = ahead.hidden;
                self.logits = ahead.logits;
                DRAFT_HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            self.model.undo_second(&mut self.session, ahead.position)?;
        }
        state.sync.queue(token);
        if pair {
            if let Some(draft_logits) = state.sync.flush(self.model, &mut self.session)? {
                let proposal = argmax(&draft_logits);
                let position = self.session.position().unwrap_or(0) + 1;
                let step = self.model.forward_pair(&mut self.session, token, proposal)?;
                let width = state.width;
                let mut rows = step.logits.into_iter();
                self.logits = rows.next().unwrap_or_default();
                let second = rows.next().unwrap_or_default();
                state.sync.last.clear();
                state.sync.last.extend_from_slice(&step.hidden[..width]);
                state.ahead = Some(Ahead { token: proposal, logits: second, hidden: step.hidden[width..2 * width].to_vec(), position });
                DRAFT_STEPS.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }
        if state.sync.tokens.len() >= DRAFT_BACKLOG {
            state.sync.flush(self.model, &mut self.session)?;
        }
        let step = self.model.forward(&mut self.session, &[token], false)?;
        self.logits = step.logits.into_iter().last().unwrap_or_default();
        state.sync.last = step.hidden;
        Ok(())
    }

    fn settle(mut self, prompt: &[u32]) -> Result<PromptCache> {
        let draft = match self.lookahead.take() {
            Some(mut state) => {
                if let Some(ahead) = state.ahead.take() {
                    self.model.undo_second(&mut self.session, ahead.position)?;
                }
                Some(state.sync)
            }
            None => None,
        };
        let mut ids = prompt.to_vec();
        ids.extend_from_slice(&self.fed);
        Ok(PromptCache { ids, session: self.session, logits: self.logits, draft, answer: None })
    }
}

fn continues(cache: &PromptCache, tokens: &[u32], drafting: bool) -> bool {
    tokens.len() >= cache.ids.len()
        && tokens[..cache.ids.len()] == cache.ids[..]
        && (!drafting || cache.draft.as_ref().is_some_and(|sync| sync.matches(&cache.session)))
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
    Host(Host<'a>),
    Device { model: &'a CudaModel, held: GpuCache, speculate: bool },
}

impl Driver<'_> {
    fn sample(&mut self) -> Result<Option<u32>> {
        match self {
            Driver::Host(host) => Ok(host.sampler.draw(&host.logits, &HashSet::new())),
            Driver::Device { model, held, .. } => Ok(Some(model.sample(&mut held.session)?)),
        }
    }

    fn resample(&mut self, banned: &HashSet<u32>) -> Result<Option<u32>> {
        match self {
            Driver::Host(host) => Ok(host.sampler.draw(&host.logits, banned)),
            Driver::Device { model, held, .. } => {
                let list: Vec<u32> = banned.iter().copied().collect();
                model.resample_without(&mut held.session, &list)
            }
        }
    }

    fn plain(&mut self, plain: bool, penalty: f32) -> Result<()> {
        match self {
            Driver::Host(host) => {
                host.sampler.plain(plain);
                Ok(())
            }
            Driver::Device { model, held, .. } => model.set_penalty(&mut held.session, if plain { 1.0 } else { penalty }),
        }
    }

    fn advance(&mut self, token: u32) -> Result<Option<u32>> {
        match self {
            Driver::Host(host) => {
                host.step(token, false)?;
                Ok(host.sampler.draw(&host.logits, &HashSet::new()))
            }
            Driver::Device { model, held, .. } => Ok(Some(model.advance(&mut held.session, token)?)),
        }
    }

    fn advance_many(&mut self, token: u32, count: usize, stops: &[u32]) -> Result<Vec<u32>> {
        match self {
            Driver::Device { model, held, speculate } => {
                if *speculate {
                    model.advance_many(&mut held.session, count, stops)
                } else {
                    model.advance_many_single(&mut held.session, count, stops)
                }
            }
            Driver::Host(host) => {
                host.step(token, count >= 2)?;
                Ok(host.sampler.draw(&host.logits, &HashSet::new()).into_iter().collect())
            }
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

#[allow(clippy::too_many_arguments)]
pub fn stream_text(
    model: &Model,
    tokenizer: &Tokenizer,
    options: &StreamOptions,
    rng: Rng,
    seed: Option<u64>,
    speculate: bool,
    cache: &std::sync::Mutex<Option<GpuCache>>,
    prompt_cache: &std::sync::Mutex<Option<PromptCache>>,
    base: Option<(&std::sync::Mutex<Option<PromptCache>>, usize)>,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<usize> {
    stream_tokens(model, tokenizer, options, rng, seed, speculate, cache, prompt_cache, base, on_event, None)
}

#[allow(clippy::too_many_arguments)]
pub fn stream_tokens(
    model: &Model,
    tokenizer: &Tokenizer,
    options: &StreamOptions,
    rng: Rng,
    seed: Option<u64>,
    speculate: bool,
    cache: &std::sync::Mutex<Option<GpuCache>>,
    prompt_cache: &std::sync::Mutex<Option<PromptCache>>,
    base: Option<(&std::sync::Mutex<Option<PromptCache>>, usize)>,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    trace: Option<&mut Vec<u32>>,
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
            let mut held = match cached {
                Some(held) => held,
                None => GpuCache::new(cuda)?,
            };
            if let Some(seed) = seed {
                held.session.seed(seed);
            }
            let base_len = base.map(|(_, len)| len).filter(|len| *len >= BASE_MIN && *len < token_ids.len()).unwrap_or(0);
            if !held.read(cuda, &token_ids, base_len, on_event)? {
                *cache.lock().unwrap_or_else(|p| p.into_inner()) = Some(held);
                return Ok(0);
            }
            cuda.configure_sampling(&mut held.session, options.temperature, options.top_k, options.repetition_penalty, &penalized)?;
            Driver::Device { model: cuda, held, speculate }
        }
        other => {
            let drafting = speculate && other.host_draft() && options.no_repeat_ngram_size == 0;
            let width = other.config().hidden_dim;
            let cached = prompt_cache.lock().unwrap_or_else(|p| p.into_inner()).take();
            let reuse = cached.and_then(|mut c| match c.answer.take() {
                Some(answer) if continues(&answer, &token_ids, drafting) => Some(*answer),
                _ => Some(c).filter(|c| continues(c, &token_ids, drafting)),
            });
            let mut fresh = 0;
            let (mut session, mut last_logits, mut sync, start) = match reuse {
                Some(cache) => {
                    let PromptCache { ids, session, logits, draft, .. } = cache;
                    (session, logits, draft.filter(|_| drafting), ids.len())
                }
                None => {
                    let mut start: Option<(Session, Vec<f32>, Option<DraftSync>, usize)> = None;
                    if let Some((slot, base_len)) = base.filter(|(_, len)| *len >= BASE_MIN && *len < token_ids.len()) {
                        let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
                        let usable = guard.as_ref().is_some_and(|c| {
                            c.ids.as_slice() == &token_ids[..base_len]
                                && (!drafting || c.draft.as_ref().is_some_and(|sync| sync.matches(&c.session)))
                        });
                        if !usable {
                            let mut session = other.session()?;
                            let mut sync = drafting.then(DraftSync::default);
                            let mut logits = Vec::new();
                            let rest = token_ids.len() - base_len;
                            if prefill(other, &mut session, &token_ids[..base_len], sync.as_mut(), width, &mut logits, (0, rest), on_event)? < base_len {
                                return Ok(0);
                            }
                            fresh = base_len;
                            *guard = Some(PromptCache { ids: token_ids[..base_len].to_vec(), session, logits, draft: sync, answer: None });
                        }
                        if let Some(cache) = guard.as_ref() {
                            if let Some(session) = cache.session.try_clone() {
                                start = Some((session, cache.logits.clone(), cache.draft.clone().filter(|_| drafting), base_len));
                            }
                        }
                    }
                    match start {
                        Some(start) => start,
                        None => (other.session()?, Vec::new(), drafting.then(DraftSync::default), 0),
                    }
                }
            };
            let read = start + prefill(other, &mut session, &token_ids[start..], sync.as_mut(), width, &mut last_logits, (fresh, 0), on_event)?;
            if read < token_ids.len() {
                *prompt_cache.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some(PromptCache { ids: token_ids[..read].to_vec(), session, logits: last_logits, draft: sync, answer: None });
                return Ok(0);
            }
            if let Some(snapshot) = session.try_clone() {
                *prompt_cache.lock().unwrap_or_else(|p| p.into_inner()) =
                    Some(PromptCache { ids: token_ids.clone(), session: snapshot, logits: last_logits.clone(), draft: sync.clone(), answer: None });
            }
            let sampler = Sampler::new(
                other.config().vocab_size,
                options.temperature,
                options.top_k,
                options.repetition_penalty,
                &penalized,
                rng,
            );
            let lookahead = sync.filter(|sync| sync.matches(&session)).map(|sync| Lookahead { sync, ahead: None, width });
            Driver::Host(Host { model: other, session, sampler, logits: last_logits, lookahead, fed: Vec::new() })
        }
    };
    let outcome = drive(&mut driver, tokenizer, options, &token_ids, max_context, endoftext, &stop_ids, &stop_list, on_event, trace);
    match driver {
        Driver::Device { held, .. } => {
            if outcome.is_ok() {
                *cache.lock().unwrap_or_else(|p| p.into_inner()) = Some(held);
            }
        }
        Driver::Host(host) => {
            if outcome.is_ok() && !host.fed.is_empty() {
                let answer = host.settle(&token_ids)?;
                if let Some(slot) = prompt_cache.lock().unwrap_or_else(|p| p.into_inner()).as_mut().filter(|slot| slot.ids == token_ids) {
                    slot.answer = Some(Box::new(answer));
                }
            }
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
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    mut trace: Option<&mut Vec<u32>>,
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
        if let Some(trace) = trace.as_mut() {
            trace.push(next);
        }
        blocker.add(next);
        context_tokens += 1;
        let shown = tokenizer.decode(&generated[prefix_offset..read_offset])?;
        let text = tokenizer.decode(&generated[prefix_offset..])?;
        let shown_chars = shown.chars().count();
        if text.chars().count() > shown_chars && !text.ends_with('\u{FFFD}') {
            let piece: String = text.chars().skip(shown_chars).collect();
            guard.feed(&piece);
            if !on_event(StreamEvent::Text(&piece)) {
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
        on_event(StreamEvent::Text(&text[shown.len()..]));
    }
    Ok(generated.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ivonar_model::config::{Config, LayerKind, RopeScaling};
    use ivonar_model::weights::{Block, Draft, Ffn, Mamba, Mixer, Mla, Ternary, Weights, GROUP};

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn floats(&mut self, count: usize, low: f32, high: f32) -> Vec<f32> {
            (0..count).map(|_| low + (high - low) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)).collect()
        }

        fn ternary(&mut self, in_features: usize, out_features: usize) -> Ternary {
            let row_bytes = in_features.div_ceil(4);
            let groups = in_features.div_ceil(GROUP);
            let mut packed = vec![0u8; out_features * row_bytes];
            for row in 0..out_features {
                for column in 0..in_features {
                    packed[row * row_bytes + (column >> 2)] |= ((self.next() % 3) as u8) << ((column & 3) * 2);
                }
            }
            let scales = self.floats(out_features * groups, 0.02, 0.08);
            Ternary { in_features, out_features, row_bytes, groups, packed, scales, bias: Some(self.floats(out_features, -0.1, 0.1)) }
        }

        fn block(&mut self, config: &Config, kind: LayerKind) -> Block {
            let hidden = config.hidden_dim;
            let mixer = match kind {
                LayerKind::Mamba => Mixer::Mamba(Mamba {
                    in_proj: self.ternary(hidden, 2 * hidden),
                    bc_dt_proj: self.ternary(hidden, config.num_heads * 3 * config.state_dim),
                    out_proj: self.ternary(hidden, hidden),
                    decay: self.floats(config.num_heads * config.state_dim, -2.0, -0.1),
                    theta: self.floats(config.num_heads * config.state_dim, -3.0, 3.0),
                    skip: self.floats(hidden, -1.0, 1.0),
                    conv_taps: self.floats(hidden * 4, -0.5, 0.5),
                    conv_bias: self.floats(hidden, -0.1, 0.1),
                    conv_width: 4,
                }),
                LayerKind::Mla => Mixer::Mla(Mla {
                    q_proj: self.ternary(hidden, hidden),
                    kv_down_proj: self.ternary(hidden, config.latent_dim),
                    k_nope_up_proj: self.ternary(config.latent_dim, config.num_heads * config.nope_dim()),
                    k_rope_proj: self.ternary(hidden, config.rope_keys * config.rope_dim()),
                    v_up_proj: self.ternary(config.latent_dim, hidden),
                    out_proj: self.ternary(hidden, hidden),
                }),
            };
            Block {
                mixer_norm: self.floats(hidden, 0.5, 1.5),
                mixer,
                ffn_norm: self.floats(hidden, 0.5, 1.5),
                ffn: Ffn { gate_proj: self.ternary(hidden, config.dense_dim), up_proj: self.ternary(hidden, config.dense_dim), down_proj: self.ternary(config.dense_dim, hidden) },
            }
        }
    }

    fn model() -> Model {
        let layer_types = vec![LayerKind::Mamba, LayerKind::Mla, LayerKind::Mamba];
        let config = Config {
            name: "synthetic".into(),
            vocab_size: 64,
            seq_len: 1024,
            hidden_dim: 64,
            num_layers: layer_types.len(),
            num_heads: 4,
            state_dim: 4,
            layer_types: layer_types.clone(),
            dense_dim: 160,
            latent_dim: 24,
            base_context: 1024,
            final_context: 1024,
            rope_base: 10000.0,
            rope_scaling: RopeScaling::None,
            architecture_version: 2,
            rope_keys: 2,
            draft_depth: 1,
        };
        let mut random = Random(99);
        let token_io = random.ternary(64, 64);
        let blocks = layer_types.iter().map(|kind| random.block(&config, *kind)).collect();
        let final_norm = random.floats(64, 0.5, 1.5);
        let draft = Draft {
            hidden_norm: random.floats(64, 0.5, 1.5),
            embedding_norm: random.floats(64, 0.5, 1.5),
            combine: random.ternary(128, 64),
            block: random.block(&config, LayerKind::Mla),
            final_norm: random.floats(64, 0.5, 1.5),
        };
        Model::Cpu(ivonar_cpu::CpuModel::new(Weights { config, token_io, blocks, final_norm, draft: Some(draft) }))
    }

    fn read(model: &Model, session: &mut Session, tokens: &[u32], sync: Option<&mut DraftSync>) -> Vec<f32> {
        let mut logits = Vec::new();
        assert_eq!(prefill(model, session, tokens, sync, 64, &mut logits, (0, 0), &mut |_| true).unwrap(), tokens.len());
        logits
    }

    fn host<'a>(model: &'a Model, prompt: &[u32], drafting: bool) -> Host<'a> {
        let mut session = model.session().unwrap();
        let mut sync = drafting.then(DraftSync::default);
        let logits = read(model, &mut session, prompt, sync.as_mut());
        let sampler = Sampler::new(64, 1.0, 1, 1.0, &[], Rng::seeded(1));
        let lookahead = sync.filter(|sync| sync.matches(&session)).map(|sync| Lookahead { sync, ahead: None, width: 64 });
        Host { model, session, sampler, logits, lookahead, fed: Vec::new() }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn absorb_queues_every_position_but_the_last() {
        let mut sync = DraftSync::default();
        sync.absorb(&[5, 6, 7], &[1.0, 1.5, 2.0, 2.5, 3.0, 3.5], 2);
        assert_eq!(sync.tokens, vec![6, 7]);
        assert_eq!(sync.hidden, vec![1.0, 1.5, 2.0, 2.5]);
        assert_eq!(sync.last, vec![3.0, 3.5]);
        sync.absorb(&[8], &[4.0, 4.5], 2);
        assert_eq!(sync.tokens, vec![6, 7, 8]);
        assert_eq!(sync.hidden, vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);
        assert_eq!(sync.last, vec![4.0, 4.5]);
    }

    #[test]
    fn lookahead_steps_match_plain_steps_in_any_interleaving() {
        let model = model();
        let prompt: Vec<u32> = (0..41u32).map(|i| (i * 13 + 5) % 64).collect();
        let mut plain = host(&model, &prompt, false);
        let mut ahead = host(&model, &prompt, true);
        assert!(plain.lookahead.is_none());
        assert!(ahead.lookahead.is_some());
        assert_eq!(bits(&plain.logits), bits(&ahead.logits));
        let mut random = Random(7);
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut singles = 0usize;
        for index in 0..700usize {
            let pending = ahead.lookahead.as_ref().and_then(|state| state.ahead.as_ref().map(|ahead| ahead.token));
            let roll = random.next() % 4;
            let token = match pending {
                Some(token) if roll < 2 => token,
                _ => (random.next() % 64) as u32,
            };
            match pending {
                Some(expected) if expected == token => hits += 1,
                Some(_) => misses += 1,
                None => {}
            }
            let pair = !(250..540).contains(&index) && roll != 3;
            if !pair {
                singles += 1;
            }
            plain.step(token, false).unwrap();
            ahead.step(token, pair).unwrap();
            assert_eq!(bits(&plain.logits), bits(&ahead.logits), "step {index}");
            let state = ahead.lookahead.as_ref().unwrap();
            assert!(state.sync.tokens.len() <= DRAFT_BACKLOG);
            if state.ahead.is_none() {
                assert!(state.sync.matches(&ahead.session));
                assert_eq!(ahead.session.position(), plain.session.position());
            }
        }
        assert!(hits > 20 && misses > 20 && singles > 290);
    }

    #[test]
    fn cached_prefix_keeps_the_draft_head_in_sync() {
        let model = model();
        let prompt: Vec<u32> = (0..50u32).map(|i| (i * 7 + 3) % 64).collect();
        let mut whole = host(&model, &prompt, true);
        let mut session = model.session().unwrap();
        let mut sync = Some(DraftSync::default());
        read(&model, &mut session, &prompt[..20], sync.as_mut());
        let cached = PromptCache { ids: prompt[..20].to_vec(), session, logits: Vec::new(), draft: sync, answer: None };
        let PromptCache { mut session, draft, .. } = cached;
        let mut sync = draft;
        assert!(sync.as_ref().unwrap().matches(&session));
        let logits = read(&model, &mut session, &prompt[20..], sync.as_mut());
        assert_eq!(bits(&logits), bits(&whole.logits));
        let sampler = Sampler::new(64, 1.0, 1, 1.0, &[], Rng::seeded(1));
        let mut resumed = Host { model: &model, session, sampler, logits, lookahead: sync.map(|sync| Lookahead { sync, ahead: None, width: 64 }), fed: Vec::new() };
        for token in [4u32, 9, 33, 2, 60, 18] {
            whole.step(token, true).unwrap();
            resumed.step(token, true).unwrap();
            assert_eq!(bits(&whole.logits), bits(&resumed.logits));
            let a = whole.lookahead.as_ref().unwrap().ahead.as_ref().map(|ahead| (ahead.token, bits(&ahead.logits)));
            let b = resumed.lookahead.as_ref().unwrap().ahead.as_ref().map(|ahead| (ahead.token, bits(&ahead.logits)));
            assert!(a == b);
        }
    }

    #[test]
    fn settled_answer_continues_like_a_fresh_prefill() {
        let model = model();
        let prompt: Vec<u32> = (0..37u32).map(|i| (i * 11 + 2) % 64).collect();
        let answer: Vec<u32> = (0..45u32).map(|i| (i * 5 + 9) % 64).collect();
        let follow: Vec<u32> = (0..40u32).map(|i| (i * 3 + 1) % 64).collect();
        for (drafting, cut) in [(true, 45usize), (true, 44), (true, 1), (false, 45)] {
            let mut live = host(&model, &prompt, drafting);
            for token in &answer[..cut] {
                live.step(*token, true).unwrap();
            }
            let cache = live.settle(&prompt).unwrap();
            let mut all = prompt.clone();
            all.extend_from_slice(&answer[..cut]);
            assert_eq!(cache.ids, all);
            all.extend_from_slice(&follow);
            assert!(continues(&cache, &all, drafting));
            assert!(!continues(&cache, &all[1..], drafting));
            assert!(drafting || !continues(&cache, &all, true));
            let PromptCache { mut session, draft, .. } = cache;
            let mut sync = draft;
            let logits = read(&model, &mut session, &follow, sync.as_mut());
            let mut whole = host(&model, &all, drafting);
            assert_eq!(bits(&logits), bits(&whole.logits));
            let sampler = Sampler::new(64, 1.0, 1, 1.0, &[], Rng::seeded(1));
            let mut resumed = Host { model: &model, session, sampler, logits, lookahead: sync.map(|sync| Lookahead { sync, ahead: None, width: 64 }), fed: Vec::new() };
            for token in [7u32, 21, 40, 3, 58] {
                whole.step(token, true).unwrap();
                resumed.step(token, true).unwrap();
                assert_eq!(bits(&whole.logits), bits(&resumed.logits));
            }
        }
    }

    fn tokenizer() -> Tokenizer {
        let vocab: serde_json::Map<String, serde_json::Value> = (0..64u32).map(|id| (format!("w{id}"), id.into())).collect();
        let payload = serde_json::json!({
            "backend": "hf_tokenizers_bpe",
            "next_id": 64,
            "special_tokens": {"<|endoftext|>": 64},
            "tokenizer_json": {
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {"type": "WhitespaceSplit"},
                "post_processor": null,
                "decoder": null,
                "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
            },
        });
        let path = std::env::temp_dir().join(format!("ivonar-stream-test-{}.json", std::process::id()));
        std::fs::write(&path, payload.to_string()).unwrap();
        let tokenizer = Tokenizer::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        tokenizer
    }

    #[test]
    fn reading_is_reported_at_intervals_for_long_prompts_alone() {
        let model = model();
        let prompt: Vec<u32> = (0..(READING_MIN + 40 + 2 * ivonar_cpu::PREFILL_SLICE) as u32).map(|i| (i * 13 + 5) % 64).collect();
        let mut seen: Vec<(usize, usize)> = Vec::new();
        let mut note = |event: StreamEvent| {
            if let StreamEvent::Reading { done, total } = event {
                seen.push((done, total));
                if seen.len() == 1 {
                    std::thread::sleep(READING_PAUSE);
                }
            }
            true
        };
        let mut logits = Vec::new();
        let mut session = model.session().unwrap();
        assert_eq!(prefill(&model, &mut session, &prompt[..READING_MIN - 1], None, 64, &mut logits, (0, 0), &mut note).unwrap(), READING_MIN - 1);
        let mut session = model.session().unwrap();
        assert_eq!(prefill(&model, &mut session, &prompt, None, 64, &mut logits, (0, 0), &mut note).unwrap(), prompt.len());
        assert_eq!(seen[..2], [(0, prompt.len()), (ivonar_cpu::PREFILL_SLICE, prompt.len())]);
        assert!(seen.iter().all(|(done, total)| done < total && *total == prompt.len()));
    }

    #[test]
    fn a_stopped_read_is_kept_and_the_answer_matches_an_unbroken_read() {
        let model = model();
        let tokenizer = tokenizer();
        let length = READING_MIN + 40 + 2 * ivonar_cpu::PREFILL_SLICE;
        let prompt: String = (0..length).map(|i| format!("w{} ", (i * 7 + 3) % 64)).collect();
        let options = StreamOptions {
            prompt: &prompt,
            max_new_tokens: 24,
            temperature: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            stop_ids: &[],
            penalized_text: "",
            no_repeat_ngram_size: 0,
            tool_calls: false,
            answer_prefix: "",
            forbid_tool_calls: false,
        };
        type Slot = std::sync::Mutex<Option<PromptCache>>;
        let gpu = std::sync::Mutex::new(None);
        let run = |cache: &Slot, base: Option<(&Slot, usize)>, allowed: Option<usize>| {
            let mut reports: Vec<(usize, usize)> = Vec::new();
            let mut answer: Vec<u32> = Vec::new();
            let mut on_event = |event: StreamEvent| {
                if let StreamEvent::Reading { done, total } = event {
                    reports.push((done, total));
                    if allowed.is_some_and(|allowed| reports.len() <= allowed) {
                        std::thread::sleep(READING_PAUSE);
                    }
                }
                allowed.is_none_or(|allowed| reports.len() <= allowed)
            };
            stream_tokens(&model, &tokenizer, &options, Rng::seeded(1), Some(1), true, &gpu, cache, base, &mut on_event, Some(&mut answer)).unwrap();
            (reports, answer)
        };
        let (reports, expected) = run(&Slot::new(None), None, None);
        assert_eq!(reports[0], (0, length));
        assert_eq!(expected.len(), 24);
        for (base_len, allowed) in [(0usize, 1usize), (40, 1), (40, 0), (0, 0)] {
            let cache = Slot::new(None);
            let slot = Slot::new(None);
            let base = (base_len > 0).then_some((&slot, base_len));
            let (reports, answer) = run(&cache, base, Some(allowed));
            assert_eq!(reports.len(), allowed + 1);
            assert_eq!(reports[0], (0, length));
            assert!(answer.is_empty());
            let kept = cache.lock().unwrap().as_ref().map(|kept| (kept.ids.len(), bits(&kept.logits)));
            let expected_kept = match (base_len, allowed) {
                (0, allowed) => Some(allowed * ivonar_cpu::PREFILL_SLICE),
                (_, 0) => None,
                (base_len, _) => (base_len <= ivonar_cpu::PREFILL_SLICE).then_some(base_len),
            };
            assert_eq!(kept.as_ref().map(|kept| kept.0), expected_kept);
            if let (Some(kept), Some(start)) = (kept.as_ref(), slot.lock().unwrap().as_ref()) {
                assert_eq!(kept.1, bits(&start.logits));
            }
            let (reports, answer) = run(&cache, base, None);
            assert_eq!(reports[0], (0, length - expected_kept.unwrap_or(0)));
            assert_eq!(answer, expected);
        }
    }
}
