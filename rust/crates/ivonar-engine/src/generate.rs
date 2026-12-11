use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_TOP_K: usize = 256;
pub const TOOL_OPEN: &str = "<tool_call>";
pub const TOOL_CLOSE: &str = "</tool_call>";
pub const CODE_FENCE: &str = "```";
const MARKERS: [&str; 3] = [TOOL_OPEN, TOOL_CLOSE, CODE_FENCE];
const OPEN_TAG: &str = "<tool_call";
const OPEN_TAG_COMMITTED: usize = 6;
pub const MAX_REDRAWS: usize = 64;
pub const CALL_GAP: usize = 64;

pub struct Rng(u64);

impl Rng {
    pub fn seeded(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn from_time() -> Self {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        Self::seeded(nanos ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub configured_penalty: f32,
    pub penalty: f32,
    pub seen: Vec<bool>,
    pub invalid: bool,
    rng: Rng,
}

impl Sampler {
    pub fn new(vocab: usize, temperature: f32, top_k: usize, penalty: f32, penalized: &[u32], rng: Rng) -> Self {
        let effective = if top_k > 0 && top_k <= MAX_TOP_K.min(vocab) { top_k } else { MAX_TOP_K.min(vocab) };
        let mut seen = vec![false; vocab];
        for token in penalized {
            if (*token as usize) < vocab {
                seen[*token as usize] = true;
            }
        }
        Self { temperature, top_k: effective, configured_penalty: penalty, penalty, seen, invalid: false, rng }
    }

    pub fn plain(&mut self, plain: bool) {
        self.penalty = if plain { 1.0 } else { self.configured_penalty };
    }

    fn score(&self, token: usize, logit: f32) -> f32 {
        let value = if logit.is_finite() { logit } else { -1.0 };
        let score = value / self.temperature;
        if self.seen[token] {
            if score > 0.0 { score * (1.0 / self.penalty) } else { score * self.penalty }
        } else {
            score
        }
    }

    pub fn draw(&mut self, logits: &[f32], banned: &HashSet<u32>) -> Option<u32> {
        if logits.iter().any(|v| !v.is_finite()) {
            self.invalid = true;
        }
        if self.top_k == 1 {
            let mut best: Option<(f32, u32)> = None;
            for (token, logit) in logits.iter().enumerate() {
                let token = token as u32;
                if banned.contains(&token) {
                    continue;
                }
                let score = self.score(token as usize, *logit);
                if best.map_or(true, |(value, _)| score > value) {
                    best = Some((score, token));
                }
            }
            let (value, token) = best?;
            if !value.is_finite() {
                return None;
            }
            self.seen[token as usize] = true;
            return Some(token);
        }
        let mut scored: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(token, logit)| {
                if banned.contains(&(token as u32)) {
                    (f32::NEG_INFINITY, token as u32)
                } else {
                    (self.score(token, *logit), token as u32)
                }
            })
            .collect();
        let count = self.top_k.min(scored.len());
        let order = |a: &(f32, u32), b: &(f32, u32)| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1));
        if count < scored.len() {
            scored.select_nth_unstable_by(count - 1, order);
            scored.truncate(count);
        }
        scored.sort_by(order);
        if !scored[0].0.is_finite() {
            return None;
        }
        let token = if count == 1 {
            scored[0].1
        } else {
            let peak = scored[0].0;
            let weights: Vec<f64> = scored.iter().map(|(s, _)| ((s - peak) as f64).exp()).collect();
            let total: f64 = weights.iter().sum();
            let mut target = self.rng.uniform() * total;
            let mut chosen = scored[scored.len() - 1].1;
            for ((_, token), weight) in scored.iter().zip(&weights) {
                if *weight == 0.0 {
                    continue;
                }
                if target < *weight {
                    chosen = *token;
                    break;
                }
                target -= weight;
            }
            chosen
        };
        self.seen[token as usize] = true;
        Some(token)
    }
}

pub struct NgramBlocker {
    size: usize,
    tokens: Vec<u32>,
    followers: HashMap<Vec<u32>, HashSet<u32>>,
}

impl NgramBlocker {
    pub fn new(size: usize) -> Self {
        Self { size, tokens: Vec::new(), followers: HashMap::new() }
    }

    pub fn active(&self) -> bool {
        self.size > 0
    }

    pub fn add(&mut self, token: u32) {
        if !self.active() {
            return;
        }
        self.tokens.push(token);
        if self.tokens.len() >= self.size {
            let gram = &self.tokens[self.tokens.len() - self.size..];
            self.followers.entry(gram[..gram.len() - 1].to_vec()).or_default().insert(gram[gram.len() - 1]);
        }
    }

    pub fn banned(&self) -> HashSet<u32> {
        if !self.active() || self.tokens.len() + 1 < self.size {
            return HashSet::new();
        }
        let key = if self.size > 1 { self.tokens[self.tokens.len() + 1 - self.size..].to_vec() } else { Vec::new() };
        self.followers.get(&key).cloned().unwrap_or_default()
    }
}

fn char_tail(text: &str, count: usize) -> &str {
    let total = text.chars().count();
    if total <= count {
        return text;
    }
    let skip = total - count;
    let index = text.char_indices().nth(skip).map(|(i, _)| i).unwrap_or(text.len());
    &text[index..]
}

pub struct SpanGuard {
    pub text: String,
    lower: String,
    pub tool_calls: bool,
}

impl SpanGuard {
    pub fn new(prefix: &str, tool_calls: bool) -> Self {
        let mut guard = Self { text: String::new(), lower: String::new(), tool_calls };
        guard.feed(prefix);
        guard
    }

    pub fn feed(&mut self, piece: &str) {
        self.text.push_str(piece);
        self.lower.push_str(&piece.to_lowercase());
    }

    fn in_call_text(lowered: &str) -> bool {
        match lowered.rfind("<tool_call") {
            Some(opened) => !lowered[opened..].contains(TOOL_CLOSE),
            None => false,
        }
    }

    fn in_code_text(text: &str) -> bool {
        text.matches(CODE_FENCE).count() % 2 == 1
    }

    pub fn inside(&self) -> bool {
        Self::in_call_text(&self.lower) || Self::in_code_text(&self.text)
    }

    pub fn exempts(&self, piece: &str) -> bool {
        if self.inside() {
            return true;
        }
        let text = format!("{}{}", self.text, piece);
        if Self::in_call_text(&format!("{}{}", self.lower, piece.to_lowercase())) || Self::in_code_text(&text) {
            return true;
        }
        let tail = char_tail(&text, 16);
        if MARKERS.iter().any(|marker| tail.contains(marker)) {
            return true;
        }
        let tail_chars = tail.chars().count();
        MARKERS.iter().any(|marker| {
            (1..=tail_chars.min(marker.chars().count())).any(|size| marker.starts_with(char_tail(tail, size)))
        })
    }
}

pub struct CallBan {
    stop_ids: HashSet<u32>,
}

fn opens(text: &str) -> bool {
    let lowered = text.to_lowercase();
    if lowered.trim().is_empty() {
        return false;
    }
    let start = lowered.trim_start();
    if start == lowered.trim() && start.chars().count() <= OPEN_TAG.len() && OPEN_TAG.starts_with(start) {
        return true;
    }
    let tail = lowered.rfind('<').map(|i| &lowered[i..]).unwrap_or("");
    if tail.chars().count() >= OPEN_TAG_COMMITTED {
        return tail.starts_with(OPEN_TAG) || OPEN_TAG.starts_with(tail);
    }
    false
}

impl CallBan {
    pub fn new(stop_ids: &HashSet<u32>) -> Self {
        Self { stop_ids: stop_ids.clone() }
    }

    pub fn rejects(&self, guard: &SpanGuard, token: u32, piece: &str) -> bool {
        if self.stop_ids.contains(&token) {
            return guard.text.trim().is_empty();
        }
        if opens(&guard.text) {
            return false;
        }
        opens(&format!("{}{}", guard.text, piece))
    }
}

pub fn partial_suffix(text: &str, token: &str) -> usize {
    let total = text.chars().count();
    let limit = total.min(token.chars().count().saturating_sub(1));
    for size in (1..=limit).rev() {
        if token.starts_with(char_tail(text, size)) {
            return size;
        }
    }
    0
}

fn split_chars(text: &str, keep_tail: usize) -> (String, String) {
    let total = text.chars().count();
    let head = total.saturating_sub(keep_tail);
    let index = text.char_indices().nth(head).map(|(i, _)| i).unwrap_or(text.len());
    (text[..index].to_string(), text[index..].to_string())
}

#[derive(Default)]
pub struct ToolCut {
    pending: String,
    closed: bool,
    pub hit: bool,
}

impl ToolCut {
    pub fn push(&mut self, delta: &str, out: &mut Vec<String>) -> bool {
        self.pending.push_str(delta);
        loop {
            if !self.closed {
                match self.pending.find(TOOL_CLOSE) {
                    None => {
                        let keep = partial_suffix(&self.pending, TOOL_CLOSE);
                        if self.pending.chars().count() > keep {
                            let (head, tail) = split_chars(&self.pending, keep);
                            out.push(head);
                            self.pending = tail;
                        }
                        return false;
                    }
                    Some(index) => {
                        let cut = index + TOOL_CLOSE.len();
                        out.push(self.pending[..cut].to_string());
                        self.pending = self.pending[cut..].to_string();
                        self.closed = true;
                        continue;
                    }
                }
            }
            let rest = self.pending.trim_start().to_lowercase();
            if rest.starts_with("<tool_call") {
                self.closed = false;
                continue;
            }
            if (rest.is_empty() && self.pending.chars().count() <= CALL_GAP) || (!rest.is_empty() && "<tool_call".starts_with(rest.as_str())) {
                return false;
            }
            self.hit = true;
            return true;
        }
    }

    pub fn finish(&mut self, out: &mut Vec<String>) {
        if self.closed {
            self.hit = true;
            return;
        }
        if !self.pending.is_empty() {
            out.push(std::mem::take(&mut self.pending));
        }
    }
}

pub struct StopCut {
    stops: Vec<String>,
    hold: usize,
    buffer: String,
    pub hit: Option<String>,
}

impl StopCut {
    pub fn new(stops: &[String]) -> Self {
        let hold = stops.iter().map(|s| s.chars().count()).max().unwrap_or(1).saturating_sub(1);
        Self { stops: stops.to_vec(), hold, buffer: String::new(), hit: None }
    }

    pub fn push(&mut self, delta: &str, out: &mut Vec<String>) -> bool {
        if self.stops.is_empty() {
            out.push(delta.to_string());
            return false;
        }
        self.buffer.push_str(delta);
        let found = self
            .stops
            .iter()
            .filter_map(|item| self.buffer.find(item.as_str()).map(|index| (index, item.clone())))
            .min_by_key(|(index, _)| *index);
        if let Some((cut, item)) = found {
            self.hit = Some(item);
            if cut > 0 {
                out.push(self.buffer[..cut].to_string());
            }
            return true;
        }
        if self.buffer.chars().count() > self.hold {
            if self.hold == 0 {
                out.push(std::mem::take(&mut self.buffer));
            } else {
                let (head, tail) = split_chars(&self.buffer, self.hold);
                out.push(head);
                self.buffer = tail;
            }
        }
        false
    }

    pub fn finish(&mut self, out: &mut Vec<String>) {
        if !self.buffer.is_empty() {
            out.push(std::mem::take(&mut self.buffer));
        }
    }
}

pub const REPLAY_MIN: usize = 32;
pub const REPLAY_HOLD: usize = 96;

pub struct ReplayGuard {
    earlier: Vec<String>,
    held: String,
    open: bool,
}

impl ReplayGuard {
    pub fn new(earlier: &[&str]) -> Self {
        let earlier: Vec<String> = earlier
            .iter()
            .map(|text| text.trim())
            .filter(|text| text.chars().count() >= REPLAY_MIN && !text.to_lowercase().starts_with(OPEN_TAG))
            .map(|text| text.to_string())
            .collect();
        Self { open: !earlier.is_empty(), earlier, held: String::new() }
    }

    pub fn push(&mut self, piece: &str, out: &mut Vec<String>) -> bool {
        if !self.open {
            out.push(piece.to_string());
            return false;
        }
        self.held.push_str(piece);
        let text = self.held.trim_start();
        let size = text.chars().count();
        if self.earlier.iter().any(|old| text.starts_with(old.as_str()) || (size >= REPLAY_HOLD && old.starts_with(text))) {
            return true;
        }
        if !self.earlier.iter().any(|old| old.starts_with(text)) {
            self.open = false;
            out.push(std::mem::take(&mut self.held));
        }
        false
    }

    pub fn finish(&mut self, out: &mut Vec<String>) -> bool {
        if !self.open {
            return false;
        }
        self.open = false;
        let text = self.held.trim();
        if text.chars().count() >= REPLAY_MIN && self.earlier.iter().any(|old| old.starts_with(text)) {
            return true;
        }
        if !self.held.is_empty() {
            out.push(std::mem::take(&mut self.held));
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_tool_cut(deltas: &[&str]) -> (String, bool) {
        let mut cut = ToolCut::default();
        let mut out = Vec::new();
        for delta in deltas {
            if cut.push(delta, &mut out) {
                return (out.concat(), cut.hit);
            }
        }
        cut.finish(&mut out);
        (out.concat(), cut.hit)
    }

    #[test]
    fn tool_cut_stops_after_the_closing_tag() {
        let (text, hit) = run_tool_cut(&["Let me check.\n<tool_call>\n{\"name\": \"calculator\"}\n</tool", "_call>\nThe answer is"]);
        assert_eq!(text, "Let me check.\n<tool_call>\n{\"name\": \"calculator\"}\n</tool_call>");
        assert!(hit);
        let (text, hit) = run_tool_cut(&["plain answer"]);
        assert_eq!((text.as_str(), hit), ("plain answer", false));
    }

    #[test]
    fn stop_strings_cut_the_stream() {
        let mut stop = StopCut::new(&["END".to_string()]);
        let mut out = Vec::new();
        assert!(!stop.push("hello E", &mut out));
        assert!(stop.push("ND more", &mut out));
        assert_eq!(out.concat(), "hello ");
        assert_eq!(stop.hit.as_deref(), Some("END"));
    }

    #[test]
    fn ngram_blocker_bans_repeated_followers() {
        let mut blocker = NgramBlocker::new(2);
        for token in [5, 6, 7, 5] {
            blocker.add(token);
        }
        assert_eq!(blocker.banned(), HashSet::from([6]));
    }

    #[test]
    fn span_guard_exempts_code_and_calls() {
        let guard = SpanGuard::new("text ```", false);
        assert!(guard.inside());
        let guard = SpanGuard::new("text <tool_call>{", true);
        assert!(guard.inside());
        let guard = SpanGuard::new("plain", false);
        assert!(guard.exempts("<tool"));
        assert!(!guard.exempts(" words"));
    }

    #[test]
    fn call_ban_rejects_opening_tags_and_empty_stops() {
        let stops = HashSet::from([3u32]);
        let ban = CallBan::new(&stops);
        let blank = SpanGuard::new("", false);
        assert!(ban.rejects(&blank, 3, ""));
        assert!(ban.rejects(&blank, 10, "<tool_call>"));
        let text = SpanGuard::new("The result", false);
        assert!(!ban.rejects(&text, 3, ""));
        assert!(!ban.rejects(&text, 10, " is 4."));
    }

    fn run_replay(earlier: &[&str], deltas: &[&str]) -> (String, bool) {
        let mut guard = ReplayGuard::new(earlier);
        let mut out = Vec::new();
        for delta in deltas {
            if guard.push(delta, &mut out) {
                return (out.concat(), true);
            }
        }
        let replayed = guard.finish(&mut out);
        (out.concat(), replayed)
    }

    #[test]
    fn replay_guard_holds_back_only_a_verbatim_copy_of_an_earlier_answer() {
        let joke = "Why did the clock get a promotion? Because it was always on time!";
        let long = "The water cycle describes how water moves between the oceans, the air and the land, again and again, driven by the heat of the sun.";
        assert_eq!(run_replay(&[joke], &["Why did", " the clock get a promotion?", " Because it was always on time!"]), (String::new(), true));
        assert_eq!(run_replay(&[joke], &["  Why did the clock get a promotion?", " Because it was always on time!", " Ha!"]), (String::new(), true));
        assert_eq!(run_replay(&[joke], &["Why did the clock get a promotion? Because it was always"]), (String::new(), true));
        assert_eq!(run_replay(&[long], &[&long[..40], &long[40..100]]), (String::new(), true));
        assert_eq!(run_replay(&[joke], &["Why did", " the chicken", " cross the road?"]), ("Why did the chicken cross the road?".to_string(), false));
        assert_eq!(run_replay(&[joke], &["Why did the clock"]), ("Why did the clock".to_string(), false));
        assert_eq!(run_replay(&["Paris."], &["Paris."]), ("Paris.".to_string(), false));
        assert_eq!(run_replay(&[], &["anything", " at all"]), ("anything at all".to_string(), false));
        let call = "<tool_call>
{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1 + 1\"}}
</tool_call>";
        assert_eq!(run_replay(&[call], &[call]), (call.to_string(), false));
    }

    #[test]
    fn greedy_sampling_takes_the_best_unbanned_token() {
        let mut sampler = Sampler::new(4, 0.7, 1, 1.0, &[], Rng::seeded(1));
        assert_eq!(sampler.draw(&[0.1, 3.0, 2.0, -1.0], &HashSet::new()), Some(1));
        assert_eq!(sampler.draw(&[0.1, 3.0, 2.0, -1.0], &HashSet::from([1])), Some(2));
        let mut penalized = Sampler::new(4, 1.0, 1, 2.0, &[1], Rng::seeded(1));
        assert_eq!(penalized.draw(&[0.1, 3.0, 2.0, -1.0], &HashSet::new()), Some(2));
    }
}
