use anyhow::Result;
use ivonar_engine::engine::ANSWER_STOP_TOKENS;
use ivonar_engine::generate::Rng;
use ivonar_engine::stream::{stream_tokens, StreamEvent, StreamOptions, DRAFT_HITS, DRAFT_STEPS};
use ivonar_engine::{load_engine, ChatMessage, Settings};
use std::sync::atomic::Ordering;
use std::time::Instant;

const PROMPTS: [&str; 4] = [
    "Explain how a car engine works and why oil matters.",
    "Write a Python function that checks whether a number is prime, then explain it.",
    "Erkläre in einfachen Worten, warum der Himmel blau ist.",
    "Tell me a short story about a lighthouse keeper and a storm.",
];
const FOLLOW_UP: &str = "Now summarize that in two sentences.";

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = value(&args, "--model").expect("--model <packed checkpoint>");
    let mut engine = load_engine(std::path::Path::new(&model), None, "cpu", "")?;
    engine.speculative = !args.iter().any(|a| a == "--no-speculation");
    engine.seed = value(&args, "--seed").map(|v| v.parse().expect("seed"));
    if let Some(length) = value(&args, "--prefill") {
        let length: usize = length.parse()?;
        let mut ids: Vec<u32> = Vec::new();
        while ids.len() < length {
            for prompt in PROMPTS {
                ids.extend(engine.tokenizer.encode(prompt)?);
            }
        }
        ids.truncate(length);
        let mut session = engine.model.session()?;
        let started = Instant::now();
        let step = engine.model.forward(&mut session, &ids, false)?;
        let seconds = started.elapsed().as_secs_f64();
        let digest = |values: &[f32]| values.iter().fold(0xcbf29ce484222325u64, |hash, value| (hash ^ value.to_bits() as u64).wrapping_mul(0x100000001b3));
        let follow = engine.model.forward(&mut session, &[ids[0]], false)?;
        eprintln!("prefill {length} tokens in {seconds:.2} s, {:.0} tokens per second", length as f64 / seconds.max(1e-9));
        println!(
            "hidden {:016x} logits {:016x} next {:016x}",
            digest(&step.hidden),
            digest(step.logits.last().map(|row| row.as_slice()).unwrap_or(&[])),
            digest(follow.logits.last().map(|row| row.as_slice()).unwrap_or(&[]))
        );
        return Ok(());
    }
    let tool_calls = args.iter().any(|a| a == "--tools");
    let mut settings = Settings { max_tokens: 200, ..engine.defaults.clone() };
    if let Some(top_k) = value(&args, "--top-k") {
        settings.top_k = top_k.parse()?;
    }
    if let Some(size) = value(&args, "--ngram") {
        settings.no_repeat_ngram_size = size.parse()?;
    }
    if let Some(count) = value(&args, "--max-tokens") {
        settings.max_tokens = count.parse()?;
    }
    let settings = settings.validated(engine.context_tokens)?;
    let stop_ids: Vec<u32> = ANSWER_STOP_TOKENS.iter().filter_map(|t| engine.tokenizer.special_id(t)).collect();
    let user = |text: &str| ChatMessage { role: "user".into(), content: text.to_string() };
    let mut conversations: Vec<Vec<ChatMessage>> = PROMPTS.iter().map(|p| vec![user(p)]).collect();
    let mut all_ids: Vec<Vec<u32>> = Vec::new();
    let mut total_tokens = 0usize;
    let mut total_seconds = 0.0f64;
    let mut decode_tokens = 0usize;
    let mut decode_seconds = 0.0f64;
    let mut index = 0usize;
    while index < conversations.len() {
        let messages = conversations[index].clone();
        let now = engine.prompt_moment();
        let (kept, prompt, prompt_tokens, _) = engine.fit_messages(&messages, &settings, &[], "", &now)?;
        let previous = kept[..kept.len() - 1].iter().rev().find(|m| m.role == "assistant").map(|m| m.content.clone()).unwrap_or_default();
        let options = StreamOptions {
            prompt: &prompt,
            max_new_tokens: settings.max_tokens,
            temperature: settings.temperature,
            top_k: settings.top_k,
            repetition_penalty: settings.repetition_penalty,
            stop_ids: &stop_ids,
            penalized_text: &previous,
            no_repeat_ngram_size: settings.no_repeat_ngram_size,
            tool_calls,
            answer_prefix: "",
            forbid_tool_calls: !tool_calls,
        };
        let rng = engine.seed.map(Rng::seeded).unwrap_or_else(Rng::from_time);
        let mut ids: Vec<u32> = Vec::new();
        let mut text = String::new();
        let started = Instant::now();
        let mut first: Option<f64> = None;
        stream_tokens(&engine.model, &engine.tokenizer, &options, rng, engine.seed, engine.speculative, &engine.gpu_session, &engine.prompt_cache, None, &mut |event| {
            if let StreamEvent::Text(piece) = event {
                if first.is_none() {
                    first = Some(started.elapsed().as_secs_f64());
                }
                text.push_str(piece);
            }
            true
        }, Some(&mut ids))?;
        let seconds = started.elapsed().as_secs_f64();
        let first = first.unwrap_or(seconds);
        total_tokens += ids.len();
        total_seconds += seconds;
        if ids.len() > 1 {
            decode_tokens += ids.len() - 1;
            decode_seconds += seconds - first;
        }
        eprintln!(
            "run {index}: prompt {prompt_tokens} tokens, {} tokens in {seconds:.2} s, first after {:.0} ms, decode {:.1} tokens per second",
            ids.len(),
            first * 1000.0,
            (ids.len().max(1) - 1) as f64 / (seconds - first).max(1e-9)
        );
        println!("{}", serde_json::to_string(&ids)?);
        all_ids.push(ids);
        if index == 3 {
            let mut follow = messages.clone();
            follow.push(ChatMessage { role: "assistant".into(), content: text.clone() });
            follow.push(user(FOLLOW_UP));
            conversations.push(follow.clone());
            conversations.push(follow);
        }
        index += 1;
    }
    let steps = DRAFT_STEPS.load(Ordering::Relaxed);
    let hits = DRAFT_HITS.load(Ordering::Relaxed);
    eprintln!(
        "total: {total_tokens} tokens, end to end {:.1} tokens per second, decode {:.1} tokens per second",
        total_tokens as f64 / total_seconds.max(1e-9),
        decode_tokens as f64 / decode_seconds.max(1e-9)
    );
    if args.iter().any(|a| a == "--profile") {
        let config = engine.model.config();
        let ms = |counter: &std::sync::atomic::AtomicU64| counter.load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!(
            "model: hidden {}, layers {} ({} attention), heads {}, state {}, dense {}, latent {}, rope keys {}, vocab {}",
            config.hidden_dim, config.num_layers, config.layer_types.iter().filter(|kind| **kind == ivonar_model::config::LayerKind::Mla).count(), config.num_heads, config.state_dim, config.dense_dim, config.latent_dim, config.rope_keys, config.vocab_size
        );
        eprintln!(
            "profile ms: linear {:.0} (head {:.0}), mamba scan {:.0}, attention {:.0}, total {:.0}",
            ms(&ivonar_cpu::LINEAR_NS),
            ms(&ivonar_cpu::HEAD_NS),
            ms(&ivonar_cpu::MAMBA_NS),
            ms(&ivonar_cpu::ATTENTION_NS),
            total_seconds * 1000.0
        );
    }
    if steps > 0 {
        eprintln!("speculation: {hits}/{steps} drafts accepted ({:.1}%)", hits as f64 * 100.0 / steps as f64);
    }
    if let Some(out) = value(&args, "--out") {
        std::fs::write(out, serde_json::to_string(&all_ids)?)?;
    }
    Ok(())
}
