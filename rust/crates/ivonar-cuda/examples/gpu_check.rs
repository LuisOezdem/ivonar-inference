use anyhow::{bail, Context, Result};
use ivonar_cuda::{CudaModel, CudaSession};
use ivonar_model::tokenizer::{format_chat, Message, Tokenizer};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_PROMPT: &str = "Explain how a car engine works and why oil matters.";

struct Options {
    command: String,
    model: PathBuf,
    work: Option<PathBuf>,
    tokens: usize,
    cache: String,
    device: usize,
    prompt_tokens: usize,
}

fn options() -> Result<Options> {
    let mut args = std::env::args().skip(1);
    let command = args.next().context("usage: gpu_check <parity|bench|sampling|grow|prefill|resume> <model> [options]")?;
    let model = PathBuf::from(args.next().context("missing model path")?);
    let mut options = Options { command, model, work: None, tokens: 256, cache: "latent8".into(), device: 0, prompt_tokens: 0 };
    while let Some(flag) = args.next() {
        let value = args.next().with_context(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--work" => options.work = Some(PathBuf::from(value)),
            "--tokens" => options.tokens = value.parse()?,
            "--cache" => options.cache = value,
            "--device" => options.device = value.parse()?,
            "--prompt-tokens" => options.prompt_tokens = value.parse()?,
            other => bail!("unknown flag {other}"),
        }
    }
    Ok(options)
}

fn load(options: &Options) -> Result<(CudaModel, Tokenizer)> {
    let tokenizer_path = options.model.parent().unwrap_or(Path::new(".")).join("tokenizer.json");
    let start = Instant::now();
    let loaded = ivonar_model::load(&options.model, &tokenizer_path)?;
    let read = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let model = CudaModel::load(loaded.weights, options.device, &options.cache)?;
    println!("checkpoint read in {read:.1} s, GPU load in {:.1} s", start.elapsed().as_secs_f64());
    println!("{}", model.describe());
    Ok((model, loaded.tokenizer))
}

fn write_logits(path: &Path, rows: &[Vec<f32>]) -> Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for row in rows {
        for value in row {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

fn parity(options: &Options) -> Result<()> {
    let work = options.work.clone().context("parity needs --work <dir with ids.json>")?;
    let ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(work.join("ids.json"))?)?;
    let (model, _) = load(options)?;
    let mut session = model.session()?;
    let start = Instant::now();
    let whole = model.forward(&mut session, &ids, true)?;
    println!("tile prefill of {} tokens with all logits in {:.1} ms", ids.len(), start.elapsed().as_secs_f64() * 1e3);
    write_logits(&work.join("rust.bin"), &whole.logits)?;
    let mut stepped = model.session()?;
    let mut rows = Vec::new();
    let mut hidden_gap = 0.0f32;
    for (index, token) in ids.iter().enumerate() {
        let out = model.forward(&mut stepped, &[*token], false)?;
        let hidden = model.config().hidden_dim;
        for (a, b) in out.hidden.iter().zip(&whole.hidden[index * hidden..(index + 1) * hidden]) {
            hidden_gap = hidden_gap.max((a - b).abs());
        }
        rows.extend(out.logits);
    }
    write_logits(&work.join("rust_steps.bin"), &rows)?;
    let agree = rows.iter().zip(&whole.logits).filter(|(a, b)| argmax(a) == argmax(b)).count();
    let gap = rows
        .iter()
        .zip(&whole.logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max);
    println!("steps vs tile prefill: top-1 agreement {agree}/{}, max |logit diff| {gap:.4}, max |hidden diff| {hidden_gap:.4}", ids.len());
    let mut split = model.session()?;
    let cut = ids.len() / 2 + 3;
    model.forward(&mut split, &ids[..cut], false)?;
    let rest = model.forward(&mut split, &ids[cut..], true)?;
    let mut tail_gap = 0.0f32;
    for (row, reference) in rest.logits.iter().zip(&whole.logits[cut..]) {
        for (a, b) in row.iter().zip(reference) {
            tail_gap = tail_gap.max((a - b).abs());
        }
    }
    println!("two prefills ({cut} + {}) vs one: max |logit diff| {tail_gap:.4}", ids.len() - cut);
    print_memory(&model)?;
    Ok(())
}

fn print_memory(model: &CudaModel) -> Result<()> {
    let (free, total) = model.device_memory()?;
    println!(
        "GPU memory: {:.1} MiB allocated by ivonar-cuda ({:.1} MiB weights), device in use {:.1} of {:.1} MiB, KV cache {} bytes per token",
        model.allocated_bytes() as f64 / 1048576.0,
        model.weight_bytes() as f64 / 1048576.0,
        (total - free) as f64 / 1048576.0,
        total as f64 / 1048576.0,
        model.kv_bytes_per_token()
    );
    Ok(())
}

fn prompt_ids(tokenizer: &Tokenizer, options: &Options) -> Result<Vec<u32>> {
    let text = format_chat(&[Message { role: "user".into(), content: DEFAULT_PROMPT.into() }], &[], "")?;
    let mut ids = tokenizer.encode(&text)?;
    if options.prompt_tokens > ids.len() {
        let filler = tokenizer.encode(" The quick brown fox jumps over the lazy dog while the engine keeps running.")?;
        let mut long = Vec::new();
        while long.len() + ids.len() < options.prompt_tokens {
            long.extend_from_slice(&filler);
        }
        long.truncate(options.prompt_tokens - ids.len());
        long.extend(ids);
        ids = long;
    }
    Ok(ids)
}

fn stop_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool_call|>"]
        .iter()
        .filter_map(|name| tokenizer.special_id(name))
        .collect()
}

fn timed_prefill(model: &CudaModel, ids: &[u32]) -> Result<(CudaSession, Vec<f32>, f64)> {
    let mut warm = model.session()?;
    model.forward(&mut warm, ids, false)?;
    drop(warm);
    let mut session = model.session()?;
    let start = Instant::now();
    let out = model.forward(&mut session, ids, false)?;
    let seconds = start.elapsed().as_secs_f64();
    Ok((session, out.logits.into_iter().last().unwrap_or_default(), seconds))
}

fn bench(options: &Options) -> Result<()> {
    let (model, tokenizer) = load(options)?;
    let ids = prompt_ids(&tokenizer, options)?;
    let before = model.allocated_bytes();
    let probe = model.session()?;
    println!(
        "one session holds {:.1} MiB on the GPU (scratch, recurrent states, caches for 4096 positions); weights {:.1} MiB",
        (model.allocated_bytes() - before) as f64 / 1048576.0,
        model.weight_bytes() as f64 / 1048576.0
    );
    drop(probe);
    let (mut session, logits, prefill) = timed_prefill(&model, &ids)?;
    println!(
        "prompt: {} tokens, prefill {:.1} ms, {:.0} tokens per second (tile prefill {})",
        ids.len(),
        prefill * 1e3,
        ids.len() as f64 / prefill,
        session.tile_prefill()
    );
    let first = argmax(&logits);
    let warmup = model.greedy(&mut session, first, 8, &[])?;
    let next = *warmup.last().unwrap_or(&first);
    let start = Instant::now();
    let tokens = model.greedy(&mut session, next, options.tokens + 1, &[])?;
    let seconds = start.elapsed().as_secs_f64();
    let steps = tokens.len().saturating_sub(1);
    println!(
        "greedy decode (on-GPU argmax, CUDA graph {}): {steps} steps, {:.3} ms per token, {:.0} tokens per second",
        session.graphs(),
        seconds / steps.max(1) as f64 * 1e3,
        steps as f64 / seconds
    );
    if model.has_draft() {
        let (mut spec, logits, _) = timed_prefill(&model, &ids)?;
        let first = argmax(&logits);
        let warmup = model.greedy_speculative(&mut spec, first, 9, &[])?;
        let next = *warmup.last().unwrap_or(&first);
        let before = spec.speculation_stats().unwrap_or((0, 0));
        let start = Instant::now();
        let tokens = model.greedy_speculative(&mut spec, next, options.tokens + 1, &[])?;
        let seconds = start.elapsed().as_secs_f64();
        let steps = tokens.len().saturating_sub(1);
        let after = spec.speculation_stats().unwrap_or((0, 0));
        let bursts = after.0 - before.0;
        println!(
            "speculative greedy decode (draft head, speculation {}): {steps} tokens, {:.3} ms per token, {:.0} tokens per second, {bursts} verify steps, {:.2} tokens per step",
            spec.speculative(),
            seconds / steps.max(1) as f64 * 1e3,
            steps as f64 / seconds,
            (after.1 - before.1) as f64 / bursts.max(1) as f64
        );
        let (mut plain, logits, _) = timed_prefill(&model, &ids)?;
        let reference = model.greedy(&mut plain, argmax(&logits), options.tokens, &[])?;
        let (mut fast, logits, _) = timed_prefill(&model, &ids)?;
        let fast_tokens = model.greedy_speculative(&mut fast, argmax(&logits), options.tokens, &[])?;
        let same = reference.iter().zip(&fast_tokens).take_while(|(a, b)| a == b).count();
        println!(
            "speculative vs plain greedy from the same prompt: first {same} of {} tokens identical (lengths {} and {})",
            reference.len().min(fast_tokens.len()),
            reference.len(),
            fast_tokens.len()
        );
    }
    let (mut host, logits, _) = timed_prefill(&model, &ids)?;
    let mut token = argmax(&logits);
    for _ in 0..8 {
        token = argmax(&model.forward(&mut host, &[token], false)?.logits[0]);
    }
    let start = Instant::now();
    let host_steps = options.tokens.min(128);
    for _ in 0..host_steps {
        token = argmax(&model.forward(&mut host, &[token], false)?.logits[0]);
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "forward() decode with logits copied to the host: {host_steps} steps, {:.3} ms per token, {:.0} tokens per second",
        seconds / host_steps as f64 * 1e3,
        host_steps as f64 / seconds
    );
    let (mut fresh, logits, _) = timed_prefill(&model, &ids)?;
    let start = Instant::now();
    let answer = model.greedy(&mut fresh, argmax(&logits), options.tokens, &stop_ids(&tokenizer))?;
    let seconds = start.elapsed().as_secs_f64();
    println!("end to end greedy answer: {} tokens in {:.2} s", answer.len(), seconds);
    println!("--- answer ---\n{}\n---", tokenizer.decode(&answer)?);
    print_memory(&model)?;
    Ok(())
}

fn prefill_speed(options: &Options) -> Result<()> {
    let (model, _) = load(options)?;
    let vocab = model.config().vocab_size as u64;
    for length in [54usize, 512, 2048, 8192] {
        let ids: Vec<u32> = (0..length as u64).map(|i| (2 + (i * 7919 + 13) % (vocab - 2)) as u32).collect();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let mut session = model.session()?;
            let start = Instant::now();
            model.forward(&mut session, &ids, false)?;
            best = best.min(start.elapsed().as_secs_f64());
        }
        println!("prefill {length} tokens: {:.1} ms, {:.0} tokens per second", best * 1e3, length as f64 / best);
    }
    print_memory(&model)?;
    Ok(())
}

fn max_gap(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn grow(options: &Options) -> Result<()> {
    let (model, _) = load(options)?;
    let vocab = model.config().vocab_size as u64;
    let length = 4200usize;
    let ids: Vec<u32> = (0..length as u64).map(|i| (2 + (i * 104729 + 7) % (vocab - 2)) as u32).collect();
    let mut whole = model.session()?;
    let a = model.forward(&mut whole, &ids, false)?.logits.remove(0);
    let mut split = model.session()?;
    model.forward(&mut split, &ids[..4000], false)?;
    let c = model.forward(&mut split, &ids[4000..], false)?.logits.remove(0);
    let mut stepped = model.session()?;
    let mut b = model.forward(&mut stepped, &ids[..4090], false)?.logits.remove(0);
    for token in &ids[4090..] {
        b = model.forward(&mut stepped, &[*token], false)?.logits.remove(0);
    }
    println!(
        "past the first cache growth at 4096: one prefill vs two prefills max |diff| {:.4}, vs single steps max |diff| {:.4}, top-1 {} {} {}",
        max_gap(&a, &c),
        max_gap(&a, &b),
        argmax(&a),
        argmax(&c),
        argmax(&b)
    );
    let mut plain = model.session()?;
    let first = argmax(&model.forward(&mut plain, &ids[..4080], false)?.logits[0]);
    let reference = model.greedy(&mut plain, first, 64, &[])?;
    let mut fast = model.session()?;
    model.forward(&mut fast, &ids[..4080], false)?;
    let tokens = model.greedy_speculative(&mut fast, first, 64, &[])?;
    let same = reference.iter().zip(&tokens).take_while(|(x, y)| x == y).count();
    println!("greedy across the growth: speculative and plain agree on the first {same} of {} tokens", reference.len());
    Ok(())
}

fn resume(options: &Options) -> Result<()> {
    let (model, _) = load(options)?;
    let vocab = model.config().vocab_size as u64;
    let ids: Vec<u32> = (0..3000u64).map(|i| (2 + (i * 7919 + 13) % (vocab - 2)) as u32).collect();
    let mut whole = model.session()?;
    model.read(&mut whole, &ids, None)?;
    let expected = model.logits(&mut whole)?;
    for cut in [1usize, 63, 64, 65, 1000, 2999] {
        let mut session = model.session()?;
        model.read(&mut session, &ids[..cut], Some(ids[cut]))?;
        let snapshot = session.snapshot()?;
        let mut runs = Vec::new();
        for _ in 0..2 {
            model.read(&mut session, &ids[cut..], None)?;
            let logits = model.logits(&mut session)?;
            let first = argmax(&logits);
            let answer = if model.has_draft() { model.greedy_speculative(&mut session, first, 48, &[])? } else { model.greedy(&mut session, first, 48, &[])? };
            runs.push((logits, answer));
            session.restore(&snapshot)?;
        }
        println!(
            "read {cut} + {}: against one read max |logit diff| {:.4}, after a restore {:.4}, answers after the restore equal {}",
            ids.len() - cut,
            max_gap(&runs[0].0, &expected),
            max_gap(&runs[0].0, &runs[1].0),
            runs[0].1 == runs[1].1
        );
    }
    Ok(())
}

fn drive(model: &CudaModel, session: &mut CudaSession, steps: usize, speculate: bool) -> Result<(Vec<u32>, f64)> {
    let start = Instant::now();
    let mut tokens = Vec::new();
    while tokens.len() < steps {
        let count = (steps - tokens.len()).min(16);
        let produced = if speculate {
            model.advance_many(session, count, &[])?
        } else {
            model.advance_many_single(session, count, &[])?
        };
        tokens.extend(produced);
    }
    Ok((tokens, start.elapsed().as_secs_f64()))
}

fn sampling(options: &Options) -> Result<()> {
    let (model, tokenizer) = load(options)?;
    let ids = prompt_ids(&tokenizer, options)?;
    let penalized = tokenizer.encode("A car engine burns fuel and oil keeps the parts moving.")?;
    if let Some(work) = &options.work {
        std::fs::write(work.join("prompt_ids.json"), serde_json::to_string(&ids)?)?;
    }
    for (temperature, top_k, penalty) in [(0.7f32, 1usize, 1.1f32), (0.5, 40, 1.15)] {
        println!("--- temperature {temperature}, top_k {top_k}, repetition penalty {penalty}");
        let mut runs = Vec::new();
        for speculate in [false, true] {
            let mut session = model.session()?;
            model.forward(&mut session, &ids, false)?;
            model.configure_sampling(&mut session, temperature, top_k, penalty, &penalized)?;
            session.seed(7);
            model.sample(&mut session)?;
            drive(&model, &mut session, 8, speculate)?;
            let before = session.speculation_stats().unwrap_or((0, 0));
            let (tokens, seconds) = drive(&model, &mut session, options.tokens, speculate)?;
            let after = session.speculation_stats().unwrap_or((0, 0));
            let steps = after.0 - before.0;
            println!(
                "{}: {} tokens, {:.3} ms per token, {:.0} tokens per second{}",
                if speculate { "advance_many with speculation" } else { "advance_many single steps" },
                tokens.len(),
                seconds / tokens.len() as f64 * 1e3,
                tokens.len() as f64 / seconds,
                if speculate { format!(", {:.2} tokens per verify step", (after.1 - before.1) as f64 / steps.max(1) as f64) } else { String::new() }
            );
            let mut fresh = model.session()?;
            model.forward(&mut fresh, &ids, false)?;
            model.configure_sampling(&mut fresh, temperature, top_k, penalty, &penalized)?;
            fresh.seed(11);
            let mut text = vec![model.sample(&mut fresh)?];
            let (more, _) = drive(&model, &mut fresh, 64, speculate)?;
            text.extend(more);
            runs.push(text);
        }
        let same = runs[0].iter().zip(&runs[1]).take_while(|(a, b)| a == b).count();
        println!("single vs speculative from the same prompt: first {same} of 65 tokens identical");
        println!("sample text: {}", tokenizer.decode(&runs[1][..runs[1].len().min(48)])?.replace('\n', " "));
        let mut host = model.session()?;
        model.forward(&mut host, &ids, false)?;
        model.configure_sampling(&mut host, temperature, top_k, penalty, &penalized)?;
        let mut token = model.sample(&mut host)?;
        for _ in 0..8 {
            token = model.advance(&mut host, token)?;
        }
        let start = Instant::now();
        for _ in 0..128 {
            token = model.advance(&mut host, token)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        println!("advance() one token per call: {:.3} ms per token, {:.0} tokens per second", seconds / 128.0 * 1e3, 128.0 / seconds);
        let replaced = model.resample_without(&mut host, &[token])?;
        model.set_penalty(&mut host, 1.0)?;
        let plain = model.advance(&mut host, replaced.unwrap_or(token))?;
        model.set_penalty(&mut host, penalty)?;
        let logits = model.logits(&mut host)?;
        println!(
            "resample_without([{token}]) -> {replaced:?}; advance with penalty 1.0 -> {plain}, host argmax of logits {}",
            argmax(&logits)
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let options = options()?;
    if !ivonar_cuda::available() {
        bail!("no usable CUDA driver or device");
    }
    println!("{} kernel variants embedded", ivonar_cuda::kernel_variants());
    match options.command.as_str() {
        "parity" => parity(&options),
        "bench" => bench(&options),
        "sampling" => sampling(&options),
        "grow" => grow(&options),
        "prefill" => prefill_speed(&options),
        "resume" => resume(&options),
        other => bail!("unknown command {other}"),
    }
}
