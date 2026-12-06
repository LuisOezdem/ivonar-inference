use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ivonar_cpu::CpuModel;
use ivonar_model::reference::Decoder;
use ivonar_model::tokenizer::{format_chat, Message};
use ivonar_server::cli::{Runtime, VerifyArgs};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "ivonar", version, about = "Run Ivonar models locally.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(flatten)]
    User(ivonar_server::cli::Command),
    #[command(hide = true)]
    Logits {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        ids: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        reference: bool,
    },
    #[command(hide = true)]
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long)]
        no_speculation: bool,
        #[arg(long)]
        ids_out: Option<PathBuf>,
    },
    #[command(hide = true)]
    KernelBench {
        #[arg(long)]
        model: PathBuf,
    },
    #[command(hide = true)]
    Batch {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompts: PathBuf,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

fn tokenizer_path(model: &PathBuf, tokenizer: Option<PathBuf>) -> PathBuf {
    tokenizer.unwrap_or_else(|| model.parent().map(|p| p.join("tokenizer.json")).unwrap_or_else(|| "tokenizer.json".into()))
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

fn write_logits(file: &mut std::fs::File, logits: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

const VERIFY_QUESTION: &str = "Explain how a car engine works and why oil matters.";
const VERIFY_ANSWER: &str = " A car engine converts the chemical energy in fuel into motion. Air and fuel enter the cylinder, the piston compresses the mixture, a spark ignites it, and the expanding gas pushes the piston down. Oil reduces friction between moving parts, carries heat away and keeps deposits from forming, so without it the engine overheats and wears out quickly.";

fn log_softmax_at(logits: &[f32], target: u32) -> f64 {
    let peak = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = logits.iter().map(|v| (*v as f64 - peak).exp()).sum();
    logits[target as usize] as f64 - peak - total.ln()
}

fn verify_model(args: &VerifyArgs, model_file: &Path) -> Result<(Vec<String>, bool)> {
    let device = args.device.trim().to_lowercase();
    if device != "auto" && device != "cpu" {
        anyhow::bail!("device {device} is not available in this build");
    }
    let loaded = ivonar_model::load(model_file, &tokenizer_path(&model_file.to_path_buf(), args.tokenizer.clone()))?;
    let tokenizer = loaded.tokenizer;
    let prompt = format_chat(&[Message { role: "user".into(), content: VERIFY_QUESTION.into() }], &[], "")?;
    let prompt_ids = tokenizer.encode(&prompt)?;
    let mut ids = prompt_ids.clone();
    ids.extend(tokenizer.encode(VERIFY_ANSWER)?);
    let split = prompt_ids.len();
    if split == 0 || split >= ids.len() {
        anyhow::bail!("split must leave at least one token on each side");
    }
    let mut reference = Vec::new();
    {
        let mut decoder = Decoder::new(&loaded.weights);
        for token in &ids[..ids.len() - 1] {
            reference.push(decoder.step(*token));
        }
    }
    let reference = reference[split - 1..].to_vec();
    let model = CpuModel::new(loaded.weights);
    let label = format!("{:?} kernels, eager", model.kernel).to_lowercase();
    let mut session = model.session();
    let mut decoded = vec![model.forward(&mut session, &ids[..split], false, false).logits.pop().unwrap()];
    for token in &ids[split..ids.len() - 1] {
        decoded.push(model.forward(&mut session, &[*token], false, false).logits.pop().unwrap());
    }
    let count = decoded.len().min(reference.len());
    let (mut max_diff, mut sum_diff, mut cells, mut agree, mut ref_lp, mut dec_lp) = (0f64, 0f64, 0usize, 0usize, 0f64, 0f64);
    for position in 0..count {
        let (a, b) = (&decoded[position], &reference[position]);
        for (x, y) in a.iter().zip(b.iter()) {
            let diff = (*x as f64 - *y as f64).abs();
            max_diff = max_diff.max(diff);
            sum_diff += diff;
            cells += 1;
        }
        if argmax(a) == argmax(b) {
            agree += 1;
        }
        let target = ids[split + position];
        ref_lp += log_softmax_at(b, target);
        dec_lp += log_softmax_at(a, target);
    }
    let top1 = agree as f64 / count as f64;
    let (ref_lp, dec_lp) = (ref_lp / count as f64, dec_lp / count as f64);
    let passed = top1 >= 0.9 && (dec_lp - ref_lp).abs() <= 0.1;
    let lines = vec![
        format!("decoder: {label}"),
        format!("positions compared: {count}"),
        format!("max |logit diff|: {max_diff:.4}, mean: {:.5}", sum_diff / cells.max(1) as f64),
        format!("top-1 agreement: {top1:.3}"),
        format!("mean log-prob of the reference answer: reference {ref_lp:.4}, decoder {dec_lp:.4}"),
        if passed { "result: PASS".to_string() } else { "result: FAIL".to_string() },
    ];
    Ok((lines, passed))
}

#[cfg(windows)]
fn full_speed() {
    #[repr(C)]
    struct PowerThrottling {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetProcessInformation(process: *mut std::ffi::c_void, class: i32, information: *const std::ffi::c_void, size: u32) -> i32;
        fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
    }
    const POWER_THROTTLING: i32 = 4;
    const EXECUTION_SPEED: u32 = 0x1;
    const IGNORE_TIMER_RESOLUTION: u32 = 0x4;
    const ABOVE_NORMAL: u32 = 0x8000;
    unsafe {
        let process = GetCurrentProcess();
        for mask in [EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, EXECUTION_SPEED] {
            let state = PowerThrottling { version: 1, control_mask: mask, state_mask: 0 };
            let size = std::mem::size_of::<PowerThrottling>() as u32;
            if SetProcessInformation(process, POWER_THROTTLING, &state as *const PowerThrottling as *const std::ffi::c_void, size) != 0 {
                break;
            }
        }
        SetPriorityClass(process, ABOVE_NORMAL);
    }
}

#[cfg(not(windows))]
fn full_speed() {}

fn main() -> Result<()> {
    full_speed();
    let cli = Cli::parse();
    match cli.command {
        Command::User(command) => {
            let mut runtime = Runtime::with_loader(ivonar_server::engine_backend::loader());
            runtime.verify = Some(Box::new(verify_model));
            std::process::exit(ivonar_server::cli::run(&command, &runtime));
        }
        Command::Logits { model, tokenizer, ids, out, reference } => {
            let start = Instant::now();
            let loaded = ivonar_model::load(&model, &tokenizer_path(&model, tokenizer))?;
            let ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(&ids).context("ids file")?)?;
            let mut file = std::fs::File::create(&out)?;
            if reference {
                eprintln!("loaded in {:.2}s", start.elapsed().as_secs_f64());
                let mut decoder = Decoder::new(&loaded.weights);
                let start = Instant::now();
                for token in &ids {
                    write_logits(&mut file, &decoder.step(*token))?;
                }
                eprintln!("{} positions in {:.2}s", ids.len(), start.elapsed().as_secs_f64());
            } else {
                let model = CpuModel::new(loaded.weights);
                eprintln!("loaded in {:.2}s ({:?} kernels)", start.elapsed().as_secs_f64(), model.kernel);
                let mut session = model.session();
                let start = Instant::now();
                let result = model.forward(&mut session, &ids, true, false);
                for logits in &result.logits {
                    write_logits(&mut file, logits)?;
                }
                eprintln!("{} positions in {:.2}s", ids.len(), start.elapsed().as_secs_f64());
            }
        }
        Command::Generate { model, tokenizer, prompt, tokens, no_speculation, ids_out } => {
            let start = Instant::now();
            let loaded = ivonar_model::load(&model, &tokenizer_path(&model, tokenizer))?;
            let tokenizer = loaded.tokenizer;
            let model = CpuModel::new(loaded.weights);
            eprintln!(
                "loaded in {:.2}s, {:?} kernels, {:.0} MB of weights",
                start.elapsed().as_secs_f64(),
                model.kernel,
                model.weight_bytes() as f64 / 1e6
            );
            let text = format_chat(&[Message { role: "user".into(), content: prompt }], &[], "")?;
            let ids = tokenizer.encode(&text)?;
            let stop: Vec<u32> = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
                .iter()
                .filter_map(|name| tokenizer.special_id(name))
                .collect();
            let speculate = model.has_draft() && !no_speculation;
            let hidden_dim = model.config.hidden_dim;
            let latent = model.config.latent_dim;
            let rope_width = model.config.rope_keys * model.config.rope_dim();
            let mut warm = model.session();
            model.forward(&mut warm, &ids[..1], false, false);
            drop(warm);
            let mut session = model.session();
            let start = Instant::now();
            let prefill = model.forward(&mut session, &ids, false, false);
            let mut logits = prefill.logits.last().cloned().unwrap();
            let mut last_hidden = prefill.hidden[(ids.len() - 1) * hidden_dim..].to_vec();
            let mut pending_hidden: Vec<f32> = Vec::new();
            let mut pending_tokens: Vec<u32> = Vec::new();
            if speculate && ids.len() > 1 {
                pending_hidden.extend_from_slice(&prefill.hidden[..(ids.len() - 1) * hidden_dim]);
                pending_tokens.extend_from_slice(&ids[1..]);
            }
            let prefill_seconds = start.elapsed().as_secs_f64();
            if std::env::var("IVONAR_PROFILE").is_ok() {
                use std::sync::atomic::Ordering;
                let ms = |c: &std::sync::atomic::AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 1e6;
                eprintln!(
                    "prefill profile ms: linear {:.0}, mamba scan {:.0}, attention {:.0}, total {:.0}",
                    ms(&ivonar_cpu::LINEAR_NS),
                    ms(&ivonar_cpu::MAMBA_NS),
                    ms(&ivonar_cpu::ATTENTION_NS),
                    prefill_seconds * 1000.0
                );
            }
            let start = Instant::now();
            let mut output: Vec<u32> = Vec::new();
            let mut steps = 0usize;
            let mut accepted = 0usize;
            'outer: while output.len() < tokens {
                let a = argmax(&logits);
                if stop.contains(&a) {
                    break;
                }
                output.push(a);
                if output.len() >= tokens {
                    break;
                }
                if !speculate {
                    let result = model.forward(&mut session, &[a], false, false);
                    logits = result.logits.into_iter().next().unwrap();
                    continue;
                }
                steps += 1;
                pending_hidden.extend_from_slice(&last_hidden);
                pending_tokens.push(a);
                let draft_logits = model.draft(&mut session, &pending_hidden, &pending_tokens)?;
                pending_hidden.clear();
                pending_tokens.clear();
                let b = argmax(&draft_logits);
                let position = session.position;
                let result = model.forward(&mut session, &[a, b], true, true);
                let after_a = &result.logits[0];
                if argmax(after_a) == b && !stop.contains(&b) {
                    accepted += 1;
                    session.drop_mid();
                    output.push(b);
                    pending_hidden.extend_from_slice(&result.hidden[..hidden_dim]);
                    pending_tokens.push(b);
                    last_hidden = result.hidden[hidden_dim..].to_vec();
                    logits = result.logits[1].clone();
                    if output.len() >= tokens {
                        break 'outer;
                    }
                } else {
                    session.rollback_to_mid(position + 1, latent, rope_width);
                    last_hidden = result.hidden[..hidden_dim].to_vec();
                    logits = result.logits[0].clone();
                }
            }
            let decode = start.elapsed().as_secs_f64();
            if std::env::var("IVONAR_PROFILE").is_ok() {
                use std::sync::atomic::Ordering;
                let ms = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e6;
                eprintln!(
                    "profile ms: linear {:.0} (head {:.0}), mamba scan {:.0}, attention {:.0}, total {:.0}",
                    ms(&ivonar_cpu::LINEAR_NS),
                    ms(&ivonar_cpu::HEAD_NS),
                    ms(&ivonar_cpu::MAMBA_NS),
                    ms(&ivonar_cpu::ATTENTION_NS),
                    (prefill_seconds + decode) * 1000.0
                );
            }
            println!("{}", tokenizer.decode(&output)?);
            if let Some(path) = ids_out {
                std::fs::write(path, serde_json::to_string(&output)?)?;
            }
            eprintln!(
                "prompt {} tokens in {:.2}s ({:.0} tok/s), {} tokens in {:.2}s ({:.1} tok/s){}",
                ids.len(),
                prefill_seconds,
                ids.len() as f64 / prefill_seconds.max(1e-9),
                output.len(),
                decode,
                output.len() as f64 / decode.max(1e-9),
                if speculate { format!(", draft accepted {accepted}/{steps}") } else { String::new() }
            );
        }
        Command::KernelBench { model } => {
            let loaded = ivonar_model::load(&model, &tokenizer_path(&model, None))?;
            let model = CpuModel::new(loaded.weights);
            for tokens in [1usize, 2, 4, 8, 16] {
                let (ms, gbs) = model.kernel_bench(tokens, 200);
                eprintln!("tokens {tokens}: {ms:.3} ms per call, {gbs:.1} GB/s of weights, {:.3} ms per token", ms / tokens as f64);
            }
        }
        Command::Batch { model, prompts, tokens, out } => {
            let loaded = ivonar_model::load(&model, &tokenizer_path(&model, None))?;
            let tokenizer = loaded.tokenizer;
            let model = CpuModel::new(loaded.weights);
            let prompts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&prompts)?)?;
            let stop: Vec<u32> = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
                .iter()
                .filter_map(|name| tokenizer.special_id(name))
                .collect();
            let mut texts = Vec::new();
            let start = Instant::now();
            let mut produced = 0usize;
            for prompt in prompts {
                let text = format_chat(&[Message { role: "user".into(), content: prompt }], &[], "")?;
                let ids = tokenizer.encode(&text)?;
                let mut session = model.session();
                let mut logits = model.forward(&mut session, &ids, false, false).logits.pop().unwrap();
                let mut output = Vec::new();
                while output.len() < tokens {
                    let next = argmax(&logits);
                    if stop.contains(&next) {
                        break;
                    }
                    output.push(next);
                    logits = model.forward(&mut session, &[next], false, false).logits.pop().unwrap();
                }
                produced += output.len();
                texts.push(tokenizer.decode(&output)?);
            }
            eprintln!("{} prompts, {} tokens in {:.1}s", texts.len(), produced, start.elapsed().as_secs_f64());
            std::fs::write(out, serde_json::to_string(&texts)?)?;
        }
    }
    Ok(())
}
