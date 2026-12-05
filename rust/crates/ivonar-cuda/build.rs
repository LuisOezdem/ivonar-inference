#[allow(dead_code)]
#[path = "src/plan.rs"]
mod plan;

use plan::{define_key, plan, Shape};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODES: [&str; 3] = ["latent8", "latent", "full"];
const TARGETS: [(u32, Option<usize>); 4] = [(90, Some(232448)), (80, Some(166912)), (80, Some(101376)), (61, None)];

fn shapes() -> Vec<(&'static str, Shape)> {
    vec![
        (
            "mini",
            Shape {
                hidden: 1536,
                heads: 24,
                head_dim: 64,
                rope_dim: 32,
                latent: 384,
                rope_keys: 8,
                dense: 11008,
                state: 16,
                conv_width: 4,
                attention: true,
                draft: true,
            },
        ),
        (
            "nano",
            Shape {
                hidden: 768,
                heads: 12,
                head_dim: 64,
                rope_dim: 32,
                latent: 192,
                rope_keys: 12,
                dense: 4480,
                state: 16,
                conv_width: 4,
                attention: true,
                draft: true,
            },
        ),
    ]
}

fn nvcc() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(path) = env::var("IVONAR_NVCC") {
        if !path.is_empty() {
            candidates.push(PathBuf::from(path));
        }
    }
    candidates.push(PathBuf::from("nvcc"));
    for key in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(home) = env::var(key) {
            candidates.push(Path::new(&home).join("bin").join("nvcc"));
        }
    }
    candidates.into_iter().find(|candidate| {
        Command::new(candidate).arg("--version").output().map(|out| out.status.success()).unwrap_or(false)
    })
}

fn wanted_archs() -> Option<BTreeSet<u32>> {
    let text = env::var("IVONAR_CUDA_ARCHS").ok()?;
    let archs: BTreeSet<u32> = text.split(',').filter_map(|item| item.trim().parse().ok()).collect();
    if archs.is_empty() {
        None
    } else {
        Some(archs)
    }
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let source = manifest.join("kernels").join("ternary.cu");
    println!("cargo:rerun-if-changed={}", source.display());
    println!("cargo:rerun-if-changed=src/plan.rs");
    println!("cargo:rerun-if-env-changed=IVONAR_NVCC");
    println!("cargo:rerun-if-env-changed=IVONAR_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let table = out.join("kernels.rs");
    let compiler = nvcc();
    let mut entries: Vec<(u32, String, PathBuf)> = Vec::new();
    let mut version = String::new();
    if let Some(compiler) = compiler {
        if let Ok(output) = Command::new(&compiler).arg("--version").output() {
            version = String::from_utf8_lossy(&output.stdout).lines().last().unwrap_or("").trim().to_string();
        }
        let archs = wanted_archs();
        let mut jobs: Vec<(u32, Vec<(String, i64)>)> = Vec::new();
        let mut seen = BTreeSet::new();
        for (_, shape) in shapes() {
            for mode in MODES {
                for (arch, limit) in TARGETS {
                    if archs.as_ref().is_some_and(|set| !set.contains(&arch)) {
                        continue;
                    }
                    let Ok(planned) = plan(&shape, mode, limit) else { continue };
                    let key = define_key(&planned.defines);
                    if seen.insert((arch, key)) {
                        jobs.push((arch, planned.defines));
                    }
                }
            }
        }
        let handles: Vec<_> = jobs
            .into_iter()
            .enumerate()
            .map(|(index, (arch, defines))| {
                let compiler = compiler.clone();
                let source = source.clone();
                let target = out.join(format!("ternary_{index}.ptx"));
                std::thread::spawn(move || {
                    let mut command = Command::new(&compiler);
                    command
                        .arg("-ptx")
                        .arg(format!("-arch=compute_{arch}"))
                        .arg("-std=c++17")
                        .arg("-x")
                        .arg("cu");
                    if cfg!(windows) || env::var("CARGO_CFG_WINDOWS").is_ok() {
                        command.arg("-allow-unsupported-compiler");
                    }
                    for (name, value) in &defines {
                        command.arg(format!("-D{name}={value}"));
                    }
                    command.arg(&source).arg("-o").arg(&target);
                    let output = command.output().expect("nvcc runs");
                    (arch, define_key(&defines), target, output)
                })
            })
            .collect();
        for handle in handles {
            let (arch, key, target, output) = handle.join().expect("nvcc thread");
            if output.status.success() {
                entries.push((arch, key, target));
                continue;
            }
            let log = String::from_utf8_lossy(&output.stderr).to_string();
            if log.contains("Unsupported gpu architecture") || log.contains("is not defined for option") {
                println!("cargo:warning=nvcc cannot target compute_{arch}, skipping those kernels");
                continue;
            }
            panic!("nvcc failed for compute_{arch} with {key}:\n{log}");
        }
        println!("cargo:warning=nvcc {version}: {} kernel variants embedded", entries.len());
    } else {
        println!("cargo:warning=nvcc was not found (set IVONAR_NVCC), the CUDA backend is built without kernels");
    }
    let mut code = String::new();
    code.push_str(&format!("pub static NVCC_VERSION: &str = \"{}\";\n", escape(&version)));
    code.push_str("pub static VARIANTS: &[crate::plan::Variant] = &[\n");
    for (arch, key, path) in &entries {
        code.push_str(&format!(
            "    crate::plan::Variant {{ arch: {arch}, defines: \"{}\", ptx: include_str!(\"{}\") }},\n",
            escape(key),
            escape(&path.display().to_string())
        ));
    }
    code.push_str("];\n");
    fs::write(table, code).expect("write the kernel table");
}
