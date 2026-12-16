#[allow(dead_code)]
#[path = "src/plan.rs"]
mod plan;

use flate2::{write::ZlibEncoder, Compression};
use plan::{define_key, plan, Shape};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODES: [&str; 3] = ["latent8", "latent", "full"];
const TARGETS: [(u32, bool); 2] = [(80, true), (61, false)];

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
    println!("cargo:rerun-if-env-changed=IVONAR_PTX_DIR");
    println!("cargo:rerun-if-env-changed=IVONAR_PTX_EXPORT");
    let prebuilt = env::var("IVONAR_PTX_DIR").ok().filter(|dir| !dir.is_empty()).map(PathBuf::from);
    let compiler = if prebuilt.is_some() { None } else { nvcc() };
    let mut entries: Vec<(u32, String, PathBuf)> = Vec::new();
    let mut version = String::new();
    if let Some(dir) = prebuilt {
        println!("cargo:rerun-if-changed={}", dir.display());
        let index = fs::read_to_string(dir.join("index.tsv")).expect("IVONAR_PTX_DIR has an index.tsv");
        let mut lines = index.lines();
        version = lines.next().unwrap_or("").to_string();
        for (position, line) in lines.enumerate() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() != 3 {
                continue;
            }
            let arch: u32 = parts[0].parse().expect("arch in index.tsv");
            let target = out.join(format!("ternary_{position}.ptx"));
            fs::copy(dir.join(parts[2]), &target).expect("copy a prebuilt PTX file");
            entries.push((arch, parts[1].to_string(), target));
        }
        println!("cargo:warning=prebuilt PTX ({version}): {} kernel variants embedded", entries.len());
    } else if let Some(compiler) = compiler {
        if let Ok(output) = Command::new(&compiler).arg("--version").output() {
            version = String::from_utf8_lossy(&output.stdout).lines().last().unwrap_or("").trim().to_string();
        }
        let archs = wanted_archs();
        let mut jobs: Vec<(u32, Vec<(String, i64)>)> = Vec::new();
        let mut seen = BTreeSet::new();
        for (_, shape) in shapes() {
            for mode in MODES {
                for (arch, tensor) in TARGETS {
                    if archs.as_ref().is_some_and(|set| !set.contains(&arch)) {
                        continue;
                    }
                    let Ok(planned) = plan(&shape, mode, tensor) else { continue };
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
        if let Ok(export) = env::var("IVONAR_PTX_EXPORT") {
            let export = PathBuf::from(export);
            fs::create_dir_all(&export).expect("create the PTX export folder");
            let mut index = format!("{version}\n");
            for (position, (arch, key, path)) in entries.iter().enumerate() {
                let name = format!("ternary_{position}.ptx");
                fs::copy(path, export.join(&name)).expect("export a PTX file");
                index.push_str(&format!("{arch}\t{key}\t{name}\n"));
            }
            fs::write(export.join("index.tsv"), index).expect("write index.tsv");
        }
    } else {
        println!("cargo:warning=nvcc was not found (set IVONAR_NVCC), the CUDA backend is built without kernels");
    }
    let packed: Vec<_> = entries
        .iter()
        .map(|(_, _, path)| {
            let path = path.clone();
            std::thread::spawn(move || {
                let target = path.with_extension("z");
                let mut packer = ZlibEncoder::new(Vec::new(), Compression::default());
                packer.write_all(&fs::read(&path).expect("read a PTX file")).expect("pack a PTX file");
                fs::write(&target, packer.finish().expect("pack a PTX file")).expect("write a packed PTX file");
                target
            })
        })
        .collect();
    let mut code = String::new();
    code.push_str(&format!("pub static NVCC_VERSION: &str = \"{}\";\n", escape(&version)));
    code.push_str("pub static VARIANTS: &[crate::plan::Variant] = &[\n");
    for ((arch, key, _), handle) in entries.iter().zip(packed) {
        let path = handle.join().expect("packing thread");
        code.push_str(&format!(
            "    crate::plan::Variant {{ arch: {arch}, defines: \"{}\", ptx: include_bytes!(\"{}\") }},\n",
            escape(key),
            escape(&path.display().to_string())
        ));
    }
    code.push_str("];\n");
    fs::write(table, code).expect("write the kernel table");
}
