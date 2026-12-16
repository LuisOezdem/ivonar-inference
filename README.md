# Ivonar Inference

Run [Ivonar Mini](https://huggingface.co/Ivonar/ivonar-mini), a European 2B language model with ternary weights, on your own computer. One small program gives you a chat page, a terminal chat and an OpenAI-compatible API. Its kernels compute directly on the packed 2-bit weights on NVIDIA GPUs and on CPUs (AVX2, AVX-512 VNNI, ARM NEON).

## Install

One command downloads the program and Ivonar Mini, then opens the chat page.

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/LuisOezdem/ivonar-inference/main/install.ps1 | iex
```

Windows (Command Prompt):

```bat
powershell -c "irm https://raw.githubusercontent.com/LuisOezdem/ivonar-inference/main/install.ps1 | iex"
```

macOS (Apple Silicon) and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/LuisOezdem/ivonar-inference/main/install.sh | sh
```

A new computer downloads well under 1 GB in total: the `ivonar` program (a single file of a few tens of MB) and the model (550 MB). There is no Python, no CUDA toolkit and no API key to set up; on NVIDIA GPUs the normal graphics driver is enough. Ivonar uses the GPU when it finds one and the CPU otherwise.

Next time, run `ivonar serve` for the chat page or `ivonar chat` for the terminal. Run the install command again to update. To remove Ivonar, delete `~/.ivonar`.

## Hardware

| | NVIDIA GPU | CPU only |
|---|---|---|
| Memory | about 0.6 GB GPU memory for the weights, 1.5 GB with a session | 1.5 GB RAM |
| Speed, batch 1 (Ivonar Mini) | about 900 tokens/s on an H100 with speculative decoding, 670 without | about 100 tokens/s on a 32-core server CPU |
| First token | about 0.02 s | about 0.06 s |

Laptop CPUs and consumer GPUs are slower than these server parts; the memory needs stay the same. An RTX 4060 Ti writes about 490 tokens/s with speculative decoding and reads 12,000 tokens, about 25 pages, in 2.5 s.

## Commands

| Command | What it does |
|---|---|
| `ivonar serve` | Chat page and API on `http://127.0.0.1:8000/` |
| `ivonar chat` | Terminal chat; `/help` lists the commands |
| `ivonar pull [name]` | Download a model from Hugging Face, checked against its checksums |
| `ivonar models` | List the installed models |
| `ivonar bench` | Measure prefill and decode speed |
| `ivonar verify` | Check the fast decoder against the reference |

Models are stored in `~/.ivonar/models/<name>/`. Use `--model` to pick one and `--device cpu` or `--device cuda` to override the automatic choice.

The chat page takes PDF, DOCX and text files as attachments. Their text is read on your computer by `POST /api/extract` (up to 20 MB per file, the first 1,000,000 characters are used). Scanned PDFs without a text layer and password-protected PDFs are not supported.

For a question about a longer file, Ivonar looks up the matching passages and gives only those to the model, also when the question and the file are in different languages. Requests about the whole text, such as a summary, read up to 100,000 characters on a GPU and 16,000 on a CPU; a longer file is shortened evenly. **Read whole file** below an answer reads all of it if it fits into the model's context (about 250,000 characters).

`ivonar serve` only answers requests that reach it by an IP address or a local name. To use another name, for example behind a reverse proxy, start it with `--allow-host chat.example.com`, the name in the browser's address bar.

## API

`ivonar serve` speaks the OpenAI protocol, including streaming and tool calls:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="ivonar-mini",
    messages=[{"role": "user", "content": "Explain ternary weights in two sentences."}],
)
print(reply.choices[0].message.content)
```

Ivonar Mini can use a built-in calculator and a clock that knows the local time around the world, and it calls the tools your client declares.

## Building from source

```bash
cd rust
cargo build --release
cargo test --release
```

The program is `rust/target/release/ivonar`. To include the GPU kernels, point `IVONAR_NVCC` at a CUDA `nvcc` when building; without it the build runs on CPUs only.

## Licence

Apache-2.0. Built by Luis Oezdem.
