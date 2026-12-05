# Ivonar Inference

Run [Ivonar Mini](https://huggingface.co/Ivonar/ivonar-mini), a European 2B language model with ternary weights, on your own computer. You get a chat page, a terminal chat and an OpenAI-compatible API. Kernels compute directly on the packed 2-bit weights, on NVIDIA GPUs and on the CPU.

## Install

One command installs everything, downloads Ivonar Mini and opens the chat page.

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/LuisOezdem/ivonar-inference/main/install.ps1 | iex
```

macOS and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/LuisOezdem/ivonar-inference/main/install.sh | sh
```

The installer picks the smallest PyTorch build that fits your hardware, so a new computer downloads:

| Computer | PyTorch | Model | Total download |
|---|---|---|---|
| NVIDIA GPU | 0.9–2.9 GB, with CUDA | 0.55 GB | about 3.5 GB |
| CPU only, or Mac | 0.1–0.2 GB | 0.55 GB | under 1 GB |

There is nothing else to set up: no CUDA toolkit, no compiler and no API key. The GPU kernels are compiled on the first start with the CUDA compiler that ships inside PyTorch. Ivonar then uses the GPU when it finds one and the CPU otherwise.

Next time, run `ivonar serve` for the chat page or `ivonar chat` for the terminal. Run the install command again to update. To remove Ivonar, run `uv tool uninstall ivonar-inference` and delete `~/.ivonar`.

## Hardware

| | NVIDIA GPU | CPU only |
|---|---|---|
| Memory while chatting | 1.1 GB GPU memory, 1.4 GB RAM | 3.6 GB RAM |
| Recommended | any NVIDIA GPU with 2 GB or more | 16 GB RAM (loading briefly needs about 11 GB) |
| Speed, batch 1 | about 580–680 tokens/s on an H100 | about 60–70 tokens/s on a 16–32-core server CPU |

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

Ivonar Mini can use a built-in calculator and a clock, and it calls the tools your client declares.

## Development

```bash
pip install -e ".[test]"
pytest
```

The tests build tiny models in memory and need no model file. The GPU kernel tests run when a GPU is present.

## Licence

Apache-2.0. Built by Luis Oezdem.
