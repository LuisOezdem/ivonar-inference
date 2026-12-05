"""Check that the inference engine computes what the training repository's own model computes.

The engine loads the packed export through ``Engine.load``, the path the
server uses. Two references come from the training repository:

* ``training``: the training checkpoint through its chat loader
  (``load_model_for_chat(..., packed_inference=False)``), the unpacked
  BitLinear model the trainer evaluates;
* ``training-packed``: the same packed file through the training
  repository's ``load_packed_inference_checkpoint``, on the CPU in float32
  (skip it with ``--no-packed-reference``).

Three fixed prompts (an English chat, a German chat and a tool-call prompt)
run through each reference and each engine decoder:

* the last prompt position's logits are compared (max |diff|, top-1, KL);
* the reference decodes ``--new-tokens`` greedy tokens, the engine's decoder
  is fed the same tokens (teacher forcing) and every step is compared;
* the engine then decodes greedily on its own and its tokens are compared
  with the reference's.

Precision and tolerances. Both sides use the same ternary codes and quantize
activations to INT8 per token, so they differ by floating-point rounding
only, and a rounding that moves an activation across an INT8 step boundary
carries into the following blocks:

* the engine keeps float16 attention caches, and on the torch path rounds
  single-row products to float16 (about 5e-4 relative);
* the packed file stores the group scales in float16, while the unpacked
  training model computes them in float32 (up to 2.4e-4 relative per group);
* under ``--reference-precision bf16`` (the default on CUDA, as in training)
  the training model rounds every projection output and the logits to
  bfloat16, 8 significant bits: a logit near 20 is stored in steps of 0.125.
  float32 (the default on the CPU) avoids that; on CUDA the attention and the
  scan then run on the training code's own PyTorch routes, because its fused
  attention takes only half precision.

The defaults, per reference, are a max |logit diff| of 2.0 with a near-tie
gap of 0.75 against the bf16 training model, 1.0 and 0.25 against the fp32
training model, and 0.5 and 0.1 against the training repository's packed
model, which shares the float16 scales. On a random-weight model of Mini's
shape the float32 torch decoder already differs from the one-pass forward by
0.2 at its worst logit, from INT8 boundary crossings alone, so the max |diff|
gates are sanity bounds and the top-1 and greedy checks carry the verdict. A real mismatch (a key read by the
wrong heads, a missing bias, a wrong rotary scaling) moves logits by whole
units and flips the top-1 token at confident positions. A top-1 disagreement
where the reference's own gap between its two best tokens is below the
near-tie gap is a rounding tie, not a mismatch: it is reported and does not
fail the run, and neither does a greedy divergence that starts at one.

Usage on a GPU node:

    python scripts/parity_check.py --training-repo PATH --checkpoint CKPT.pt \\
        --packed packed_inference_checkpoint.pt --device cuda --trust-checkpoint

The exit status is 0 on PASS and 1 on FAIL.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import sys
from dataclasses import dataclass, field
from pathlib import Path

INFERENCE_ROOT = Path(__file__).resolve().parents[1]

PROMPTS: tuple[tuple[str, list[dict[str, str]], bool], ...] = (
    (
        "english chat",
        [{"role": "user", "content": "Why do we have seasons on Earth? Answer in two or three sentences."}],
        False,
    ),
    (
        "german chat",
        [{"role": "user", "content": "Erkläre in zwei Sätzen, warum der Himmel tagsüber blau ist."}],
        False,
    ),
    (
        "tool call",
        [
            {"role": "system", "content": "You are Ivonar, a helpful assistant. Call a tool when it helps."},
            {"role": "user", "content": "What is 17.5 percent of 2,480? Use the calculator."},
        ],
        True,
    ),
)

DEFAULT_TOLERANCES = {"bf16": (2.0, 0.75), "fp32": (1.0, 0.25), "packed": (0.5, 0.1)}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--training-repo", required=True, type=Path, help="checkout of Ivonar_Ternary")
    parser.add_argument("--checkpoint", required=True, type=Path, help="training checkpoint (.pt) the export came from")
    parser.add_argument("--packed", required=True, type=Path, help="packed inference checkpoint exported from it")
    parser.add_argument("--device", default="cuda", help="device of the engine, and of the reference unless given")
    parser.add_argument("--reference-device", default=None, help="device of the training model (default: --device)")
    parser.add_argument(
        "--reference-precision",
        choices=("auto", "bf16", "fp32"),
        default="auto",
        help="auto is bf16 on CUDA and fp32 on the CPU",
    )
    parser.add_argument("--tokenizer", type=Path, default=None, help="tokenizer.json (default: next to --packed, "
                        "else the training repository's data/<lineup>/tokenizer.json)")
    parser.add_argument("--lineup", default=None, help="default: the packed file's lineup")
    parser.add_argument("--stage", default=None, help="default: the packed file's stage")
    parser.add_argument("--phase", default=None, help="default: the packed file's phase")
    parser.add_argument("--trust-checkpoint", action="store_true", help="passed to the training checkpoint loader")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument(
        "--backends",
        default="ternary,torch",
        help="engine decoders to check: ternary (CUDA or numba kernels) and/or torch",
    )
    parser.add_argument("--no-graph", action="store_true", help="run the engine's CUDA decoder without graphs")
    parser.add_argument("--logit-tol", type=float, default=None, help="largest |logit difference| to training")
    parser.add_argument("--tie-margin", type=float, default=None, help="top-2 gap below which top-1 may differ")
    parser.add_argument("--packed-logit-tol", type=float, default=None, help="the same against training-packed")
    parser.add_argument("--packed-tie-margin", type=float, default=None, help="the same against training-packed")
    parser.add_argument("--no-packed-reference", action="store_true", help="skip the training-packed reference")
    return parser.parse_args()


def _import_repositories(training_repo: Path) -> None:
    for path in (INFERENCE_ROOT / "src", training_repo / "src", training_repo / "scripts" / "training"):
        if not path.is_dir():
            raise SystemExit(f"[ERROR] missing directory: {path}")
        sys.path.insert(0, str(path))


@dataclass
class Comparison:
    name: str
    lines: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _margin(logits) -> float:
    top = logits.float().topk(2).values
    return float(top[0] - top[1])


def _kl(reference, candidate) -> float:
    import torch

    log_p = torch.log_softmax(reference.double(), dim=-1)
    log_q = torch.log_softmax(candidate.double(), dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum())


def _reference_route(model, device, precision: str):
    import torch

    if precision == "bf16":
        return lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    if device.type == "cuda":
        from ivonar_ternary.models.attention import MLAAttention
        from ivonar_ternary.models.mamba3 import Mamba3Block

        for module in model.modules():
            if isinstance(module, MLAAttention):
                module.backend = "torch_sdpa"
            elif isinstance(module, Mamba3Block):
                module.set_runtime_backend("torch_chunked")
    return contextlib.nullcontext


def _reference_run(model, route, ids: list[int], new_tokens: int, device) -> tuple[list, list[int]]:
    import torch

    with torch.no_grad(), route():
        logits, states = model.prefill(torch.tensor([ids], dtype=torch.long, device=device))
        steps = [logits[0].float().cpu()]
        tokens: list[int] = []
        for index in range(new_tokens):
            token = int(steps[-1].argmax())
            tokens.append(token)
            if index + 1 == new_tokens:
                break
            logits, states, _ = model.forward_step(torch.tensor([token], dtype=torch.long, device=device), states)
            steps.append(logits[0].float().cpu())
    return steps, tokens


def _engine_forced(decoder, ids: list[int], tokens: list[int]) -> list:
    import torch

    with torch.no_grad():
        steps = [decoder.prefill(torch.tensor([ids], device=decoder.device))[0].float().cpu().clone()]
        for token in tokens[:-1]:
            steps.append(decoder.step(torch.tensor([token], device=decoder.device))[0].float().cpu().clone())
    return steps


def _engine_greedy(decoder, ids: list[int], new_tokens: int) -> list[int]:
    import torch

    with torch.no_grad():
        logits = decoder.prefill(torch.tensor([ids], device=decoder.device))[0]
        tokens: list[int] = []
        for index in range(new_tokens):
            token = int(logits.argmax())
            tokens.append(token)
            if index + 1 == new_tokens:
                break
            logits = decoder.step(torch.tensor([token], device=decoder.device))[0]
    return tokens


def _compare_prompt(
    name: str,
    ids: list[int],
    reference_steps: list,
    reference_tokens: list[int],
    decoder,
    tokenizer,
    logit_tol: float,
    tie_margin: float,
) -> Comparison:
    result = Comparison(name)
    forced = _engine_forced(decoder, ids, reference_tokens)
    greedy = _engine_greedy(decoder, ids, len(reference_tokens))

    first_ref, first_engine = reference_steps[0], forced[0]
    diff = float((first_ref - first_engine).abs().max())
    margin = _margin(first_ref)
    agree = int(first_ref.argmax()) == int(first_engine.argmax())
    result.lines.append(
        f"  last prompt position: max |diff| {diff:.4f}, top-1 {'agree' if agree else 'DIFFER'} "
        f"(reference gap {margin:.3f}), KL {_kl(first_ref, first_engine):.2e}"
    )
    if diff > logit_tol:
        result.failures.append(f"last prompt position: max |diff| {diff:.4f} > {logit_tol}")
    if not agree:
        if margin >= tie_margin:
            result.failures.append(f"last prompt position: top-1 differs at a reference gap of {margin:.3f}")
        else:
            result.notes.append(f"last prompt position: top-1 differs at a near-tie (gap {margin:.3f})")

    diffs = [float((r - e).abs().max()) for r, e in zip(reference_steps, forced)]
    kls = [_kl(r, e) for r, e in zip(reference_steps, forced)]
    confident = [i for i, r in enumerate(reference_steps) if _margin(r) >= tie_margin]
    disagreements = [i for i, (r, e) in enumerate(zip(reference_steps, forced)) if int(r.argmax()) != int(e.argmax())]
    hard = [i for i in disagreements if i in confident]
    result.lines.append(
        f"  teacher-forced over {len(forced)} positions: max |diff| {max(diffs):.4f}, mean of maxima "
        f"{sum(diffs) / len(diffs):.4f}, max KL {max(kls):.2e}, top-1 agree "
        f"{len(forced) - len(disagreements)}/{len(forced)} ({len(confident)} confident positions)"
    )
    if max(diffs) > logit_tol:
        worst = max(range(len(diffs)), key=diffs.__getitem__)
        result.failures.append(f"teacher-forced: max |diff| {diffs[worst]:.4f} > {logit_tol} at position {worst}")
    if hard:
        result.failures.append(f"teacher-forced: top-1 differs at confident positions {hard}")
    elif disagreements:
        result.notes.append(f"teacher-forced: top-1 differs only at near-ties {disagreements}")

    same = 0
    while same < len(greedy) and greedy[same] == reference_tokens[same]:
        same += 1
    if same == len(reference_tokens):
        result.lines.append(f"  greedy {len(reference_tokens)} tokens: identical")
    else:
        gap = _margin(reference_steps[same])
        verdict = "near-tie" if gap < tie_margin else "MISMATCH"
        result.lines.append(
            f"  greedy {len(reference_tokens)} tokens: first {same} identical, diverge at {same} "
            f"(reference gap {gap:.3f}, {verdict})"
        )
        if gap >= tie_margin:
            result.failures.append(f"greedy: diverges at token {same} where the reference gap is {gap:.3f}")
        else:
            result.notes.append(f"greedy: diverges at token {same}, a near-tie (gap {gap:.3f})")
    result.lines.append(f"  reference: {tokenizer.decode(reference_tokens)!r}")
    result.lines.append(f"  engine:    {tokenizer.decode(greedy)!r}")
    return result


def main() -> int:
    args = _parse_args()
    training_repo = args.training_repo.resolve()
    _import_repositories(training_repo)

    import torch

    try:
        from ivonar_inference.engine import Engine
    except ImportError as exc:
        raise SystemExit(
            f"[ERROR] cannot import ivonar_inference ({exc}); install its dependencies, for example "
            f"pip install --user -e {INFERENCE_ROOT}"
        ) from exc
    from ivonar_inference.loader import load_model
    from ivonar_inference.tokenizer import TernaryTokenizer, format_chat_messages, tokenizer_file_sha256
    from ivonar_inference.tools import CALCULATOR_DEFINITION, tool_line
    from ivonar_ternary.tokenization import TernaryTokenizer as TrainingTokenizer
    from ivonar_ternary.tokenization.tokenizer import format_chat_prompt
    from ivonar_ternary.training.generation import load_model_for_chat

    if args.new_tokens <= 0:
        raise SystemExit("[ERROR] --new-tokens must be positive")
    device = torch.device(args.device)
    reference_device = torch.device(args.reference_device or args.device)
    precision = args.reference_precision
    if precision == "auto":
        precision = "bf16" if reference_device.type == "cuda" else "fp32"
    logit_tol, tie_margin = DEFAULT_TOLERANCES[precision]
    logit_tol = args.logit_tol if args.logit_tol is not None else logit_tol
    tie_margin = args.tie_margin if args.tie_margin is not None else tie_margin
    packed_tol, packed_tie = DEFAULT_TOLERANCES["packed"]
    packed_tol = args.packed_logit_tol if args.packed_logit_tol is not None else packed_tol
    packed_tie = args.packed_tie_margin if args.packed_tie_margin is not None else packed_tie
    backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    if not backends or any(item not in {"ternary", "torch"} for item in backends):
        raise SystemExit("[ERROR] --backends takes ternary and/or torch")

    packed = load_model(args.packed, device="cpu", materialize=False)
    config = packed.config
    lineup = (args.lineup or packed.lineup or config.name).lower()
    stage = (args.stage or packed.stage or "raw").lower()
    phase = (args.phase or packed.phase or "base").lower()
    print(f"packed file: {args.packed}")
    print(
        f"  {config.name} architecture {config.architecture_version}, {config.num_layers} layers, "
        f"{config.num_heads} heads sharing {config.rope_keys} rotary keys, draft head "
        f"{'present (checked, not used for decoding)' if config.draft_depth else 'absent'}, "
        f"context {config.seq_len}, rotary scaling {config.longrope_scaling}"
    )
    print(f"  lineup {lineup}, stage {stage}, phase {phase}, step {packed.step}")
    del packed
    gc.collect()

    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        sibling = args.packed.resolve().parent / "tokenizer.json"
        if sibling.is_file():
            tokenizer_path = sibling
        else:
            from training_utils import default_tokenizer_path

            tokenizer_path = default_tokenizer_path(training_repo, lineup)
    if not tokenizer_path.is_file():
        raise SystemExit(f"[ERROR] tokenizer not found: {tokenizer_path}; pass --tokenizer")
    tokenizer_sha256 = tokenizer_file_sha256(tokenizer_path)
    tokenizer = TernaryTokenizer.load(tokenizer_path)
    training_tokenizer = TrainingTokenizer.load(tokenizer_path)
    print(f"tokenizer: {tokenizer_path} (sha256 {tokenizer_sha256[:16]})")

    failures: list[str] = []
    prompts: list[tuple[str, list[int]]] = []
    for name, messages, with_tools in PROMPTS:
        tools = [tool_line(CALCULATOR_DEFINITION)] if with_tools else []
        text = format_chat_messages(messages, tools=tools)
        ids = tokenizer.encode(text)
        if training_tokenizer.encode(text) != ids:
            failures.append(f"{name}: the two tokenizers encode the prompt differently")
        if not with_tools and len(messages) == 1 and format_chat_prompt(messages[0]["content"]) != text:
            failures.append(f"{name}: the chat format differs from the training repository's format_chat_prompt")
        if len(ids) + args.new_tokens > config.seq_len:
            raise SystemExit(f"[ERROR] {name}: prompt and answer exceed the model context")
        prompts.append((name, ids))
        print(f"prompt {name!r}: {len(ids)} tokens")

    references: dict[str, tuple[dict[str, tuple[list, list[int]]], float, float]] = {}
    print(f"reference training: training checkpoint on {reference_device}, {precision}")
    model, _, loaded_path = load_model_for_chat(
        training_repo / "checkpoints",
        lineup,
        stage,
        phase,
        checkpoint=str(args.checkpoint),
        device=str(reference_device),
        trust_checkpoint=args.trust_checkpoint,
        packed_inference=False,
        expected_tokenizer_sha256=tokenizer_sha256,
    )
    model = model.to(reference_device).eval()
    route = _reference_route(model, reference_device, precision)
    runs = {name: _reference_run(model, route, ids, args.new_tokens, reference_device) for name, ids in prompts}
    references["training"] = (runs, logit_tol, tie_margin)
    print(f"  loaded {loaded_path}")
    del model
    gc.collect()
    if reference_device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.no_packed_reference:
        from ivonar_ternary.inference import load_packed_inference_checkpoint

        print("reference training-packed: the packed file through the training repository, cpu, fp32")
        bundle = load_packed_inference_checkpoint(
            args.packed, device="cpu", expected_tokenizer_sha256=tokenizer_sha256
        )
        model = bundle.model.eval()
        cpu = torch.device("cpu")
        runs = {name: _reference_run(model, contextlib.nullcontext, ids, args.new_tokens, cpu) for name, ids in prompts}
        references["training-packed"] = (runs, packed_tol, packed_tie)
        del model, bundle
        gc.collect()

    for reference, (_, tolerance, tie) in references.items():
        print(f"tolerances against {reference}: max |logit diff| {tolerance}, near-tie gap {tie}")
    for backend in backends:
        engine = Engine.load(
            args.packed,
            tokenizer_path=tokenizer_path,
            device=str(device),
            graph=not args.no_graph,
            kernels=backend == "ternary",
        )
        served = f"{engine.info.backend} decoder ({type(engine.decoder).__name__}), graph {engine.info.graph}"
        print(f"\nengine on {device}, requested {backend}: {served}")
        for note in engine.info.notes:
            print(f"  note: {note}")
        if engine.info.backend != backend:
            failures.append(f"{backend}: the engine fell back to the {engine.info.backend} decoder")
        for reference, (runs, tolerance, tie) in references.items():
            for name, ids in prompts:
                steps, tokens = runs[name]
                comparison = _compare_prompt(name, ids, steps, tokens, engine.decoder, tokenizer, tolerance, tie)
                print(f"[{backend} vs {reference}] {name}")
                for line in comparison.lines:
                    print(line)
                for note in comparison.notes:
                    print(f"  note: {note}")
                for failure in comparison.failures:
                    print(f"  FAIL: {failure}")
                failures.extend(f"{backend} vs {reference} / {name}: {failure}" for failure in comparison.failures)
        del engine
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        print("PARITY: FAIL")
        return 1
    print("PARITY: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
