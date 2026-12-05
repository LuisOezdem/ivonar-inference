"""Score a model's tool calling through the inference engine.

Runs every case of a JSONL file (the cluster's ``tool_heldout.jsonl`` works
as it is) through the same prompt rendering, call parsing and tool loop the
server uses, and reports format validity, strict-JSON rate, name and
exact-match rates, no-call accuracy, recovery after tool errors and
final-answer accuracy.

A case is one JSON object per line:

``id``
    A name for the case; the line number when missing.
``messages``
    The conversation, in the chat roles (``system``, ``user``, ``assistant``,
    ``tool``).
``system``
    Optional system text placed before the messages. Tool definitions in it,
    one JSON object per line under ``XML tools:``, declare the tools, as in
    the training data and the cluster's ``tool_heldout.jsonl``.
``tools``
    Optional OpenAI tool definitions; they are listed in the system turn the
    way the API lists a client's tools.
``expected_tool_calls`` (or ``expected``)
    The calls the first answer should make, as ``{"name", "arguments"}``
    objects, in any order. An empty list expects an answer without a call.
``builtin_tools``
    Built-in tools that run on the server for this case, such as
    ``["calculator"]``; the answer then runs through the whole tool loop.
``answer``
    The expected final answer of a case with built-in tools; the last
    number of the answer, or else its text, must match it.

Every declared tool that is not built in goes back to the caller, so the
answer ends at its first valid call. A call the engine cannot use (an
undeclared tool, a missing argument, unreadable JSON) goes back to the
model as an error turn, so ``exact_match`` measures the calls after that
recovery and ``first_exact_match`` the calls of the first round.

Example on a GPU node:

    python scripts/tool_eval.py --model /path/to/packed_inference_checkpoint.pt \\
        --data /path/to/tool_heldout.jsonl --device cuda --out results/tool_eval

Without ``--data`` the small built-in case set next to this script runs.
Decoding is greedy (``--top-k 1``) unless ``--chat-sampling`` asks for the
chat page's sampling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ivonar_inference.engine import Engine, GenerationSettings
from ivonar_inference.tool_eval import evaluate, load_cases
from ivonar_inference.tools import ToolConfig

SAMPLE = Path(__file__).resolve().parent / "tool_eval_cases.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Packed inference checkpoint (.pt) or its folder.")
    parser.add_argument("--tokenizer", help="tokenizer.json; defaults to the file next to the model.")
    parser.add_argument("--data", default=str(SAMPLE), help="JSONL file of tool cases.")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N or cpu.")
    parser.add_argument("--limit", type=int, help="Score only the first N cases.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2, help="Tool rounds per answer, including recovery after errors.")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    parser.add_argument(
        "--chat-sampling",
        action="store_true",
        help="Sample as the chat page does (temperature 0.7, top-k 40, repetition penalty 1.1).",
    )
    parser.add_argument("--no-kernels", action="store_true", help="Use the torch decoder instead of the ternary kernels.")
    parser.add_argument("--no-graph", action="store_true", help="Run the decode step without CUDA graphs.")
    parser.add_argument("--out", help="Folder for summary.json and cases.jsonl.")
    parser.add_argument("--quiet", action="store_true", help="Print only the summary.")
    args = parser.parse_args(argv)

    model = Path(args.model)
    if model.is_dir():
        found = sorted(model.glob("*.pt"))
        if not found:
            parser.error(f"no .pt file in {model}")
        model = found[0]
    settings = GenerationSettings(
        max_tokens=args.max_tokens,
        temperature=0.7 if args.chat_sampling else args.temperature,
        top_k=40 if args.chat_sampling else args.top_k,
        repetition_penalty=1.1 if args.chat_sampling else args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram,
    )
    cases = load_cases(args.data, args.limit)
    print(f"[INFO] {len(cases)} cases from {args.data}", flush=True)
    engine = Engine.load(
        model,
        tokenizer_path=args.tokenizer,
        device=args.device,
        model_id=model.parent.name,
        graph=not args.no_graph,
        kernels=not args.no_kernels,
    )
    print(f"[INFO] {model} on {engine.info.device}, backend {engine.info.backend}, context {engine.info.context_tokens}", flush=True)

    def progress(done: int, total: int, record) -> None:
        if args.quiet:
            return
        verdict = "exact" if record.exact_match else "no-call ok" if record.no_call_correct else "miss"
        if record.answer_correct is not None:
            verdict += ", answer " + ("ok" if record.answer_correct else "wrong")
        if record.error:
            verdict = "failed: " + record.error
        print(f"[{done}/{total}] {record.id}: {verdict} ({record.rounds} rounds, {record.completion_tokens} tokens)", flush=True)

    records, summary = evaluate(engine, cases, settings, ToolConfig(calculator=True), args.rounds, progress)
    summary = {"model": str(model), "data": str(args.data), "settings": settings.__dict__ | {"stop": list(settings.stop)}, **summary}
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        with (out / "cases.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
        print(f"[INFO] wrote {out / 'summary.json'} and {out / 'cases.jsonl'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
