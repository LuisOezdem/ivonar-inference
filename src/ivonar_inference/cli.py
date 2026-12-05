from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import replace
from pathlib import Path

from .bench import DEFAULT_PROMPT
from .clock import fill_date
from .decoder import CACHE_MODES, DEFAULT_CACHE_MODE
from .download import DEFAULT_MODEL, DEFAULT_SIZE_MB, DEFAULT_TITLE, PullJob, pull_model
from .engine import MINI_DEFAULTS, Engine, GenerationSettings, ToolCallsEvent, ToolResultEvent
from .loader import pick_device, resolve_device
from .paths import available_models, ivonar_home, resolve_model_path, user_models_dir
from .registry import ModelRegistry
from .tools import ToolConfig, Toolbox, VisibleText

PORT_ATTEMPTS = 20


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        help="Model file, a folder holding one, or the name of an installed model. "
        "Without it an installed Ivonar Mini is used, otherwise the first installed model.",
    )
    parser.add_argument("--tokenizer", help="tokenizer.json; defaults to the file next to the model.")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda.")
    parser.add_argument(
        "--no-graph",
        action="store_true",
        help="Run the decode step eagerly instead of replaying it as CUDA graphs.",
    )
    parser.add_argument(
        "--no-kernels",
        action="store_true",
        help="Use the torch decoder instead of the ternary CUDA kernels.",
    )
    parser.add_argument(
        "--no-speculation",
        action="store_true",
        help="Decode one token per step even where the model's draft head could speculate.",
    )
    _add_cache_argument(parser)
    parser.add_argument(
        "--system",
        default=None,
        help="System message placed before every conversation. Pass an empty string to send none. "
        "The default names the model and ends with the current date and time.",
    )
    parser.add_argument(
        "--no-date",
        action="store_true",
        help="Leave the line with the current date and time out of the default system message.",
    )
    generic = GenerationSettings()
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"Answer tokens (default {MINI_DEFAULTS.max_tokens} for Ivonar Mini, {generic.max_tokens} for other models).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"Sampling temperature (default {MINI_DEFAULTS.temperature} for Ivonar Mini, {generic.temperature} for other models).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=f"Sample from the k likeliest tokens (default {MINI_DEFAULTS.top_k} for Ivonar Mini, which answers "
        f"greedily so the temperature has no effect until top-k is raised; {generic.top_k} for other models).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help=f"Default {MINI_DEFAULTS.repetition_penalty} for Ivonar Mini, {generic.repetition_penalty} for other models.",
    )
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=None,
        help="Forbid any run of this many tokens from appearing twice in an answer; 0, the default, turns it off.",
    )


def _add_tool_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-calculator", action="store_true", help="Do not offer the calculator tool to the model.")
    parser.add_argument(
        "--no-datetime",
        action="store_true",
        help="Do not offer the get_current_datetime tool to the model.",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=_rounds,
        default=ToolConfig.max_rounds,
        help=f"Rounds of tool calls one answer may run before it must answer (default {ToolConfig.max_rounds}).",
    )


def _tool_config(args: argparse.Namespace) -> ToolConfig:
    return ToolConfig(calculator=not args.no_calculator, clock=not args.no_datetime, max_rounds=args.max_tool_rounds)


def _print_tools(tools: ToolConfig) -> None:
    enabled = ", ".join(tools.enabled()) or "none"
    print(f"[INFO] Tools: {enabled}", flush=True)


def _rounds(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("the number of tool rounds cannot be negative")
    return value


def _add_cache_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-mode",
        choices=CACHE_MODES,
        default=DEFAULT_CACHE_MODE,
        help="What the GPU kernels cache per position: latent keeps the INT8 latent and the float16 rotary keys, "
        "latent8 also keeps the rotary keys as INT8 codes with float16 group scales, "
        "full keeps every head's key and value.",
    )


_SETTING_FLAGS = {
    "max_tokens": "max_tokens",
    "temperature": "temperature",
    "top_k": "top_k",
    "repetition_penalty": "repetition_penalty",
    "no_repeat_ngram_size": "no_repeat_ngram",
}


def _given_settings(args: argparse.Namespace) -> dict[str, object]:
    values = {name: getattr(args, flag, None) for name, flag in _SETTING_FLAGS.items()}
    return {name: value for name, value in values.items() if value is not None}


def _settings(args: argparse.Namespace) -> GenerationSettings:
    return replace(GenerationSettings(), **_given_settings(args))


def _registry(args: argparse.Namespace) -> tuple[ModelRegistry, str | None]:
    device, note = pick_device(args.device)
    registry = ModelRegistry(
        device=device,
        graph=not args.no_graph,
        defaults=_settings(args),
        chosen=_given_settings(args),
        system=args.system,
        kernels=not args.no_kernels,
        speculative=not getattr(args, "no_speculation", False),
        cache_mode=getattr(args, "cache_mode", DEFAULT_CACHE_MODE),
        date=not getattr(args, "no_date", False),
    )
    if note:
        registry.notes.append(note)
    if not (args.model or registry.installed()):
        return registry, None
    try:
        registry.load(resolve_model_path(args.model), tokenizer_path=args.tokenizer)
    except Exception as exc:
        if args.model:
            raise
        return registry, str(exc) or type(exc).__name__
    _report(registry)
    return registry, None


def _report(registry: ModelRegistry) -> None:
    engine = registry.engine
    if engine is None:
        return
    info = engine.info
    for note in registry.notes:
        print(f"[WARN] {note}", flush=True)
    print(
        f"[INFO] {registry.current}: stage={info.stage} step={info.step} context={info.context_tokens} "
        f"device={info.device} backend={info.backend} graph={info.graph} speculative={info.speculative} "
        f"cache={info.cache_mode}",
        flush=True,
    )
    for note in info.notes:
        print(f"[WARN] {note}", flush=True)
    if info.cache_note:
        print(f"[INFO] {info.cache_note}", flush=True)
    others = [entry.name for entry in registry.entries() if not entry.loaded]
    if others:
        print(f"[INFO] also installed: {', '.join(others)} (switch with /model, or in the app)", flush=True)


def _download(name: str = DEFAULT_MODEL, repo: str | None = None) -> Path:
    live = sys.stdout.isatty()
    shown = DEFAULT_TITLE if name == DEFAULT_MODEL and repo is None else name
    print(f"[INFO] Downloading {shown} from Hugging Face into {user_models_dir()}", flush=True)

    fetched = False

    def show(file: str, done: int, total: int) -> None:
        nonlocal fetched
        fetched = True
        if live:
            amount = f"{done / 1e6:5.1f} of {total / 1e6:.1f} MB" if total else f"{done / 1e6:5.1f} MB"
            print(f"\r  {amount}", end="", flush=True)

    folder = pull_model(name, repo=repo, progress=show)
    if live and fetched:
        print(flush=True)
    if fetched:
        print(f"[INFO] Saved to {folder}", flush=True)
    else:
        print(f"[INFO] Already up to date in {folder}; every file matches its published checksum", flush=True)
    return folder


def _free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + PORT_ATTEMPTS):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port between {preferred} and {preferred + PORT_ATTEMPTS - 1}")


def _open_when_ready(url: str) -> None:
    def wait_and_open() -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "health", timeout=1):
                    break
            except OSError:
                time.sleep(0.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=wait_and_open, name="ivonar-browser", daemon=True).start()


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app
    from .store import ChatStore

    tools = _tool_config(args)
    registry, failure = _registry(args)
    store = ChatStore(args.data_dir)
    pull = PullJob(installed=registry.installed, load=registry.load_first)
    if failure:
        print(f"[WARN] The installed model could not be loaded: {failure}", flush=True)
        pull.fail(failure)
    app = create_app(
        registry.engine, default_system=registry.system, store=store, registry=registry, pull=pull, tools=tools
    )
    port = _free_port(args.host, args.port)
    shown = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{shown}:{port}/"
    if port != args.port:
        print(f"[INFO] Port {args.port} is busy, using {port}", flush=True)
    if not registry.ready and not failure:
        print(
            f"[INFO] No model is installed yet; the page offers to download {DEFAULT_TITLE} "
            f"(about {DEFAULT_SIZE_MB} MB)",
            flush=True,
        )
    _print_tools(tools)
    print(f"[INFO] Ivonar is running at {url} (API under /v1, chats in {store.root}); press Ctrl+C to stop", flush=True)
    if not args.no_browser:
        _open_when_ready(url)
    uvicorn.run(app, host=args.host, port=port, log_level="warning")
    return 0


_HELP = """commands:
  /help              show this list
  /new               start a new conversation
  /system [text]     show or set the system message, /system off removes it
  /models            list the installed models
  /model <name>      switch to another model
  /set k=v ...       change temperature, top_k, max_tokens, repetition_penalty, no_repeat_ngram_size
  /stats             show the current settings
  /exit              quit"""

_SETUP_HELP = f"""commands:
  /download          download {DEFAULT_TITLE} (about {DEFAULT_SIZE_MB} MB) and start chatting
  /exit              quit"""


def _apply_set(engine: Engine, assignments: list[str]) -> str:
    fields = {
        "temperature": float,
        "top_k": int,
        "max_tokens": int,
        "repetition_penalty": float,
        "no_repeat_ngram_size": int,
    }
    values = {}
    for item in assignments:
        key, _, raw = item.partition("=")
        key = key.strip()
        if key not in fields or not raw:
            return f"unknown setting: {item}"
        try:
            values[key] = fields[key](raw)
        except ValueError:
            return f"{key} needs a {fields[key].__name__} value"
    try:
        engine.defaults = GenerationSettings(**{**vars_of(engine.defaults), **values}).validated(
            engine.info.context_tokens
        )
    except ValueError as exc:
        return str(exc)
    return _settings_line(engine)


def vars_of(settings: GenerationSettings) -> dict[str, object]:
    return {
        "max_tokens": settings.max_tokens,
        "temperature": settings.temperature,
        "top_k": settings.top_k,
        "repetition_penalty": settings.repetition_penalty,
        "stop": settings.stop,
        "no_repeat_ngram_size": settings.no_repeat_ngram_size,
    }


def _settings_line(engine: Engine) -> str:
    settings = engine.defaults
    return (
        f"max_tokens={settings.max_tokens} temperature={settings.temperature} "
        f"top_k={settings.top_k} repetition_penalty={settings.repetition_penalty} "
        f"no_repeat_ngram_size={settings.no_repeat_ngram_size}"
    )


def _repair_input(text: str) -> str:
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        raw = text.encode("utf-8", "surrogateescape")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def _read_line() -> str | None:
    try:
        return _repair_input(input("\nuser> ")).strip()
    except (EOFError, KeyboardInterrupt):
        print(flush=True)
        return None


def _load_model(registry: ModelRegistry, folder: Path | None = None) -> bool:
    print("[INFO] Preparing the model; the first start also compiles the GPU kernels", flush=True)
    try:
        registry.load_first(folder)
    except Exception as exc:
        print(f"[ERROR] {exc}", flush=True)
        return False
    _report(registry)
    return True


def _setup_chat(registry: ModelRegistry) -> tuple[bool, str | None]:
    print(
        f"[INFO] No model is installed yet. Type /download to get {DEFAULT_TITLE} "
        f"(about {DEFAULT_SIZE_MB} MB), or copy a model folder into {user_models_dir()}.",
        flush=True,
    )
    while True:
        line = _read_line()
        if line is None or line in {"/exit", "/quit"}:
            return False, None
        if line == "/help":
            print(_SETUP_HELP, flush=True)
        elif line != "/download" and registry.installed():
            if _load_model(registry):
                return True, line if line and not line.startswith("/") else None
        elif line == "/download":
            try:
                folder = _download()
            except KeyboardInterrupt:
                print("\n[INFO] Download stopped; type /download to continue where it left off.", flush=True)
                continue
            except (RuntimeError, OSError, ValueError) as exc:
                print(f"\n[ERROR] {exc}", flush=True)
                continue
            if _load_model(registry, folder):
                return True, None
        elif line:
            print(f"[INFO] There is no model yet; type /download, or copy a model folder into {user_models_dir()}.", flush=True)


def _fits(engine: Engine, messages: list[dict[str, str]], toolbox: Toolbox) -> bool:
    try:
        engine.fit_messages(
            messages, engine.defaults.validated(engine.info.context_tokens), toolbox.lines
        )
    except ValueError:
        return False
    return True


def _answer_in_terminal(engine: Engine, messages: list[dict[str, str]], toolbox: Toolbox | None) -> str:
    visible = VisibleText()
    for item in engine.run(messages, None, toolbox):
        if isinstance(item, str):
            shown = visible.feed(item) if toolbox is not None else visible.add(item)
        elif isinstance(item, ToolCallsEvent):
            shown = visible.next_round()
            print(shown, end="", flush=True)
            shown = ""
            for call in item.calls:
                detail = call.error or json.dumps(dict(call.arguments), ensure_ascii=False)
                print(f"\n[tool] {call.name or '?'} {detail}", flush=True)
        elif isinstance(item, ToolResultEvent):
            shown = ""
            print(f"[tool] -> {item.content[:300]}", flush=True)
        else:
            continue
        if shown:
            print(shown, end="", flush=True)
    rest = visible.next_round()
    if rest:
        print(rest, end="", flush=True)
    final = engine.last_generation.final_answer
    if final is not None:
        print(visible.add(final), end="", flush=True)
    return visible.shown.strip()


def _chat(args: argparse.Namespace) -> int:
    tools = _tool_config(args)
    registry, failure = _registry(args)
    if failure:
        print(f"[ERROR] The installed model could not be loaded: {failure}", flush=True)
    pending = None
    if not registry.ready:
        loaded, pending = _setup_chat(registry)
        if not loaded:
            return 0
    system = registry.system
    _print_tools(tools)
    turns: list[dict[str, str]] = []
    print("[INFO] Type a message, /help lists the commands.", flush=True)
    while True:
        line, pending = (pending, None) if pending else (_read_line(), None)
        if line is None:
            return 0
        if not line:
            continue
        if line.startswith("/"):
            command, _, rest = line.partition(" ")
            rest = rest.strip()
            if command in {"/exit", "/quit"}:
                return 0
            if command == "/help":
                print(_HELP, flush=True)
            elif command == "/new":
                turns = []
                print("[INFO] New conversation.", flush=True)
            elif command == "/system":
                if not rest:
                    print(f"[INFO] system: {fill_date(system) or '(none)'}", flush=True)
                elif rest == "off":
                    system = ""
                    print("[INFO] System message removed.", flush=True)
                else:
                    system = rest
                    print("[INFO] System message set.", flush=True)
            elif command == "/models":
                for entry in registry.entries():
                    print(f"  {'*' if entry.loaded else ' '} {entry.name}", flush=True)
            elif command == "/model":
                if not rest:
                    print("[INFO] usage: /model <name>", flush=True)
                    continue
                if rest == registry.current:
                    print(f"[INFO] Already using {rest}.", flush=True)
                    continue
                try:
                    registry.switch(rest)
                except Exception as exc:
                    print(f"[ERROR] {exc}", flush=True)
                    if not registry.ready:
                        return 1
                    print(f"[INFO] Still on {registry.current}.", flush=True)
                    continue
                turns = []
                _report(registry)
                print("[INFO] New conversation on the new model.", flush=True)
            elif command == "/set":
                print(f"[INFO] {_apply_set(registry.engine, rest.split())}", flush=True)
            elif command == "/stats":
                print(f"[INFO] {registry.current}: {_settings_line(registry.engine)}", flush=True)
            elif command == "/download":
                print("[INFO] A model is already installed; 'ivonar pull <name>' downloads others.", flush=True)
            else:
                print("[INFO] unknown command, /help lists them", flush=True)
            continue

        engine = registry.engine
        messages = ([{"role": "system", "content": system}] if system.strip() else []) + [
            *turns,
            {"role": "user", "content": line},
        ]
        print("\nassistant> ", end="", flush=True)
        toolbox = tools.toolbox() if tools.enabled() else None
        if toolbox is not None and not _fits(engine, messages, toolbox):
            toolbox = None
        try:
            answer = _answer_in_terminal(engine, messages, toolbox)
        except KeyboardInterrupt:
            print("\n[INFO] Answer stopped.", flush=True)
            continue
        except (RuntimeError, ValueError, MemoryError) as exc:
            print(f"\n[ERROR] {exc}", flush=True)
            continue
        result = engine.last_generation
        answered = result.turns if toolbox is not None and result.turns else [{"role": "assistant", "content": answer}]
        turns.extend([{"role": "user", "content": line}, *answered])
        used = result.prompt_tokens + result.completion_tokens
        note = f" dropped_turns={result.dropped_messages}" if result.dropped_messages else ""
        print(
            f"\n[INFO] tokens={result.completion_tokens} seconds={result.seconds:.2f} "
            f"first_token_ms={result.first_token_seconds * 1000:.0f} decode_tokens_per_s={result.decode_tokens_per_second:.0f} "
            f"tokens_per_s={result.tokens_per_second:.0f} context={used}/{engine.info.context_tokens}{note}",
            flush=True,
        )


def _verify(args: argparse.Namespace) -> int:
    from .verify import verify_model

    check = verify_model(
        resolve_model_path(args.model),
        tokenizer_path=args.tokenizer,
        device=resolve_device(args.device),
        graph=not args.no_graph,
        kernels=not args.no_kernels,
        cache_mode=args.cache_mode,
    )
    for line in check.lines():
        print(f"[INFO] {line}", flush=True)
    return 0 if check.passed else 1


def _bench(args: argparse.Namespace) -> int:
    from .bench import run_benchmark

    resolve_model_path(args.model)
    registry, failure = _registry(args)
    if failure:
        raise RuntimeError(failure)
    result = run_benchmark(registry.engine, prompt=args.prompt, tokens=args.tokens, system=registry.system or None)
    for line in result.lines():
        print(f"[INFO] {line}", flush=True)
    return 0


def _pull(args: argparse.Namespace) -> int:
    _download(args.model, repo=args.repo)
    print("[INFO] Run 'ivonar serve' for the chat page or 'ivonar chat' for the terminal.", flush=True)
    return 0


def _models(args: argparse.Namespace) -> int:
    found = available_models()
    if not found:
        print(
            "[INFO] No model is installed yet. Run 'ivonar pull', or start 'ivonar serve' and click Download.",
            flush=True,
        )
        return 1
    for path in found:
        print(f"  {path.parent.name}  ({path.parent})", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ivonar", description="Run Ivonar models locally.")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="Start the chat page and the OpenAI-compatible API.")
    _add_model_arguments(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000, help="Preferred port; the next free one is used if busy.")
    serve.add_argument("--no-browser", action="store_true", help="Do not open the chat page in a browser.")
    serve.add_argument(
        "--data-dir",
        default=str(ivonar_home() / "chats"),
        help="Directory that keeps the chat history of the web page.",
    )
    _add_tool_arguments(serve)
    serve.set_defaults(handler=_serve)

    chat = commands.add_parser("chat", help="Chat in the terminal.")
    _add_model_arguments(chat)
    _add_tool_arguments(chat)
    chat.set_defaults(handler=_chat)

    listing = commands.add_parser("models", help="List the installed models.")
    listing.set_defaults(handler=_models)

    pull = commands.add_parser("pull", help="Download a model release from Hugging Face.")
    pull.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="Release name on Hugging Face; by default the current Ivonar release.")
    pull.add_argument("--repo", help="Hugging Face repository; by default Ivonar/<model>.")
    pull.set_defaults(handler=_pull)

    verify = commands.add_parser(
        "verify",
        help="Compare the served decoder against the single-precision reference on a fixed answer.",
    )
    verify.add_argument("--model", help="Model file, folder, or installed model name; optional with one model.")
    verify.add_argument("--tokenizer", help="tokenizer.json; defaults to the file next to the model.")
    verify.add_argument("--device", default="auto", help="auto, cpu or cuda.")
    verify.add_argument("--no-graph", action="store_true", help="Check the eager decoder instead of the graphs.")
    verify.add_argument("--no-kernels", action="store_true", help="Check the torch decoder instead of the ternary kernels.")
    _add_cache_argument(verify)
    verify.set_defaults(handler=_verify)

    bench = commands.add_parser("bench", help="Measure prefill and decode speed of the served decoder.")
    _add_model_arguments(bench)
    bench.add_argument("--tokens", type=int, default=256, help="Decode steps to time.")
    bench.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt to time.")
    bench.set_defaults(handler=_bench)

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print(flush=True)
        return 130
    except (RuntimeError, OSError, ValueError, MemoryError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
