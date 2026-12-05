from __future__ import annotations

import gc
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .clock import BASE_SYSTEM, DATE_LINE, DEFAULT_SYSTEM, without_date
from .decoder import DEFAULT_CACHE_MODE
from .engine import Engine, GenerationSettings, changed_settings
from .paths import available_models, model_name, resolve_model_path

__all__ = ["BASE_SYSTEM", "DATE_LINE", "DEFAULT_SYSTEM", "ModelEntry", "ModelRegistry", "default_system"]


def default_system(date: bool = True) -> str:
    return DEFAULT_SYSTEM if date else BASE_SYSTEM


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: Path
    loaded: bool

    def as_dict(self) -> dict[str, object]:
        return {"name": self.name, "path": str(self.path), "loaded": self.loaded}


class ModelRegistry:
    def __init__(
        self,
        current: Engine | None = None,
        current_path: Path | None = None,
        root: Path | None = None,
        device: str = "cpu",
        graph: bool = True,
        defaults: GenerationSettings | None = None,
        system: str | None = None,
        kernels: bool = True,
        loader: Callable[..., Engine] | None = None,
        speculative: bool = True,
        cache_mode: str = DEFAULT_CACHE_MODE,
        date: bool = True,
        chosen: Iterable[str] | None = None,
    ) -> None:
        self.root = Path.cwd() if root is None else Path(root)
        self.device = device
        self.graph = graph
        self.kernels = kernels
        self.speculative = speculative
        self.cache_mode = cache_mode
        self.defaults = defaults or (current.defaults if current is not None else GenerationSettings())
        if chosen is not None:
            self.chosen = frozenset(chosen)
        else:
            self.chosen = changed_settings(defaults) if defaults is not None else frozenset()
        self.date = date
        text = default_system(date) if system is None else system
        self.system = text if date else without_date(text)
        self.notes: list[str] = []
        self._engine = current
        self._path = None if current_path is None else Path(current_path)
        self._tokenizer: Path | str | None = None
        self._loader = loader or Engine.load
        self._lock = threading.Lock()

    @property
    def engine(self) -> Engine | None:
        return self._engine

    @property
    def ready(self) -> bool:
        return self._engine is not None

    @property
    def current(self) -> str | None:
        return None if self._path is None else self._name_of(self._path)

    def _name_of(self, path: Path) -> str:
        return model_name(path, self.root)

    def installed(self) -> bool:
        return bool(available_models(self.root))

    def entries(self) -> list[ModelEntry]:
        found: dict[str, Path] = {}
        for path in available_models(self.root):
            found.setdefault(self._name_of(path), path)
        current = self.current
        if current is not None and self._path is not None:
            found.setdefault(current, self._path)
        return [ModelEntry(name, path, name == current) for name, path in sorted(found.items())]

    def load(self, target: Path, tokenizer_path: Path | str | None = None) -> Engine:
        target = Path(target)
        with self._lock:
            if self._engine is not None and self._path == target:
                return self._engine
            previous, previous_tokenizer = self._path, self._tokenizer
            self._engine = None
            self._path = None
            _release_memory()
            try:
                engine = self._load_on_device(target, tokenizer_path)
            except Exception:
                _release_memory()
                if previous is not None:
                    try:
                        self._engine = self._load_on_device(previous, previous_tokenizer)
                        self._path = previous
                    except Exception:
                        _release_memory()
                raise
            self._engine = engine
            self._path = target
            self._tokenizer = tokenizer_path
            return engine

    def load_first(self, preferred: Path | str | None = None) -> Engine:
        return self.load(resolve_model_path(preferred, root=self.root))

    def switch(self, name: str) -> Engine:
        return self.load(resolve_model_path(name, root=self.root))

    def choose(self, values: Mapping[str, object], recommended: GenerationSettings | None = None) -> None:
        self.defaults = replace(self.defaults, **values)
        kept = set(self.chosen)
        for name, value in values.items():
            if recommended is not None and getattr(recommended, name) == value:
                kept.discard(name)
            else:
                kept.add(name)
        self.chosen = frozenset(kept)

    def _load_on_device(self, target: Path, tokenizer_path: Path | str | None) -> Engine:
        options = {
            "tokenizer_path": tokenizer_path,
            "model_id": self._name_of(target),
            "defaults": self.defaults,
            "chosen": self.chosen,
            "graph": self.graph,
            "kernels": self.kernels,
            "speculative": self.speculative,
            "cache_mode": self.cache_mode,
        }
        try:
            return self._loader(target, device=self.device, **options)
        except Exception as exc:
            if torch.device(self.device).type == "cpu":
                raise
            failure = exc
        _release_memory()
        engine = self._loader(target, device="cpu", **options)
        self.notes.append(f"{self.device} did not work ({type(failure).__name__}: {failure}); running on the CPU")
        self.device = "cpu"
        return engine


def _release_memory() -> None:
    gc.collect()
    try:
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        pass
