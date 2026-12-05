from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .attention import LatentAttention
from .config import ModelConfig
from .layers import GatedFeedForward, TokenHead, RMSNorm
from .recurrent import RecurrentMixer
from .model import DraftHead, IvonarBlock, IvonarModel
from .quantization import TernaryLinear, runtime_dtype

PACKED_FORMAT = "ivonar_packed_ternary_inference"
PACKED_SCHEMA_VERSION = 1


def _built_for(major: int, minor: int) -> bool:
    arches = torch.cuda.get_arch_list()
    if not arches:
        return True
    for arch in arches:
        kind, _, digits = arch.partition("_")
        digits = digits.rstrip("af")
        if len(digits) < 2 or not digits.isdigit():
            continue
        built = (int(digits[:-1]), int(digits[-1]))
        if kind == "sm" and built[0] == major and built[1] <= minor:
            return True
        if kind == "compute" and built <= (major, minor):
            return True
    return False


def _cuda_problem() -> str | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if torch.version.cuda is not None:
                major, minor = torch.cuda.get_device_capability()
                if not _built_for(major, minor):
                    return (
                        f"{torch.cuda.get_device_name()} (compute capability {major}.{minor}) "
                        "is not supported by this PyTorch build"
                    )
            probe = torch.arange(4, dtype=torch.float32, device="cuda") * 2
            if float(probe.sum().item()) != 12.0:
                return "the CUDA GPU returned wrong results"
        except Exception as exc:
            return f"the CUDA GPU did not respond ({type(exc).__name__}: {exc})"
    return None


def pick_device(requested: str = "auto") -> tuple[str, str | None]:
    if requested.strip().lower() != "auto":
        return requested, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            present = torch.cuda.is_available()
        except Exception:
            present = False
    if not present:
        return "cpu", None
    problem = _cuda_problem()
    if problem is not None:
        return "cpu", f"{problem}; running on the CPU"
    return "cuda", None


def resolve_device(requested: str = "auto") -> str:
    return pick_device(requested)[0]


@dataclass(frozen=True)
class LoadedModel:
    model: IvonarModel
    config: ModelConfig
    path: Path
    lineup: str | None
    stage: str | None
    phase: str | None
    step: int
    tokenizer_sha256: str | None


def _validate_state(state: dict[str, Any]) -> None:
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"model_state entry is not a tensor: {key}")
        if key.endswith(".packed_weight"):
            if value.dtype != torch.uint8:
                raise RuntimeError(f"packed ternary buffer must be uint8: {key}")
            flat = value.reshape(-1)
            for start in range(0, flat.numel(), 8 * 1024 * 1024):
                chunk = flat[start : start + 8 * 1024 * 1024]
                if bool((chunk & (chunk >> 1) & 0x55).any().item()):
                    raise RuntimeError(f"packed ternary buffer contains the reserved code 3: {key}")
        elif key.endswith(".weight_scales"):
            if value.dtype != torch.float16:
                raise RuntimeError(f"g128 scale buffer must be float16: {key}")
            if value.numel() and not bool(torch.isfinite(value).all().item()):
                raise RuntimeError(f"g128 scale buffer must contain only finite values: {key}")
            if value.numel() and not bool((value > 0).all().item()):
                raise RuntimeError(f"g128 scale buffer must contain only positive values: {key}")


class _StateReader:
    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        self.state = state
        self.used: set[str] = set()

    def take(self, key: str) -> torch.Tensor:
        if key not in self.state:
            raise RuntimeError(f"model_state is missing {key}")
        self.used.add(key)
        return self.state[key]

    def take_optional(self, key: str) -> torch.Tensor | None:
        if key not in self.state:
            return None
        self.used.add(key)
        return self.state[key]

    def linear(self, prefix: str, in_features: int) -> TernaryLinear:
        return TernaryLinear(
            self.take(f"{prefix}.packed_weight"),
            self.take(f"{prefix}.weight_scales"),
            in_features,
            bias=self.take_optional(f"{prefix}.bias"),
        )

    def unused(self) -> list[str]:
        return sorted(set(self.state) - self.used)


def _attention(reader: _StateReader, prefix: str, config: ModelConfig) -> LatentAttention:
    hidden = config.hidden_dim
    return LatentAttention(
        reader.linear(f"{prefix}.q_proj", hidden),
        reader.linear(f"{prefix}.kv_down_proj", hidden),
        reader.linear(f"{prefix}.k_nope_up_proj", config.latent_dim),
        reader.linear(f"{prefix}.k_rope_proj", hidden),
        reader.linear(f"{prefix}.v_up_proj", config.latent_dim),
        reader.linear(f"{prefix}.out_proj", hidden),
        num_heads=config.num_heads,
        base_context=config.base_context,
        active_context=config.seq_len,
        rope_base=config.rope_base,
        scaling_strategy=config.longrope_scaling,
        rope_keys=config.rope_keys,
    )


def _feed_forward(reader: _StateReader, prefix: str, config: ModelConfig) -> GatedFeedForward:
    hidden = config.hidden_dim
    return GatedFeedForward(
        reader.linear(f"{prefix}.gate_proj", hidden),
        reader.linear(f"{prefix}.up_proj", hidden),
        reader.linear(f"{prefix}.down_proj", config.dense_dim),
    )


DRAFT_PREFIX = "mtp."


def _draft_head(reader: _StateReader, config: ModelConfig) -> DraftHead:
    hidden = config.hidden_dim
    norms: dict[str, RMSNorm] = {}
    for name in ("hidden_norm", "embedding_norm", "final_norm", "block.mixer_norm", "block.ffn_norm"):
        key = f"{DRAFT_PREFIX}{name}.weight"
        weight = reader.take(key)
        if tuple(weight.shape) != (hidden,):
            raise RuntimeError(f"{key} has shape {tuple(weight.shape)}, expected ({hidden},)")
        norms[name] = RMSNorm(weight)
    combine = reader.linear("mtp.combine", 2 * hidden)
    if combine.out_features != hidden:
        raise RuntimeError(f"mtp.combine has {combine.out_features} outputs, expected {hidden}")
    block = IvonarBlock(
        "mla",
        norms["block.mixer_norm"],
        _attention(reader, "mtp.block.mixer", config),
        norms["block.ffn_norm"],
        _feed_forward(reader, "mtp.block.ffn", config),
    )
    return DraftHead(norms["hidden_norm"], norms["embedding_norm"], combine, block, norms["final_norm"])


def build_model(config: ModelConfig, state: dict[str, torch.Tensor]) -> IvonarModel:
    _validate_state(state)
    reader = _StateReader(state)
    hidden = config.hidden_dim
    token_io = TokenHead(reader.linear("token_io.projection", hidden))
    if token_io.vocab_size != config.vocab_size:
        raise RuntimeError(f"token weight has {token_io.vocab_size} rows, config says {config.vocab_size}")
    blocks: list[IvonarBlock] = []
    for index, kind in enumerate(config.layer_types):
        prefix = f"blocks.{index}"
        if kind == "mamba":
            mixer: RecurrentMixer | LatentAttention = RecurrentMixer(
                reader.linear(f"{prefix}.mixer.in_proj", hidden),
                reader.linear(f"{prefix}.mixer.bc_dt_proj", hidden),
                reader.linear(f"{prefix}.mixer.out_proj", hidden),
                reader.take(f"{prefix}.mixer.log_decay"),
                reader.take(f"{prefix}.mixer.theta"),
                reader.take(f"{prefix}.mixer.skip"),
                reader.take(f"{prefix}.mixer.conv_weight"),
                reader.take(f"{prefix}.mixer.conv_bias"),
                num_heads=config.num_heads,
                state_dim=config.state_dim,
            )
        else:
            mixer = _attention(reader, f"{prefix}.mixer", config)
        ffn = _feed_forward(reader, f"{prefix}.ffn", config)
        blocks.append(
            IvonarBlock(
                kind,
                RMSNorm(reader.take(f"{prefix}.mixer_norm.weight")),
                mixer,
                RMSNorm(reader.take(f"{prefix}.ffn_norm.weight")),
                ffn,
            )
        )
    final_norm = RMSNorm(reader.take("final_norm.weight"))
    has_draft = any(key.startswith(DRAFT_PREFIX) for key in state)
    if config.draft_depth > 0 and not has_draft:
        raise RuntimeError("the config names a draft head (mtp_depth=1) but model_state has no mtp entries")
    draft = None
    if has_draft:
        if config.draft_depth == 0:
            raise RuntimeError("model_state carries a draft head (mtp.*) that the config does not name")
        draft = _draft_head(reader, config)
    unused = reader.unused()
    if unused:
        raise RuntimeError(f"model_state has entries the model does not use: {', '.join(unused[:5])}")
    return IvonarModel(config, token_io, blocks, final_norm, draft=draft)


def materialize_weights(model: IvonarModel, dtype: torch.dtype) -> None:
    for module in model.modules():
        if isinstance(module, TernaryLinear):
            module.materialize(dtype)


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    expected_tokenizer_sha256: str | None = None,
    materialize: bool = True,
) -> LoadedModel:
    model_file = Path(path)
    payload = torch.load(model_file, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise RuntimeError(f"invalid Ivonar checkpoint: {model_file}")
    if payload.get("format") != PACKED_FORMAT or payload.get("schema_version") != PACKED_SCHEMA_VERSION:
        raise RuntimeError(f"unsupported checkpoint format; expected {PACKED_FORMAT} schema {PACKED_SCHEMA_VERSION}")
    config = ModelConfig.from_payload(payload.get("config"))
    tokenizer_sha256 = str(payload["tokenizer_sha256"]) if payload.get("tokenizer_sha256") else None
    if expected_tokenizer_sha256 is not None:
        if tokenizer_sha256 is None:
            raise RuntimeError("checkpoint is missing tokenizer_sha256")
        if tokenizer_sha256 != str(expected_tokenizer_sha256):
            raise RuntimeError(
                f"tokenizer SHA-256 mismatch: expected {expected_tokenizer_sha256}, found {tokenizer_sha256}"
            )
    state = payload.get("model_state")
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint model_state is invalid")
    model = build_model(config, state)
    target = torch.device(device)
    model.to(target)
    model.eval()
    if materialize:
        materialize_weights(model, runtime_dtype(target))
    return LoadedModel(
        model=model,
        config=config,
        path=model_file,
        lineup=str(payload["lineup"]) if payload.get("lineup") is not None else None,
        stage=str(payload["stage"]) if payload.get("stage") is not None else None,
        phase=str(payload["phase"]) if payload.get("phase") is not None else None,
        step=int(payload.get("step", 0) or 0),
        tokenizer_sha256=tokenizer_sha256,
    )
