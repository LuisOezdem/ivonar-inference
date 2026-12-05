from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_ARCHITECTURE_VERSIONS = (1, 2)

_REQUIRED_CONTRACT = {
    "architecture": "ivonar_native_ternary",
    "ternary_group_size": 128,
    "ternary_storage": "q2_g128",
    "activation_quantization": "int8_per_token",
    "output_head_type": "tied_ternary_embedding_head",
    "mla_rope_layout": "decoupled_direct_rope",
    "mamba_implementation": "ivonar_mamba3_conv_et_mimo",
    "mamba_variant": "MIMO",
    "tie_embeddings": True,
}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    vocab_size: int
    seq_len: int
    hidden_dim: int
    num_layers: int
    num_heads: int
    state_dim: int
    layer_types: tuple[str, ...]
    dense_dim: int
    latent_dim: int
    base_context: int
    final_context: int
    rope_base: float
    longrope_scaling: str
    architecture_version: int = 1
    rope_keys: int = 0
    draft_depth: int = 0

    @classmethod
    def from_payload(cls, config: Any) -> "ModelConfig":
        if not isinstance(config, dict):
            raise ValueError("checkpoint config is invalid")
        mismatches = [
            f"{key}={config.get(key)!r}" for key, expected in _REQUIRED_CONTRACT.items() if config.get(key) != expected
        ]
        version = config.get("architecture_version")
        if isinstance(version, bool) or version not in SUPPORTED_ARCHITECTURE_VERSIONS:
            mismatches.insert(0, f"architecture_version={version!r}")
        if mismatches:
            raise ValueError("incompatible Ivonar checkpoint: " + ", ".join(mismatches))
        if int(config.get("num_experts", 0)) > 0:
            raise ValueError("mixture-of-experts checkpoints are not supported")
        hidden_dim = int(config["hidden_dim"])
        num_layers = int(config["num_layers"])
        layer_types = tuple(str(kind) for kind in config.get("layer_types") or ())
        if not layer_types:
            layer_types = tuple("mamba" for _ in range(num_layers))
        if len(layer_types) != num_layers or any(kind not in {"mamba", "mla"} for kind in layer_types):
            raise ValueError("layer_types must name mamba or mla for every layer")
        num_heads = int(config["num_heads"])
        rope_keys = int(config.get("mla_rope_keys", 0) or 0) or num_heads
        if rope_keys < 0 or num_heads % rope_keys != 0:
            raise ValueError("mla_rope_keys must be 0 or divide num_heads")
        draft_depth = int(config.get("mtp_depth", 0) or 0) if int(version) >= 2 else 0
        if draft_depth not in (0, 1):
            raise ValueError("mtp_depth must be 0 or 1")
        return cls(
            name=str(config.get("name", "")),
            vocab_size=int(config["vocab_size"]),
            seq_len=int(config["seq_len"]),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            state_dim=int(config["state_dim"]),
            layer_types=layer_types,
            dense_dim=int(
                config.get("dense_intermediate_dim", 0) or max(int(config.get("intermediate_dim", 0)), 4 * hidden_dim)
            ),
            latent_dim=int(config.get("mla_latent_dim", 0) or max(128, hidden_dim // 4)),
            base_context=int(config.get("base_context", 8192)),
            final_context=int(config.get("final_context", 8192)),
            rope_base=float(config.get("rope_base", 10000.0)),
            longrope_scaling=str(config.get("longrope_scaling", "linear")),
            architecture_version=int(version),
            rope_keys=rope_keys,
            draft_depth=draft_depth,
        )
