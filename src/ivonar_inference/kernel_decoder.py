from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from ctypes import c_int, c_void_p
from importlib import resources

import torch
import torch.nn.functional as F
from torch import Tensor

from .attention import LatentAttention
from .decoder import CACHE_MODES, DEFAULT_CACHE_MODE, StaticDecoder
from .kernels import runtime
from .kernels.runtime import KernelError, Launch, float32, int32, pointer
from .model import IvonarBlock, IvonarModel
from .quantization import TERNARY_GROUP_SIZE, TernaryLinear
from .recurrent import RecurrentMixer

CHUNK = 64
THREADS = 256
NARROW_WIDTH = 4 * THREADS
MID_WIDTH = 8 * THREADS
BLOCKS_PER_SM = 4
INITIAL_CACHE_ROWS = 4096
ATTENTION_THREADS = 64
RECURRENT_MAX_THREADS = 1024
RECURRENT_MAX_STATE = 512
SAMPLE_THREADS = 1024
BOUND_GROUP = 64
ROW_ALIGNMENT = 16
DEFAULT_SPLITS = 4
TARGET_THREADS = 5120
WIDE_CHUNKS = NARROW_WIDTH // CHUNK
HEAD_LANES = 4
RECURRENT_DIMS = 16
TILE = 32
TILE_SPLITS = 1
TILE_STATE = 16
TILE_HEAD = 128
TILE_TAPS = 8
SELF_CHECK_TOLERANCE = 0.25
BURST = 16
SPECULATION_BURSTS = (1, 2, 4, 8)
PAIR_PREQUANT_ATTENTION = True
PAIR_PREQUANT_WIDE = True
PAIR_PREQUANT_NORM = True
QUANT_PAIR_THREADS = 1024
SPECULATION_CHECK_TOKENS = 24
LATENT_THREADS = 128
LATENT_TILE = 32
LATENT_BLOCKS_PER_SM = 3
LATENT_MMA_BLOCKS_PER_SM = 2
LATENT_MIN_TILES = 1
LATENT_TILE_SPLITS = 16
LATENT_MAX_SPLITS = 1024
LATENT_SHARED_LIMIT = 46 * 1024
LATENT_TENSOR_CORES = False
LATENT_PREFILL_TENSOR_CORES = True
LATENT8_GROUP = 8
LATENT_MODES = ("latent", "latent8")


def kernel_source() -> str:
    return resources.files("ivonar_inference").joinpath("kernels/ternary.cu").read_text(encoding="utf-8")


def width_suffix(width: int) -> str:
    if width <= NARROW_WIDTH:
        return ""
    return "_mid" if width <= MID_WIDTH else "_wide"


def _lanes_for(chunks: int, rows: int, max_lanes: int) -> int:
    lanes = 2
    while lanes < max_lanes and (rows * lanes < TARGET_THREADS or (chunks > WIDE_CHUNKS and chunks > 2 * lanes)):
        lanes *= 2
    return lanes


def _stack(tensors: Sequence[Tensor], interleave: bool) -> Tensor:
    if len(tensors) == 1:
        return tensors[0]
    if interleave:
        return torch.stack(tensors, dim=1).reshape(-1, *tensors[0].shape[1:])
    return torch.cat(tensors, dim=0)


def _latent_shared_bytes(heads: int, latent_dim: int, rope_dim: int) -> int:
    floats = heads * latent_dim + heads * rope_dim + LATENT_TILE * heads + 5 * LATENT_TILE * (heads + 1) + 3 * heads
    return 4 * floats + LATENT_TILE * (latent_dim + 16)


def latent_head_split(heads: int, rope_group: int, latent_dim: int, rope_dim: int) -> int:
    for split in range(1, heads + 1):
        if heads % split or (heads // split) % rope_group:
            continue
        if _latent_shared_bytes(heads // split, latent_dim, rope_dim) <= LATENT_SHARED_LIMIT:
            return split
    raise KernelError("the latent attention queries do not fit the shared memory of a block")


def _mma_shared_bytes(
    rows: int, split: int, heads: int, rope_group: int, latent_dim: int, rope_dim: int, key_group: int | None = None
) -> int:
    block_heads = heads // split
    head_rows = rows * block_heads
    padded = (head_rows + 7) // 8 * 8
    query_row = latent_dim + (rope_dim + 15) // 16 * 16 + 8
    fields = (
        (2 * padded * query_row * 2, 2),
        (16 * (latent_dim + 16), 16),
        *(
            ((16 * (block_heads // rope_group) * rope_dim * 2, 16),)
            if key_group is None
            else (
                (16 * (block_heads // rope_group) * rope_dim, 16),
                (16 * (block_heads // rope_group) * (rope_dim // key_group) * 4, 4),
            )
        ),
        (2 * padded * 24 * 2, 2),
        (16 * 4, 4),
        (padded * 4, 4),
        (padded * 2 * 4, 4),
    )
    size = 0
    for nbytes, align in fields:
        size = (size + align - 1) // align * align + nbytes
    return (size + 15) // 16 * 16


def latent_mma_splits(
    heads: int, rope_group: int, latent_dim: int, rope_dim: int, limit: int, key_group: int | None = None
) -> tuple[int, int] | None:
    def fits(rows: int, split: int) -> bool:
        return (
            heads % split == 0
            and (heads // split) % rope_group == 0
            and _mma_shared_bytes(rows, split, heads, rope_group, latent_dim, rope_dim, key_group) <= limit
        )

    one = next((split for split in range(1, heads + 1) if fits(1, split)), None)
    if one is None:
        return None
    two = next((split for split in range(2 * one, heads + 1) if fits(2, split)), None)
    if two is None:
        two = next((split for split in range(1, heads + 1) if fits(2, split)), None)
    return None if two is None else (one, two)


def latent_cache_problem(mixers: Sequence[LatentAttention]) -> str | None:
    if not mixers:
        return "the model has no attention block"
    first = mixers[0]
    shape = (first.latent_dim, first.rope_dim, first.rope_keys, first.num_heads, first.head_dim)
    if any((m.latent_dim, m.rope_dim, m.rope_keys, m.num_heads, m.head_dim) != shape for m in mixers):
        return "its attention blocks differ in shape"
    if first.latent_dim % 16 != 0:
        return f"its latent width {first.latent_dim} is not a multiple of 16"
    if first.head_dim > TILE_HEAD:
        return f"its head width {first.head_dim} exceeds {TILE_HEAD}"
    try:
        latent_head_split(first.num_heads, first.rope_group, first.latent_dim, first.rope_dim)
    except KernelError as exc:
        return str(exc)
    return None


def latent8_problem(rope_dim: int, group: int | None = None) -> str | None:
    group = LATENT8_GROUP if group is None else group
    if group != 8 and (group <= 0 or group % 16):
        return f"the kernels take groups of 8 or a multiple of 16 dimensions, not {group}"
    if rope_dim % 16:
        return f"its rotary width {rope_dim} is not a multiple of 16"
    if rope_dim % group:
        return f"its rotary width {rope_dim} is not a multiple of the group of {group}"
    return None


def _tile_shapes_fit(model: IvonarModel) -> bool:
    for block in model.blocks:
        mixer = block.mixer
        if isinstance(mixer, RecurrentMixer):
            if mixer.state_dim > TILE_STATE or mixer.head_dim > TILE_HEAD or mixer.conv_kernel_size > TILE_TAPS:
                return False
        elif mixer.head_dim > TILE_HEAD:
            return False
    return True


class Arena:
    __slots__ = ("buffer", "used")

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.buffer = torch.empty(max(int(capacity), 0), dtype=torch.uint8, device=device)
        self.used = 0

    @property
    def base(self) -> int:
        return self.buffer.data_ptr()

    def place(self, tensor: Tensor) -> Tensor:
        source = tensor.contiguous()
        nbytes = source.numel() * source.element_size()
        start = (self.used + 255) // 256 * 256
        if start + nbytes > self.buffer.numel():
            return source
        self.used = start + nbytes
        slot = self.buffer[start : start + nbytes].view(source.dtype).view(source.shape)
        slot.copy_(source)
        return slot


class Matrix:
    __slots__ = ("packed", "scales", "bias", "rows", "in_features", "row_bytes", "groups", "chunks", "lanes")

    def __init__(
        self,
        projections: Sequence[TernaryLinear],
        device: torch.device,
        interleave: bool = False,
        max_lanes: int = 32,
        arena: Arena | None = None,
        lanes: int = 0,
    ) -> None:
        first = projections[0]
        in_features = int(first.in_features)
        rows = int(first.out_features)
        for projection in projections:
            if int(projection.in_features) != in_features:
                raise KernelError("fused projections must share their input width")
            if interleave and int(projection.out_features) != rows:
                raise KernelError("interleaved projections must share their output width")
            if int(projection.group_size) != TERNARY_GROUP_SIZE:
                raise KernelError(f"ternary kernels need group size {TERNARY_GROUP_SIZE}")
        packed = _stack([projection.packed_weight for projection in projections], interleave)
        row_bytes = int(packed.shape[1])
        padded = (row_bytes + ROW_ALIGNMENT - 1) // ROW_ALIGNMENT * ROW_ALIGNMENT
        if padded != row_bytes:
            packed = F.pad(packed, (0, padded - row_bytes))
        self.packed = packed.contiguous().to(device)
        scales = _stack([projection.weight_scales for projection in projections], interleave)
        if scales.dtype != torch.float16:
            raise KernelError("ternary kernels need float16 group scales")
        self.scales = scales.contiguous().to(device)
        biases = [projection.bias for projection in projections]
        if all(bias is None for bias in biases):
            self.bias: Tensor | None = None
        elif any(bias is None for bias in biases):
            raise KernelError("fused projections must all carry a bias or none")
        else:
            self.bias = _stack([bias.float() for bias in biases], interleave).contiguous().to(device)
        if arena is not None:
            self.packed = arena.place(self.packed)
            self.scales = arena.place(self.scales)
            if self.bias is not None:
                self.bias = arena.place(self.bias)
        self.rows = int(self.packed.shape[0])
        self.in_features = in_features
        self.row_bytes = padded
        self.groups = int(self.scales.shape[1])
        self.chunks = (in_features + CHUNK - 1) // CHUNK
        self.lanes = lanes if lanes else _lanes_for(self.chunks, self.rows, max_lanes)

    @property
    def grid(self) -> int:
        rows_per_block = THREADS // self.lanes
        return (self.rows + rows_per_block - 1) // rows_per_block

    @property
    def wide(self) -> bool:
        return self.in_features > NARROW_WIDTH

    @property
    def suffix(self) -> str:
        return width_suffix(self.in_features)


class KernelDecoder(StaticDecoder):
    def __init__(
        self,
        model: IvonarModel,
        max_len: int | None = None,
        device: str | torch.device | None = None,
        sampling: bool = False,
        max_top_k: int = 256,
        splits: int = DEFAULT_SPLITS,
        speculative: bool = True,
        cache_mode: str = DEFAULT_CACHE_MODE,
    ) -> None:
        target = model.device if device is None else torch.device(device)
        if target.type != "cuda":
            raise KernelError("ternary kernels need a CUDA device")
        if cache_mode not in CACHE_MODES:
            raise ValueError(f"cache_mode must be one of: {', '.join(CACHE_MODES)}")
        capacity = int(model.config.seq_len if max_len is None else max_len)
        self.cache_mode = cache_mode
        self.cache_note: str | None = None
        self.key_group = int(LATENT8_GROUP)
        if cache_mode in LATENT_MODES:
            mixers = [block.mixer for block in model.blocks if isinstance(block.mixer, LatentAttention)]
            if speculative and sampling and model.draft is not None:
                mixers.append(model.draft.block.mixer)
            problem = latent_cache_problem(mixers)
            if problem is None and not _tile_shapes_fit(model):
                problem = "the tile prefill does not take its shape"
            if problem is not None:
                self.cache_mode = "full"
                self.cache_note = f"the latent cache does not fit this model ({problem}), so the caches keep full keys and values"
            elif cache_mode == "latent8":
                rope_problem = latent8_problem(mixers[0].rope_dim, self.key_group)
                if rope_problem is not None:
                    self.cache_mode = "latent"
                    self.cache_note = f"the INT8 rotary keys do not fit this model ({rope_problem}), so they stay float16"
        super().__init__(
            model,
            max_len=capacity,
            batch_size=1,
            device=target,
            sampling=sampling,
            max_top_k=max_top_k,
            attention_lengths=(capacity,),
            fuse_projections=False,
        )
        if splits <= 0:
            raise ValueError("splits must be positive")
        self.splits = int(splits)
        sms = torch.cuda.get_device_properties(target).multi_processor_count
        self._max_blocks = max(1, int(sms) * BLOCKS_PER_SM)
        self._launches: list[Launch] = []
        self._rope_tables: dict[int, Tensor] = {}
        self._prefetch_slots: dict[int, tuple[c_void_p, c_int]] = {}
        self._launch_matrices: dict[int, Matrix] = {}
        self.draft = model.draft if speculative and sampling else None
        self.draft_index = len(model.blocks)
        self.speculative = False
        self.speculation_note: str | None = None
        self._draft_prefill = False
        self._spec_live = False
        self._greedy = False
        self._spec_mode = "greedy"
        self._spec_graphs: dict[tuple[str, int], torch.cuda.CUDAGraph] = {}
        self._draft_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.spec_steps = 0
        self.spec_tokens = 0
        if self.draft is not None:
            self._prepare_attention(self.draft_index, self.draft.block.mixer)
        self._cache_slots = {index: slot for slot, index in enumerate(sorted(self.attention_caches))}
        self.cache_table = torch.zeros(
            (max(len(self._cache_slots), 1), 4 if self._rope_int8 else 3), dtype=torch.int64, device=target
        )
        self._write_cache_table()
        self._build()

    def _cache_rows(self) -> int:
        return min(self.max_len, INITIAL_CACHE_ROWS)

    @property
    def _latent(self) -> bool:
        return self.cache_mode in LATENT_MODES

    @property
    def _rope_int8(self) -> bool:
        return self.cache_mode == "latent8"

    @property
    def _key_group(self) -> int | None:
        return self.key_group if self._rope_int8 else None

    @property
    def _cache_axis(self) -> int:
        return 0 if self._latent else 2

    def _prepare_attention(self, index: int, mixer: LatentAttention) -> None:
        if not self._latent:
            super()._prepare_attention(index, mixer)
            return
        rows = self._cache_rows()
        keys = mixer.rope_keys * mixer.rope_dim
        caches = (
            torch.zeros((rows, mixer.latent_dim), dtype=torch.int8, device=self.device),
            torch.zeros((rows, keys), dtype=torch.int8 if self._rope_int8 else torch.float16, device=self.device),
            torch.zeros((rows,), dtype=torch.float32, device=self.device),
        )
        if self._rope_int8:
            caches += (torch.zeros((rows, keys // self.key_group), dtype=torch.float16, device=self.device),)
        self.attention_caches[index] = caches
        self.attention_scales[index] = 1.0 / math.sqrt(mixer.head_dim)
        self.rope_tables[index] = self._rope_table(mixer)

    @property
    def cache_rows(self) -> int:
        if not self.attention_caches:
            return self.max_len
        return int(next(iter(self.attention_caches.values()))[0].shape[self._cache_axis])

    @property
    def kv_bytes_per_token(self) -> int:
        axis = self._cache_axis
        return sum(
            cache.numel() * cache.element_size() // int(cache.shape[axis])
            for caches in self.attention_caches.values()
            for cache in caches
        )

    def _cache_entry(self, index: int) -> c_void_p:
        return c_void_p(self.cache_table[self._cache_slots[index]].data_ptr())

    def _write_cache_table(self) -> None:
        width = int(self.cache_table.shape[1])
        rows = [[0] * width] * self.cache_table.shape[0]
        for index, slot in self._cache_slots.items():
            caches = self.attention_caches[index]
            if self._latent:
                rows[slot] = [cache.data_ptr() for cache in caches]
            else:
                k_cache, v_cache = caches
                rows[slot] = [k_cache.data_ptr(), v_cache.data_ptr(), int(k_cache.shape[2])] + [0] * (width - 3)
        self.cache_table.copy_(torch.tensor(rows, dtype=torch.int64))

    def ensure_positions(self, positions: int) -> None:
        rows = self.cache_rows
        if positions <= rows:
            return
        if positions > self.max_len:
            raise ValueError("the decoder has no free position left")
        while rows < positions:
            rows = min(2 * rows, self.max_len)
        torch.cuda.synchronize(self.device)
        axis = self._cache_axis
        for index, caches in list(self.attention_caches.items()):
            grown = []
            for cache in caches:
                shape = list(cache.shape)
                shape[axis] = rows
                larger = torch.zeros(shape, dtype=cache.dtype, device=cache.device)
                larger.narrow(axis, 0, int(cache.shape[axis])).copy_(cache)
                grown.append(larger)
            self.attention_caches[index] = tuple(grown)
        self._write_cache_table()
        torch.cuda.synchronize(self.device)

    def _run_step(self) -> None:
        self._settle()
        self.ensure_positions(self.host_position + 1)
        super()._run_step()

    def _build(self) -> None:
        model = self.model
        config = model.config
        device = self.device
        hidden = int(config.hidden_dim)
        heads = int(config.num_heads)
        head_dim = hidden // heads
        if head_dim % 2 != 0:
            raise KernelError("ternary kernels need an even head_dim")
        mixer_width = hidden
        kv_width = 0
        widths = [hidden, int(config.dense_dim)]
        rope_groups = {block.mixer.rope_group for block in model.blocks if isinstance(block.mixer, LatentAttention)}
        if self.draft is not None:
            rope_groups.add(self.draft.block.mixer.rope_group)
        if len(rope_groups) > 1:
            raise KernelError("ternary kernels need the same number of heads per rotary key in every attention block")
        rope_group = rope_groups.pop() if rope_groups else 1
        for block in model.blocks:
            mixer = block.mixer
            if isinstance(mixer, RecurrentMixer):
                if mixer.state_dim * mixer.head_dim > RECURRENT_MAX_THREADS or mixer.state_dim > RECURRENT_MAX_STATE:
                    raise KernelError("ternary kernels need state_dim times head_dim of at most 1024")
                mixer_width = max(mixer_width, 2 * hidden + 3 * mixer.num_heads * mixer.state_dim)
            elif isinstance(mixer, LatentAttention):
                mixer_width = max(mixer_width, hidden + mixer.latent_dim + mixer.rope_keys * mixer.rope_dim)
                kv_width = max(kv_width, heads * mixer.nope_dim + hidden)
                widths.append(int(mixer.latent_dim))
            else:
                raise KernelError(f"unsupported mixer for ternary kernels: {type(mixer).__name__}")
        if self.draft is not None:
            mixer = self.draft.block.mixer
            mixer_width = max(mixer_width, hidden + mixer.latent_dim + mixer.rope_keys * mixer.rope_dim)
            kv_width = max(kv_width, heads * mixer.nope_dim + hidden)
            widths.extend((int(mixer.latent_dim), 2 * hidden))
        max_chunks = (max(widths) + CHUNK - 1) // CHUNK
        self.residual = torch.zeros(hidden, dtype=torch.float32, device=device)
        self.mixer_in = torch.zeros(mixer_width, dtype=torch.float32, device=device)
        self.mixer_out = torch.zeros(hidden, dtype=torch.float32, device=device)
        self.kv = torch.zeros(max(kv_width, 1), dtype=torch.float32, device=device)
        self.ffn_mid = torch.zeros(int(config.dense_dim), dtype=torch.float32, device=device)
        self.partials = torch.full((heads, self.splits, head_dim + 2), float("-inf"), dtype=torch.float32, device=device)
        self.q8 = torch.zeros(max_chunks * CHUNK, dtype=torch.int8, device=device)
        self.q8sum = torch.zeros(max_chunks, dtype=torch.int32, device=device)
        self.q8scale = torch.zeros(1, dtype=torch.float32, device=device)
        self.uniform = torch.zeros(1, dtype=torch.float32, device=device)
        max_top_k = min(self.max_top_k, SAMPLE_THREADS)
        defines = {
            "HEAD_DIM": head_dim, "MAX_CHUNKS": max_chunks, "MAX_TOPK": max_top_k, "TILE": TILE, "ROPE_GROUP": rope_group,
        }
        if self._latent:
            defines.update(self._prepare_latent(hidden, heads, rope_group))
        self._module = runtime.compile_module(kernel_source(), defines, device)
        if self._latent and self._mma_splits is not None:
            self._check_mma_shared()
        self._sample_launches: list[Launch] = []
        self._burst_launches: list[list[Launch]] = []
        self._burst_graph: torch.cuda.CUDAGraph | None = None
        self.history = torch.zeros(BURST, dtype=torch.int64, device=device)
        if self.sampling and self.max_top_k <= SAMPLE_THREADS:
            vocab = int(config.vocab_size)
            self.bounds = torch.zeros((vocab + BOUND_GROUP - 1) // BOUND_GROUP, dtype=torch.float32, device=device)
            self._sample_launches = self._sampler(vocab)
            self._burst_launches = [self._sampler(vocab, self.history[slot : slot + 1]) for slot in range(BURST)]
        capacity = runtime.driver().persisting_capacity(int(device.index))
        self.arena = Arena(capacity, device) if capacity > 0 else None
        self._persisted_stream: int | None = None
        arena = self.arena
        self._token_matrix = Matrix([model.token_io.projection], device, arena=arena, lanes=HEAD_LANES)
        self._layer_matrices: list[dict[str, Matrix]] = []
        self._recurrent_tensors: dict[int, tuple[Tensor, ...]] = {}
        self._launches.append(self._embed(self._token_matrix, hidden))
        for index, block in enumerate(model.blocks):
            mixer = block.mixer
            matrices: dict[str, Matrix] = {}
            if isinstance(mixer, RecurrentMixer):
                matrices["entry"] = Matrix([mixer.in_proj, mixer.bc_dt_proj], device, arena=arena)
                self._launches.append(
                    self._gemv("gemv_norm_store", matrices["entry"], self.residual, block.mixer_norm.weight, self.mixer_in, eps=block.mixer_norm.eps)
                )
                self._launches.append(self._recurrent(index, mixer, hidden))
                matrices["out"] = Matrix([mixer.out_proj], device, arena=arena)
                self._launches.append(self._gemv("gemv_plain_residual", matrices["out"], self.mixer_out, None, self.residual))
            else:
                matrices["entry"] = Matrix([mixer.q_proj, mixer.kv_down_proj, mixer.k_rope_proj], device, arena=arena)
                self._launches.append(
                    self._gemv("gemv_norm_store", matrices["entry"], self.residual, block.mixer_norm.weight, self.mixer_in, eps=block.mixer_norm.eps)
                )
                if self._latent:
                    matrices.update(self._latent_matrices(index, mixer))
                    self._launches.extend(
                        self._latent_launches(
                            index, mixer, matrices, self.mixer_in, mixer_width, 1, self.lat_query, self.lat_partials,
                            self.attn_out, self._latent_splits,
                        )
                    )
                    matrices["out"] = Matrix([mixer.out_proj], device, arena=arena)
                    self._launches.append(self._gemv("gemv_plain_residual", matrices["out"], self.attn_out, None, self.residual))
                else:
                    latent = self.mixer_in.narrow(0, hidden, mixer.latent_dim)
                    matrices["up"] = Matrix([mixer.k_nope_up_proj, mixer.v_up_proj], device, arena=arena)
                    self._launches.append(self._gemv("gemv_plain_store", matrices["up"], latent, None, self.kv))
                    self._launches.append(self._attention(index, mixer, hidden, heads))
                    matrices["out"] = Matrix([mixer.out_proj], device, arena=arena)
                    self._launches.append(
                        self._gemv("gemv_attn_residual", matrices["out"], self.partials, None, self.residual, splits=self.splits)
                    )
            matrices["gate_up"] = Matrix([block.ffn.gate_proj, block.ffn.up_proj], device, interleave=True, max_lanes=16, arena=arena)
            self._launches.append(
                self._gemv("gemv_norm_silu_pair", matrices["gate_up"], self.residual, block.ffn_norm.weight, self.ffn_mid, eps=block.ffn_norm.eps)
            )
            matrices["down"] = Matrix([block.ffn.down_proj], device, arena=arena)
            self._launches.append(self._gemv("gemv_plain_residual", matrices["down"], self.ffn_mid, None, self.residual))
            self._layer_matrices.append(matrices)
        self._head_launches = [
            self._quantize("quantize_norm", self.residual, model.final_norm.weight, hidden, eps=model.final_norm.eps),
            self._gemv("gemv_prequant_store", self._token_matrix, None, None, self.logits, prequant=True),
        ]
        self._launches.extend(self._head_launches)
        self._mixer_width = mixer_width
        self._kv_width = max(kv_width, 1)
        self._max_chunks = max_chunks
        self._spec_launches: list[Launch] = []
        self._draft_launches: list[Launch] = []
        self._sampled_launches = []
        self._sampled_draft_launches = []
        if self.draft is not None and self._tile_supported():
            self._build_speculation(hidden, heads, head_dim)
        self._link_prefetch(self._launches)
        self._link_prefetch(self._spec_launches)
        self._persisting = arena is not None and arena.used > 0
        if self._persisting:
            try:
                runtime.driver().reserve_persisting(int(device.index), arena.used)
            except KernelError:
                self._persisting = False
        step_launches = [*self._launches, *self._sample_launches]
        step_launches.extend(launch for burst in self._burst_launches for launch in burst)
        if not self._launchable(step_launches):
            raise KernelError("the decode kernels for this model shape exceed this GPU's per-block limits")
        self.speculative = bool(self._spec_launches) and self._launchable(self._spec_launches)
        if not (self.speculative and self._launchable(self._sampled_launches)):
            self._sampled_launches, self._sampled_draft_launches = [], []
        self._tile_launches: list[Launch] | None = None
        self._tile_graph: torch.cuda.CUDAGraph | None = None
        if self._tile_supported():
            self._build_tile(hidden, heads, head_dim)
            if not self._launchable(self._tile_launches):
                self._tile_launches = None
        if self._tile_launches is None:
            self.speculative = False

    def _prepare_latent(self, hidden: int, heads: int, rope_group: int) -> dict[str, int]:
        mixer = next(block.mixer for block in self.model.blocks if isinstance(block.mixer, LatentAttention))
        self._latent_dim = int(mixer.latent_dim)
        self._rope_dim = int(mixer.rope_dim)
        index = int(self.device.index)
        self._mma_splits: tuple[int, int] | None = None
        if (LATENT_TENSOR_CORES or LATENT_PREFILL_TENSOR_CORES) and torch.cuda.get_device_capability(self.device) >= (8, 0):
            limit = runtime.driver().shared_optin(index)
            self._mma_splits = latent_mma_splits(
                heads, rope_group, self._latent_dim, self._rope_dim, limit, self._key_group
            )
        self._mma_decode = LATENT_TENSOR_CORES and self._mma_splits is not None
        self._mma_prefill = LATENT_PREFILL_TENSOR_CORES and self._mma_splits is not None
        kernel_defines: dict[str, int] = {}
        if self._mma_splits is not None:
            one, two = self._mma_splits
            self._mma_shared = (
                _mma_shared_bytes(1, one, heads, rope_group, self._latent_dim, self._rope_dim, self._key_group),
                _mma_shared_bytes(2, two, heads, rope_group, self._latent_dim, self._rope_dim, self._key_group),
            )
            self._mma_threads = (32 * ((heads // one + 7) // 8), 32 * ((2 * heads // two + 7) // 8))
            kernel_defines.update({"LATENT_MMA": 1, "MMA_SPLIT_ONE": one, "MMA_SPLIT_TWO": two})
        if self._mma_decode:
            self._head_split = self._mma_splits[0]
        else:
            self._head_split = latent_head_split(heads, rope_group, self._latent_dim, self._rope_dim)
            kernel_defines.update({"LATENT_SIMT": 1, "HEAD_SPLIT": self._head_split})
        sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        per_sm = LATENT_MMA_BLOCKS_PER_SM if self._mma_decode else LATENT_BLOCKS_PER_SM
        self._latent_splits = max(1, min(LATENT_MAX_SPLITS, per_sm * sms // self._head_split))
        self._query_stride = self._latent_dim + self._rope_dim
        self._partial_floats = self._latent_dim + 2
        self.lat_query = self._latent_query(1, heads, self._mma_decode)
        self.lat_partials = torch.zeros(
            self._latent_splits * heads * self._partial_floats, dtype=torch.float32, device=self.device
        )
        self.attn_out = torch.zeros(hidden, dtype=torch.float32, device=self.device)
        if self._rope_int8:
            kernel_defines.update({"ROPE_INT8": 1, "ROPE_QG": self.key_group})
        return {
            "LATENT_CACHE": 1, "LAT_DIM": self._latent_dim, "NUM_HEADS": heads, "ROPE_DIM": self._rope_dim,
            "LAT_MAX_SPLITS": LATENT_MAX_SPLITS, "LAT_MIN_TILES": LATENT_MIN_TILES, **kernel_defines,
        }

    def _latent_query(self, rows: int, heads: int, tensor_cores: bool) -> tuple[Tensor, Tensor | None, Tensor | None]:
        values = torch.zeros(rows, heads * self._query_stride, dtype=torch.float32, device=self.device)
        if not tensor_cores:
            return values, None, None
        padded_rope = (self._rope_dim + 15) // 16 * 16
        halves = torch.zeros(rows, heads, 2, self._latent_dim + padded_rope, dtype=torch.float16, device=self.device)
        exponents = torch.zeros(rows, heads, 2, dtype=torch.int32, device=self.device)
        return values, halves, exponents

    @property
    def latent_kernel(self) -> str | None:
        if not self._latent:
            return None
        return "tensor cores" if self._mma_decode else "cuda cores"

    @property
    def latent_prefill_kernel(self) -> str | None:
        if not self._latent:
            return None
        return "tensor cores" if self._mma_prefill else "cuda cores"

    def _check_mma_shared(self) -> None:
        sizes = torch.zeros(2, dtype=torch.int32, device=self.device)
        runtime.driver().bind(int(self.device.index))
        Launch(self._module.kernel("latent_mma_shared"), (1, 1, 1), (32, 1, 1), [pointer(sizes)])(
            torch.cuda.current_stream(self.device).cuda_stream
        )
        if tuple(sizes.tolist()) != self._mma_shared:
            raise KernelError(f"the MMA attention needs {sizes.tolist()} bytes of shared memory, not {self._mma_shared}")
        owner = runtime.driver()
        for name, nbytes in zip(("latent_attention_mma", "latent_attention_mma_pair"), self._mma_shared):
            owner.allow_shared(self._module.kernel(name).function, nbytes)

    def _latent_matrices(self, index: int, mixer: LatentAttention) -> dict[str, Matrix]:
        self._rope_tables[index] = torch.view_as_real(self.rope_tables[index]).contiguous()
        return {
            "uk": Matrix([mixer.k_nope_up_proj], self.device, arena=self.arena),
            "uv": Matrix([mixer.v_up_proj], self.device, arena=self.arena),
        }

    def _latent_launches(
        self,
        index: int,
        mixer: LatentAttention,
        matrices: dict[str, Matrix],
        source: Tensor,
        source_stride: int,
        rows: int,
        query: tuple[Tensor, Tensor | None, Tensor | None],
        partials: Tensor,
        output: Tensor,
        splits: int,
        valid: Tensor | None = None,
    ) -> list[Launch]:
        cache = self._cache_entry(index)
        hidden = int(mixer.hidden_dim)
        heads = int(mixer.num_heads)
        uk, uv = matrices["uk"], matrices["uv"]
        values, halves, exponents = query
        prepare = self._prefetching(
            "latent_prepare",
            (heads + 1, rows, 1),
            (LATENT_THREADS, 1, 1),
            [
                pointer(source), int32(source_stride), pointer(self._rope_tables[index]), pointer(self.position), cache,
                pointer(uk.packed), pointer(uk.scales), int32(uk.row_bytes), int32(uk.groups), int32(hidden),
                int32(hidden + mixer.latent_dim), float32(self.attention_scales[index]), pointer(values),
                pointer(halves), pointer(exponents), int32(rows), pointer(valid),
            ],
        )
        self._launch_matrices[id(prepare)] = uk
        tail = [pointer(self.position), cache, pointer(partials), int32(splits), int32(rows), pointer(valid)]
        if halves is None:
            attend = self._prefetching(
                "latent_attention", (splits * self._head_split, rows, 1), (LATENT_THREADS, 1, 1), [pointer(values), *tail]
            )
        elif rows == 2:
            attend = self._prefetching(
                "latent_attention_mma_pair", (splits * self._mma_splits[1], 1, 1), (self._mma_threads[1], 1, 1),
                [pointer(values), pointer(halves), pointer(exponents), *tail], shared=self._mma_shared[1],
            )
        else:
            attend = self._prefetching(
                "latent_attention_mma", (splits * self._mma_splits[0], rows, 1), (self._mma_threads[0], 1, 1),
                [pointer(values), pointer(halves), pointer(exponents), *tail], shared=self._mma_shared[0],
            )
        merge = self._prefetching(
            "latent_output",
            (heads, rows, 1),
            (LATENT_THREADS, 1, 1),
            [
                pointer(partials), int32(splits), pointer(self.position), pointer(uv.packed), pointer(uv.scales),
                pointer(uv.bias), int32(uv.row_bytes), int32(uv.groups), pointer(output), int32(hidden), int32(rows),
                pointer(valid),
            ],
        )
        self._launch_matrices[id(merge)] = uv
        return [prepare, attend, merge]

    def _launchable(self, launches: Sequence[Launch]) -> bool:
        owner = runtime.driver()
        index = int(self.device.index)
        return all(owner.launch_fits(index, launch) for launch in launches)

    @property
    def persisted_bytes(self) -> int:
        return self.arena.used if self._persisting and self.arena is not None else 0

    @property
    def tile_prefill(self) -> bool:
        return self._tile_launches is not None

    def _tile_supported(self) -> bool:
        return _tile_shapes_fit(self.model)

    def _build_tile(self, hidden: int, heads: int, head_dim: int) -> None:
        model = self.model
        device = self.device
        config = model.config
        dense = int(config.dense_dim)
        self.tile_tokens = torch.zeros(TILE, dtype=torch.int64, device=device)
        self.tile_valid = torch.zeros(1, dtype=torch.int64, device=device)
        self.residual_tile = torch.zeros(TILE, hidden, dtype=torch.float32, device=device)
        self.mixer_in_tile = torch.zeros(TILE, self._mixer_width, dtype=torch.float32, device=device)
        self.mixer_out_tile = torch.zeros(TILE, hidden, dtype=torch.float32, device=device)
        self.kv_tile = torch.zeros(TILE, self._kv_width, dtype=torch.float32, device=device)
        self.ffn_tile = torch.zeros(TILE, dense, dtype=torch.float32, device=device)
        partial_stride = heads * TILE_SPLITS * (head_dim + 2)
        self.partials_tile = torch.full((TILE, partial_stride), float("-inf"), dtype=torch.float32, device=device)
        self.q8_tile = torch.zeros(TILE, self._max_chunks * CHUNK, dtype=torch.int8, device=device)
        self.xsum_tile = torch.zeros(TILE, self._max_chunks, dtype=torch.int32, device=device)
        self.scale_tile = torch.zeros(TILE, dtype=torch.float32, device=device)
        if self._latent:
            self.lat_query_tile = self._latent_query(TILE, heads, self._mma_prefill)
            self.lat_partials_tile = torch.zeros(
                TILE * LATENT_TILE_SPLITS * heads * self._partial_floats, dtype=torch.float32, device=device
            )
            self.attn_out_tile = torch.zeros(TILE, hidden, dtype=torch.float32, device=device)
        launches: list[Launch] = []
        token = self._token_matrix
        launches.append(
            Launch(
                self._module.kernel("embed_tile"),
                ((hidden + THREADS - 1) // THREADS, TILE, 1),
                (THREADS, 1, 1),
                [
                    pointer(self.tile_tokens), pointer(token.packed), pointer(token.scales), pointer(self.residual_tile),
                    int32(hidden), int32(token.row_bytes), int32(token.groups), int32(TILE),
                ],
            )
        )
        for index, block in enumerate(model.blocks):
            mixer = block.mixer
            matrices = self._layer_matrices[index]
            launches.append(
                self._quantize_tile("quantize_tile_norm", self.residual_tile, hidden, hidden, block.mixer_norm.weight, eps=block.mixer_norm.eps)
            )
            launches.append(self._gemm_tile("gemm_tile_store", matrices["entry"], self.mixer_in_tile, self._mixer_width))
            if isinstance(mixer, RecurrentMixer):
                launches.append(self._recurrent_tile(index, mixer, hidden))
                launches.append(self._quantize_tile("quantize_tile_plain", self.mixer_out_tile, hidden, hidden))
                launches.append(self._gemm_tile("gemm_tile_residual", matrices["out"], self.residual_tile, hidden))
            elif self._latent:
                launches.extend(self._latent_tile(index, mixer, matrices))
                launches.append(self._quantize_tile("quantize_tile_plain", self.attn_out_tile, hidden, hidden))
                launches.append(self._gemm_tile("gemm_tile_residual", matrices["out"], self.residual_tile, hidden))
            else:
                latent = self.mixer_in_tile.narrow(1, hidden, mixer.latent_dim)
                launches.append(self._quantize_tile("quantize_tile_plain", latent, mixer.latent_dim, self._mixer_width))
                launches.append(self._gemm_tile("gemm_tile_store", matrices["up"], self.kv_tile, self._kv_width))
                launches.extend(self._attention_tile(index, mixer, hidden, heads, partial_stride))
                launches.append(
                    self._quantize_tile("quantize_tile_attn", self.partials_tile, hidden, partial_stride, splits=TILE_SPLITS)
                )
                launches.append(self._gemm_tile("gemm_tile_residual", matrices["out"], self.residual_tile, hidden))
            launches.append(
                self._quantize_tile("quantize_tile_norm", self.residual_tile, hidden, hidden, block.ffn_norm.weight, eps=block.ffn_norm.eps)
            )
            launches.append(self._gemm_tile("gemm_tile_silu_pair", matrices["gate_up"], self.ffn_tile, dense))
            launches.append(self._quantize_tile("quantize_tile_plain", self.ffn_tile, dense, dense))
            launches.append(self._gemm_tile("gemm_tile_residual", matrices["down"], self.residual_tile, hidden))
        self._draft_prefill = self.speculative
        if self._draft_prefill:
            launches.extend(self._draft_tile(hidden, heads, partial_stride))
        launches.append(
            Launch(
                self._module.kernel("gather_token"),
                ((hidden + THREADS - 1) // THREADS, 1, 1),
                (THREADS, 1, 1),
                [pointer(self.residual_tile), pointer(self.residual), int32(hidden), pointer(self.tile_valid)],
            )
        )
        launches.extend(self._head_launches)
        self._tile_launches = launches

    def _quantize_tile(
        self,
        name: str,
        source: Tensor,
        width: int,
        in_stride: int,
        aux: Tensor | None = None,
        eps: float = 1e-6,
        splits: int = 1,
    ) -> Launch:
        args = [
            pointer(source), int32(in_stride), pointer(aux), int32(width), float32(eps), int32(splits),
            pointer(self.q8_tile), pointer(self.xsum_tile), pointer(self.scale_tile),
        ]
        name += width_suffix(width)
        return Launch(self._module.kernel(name), (TILE, 1, 1), (THREADS, 1, 1), args)

    def _gemm_tile(self, name: str, matrix: Matrix, output: Tensor, out_stride: int) -> Launch:
        args = [
            pointer(self.q8_tile), pointer(self.xsum_tile), pointer(self.scale_tile),
            pointer(matrix.packed), pointer(matrix.scales), pointer(matrix.bias), pointer(output),
            int32(matrix.rows), int32(matrix.in_features), int32(matrix.row_bytes), int32(matrix.groups),
            int32(matrix.lanes), int32(out_stride), int32(TILE),
        ]
        if matrix.wide:
            name += "_wide"
        return Launch(self._module.kernel(name), (matrix.grid, 1, 1), (THREADS, 1, 1), args)

    def _recurrent_tile(self, index: int, mixer: RecurrentMixer, hidden: int) -> Launch:
        state = self.recurrent_states[index]
        decay, theta, skip, conv_weight, conv_bias = self._recurrent_tensors[index]
        args = [
            pointer(self.mixer_in_tile), int32(self._mixer_width), pointer(conv_weight), pointer(conv_bias),
            pointer(state["conv_state"]), pointer(decay), pointer(theta), pointer(skip),
            pointer(state["ssm_state"]), pointer(state["prev_force"]), pointer(self.mixer_out_tile),
            int32(hidden), int32(mixer.state_dim), int32(mixer.head_dim), int32(mixer.conv_kernel_size),
            float32(0.5 * mixer.dt_min), float32(0.5 * (mixer.dt_max - mixer.dt_min)),
            int32(TILE), pointer(self.tile_valid),
        ]
        return Launch(
            self._module.kernel("recurrent_tile"),
            (mixer.num_heads, 1, 1),
            (mixer.state_dim * mixer.head_dim, 1, 1),
            args,
        )

    def _latent_tile(self, index: int, mixer: LatentAttention, matrices: dict[str, Matrix]) -> list[Launch]:
        return self._latent_launches(
            index, mixer, matrices, self.mixer_in_tile, self._mixer_width, TILE, self.lat_query_tile,
            self.lat_partials_tile, self.attn_out_tile, LATENT_TILE_SPLITS, valid=self.tile_valid,
        )

    def _attention_tile(self, index: int, mixer: LatentAttention, hidden: int, heads: int, partial_stride: int) -> list[Launch]:
        cache = self._cache_entry(index)
        rope = self._rope_tables[index]
        write = Launch(
            self._module.kernel("kv_write_tile"),
            (heads, TILE, 1),
            (ATTENTION_THREADS, 1, 1),
            [
                pointer(self.mixer_in_tile), int32(self._mixer_width), pointer(self.kv_tile), int32(self._kv_width),
                pointer(rope), pointer(self.position), cache,
                int32(hidden + mixer.latent_dim), int32(mixer.nope_dim), int32(mixer.rope_dim), int32(heads * mixer.nope_dim),
                int32(TILE), pointer(self.tile_valid),
            ],
        )
        attend = Launch(
            self._module.kernel("attention_tile"),
            (heads, TILE_SPLITS, TILE),
            (ATTENTION_THREADS, 1, 1),
            [
                pointer(self.mixer_in_tile), int32(self._mixer_width), pointer(rope), pointer(self.position),
                cache, pointer(self.partials_tile), int32(partial_stride),
                int32(TILE_SPLITS), float32(self.attention_scales[index]),
                int32(TILE), pointer(self.tile_valid),
            ],
        )
        return [write, attend]

    def _run_tile(self) -> None:
        if self._tile_graph is not None:
            self._tile_graph.replay()
            return
        runtime.driver().bind(int(self.device.index))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if not torch.cuda.is_current_stream_capturing():
            self._persist(stream)
        for launch in self._tile_launches:
            launch(stream)
        self.position.add_(self.tile_valid)

    @torch.no_grad()
    def prefill(self, input_ids: Tensor) -> Tensor:
        self._spec_live = False
        if input_ids.ndim == 2:
            self.ensure_positions(min(int(input_ids.shape[1]) + 1, self.max_len))
        if self._tile_launches is None:
            if self._latent:
                return self._prefill_by_steps(input_ids)
            return super().prefill(input_ids)
        if input_ids.ndim != 2 or input_ids.shape[0] != self.batch_size:
            raise ValueError(f"input_ids must have shape [{self.batch_size}, seq_len]")
        length = int(input_ids.shape[1])
        if length == 0 or length > self.max_len:
            raise ValueError("prompt length must lie within the decoder capacity")
        ids = input_ids[0].to(device=self.device, dtype=torch.int64)
        for state in self.recurrent_states.values():
            for buffer in state.values():
                buffer.zero_()
        self.position.zero_()
        self.host_position = 0
        for start in range(0, length, TILE):
            chunk = ids[start : start + TILE]
            count = int(chunk.numel())
            self.tile_tokens.zero_()
            self.tile_tokens[:count].copy_(chunk)
            if self._draft_prefill:
                following = ids[start + 1 : start + TILE + 1]
                self.tile_next.zero_()
                self.tile_next[: following.numel()].copy_(following)
            self.tile_valid.fill_(count)
            self._run_tile()
            self.host_position += count
        return self.logits

    def _prefill_by_steps(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] != self.batch_size:
            raise ValueError(f"input_ids must have shape [{self.batch_size}, seq_len]")
        length = int(input_ids.shape[1])
        if length == 0 or length > self.max_len:
            raise ValueError("prompt length must lie within the decoder capacity")
        for state in self.recurrent_states.values():
            for buffer in state.values():
                buffer.zero_()
        self.position.zero_()
        self.host_position = 0
        for token in input_ids[0].to(device=self.device, dtype=torch.int64):
            self.token.copy_(token.view(1))
            self._launch_all(self._launches)
            self.position.add_(1)
            self.host_position += 1
        return self.logits

    @torch.no_grad()
    def capture(self, warmup_steps: int = 2) -> bool:
        captured = super().capture(warmup_steps)
        if captured and self.sampling:
            self._burst_graph = self._capture_burst(warmup_steps)
            self.burst_size = BURST if self._burst_graph is not None else 1
        if captured and self.speculative:
            self._capture_speculation(warmup_steps)
        if not captured or self._tile_launches is None:
            return captured
        saved_position = int(self.position)
        saved_valid = int(self.tile_valid)
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self._prepare_stream(stream)
            self.tile_valid.fill_(TILE)
            with torch.cuda.stream(stream):
                for _ in range(max(1, warmup_steps)):
                    self.position.fill_(0)
                    self._run_tile()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            self.position.fill_(0)
            with torch.cuda.graph(graph, stream=stream):
                self._run_tile()
            torch.cuda.synchronize(self.device)
            self._tile_graph = graph
        except Exception:
            self._tile_graph = None
        self.position.fill_(saved_position)
        self.tile_valid.fill_(saved_valid)
        return captured

    def _persist(self, stream: int) -> None:
        if not self._persisting or self._persisted_stream == stream:
            return
        try:
            runtime.driver().persist_on_stream(stream, self.arena.base, self.arena.used)
        except KernelError:
            self._persisting = False
            return
        self._persisted_stream = stream

    @torch.no_grad()
    def self_check(self) -> None:
        vocab = int(self.model.config.vocab_size)
        length = min(TILE + TILE // 2 + 1, self.max_len)
        ids = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(0))
        whole = self.prefill(ids).clone()
        self.prefill(ids[:, :1])
        for index in range(1, length):
            self.step(ids[:, index])
        stepped = self.logits.clone()
        sampled = int(self.token[0])
        self.reset()
        scale = float(whole.norm())
        if not (bool(torch.isfinite(whole).all()) and bool(torch.isfinite(stepped).all())) or scale == 0.0:
            raise KernelError("the ternary kernels produced invalid numbers on this GPU")
        difference = float((whole - stepped).norm()) / scale
        if difference > SELF_CHECK_TOLERANCE:
            raise KernelError(f"the ternary kernels disagree with themselves on this GPU ({difference:.1e})")
        if not 0 <= sampled < vocab:
            raise KernelError("the ternary sampler returned an invalid token on this GPU")
        if self.speculative:
            self._check_speculation()

    def _prepare_stream(self, stream: torch.cuda.Stream) -> None:
        runtime.driver().bind(int(self.device.index))
        self._persist(stream.cuda_stream)

    def _embed(self, matrix: Matrix, hidden: int) -> Launch:
        args = [
            pointer(self.token), pointer(matrix.packed), pointer(matrix.scales), pointer(self.residual),
            int32(hidden), int32(matrix.row_bytes), int32(matrix.groups),
        ]
        return Launch(self._module.kernel("embed_token"), ((hidden + THREADS - 1) // THREADS, 1, 1), (THREADS, 1, 1), args)

    def _gemv(
        self,
        name: str,
        matrix: Matrix,
        source: Tensor | None,
        aux: Tensor | None,
        output: Tensor,
        eps: float = 1e-6,
        splits: int = 1,
        prequant: bool = False,
    ) -> Launch:
        args = [
            pointer(source), pointer(aux),
            pointer(self.q8 if prequant else None), pointer(self.q8sum if prequant else None), pointer(self.q8scale if prequant else None),
            pointer(matrix.packed), pointer(matrix.scales), pointer(matrix.bias), pointer(output),
            int32(matrix.rows), int32(matrix.in_features), int32(matrix.row_bytes), int32(matrix.groups),
            int32(matrix.lanes), int32(splits), float32(eps),
        ]
        if not prequant:
            name += matrix.suffix
        launch = self._prefetching(name, (self._blocks(matrix.grid), 1, 1), (THREADS, 1, 1), args)
        self._launch_matrices[id(launch)] = matrix
        return launch

    def _blocks(self, tiles: int) -> int:
        per_block = -(-tiles // self._max_blocks)
        return -(-tiles // per_block)

    def _prefetching(
        self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[object], shared: int = 0
    ) -> Launch:
        slot = (c_void_p(0), c_int(0))
        launch = Launch(self._module.kernel(name), grid, block, [*args, *slot], shared=shared)
        self._prefetch_slots[id(launch)] = slot
        return launch

    def _link_prefetch(self, launches: Sequence[Launch]) -> None:
        upcoming: Matrix | None = None
        for launch in reversed(launches):
            slot = self._prefetch_slots.get(id(launch))
            if slot is not None and upcoming is not None and not self._pinned(upcoming):
                slot[0].value = upcoming.packed.data_ptr()
                slot[1].value = upcoming.packed.numel()
            upcoming = self._launch_matrices.get(id(launch), upcoming)

    def _pinned(self, matrix: Matrix) -> bool:
        arena = self.arena
        if arena is None or arena.used == 0:
            return False
        return arena.base <= matrix.packed.data_ptr() < arena.base + arena.used

    def _quantize(self, name: str, source: Tensor, aux: Tensor | None, width: int, eps: float = 1e-6) -> Launch:
        args = [
            pointer(source), pointer(aux), int32(width), float32(eps), int32(1),
            pointer(self.q8), pointer(self.q8sum), pointer(self.q8scale),
        ]
        name += width_suffix(width)
        return Launch(self._module.kernel(name), (1, 1, 1), (THREADS, 1, 1), args)

    def _sampler(
        self,
        vocab: int,
        history: Tensor | None = None,
        logits: Tensor | None = None,
        uniform: Tensor | None = None,
        token: Tensor | None = None,
        extra: Tensor | None = None,
        mark: bool = True,
        top_list: Tensor | None = None,
    ) -> list[Launch]:
        logits = self.logits if logits is None else logits
        groups = (vocab + BOUND_GROUP - 1) // BOUND_GROUP
        bounds_args = [
            pointer(logits), pointer(self.temperature), pointer(self.penalty), pointer(self.inverse_penalty),
            pointer(self.seen), pointer(self.bounds), int32(vocab), pointer(extra),
        ]
        sample_args = [
            pointer(logits), pointer(self.bounds), pointer(self.temperature), pointer(self.penalty),
            pointer(self.inverse_penalty), pointer(self.seen), pointer(self.top_k),
            pointer(self.uniform if uniform is None else uniform), pointer(self.token if token is None else token),
            pointer(history), int32(vocab), pointer(extra), int32(1 if mark else 0), pointer(top_list),
        ]
        return [
            Launch(self._module.kernel("logit_bounds"), (groups, 1, 1), (BOUND_GROUP, 1, 1), bounds_args),
            Launch(self._module.kernel("sample_token"), (1, 1, 1), (SAMPLE_THREADS, 1, 1), sample_args),
        ]

    def _recurrent(self, index: int, mixer: RecurrentMixer, hidden: int) -> Launch:
        dims = mixer.head_dim
        while dims > RECURRENT_DIMS and dims % 2 == 0 and (dims // 2) * mixer.state_dim >= 32:
            dims //= 2
        state = self.recurrent_states[index]
        device = self.device
        decay = (-F.softplus(mixer.log_decay.float())).contiguous().to(device)
        theta = mixer.theta.float().contiguous().to(device)
        skip = mixer.skip.float().contiguous().to(device)
        conv_weight = mixer.conv_weight.float().reshape(mixer.hidden_dim, mixer.conv_kernel_size).contiguous().to(device)
        conv_bias = mixer.conv_bias.float().contiguous().to(device)
        self._recurrent_tensors[index] = (decay, theta, skip, conv_weight, conv_bias)
        args = [
            pointer(self.mixer_in), pointer(conv_weight), pointer(conv_bias), pointer(state["conv_state"]),
            pointer(decay), pointer(theta), pointer(skip), pointer(state["ssm_state"]), pointer(state["prev_force"]),
            pointer(self.mixer_out), int32(hidden), int32(mixer.state_dim), int32(mixer.head_dim),
            int32(mixer.conv_kernel_size), float32(0.5 * mixer.dt_min), float32(0.5 * (mixer.dt_max - mixer.dt_min)),
            int32(dims),
        ]
        return self._prefetching(
            "recurrent_step", (mixer.num_heads, mixer.head_dim // dims, 1), (mixer.state_dim * dims, 1, 1), args
        )

    def _attention(self, index: int, mixer: LatentAttention, hidden: int, heads: int) -> Launch:
        rope = torch.view_as_real(self.rope_tables[index]).contiguous()
        self._rope_tables[index] = rope
        args = [
            pointer(self.mixer_in), pointer(self.kv), pointer(rope), pointer(self.position),
            self._cache_entry(index), pointer(self.partials),
            int32(hidden + mixer.latent_dim), int32(mixer.nope_dim), int32(mixer.rope_dim), int32(heads * mixer.nope_dim),
            int32(self.splits), float32(self.attention_scales[index]),
        ]
        return self._prefetching("attention_step", (heads, self.splits, 1), (ATTENTION_THREADS, 1, 1), args)

    def _sample(self, slot: int | None = None) -> None:
        if not self._sample_launches:
            super()._sample()
            if slot is not None:
                self.history[slot].copy_(self.token[0])
            return
        runtime.driver().bind(int(self.device.index))
        self.uniform.uniform_()
        stream = torch.cuda.current_stream(self.device).cuda_stream
        for launch in self._sample_launches if slot is None else self._burst_launches[slot]:
            launch(stream)

    def _step(self, length: int, slot: int | None = None) -> None:
        runtime.driver().bind(int(self.device.index))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if not torch.cuda.is_current_stream_capturing():
            self._persist(stream)
        for launch in self._launches:
            launch(stream)
        self.position.add_(1)
        if self.sampling:
            self._sample(slot)

    def _capture_burst(self, warmup_steps: int) -> torch.cuda.CUDAGraph | None:
        saved_position = int(self.position)
        saved_token = self.token.clone()
        graph = None
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self._prepare_stream(stream)
            with torch.cuda.stream(stream):
                for _ in range(max(1, warmup_steps)):
                    self.position.fill_(0)
                    for slot in range(BURST):
                        self._step(self.max_len, slot)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            self.position.fill_(0)
            with torch.cuda.graph(graph, stream=stream):
                for slot in range(BURST):
                    self._step(self.max_len, slot)
            torch.cuda.synchronize(self.device)
        except Exception:
            graph = None
        self.position.fill_(saved_position)
        self.token.copy_(saved_token)
        return graph

    @torch.no_grad()
    def advance_many(self, count: int) -> list[int]:
        if not self.sampling:
            raise RuntimeError("this decoder was created without sampling")
        if self._speculating():
            return self._speculate(count)
        self._settle()
        tokens: list[int] = []
        burst = self._burst_graph
        while burst is not None and count - len(tokens) >= BURST and self.host_position + BURST <= self.max_len:
            self.ensure_positions(self.host_position + BURST)
            burst.replay()
            self.host_position += BURST
            tokens.extend(self.history.tolist())
        while len(tokens) < count:
            tokens.append(self.advance())
        return tokens

    def configure_sampling(
        self,
        temperature: float,
        top_k: int,
        repetition_penalty: float = 1.0,
        penalized_ids: Iterable[int] = (),
    ) -> None:
        super().configure_sampling(temperature, top_k, repetition_penalty, penalized_ids)
        effective = int(top_k) if 0 < int(top_k) <= self.max_top_k else self.max_top_k
        self._greedy = effective == 1

    def reset(self) -> None:
        super().reset()
        self._spec_live = False


    def _build_speculation(self, hidden: int, heads: int, head_dim: int) -> None:
        model, device, draft = self.model, self.device, self.draft
        config = model.config
        dense = int(config.dense_dim)
        vocab = int(config.vocab_size)
        vocab_stride = (vocab + 3) // 4 * 4
        partial_stride = heads * self.splits * (head_dim + 2)
        self.pair_tokens = torch.zeros(2, dtype=torch.int64, device=device)
        self.draft_tokens = torch.zeros(2, dtype=torch.int64, device=device)
        self.accepted = torch.ones(1, dtype=torch.int64, device=device)
        self.emitted = torch.zeros(1 + 2 * max(SPECULATION_BURSTS), dtype=torch.int64, device=device)
        self.residual_pair = torch.zeros(2, hidden, dtype=torch.float32, device=device)
        self.mixer_in_pair = torch.zeros(2, self._mixer_width, dtype=torch.float32, device=device)
        self.mixer_out_pair = torch.zeros(2, hidden, dtype=torch.float32, device=device)
        self.kv_pair = torch.zeros(2, self._kv_width, dtype=torch.float32, device=device)
        if self._latent:
            self.lat_query_pair = self._latent_query(2, heads, self._mma_decode)
            self.lat_partials_pair = torch.zeros(
                2 * self._latent_splits * heads * self._partial_floats, dtype=torch.float32, device=device
            )
            self.attn_out_pair = torch.zeros(2, hidden, dtype=torch.float32, device=device)
        self.ffn_pair = torch.zeros(2, dense, dtype=torch.float32, device=device)
        self.partials_pair = torch.full((2, partial_stride), float("-inf"), dtype=torch.float32, device=device)
        self.q8_pair = torch.zeros(2, self._max_chunks * CHUNK, dtype=torch.int8, device=device)
        self.xsum_pair = torch.zeros(2, self._max_chunks, dtype=torch.int32, device=device)
        self.scale_pair = torch.zeros(2, dtype=torch.float32, device=device)
        self.logits_pair = torch.zeros(2, vocab_stride, dtype=torch.float32, device=device)
        self.combine_pair = torch.zeros(2, 2 * hidden, dtype=torch.float32, device=device)
        self.draft_residual_pair = torch.zeros(2, hidden, dtype=torch.float32, device=device)
        self.draft_logits = torch.zeros(1, vocab, dtype=torch.float32, device=device)
        self._recurrent_mid = {
            index: {key: torch.zeros_like(buffer) for key, buffer in state.items()}
            for index, state in self.recurrent_states.items()
        }
        arena = self.arena
        mixer = draft.block.mixer
        ffn = draft.block.ffn
        self._draft_matrices = {
            "combine": Matrix([draft.combine], device, arena=arena),
            "entry": Matrix([mixer.q_proj, mixer.kv_down_proj, mixer.k_rope_proj], device, arena=arena),
            "out": Matrix([mixer.out_proj], device, arena=arena),
            "gate_up": Matrix([ffn.gate_proj, ffn.up_proj], device, interleave=True, max_lanes=16, arena=arena),
            "down": Matrix([ffn.down_proj], device, arena=arena),
        }
        if self._latent:
            self._draft_matrices.update(self._latent_matrices(self.draft_index, mixer))
        else:
            self._draft_matrices["up"] = Matrix([mixer.k_nope_up_proj, mixer.v_up_proj], device, arena=arena)
        self._rope_tables[self.draft_index] = torch.view_as_real(self.rope_tables[self.draft_index]).contiguous()
        token = self._token_matrix
        launches = [
            Launch(
                self._module.kernel("embed_tile"),
                ((hidden + THREADS - 1) // THREADS, 2, 1),
                (THREADS, 1, 1),
                [
                    pointer(self.pair_tokens), pointer(token.packed), pointer(token.scales), pointer(self.residual_pair),
                    int32(hidden), int32(token.row_bytes), int32(token.groups), int32(2),
                ],
            )
        ]
        for index, block in enumerate(model.blocks):
            launches.extend(
                self._block_pair(index, block, self._layer_matrices[index], self.residual_pair, hidden, dense, partial_stride)
            )
        final_norm = model.final_norm
        launches.append(
            Launch(
                self._module.kernel("quantize_tile_norm" + width_suffix(hidden)),
                (2, 1, 1),
                (THREADS, 1, 1),
                [
                    pointer(self.residual_pair), int32(hidden), pointer(final_norm.weight), int32(hidden),
                    float32(final_norm.eps), int32(1), pointer(self.q8_pair), pointer(self.xsum_pair),
                    pointer(self.scale_pair),
                ],
            )
        )
        launches.append(
            self._gemv_pair("gemv_pair_prequant_store", token, None, None, self.logits_pair, hidden, vocab_stride, prequant=True)
        )
        verify = Launch(
            self._module.kernel("verify_greedy"),
            (1, 1, 1),
            (SAMPLE_THREADS, 1, 1),
            [
                pointer(self.logits_pair), int32(vocab_stride), int32(vocab), pointer(self.temperature),
                pointer(self.penalty), pointer(self.inverse_penalty), pointer(self.seen), pointer(self.pair_tokens),
                pointer(self.draft_tokens), pointer(self.accepted), pointer(self.emitted),
            ],
        )
        draft_body = self._draft_step(hidden, dense, partial_stride)
        greedy_draft = Launch(
            self._module.kernel("draft_greedy"),
            (1, 1, 1),
            (SAMPLE_THREADS, 1, 1),
            [
                pointer(self.draft_logits), int32(vocab), pointer(self.temperature), pointer(self.penalty),
                pointer(self.inverse_penalty), pointer(self.seen), pointer(self.pair_tokens), pointer(self.position),
                pointer(self.accepted),
            ],
        )
        self._draft_launches = [*draft_body, greedy_draft]
        self._spec_launches = [*launches, verify, *self._draft_launches]
        self._sampled_launches: list[Launch] = []
        self._sampled_draft_launches: list[Launch] = []
        if self._sample_launches:
            self._build_sampled_speculation(launches, draft_body, vocab, vocab_stride)

    def _build_sampled_speculation(
        self, trunk: list[Launch], draft_body: list[Launch], vocab: int, vocab_stride: int
    ) -> None:
        device = self.device
        record = 1 + 2 * min(self.max_top_k, SAMPLE_THREADS)
        self.spec_uniform = torch.zeros(4, dtype=torch.float32, device=device)
        self.target_list = torch.zeros(record, dtype=torch.int32, device=device)
        self.draft_list = torch.zeros(record, dtype=torch.int32, device=device)
        self.bonus = torch.zeros(1, dtype=torch.int64, device=device)
        self._discarded = torch.zeros(1, dtype=torch.int64, device=device)
        rows = self.logits_pair.view(-1)
        first, second = rows[:vocab_stride], rows[vocab_stride:]
        guess = self.pair_tokens[1:]
        verify_threads = (min(self.max_top_k, SAMPLE_THREADS) + 31) // 32 * 32
        sampled = [
            *self._sampler(vocab, logits=first, uniform=self.spec_uniform[3:], token=self._discarded, mark=False,
                           top_list=self.target_list),
            *self._sampler(vocab, logits=second, uniform=self.spec_uniform[3:], token=self.bonus, extra=guess, mark=False),
            Launch(
                self._module.kernel("verify_sampled"),
                (1, 1, 1),
                (verify_threads, 1, 1),
                [
                    pointer(self.target_list), pointer(self.draft_list), pointer(self.bonus), pointer(self.spec_uniform),
                    pointer(self.seen), pointer(self.pair_tokens), pointer(self.draft_tokens), pointer(self.accepted),
                    pointer(self.emitted),
                ],
            ),
        ]
        tail = [
            *self._sampler(vocab, logits=self.draft_logits[0], uniform=self.spec_uniform[2:3], token=guess, mark=False,
                           top_list=self.draft_list),
            Launch(
                self._module.kernel("advance_position"), (1, 1, 1), (32, 1, 1),
                [pointer(self.position), pointer(self.accepted)],
            ),
        ]
        self._sampled_draft_launches = [*draft_body, *tail]
        self._sampled_launches = [*trunk, *sampled, *self._sampled_draft_launches]

    def _block_pair(
        self,
        index: int,
        block: IvonarBlock,
        matrices: dict[str, Matrix],
        residual: Tensor,
        hidden: int,
        dense: int,
        partial_stride: int,
    ) -> list[Launch]:
        mixer = block.mixer
        width = self._mixer_width
        launches = self._norm_pair(matrices["entry"], residual, block.mixer_norm, self.mixer_in_pair, hidden, width, "store")
        if isinstance(mixer, RecurrentMixer):
            launches.append(self._recurrent_pair(index, mixer, hidden))
            launches.append(
                self._gemv_pair("gemv_pair_plain_residual", matrices["out"], self.mixer_out_pair, None, residual, hidden, hidden)
            )
        elif self._latent:
            launches.extend(
                self._latent_launches(
                    index, mixer, matrices, self.mixer_in_pair, width, 2, self.lat_query_pair, self.lat_partials_pair,
                    self.attn_out_pair, self._latent_splits,
                )
            )
            if PAIR_PREQUANT_ATTENTION:
                launches.append(self._quantize_pair("quantize_pair_plain", self.attn_out_pair, hidden, hidden))
                launches.append(
                    self._gemv_pair("gemv_pair_prequant_residual", matrices["out"], None, None, residual, 0, hidden, prequant=True)
                )
            else:
                launches.append(
                    self._gemv_pair("gemv_pair_plain_residual", matrices["out"], self.attn_out_pair, None, residual, hidden, hidden)
                )
        else:
            latent = self.mixer_in_pair[0].narrow(0, hidden, mixer.latent_dim)
            launches.append(
                self._gemv_pair("gemv_pair_plain_store", matrices["up"], latent, None, self.kv_pair, width, self._kv_width)
            )
            launches.append(self._attention_pair(index, mixer, hidden, partial_stride))
            if PAIR_PREQUANT_ATTENTION:
                launches.append(
                    self._quantize_pair("quantize_pair_attn", self.partials_pair, hidden, partial_stride, splits=self.splits)
                )
                launches.append(
                    self._gemv_pair("gemv_pair_prequant_residual", matrices["out"], None, None, residual, 0, hidden, prequant=True)
                )
            else:
                launches.append(
                    self._gemv_pair(
                        "gemv_pair_attn_residual", matrices["out"], self.partials_pair, None, residual, partial_stride,
                        hidden, splits=self.splits,
                    )
                )
        launches.extend(self._norm_pair(matrices["gate_up"], residual, block.ffn_norm, self.ffn_pair, hidden, dense, "silu_pair"))
        launches.extend(self._plain_pair(matrices["down"], self.ffn_pair, residual, dense, hidden, residual_epilogue=True))
        return launches

    def _norm_pair(
        self, matrix: Matrix, source: Tensor, norm, output: Tensor, in_stride: int, out_stride: int, epilogue: str
    ) -> list[Launch]:
        if PAIR_PREQUANT_NORM:
            width = matrix.in_features
            quantize = Launch(
                self._module.kernel("quantize_tile_norm" + width_suffix(width)),
                (2, 1, 1),
                (THREADS, 1, 1),
                [
                    pointer(source), int32(in_stride), pointer(norm.weight), int32(width), float32(norm.eps), int32(1),
                    pointer(self.q8_pair), pointer(self.xsum_pair), pointer(self.scale_pair),
                ],
            )
            gemv = self._gemv_pair(f"gemv_pair_prequant_{epilogue}", matrix, None, None, output, 0, out_stride, prequant=True)
            return [quantize, gemv]
        return [
            self._gemv_pair(
                f"gemv_pair_norm_{epilogue}", matrix, source, norm.weight, output, in_stride, out_stride, eps=norm.eps
            )
        ]

    def _plain_pair(
        self, matrix: Matrix, source: Tensor, output: Tensor, in_stride: int, out_stride: int, residual_epilogue: bool
    ) -> list[Launch]:
        epilogue = "residual" if residual_epilogue else "store"
        if PAIR_PREQUANT_WIDE and width_suffix(matrix.in_features) == "_wide":
            return [
                self._quantize_pair("quantize_pair_plain", source, matrix.in_features, in_stride),
                self._gemv_pair(f"gemv_pair_prequant_{epilogue}", matrix, None, None, output, 0, out_stride, prequant=True),
            ]
        return [self._gemv_pair(f"gemv_pair_plain_{epilogue}", matrix, source, None, output, in_stride, out_stride)]

    def _quantize_pair(self, name: str, source: Tensor, width: int, in_stride: int, splits: int = 1) -> Launch:
        args = [
            pointer(source), int32(in_stride), int32(width), int32(splits),
            pointer(self.q8_pair), pointer(self.xsum_pair), pointer(self.scale_pair),
        ]
        return Launch(self._module.kernel(name), (2, 1, 1), (QUANT_PAIR_THREADS, 1, 1), args)

    def _draft_step(self, hidden: int, dense: int, partial_stride: int) -> list[Launch]:
        draft = self.draft
        matrices = self._draft_matrices
        return [
            Launch(
                self._module.kernel("draft_combine"),
                (2, 1, 1),
                (THREADS, 1, 1),
                self._combine_args(self.residual_pair, self.draft_tokens, self.combine_pair, hidden, 2, None),
            ),
            *self._plain_pair(
                matrices["combine"], self.combine_pair, self.draft_residual_pair, 2 * hidden, hidden,
                residual_epilogue=False,
            ),
            *self._block_pair(
                self.draft_index, draft.block, matrices, self.draft_residual_pair, hidden, dense, partial_stride
            ),
            Launch(
                self._module.kernel("quantize_norm_select" + width_suffix(hidden)),
                (1, 1, 1),
                (THREADS, 1, 1),
                [
                    pointer(self.draft_residual_pair), int32(hidden), pointer(draft.final_norm.weight), int32(hidden),
                    float32(draft.final_norm.eps), pointer(self.accepted), pointer(self.q8), pointer(self.q8sum),
                    pointer(self.q8scale),
                ],
            ),
            self._gemv("gemv_prequant_store", self._token_matrix, None, None, self.draft_logits, prequant=True),
        ]

    def _draft_tile(self, hidden: int, heads: int, partial_stride: int) -> list[Launch]:
        draft = self.draft
        mixer = draft.block.mixer
        dense = int(self.model.config.dense_dim)
        matrices = self._draft_matrices
        device = self.device
        self.tile_next = torch.zeros(TILE, dtype=torch.int64, device=device)
        self.combine_tile = torch.zeros(TILE, 2 * hidden, dtype=torch.float32, device=device)
        self.draft_residual_tile = torch.zeros(TILE, hidden, dtype=torch.float32, device=device)
        residual = self.draft_residual_tile
        latent = self.mixer_in_tile.narrow(1, hidden, mixer.latent_dim)
        if self._latent:
            attention = [
                *self._latent_tile(self.draft_index, mixer, matrices),
                self._quantize_tile("quantize_tile_plain", self.attn_out_tile, hidden, hidden),
            ]
        else:
            attention = [
                self._quantize_tile("quantize_tile_plain", latent, mixer.latent_dim, self._mixer_width),
                self._gemm_tile("gemm_tile_store", matrices["up"], self.kv_tile, self._kv_width),
                *self._attention_tile(self.draft_index, mixer, hidden, heads, partial_stride),
                self._quantize_tile("quantize_tile_attn", self.partials_tile, hidden, partial_stride, splits=TILE_SPLITS),
            ]
        return [
            Launch(
                self._module.kernel("draft_combine"),
                (TILE, 1, 1),
                (THREADS, 1, 1),
                self._combine_args(self.residual_tile, self.tile_next, self.combine_tile, hidden, TILE, self.tile_valid),
            ),
            self._quantize_tile("quantize_tile_plain", self.combine_tile, 2 * hidden, 2 * hidden),
            self._gemm_tile("gemm_tile_store", matrices["combine"], residual, hidden),
            self._quantize_tile(
                "quantize_tile_norm", residual, hidden, hidden, draft.block.mixer_norm.weight, eps=draft.block.mixer_norm.eps
            ),
            self._gemm_tile("gemm_tile_store", matrices["entry"], self.mixer_in_tile, self._mixer_width),
            *attention,
            self._gemm_tile("gemm_tile_residual", matrices["out"], residual, hidden),
            self._quantize_tile(
                "quantize_tile_norm", residual, hidden, hidden, draft.block.ffn_norm.weight, eps=draft.block.ffn_norm.eps
            ),
            self._gemm_tile("gemm_tile_silu_pair", matrices["gate_up"], self.ffn_tile, dense),
            self._quantize_tile("quantize_tile_plain", self.ffn_tile, dense, dense),
            self._gemm_tile("gemm_tile_residual", matrices["down"], residual, hidden),
        ]

    def _combine_args(
        self, residual: Tensor, tokens: Tensor, out: Tensor, hidden: int, rows: int, valid: Tensor | None
    ) -> list[object]:
        token, final_norm, draft = self._token_matrix, self.model.final_norm, self.draft
        return [
            pointer(residual), pointer(tokens), pointer(token.packed), pointer(token.scales), int32(token.row_bytes),
            int32(token.groups), pointer(final_norm.weight), float32(final_norm.eps), pointer(draft.hidden_norm.weight),
            float32(draft.hidden_norm.eps), pointer(draft.embedding_norm.weight), float32(draft.embedding_norm.eps),
            pointer(out), int32(hidden), int32(rows), pointer(valid),
        ]

    def _gemv_pair(
        self,
        name: str,
        matrix: Matrix,
        source: Tensor | None,
        aux: Tensor | None,
        output: Tensor,
        in_stride: int,
        out_stride: int,
        eps: float = 1e-6,
        splits: int = 1,
        prequant: bool = False,
    ) -> Launch:
        args = [
            pointer(source), pointer(aux),
            pointer(self.q8_pair if prequant else None), pointer(self.xsum_pair if prequant else None),
            pointer(self.scale_pair if prequant else None),
            pointer(matrix.packed), pointer(matrix.scales), pointer(matrix.bias), pointer(output),
            int32(matrix.rows), int32(matrix.in_features), int32(matrix.row_bytes), int32(matrix.groups),
            int32(matrix.lanes), int32(splits), float32(eps), int32(in_stride), int32(out_stride),
        ]
        if not prequant:
            name += matrix.suffix
        launch = self._prefetching(name, (self._blocks(matrix.grid), 1, 1), (THREADS, 1, 1), args)
        self._launch_matrices[id(launch)] = matrix
        return launch

    def _recurrent_pair(self, index: int, mixer: RecurrentMixer, hidden: int) -> Launch:
        dims = mixer.head_dim
        while dims > RECURRENT_DIMS and dims % 2 == 0 and (dims // 2) * mixer.state_dim >= 32:
            dims //= 2
        state = self.recurrent_states[index]
        mid = self._recurrent_mid[index]
        decay, theta, skip, conv_weight, conv_bias = self._recurrent_tensors[index]
        args = [
            pointer(self.mixer_in_pair), int32(self._mixer_width), pointer(conv_weight), pointer(conv_bias),
            pointer(state["conv_state"]), pointer(mid["conv_state"]), pointer(decay), pointer(theta), pointer(skip),
            pointer(state["ssm_state"]), pointer(mid["ssm_state"]), pointer(state["prev_force"]),
            pointer(mid["prev_force"]), pointer(self.mixer_out_pair), int32(hidden), int32(mixer.state_dim),
            int32(mixer.head_dim), int32(mixer.conv_kernel_size), float32(0.5 * mixer.dt_min),
            float32(0.5 * (mixer.dt_max - mixer.dt_min)), int32(dims), pointer(self.accepted),
        ]
        return self._prefetching(
            "recurrent_pair", (mixer.num_heads, mixer.head_dim // dims, 1), (mixer.state_dim * dims, 1, 1), args
        )

    def _attention_pair(self, index: int, mixer: LatentAttention, hidden: int, partial_stride: int) -> Launch:
        heads = mixer.num_heads
        args = [
            pointer(self.mixer_in_pair), int32(self._mixer_width), pointer(self.kv_pair), int32(self._kv_width),
            pointer(self._rope_tables[index]), pointer(self.position), self._cache_entry(index),
            pointer(self.partials_pair), int32(partial_stride),
            int32(hidden + mixer.latent_dim), int32(mixer.nope_dim), int32(mixer.rope_dim), int32(heads * mixer.nope_dim),
            int32(self.splits), float32(self.attention_scales[index]),
        ]
        return self._prefetching("attention_pair", (heads, self.splits, 2), (ATTENTION_THREADS, 1, 1), args)


    def _speculating(self) -> bool:
        if not (self.speculative and (self._greedy or self._sampled_launches)):
            return False
        return 1 <= self.host_position and self.host_position + 3 <= self.max_len

    @property
    def _mode(self) -> str:
        return "greedy" if self._greedy else "sampled"

    def _step_launches(self, mode: str) -> list[Launch]:
        return self._spec_launches if mode == "greedy" else self._sampled_launches

    def _spec_sizes(self) -> tuple[int, ...]:
        mode = self._mode
        return tuple(sorted(steps for kind, steps in self._spec_graphs if kind == mode)) or SPECULATION_BURSTS

    def _speculate(self, count: int) -> list[int]:
        if self._spec_live and self._spec_mode != self._mode:
            self._settle()
        if not self._spec_live:
            self._bootstrap()
        tokens: list[int] = []
        sizes = self._spec_sizes()
        while len(tokens) < count:
            room = self.max_len - self.host_position - 1
            steps = max((size for size in sizes if 2 * size <= min(count - len(tokens), room)), default=0)
            if steps == 0:
                if room < 2:
                    self._settle()
                    while len(tokens) < count:
                        tokens.append(self.advance())
                    break
                steps = 1
            self.ensure_positions(self.host_position + 2 * steps + 1)
            self._run_speculation(steps)
            produced = self.emitted[: 1 + 2 * steps].tolist()
            kept = produced[1 : 1 + produced[0]]
            tokens.extend(kept)
            self.host_position += len(kept)
            self.spec_steps += steps
            self.spec_tokens += len(kept)
        return tokens

    def _bootstrap(self) -> None:
        self.residual_pair[0].copy_(self.residual)
        self.draft_tokens[:1].copy_(self.token)
        self.accepted.zero_()
        self.position.sub_(1)
        self._spec_mode = self._mode
        self._run_draft(self._spec_mode)
        self.pair_tokens[:1].copy_(self.token)
        self.accepted.fill_(1)
        self._spec_live = True

    def _settle(self) -> None:
        if not self._spec_live:
            return
        whole = self.accepted.bool()
        for index, mid in self._recurrent_mid.items():
            for key, buffer in self.recurrent_states[index].items():
                buffer.copy_(torch.where(whole, buffer, mid[key]))
        self.token.copy_(self.pair_tokens[:1])
        self._spec_live = False

    def _launch_all(self, launches: Sequence[Launch]) -> int:
        runtime.driver().bind(int(self.device.index))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if not torch.cuda.is_current_stream_capturing():
            self._persist(stream)
        for launch in launches:
            launch(stream)
        return stream

    def _spec_burst(self, steps: int, mode: str) -> None:
        self.emitted[:1].zero_()
        for _ in range(steps):
            if mode == "sampled":
                self.spec_uniform.uniform_()
            self._launch_all(self._step_launches(mode))

    def _draft_burst(self, mode: str) -> None:
        if mode == "sampled":
            self.spec_uniform.uniform_()
            self._launch_all(self._sampled_draft_launches)
        else:
            self._launch_all(self._draft_launches)

    def _run_speculation(self, steps: int) -> None:
        graph = self._spec_graphs.get((self._spec_mode, steps))
        if graph is not None:
            graph.replay()
        else:
            self._spec_burst(steps, self._spec_mode)

    def _run_draft(self, mode: str) -> None:
        graph = self._draft_graphs.get(mode)
        if graph is not None:
            graph.replay()
        else:
            self._draft_burst(mode)

    def _capture_speculation(self, warmup_steps: int) -> None:
        saved_position = int(self.position)
        saved_token = self.token.clone()
        graphs: dict[tuple[str, int], torch.cuda.CUDAGraph] = {}
        draft_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        modes = ("greedy", "sampled") if self._sampled_launches else ("greedy",)
        try:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self._prepare_stream(stream)
            for mode in modes:
                for steps in SPECULATION_BURSTS:
                    if 2 * steps + 2 > self.cache_rows:
                        break
                    graphs[mode, steps] = self._record(
                        lambda steps=steps, mode=mode: self._spec_burst(steps, mode), warmup_steps, stream
                    )
                draft_graphs[mode] = self._record(lambda mode=mode: self._draft_burst(mode), warmup_steps, stream)
        except Exception:
            graphs, draft_graphs = {}, {}
        self._spec_graphs = graphs
        self._draft_graphs = draft_graphs
        self.position.fill_(saved_position)
        self.token.copy_(saved_token)
        self._spec_live = False

    def _record(self, run: Callable[[], object], warmup_steps: int, stream: torch.cuda.Stream) -> torch.cuda.CUDAGraph:
        with torch.cuda.stream(stream):
            for _ in range(max(1, warmup_steps)):
                self.position.fill_(1)
                self.accepted.fill_(1)
                run()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        self.position.fill_(1)
        with torch.cuda.graph(graph, stream=stream):
            run()
        torch.cuda.synchronize(self.device)
        return graph

    @torch.no_grad()
    def _check_speculation(self) -> None:
        vocab = int(self.model.config.vocab_size)
        count = SPECULATION_CHECK_TOKENS
        length = min(TILE + TILE // 2, self.max_len - count - 2)
        if length < 2:
            self.speculative = False
            return
        ids = torch.randint(2, vocab, (1, length), generator=torch.Generator().manual_seed(1))
        runs: list[list[int]] = []
        try:
            for speculate in (False, True):
                self.prefill(ids)
                self.configure_sampling(1.0, 1, 1.0)
                first = self.sample()
                rest = self._speculate(count) if speculate else [self.advance() for _ in range(count)]
                runs.append([first, *rest[:count]])
        finally:
            self.reset()
            self._greedy = False
            self.spec_steps = self.spec_tokens = 0
        if runs[0] != runs[1]:
            self.speculative = False
            self.speculation_note = "speculative decoding disagreed with single steps on this GPU, so it is off"
