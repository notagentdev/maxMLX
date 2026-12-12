# Copyright © 2026 Apple Inc.
#
# Qwen4 MoE (Qwen4-35B-A3B, model_type "qwen4_moe") for mlx-lm 0.31, vendored
# from ml-explore/mlx-lm main `mlx_lm/models/qwen4_exp/` (merged 2026-11-16)
# with PR #2140 "Add Qwen4 MoE" (MIT) until a release ships it. Local changes:
#
# * The module tree is `language_model.model.layers...`, as mlx-vlm saves a
#   checkpoint. The per-layer quantization entries of a pack (8-bit routers)
#   and the mapped expert store find their modules by checkpoint name.
# * The MoE block is mlx-lm 0.31's Qwen3NextSparseMoeBlock and the gated delta
#   net extends its Qwen3.5 class. The weights and the math are upstream's;
#   the classes are the ones maxMLX's decode kernels are bound for.
# * The n-gram table is not a parameter. Its rows come from a mapped file,
#   gathered lazily on the CPU stream (qwen4_ngram.py).
# * The layer loop paces a prefill itself (prefill_pacing.py only knows
#   models that end in a norm).
# * No fused sparse prefill kernel (mlx-lm 0.31 has no kernels module): a
#   prefill past the indexer budget uses the masked path, and from
#   `sparse_prefill_min_context` on the gather path.
# * A paced prefill evaluates its attention in blocks (the indexer's key
#   blocks, the queries of the masked and of the gather path): see
#   `_settle`.
# * A decode row or a verify window runs a hyper-connection in three Metal
#   kernels (qwen4_hc.py; the first also adds the block output before it, so
#   the layer loop hands that write on instead of adding it) and a delta net
#   between its projections in one (qwen4_gdn.py); a decode row's MoE router
#   is two short kernels (qwen4_router.py).
# * A verify window can keep its accepted rows (`prefix_capture`,
#   qwen4_prefix.py): the delta nets and the n-gram layer record for it.
# * The indexer's cache holds what the indexer reads (`QSAIndexerCache`): one
#   key a block and the newest raw keys, an eighth of a `KVCache` in token
#   rows. MAXMLX_QWEN4_INDEXER_CACHE=tokens gives the token rows back.

import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models import cache as _lm_cache
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import compute_g, gated_delta_update
from mlx_lm.models.qwen3_5 import GatedDeltaNet as Qwen3_5GatedDeltaNet
from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

from . import qwen4_gdn, qwen4_hc, qwen4_router, qwen4_window
from . import qwen4_prefix as prefix_capture
from .qwen4_ngram import open_ngram

# splitmix64 and n-gram hash constants.
_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1, _M2 = 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_PRIME_1 = 10007

# The prefill top k scores this many key blocks at a time, so that only one
# block of scores is alive.
_TOPK_KEY_BLOCK = 4096
# The gather prefill reads the keys of this many queries at a time (64 and 128
# take the same time, 64 a third of a GiB less: see `_settle`).
_QUERY_BLOCK = 64
# The masked prefill scores this many queries at a time, fewer when a block's
# scores (heads x queries x keys) would pass `_MASKED_BLOCK_SCORES` a head.
_MASKED_QUERY_BLOCK = 256
_MASKED_BLOCK_SCORES = 1 << 23

# The raw keys of this many newest tokens are part of an indexer cache's state;
# the cache itself keeps up to twice as many (`QSAIndexerCache`).
_INDEXER_TAIL = 64

# A forward of at least this many positions evaluates its hidden state every
# few layers (MAXMLX_MLX_PREFILL_PACE, 0 disables): prefill_pacing.py's bound
# on what a prefill keeps in flight under wide command buffers.
_MIN_PACED_TOKENS = 32


def _pace() -> int:
    try:
        return max(0, int(os.environ.get("MAXMLX_MLX_PREFILL_PACE", "4").strip()))
    except ValueError:
        return 4


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, str(default)).strip()))
    except ValueError:
        return default


def _paced(cache: Any, positions: int) -> bool:
    """A forward the layer loop paces: it may evaluate as it goes."""
    return cache is not None and positions >= _MIN_PACED_TOKENS and _pace() > 0


def _settle(*arrays: mx.array) -> None:
    """Evaluate a block of a paced prefill before the next one is built.

    MLX allocates an op's output when it encodes the op, and frees it when the
    command buffer that holds the op completes. With the wide command buffers
    of the decode (metal_env.py) the encoder runs far ahead of the GPU, so a
    chain of blocks that `mx.depends` only puts in order has ALL its blocks
    allocated at once. An evaluation per block keeps one block alive.

    Measured 2026-12-07 on one attention layer with Qwen4-35B-A3B's sizes
    (M1 Max, random weights, a chunk of 2048 queries, 400 ops / 1024 MB a
    command buffer; working memory = MLX's peak over what the layer held
    before, GiB; s a chunk):

        context            8k      16k     24k     32k     65k     131k
        path               masked  masked  masked  gather  gather  gather
        chained, GiB       0.86    1.61    2.37    (see below)
        settled, GiB       0.36    0.67    0.61    0.93    0.93    0.93
        chained, s         0.097   0.165   0.244
        settled, s         0.078   0.139   0.190   0.20    0.22    0.26

    The chained gather path took 2.6-3.0 GiB for 512 queries and, in a real
    prefill with chunks of 2048, 10.3 GiB over the model (MLX peak 30.5 GiB
    from 32 768 tokens on, the machine in swap). The chained key-block steps
    of the indexer took 0.4 / 1.3 / 3.1 GiB at 32k / 65k / 131k. The settled
    rows equal the chained ones bit for bit, on both paths. At 262k the
    settled gather path took 0.93 GiB and 0.32 s."""
    mx.eval(*arrays)


# A verify window (one sequence, 2 .. _MIN_PACED_TOKENS - 1 rows) hands the GPU
# its graph every this many layers while the CPU builds the next ones
# (MAXMLX_QWEN4_WINDOW_FLUSH, 0: the whole graph is built first, then run).
# Building a window's graph takes the CPU 7 ms, and a round that waits for its
# tokens leaves the GPU idle for all of it. Measured 2026-12-06 (M1 Max, same
# tokens): 3 rows 33.7 -> 27.1 ms, 4 rows 39.5 -> 32.8 ms at 4; 8 and 10 gain
# 1 ms less, 20 half.
_WINDOW_FLUSH = _env_int("MAXMLX_QWEN4_WINDOW_FLUSH", 4)
# The same for a forward of one row (MAXMLX_QWEN4_ROW_FLUSH): a row a loop
# waits for went 22.4 -> 18.4 ms; the pipelined decode, whose next graph is
# built while the GPU runs anyway, stayed at 16.9 ms.
_ROW_FLUSH = _env_int("MAXMLX_QWEN4_ROW_FLUSH", 4)
# The widest part of a window the MoE block's fused kernels take in one call
# (MAXMLX_QWEN4_MOE_PART, 0: a window wider than the kernels goes to the stock
# ops); see `_moe_rows`.
_MOE_PART = _env_int("MAXMLX_QWEN4_MOE_PART", 3)
# A flushed forward names its n-gram rows' pages to the kernel at its own end
# (1), or leaves them to the start of the next forward (0); see
# `Qwen4Model.__call__` and qwen4_ngram `read_ahead`.
_NGRAM_ADVICE_AT_END = _env_int("MAXMLX_QWEN4_NGRAM_ADVICE_AT_END", 1)


@dataclass
class TextArgs(BaseModelArgs):
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_parameters: Dict[str, Any]
    eos_token_id: Any
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    hc_count: int
    hc_lowrank: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ple_embed_dim: int
    ple_layer_ids: List[int]
    # Optional, with the reference's defaults. config.json has no `seed` (n-gram hash).
    ple_conv_kernel_size: int = 4
    seed: int = 1234
    layer_types: List[str] = field(default_factory=list)
    full_attention_interval: int = 4
    output_gate_type: Optional[str] = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    # The reference renormalizes the top-k router scores (Qwen3NextSparseMoeBlock reads this).
    norm_topk_prob: bool = True
    # QSA reads only the picked keys (False: masked dense attention over all keys).
    sparse_attention: bool = True
    # Prefill reads the picked keys from this cache length on; below, the masked path.
    sparse_prefill_min_context: int = 32768
    rope_theta: float = field(init=False)
    partial_rotary_factor: float = field(init=False)

    def __post_init__(self) -> None:
        self.rope_theta = float(self.rope_parameters["rope_theta"])
        self.partial_rotary_factor = float(
            self.rope_parameters.get("partial_rotary_factor", 1.0)
        )
        self.output_gate_type = self.output_gate_type or self.hidden_act
        if not self.layer_types:
            k = self.full_attention_interval
            self.layer_types = [
                "full_attention" if (i + 1) % k == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        # transformers saves the QSA layers as "indexed_attention".
        self.layer_types = [
            "full_attention" if t == "indexed_attention" else t
            for t in self.layer_types
        ]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: Dict[str, Any]
    text: TextArgs = field(init=False)

    def __post_init__(self) -> None:
        self.text = TextArgs.from_dict(self.text_config)

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(model_type=params["model_type"], text_config=params)
        return super().from_dict(params)


class RMSNorm(nn.Module):
    """RMSNorm, optionally per `group_size` slice; `weight` holds the folded `1 + w`.

    The checkpoint stores `w`, and the reference normalizes and scales by
    `1 + w` in float32. So `weight` is float32 and so is the norm: bf16 has
    steps of 1/128 at 1, and a `1 + w` rounded to it is off by up to 0.39%
    (measured on Qwen4-35B-A3B, mean 0.1-0.17% over every such norm)."""

    def __init__(self, dim: int, *, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        y = x.astype(mx.float32)
        if self.group_size is None:
            return mx.fast.rms_norm(y, self.weight, eps=self.eps).astype(dtype)
        shape = y.shape
        y = y.reshape(*shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, eps=self.eps).reshape(shape)
        return (y * self.weight).astype(dtype)


def _keep_last(x: mx.array, *, n: int, lengths: Optional[mx.array]) -> mx.array:
    """The last `n` steps of `x`; a right padded row ends at its length."""
    if lengths is None:
        # A copy: a slice would keep all of `x` alive in the cache.
        return mx.contiguous(x[:, -n:])
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


class RMSNormGated(nn.Module):
    """Gated RMSNorm; the checkpoint stores `weight` as is."""

    def __init__(self, dim: int, *, activation: str, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return (out * act(gate.astype(mx.float32))).astype(x.dtype)


class GatedDeltaNet(Qwen3_5GatedDeltaNet):
    """Qwen3.5's gated delta net with Qwen4's output gate (`output_gate_type`)
    and the reference's l2norm eps. The attribute names are the parent's."""

    # The reference adds this to sum(x^2); `mx.fast.rms_norm` adds its eps to
    # mean(x^2), so the forward scales it by 1 / head_k_dim.
    qk_eps = 1e-6

    def __init__(self, args: TextArgs):
        super().__init__(args)
        self.A_log = mx.zeros(self.num_v_heads)
        self.norm = RMSNormGated(
            self.head_v_dim, activation=args.output_gate_type, eps=args.rms_norm_eps
        )
        # The four input projections as one matmul for a decode row (None: not
        # tried, False: not for these weights).
        self._fused = None
        # Everything between the projections as one kernel (qwen4_gdn.py).
        self._step = None

    def _projections(self, inputs: mx.array):
        """qkv, z, b and a of `inputs`. One decode row takes them from ONE
        quantized matmul over the four weights stacked (3 launches less in
        each of the 30 layers): MLX's one-row kernel computes every output row
        alone, so the stacked result is the separate one bit for bit. That is
        checked on a probe row when the weights are stacked; anything else
        keeps the four layers (MAXMLX_QWEN4_GDN_FUSED=0 always).

        A verify window keeps the four layers: the stacked weights through the
        small-M kernel give the same bits there, but no time (2026-12-07, one
        process: 3 rows 22.51 against 22.44 ms, 4 rows 26.60 against 26.69)."""
        if inputs.shape[0] == 1 and inputs.shape[1] == 1 and not self.training:
            if self._fused is None:
                self._fused = _stack_projections(
                    [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a],
                    inputs.dtype,
                ) or False
            if self._fused:
                project, splits = self._fused
                return mx.split(project(inputs), splits, axis=-1)
        return (
            self.in_proj_qkv(inputs),
            self.in_proj_z(inputs),
            self.in_proj_b(inputs),
            self.in_proj_a(inputs),
        )

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        qkv, z, b, a = self._projections(inputs)
        if (
            B == 1
            and S <= qwen4_gdn.max_rows()
            and mask is None
            and cache is not None
            and cache[0] is not None
            and cache[1] is not None
            and cache.lengths is None
            and self._step is not False
            and not self.training
            and qkv.dtype == mx.bfloat16
            and cache[0].dtype == mx.bfloat16
            and cache[1].dtype == mx.float32
        ):
            if self._step is None:
                self._step = (qwen4_gdn.bind(self) if qwen4_gdn.enabled() else None) or False
            g = compute_g(self.A_log, a, self.dt_bias) if self._step else None
            if g is not None and g.dtype == mx.float32:
                conv_state, state = cache[0], cache[1]
                records = prefix_capture.sink()
                if records is not None:
                    # What a replay of the window's first rows needs.
                    records[id(self)] = ("step", qkv, z, b, g, conv_state, state)
                out, cache[1], cache[0] = self._step(qkv, z, b, g, conv_state, state)
                cache.advance(S)
                return self.out_proj(out)
        z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)

        conv_state = (
            cache[0]
            if (cache is not None and cache[0] is not None)
            else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        )
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            cache[0] = _keep_last(
                conv_input, n=self.conv_kernel_size - 1, lengths=cache.lengths
            )
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, S, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)

        # L2-normalize q and k; the head_k_dim ** -0.5 readout scale is folded into q.
        inv_scale = self.head_k_dim**-0.5
        rms_eps = self.qk_eps * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)

        state = cache[1] if cache is not None else None
        records = prefix_capture.sink()
        if records is not None and cache is not None and mask is None and cache.lengths is None:
            # What this layer's state after any row of the window is made from.
            records[id(self)] = (conv_input, q, k, v, a, b, state)
        out, state = gated_delta_update(
            q, k, v, a, b, self.A_log, self.dt_bias, state, mask,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)

        return self.out_proj(self.norm(out, z).reshape(B, S, -1))

    def recorded_rows(self, rec) -> int:
        """The rows of the window a capture's record of this layer covers."""
        if isinstance(rec[0], str):
            return rec[1].shape[1]
        return rec[0].shape[1] - (self.conv_kernel_size - 1)

    def kept(self, rec, keep: int):
        """The conv state and the recurrent state after the first `keep` rows
        of a recorded window: the recurrence alone runs again."""
        if isinstance(rec[0], str):
            _, qkv, z, b, g, conv_state, state = rec
            _, state, conv_state = self._step(
                qkv[:, :keep], z[:, :keep], b[:, :keep], g[:, :keep], conv_state, state
            )
            return conv_state, state
        conv_input, q, k, v, a, b, state = rec
        conv_state = mx.contiguous(conv_input[:, keep : keep + self.conv_kernel_size - 1])
        _, state = gated_delta_update(
            q[:, :keep], k[:, :keep], v[:, :keep], a[:, :keep], b[:, :keep],
            self.A_log, self.dt_bias, state, None, use_kernel=not self.training,
        )
        return conv_state, state


def _stack_projections(lins, dtype):
    """(matmul over the stacked weights of `lins`, split points), or None when
    the layers do not stack or a probe row does not give their outputs bit for
    bit."""
    if os.environ.get("MAXMLX_QWEN4_GDN_FUSED", "1").strip() == "0":
        return None
    first = lins[0]
    if not all(
        isinstance(lin, nn.QuantizedLinear)
        and "bias" not in lin
        and int(lin.bits) == int(first.bits)
        and int(lin.group_size) == int(first.group_size)
        and getattr(lin, "mode", "affine") == getattr(first, "mode", "affine")
        and lin.weight.shape[1] == first.weight.shape[1]
        for lin in lins
    ):
        return None
    weight = mx.concatenate([lin.weight for lin in lins], axis=0)
    scales = mx.concatenate([lin.scales for lin in lins], axis=0)
    biases = mx.concatenate([lin.biases for lin in lins], axis=0)
    mx.eval(weight, scales, biases)
    group_size, bits = int(first.group_size), int(first.bits)
    mode = getattr(first, "mode", "affine")

    def project(x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, weight, scales=scales, biases=biases, transpose=True,
            group_size=group_size, bits=bits, mode=mode,
        )

    sizes = [int(lin.weight.shape[0]) for lin in lins]
    splits = [sum(sizes[: i + 1]) for i in range(len(sizes) - 1)]
    # Its own key: the probe must not move the sampler's random state.
    width = first.weight.shape[1] * 32 // bits
    probe = mx.random.normal((1, 1, width), key=mx.random.key(0)).astype(dtype)
    want = mx.concatenate([lin(probe) for lin in lins], axis=-1)
    got = project(probe)
    if want.dtype != got.dtype or not mx.array_equal(want.view(mx.uint8), got.view(mx.uint8)):
        return None
    return project, splits


def _stack(parts: List[Tuple[Optional[mx.array], int]], *, newest_last: bool) -> Optional[mx.array]:
    """The rows [b, n, d] of groups of sequences (None: `b` sequences without
    rows) as one array [sum b, max n, d]. Shorter rows get zeros at the front
    when they end at the newest token, else at the back."""
    have = [a for a, _ in parts if a is not None]
    if not have:
        return None
    n = max(a.shape[1] for a in have)
    d, dtype = have[0].shape[2], have[0].dtype
    out = []
    for a, rows in parts:
        if a is None:
            a = mx.zeros((rows, n, d), dtype)
        elif a.shape[1] < n:
            gap = (n - a.shape[1], 0) if newest_last else (0, n - a.shape[1])
            a = mx.pad(a, [(0, 0), gap, (0, 0)])
        out.append(a)
    return out[0] if len(out) == 1 else mx.concatenate(out, axis=0)


class QSAIndexerCache(_lm_cache._BaseCache):
    """The indexer's cache: the key of each complete block and the newest raw keys.

    The indexer reads one key a block of `ratio` tokens and the raw keys of the
    block that is not complete yet. A `KVCache` in token rows (the other cache
    `QSAIndexer` takes) holds 2 * ratio keys a block for that. This cache holds

    * `blocks` [B, blocks, d]: the key of block j of a sequence at row j, and
    * `tail` [B, <= 2 * keep, d]: a sequence's newest raw keys, the newest last.

    The tail is longer than a block because of `trim`: a trim leaves a block
    unfinished whose raw keys must still be there. A trim finds them as long as
    it takes no more rows than the tail holds beyond that block (`keep` rows
    always); one that does not raises instead of leaving a wrong cache. The
    state carries the newest `keep` raw keys.

    Batches follow `BatchKVCache`, which holds the attention's keys beside this
    cache: every sequence ends at the last buffer column, `left_padding` counts
    the columns before a sequence's first token, and a prompt of unequal lengths
    is processed right-padded between `prepare` and `finalize`. Blocks are
    numbered from a sequence's first token, so padding moves nothing here.
    """

    step = 256  # the block buffer grows by this many blocks

    def __init__(self, ratio: int, keep: int = _INDEXER_TAIL):
        self.ratio = int(ratio)
        self.keep = max(int(keep), self.ratio)
        self._clear()

    def _clear(self) -> None:
        self.blocks: Optional[mx.array] = None
        self.tail: Optional[mx.array] = None
        self._idx = 0  # buffer columns: the rows of the attention cache
        # Columns before each sequence's first token. None: no padding, and the
        # sequences (one entry stands for all of them) are alike.
        self._pad: Optional[List[int]] = None
        # In a right-padded prompt: the column each sequence's tokens end at.
        self._ends: Optional[List[int]] = None
        self._right: Optional[List[int]] = None
        self._cut = 0  # the newest rows of `tail` that a trim took
        self._known = [0]  # the raw keys of each sequence that `tail` holds
        self._placed = True  # False: a state was set and its meta state not yet

    # -- what the indexer reads ------------------------------------------------------

    @property
    def left_padding(self) -> Optional[mx.array]:
        return None if self._pad is None else mx.array(self._pad)

    @property
    def offset(self):
        """The position of the next token in its sequence: an int, or an array
        with one position a sequence of a batch."""
        if self._pad is None:
            return self._idx
        return mx.array([self._idx - p for p in self._pad])

    def block_keys(self, blocks: int, like: mx.array) -> mx.array:
        """The keys of blocks 0 .. `blocks` - 1 of each sequence, [B, blocks, d].
        Rows past a sequence's own blocks hold no key: the indexer masks them."""
        self._room(like.shape[0], blocks, like.shape[-1], like.dtype)
        return self.blocks if self.blocks.shape[1] == blocks else self.blocks[:, :blocks]

    def arrays(self) -> Tuple[mx.array, ...]:
        return tuple(a for a in (self.blocks, self.tail) if a is not None)

    def _lengths(self) -> List[int]:
        """The tokens of each sequence in the buffer."""
        pads = [0] if self._pad is None else self._pad
        ends = [self._idx] * len(pads) if self._ends is None else self._ends
        return [max(0, min(self._idx, e) - p) for p, e in zip(pads, ends)]

    def _tail_rows(self) -> Optional[mx.array]:
        """The tail without the rows a trim took."""
        if self.tail is None:
            return None
        rows = self.tail.shape[1] - self._cut
        if rows <= 0:
            return None
        return self.tail if self._cut == 0 else self.tail[:, :rows]

    def _room(self, rows: int, blocks: int, d: int, dtype: Any) -> None:
        have = 0 if self.blocks is None else self.blocks.shape[1]
        if have >= blocks:
            return
        more = mx.zeros((rows, -(-(blocks - have) // self.step) * self.step, d), dtype)
        self.blocks = more if self.blocks is None else mx.concatenate([self.blocks, more], axis=1)

    # -- growing ---------------------------------------------------------------------

    def append(self, raw_k: mx.array, block_keys: Callable[[mx.array, int], mx.array]) -> int:
        """Add the raw keys [B, S, d] of S new columns and return the buffer's
        columns. `block_keys(rows, first)` gives the keys of the complete blocks
        that `rows` [b, m * ratio, d] hold; the first is block `first` of its
        sequence."""
        if not self._placed:
            raise ValueError("the indexer cache got a state without its meta state")
        B, S, d = raw_k.shape
        r, t0 = self.ratio, self._idx
        pads = [0] if self._pad is None else self._pad
        if self._pad is not None and len(pads) != B:
            raise ValueError(f"the indexer cache holds {len(pads)} sequences, the forward has {B}")
        ends = [t0 + S] * len(pads) if self._ends is None else self._ends
        # Per sequence: its columns [lo, hi) of the new ones and its tokens before them.
        spans = []
        for p, e in zip(pads, ends):
            lo = min(S, max(0, p - t0))
            spans.append((lo, max(lo, min(S, e - t0)), max(0, min(t0, e) - p)))
        old = self._tail_rows()
        if len(set(spans)) == 1 and len(set(self._known)) == 1:
            # Sequences that are alike (a single one is): one set of operations.
            (lo, hi, n0), known = spans[0], self._known[0]
            x = raw_k if (lo, hi) == (0, S) else raw_k[:, lo:hi]
            new, tail, known = self._advance(x, old, n0, known, block_keys)
            if new is not None:
                self._room(B, n0 // r + new.shape[1], d, raw_k.dtype)
                self.blocks[:, n0 // r : n0 // r + new.shape[1]] = new
            self.tail, self._known = tail, [known] * len(pads)
        else:
            tails, knowns = [], []
            for b, ((lo, hi, n0), known) in enumerate(zip(spans, self._known)):
                row = None if old is None else old[b : b + 1]
                new, tail, known = self._advance(raw_k[b : b + 1, lo:hi], row, n0, known, block_keys)
                if new is not None:
                    self._room(B, n0 // r + new.shape[1], d, raw_k.dtype)
                    self.blocks[b : b + 1, n0 // r : n0 // r + new.shape[1]] = new
                tails.append((tail, 1))
                knowns.append(known)
            self.tail, self._known = _stack(tails, newest_last=True), knowns
        self._cut = 0
        self._idx = t0 + S
        return self._idx

    def _advance(self, x: mx.array, old: Optional[mx.array], n0: int, known: int, block_keys):
        """For sequences of `n0` tokens that get the raw keys `x` [b, c, d]: the
        keys of the blocks this completes (None: no block), the tail after it
        and the raw keys that tail holds of a sequence."""
        r, c, cap = self.ratio, x.shape[1], 2 * self.keep
        if c == 0:
            return None, old, known
        p = n0 % r
        new = None
        if (p + c) // r:
            if p > known:
                raise ValueError("the indexer cache does not hold the raw keys of its unfinished block")
            rows = x if p == 0 else mx.concatenate([old[:, old.shape[1] - p :], x], axis=1)
            full = (p + c) // r * r
            new = block_keys(rows if rows.shape[1] == full else rows[:, :full], n0 // r)
        if c >= cap:
            tail = x if c == cap else x[:, c - cap :]
        elif old is None:
            tail = x
        else:
            tail = mx.concatenate([old, x], axis=1)
            if tail.shape[1] > cap:
                tail = tail[:, tail.shape[1] - cap :]
        return new, tail, min(cap, known + c)

    # -- the cache interface of mlx-lm -----------------------------------------------

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self._idx, n)
        if n <= 0:
            return 0
        if self._ends is not None:
            raise ValueError("the indexer cache cannot trim inside a right-padded prompt")
        for length, known in zip(self._lengths(), self._known):
            # The raw keys of the block the trim leaves unfinished.
            if known - n < max(0, length - n) % self.ratio:
                raise ValueError(
                    f"the indexer cache holds a sequence's newest {known} raw keys: "
                    f"a trim of {n} rows needs older ones"
                )
        self._known = [max(0, k - n) for k in self._known]
        self._cut += n
        self._idx -= n
        return n

    def size(self) -> int:
        return self._idx

    def empty(self) -> bool:
        return self._idx == 0

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.arrays())

    @property
    def state(self):
        """(block keys, newest raw keys). The positions are in the meta state."""
        tail = self._tail_rows()
        ref = tail if tail is not None else self.blocks
        if ref is None:
            return ()
        B, d = ref.shape[0], ref.shape[2]
        n = max(self._lengths()) // self.ratio
        if self.blocks is None or n == 0:
            blocks = mx.zeros((B, 0, d), ref.dtype)
        else:
            blocks = self.blocks if self.blocks.shape[1] == n else self.blocks[:, :n]
        rows = min(self.keep, max(self._known))
        if tail is None or rows == 0:
            tail = mx.zeros((B, 0, d), ref.dtype)
        elif tail.shape[1] > rows:
            tail = tail[:, tail.shape[1] - rows :]
        return blocks, tail

    @state.setter
    def state(self, v) -> None:
        self._clear()
        if v is None or len(v) == 0:
            return
        blocks, tail = v
        self.blocks = blocks if blocks.shape[1] else None
        self.tail = tail if tail.shape[1] else None
        self._placed = False

    @property
    def meta_state(self):
        def text(values):
            return "" if values is None else ",".join(str(int(v)) for v in values)

        known = [min(self.keep, k) for k in self._known]
        return (str(self._idx), str(self.ratio), str(self.keep), text(self._pad), text(known))

    @meta_state.setter
    def meta_state(self, v) -> None:
        idx, ratio, keep, pad, known = v
        self._idx, self.ratio, self.keep = int(idx), int(ratio), int(keep)
        self._pad = [int(i) for i in pad.split(",")] if pad else None
        self._known = [int(i) for i in known.split(",")]
        self._placed = True

    # -- batches (the calls of mlx-lm's batch generator) -------------------------------

    @classmethod
    def merge(cls, caches: List["QSAIndexerCache"]) -> "QSAIndexerCache":
        """Single sequences as one batch, padded on the left to the longest."""
        if any(c._pad is not None or c._ends is not None for c in caches):
            raise ValueError("the indexer cache merges single sequences")
        first = caches[0]
        lengths = [c._idx for c in caches]
        out = cls(first.ratio, first.keep)
        out._idx = max(lengths)
        out._pad = [out._idx - n for n in lengths]
        out._known = [c._known[0] for c in caches]
        out.blocks = _stack(
            [(None if c.blocks is None or n < c.ratio else c.blocks[:, : n // c.ratio], 1)
             for c, n in zip(caches, lengths)],
            newest_last=False,
        )
        out.tail = _stack([(c._tail_rows(), 1) for c in caches], newest_last=True)
        return out

    def extract(self, idx: int) -> "QSAIndexerCache":
        """Sequence `idx` as a cache of its own, without padding."""
        out = type(self)(self.ratio, self.keep)
        row = 0 if self._pad is None else idx
        n, known = self._lengths()[row], self._known[row]
        if self.blocks is not None and n >= self.ratio:
            out.blocks = mx.contiguous(self.blocks[idx : idx + 1, : n // self.ratio])
        tail = self._tail_rows()
        if tail is not None and known:
            out.tail = mx.contiguous(tail[idx : idx + 1, tail.shape[1] - known :])
        out._idx, out._known = n, [known]
        return out

    def filter(self, batch_indices) -> None:
        """Keep the given sequences, then drop the padding all of them share."""
        if self._pad is None:
            raise ValueError("the indexer cache filters a batch")
        keep = batch_indices.tolist() if hasattr(batch_indices, "tolist") else batch_indices
        keep = [int(i) for i in keep]
        if keep != list(range(len(self._pad))):
            rows = mx.array(keep)
            tail = self._tail_rows()
            self.blocks = None if self.blocks is None else self.blocks[rows]
            self.tail, self._cut = (None if tail is None else tail[rows]), 0
            self._pad = [self._pad[i] for i in keep]
            self._known = [self._known[i] for i in keep]
            if self._ends is not None:
                self._ends = [self._ends[i] for i in keep]
                self._right = [self._right[i] for i in keep]
        shift = min(self._pad)
        if shift > 0:
            self._pad = [p - shift for p in self._pad]
            self._idx -= shift
            if self._ends is not None:
                self._ends = [e - shift for e in self._ends]

    def extend(self, other: "QSAIndexerCache") -> None:
        """Add the sequences of another batch."""
        if self._pad is None or other._pad is None or self._ends is not None or other._ends is not None:
            raise ValueError("the indexer cache extends a batch with a batch")
        top = max(self._idx, other._idx)
        mine, theirs = len(self._pad), len(other._pad)
        self.blocks = _stack([(self.blocks, mine), (other.blocks, theirs)], newest_last=False)
        self.tail = _stack(
            [(self._tail_rows(), mine), (other._tail_rows(), theirs)], newest_last=True
        )
        self._cut = 0
        self._pad = [p + top - self._idx for p in self._pad] + [
            p + top - other._idx for p in other._pad
        ]
        self._known = self._known + other._known
        self._idx = top

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None) -> None:
        if left_padding is not None:
            if self._idx:
                raise ValueError("Left padding can only be added to an empty indexer cache")
            pads = [0] * len(left_padding) if self._pad is None else self._pad
            self._pad = [p + int(q) for p, q in zip(pads, left_padding)]
            self._known = [0] * len(self._pad)
        if right_padding is not None and max(right_padding) > 0:
            if lengths is None or self._pad is None:
                raise ValueError("a right-padded prompt needs a batch and its lengths")
            self._ends = [self._idx + int(n) for n in lengths]
            self._right = [int(p) for p in right_padding]

    def finalize(self) -> None:
        """The attention cache rolls the right padding to the left: the sequences
        start that many columns later."""
        if self._right is not None:
            self._pad = [p + q for p, q in zip(self._pad, self._right)]
            self._ends = self._right = None


# `CacheList.from_state` finds a cache's class by its name in mlx-lm's cache module.
if not hasattr(_lm_cache, QSAIndexerCache.__name__):
    setattr(_lm_cache, QSAIndexerCache.__name__, QSAIndexerCache)


def _indexer_cache(indexer: "QSAIndexer") -> Any:
    """The indexer cache of a new request (MAXMLX_QWEN4_INDEXER_CACHE: `blocks`,
    the default, or `tokens` for a `KVCache` in token rows)."""
    if os.environ.get("MAXMLX_QWEN4_INDEXER_CACHE", "blocks").strip().lower() == "tokens":
        return KVCache()
    return QSAIndexerCache(indexer.compress_ratio)


def _indexer_arrays(cache: Any) -> Tuple[mx.array, ...]:
    if isinstance(cache, QSAIndexerCache):
        return cache.arrays()
    return (cache.keys, cache.values)


class QSAIndexer(nn.Module):
    """Select, per query, a budget of compressed key blocks."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.token_budget = args.indexer_budget
        self.compress_ratio = args.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + args.indexer_kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        self.rope = nn.RoPE(rotary_dim, base=args.rope_theta)
        # Block n starts at position n * compress_ratio.
        self.block_rope = nn.RoPE(
            rotary_dim, base=args.rope_theta, scale=self.compress_ratio
        )

    def _update_cache(
        self, raw_k: mx.array, cache: Any, pad: Optional[mx.array]
    ) -> mx.array:
        """Add the raw keys to the cache and return all of them. The values buffer
        holds the key of each complete block at the block's last row; no other row is
        read. In token rows, the block keys follow trim, save/load and batching of the
        cache without other code."""
        S = raw_k.shape[1]
        r = self.compress_ratio
        # The values of the new rows are written below.
        keys = cache.update_and_fetch(raw_k[:, None], raw_k[:, None])[0][:, 0]
        n = keys.shape[1]
        # Each new row gets the mean of the r rows that end at it. Rows before row 0
        # are zeros: they are in no block.
        start = n - S - (r - 1)
        rows = keys[:, max(start, 0) :]
        if start < 0:
            rows = mx.pad(rows, [(0, 0), (-start, 0), (0, 0)])
        # Window i is rows i to i + r - 1 of `rows`, as a strided view.
        B, m, d = rows.shape
        windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
        pooled = windows.astype(mx.float32).mean(axis=2).astype(keys.dtype)
        # Row t gets RoPE at t - pad - (r - 1): the first token of a block ending at t.
        offset = start if pad is None else start - pad
        block_keys = self.rope(self.k_layernorm(pooled), offset=offset)
        cache.values[..., n - S : n, :] = block_keys[:, None]
        return keys

    def _block_keys(self, rows: mx.array, first: int) -> mx.array:
        """The keys of the complete blocks that `rows` [B, m * r, d] hold; the
        first is block `first` of its sequence (`QSAIndexerCache.append`)."""
        B, n, d = rows.shape
        r = self.compress_ratio
        pooled = rows.reshape(B, n // r, r, d).astype(mx.float32).mean(axis=2)
        keys = self.block_rope(self.k_layernorm(pooled.astype(rows.dtype)), offset=first)
        return keys.astype(rows.dtype)

    def __call__(self, x: mx.array, cache: Optional[Any] = None):
        """The key positions of each query and their mask, [B, S, (k + 1) * r]: the
        picked blocks, then the query's own partial block. None when all keys fit in
        the budget (causal attention)."""
        B, S, _ = x.shape
        r = self.compress_ratio
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
        # One key head (`indexer_kv_heads` is 1).
        raw_k = qk[..., split:].reshape(B, S, self.head_dim)

        offset = cache.offset if cache is not None else 0
        if not isinstance(offset, int):
            # A `BatchKVCache` adds the new rows to its offset array in place
            # (`+=` keeps the object): take the positions before the update.
            offset = offset + 0
        # With left padding, each row's blocks start at its first real token.
        pad = getattr(cache, "left_padding", None)
        compact = isinstance(cache, QSAIndexerCache)
        if compact:
            kv_len = cache.append(raw_k, self._block_keys)
        else:
            if cache is not None:
                raw_k = self._update_cache(raw_k, cache, pad)
            kv_len = raw_k.shape[1]

        # Every visible token fits in the budget: the causal mask is enough.
        if kv_len <= self.token_budget:
            return None

        n_blocks = kv_len // r
        if compact:
            block_keys = cache.block_keys(n_blocks, raw_k)
        elif cache is None:
            blocks = raw_k[:, : n_blocks * r].reshape(B, n_blocks, r, self.head_dim)
            block_keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
            block_keys = self.block_rope(self.k_layernorm(block_keys))
        elif pad is None:
            block_keys = cache.values[:, 0, r - 1 : n_blocks * r : r]
        else:
            # A block that runs past the buffer is never visible.
            ends = pad[:, None] + mx.arange(r - 1, n_blocks * r, r)
            ends = mx.minimum(ends, kv_len - 1)[..., None]
            block_keys = mx.take_along_axis(cache.values[:, 0], ends, axis=1)

        q = self.q_layernorm(q).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset).astype(mx.float32)

        # Only blocks fully in the query's past; positions exclude the padding.
        if isinstance(offset, int):
            n_complete = (offset + 1 + mx.arange(S)) // r
            all_visible = offset + 1 >= n_blocks * r
        else:
            q_pos = offset.reshape(-1, 1) + mx.arange(S)
            n_complete = mx.maximum(q_pos + 1, 0) // r
            all_visible = False
        n_complete = mx.broadcast_to(n_complete, (B, S))

        # Top k of the sum over heads of relu(q.k). Few queries (decode, speculative
        # verify) score all key blocks at once.
        k = min(self.block_topk, n_blocks)
        step = n_blocks if S <= 16 else max(_TOPK_KEY_BLOCK, k)
        paced = _paced(cache, S) and not self.training
        best = ids = None
        for s0 in range(0, n_blocks, step):
            kb = block_keys[:, s0 : s0 + step]
            if best is not None:
                kb = mx.depends(kb, best)
            scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
            scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
            cols = mx.arange(s0, s0 + kb.shape[1])
            if not all_visible:
                scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
            cols = mx.broadcast_to(cols, scores.shape)
            if best is not None:
                scores = mx.concatenate([best, scores], axis=-1)
                cols = mx.concatenate([ids, cols], axis=-1)
            top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
            top = mx.stop_gradient(top)
            best = mx.take_along_axis(scores, top, axis=-1)
            ids = mx.take_along_axis(cols, top, axis=-1)
            if paced and s0 + step < n_blocks:
                _settle(best, ids)

        # The picked blocks, then each query's own partial block (the reference's
        # `tail`): its positions up to the query.
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
        if pad is not None:
            tok = tok + pad[:, None, None]
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (
            tok <= mx.arange(kv_len - S, kv_len)[:, None]
        )
        # The own block can run past the buffer: those positions are masked.
        return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)


def _masked_block(kv_len: int) -> int:
    """The queries of one block of the masked prefill at this cache length."""
    return max(32, min(_MASKED_QUERY_BLOCK, _MASKED_BLOCK_SCORES // max(kv_len, 1)))


def _key_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    """The selection as a dense mask [B, 1, S, kv_len]."""
    B, S, _ = tok.shape
    # The other positions go to a dropped column.
    tok = mx.where(valid, tok, kv_len)
    keep = mx.zeros((B, S, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok, mx.array(True), axis=-1)[:, None, :, :kv_len]


class Attention(nn.Module):
    """Qwen Sparse Attention: gated attention whose queries read the key
    blocks an indexer picks, once the context exceeds its budget."""

    def __init__(self, args: TextArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        d = args.hidden_size
        # q_proj also carries the output gate.
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(
            int(args.head_dim * args.partial_rotary_factor), base=args.rope_theta
        )
        self.indexer = QSAIndexer(args)
        self.sparse_attention = args.sparse_attention
        self.sparse_prefill_min_context = args.sparse_prefill_min_context

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = x.shape
        # `cache` holds the attention keys and values, then the indexer's cache
        # (`QSAIndexerCache`, or a `KVCache` in token rows).
        kv_cache, idx_cache = (
            (cache[0], cache[1]) if cache is not None else (None, None)
        )
        offset = kv_cache.offset if kv_cache is not None else 0

        q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)

        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)

        selection = self.indexer(x, idx_cache)
        # A hand-built quantized cache gives (packed keys, scales, biases) and uses
        # the masked path (quantized SDPA).
        quantized = hasattr(kv_cache, "bits")
        kv_len = (k[0] if quantized else k).shape[2]
        # Decode always reads only the picked keys. Sparse prefill supports one sequence;
        # below its minimum context the masked path is faster.
        sparse = (
            selection is not None
            and self.sparse_attention
            and not self.training
            and not quantized
            and (S == 1 or (B == 1 and kv_len >= self.sparse_prefill_min_context))
        )
        # A paced prefill evaluates its query blocks one after the other.
        paced = _paced(kv_cache, S) and not self.training

        if sparse:
            # A slice of the cache buffers is not contiguous: gather from them.
            keys, values = (
                (kv_cache.keys, kv_cache.values) if kv_cache is not None else (k, v)
            )
            out = self._sparse_attention(q, keys, values, *selection, paced=paced)
        elif selection is not None and paced and not quantized and S > _masked_block(kv_len):
            out = self._masked_blocks(q, k, v, *selection)
        else:
            if selection is not None:
                # The selection is causal and has no padding: it replaces `mask`.
                mask = _key_mask(*selection, kv_len)
            elif kv_cache is not None:
                # Nothing reads the indexer cache: keep its graph from growing.
                kv_cache.keys = mx.depends(kv_cache.keys, _indexer_arrays(idx_cache))
            out = scaled_dot_product_attention(
                q, k, v, cache=kv_cache, scale=self.scale, mask=mask
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _masked_blocks(
        self, q: mx.array, k: mx.array, v: mx.array, tok: mx.array, valid: mx.array
    ) -> mx.array:
        """The masked path of a paced prefill: a block of queries at a time, each
        evaluated before the next (`_settle`). A query's row does not depend on
        the other queries of its call: the rows equal the whole chunk's."""
        S, kv_len = q.shape[2], k.shape[2]
        block = _masked_block(kv_len)
        outs = []
        for s0 in range(0, S, block):
            s1 = min(S, s0 + block)
            mask = _key_mask(tok[:, s0:s1], valid[:, s0:s1], kv_len)
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, s0:s1], k, v, scale=self.scale, mask=mask
                )
            )
            _settle(outs[-1])
        return mx.concatenate(outs, axis=2)

    def _sparse_attention(
        self,
        q: mx.array,
        keys: mx.array,
        values: mx.array,
        tok: mx.array,
        valid: mx.array,
        *,
        paced: bool = False,
    ) -> mx.array:
        """Attention of each query over its selected key positions only (gather + SDPA).
        A paced prefill evaluates each query block before the next (`_settle`)."""
        B, H, S, _ = q.shape
        if S == 1:
            # Copy whole rows of the flat [B * kv_heads * T, D] buffers: (b, g, t) is
            # row (b * kv_heads + g) * T + t. Faster than take_along_axis for B > 1.
            T = keys.shape[2]
            first = mx.arange(0, B * self.n_kv_heads * T, T).reshape(B, -1, 1)
            rows = first + tok[:, :1]
            k = mx.take(keys.reshape(-1, keys.shape[-1]), rows, axis=0)
            v = mx.take(values.reshape(-1, values.shape[-1]), rows, axis=0)
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=valid[:, None]
            )
        # B is 1. One SDPA call per kv head: each query is a batch entry, with the G
        # heads as its rows. Query blocks run one after the other to keep the gathered
        # keys small.
        G = H // self.n_kv_heads
        outs = []
        for s0 in range(0, S, _QUERY_BLOCK):
            s1 = min(S, s0 + _QUERY_BLOCK)
            idx = tok[0, s0:s1]
            if outs and not paced:
                idx = mx.depends(idx, outs[-1])
            mask = valid[0, s0:s1, None, None]
            out = []
            for g in range(self.n_kv_heads):
                k = mx.take(keys[0, g], idx, axis=0)[:, None]
                v = mx.take(values[0, g], idx, axis=0)[:, None]
                qg = q[0, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2)[:, None]
                out.append(
                    mx.fast.scaled_dot_product_attention(
                        qg, k, v, scale=self.scale, mask=mask
                    )
                )
            outs.append(mx.concatenate(out, axis=2)[:, 0])
            if paced:
                _settle(outs[-1])
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, *, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _ngram_multipliers(*, vocab_size: int, ngram_size: int, seed: int) -> List[int]:
    """Odd hash multipliers, small enough that `token * multiplier` fits in int64."""
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    return [
        2 * (_splitmix64((seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1
        for i in range(ngram_size)
    ]


class NGramEmbedding(nn.Module):
    """N-gram hash tables, one per head, as ONE row space on the SSD: head h's
    row r is global row `offset[h] + r` of the checkpoint's shards."""

    def __init__(self, args: TextArgs, *, ple_layer_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = (
            args.eos_token_id[0]
            if isinstance(args.eos_token_id, list)
            else args.eos_token_id
        )
        self.head_dim = args.ple_embed_dim // self.ngram_heads

        sizes, offsets, total = [], [], 0
        for h in range(self.ngram_heads):
            g = ple_layer_index * self.ngram_heads + h
            s = _nth_prime_after(args.ngram_vocab_size_base - 1, count=g + 1)
            sizes.append(s)
            offsets.append(total)
            total += s
        self.head_vocab_sizes = sizes
        self.table_rows = total

        mults = _ngram_multipliers(
            vocab_size=args.vocab_size,
            ngram_size=self.ngram_size,
            seed=args.seed + _PRIME_1 * ple_layer_index,
        )
        # Not parameters: rebuilt from the config, checked in `sanitize`.
        self._mults = mx.array(mults, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)
        # (checkpoint directory, table name prefix), then the opened store.
        self._source = None
        self._store = None

    def bind(self, model_dir: str, prefix: str) -> None:
        """Name the checkpoint files this table is read from (opened on first use)."""
        self._source = (model_dir, prefix)
        self._store = None

    @property
    def store(self):
        if self._store is None:
            if self._source is None:
                raise RuntimeError(
                    "the n-gram table has no checkpoint directory: load through "
                    "mlx_lm.load, call attach_ngram_store(model, model_dir), or "
                    "set MAXMLX_QWEN4_DIR"
                )
            store = open_ngram(self._source[0], self._source[1], self.head_dim)
            if store.rows < self.table_rows:
                raise ValueError(
                    f"n-gram table has {store.rows} rows, the config needs {self.table_rows}"
                )
            self._store = store
        return self._store

    def __call__(self, ids: mx.array, cache: Optional[Any] = None) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        # Slot 3 holds `token ^ eos`: XOR with eos again gives the token, and
        # the zeros that batching puts in a new row read as EOS (no tokens yet).
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
            records = prefix_capture.sink()
            if records is not None and cache.lengths is None:
                records[id(self)] = history

        tokens = self._ngram_tokens(history.astype(mx.int64))

        # Step s gives the hash of the (s+1)-gram.
        mixed = tokens[0] * self._mults[0]
        rows = []
        for s in range(1, n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            lo = (s - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        rows = mx.concatenate(rows, axis=-1) + self._offsets
        return self._lookup(rows)

    def _lookup(self, rows: mx.array) -> mx.array:
        """Global rows [B, S, heads] -> their embeddings, heads side by side."""
        B, S, H = rows.shape
        store = self.store
        if store.lazy:
            # The host names the rows' pages to the kernel (qwen4_ngram).
            store.read_ahead(rows)
            emb = store.lookup(rows.reshape(-1))
        else:
            import numpy as np

            # The shard reader needs the rows on the host: one sync per forward.
            mx.eval(rows)
            emb = store.dequantize(np.array(rows, copy=False))
        return emb.reshape(B, S, H * self.head_dim)

    def advise_watched(self) -> None:
        """Name the pages of the last decode row's lookup to the kernel
        (`MappedNGramTable.read_ahead`)."""
        store = self._store
        if store is not None and store.lazy:
            store.advise_watched()

    def _ngram_tokens(self, history: mx.array) -> List[mx.array]:
        """x[t], x[t-1], ... for the new tokens; `history` starts with the n-1
        tokens before them. Older tokens past an EOS read as EOS."""
        n, eos = self.ngram_size, self.eos_token_id
        new = history.shape[1] - (n - 1)
        # HF's `_shift_right_ignore_eos`, at the new positions only.
        tokens = [history[:, n - 1 :], history[:, n - 2 : n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s : n - 1 - s + new]
            tokens.append(mx.where(tokens[-1] == eos, eos, older))
        return tokens


class PLELayer(nn.Module):
    def __init__(self, args: TextArgs, *, ple_layer_index: int):
        super().__init__()
        self.d = args.hidden_size
        self.hc = args.hc_count
        hc_dim = self.d * self.hc
        self.ple_embedding = NGramEmbedding(args, ple_layer_index=ple_layer_index)
        k = args.ple_conv_kernel_size
        dilation = args.ngram_size
        self.short_conv_state_len = (k - 1) * dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.d, bias=False)
        self.norm_key = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_query = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=k,
            groups=hc_dim,
            dilation=dilation,
            bias=False,
        )

    def __call__(
        self,
        hidden: mx.array,
        ids: mx.array,
        cache: Optional[Any] = None,
        *,
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        if mask is not None:
            # Padding reads as EOS, like the start of a prompt.
            ids = mx.where(mask, ids, self.ple_embedding.eos_token_id)
        emb = self.ple_embedding(ids, cache)

        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc, self.d)

        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = mx.sigmoid(gate) * value[..., None, :]
        gated = gated.reshape(*gated.shape[:-2], -1)
        if mask is not None:
            gated = mx.where(mask[..., None], gated, 0)

        return gated + self._short_conv(self.norm_conv(gated), cache)

    def _short_conv(self, x: mx.array, cache: Optional[Any]) -> mx.array:
        n = self.short_conv_state_len
        state = (
            cache[2]
            if (cache is not None and cache[2] is not None)
            else mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype)
        )
        full = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[2] = _keep_last(full, n=n, lengths=cache.lengths)
            records = prefix_capture.sink()
            if records is not None and cache.lengths is None:
                records[id(self)] = full
        return nn.silu(self.conv1d(full))


class GatedResidual(nn.Module):
    """The hyper-connection mix: one hidden-size input for a block out of the
    `hc_count` residual streams, and the gains its output is added back with."""

    def __init__(self, args: TextArgs, *, use_combine: bool = True):
        super().__init__()
        self.hc = args.hc_count
        self.d = args.hidden_size
        self.lowrank = args.hc_lowrank
        self.use_combine = use_combine
        hc_dim = self.hc * self.d
        self.hc_norm = RMSNorm(hc_dim, group_size=self.d, eps=args.rms_norm_eps)
        # The checkpoint's `input_mix_weight_down`, then its `block_inject_weight`
        # as the last hc rows: one matmul for both. Not the checkpoint's name,
        # so that a loader which installs checkpoint arrays by parameter path
        # (mlx-optiq's fast_quantized_load, which `mt serve` loads with) does
        # not put the shorter array here.
        down = self.lowrank + (self.hc if use_combine else 0)
        self.mix_down = nn.Linear(hc_dim, down, bias=False)
        self.input_mix_weight_up = nn.Linear(self.lowrank, hc_dim, bias=False)
        # The decode kernels, bound at the first decode row or window (None:
        # not tried, False: these weights are not the kernels').
        self._fused = None

    def __call__(self, hyper: mx.array):
        _, mixed, inject = self.read(hyper)
        return (mixed, inject) if self.use_combine else mixed

    def read(self, hyper: mx.array, write: Optional[Tuple[mx.array, mx.array]] = None):
        """(streams, mixed, inject) for the streams `hyper` plus `write`: a
        block output and its gains that are not added to `hyper` yet (see
        `_inject`). `streams` is that sum, `inject` None without gains.

        On a decode row the kernels add the write themselves (qwen4_hc.py): the
        row's chain is two kernels shorter."""
        if (
            hyper.shape[0] == 1
            and hyper.shape[1] <= qwen4_hc.max_rows()
            and hyper.dtype == mx.bfloat16
            and self._fused is not False
            and not self.training
        ):
            if self._fused is None:
                self._fused = (qwen4_hc.bind(self) if qwen4_hc.enabled() else None) or False
            if self._fused:
                if write is not None and not (
                    write[0].dtype == mx.bfloat16
                    and write[1].dtype == mx.bfloat16
                    and write[0].shape == (*hyper.shape[:2], self.d)
                    and write[1].shape == (*hyper.shape[:2], self.hc)
                ):
                    hyper, write = _inject(hyper, *write), None
                return self._fused(hyper, write)
        if write is not None:
            hyper = _inject(hyper, *write)
        normed = self.hc_norm(hyper)
        down = self.mix_down(normed)
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return hyper, mixed, None
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return hyper, mixed, inject


def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    """Add `x` to every hyper-connection stream, scaled per stream."""
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


def _moe_parts(rows: int, widest: int) -> Tuple[int, ...]:
    """`rows` in the fewest parts of at most `widest` rows, as even as they go."""
    count = -(-rows // widest)
    base, more = divmod(rows, count)
    return tuple(base + 1 if i < more else base for i in range(count))


def _moe_rows(block, x: mx.array) -> mx.array:
    """The MoE block on the rows `x`.

    A decode row takes the block with the short router stage
    (qwen4_router.py). The fused whole-block kernels (whole_moe.py) serve one
    sequence of 2 or 3 rows; a wider window fell to the stock ops (31
    primitives a block instead of 5, and 14.5 of the 30.4 ms of a 4-row
    window). The block has no term across rows, so a wider window goes
    through the kernels in parts of at most `_MOE_PART` rows: each row is the
    row those kernels give it in a window of their own."""
    row = qwen4_router.route(block, x)
    if row is not None:
        return row(x)
    rows = x.shape[1]
    if _MOE_PART and x.ndim == 3 and x.shape[0] == 1 and rows > _MOE_PART and x.dtype == mx.bfloat16:
        from .. import whole_moe

        routes = whole_moe._ROUTES.get(id(block))
        parts = _moe_parts(rows, _MOE_PART)
        if routes and all(n in routes for n in parts):
            out, at = [], 0
            for n in parts:
                out.append(_moe_rows(block, x[:, at : at + n]))
                at += n
            return mx.concatenate(out, axis=1)
    return block(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, *, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args)
        self.mlp = Qwen3NextSparseMoeBlock(args)
        # `ple_layer_ids` counts layers from 1.
        if layer_idx + 1 in args.ple_layer_ids:
            ple_index = args.ple_layer_ids.index(layer_idx + 1)
            self.ple = PLELayer(args, ple_layer_index=ple_index)
        else:
            self.ple = None
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)
        # A block drafter's reader of this layer's mixer input (qwen4_dflash2).
        self.draft_tap = None

    def __call__(
        self,
        h: mx.array,
        *,
        mask: Any,
        conv_mask: Optional[mx.array],
        cache: Optional[Any],
        ids: mx.array,
    ) -> mx.array:
        h, write = self.step(h, None, mask=mask, conv_mask=conv_mask, cache=cache, ids=ids)
        return _inject(h, *write)

    def step(
        self,
        h: mx.array,
        write: Optional[Tuple[mx.array, mx.array]],
        *,
        mask: Any,
        conv_mask: Optional[mx.array],
        cache: Optional[Any],
        ids: mx.array,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        """The layer on the streams `h` plus `write`, the block output (and its
        gains) of the layer before that is not added to `h` yet. Returns the
        streams before this layer's last write, and that write: the next read
        adds it (`GatedResidual.read`)."""
        if self.ple is not None:
            if write is not None:
                h, write = _inject(h, *write), None
            h = h + self.ple(h, ids, cache, mask=conv_mask)

        h, x, inject = self.attn_hyper_connection.read(h, write)
        if self.draft_tap is not None:
            self.draft_tap(x)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)

        h, x2, inject2 = self.mlp_hyper_connection.read(h, (x, inject))
        return h, (_moe_rows(self.mlp, x2), inject2)


class Qwen4Model(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.hc = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention = args.layer_types.index("full_attention")
        self.first_linear = args.layer_types.index("linear_attention")
        self._ple_layers = tuple(i for i, l in enumerate(self.layers) if l.ple is not None)
        # True: return the streams [B, T, hc * d] and leave the final mix to
        # the output head (see `streams_output`).
        self.streams_out = False
        # A block drafter's reader (qwen4_dflash2): it is told where each
        # forward starts, the tapped layers then hand it their rows.
        self.draft_tap = None

    def __call__(
        self,
        ids: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        # N-gram rows a forward left to this one (see the end of this call):
        # the loop has their token now.
        for i in self._ple_layers:
            self.layers[i].ple.ple_embedding.advise_watched()
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        pace = _pace() if (cache is not None and h.shape[1] >= _MIN_PACED_TOKENS) else 0
        if cache is None:
            cache = [None] * len(self.layers)

        # Each kind of layer shares the mask of its first layer.
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        if self.draft_tap is not None:
            # The first row's position is where the attention cache ends.
            at = attn_cache[0].offset if attn_cache is not None else 0
            self.draft_tap.begin(
                id(attn_cache) if attn_cache is not None else 0,
                at if isinstance(at, int) and h.shape[0] == 1 else -1,
                h.shape[1],
            )

        flush = 0
        if not pace and attn_cache is not None and h.shape[0] == 1:
            flush = _ROW_FLUSH if h.shape[1] == 1 else _WINDOW_FLUSH
        h = mx.tile(h, (1, 1, self.hc))
        # The last block output of a layer is added to the streams by the read
        # that follows it (`DecoderLayer.step`).
        write = None
        for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True)):
            h, write = layer.step(h, write, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
            if pace and (i + 1) % pace == 0:
                mx.eval(h, *write)
            elif flush and (i + 1) % flush == 0 and i + 1 < len(self.layers):
                mx.async_eval(h, *write)
        if flush and _NGRAM_ADVICE_AT_END:
            # The n-gram rows of this forward hash a token the GPU may still
            # compute; they are scheduled alone (qwen4_ngram `read_ahead`).
            # Wait for them here and name their pages to the kernel: the
            # gather starts at this moment, and all layers but the last few
            # are dispatched, so the GPU has its work. A loop evaluates that
            # token next anyway. Without the flushes (a batch) nothing is
            # dispatched yet: the next forward names the rows.
            for i in self._ple_layers:
                self.layers[i].ple.ple_embedding.advise_watched()
        if self.streams_out:
            return h if write is None else _inject(h, *write)
        return self.hyper_connection_mixer.read(h, write)[1]


class TextModel(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.args = args
        self.model = Qwen4Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # The first forward gives this model's quantized projections the class
        # that takes the small-M kernel for a window of 5 to 8 rows
        # (qwen4_window.py); the loader quantizes after this constructor.
        self._widened = False

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        if not self._widened:
            self._widened = True
            qwen4_window.widen(self)
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    @property
    def layers(self) -> List[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> List[Any]:
        caches = []
        for layer in self.layers:
            if layer.layer_type == "full_attention":
                # The attention keys and values, then the indexer's keys.
                caches.append(CacheList(KVCache(), _indexer_cache(layer.self_attn.indexer)))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches


def streams_output(text: "TextModel") -> None:
    """From now on `text.model(...)` returns the hyper-connection streams
    [B, T, hc * d] and `text.lm_head` takes them: it mixes them first. A mixed
    state [.., d] still goes straight to the head, and the model's logits do
    not change.

    Qwen4's MTP head reads the streams BEFORE the final mix. maxMLX's
    speculative loop takes `text.model(...)` as the state for an MTP head and
    scores it with `text.lm_head`; with this, both hold for Qwen4 as they are."""
    if text.args.tie_word_embeddings:
        raise ValueError("the streams output needs an lm_head (untied embeddings)")
    head, mixer = text.lm_head, text.model.hyper_connection_mixer
    width = mixer.hc * mixer.d
    if mixer.hc < 2:
        raise ValueError("one stream: the model's state is the mixed state")
    if not getattr(type(head), "takes_streams", False):
        # Before the head's class is derived: a wide window's head row takes
        # the small-M kernel too (qwen4_window.py), whichever comes first,
        # this call or the model's first forward.
        qwen4_window.widen(text)
        base = type(head)

        def call(self, x: mx.array) -> mx.array:
            if x.shape[-1] == width:
                x = mixer(x)
            # Looked up at the call: a later patch of the base class holds.
            return base.__call__(self, x)

        # The same module with the same parameters; only its call is wider.
        head.__class__ = type(
            base.__name__ + "OverStreams", (base,), {"__call__": call, "takes_streams": True}
        )
    text.model.streams_out = True


def load_mtp_drafter(model, model_dir: str, k: int, weights_path: Optional[str] = None):
    """The speculative drafter from this checkpoint's own MTP head (qwen4_mtp.py)."""
    from . import qwen4_mtp

    return qwen4_mtp.load(model, model_dir, k, weights_path=weights_path)


def load_drafter(model, model_dir: str, draft_ref: str, k: int):
    """This architecture's own drafter for `--draft-model <draft_ref>`, or None
    when the reference is none of them (the worker then loads it its usual
    way): "mtp" is the checkpoint's MTP head, a directory with a DFlash2 draft
    is the block drafter (qwen4_dflash2.py)."""
    if draft_ref.lower() == "mtp":
        return load_mtp_drafter(model, model_dir, k)
    config = os.path.join(draft_ref, "config.json")
    if os.path.isfile(config):
        with open(config) as f:
            if json.load(f).get("architectures") == ["DFlash2DraftModel"]:
                from . import qwen4_dflash2

                return qwen4_dflash2.load_for_worker(model, draft_ref, k)
    return None


# Norms stored as `w` for a `1 + w` scale; `linear_attn.norm` is not one.
_FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)

_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.")
_NGRAM_TABLE = ".ple.ple_embedding.ngram_embedding."


def _merge_linears(weights: Dict[str, mx.array], parts: List[str], *, target: str) -> None:
    """Concatenate the layers `parts` into `target` along the output axis,
    with their scales and biases when quantized. One part is a rename."""
    for name in ("weight", "scales", "biases"):
        keys = [f"{p}.{name}" for p in parts]
        if all(k in weights for k in keys):
            arrays = [weights.pop(k) for k in keys]
            weights[f"{target}.{name}"] = (
                arrays[0] if len(arrays) == 1 else mx.concatenate(arrays, axis=-2)
            )


def _checkpoint_dir() -> Optional[str]:
    """The directory mlx-lm is loading from, or None.

    mlx-lm hands `sanitize` the weights but not their path, and the n-gram
    store needs the files. `load_model(model_path, ...)` is on the stack while
    `sanitize` runs, so its argument is read there; MAXMLX_QWEN4_DIR overrides."""
    env = os.environ.get("MAXMLX_QWEN4_DIR", "").strip()
    if env:
        return env
    frame = sys._getframe(1)
    while frame is not None:
        path = frame.f_locals.get("model_path")
        if path is not None:
            path = str(path)
            if os.path.isfile(os.path.join(path, "config.json")):
                return path
        frame = frame.f_back
    return None


def attach_ngram_store(model, model_dir: str, *, open_now: bool = True) -> int:
    """Read every n-gram table of `model` from the checkpoint in `model_dir`.
    Opened here, so that a first load writes the mapped table (minutes, once)
    and not the first forward; `open_now=False` leaves it to the first use."""
    count = 0
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            table = layer.ple.ple_embedding
            table.bind(model_dir, f"language_model.model.layers.{i}{_NGRAM_TABLE}")
            if open_now:
                table.store
            count += 1
    return count


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(args.text)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        return self.language_model(inputs, cache, input_embeddings)

    def _check_ngram_constant(self, key: str, value: mx.array) -> None:
        layer = int(key.split(".layers.")[1].split(".")[0])
        table = self.layers[layer].ple.ple_embedding
        rebuilt = {
            "layer_multipliers": table._mults,
            "ngram_heads_vocab_sizes": table._sizes,
            "ngram_heads_offsets": table._offsets,
        }[key.rsplit(".", 1)[1]]
        if not mx.array_equal(rebuilt, value.astype(rebuilt.dtype)):
            raise ValueError(
                f"{key}: the n-gram hash constants rebuilt from the config do "
                f"not match the checkpoint ({rebuilt.tolist()} vs "
                f"{value.tolist()}); check `seed` and the hash parameters"
            )

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        # HF and mlx-vlm (`shards.{i}` n-gram names) store the `_FOLD_ONE` norms
        # as `w` for a `1 + w` scale; other checkpoints already hold `1 + w`.
        fold = any(
            k.startswith("model.language_model.")
            or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
            for k in weights
        )

        out: Dict[str, mx.array] = {}
        for k, v in weights.items():
            # Not in this text port: the MTP head and the vision tower.
            if k.startswith(("mtp.", "model.mtp.")):
                continue
            if k.startswith(
                ("model.visual.", "model.vision_tower.", "visual.", "vision_tower.")
            ):
                continue

            # Names: HF `model.language_model.X`, mlx-vlm `language_model.model.X`,
            # text-only `model.X`. The module tree is mlx-vlm's.
            if k.startswith("model.language_model."):
                k = "language_model.model." + k[len("model.language_model.") :]
            elif not k.startswith("language_model."):
                k = "language_model." + k

            # The n-gram hash constants: check them against the config, then drop.
            if k.endswith(_NGRAM_CONSTANTS):
                self._check_ngram_constant(k, v)
                continue

            # The n-gram table is read from the shard files, never loaded.
            k = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1.", k)
            if _NGRAM_TABLE in k:
                continue

            # The experts stack as (E, out, in); gate_up_proj holds gate, then up.
            if k.endswith("mlp.experts.gate_up_proj"):
                base = k[: -len("experts.gate_up_proj")]
                mid = v.shape[-2] // 2
                out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
                out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
                continue
            if k.endswith("mlp.experts.down_proj"):
                base = k[: -len("experts.down_proj")]
                out[base + "switch_mlp.down_proj.weight"] = v
                continue

            # torch (C, 1, K) to mlx (C, K, 1); a converted weight has shape[1] > 1.
            if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
                v = v.transpose(0, 2, 1)
            if fold and k.endswith(_FOLD_ONE):
                # In float32: see RMSNorm.
                v = 1.0 + v.astype(mx.float32)
            out[k] = v

        # The mix down, with the checkpoint's block inject where there is one,
        # becomes `mix_down` (see GatedResidual).
        for k in [k for k in out if k.endswith("input_mix_weight_down.weight")]:
            p = k[: -len("input_mix_weight_down.weight")]
            parts = [p + "input_mix_weight_down"]
            if p + "block_inject_weight.weight" in out:
                parts.append(p + "block_inject_weight")
            _merge_linears(out, parts, target=p + "mix_down")

        model_dir = _checkpoint_dir()
        if model_dir is not None:
            attach_ngram_store(self, model_dir)
        return out

    @property
    def layers(self) -> List[DecoderLayer]:
        return self.language_model.model.layers

    def make_cache(self) -> List[Any]:
        return self.language_model.make_cache()

    @property
    def quant_predicate(self):
        def predicate(path: str, _: nn.Module):
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8}
            return _NGRAM_TABLE not in path

        return predicate

    @property
    def cast_predicate(self):
        def predicate(path: str) -> bool:
            # The folded norm scales stay float32 (see RMSNorm).
            return not path.endswith("A_log") and not path.endswith(_FOLD_ONE)

        return predicate


def register() -> bool:
    """Make this module importable as `mlx_lm.models.qwen4_moe`, unless mlx-lm
    ships the architecture itself. Importing the module registers it, so
    MAXMLX_MLX_PREIMPORT=maxmlx.mlx_backend.archs.qwen4_moe is enough to serve."""
    target = "mlx_lm.models.qwen4_moe"
    if target in sys.modules:
        return sys.modules[target] is sys.modules[__name__]
    if importlib.util.find_spec(target) is not None:
        return False
    sys.modules[target] = sys.modules[__name__]
    return True


register()
