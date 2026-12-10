"""DFlash2 block drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2).

One draft forward proposes `block_size - 1` tokens after a verified anchor
token; the target verifies them. The draft is a small causal transformer
(5 layers here) that has no context of its own: it attends to keys and values
made from the target's hidden rows of the verified tokens.

    block rows   [anchor, MASK, MASK, ...]     token-table rows of the target
    context      per verified token: the target rows of `target_layer_ids`,
                 concatenated, `fc` -> `hidden_norm`, then every layer's own
                 k_proj / v_proj (k through k_norm and RoPE at its position)
    each layer   norm -> conv -> attention -> conv -> add,
                 norm -> conv -> MLP -> conv -> add
                 (conv: a two-tap grouped convolution along the block whose
                 kernel comes from the sublayer's input)
    proposals    final norm, the target's vocabulary head, top-k per slot,
                 then a low-rank transition score between adjacent slots
                 picks one path through the candidates

The target rows a Qwen4 draft reads at layer id L are the mix of the streams
that layer L + 1 hands to its mixer (`DecoderLayer.draft_tap` in qwen4_moe).

Ported from SGLang `python/sglang/srt/models/dflash.py` (Apache-2.0) and
SpecForge `specforge/modeling/draft` (MIT); the capture point as Splash's
`Qwen4ExpTarget.cpp` writes it.
"""
from __future__ import annotations

import atexit
import json
import os
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .. import topk_kernel


class DraftTap:
    """Collects the rows the draft reads from the target's forwards. Per
    forward: the key of its cache (0: none), the position of its first row
    (-1: unknown), its row count T and one array [1, T, hidden] per tapped
    layer, in layer order.

    `keep` > 0 bounds what an unread tap holds (a long prompt, a request that
    decodes without the drafter): forwards before the last `keep` rows go."""

    def __init__(self, count: int, keep: int = 0):
        self.count = count
        self.keep = keep
        self.forwards: List[Tuple[int, int, int, List[mx.array]]] = []
        self._held = 0

    def begin(self, key: int, position: int, rows: int) -> None:
        """A forward starts: the model calls this before its layers run."""
        if self.keep:
            while self.forwards and self._held - self.forwards[0][2] >= self.keep:
                self._held -= self.forwards.pop(0)[2]
        self.forwards.append((key, position, rows, []))
        self._held += rows

    def __call__(self, x: mx.array) -> None:
        self.forwards[-1][3].append(x)

    def clear(self) -> None:
        self.forwards, self._held = [], 0

    def take_forwards(self) -> List[Tuple[int, int, int, List[mx.array]]]:
        forwards = self.forwards
        self.clear()
        return forwards

    def take(self) -> mx.array:
        """The rows of the forward(s) since the last take: [T, count * hidden]."""
        forwards = self.take_forwards()
        if not forwards or any(len(f[3]) != self.count for f in forwards):
            raise ValueError(f"no forward, or one without its {self.count} tapped layers")
        steps = [mx.concatenate([r[0] for r in f[3]], axis=-1) for f in forwards]
        return steps[0] if len(steps) == 1 else mx.concatenate(steps, axis=0)


def install_taps(text: Any, layer_ids: Sequence[int], keep: int = 0) -> DraftTap:
    """Make the target's text model hand the draft its rows. `layer_ids` are
    the draft's `target_layer_ids`; id L is read at layer L + 1."""
    layers = text.model.layers
    if list(layer_ids) != sorted(layer_ids) or layer_ids[-1] + 1 >= len(layers):
        raise ValueError(f"target layer ids {list(layer_ids)} do not fit {len(layers)} layers")
    tap = DraftTap(len(layer_ids), keep)
    for layer in layers:
        layer.draft_tap = None
    for i in layer_ids:
        layers[i + 1].draft_tap = tap
    text.model.draft_tap = tap
    return tap


def remove_taps(text: Any) -> None:
    text.model.draft_tap = None
    for layer in text.model.layers:
        layer.draft_tap = None


def _rms(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


# The tokens a draft proposes from while the text stays in them (Splash,
# docs/models.md and runtime/model/QwenHybridLayout.hpp, kQwenDraftVocabulary):
# the Qwen vocabulary of 248,320 holds English and code first, Chinese from
# 95,726 to 148,274, then its other scripts, and its chat, tool and thinking
# tokens from 248,044. The first 148,288 tokens and those from 248,000 on are
# 59.8% of the vocabulary head's rows. The target verifies over its whole
# head, so only the proposals can change, never the tokens' distribution.
QWEN_DRAFT_VOCABULARY = (148_288, 248_000)
# A draft is narrow once this many of the newest tokens, the anchor the last,
# lie in the narrow vocabulary (Splash's rule).
NARROW_AFTER = 64


def _head_rows(head: Any, first: int, last: int) -> Optional[Callable[[mx.array], mx.array]]:
    """The rows first .. last - 1 of a 4-bit vocabulary head as a head of
    their own (slices of its arrays, no copy), or None for a head that is not
    a plain affine QuantizedLinear."""
    if not isinstance(head, nn.QuantizedLinear) or "bias" in head or str(getattr(head, "mode", "affine")) != "affine":
        return None
    if getattr(head, "biases", None) is None or not 0 <= first < last <= head.weight.shape[0]:
        return None
    width = int(head.weight.shape[1]) * 32 // int(head.bits)
    lin = nn.QuantizedLinear(width, last - first, bias=False, group_size=head.group_size, bits=head.bits)
    lin.weight, lin.scales, lin.biases = head.weight[first:last], head.scales[first:last], head.biases[first:last]
    return lin


# The small-M kernel (verify_qmm) takes up to 4 rows; MLX's own quantized
# matmul is slow just above them. A block of 5 to 8 rows gives its rows to a
# quantized projection in parts of at most 4. Measured 2026-12-07 (M1 Max, one
# draft alone, narrow head): 5 rows 6.61 -> 6.12 ms, 6 rows 9.50 -> 6.86 ms,
# 7 rows 10.89 -> 7.05 ms (4 rows: 5.43 ms).
_ROW_PART = 4


def _in_parts(call: Callable[[mx.array], mx.array]) -> Callable[[mx.array], mx.array]:
    """`call` (rows in, rows out) with 5 to 8 rows given in parts of at most
    `_ROW_PART`; fewer rows, and the many rows of a context, go in whole."""

    def run(x: mx.array) -> mx.array:
        rows = x.shape[0]
        if rows <= _ROW_PART or rows > 2 * _ROW_PART:
            return call(x)
        return mx.concatenate([call(x[i : i + _ROW_PART]) for i in range(0, rows, _ROW_PART)], axis=0)

    return run


def _projection(weight: mx.array, quantize: Optional[Tuple[int, int]]) -> Tuple[Callable[[mx.array], mx.array], List[mx.array]]:
    """The map x [rows, in] -> x W^T of a checkpoint weight [out, in], and the
    arrays it holds. `quantize` (bits, group size) stores W the way MLX's
    affine quantization does: a block's few rows then run on the kernel a
    verify window's rows run on (verify_qmm), and a draft reads a quarter of
    the bytes."""
    if quantize is None:
        wt = weight.T
        return (lambda x: x @ wt), [wt]
    bits, group = quantize
    lin = nn.QuantizedLinear(weight.shape[1], weight.shape[0], bias=False, group_size=group, bits=bits)
    w, scales, biases = mx.quantize(weight, group_size=group, bits=bits)
    lin.weight, lin.scales, lin.biases = w, scales.astype(weight.dtype), biases.astype(weight.dtype)
    return _in_parts(lin), [lin.weight, lin.scales, lin.biases]


class DFlash2Drafter:
    def __init__(
        self,
        weights: Dict[str, mx.array],
        config: Dict[str, Any],
        *,
        embed: Callable[[mx.array], mx.array],
        head: Callable[[mx.array], mx.array],
        quantize: Optional[Tuple[int, int]] = None,
    ):
        """`quantize` (bits, group size): the layers' projections are stored
        quantized (see `_projection`); the context's `fc`, the norms, the
        convolution kernels and the selector's codebooks stay as shipped."""
        dc = config["dflash_config"]
        if config["architectures"] != ["DFlash2DraftModel"]:
            raise ValueError(f"not a DFlash2 draft: {config['architectures']}")
        if not config["is_causal"] or set(config["layer_types"]) != {"sliding_attention"}:
            raise ValueError("only causal sliding-attention drafts are built here")
        if dc.get("output_multiplier", 1.0) != 1.0 or dc.get("final_logit_softcapping") is not None:
            raise ValueError("a transform of the draft's logits is not built here")
        if dc.get("attention_sink_bias") or dc.get("attention_value_scale") is not None:
            raise ValueError("attention sinks / value scale are not built here")
        self.block = int(dc["block_size"])
        self.mask_id = int(dc["mask_token_id"])
        self.layer_ids = [int(i) for i in dc["target_layer_ids"]]
        self.hidden = int(config["hidden_size"])
        self.heads = int(config["num_attention_heads"])
        self.kv_heads = int(config["num_key_value_heads"])
        self.head_dim = int(config["head_dim"])
        self.eps = float(config["rms_norm_eps"])
        self.theta = float(config["rope_theta"])
        # HF windows count the current token: a row sees this many before it.
        self.window_left = int(config["sliding_window"]) - 1
        self.taps = int(dc["conv_kernel_size"])
        self.group = int(dc["conv_group_size"])
        self.groups = self.hidden // self.group
        self.top_k = int(dc["selector_top_k"])
        self.embed, self.head = embed, head
        # A narrow draft's head: the callables of the leading rows and of the
        # last ones, the number of leading rows, and what a column past them
        # adds to become a token id (see `narrow_vocabulary`).
        self.head_narrow: Optional[Tuple[Callable, Callable, int, int]] = None
        self.vocabulary: Optional[Tuple[int, int]] = None
        # The candidates of a slot by the two-launch top-k kernels
        # (topk_kernel.py) instead of an argpartition over the vocabulary.
        self.kernel_top = topk_kernel.enabled()
        self.dtype = weights["fc.weight"].dtype

        w = weights
        held: List[mx.array] = []

        def projection(name: str) -> Callable[[mx.array], mx.array]:
            call, arrays = _projection(w[name], quantize)
            held.extend(arrays)
            return call

        self.fc = w["fc.weight"].T
        self.hidden_norm = w["hidden_norm.weight"]
        self.norm = w["norm.weight"]
        self.layers = []
        for i in range(int(config["num_hidden_layers"])):
            p = f"layers.{i}."
            layer = {
                "in_norm": w[p + "input_layernorm.weight"],
                "post_norm": w[p + "post_attention_layernorm.weight"],
                "q_norm": w[p + "self_attn.q_norm.weight"],
                "k_norm": w[p + "self_attn.k_norm.weight"],
                "attn_conv": (w[p + "attention_conv.base_kernel"], projection(p + "attention_conv.kernel_projection.weight")),
                "mlp_conv": (w[p + "mlp_conv.base_kernel"], projection(p + "mlp_conv.kernel_projection.weight")),
            }
            held.extend([layer[n] for n in ("in_norm", "post_norm", "q_norm", "k_norm")])
            held.extend([layer["attn_conv"][0], layer["mlp_conv"][0]])
            for short, name in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                                ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"),
                                ("down", "mlp.down_proj")):
                layer[short] = projection(p + name + ".weight")
            self.layers.append(layer)
        self.sel_hidden = projection("candidate_selector.hidden_projection.weight")
        self.sel_pred = w["candidate_selector.predecessor_codebook"]
        self.sel_succ = w["candidate_selector.successor_codebook"]
        half = self.head_dim // 2
        self._inv_freq = self.theta ** (-(mx.arange(half, dtype=mx.float32) / half))
        mx.eval(self.fc, self.hidden_norm, self.norm, self.sel_pred, self.sel_succ, self._inv_freq, held)
        # A draft as one compiled function per block width (None: the ops one
        # by one). A compiled function is traced for its input shapes, so the
        # context goes in padded to a multiple of `cap_step` keys.
        self.compiled: Optional[Dict[int, Callable]] = None
        self.cap_step = 256
        self.reset()

    def narrow_vocabulary(self, head: Any, lead: int, tail: int) -> bool:
        """Let a narrow draft (`lattice(..., narrow=True)`) propose from the
        tokens below `lead` and from `tail` on only: its head pass then reads
        those rows of the vocabulary head `head` alone. False (and no change)
        for a head whose rows cannot be taken apart."""
        size = int(getattr(getattr(head, "weight", None), "shape", (0,))[0])
        if not 0 < lead < tail < size:
            return False
        low, high = _head_rows(head, 0, lead), _head_rows(head, tail, size)
        if low is None or high is None:
            return False
        mx.eval(low.parameters(), high.parameters())
        self.head_narrow, self.vocabulary = (low, high, lead, tail - lead), (lead, tail)
        return True

    def in_narrow(self, token: int) -> bool:
        """Whether a narrow draft can propose `token`."""
        return self.vocabulary is not None and (token < self.vocabulary[0] or token >= self.vocabulary[1])

    def compile(self, on: bool = True) -> None:
        """Run a draft as one compiled function (traced on its first call for
        a block width and context capacity)."""
        self.compiled = {} if on else None
        if on and not getattr(self, "_at_exit", False):
            # MLX keeps a compiled function until its Python object goes. One
            # that outlives the interpreter is freed without it: a fatal error
            # at exit. So the functions go when the interpreter stops.
            ref = weakref.ref(self)
            atexit.register(lambda: ref() is not None and ref().compile(False))
            self._at_exit = True

    # -- context ---------------------------------------------------------

    def reset(self, position: int = 0) -> None:
        """An empty context whose next token sits at `position`."""
        self.context = int(position)
        self._k: List[Optional[mx.array]] = [None] * len(self.layers)
        self._v: List[Optional[mx.array]] = [None] * len(self.layers)

    def _angles(self, positions: mx.array) -> Tuple[mx.array, mx.array]:
        """cos and sin [T, 1, head_dim / 2] of the rotation at `positions` [T]
        (every layer rotates by the same angles)."""
        ang = positions.astype(mx.float32)[:, None] * self._inv_freq[None]
        return mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]

    def _rope(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        """x [T, heads, head_dim]; the halves rotate."""
        half = self.head_dim // 2
        x = x.astype(mx.float32)
        a, b = x[..., :half], x[..., half:]
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(self.dtype)

    def _keys(self, layer: Dict[str, Any], x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        k = layer["k"](x).reshape(x.shape[0], self.kv_heads, self.head_dim)
        return self._rope(_rms(k, layer["k_norm"], self.eps), cos, sin)

    def extend(self, features: mx.array) -> None:
        """Add verified tokens to the context: `features` [T, layers * hidden],
        the target rows of the tokens at positions context .. context + T - 1."""
        t = features.shape[0]
        ctx = _rms(features.astype(self.dtype) @ self.fc, self.hidden_norm, self.eps)
        cos, sin = self._angles(mx.arange(self.context, self.context + t))
        for i, layer in enumerate(self.layers):
            k = self._keys(layer, ctx, cos, sin).transpose(1, 0, 2)
            v = layer["v"](ctx).reshape(t, self.kv_heads, self.head_dim).transpose(1, 0, 2)
            if self._k[i] is not None:
                k = mx.concatenate([self._k[i], k], axis=1)
                v = mx.concatenate([self._v[i], v], axis=1)
            # No block row sees a key further back than its window.
            self._k[i], self._v[i] = k[:, -self.window_left :], v[:, -self.window_left :]
        self.context += t
        # Started, not waited for: the next draft reads them.
        mx.async_eval(*self._k, *self._v)

    # -- one block -------------------------------------------------------

    def _conv(self, x: mx.array, delta: mx.array, base: mx.array) -> mx.array:
        """x [B, hidden]; delta [B, taps, groups]; base [taps, hidden]."""
        b = x.shape[0]
        blocks = x.reshape(b, self.groups, self.group)
        coef = base.reshape(1, self.taps, self.groups, self.group) + delta[..., None]
        out = coef[:, 0] * blocks
        for tap in range(1, self.taps):
            pad = mx.zeros((tap, self.groups, self.group), dtype=x.dtype)
            out = out + coef[:, tap] * mx.concatenate([pad, blocks[:-tap]], axis=0)
        return out.reshape(b, self.hidden)

    def _conv_in(self, x: mx.array, conv: Tuple[mx.array, mx.array]) -> Tuple[mx.array, mx.array]:
        base, projection = conv
        c = projection(x).reshape(x.shape[0], 2, self.taps, self.groups)
        return self._conv(x, c[:, 0], base[0]), c[:, 1]

    def _attention(
        self, layer: Dict[str, Any], x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array,
        k_ctx: Optional[mx.array], v_ctx: Optional[mx.array],
    ) -> mx.array:
        b = x.shape[0]
        q = layer["q"](x).reshape(b, self.heads, self.head_dim)
        q = self._rope(_rms(q, layer["q_norm"], self.eps), cos, sin).transpose(1, 0, 2)
        k = self._keys(layer, x, cos, sin).transpose(1, 0, 2)
        v = layer["v"](x).reshape(b, self.kv_heads, self.head_dim).transpose(1, 0, 2)
        if k_ctx is not None:
            k = mx.concatenate([k_ctx, k], axis=1)
            v = mx.concatenate([v_ctx, v], axis=1)
        # Query heads h share key/value head h // rep.
        rep = self.heads // self.kv_heads
        q = q.reshape(self.kv_heads, rep, b, self.head_dim).astype(mx.float32)
        scores = (q @ k[:, None].swapaxes(-1, -2).astype(mx.float32)) * (self.head_dim**-0.5)
        weights = mx.softmax(scores + mask, axis=-1).astype(self.dtype)
        out = (weights @ v[:, None]).reshape(self.heads, b, self.head_dim)
        return layer["o"](out.transpose(1, 0, 2).reshape(b, self.heads * self.head_dim))

    def _stored(self) -> int:
        return 0 if self._k[0] is None else self._k[0].shape[1]

    def _mask(self, anchor_position: int, b: int, pad: int = 0) -> mx.array:
        """[b, context keys + pad + b]: a block row sees the block rows up to
        its own and the context inside its window; `pad` columns between the
        context and the block are seen by no row."""
        stored = self._stored()
        first = anchor_position - stored
        key_pos = np.concatenate([np.arange(first, anchor_position), anchor_position + np.arange(b)])
        row_pos = anchor_position + np.arange(b)
        seen = (key_pos[None, :] <= row_pos[:, None]) & (key_pos[None, :] >= row_pos[:, None] - self.window_left)
        if pad:
            seen = np.concatenate([seen[:, :stored], np.zeros((b, pad), dtype=bool), seen[:, stored:]], axis=1)
        return mx.array(np.where(seen, 0.0, -np.inf).astype(np.float32))

    def _block(self, ids: mx.array, positions: mx.array, mask: mx.array, ks: Sequence[Any], vs: Sequence[Any]) -> mx.array:
        """The rows [b, hidden] of the block `ids` [b] at `positions` [b] over
        the context keys and values `ks`, `vs` (one per layer, or None)."""
        cos, sin = self._angles(positions)
        residual = self.embed(ids).astype(self.dtype)
        for i, layer in enumerate(self.layers):
            x, out_kernel = self._conv_in(_rms(residual, layer["in_norm"], self.eps), layer["attn_conv"])
            x = self._attention(layer, x, cos, sin, mask, ks[i], vs[i])
            residual = residual + self._conv(x, out_kernel, layer["attn_conv"][0][1])
            x, out_kernel = self._conv_in(_rms(residual, layer["post_norm"], self.eps), layer["mlp_conv"])
            gate = layer["gate"](x)
            x = layer["down"](gate * mx.sigmoid(gate) * layer["up"](x))
            residual = residual + self._conv(x, out_kernel, layer["mlp_conv"][0][1])
        return _rms(residual, self.norm, self.eps)

    def _rows(self, rows: Optional[int]) -> int:
        return self.block if rows is None else max(2, min(int(rows), self.block))

    def hidden_states(self, anchor: int, rows: Optional[int] = None) -> mx.array:
        """The draft's rows [rows, hidden] for the block that starts with
        `anchor` at position `context` (the anchor is not in the context).
        `rows` < block runs only the block's first rows: a row reads no row
        after it (causal attention, causal convolution), so they are the
        same rows the whole block gives."""
        b = self._rows(rows)
        ids = mx.array([anchor] + [self.mask_id] * (b - 1))
        positions = mx.arange(self.context, self.context + b)
        return self._block(ids, positions, self._mask(self.context, b), self._k, self._v)

    def _candidates(self, hidden: mx.array, ids: mx.array, narrow: bool = False) -> Tuple[mx.array, mx.array, mx.array]:
        """The lattice of the block rows `hidden` [b, hidden] of `ids` [b].
        `narrow`: the candidates come from the narrow vocabulary only."""
        hidden = hidden[1:]
        k = self.top_k
        narrow = narrow and self.head_narrow is not None
        # The heads are quantized projections too (see `_in_parts`).
        if narrow:
            low, high, lead, shift = self.head_narrow
            logits = mx.concatenate([_in_parts(low)(hidden), _in_parts(high)(hidden)], axis=-1)
        else:
            logits = _in_parts(self.head)(hidden)
        if self.kernel_top and topk_kernel.fits(int(logits.shape[-1]), k):
            # Largest first; the values are the logits as float.
            cand, unary = topk_kernel.top(logits, k)
        else:
            logits = logits.astype(mx.float32)
            cand = mx.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
            unary = mx.take_along_axis(logits, cand, axis=-1)
        if narrow:
            cand = mx.where(cand >= lead, cand + shift, cand)
        state = self.sel_hidden(hidden).astype(mx.float32)
        anchor = mx.broadcast_to(ids[:1].astype(cand.dtype)[None], (1, k))
        before = mx.concatenate([anchor, cand[:-1]], axis=0)
        pred = self.sel_pred[before].astype(mx.float32) * state[:, None, :]
        succ = self.sel_succ[cand].astype(mx.float32)
        return cand, unary, unary[:, None, :] + pred @ succ.swapaxes(-1, -2)

    def lattice(self, anchor: int, rows: Optional[int] = None, narrow: bool = False) -> Tuple[mx.array, mx.array, mx.array]:
        """candidate ids [slots, k], their head logits [slots, k] and the
        scores [slots, k, k]: scores[e, p, c] = candidate c of slot e after
        candidate p of slot e - 1 (after the anchor for slot 0, every p alike).
        `narrow`: candidates from the narrow vocabulary only (if one is set)."""
        b = self._rows(rows)
        narrow = bool(narrow) and self.head_narrow is not None
        ids = mx.array([anchor] + [self.mask_id] * (b - 1))
        if self.compiled is None:
            return self._candidates(self.hidden_states(anchor, b), ids, narrow)
        # The context padded to its capacity: one trace serves cap_step drafts.
        stored = self._stored()
        cap = max(1, -(-stored // self.cap_step)) * self.cap_step
        shape = (self.kv_heads, cap - stored, self.head_dim)
        pad = mx.zeros(shape, dtype=self.dtype)
        ks = [pad if k is None else mx.concatenate([k, pad], axis=1) for k in self._k]
        vs = [pad if v is None else mx.concatenate([v, pad], axis=1) for v in self._v]
        fn = self.compiled.get((b, narrow))
        if fn is None:
            # Not `self`: the function would hold the drafter that holds it.
            ref = weakref.ref(self)

            def run(ids, positions, mask, ks, vs):
                d = ref()
                return d._candidates(d._block(ids, positions, mask, ks, vs), ids, narrow)

            fn = self.compiled[(b, narrow)] = mx.compile(run)
        positions = mx.arange(self.context, self.context + b)
        return fn(ids, positions, self._mask(self.context, b, cap - stored), ks, vs)

    @staticmethod
    def walk(cand: np.ndarray, scores: np.ndarray) -> List[int]:
        """The greedy path through the candidates."""
        at, path = 0, []
        for slot in range(cand.shape[0]):
            at = int(scores[slot, at].argmax())
            path.append(int(cand[slot, at]))
        return path

    def draft(self, anchor: int, count: Optional[int] = None, narrow: bool = False) -> List[int]:
        """`count` proposals after `anchor` (default and most: block - 1)."""
        cand, _, scores = self.lattice(anchor, None if count is None else count + 1, narrow)
        mx.eval(cand, scores)
        return self.walk(np.array(cand), np.array(scores))

    def propose(
        self, anchor: int, count: int, spec: Any = None, sample: bool = False, narrow: bool = False
    ) -> Tuple[mx.array, tuple]:
        """`count` proposals after `anchor` that stay on the device (nothing is
        evaluated here): the tokens [count] int32 and, for a sampled request
        (`spec`, a spec_sample.SamplerSpec), their proposal densities
        (ids [count, m], probs [count, m]) for the acceptance test.

        The path is `walk`'s greedy one, a point mass: the test accepts such a
        proposal with the target's probability of it and draws the token after
        a rejected one from the target's other tokens. With `sample` every
        slot draws from the lattice scores after the slot before it (softmax
        at the request's temperature, then its top-p cut), and the density is
        that distribution."""
        cand, _, scores = self.lattice(anchor, count + 1, narrow)
        at = mx.array(0)
        tokens, q_ids, q_probs = [], [], []
        for slot in range(count):
            row = mx.take(scores[slot], at, axis=0)
            if spec is None or not sample:
                at = mx.argmax(row)
            else:
                ids = cand[slot]
                probs = mx.softmax(row * (1.0 / spec.temperature), axis=-1)
                if spec.top_p:
                    order = mx.argsort(-probs)
                    probs, ids = probs[order], ids[order]
                    probs = mx.where((mx.cumsum(probs) - probs) < spec.top_p, probs, 0.0)
                    probs = probs / mx.maximum(probs.sum(), 1e-30)
                    at = order[mx.random.categorical(mx.log(probs + 1e-30))]
                else:
                    at = mx.random.categorical(mx.log(probs + 1e-30))
                q_ids.append(ids)
                q_probs.append(probs)
            tokens.append(mx.take(cand[slot], at))
        out = mx.stack(tokens).astype(mx.int32)
        if spec is None:
            return out, ()
        if sample:
            return out, (mx.stack(q_ids), mx.stack(q_probs))
        return out, (out[:, None], mx.ones((count, 1), dtype=mx.float32))


class DraftGate:
    """Whether drafts pay in the text at hand, from the rounds' own times.

    A round with drafts costs a draft and a wider window and gives one token
    plus the accepted drafts; a round without gives one token for one row.
    Which is faster depends on how well the draft knows the text: on code it
    is the round with drafts, on German prose it is not (measured 2026-12-06,
    Qwen4-35B-A3B: 2.4 against 1.5 tokens a round).

    So the rounds run in phases, and each phase ends with a decision from the
    time per token (the slowest round of a phase is left out: a trace, a page
    fault):

        probe      PROBE rounds with drafts, at a request's start and after
                   every hold
        calibrate  CALIBRATE rounds without, once a request, for the time per
                   token without drafts
        run        RUN rounds with drafts, again and again while they pay
        hold       rounds without drafts, HOLD of them at first and twice as
                   many after each probe that does not pay (up to HOLD_MAX);
                   their times renew the time per token without drafts

    The gate only chooses which rounds get drafts. Every token is the
    target's own choice either way.

    A round without drafts in the speculative loop waits for its row before
    the next one is built. Measured 2026-12-07 on Qwen4-35B-A3B: 14.0-15.9 ms
    a token against the plain decode's 12.1, so a hold cost more than the
    drafts it avoided (English prose 61 tok/s with the gate, plain 80). The
    drafter therefore tells the loop how many rounds stay without drafts
    (`plain_ahead`, `LazyDraft.plain`), and a loop that knows the field runs
    them as the plain decode does; their time is then the plain decode's, and
    that is what drafts are compared with.
    """

    PROBE, CALIBRATE, RUN, HOLD, HOLD_MAX = 6, 4, 12, 48, 384

    def __init__(self, on: bool = True, clock: Callable[[], float] = time.perf_counter):
        self.on, self.clock = on, clock
        self.reset()

    def reset(self) -> None:
        self.drafting = True
        self.left = self.PROBE
        self.hold = self.HOLD
        self.plain_ms: Optional[float] = None  # per token, without drafts
        self.draft_ms: Optional[float] = None  # per token, with drafts
        self._rounds: List[Tuple[float, int]] = []
        self._skip = True  # a phase's first round pays for the change
        self._t0: Optional[float] = None

    def begin(self) -> bool:
        """A round starts. True: it gets drafts."""
        self._t0 = self.clock()
        return self.drafting or not self.on

    def plain_ahead(self) -> int:
        """How many rounds from here on get no drafts for certain (the one
        `begin` just started counted): what is left of a calibration or a
        hold."""
        return self.left if self.on and not self.drafting else 0

    def end(self, tokens: int) -> None:
        """The round committed `tokens` tokens."""
        if not self.on or self._t0 is None:
            return
        ms, self._t0 = 1e3 * (self.clock() - self._t0), None
        if self._skip:
            self._skip = False
        else:
            self._rounds.append((ms, int(tokens)))
        self.left -= 1
        if self.left > 0:
            return
        rounds = sorted(self._rounds)[:-1] if len(self._rounds) > 2 else self._rounds
        per_token = sum(r[0] for r in rounds) / max(1, sum(r[1] for r in rounds)) if rounds else None
        self._rounds, self._skip = [], True
        if self.drafting:
            self.draft_ms = per_token if per_token is not None else self.draft_ms
            if self.plain_ms is None:
                self.drafting, self.left = False, self.CALIBRATE
                return
        else:
            calibration = self.plain_ms is None
            self.plain_ms = per_token if per_token is not None else self.plain_ms
            if not calibration:
                # A hold is over: the text may have changed.
                self.drafting, self.left = True, self.PROBE
                return
        if self.draft_ms is not None and self.plain_ms is not None and self.draft_ms < self.plain_ms:
            self.drafting, self.left, self.hold = True, self.RUN, self.HOLD
        else:
            self.drafting, self.left = False, self.hold
            self.hold = min(2 * self.hold, self.HOLD_MAX)


class LazyDraft:
    """Proposals still on the device, as the worker's lazy round reads them
    (the fields of mtp_draft.LazyDraft): `tokens` [n] int32, the proposal
    densities `q` (ids, probs; empty for a greedy request) and `n`, known
    without evaluating anything."""

    __slots__ = ("tokens", "q", "n", "plain")

    def __init__(self, tokens: mx.array, q: tuple, n: int, plain: int = 0):
        self.tokens, self.q, self.n = tokens, q, n
        # With n == 0: this many rounds from here on get no drafts (0: not
        # known). The loop may run them as plain decode rows, one `commit`
        # of one token each.
        self.plain = int(plain)


class WorkerDrafter:
    """The block drafter as maxMLX's speculative loop drives a drafter
    (worker._generate_spec): `k`, `start`, `draft_lazy`, `draft`, `commit`.

    The loop tells a drafter which tokens it committed, not which rows of its
    forwards belong to them: a rejected round rolls the target's caches back
    and feeds the committed tokens again in the next window. So the tap records
    where every forward starts (the target's cache position), and the rows are
    placed by position:

        count       committed tokens, prompt included; the anchor of the next
                    block is token count - 1
        context     the draft's context holds the rows of positions
                    < count - 1 (every committed token but the anchor)

    `draft_lazy` gives the loop its lazy round: the proposals stay on the
    device, the GPU drafts while the CPU builds the window on them, and the
    round waits once. Before, the round waited for the draft (6-8 ms) and only
    then built its window. A greedy request keeps the proposals the target's
    argmax matches. A sampled one whose sampler has a bounded support is
    judged by rejection sampling against the proposal's density (a point mass
    for the greedy path, MAXMLX_DFLASH2_PROPOSAL=sample: the lattice's own
    distribution); any other sampled request goes through `draft` and
    sample-and-match. Every token the loop emits is distributed as the
    target's own choice at its position.

    One context follows one text. Requests that decode side by side share this
    object; when a second request's round shows up, drafting stops until the
    next request starts (the output is the target's either way).

    A `DraftGate` leaves the drafts out where they cost more than they give.
    Rounds without drafts leave their rows in the tap (it keeps the window's
    worth); the next draft takes them into the context in one piece.

    Not built in: the next round's draft started while the window runs (on
    the proposal after the window's last one, a guess of the round's last
    token). Measured 2026-12-07 on Qwen4-35B-A3B, one process: a round whose
    guess held was 0.3-1 ms shorter, a round whose guess did not hold 3-4.5 ms
    longer (2 drafts: 27.7 / 31.4 against 28.6 ms; 3 drafts: 32.8 / 37.7
    against 33.1 ms). The device runs the two chains one after the other,
    also with the draft on a stream of its own (two drafts 7.3-7.4 ms on one
    or two streams, one draft 5.0 ms).
    """

    def __init__(self, drafter: "DFlash2Drafter", tap: DraftTap, k: int, gate: Optional[DraftGate] = None):
        self.inner, self.tap = drafter, tap
        self.k = max(1, min(int(k), drafter.block - 1))
        self.gate = gate if gate is not None else DraftGate(on=False)
        # A sampled request's proposal: the lattice's greedy path (a point
        # mass) or a draw from the lattice (see `DFlash2Drafter.propose`).
        self.sample = os.environ.get("MAXMLX_DFLASH2_PROPOSAL", "walk").strip().lower() == "sample"
        self.start([0])

    def start(self, input_ids: Sequence[int]) -> None:
        """A new request. The first forward after this call is its own."""
        self.inner.reset()
        self.tap.clear()
        self.gate.reset()
        self._count = len(input_ids)
        self._anchor = int(input_ids[-1])
        self._key: Optional[int] = None
        self._lost = False
        self._drafted = False
        self._plain = 0  # rounds announced as plain that are still to come
        # The round's proposals (a device array or a list).
        self._proposed: Any = None
        # How many of the newest tokens, one after the other, lie in the
        # narrow vocabulary.
        self._inside = 0
        self._note(input_ids[-NARROW_AFTER:])

    def _note(self, tokens: Sequence[int]) -> None:
        for token in tokens:
            self._inside = self._inside + 1 if self.inner.in_narrow(int(token)) else 0

    def _narrow(self) -> bool:
        return self._inside >= NARROW_AFTER

    def _absorb(self, upto: int) -> None:
        """Move the tapped rows of the positions context .. upto - 1 into the
        draft's context, the rows of forwards that follow each other in one
        piece."""
        d = self.inner
        pieces: List[mx.array] = []
        at = d.context  # the position the next row goes to

        def flush() -> None:
            if pieces:
                d.extend(pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0))
                pieces.clear()

        for key, position, rows, arrays in self.tap.take_forwards():
            if self._key is None:
                self._key = key
            if key != self._key or position < 0 or len(arrays) != self.tap.count:
                continue
            if position > at:
                # Positions the draft gets no rows for: the target restored
                # them from its prefix cache (or the tap dropped them, see
                # `DraftTap.keep`). The context starts after them.
                flush()
                d.reset(position)
                at = position
            # Rows before `first` are in the context already: carried tokens.
            first, last = at - position, min(rows, upto - position)
            if last > first:
                pieces.append(mx.concatenate([a[0, first:last] for a in arrays], axis=-1))
                at += last - first
        flush()

    def _ready(self) -> bool:
        """A round starts. True: it gets drafts, and the context holds every
        committed token but the anchor."""
        self._drafted = False
        if self._lost or not self.gate.begin():
            return False
        d = self.inner
        self._absorb(self._count - 1)
        if d.context != self._count - 1:
            d.reset(self._count - 1)
        self._drafted = True
        return True

    def draft(self) -> List[int]:
        self._proposed = self.inner.draft(self._anchor, self.k, self._narrow()) if self._ready() else []
        return self._proposed

    def draft_lazy(self, room: int, spec: Any) -> LazyDraft:
        """Up to `room` proposals for the next round, on the device. The loop
        calls this before it hands the last round's tokens out."""
        n = min(self.k, int(room))
        self._proposed = None
        if n <= 0 or not self._ready():
            self._drafted = False
            self._plain = self.gate.plain_ahead() if n > 0 and not self._lost else 0
            return LazyDraft(mx.zeros((0,), dtype=mx.int32), (), 0, self._plain)
        self._plain = 0
        tokens, q = self.inner.propose(self._anchor, n, spec, self.sample, self._narrow())
        self._proposed = tokens
        return LazyDraft(tokens, q, n)

    def commit(self, accepted: int, tokens: Sequence[int]) -> None:
        """The round's window ran: its first rows are the pending tokens (the
        last of them the anchor), then the drafts; `accepted` drafts hold and
        `tokens[-1]` is the newest committed token, the next anchor."""
        accepted = int(accepted)
        proposed, self._proposed = self._proposed, None
        if accepted and proposed is not None:
            # The proposals that hold are committed tokens too, and the loop
            # does not hand them back. It read them already: no wait.
            ids = proposed.tolist() if isinstance(proposed, mx.array) else list(proposed)
            self._note(ids[:accepted])
        self._note(tokens[-1:])
        forwards = self.tap.forwards
        if self._lost or not forwards or self._key not in (None, forwards[-1][0]):
            self._lost = True
            self.tap.clear()
            return
        if self._drafted:
            # The window holds rows of drafts that did not hold: its rows are
            # taken now, up to the last accepted one. A window without drafts
            # holds committed tokens only and can wait in the tap.
            self._absorb(self._count + accepted)
        self._count += accepted + 1
        self._anchor = int(tokens[-1])
        self.gate.end(accepted + 1)
        if self._plain > 1:
            # One of the rounds announced as plain: the next one has no draft
            # call of its own, so its time starts here.
            self._plain -= 1
            self.gate.begin()
        else:
            self._plain = 0


def load(text: Any, draft_dir: str, quantize: Optional[Tuple[int, int]] = None) -> DFlash2Drafter:
    """The drafter of `draft_dir` for the target's text model `text`
    (its token table and vocabulary head are the draft's)."""
    with open(os.path.join(draft_dir, "config.json")) as f:
        config = json.load(f)
    args = text.args
    if int(config["hidden_size"]) != args.hidden_size or int(config["vocab_size"]) != args.vocab_size:
        raise ValueError("the draft's hidden size / vocabulary are not the target's")
    weights = mx.load(os.path.join(draft_dir, "model.safetensors"))
    head = text.lm_head
    drafter = DFlash2Drafter(weights, config, embed=text.model.embed_tokens, head=lambda x: head(x), quantize=quantize)
    # MAXMLX_DFLASH2_VOCAB=all: every draft proposes from the whole vocabulary.
    if os.environ.get("MAXMLX_DFLASH2_VOCAB", "narrow").strip().lower() != "all":
        drafter.narrow_vocabulary(head, *QWEN_DRAFT_VOCABULARY)
    return drafter


def load_for_worker(model: Any, draft_dir: str, k: int) -> WorkerDrafter:
    """The drafter of `draft_dir`, tapped into `model`, for `--draft-model`."""
    text = getattr(model, "language_model", model)
    # 4-bit projections by default: 7.6 ms a draft of 3 against 13.0 ms with
    # the shipped bf16 ones (2026-12-06, M1 Max). MAXMLX_DFLASH2_BITS=0 keeps
    # the weights as shipped.
    bits = int(os.environ.get("MAXMLX_DFLASH2_BITS", "4") or 0)
    drafter = load(text, draft_dir, quantize=(bits, 64) if bits else None)
    drafter.compile(os.environ.get("MAXMLX_DFLASH2_COMPILE", "1").strip() != "0")
    tap = install_taps(text, drafter.layer_ids, keep=drafter.window_left + drafter.block)
    gate = DraftGate(on=os.environ.get("MAXMLX_DFLASH2_GATE", "1").strip() != "0")
    return WorkerDrafter(drafter, tap, k, gate)
