"""The top-k support of a vocabulary row, and the draw from it, in two kernel
launches.

A sampled token's last stages sit on the token's dependent chain: the next
forward waits for them. With the stock ops they are a chain of their own.
``spec_sample.device_sampler`` runs a scale, an ``argpartition`` over the whole
vocabulary, a gather, a ``logsumexp`` over the whole vocabulary, a sort of the
candidates, the top-p cut and a categorical draw: about ten dependent launches.
Measured 2026-12-06 (M1 Max, 248 320 columns, a chain with real dependencies):
log-probs + that sampler 464 us, of them the ``argpartition`` alone 266 us;
log-probs + argmax 82 us.

Here the same distribution takes two launches:

    blocks   one simdgroup per 1024 columns: its 32 lanes keep 32 scaled
             values each, the group takes its K largest one after the other
             (the lane that holds the largest gives it away and looks for its
             next one), and it writes the block's maximum and its sum of
             exp(value - maximum)
    merge    one simdgroup per row: the K largest of the blocks' candidates.
             A block's candidates come largest first, so a lane keeps one
             position per block of its own (every 32nd) and only looks at
             those heads: 8 values a look with 243 blocks. (Looking through
             all of a lane's candidates again after every take made this
             stage 135 us; with the heads it is 41 us.) Then the row's
             log-sum-exp from the blocks' sums, and one lane does what is left
             over K numbers: shares of the FULL vocabulary's softmax, the
             top-p cut, the draw

Every member of a row's K largest is among the K largest of its block, so the
candidates hold them all. The values are the stock path's: bf16 or float
logits as float, times 1 / temperature; the shares are exp(value - logsumexp)
in float. Columns of equal value at the edge of the support are an arbitrary
choice in both paths (``argpartition`` gives no order either). NaN counts as
-inf.

The draw is the inverse of the cumulative distribution at a uniform number
from MLX's generator (``mx.random.uniform``), so ``mx.random.seed`` controls it
as it controls ``mx.random.categorical``; the two do not give the same token
for the same seed, they give the same distribution.

Nothing uses this module until a caller asks for it. ``sampler`` has the
signature of ``spec_sample.device_sampler``'s result and ``support`` that of
``spec_sample.support``; ``top`` gives the columns and their values alone.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Callable, Tuple

LANES = 32          # threads of a simdgroup
BLOCK = 1024        # columns a simdgroup scans
PER = BLOCK // LANES
MAX_K = 64
# The merge keeps one position per block of a lane: blocks / 32 of them.
MAX_BLOCKS_PER_LANE = 64


def enabled() -> bool:
    return os.environ.get("MAXMLX_MLX_TOPK_KERNEL", "1") != "0"


def fits(vocab: int, k: int) -> bool:
    """Whether the kernels take rows of `vocab` columns and a support of `k`."""
    if not 1 <= k <= MAX_K or vocab < k:
        return False
    return -(-(-(-vocab // BLOCK)) // LANES) <= MAX_BLOCKS_PER_LANE


@functools.lru_cache(maxsize=32)
def _kernels(vocab: int, k: int) -> Tuple[Any, Any, int]:
    import mlx.core as mx

    blocks = -(-vocab // BLOCK)
    cands = blocks * k
    per_lane = -(-blocks // LANES)
    take = f"""
        for (uint j = 0; j < {k}; ++j) {{
            const float m = simd_max(lmax);
            const uint owner = simd_min(lmax == m ? lane : {LANES}u);
            TAKEN
        }}
    """
    block_source = f"""
        const uint lane = thread_position_in_grid.x;
        const uint blk = thread_position_in_grid.y;
        const uint row = thread_position_in_grid.z;
        const float inv_t = params[0];
        const uint base = blk * {BLOCK} + lane * {PER};
        float v[{PER}];
        float lmax = -INFINITY;
        uint larg = 0;
        for (uint i = 0; i < {PER}; ++i) {{
            const uint col = base + i;
            float t = -INFINITY;
            if (col < {vocab}) {{
                t = float(x[row * {vocab} + col]) * inv_t;
                if (!(t == t)) t = -INFINITY;
            }}
            v[i] = t;
            if (t > lmax) {{ lmax = t; larg = i; }}
        }}
        const float bmax = simd_max(lmax);
        float s = 0.0f;
        if (bmax > -INFINITY) {{
            for (uint i = 0; i < {PER}; ++i) s += exp(v[i] - bmax);
        }}
        s = simd_sum(s);
        const uint slot = row * {blocks} + blk;
        if (lane == 0) {{
            block_max[slot] = bmax;
            block_sum[slot] = s;
        }}
    """ + take.replace("TAKEN", f"""
            if (lane == owner) {{
                cand_val[slot * {k} + j] = m;
                cand_id[slot * {k} + j] = base + larg;
                v[larg] = -INFINITY;
                lmax = -INFINITY;
                larg = 0;
                for (uint i = 0; i < {PER}; ++i) {{
                    if (v[i] > lmax) {{ lmax = v[i]; larg = i; }}
                }}
            }}
    """)
    merge_source = f"""
        const uint lane = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.z;
        // Block i * {LANES} + lane is this lane's list i; head[i] is its next candidate.
        uint head[{per_lane}];
        float lmax = -INFINITY;
        uint larg = 0;
        for (uint i = 0; i < {per_lane}; ++i) {{
            head[i] = 0;
            const uint b = i * {LANES} + lane;
            const float t = b < {blocks} ? cand_val[row * {cands} + b * {k}] : -INFINITY;
            if (t > lmax) {{ lmax = t; larg = i; }}
        }}
        float top = -INFINITY;
        for (uint b = lane; b < {blocks}; b += {LANES}) top = max(top, block_max[row * {blocks} + b]);
        top = simd_max(top);
        float s = 0.0f;
        for (uint b = lane; b < {blocks}; b += {LANES}) {{
            const float bm = block_max[row * {blocks} + b];
            if (bm > -INFINITY) s += block_sum[row * {blocks} + b] * exp(bm - top);
        }}
        const float lse = top + log(simd_sum(s));
        float vals[{k}];
        uint picked[{k}];
    """ + take.replace("TAKEN", f"""
            uint id = 0;
            if (lane == owner && m > -INFINITY) {{
                id = cand_id[row * {cands} + (larg * {LANES} + lane) * {k} + head[larg]];
                head[larg] += 1;
                lmax = -INFINITY;
                larg = 0;
                for (uint i = 0; i < {per_lane}; ++i) {{
                    const uint b = i * {LANES} + lane;
                    if (b < {blocks} && head[i] < {k}) {{
                        const float t = cand_val[row * {cands} + b * {k} + head[i]];
                        if (t > lmax) {{ lmax = t; larg = i; }}
                    }}
                }}
            }}
            vals[j] = m;
            picked[j] = simd_max(id);
    """) + f"""
        if (lane == 0) {{
            const float top_p = params[1];
            float kept[{k}];
            float before = 0.0f;
            float total = 0.0f;
            for (uint j = 0; j < {k}; ++j) {{
                const float share = vals[j] > -INFINITY ? exp(vals[j] - lse) : 0.0f;
                ids[row * {k} + j] = picked[j];
                shares[row * {k} + j] = share;
                values[row * {k} + j] = vals[j];
                kept[j] = (top_p <= 0.0f || before < top_p) ? share : 0.0f;
                before += share;
                total += kept[j];
            }}
            const float target = u[row] * total;
            float acc = 0.0f;
            uint pick = 0;
            for (uint j = 0; j < {k}; ++j) {{
                if (kept[j] > 0.0f) {{
                    pick = j;
                    acc += kept[j];
                    if (acc > target) break;
                }}
            }}
            token[row] = int(picked[pick]);
        }}
    """
    name = f"maxmlx_topk_{vocab}_{k}"
    block = mx.fast.metal_kernel(
        name=name + "_blocks",
        input_names=["x", "params"],
        output_names=["cand_val", "cand_id", "block_max", "block_sum"],
        source=block_source,
    )
    merge = mx.fast.metal_kernel(
        name=name + "_merge",
        input_names=["cand_val", "cand_id", "block_max", "block_sum", "u", "params"],
        output_names=["token", "ids", "shares", "values"],
        source=merge_source,
    )
    return block, merge, blocks


def _run(rows, inv_t: float, top_k: int, top_p: float, u):
    import mlx.core as mx

    r, vocab = int(rows.shape[0]), int(rows.shape[1])
    block, merge, blocks = _kernels(vocab, int(top_k))
    params = mx.array([float(inv_t), float(top_p)], dtype=mx.float32)
    cand_val, cand_id, block_max, block_sum = block(
        inputs=[rows, params],
        grid=(LANES, blocks, r),
        threadgroup=(LANES, 1, 1),
        output_shapes=[(r, blocks * top_k), (r, blocks * top_k), (r, blocks), (r, blocks)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.float32],
    )
    token, ids, shares, values = merge(
        inputs=[cand_val, cand_id, block_max, block_sum, u, params],
        grid=(LANES, 1, r),
        threadgroup=(LANES, 1, 1),
        output_shapes=[(r,), (r, top_k), (r, top_k), (r, top_k)],
        output_dtypes=[mx.int32, mx.uint32, mx.float32, mx.float32],
    )
    return token, ids.astype(mx.int32), shares, values


def draw(rows, temperature: float, top_k: int, top_p: float = 0.0, u=None):
    """``(tokens, ids, shares)`` of the rows ``rows`` [R, V] (logits or
    log-probs, any float type), lazily.

    ``ids`` [R, k] int32 are the columns of the k largest values, largest
    first; ``shares`` [R, k] float32 their shares of the full row's softmax at
    ``temperature``; ``tokens`` [R] int32 one draw a row from the shares up to
    the top-p cut (``top_p`` 0: no cut), renormalized. ``u`` [R] float32 in
    [0, 1) decides the draws (default: ``mx.random.uniform``)."""
    import mlx.core as mx

    if u is None:
        u = mx.random.uniform(shape=(int(rows.shape[0]),))
    return _run(rows, 1.0 / float(temperature), top_k, top_p, u.astype(mx.float32))[:3]


def top(rows, k: int) -> Tuple[Any, Any]:
    """``(ids, values)`` of the k largest columns of every row of ``rows``
    [R, V], largest first, lazily: ids [R, k] int32 and the values as float32
    (-inf where a row has fewer than k columns above -inf)."""
    import mlx.core as mx

    _, ids, _, values = _run(rows, 1.0, k, 0.0, mx.zeros((int(rows.shape[0]),), dtype=mx.float32))
    return ids, values


def support(rows, spec) -> Tuple[Any, Any]:
    """``spec_sample.support``: ``(ids, probs)`` of the ``top_k`` candidates of
    every row of ``rows`` [R, V], the probabilities their shares of the full
    vocabulary's softmax. Here the candidates come largest first."""
    _, ids, shares = draw(rows, spec.temperature, min(spec.top_k, int(rows.shape[-1])), 0.0)
    return ids, shares


def sampler(spec) -> Callable[[Any], Any]:
    """``spec_sample.device_sampler``: a ``logprobs (B, V) -> tokens (B,)``
    sampler that never leaves the device. Temperature, then top-k, then top-p,
    then renormalize."""

    def sample(logprobs):
        return draw(logprobs, spec.temperature, min(spec.top_k, int(logprobs.shape[-1])), spec.top_p)[0]

    return sample
