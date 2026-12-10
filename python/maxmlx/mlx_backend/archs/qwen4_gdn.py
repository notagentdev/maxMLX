"""Qwen4's gated delta net between its two projections as ONE Metal kernel,
for a decode row and for the rows of a verify window.

Between ``in_proj`` and ``out_proj`` the layer (qwen4_moe.GatedDeltaNet) runs

    conv    depthwise conv over the last ``kernel`` input rows, silu
    q, k    l2 norm per key head (as an rms norm), scaled
    delta   the recurrence over the state [value heads, Dv, Dk]
    norm    rms norm per value head, times the weight, times sigmoid(z)

as 16 kernels of MLX and mlx-lm, each waiting for the one before it; a decode
token pays that in each of the 30 delta layers. Counted on Qwen4-35B-A3B
(2026-12-06, `mx.export_to_dot`): 19 of a layer's kernels, 570 of the 1,374
kernels of a decode row.

Here one threadgroup owns one value head and does all of it for the head:

    1  conv + silu of the head's 384 channels (its key head's q and k, its v)
    2  the q and k norms
    3  the recurrence for the head's Dv state rows, four rows per simdgroup
    4  the gated norm of the head's Dv outputs

and for a window it does 1-4 row after row, with the state in registers, as
mlx-lm's kernel keeps it. A key head's q and k are computed by each of the
value heads that read them (two here); that is 256 conv taps, not a cost.

A row has two threadgroup barriers: after the conv (q, k and v go through
threadgroup memory) and after the recurrence (the outputs do). The norms need
none: each simdgroup norms q and k for itself and scales its own lane's
values, and each simdgroup that writes outputs norms them itself. The first
version shared the three norm factors and the scaled q and k: six barriers.

Every step is the stock op's own arithmetic, so the output and the states are
the stock chain's bit for bit (tests/mlx_backend/test_qwen4_gdn.py):

    conv     MLX depthwise_conv_1d: the taps added in order in float32, one
             rounding to bf16
    silu     a table of ``nn.silu`` of all 65,536 bf16 values
    norms    MLX rms_single_row: a lane squares 4 values, simd_sum,
             precise::rsqrt(sum / n + eps); the scales are bf16 multiplies
    delta    mlx-lm's gated_delta_step loop, the same statements
    gate     ``mx.sigmoid`` of bf16 (beta) and of float32 (the output gate)
             from tables of the stock op's results

``g`` (the decay) stays the stock compiled function: it is an exp of an exp of
a float32 product, and a table of it would be 8 MiB a layer.

The idea of one dispatch for the delta step is MTPLX's
(``kernels/gdn_step_fused.py``, Apache-2.0); this kernel is written for
MLX's exact arithmetic and for window rows.

MAXMLX_QWEN4_GDN_STEP=0 keeps the stock chain; MAXMLX_QWEN4_GDN_ROWS sets the
widest window the kernel takes (1: decode rows only, at most MAX_ROWS).
"""

from __future__ import annotations

import functools
import os
from typing import Any, Callable, Optional

MAX_ROWS = 8  # rows of one sequence the kernel takes in one launch
_RMS_READS = 4  # MLX's RMS_N_READS
_SIMD = 32


def enabled() -> bool:
    return os.environ.get("MAXMLX_QWEN4_GDN_STEP", "1") != "0"


@functools.lru_cache(maxsize=1)
def max_rows() -> int:
    """The widest window the kernel serves (MAXMLX_QWEN4_GDN_ROWS, 1 .. MAX_ROWS)."""
    try:
        return max(1, min(MAX_ROWS, int(os.environ.get("MAXMLX_QWEN4_GDN_ROWS", str(MAX_ROWS)).strip())))
    except ValueError:
        return MAX_ROWS


@functools.lru_cache(maxsize=1)
def _tables():
    """The stock gates of every bf16 value, indexed by the value's bits:
    ``nn.silu`` (bf16), ``mx.sigmoid`` (bf16) and ``mx.sigmoid`` of the value
    as float32."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    values = mx.array(np.arange(65536, dtype=np.uint16)).view(mx.bfloat16)
    silu, sig, sigf = nn.silu(values), mx.sigmoid(values), mx.sigmoid(values.astype(mx.float32))
    mx.eval(silu, sig, sigf)
    return silu, sig, sigf


@functools.lru_cache(maxsize=None)
def _kernel(hk: int, hv: int, dk: int, dv: int, ks: int):
    import mlx.core as mx

    key, val = hk * dk, hv * dv
    c = 2 * key + val
    npt, rps = dk // _SIMD, dv // _SIMD  # state values per lane, state rows per simdgroup
    source = f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * {_SIMD} + lane;
        const uint hv = threadgroup_position_in_grid.x;
        const uint hk = hv / {hv // hk};
        const uint rows = (uint)T;

        threadgroup bfloat16_t qv[{dk}];
        threadgroup bfloat16_t kv[{dk}];
        threadgroup bfloat16_t vv[{dv}];
        threadgroup bfloat16_t yv[{dv}];

        // The state rows of this simdgroup, {npt} values a lane, as mlx-lm's
        // kernel holds one row.
        float st[{rps}][{npt}];
        for (uint r = 0; r < {rps}; ++r) {{
            const device float* s = state_in + ((size_t)(hv * {dv} + sg * {rps} + r) * {dk}) + lane * {npt};
            for (uint i = 0; i < {npt}; ++i) st[r][i] = s[i];
        }}

        // The conv channel of this thread: the head's q, k and v.
        const bool has_ch = tid < {2 * dk + dv};
        uint ch = 0;
        if (tid < {dk}) ch = hk * {dk} + tid;
        else if (tid < {2 * dk}) ch = {key} + hk * {dk} + (tid - {dk});
        else ch = {2 * key} + hv * {dv} + (tid - {2 * dk});

        for (uint t = 0; t < rows; ++t) {{
            // 1: conv + silu (MLX depthwise_conv_1d)
            if (has_ch) {{
                float acc = 0.0;
                for (int j = 0; j < {ks}; ++j) {{
                    const uint row = t + j;
                    const bfloat16_t xin = (row < {ks - 1}) ? conv_state[row * {c} + ch] : qkv[(row - {ks - 1}) * {c} + ch];
                    acc += static_cast<float>(xin) * cw[ch * {ks} + j];
                }}
                const bfloat16_t o = static_cast<bfloat16_t>(acc);
                const bfloat16_t a = silu[as_type<uint16_t>(o)];
                if (tid < {dk}) qv[tid] = a;
                else if (tid < {2 * dk}) kv[tid - {dk}] = a;
                else vv[tid - {2 * dk}] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2: the norms of q and k (MLX rms_single_row) and their scales.
            // Every simdgroup norms for itself and scales the values of its
            // own lanes: nothing is shared, no barrier.
            float accq = 0, acck = 0;
            for (int i = 0; i < {_RMS_READS}; i++) {{
                const float xq = qv[lane * {_RMS_READS} + i];
                accq += xq * xq;
                const float xk = kv[lane * {_RMS_READS} + i];
                acck += xk * xk;
            }}
            accq = simd_sum(accq);
            acck = simd_sum(acck);
            const float invq = metal::precise::rsqrt(accq / {dk}u + eps[0]);
            const float invk = metal::precise::rsqrt(acck / {dk}u + eps[0]);
            bfloat16_t ql[{npt}], kl[{npt}];
            for (uint i = 0; i < {npt}; ++i) {{
                ql[i] = cq[0] * static_cast<bfloat16_t>((float)qv[lane * {npt} + i] * invq);
                kl[i] = ck[0] * static_cast<bfloat16_t>((float)kv[lane * {npt} + i] * invk);
            }}

            // 3: the recurrence (mlx-lm gated_delta_step, its statements)
            const float gt = g[t * {hv} + hv];
            const bfloat16_t bt = sig[as_type<uint16_t>(b[t * {hv} + hv])];
            for (uint r = 0; r < {rps}; ++r) {{
                const uint dv_idx = sg * {rps} + r;
                float kv_mem = 0.0f;
                for (int i = 0; i < {npt}; ++i) {{
                    st[r][i] = st[r][i] * gt;
                    kv_mem += st[r][i] * kl[i];
                }}
                kv_mem = simd_sum(kv_mem);

                auto delta = (vv[dv_idx] - kv_mem) * bt;

                float out = 0.0f;
                for (int i = 0; i < {npt}; ++i) {{
                    st[r][i] = st[r][i] + kl[i] * delta;
                    out += st[r][i] * ql[i];
                }}
                out = simd_sum(out);
                if (lane == 0) yv[dv_idx] = static_cast<bfloat16_t>(out);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4: the gated norm of the head's outputs, in each simdgroup that
            // writes them
            if (tid < {dv}) {{
                float acc = 0;
                for (int i = 0; i < {_RMS_READS}; i++) {{
                    const float x = yv[lane * {_RMS_READS} + i];
                    acc += x * x;
                }}
                acc = simd_sum(acc);
                const float invy = metal::precise::rsqrt(acc / {dv}u + eps[1]);
                const bfloat16_t n = nw[tid] * static_cast<bfloat16_t>((float)yv[tid] * invy);
                const uint o = t * {val} + hv * {dv} + tid;
                y[o] = static_cast<bfloat16_t>(static_cast<float>(n) * sigf[as_type<uint16_t>(z[o])]);
            }}
            // The next row writes q, k and v behind its own first barrier; yv
            // is read until here.
            if (t + 1 < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        for (uint r = 0; r < {rps}; ++r) {{
            device float* s = state_out + ((size_t)(hv * {dv} + sg * {rps} + r) * {dk}) + lane * {npt};
            for (uint i = 0; i < {npt}; ++i) s[i] = st[r][i];
        }}
        // The conv state after the rows: the last {ks - 1} input rows. A key
        // head's channels are written by its first value head.
        if (has_ch && (tid >= {2 * dk} || hv % {hv // hk} == 0)) {{
            for (uint j = 0; j < {ks - 1}; ++j) {{
                const uint row = rows + j;
                conv_out[j * {c} + ch] = (row < {ks - 1}) ? conv_state[row * {c} + ch] : qkv[(row - {ks - 1}) * {c} + ch];
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_step_{hk}x{dk}_{hv}x{dv}_k{ks}",
        input_names=["qkv", "z", "b", "g", "conv_state", "cw", "state_in", "nw", "silu", "sig", "sigf", "eps", "cq", "ck", "T"],
        output_names=["y", "state_out", "conv_out"],
        source=source,
    )


def bind(gdn) -> Optional[Callable[..., Any]]:
    """The fused step of the delta net ``gdn``, or None when its shapes or
    storage are not the kernel's:

        step(qkv, z, b, g, conv_state, state) -> (y, state, conv_state)

    for ``qkv`` [1, T, conv_dim], ``z`` [1, T, value_dim], ``b`` [1, T, Hv]
    (bf16), ``g`` [1, T, Hv] and ``state`` (float32), T <= MAX_ROWS. ``y`` is
    the input of ``out_proj``. The parameter arrays are bound here: bind after
    weight surgery. Also None when the device refuses the kernel's threadgroup
    of 1024 threads (the kernel is launched once here)."""
    import mlx.core as mx

    hk, hv = int(gdn.num_k_heads), int(gdn.num_v_heads)
    dk, dv, ks = int(gdn.head_k_dim), int(gdn.head_v_dim), int(gdn.conv_kernel_size)
    c, val = int(gdn.conv_dim), int(gdn.value_dim)
    cw, nw = gdn.conv1d.weight, gdn.norm.weight
    if (
        dk != _SIMD * _RMS_READS  # one simdgroup norms a head, 4 values a lane
        or dv != _SIMD * _RMS_READS
        or hv % hk
        or 2 * dk + dv > 1024
        or ks < 2
        or getattr(gdn.norm, "activation", None) != "sigmoid"
        or tuple(cw.shape) != (c, ks, 1)
        or cw.dtype != mx.bfloat16
        or tuple(nw.shape) != (dv,)
        or nw.dtype != mx.bfloat16
        or c != 2 * hk * dk + hv * dv
    ):
        return None
    kernel = _kernel(hk, hv, dk, dv, ks)
    silu, sig, sigf = _tables()
    inv_scale = dk**-0.5
    one = mx.ones((1,), dtype=mx.bfloat16)
    # The scalars as the stock multiplies round them, and the two eps.
    cq, ck = (inv_scale**2) * one, inv_scale * one
    eps = mx.array([float(gdn.qk_eps) * inv_scale**2, float(gdn.norm.eps)], dtype=mx.float32)
    mx.eval(cq, ck, eps)
    grid, tg = (hv * 1024, 1, 1), (1024, 1, 1)

    def step(qkv, z, b, g, conv_state, state):
        t = qkv.shape[1]
        y, state_out, conv_out = kernel(
            inputs=[qkv, z, b, g, conv_state, cw, state, nw, silu, sig, sigf, eps, cq, ck, t],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(1, t, val), tuple(state.shape), (1, ks - 1, c)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
        )
        return y, state_out, conv_out

    # How many threads a threadgroup may have depends on the device and on
    # the compiled kernel: launch it once before a forward relies on it.
    try:
        mx.eval(
            *step(
                mx.zeros((1, 1, c), dtype=mx.bfloat16),
                mx.zeros((1, 1, val), dtype=mx.bfloat16),
                mx.zeros((1, 1, hv), dtype=mx.bfloat16),
                mx.ones((1, 1, hv), dtype=mx.float32),
                mx.zeros((1, ks - 1, c), dtype=mx.bfloat16),
                mx.zeros((1, hv, dv, dk), dtype=mx.float32),
            )
        )
    except (ValueError, RuntimeError):
        return None
    return step
