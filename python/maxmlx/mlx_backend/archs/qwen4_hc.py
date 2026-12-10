"""Qwen4's hyper-connection mix for a decode row in three Metal kernels, and
for the few rows of a verify window in the same three launches. The first
kernel can add the block output before it (the streams' write).

A Qwen4 layer keeps ``hc`` residual streams (4 x 2048 for Qwen4-35B-A3B).
Before each block, ``GatedResidual`` (qwen4_moe.py) mixes them into one
block input and computes the gains the block's output is added back with:

    normed = bf16(rms_norm per stream in float32 * weight)     weight: 1 + w, float32
    low    = down(normed)                                 8192 -> 256 (+ hc inject rows)
    mix    = sigmoid(up(silu(low[:rank] / hc)))           256 -> 8192
    mixed  = mean over the streams of mix * normed        -> 2048
    inject = 2 * sigmoid(low[rank:] / hc)                 hc gains (not on the final mixer)

``down`` and ``up`` are 4-bit affine QuantizedLinear. A decode token runs
this 81 times (twice per layer, once for the final mixer), stock as ~18 MLX
ops each: measured 2026-12-05 as 7.4 of 24.9 ms per token.

    norm   one threadgroup per stream: its norm, then the normed row. It can
           first add the block output that is still to be written to the
           streams (``write``): the two stock kernels of that add are then
           not on the row's chain
    down   a threadgroup owns two output rows, each of its simdgroups one
           block of inputs for both; a row's lanes then add their blocks'
           terms in block order and reduce
    up     a simdgroup computes eight up rows one after the other (it reads
           the 256 low values once): the row, sigmoid, times the normed
           input; then the mean over the streams of each column

The result is the stock ops' result bit for bit, because each step is MLX's
own arithmetic (mlx 0.32.1, backend/metal/kernels) on MLX's own bfloat16_t:

    norm     rms_single_row: a thread squares 4 values, simd_sum, simd_sum
             of the simdgroup sums, precise::rsqrt
    matmul   qmv_impl / qmv_fast_impl: a lane takes 8 (16) inputs of each
             block of 256 (512); the bias term's input sum is added in bf16,
             four values at a time; a lane adds scale * accum + sum * bias
             block after block; simd_sum. Which thread computes a block's
             term does not change it, so a block can have its own simdgroup.
    gates    read from tables of the stock ops' own results for all 65536
             bf16 values: mx.sigmoid (MLX's precompiled kernel) and nn.silu
             (an mx.compile'd function, compiled at run time) round
             metal::exp differently for 4 values (measured), so each gate
             takes the table of the op the stock path calls
    mean     the streams added one by one in bf16, times 1 / hc
    write    stream + block output * gain: the product rounded to bf16,
             then the sum, as the stock multiply and add

A later MLX may order one of these sums differently; the result is then the
same math with another rounding, and tests/mlx_backend/test_qwen4_moe_arch.py
says so.

Why three kernels and these shapes: a decode token is a chain of kernels that
wait for each other, and a kernel is done when its slowest thread is. The
first version (2026-12-05) ran the norm and the down matmul in one kernel
whose lanes each walked a whole row of 8192 inputs: 38 us of the 55 us of a
read, in the model (2026-12-06, knock-outs in pipelined decode: 3.07 and
0.87 ms per token for its two kernels, of 16.6 ms). With a block of inputs
per simdgroup a lane has 8 values of work per row. Decode 17.27 -> 14.79 ms
per token.

MLX runs kernels that share no buffer at the same time and puts a barrier in
front of a kernel that reads what another wrote, so a row costs the sum of
its dependent kernels. Measured 2026-12-06 in a chain with real buffer
dependencies: stock write (multiply, add) + norm + down + up 48 us, with the
write in the norm kernel 39 us. Norm and down in one kernel (every
threadgroup then computes the norms again) is slower by 26-93 us, and other
rows per threadgroup or per simdgroup change the read by less than 2 us.

A window of T rows (one sequence, T <= MAX_ROWS) runs in the same launches:
the grid's second dimension is the row, and every row is computed exactly as
the decode row is. So a window row is bit for bit the row a decode step gives
for the same input (the stock ops take MLX's matrix kernel for T > 1, which
rounds its sums in another order).

Their work grows with the rows, as MLX's vector matmul does; the stock ops'
cost is their ~18 launches per mix, whatever the rows, and their primitives:
MLX encodes every primitive on the calling thread, and a window on the stock
ops builds 4657 (3 rows) and 5697 (4 rows) of them against 1921 and 2961 with
the kernels. Measured 2026-12-06 on Qwen4-35B-A3B (M1 Max, whole verify
window, kernels against stock, alternating in one process): 3 rows 22.8
against 25.3 ms, 4 rows 27.0 against 28.9 ms. (The first version, before the
forward dispatched its layers while it built them, was slower at 3 and 4
rows: 29.3 against 27.2 ms, 36.1 against 33.0 ms.) Windows of 5 to 8 rows,
2026-12-07, kernels against stock: 40.6 / 50.2 / 55.5 / 59.0 against 44.5 /
53.8 / 57.8 / 61.2 ms with the projections on the stock path, 32.5 / 36.0 /
41.0 / 44.6 against 33.8 / 37.8 / 41.9 / 45.4 ms with the projections in the
small-M kernel (qwen4_window.py). So windows of up to DEFAULT_ROWS rows take
the kernels.

MAXMLX_QWEN4_HC_KERNEL=0 keeps the stock ops; MAXMLX_QWEN4_HC_ROWS sets the
widest window the kernels take (1: decode rows only, at most MAX_ROWS).
"""

from __future__ import annotations

import functools
import os
from typing import Any, Callable, Optional

_DOWN_ROWS = 2  # down: output rows per threadgroup
_UP_ROWS = 8  # up: rows a simdgroup computes one after the other
_RMS_READS = 4  # MLX's RMS_N_READS
_RMS_LIMIT = 4096  # MLX's RMS_LOOPED_LIMIT: longer rows use another kernel
MAX_ROWS = 8  # rows of one sequence the kernels can take in one launch
DEFAULT_ROWS = 8  # ... and take: every window they can


def enabled() -> bool:
    return os.environ.get("MAXMLX_QWEN4_HC_KERNEL", "1") != "0"


@functools.lru_cache(maxsize=1)
def max_rows() -> int:
    """The widest window the kernels serve (MAXMLX_QWEN4_HC_ROWS, 1 .. MAX_ROWS)."""
    try:
        return max(1, min(MAX_ROWS, int(os.environ.get("MAXMLX_QWEN4_HC_ROWS", str(DEFAULT_ROWS)).strip())))
    except ValueError:
        return DEFAULT_ROWS


@functools.lru_cache(maxsize=1)
def _gate_tables():
    """``mx.sigmoid`` and ``nn.silu`` of every bf16 value, indexed by the
    value's bits."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    values = mx.array(np.arange(65536, dtype=np.uint16)).view(mx.bfloat16)
    sigmoid, silu = mx.sigmoid(values), nn.silu(values)
    mx.eval(sigmoid, silu)
    return sigmoid, silu


def _values_per_lane(outputs: int, inputs: int) -> Optional[int]:
    """The inputs a lane takes per block in MLX's vector matmul for one row
    (qmv_fast when it applies, else qmv), or None for a shape these kernels
    do not follow (a partial block, or MLX's quad kernel for 64/128 inputs)."""
    if inputs % 256 or inputs in (64, 128):
        return None
    return 16 if (outputs % 8 == 0 and inputs % 512 == 0) else 8


def _lane_inputs(x: str, base: str, vpl: int) -> str:
    """MLX's load_vector for a 4-bit matmul: the lane's ``vpl`` inputs from
    ``base`` on, scaled for the packed nibbles, and their sum (in bf16, four
    at a time)."""
    return f"""
            float x_thread[{vpl}];
            float sum = 0;
            for (int i = 0; i < {vpl}; i += 4) {{
                sum += {x}[{base} + i] + {x}[{base} + i + 1] + {x}[{base} + i + 2] + {x}[{base} + i + 3];
                x_thread[i] = {x}[{base} + i];
                x_thread[i + 1] = {x}[{base} + i + 1] / 16.0f;
                x_thread[i + 2] = {x}[{base} + i + 2] / 256.0f;
                x_thread[i + 3] = {x}[{base} + i + 3] / 4096.0f;
            }}
    """


def _lane_term(row_bytes: str, scales: str, biases: str, base: str, vpl: int, group: int) -> str:
    """MLX's qdot for the lane's inputs and one weight row: leaves
    ``scale * accum + sum * bias`` in ``term``."""
    return f"""
                const device uint16_t* ws = (const device uint16_t*)({row_bytes} + {base} / 2);
                float accum = 0;
                for (int i = 0; i < {vpl // 4}; i++) {{
                    accum +=
                        (x_thread[4 * i] * (ws[i] & 0x000f) +
                         x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
                         x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
                         x_thread[4 * i + 3] * (ws[i] & 0xf000));
                }}
                const float scale = {scales}[{base} / {group}];
                const float bias = {biases}[{base} / {group}];
                const float term = scale * accum + sum * bias;
    """


@functools.lru_cache(maxsize=None)
def _kernels(hc: int, d: int, rank: int, group: int, n_rows: int):
    """The kernels for ``hc`` streams of ``d``, low rank ``rank``, ``n_rows``
    down rows and quantization groups of ``group`` inputs (4 bits): (norm,
    norm after a write, down, up, the three grids for one row)."""
    import mlx.core as mx

    h = hc * d
    words, groups = h // 8, h // group  # of a down row
    up_words, up_groups = rank // 8, rank // group  # of an up row
    cols = max(1, min(8, 32 // hc))  # up: columns per threadgroup
    up_rows = min(_UP_ROWS, hc * cols)  # divides hc * cols: both are powers of two
    # MLX's norm kernel has this many simdgroups for a row of d.
    norm_sgs = -(-(-(-d // _RMS_READS)) // 32)
    down_vpl = _values_per_lane(n_rows, h)
    up_vpl = _values_per_lane(h, rank)
    blocks = h // (down_vpl * 32)  # of a down row: a simdgroup each

    def norm_src(write: bool) -> str:
        if write:
            # stream + block output * gain, as the stock multiply and add.
            take = f"""
                const bfloat16_t product = yr[idx] * gain;
                const bfloat16_t value = xr[idx] + product;
                streams[t * {h} + s * {d} + idx] = value;
                thread_x[i] = (float)value;
            """
            head = f"""
        const device bfloat16_t* yr = y + t * {d};
        const bfloat16_t gain = gains[t * {hc} + s];
            """
        else:
            take, head = "thread_x[i] = (float)xr[idx];", ""
        return f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint s = threadgroup_position_in_grid.x;  // the stream
        const uint t = threadgroup_position_in_grid.y;  // the window row
        const uint v = sg * 32 + lane;
        threadgroup float part[{norm_sgs}];
        threadgroup float rs[1];
        const device bfloat16_t* xr = x + t * {h} + s * {d};
        {head}

        // The stream's norm, as MLX's rms_single_row sums it.
        float thread_x[{_RMS_READS}];
        float acc = 0;
        for (int i = 0; i < {_RMS_READS}; i++) {{
            const uint idx = v * {_RMS_READS} + i;
            if (idx < {d}) {{
                {take}
            }} else {{
                thread_x[i] = 0;
            }}
            acc += thread_x[i] * thread_x[i];
        }}
        acc = simd_sum(acc);
        if (lane == 0) part[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {{
            float total = (lane < {norm_sgs}) ? part[lane] : 0;
            total = simd_sum(total);
            if (lane == 0) rs[0] = metal::precise::rsqrt(total / {d}u + eps[0]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The normed row: norm and weight in float32, then one rounding to bf16.
        for (int i = 0; i < {_RMS_READS}; i++) {{
            const uint idx = v * {_RMS_READS} + i;
            if (idx < {d}) {{
                nrm[t * {h} + s * {d} + idx] = static_cast<bfloat16_t>((thread_x[i] * rs[0]) * nw[s * {d} + idx]);
            }}
        }}
    """

    down_src = f"""
        const uint k = simdgroup_index_in_threadgroup;  // the block of inputs
        const uint lane = thread_index_in_simdgroup;
        const uint tg = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;  // the window row
        threadgroup float terms[{_DOWN_ROWS}][{blocks}][32];
        const device bfloat16_t* xr = nrm + t * {h};
        const uint base = k * {down_vpl * 32} + lane * {down_vpl};
        {_lane_inputs("xr", "base", down_vpl)}
        for (uint r = 0; r < {_DOWN_ROWS}; r++) {{
            const uint row = tg * {_DOWN_ROWS} + r;
            if (row < {n_rows}) {{
                const device uint8_t* wrow = (const device uint8_t*)(wd + row * {words});
                const device bfloat16_t* srow = sd + row * {groups};
                const device bfloat16_t* brow = bd + row * {groups};
                {_lane_term("wrow", "srow", "brow", "base", down_vpl, group)}
                terms[r][k][lane] = term;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Simdgroup r reduces the threadgroup's row r: a lane adds its
        // blocks' terms in block order, as the one-row kernel's lane does.
        if (k < {_DOWN_ROWS}) {{
            const uint row = tg * {_DOWN_ROWS} + k;
            float result = 0;
            for (uint b = 0; b < {blocks}; b++) result += terms[k][b][lane];
            result = simd_sum(result);
            if (lane == 0 && row < {n_rows}) {{
                const bfloat16_t low = static_cast<bfloat16_t>(result);
                const bfloat16_t q = low / bfloat16_t({hc}.0f);
                if (row < {rank}) {{
                    low_out[t * {rank} + row] = silu[as_type<uint16_t>(q)];
                }} else {{
                    inj_out[t * {hc} + row - {rank}] = bfloat16_t(2.0f) * sig[as_type<uint16_t>(q)];
                }}
            }}
        }}
    """

    up_src = f"""
        const uint g = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tg = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;  // the window row
        const device bfloat16_t* low_row = low_in + t * {rank};
        threadgroup bfloat16_t val[{hc}][{cols}];
        const uint base = lane * {up_vpl};
        {_lane_inputs("low_row", "base", up_vpl)}
        for (uint r = 0; r < {up_rows}; r++) {{
            const uint j = g * {up_rows} + r;
            const uint s = j / {cols};
            const uint cc = j % {cols};
            const uint row = s * {d} + tg * {cols} + cc;
            const device uint8_t* wrow = (const device uint8_t*)(wu + row * {up_words});
            const device bfloat16_t* srow = su + row * {up_groups};
            const device bfloat16_t* brow = bu + row * {up_groups};
            {_lane_term("wrow", "srow", "brow", "base", up_vpl, group)}
            float result = 0;
            result += term;
            result = simd_sum(result);
            if (lane == 0) {{
                const bfloat16_t up = static_cast<bfloat16_t>(result);
                const bfloat16_t m = sig[as_type<uint16_t>(up)];
                val[s][cc] = m * nrm[t * {h} + row];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g == 0 && lane < {cols}) {{
            bfloat16_t total = bfloat16_t(0.0f);
            for (uint s2 = 0; s2 < {hc}; s2++) total = val[s2][lane] + total;
            mixed[t * {d} + tg * {cols} + lane] = total * bfloat16_t(1.0f / {hc}.0f);
        }}
    """

    tag = f"{hc}x{d}_r{rank}_g{group}_n{n_rows}"
    norm = mx.fast.metal_kernel(
        name=f"qwen4_hc_norm_{tag}",
        input_names=["x", "nw", "eps"],
        output_names=["nrm"],
        source=norm_src(False),
    )
    write_norm = mx.fast.metal_kernel(
        name=f"qwen4_hc_write_norm_{tag}",
        input_names=["x", "y", "gains", "nw", "eps"],
        output_names=["streams", "nrm"],
        source=norm_src(True),
    )
    down = mx.fast.metal_kernel(
        name=f"qwen4_hc_down_{tag}",
        input_names=["nrm", "wd", "sd", "bd", "sig", "silu"],
        output_names=["low_out", "inj_out"],
        source=down_src,
    )
    up = mx.fast.metal_kernel(
        name=f"qwen4_hc_up_{tag}",
        input_names=["nrm", "wu", "su", "bu", "low_in", "sig"],
        output_names=["mixed"],
        source=up_src,
    )
    up_sgs = hc * cols // up_rows
    grids = (
        (hc * norm_sgs * 32, (norm_sgs * 32, 1, 1)),
        (-(-n_rows // _DOWN_ROWS) * blocks * 32, (blocks * 32, 1, 1)),
        (d // cols * up_sgs * 32, (up_sgs * 32, 1, 1)),
    )
    return norm, write_norm, down, up, grids


def _quant(lin) -> Optional[int]:
    """The group size of a 4-bit affine QuantizedLinear without bias, else None."""
    import mlx.nn as nn

    if not isinstance(lin, nn.QuantizedLinear) or "bias" in lin:
        return None
    if int(lin.bits) != 4 or str(getattr(lin, "mode", "affine")) != "affine":
        return None
    return int(lin.group_size)


def bind(mod) -> Optional[Callable[[Any], Any]]:
    """The fused forward of the hyper-connection ``mod`` for the rows
    ``[1, T, hc * d]`` bf16 of one sequence (T <= MAX_ROWS), or None when its
    shapes or storage are not the kernels'. The parameter arrays are bound
    here: bind after weight surgery.

    ``fused(hyper, write=None)`` gives ``(streams, mixed, inject)``; inject is
    None for a module without gains. ``write`` = (block output [1, T, d],
    gains [1, T, hc]), both bf16, is added to ``hyper`` first, and ``streams``
    is then that sum (else ``hyper`` itself)."""
    import mlx.core as mx

    hc, d, rank = int(mod.hc), int(mod.d), int(mod.lowrank)
    h = hc * d
    down, up = mod.mix_down, mod.input_mix_weight_up
    group = _quant(down)
    n_rows = rank + (hc if mod.use_combine else 0)
    cols = max(1, min(8, 32 // hc))
    if (
        group is None
        or _quant(up) != group
        or group % 16
        or h % group
        or rank % group
        or hc not in (1, 2, 4, 8)  # 1 / hc exact in bf16
        or d > _RMS_LIMIT
        or -(-(-(-d // _RMS_READS)) // 32) > 32
        or d % cols
        or _values_per_lane(n_rows, h) is None
        or _values_per_lane(h, rank) is None
        or h // (_values_per_lane(n_rows, h) * 32) > 32  # a down row's blocks: one threadgroup
        or mod.hc_norm.group_size != d
        or tuple(down.weight.shape) != (n_rows, h // 8)
        or tuple(up.weight.shape) != (h, rank // 8)
        or mod.hc_norm.weight.dtype != mx.float32
        or any(
            a.dtype != mx.bfloat16
            for a in (down.scales, down.biases, up.scales, up.biases)
        )
    ):
        return None
    norm, write_norm, down_kernel, up_kernel, grids = _kernels(hc, d, rank, group, n_rows)
    nw = mod.hc_norm.weight
    wd, sd, bd = down.weight, down.scales, down.biases
    wu, su, bu = up.weight, up.scales, up.biases
    eps = mx.array([float(mod.hc_norm.eps)], dtype=mx.float32)
    mx.eval(eps)
    sig, silu = _gate_tables()
    (grid0, tg0), (grid1, tg1), (grid2, tg2) = grids
    combine = bool(mod.use_combine)

    def fused(hyper, write=None):
        t = hyper.shape[1]
        if write is None:
            (nrm,) = norm(
                inputs=[hyper, nw, eps],
                grid=(grid0, t, 1),
                threadgroup=tg0,
                output_shapes=[(t * h,)],
                output_dtypes=[mx.bfloat16],
            )
        else:
            hyper, nrm = write_norm(
                inputs=[hyper, write[0], write[1], nw, eps],
                grid=(grid0, t, 1),
                threadgroup=tg0,
                output_shapes=[(1, t, h), (t * h,)],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        low, inject = down_kernel(
            inputs=[nrm, wd, sd, bd, sig, silu],
            grid=(grid1, t, 1),
            threadgroup=tg1,
            output_shapes=[(t * rank,), (1, t, hc)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        (mixed,) = up_kernel(
            inputs=[nrm, wu, su, bu, low, sig],
            grid=(grid2, t, 1),
            threadgroup=tg2,
            output_shapes=[(1, t, d)],
            output_dtypes=[mx.bfloat16],
        )
        return hyper, mixed, (inject if combine else None)

    return fused
