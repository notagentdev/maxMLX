"""Qwen4's MoE block for a decode row with the router stage in two short kernels.

MLX encodes a forward into concurrent compute passes: kernels that share no
buffer run at the same time, and a kernel that reads what another wrote gets
a memory barrier in front (mlx 0.32.1, backend/metal/device.cpp,
``maybeInsertBarrier``). A decode row is one long chain of such dependent
kernels, so its time is the sum of the chain's latencies, and a kernel's
latency is its slowest thread: the bytes it reads matter less than how long
one thread works.

The single-row block of whole_moe.py is three dependent kernels (router and
top-8, gate/up of the nine experts, down and weighting). Measured 2026-12-06
on Qwen4-35B-A3B (M1 Max) in a chain with real buffer dependencies: 56, 39
and 27 us, 141 us per block, 5.6 of a token's 14.8 ms. The router is the
slowest and the smallest: 0.5 MB of 8-bit weights, in one threadgroup of 256
threads that each walk 2048 inputs for 32 experts.

Here the router is two kernels:

    projection  a threadgroup owns four rows of the 8-bit router matrix (the
                shared expert's scalar gate is row 256), each of its eight
                simdgroups one block of 256 inputs; a row's lanes then add
                their blocks' terms in block order and reduce. A lane has 8
                inputs and 32 multiplications.
    top-8       the softmax over the 256 logits, the eight largest and their
                renormalized scores, in one threadgroup: whole_moe's own
                statements (MTPLX, Apache-2.0, vendored in
                _a3b_whole_moe_kernels.py), reading the logits from a buffer.

The result is the vendored stage's result bit for bit: each lane adds the
same terms in the same order, and which thread computes a term does not
change it (tests/mlx_backend/test_qwen4_router.py). The gate/up and the down
stage stay the vendored kernels.

Measured the same way: the router 56 -> 15 us, the block 141 -> 96 us.

MAXMLX_QWEN4_MOE_ROUTER=0 keeps the whole-MoE route as it is.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Callable, Dict, Optional, Tuple

import mlx.core as mx

EXPERTS = 256
HIDDEN = 2048
TOP_K = 8
GROUP = 64  # inputs per quantization group of the router (8 bits)
_ROWS = 4  # projection: rows per threadgroup
_BLOCKS = HIDDEN // 256  # blocks of 32 lanes x 8 inputs (MLX's 8-bit vector matmul)

# id(block) -> (the whole-MoE single-row route it stands in for, the bound call or None)
_BOUND: Dict[int, Tuple[Any, Optional[Callable[[Any], Any]]]] = {}


@functools.lru_cache(maxsize=1)
def enabled() -> bool:
    return os.environ.get("MAXMLX_QWEN4_MOE_ROUTER", "1").strip() != "0"


_PROJECTION = f"""
    const uint k = simdgroup_index_in_threadgroup;  // the block of inputs
    const uint lane = thread_index_in_simdgroup;
    const uint tg = threadgroup_position_in_grid.x;
    threadgroup float terms[{_ROWS}][{_BLOCKS}][32];
    const uint k_lane = k * 256 + lane * 8;
    float input_values[8];
    float input_sum = 0.0f;
    for (uint item = 0; item < 8; ++item) {{
        float input_value = float(value[k_lane + item]);
        input_values[item] = input_value;
        input_sum += input_value;
    }}
    for (uint r = 0; r < {_ROWS}; ++r) {{
        const uint expert = tg * {_ROWS} + r;  // row {EXPERTS}: the shared expert's gate
        if (expert <= {EXPERTS}) {{
            const device uchar* weights = expert < {EXPERTS}
                ? reinterpret_cast<const device uchar*>(router_weight) + expert * {HIDDEN} + k_lane
                : reinterpret_cast<const device uchar*>(shared_gate_weight) + k_lane;
            const uint meta = k_lane / {GROUP};
            const float scale = expert < {EXPERTS}
                ? float(router_scales[expert * {HIDDEN // GROUP} + meta])
                : float(shared_gate_scales[meta]);
            const float bias = expert < {EXPERTS}
                ? float(router_biases[expert * {HIDDEN // GROUP} + meta])
                : float(shared_gate_biases[meta]);
            float quantized_dot = 0.0f;
            for (uint item = 0; item < 8; ++item) {{
                quantized_dot += input_values[item] * float(weights[item]);
            }}
            terms[r][k][lane] = scale * quantized_dot + input_sum * bias;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Simdgroup r reduces the threadgroup's row r: a lane adds its blocks'
    // terms in block order, as the one-threadgroup kernel's lane does.
    if (k < {_ROWS}) {{
        const uint expert = tg * {_ROWS} + k;
        float result = 0.0f;
        for (uint b = 0; b < {_BLOCKS}; ++b) result += terms[k][b][lane];
        const float reduced = simd_sum(result);
        if (lane == 0 && expert <= {EXPERTS}) {{
            if (expert < {EXPERTS}) {{
                router_logits[expert] = bfloat16_t(reduced);
            }} else {{
                shared_gate[0] = bfloat16_t(reduced);
            }}
        }}
    }}
"""

# The softmax and the top-8 of one row: the statements of whole_moe's
# single-row stage 1 (MTPLX, Apache-2.0), with the logits read from a buffer.
_TOP_K = f"""
    using namespace metal;
    constexpr uint TOP_K = {TOP_K};
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;

    threadgroup bfloat16_t probabilities[{EXPERTS}];
    threadgroup float simd_values[8];
    threadgroup float local_probabilities[64];
    threadgroup int local_indices[64];
    threadgroup float merged_probabilities[TOP_K];
    threadgroup int merged_indices[TOP_K];

    float local_logit = float(router_logits[tid]);
    float local_maximum = simd_max(local_logit);
    if (lane == 0) {{
        simd_values[simd_gid] = local_maximum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum_candidate = lane < 8 ? simd_values[lane] : -INFINITY;
    float row_maximum = simd_max(maximum_candidate);
    if (simd_gid == 0 && lane == 0) {{
        simd_values[0] = row_maximum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float probability = metal::exp(local_logit - simd_values[0]);
    float local_sum = simd_sum(probability);
    if (lane == 0) {{
        simd_values[simd_gid] = local_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_candidate = lane < 8 ? simd_values[lane] : 0.0f;
    float row_sum = simd_sum(sum_candidate);
    if (simd_gid == 0 && lane == 0) {{
        simd_values[0] = row_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    probabilities[tid] = bfloat16_t(probability / simd_values[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float candidate_probability = float(probabilities[tid]);
    int candidate_index = int(tid);
    for (int rank = 0; rank < int(TOP_K); ++rank) {{
        float winner_probability = simd_max(candidate_probability);
        float winner_index_value = simd_max(
            candidate_probability == winner_probability
                ? float(candidate_index)
                : -1.0f);
        int winner_index = int(winner_index_value);
        if (lane == 0) {{
            int destination = int(simd_gid * TOP_K) + rank;
            local_probabilities[destination] = winner_probability;
            local_indices[destination] = winner_index;
        }}
        if (candidate_index == winner_index) {{
            candidate_probability = -INFINITY;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {{
        int slot0 = int(lane);
        int slot1 = int(lane) + 32;
        float probability0 = local_probabilities[slot0];
        float probability1 = local_probabilities[slot1];
        int index0 = local_indices[slot0];
        int index1 = local_indices[slot1];

        for (int rank = 0; rank < int(TOP_K); ++rank) {{
            bool take1 = probability1 > probability0
                || (probability1 == probability0 && index1 > index0);
            float lane_probability = take1 ? probability1 : probability0;
            int lane_index = take1 ? index1 : index0;
            float winner_probability = simd_max(lane_probability);
            float winner_index_value = simd_max(
                lane_probability == winner_probability
                    ? float(lane_index)
                    : -1.0f);
            int winner_index = int(winner_index_value);
            if (lane == 0) {{
                merged_probabilities[rank] = winner_probability;
                merged_indices[rank] = winner_index;
            }}
            if (lane_index == winner_index) {{
                if (take1) {{
                    probability1 = -INFINITY;
                }} else {{
                    probability0 = -INFINITY;
                }}
            }}
        }}

        if (lane == 0) {{
            bfloat16_t rounded_denominator = bfloat16_t(0.0f);
            for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {{
                rounded_denominator = bfloat16_t(
                    float(rounded_denominator)
                    + merged_probabilities[TOP_K - 1 - output_rank]);
            }}
            for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {{
                int source_rank = int(TOP_K) - 1 - output_rank;
                expert_ids[output_rank] = uint(merged_indices[source_rank]);
                route_scores[output_rank] = bfloat16_t(
                    merged_probabilities[source_rank]
                    / float(rounded_denominator));
            }}
        }}
    }}
"""


@functools.lru_cache(maxsize=1)
def _kernels():
    projection = mx.fast.metal_kernel(
        name="qwen4_router_projection",
        input_names=[
            "value",
            "router_weight",
            "router_scales",
            "router_biases",
            "shared_gate_weight",
            "shared_gate_scales",
            "shared_gate_biases",
        ],
        output_names=["router_logits", "shared_gate"],
        source=_PROJECTION,
    )
    top_k = mx.fast.metal_kernel(
        name="qwen4_router_top_k",
        input_names=["router_logits"],
        output_names=["expert_ids", "route_scores"],
        source=_TOP_K,
    )
    return projection, top_k


def stage1(value: mx.array, binding: Any):
    """(expert ids [1, 8] uint32, their scores [1, 8], the shared expert's gate
    [1, 1]) of one row ``value`` [..., 2048] bf16: whole_moe's single-row
    stage 1, bit for bit."""
    projection, top_k = _kernels()
    router, gate = binding.router, binding.shared_scalar_gate
    logits, shared_gate = projection(
        inputs=[
            value,
            router.weight,
            router.scales,
            router.biases,
            gate.weight,
            gate.scales,
            gate.biases,
        ],
        grid=(-(-(EXPERTS + 1) // _ROWS) * _BLOCKS * 32, 1, 1),
        threadgroup=(_BLOCKS * 32, 1, 1),
        output_shapes=[(EXPERTS,), (1, 1)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    expert_ids, route_scores = top_k(
        inputs=[logits],
        grid=(EXPERTS, 1, 1),
        threadgroup=(EXPERTS, 1, 1),
        output_shapes=[(1, TOP_K), (1, TOP_K)],
        output_dtypes=[mx.uint32, mx.bfloat16],
    )
    return expert_ids, route_scores, shared_gate


def bind(binding: Any) -> Callable[[mx.array], mx.array]:
    """The block of one decode row for whole_moe's ``binding``."""
    from .. import _a3b_whole_moe_kernels as kernels

    down = kernels.bind_target_m1_stage3(binding)

    def call(value: mx.array) -> mx.array:
        expert_ids, route_scores, shared_gate = stage1(value, binding)
        activations = kernels.target_m1_stage2(value, expert_ids, binding)
        return down(activations, expert_ids, route_scores, shared_gate).reshape(*value.shape)

    return call


def route(block: Any, x: mx.array) -> Optional[Callable[[mx.array], mx.array]]:
    """The call for the decode row ``x`` [1, 1, 2048] bf16 through ``block``,
    or None: then the block's own call decides. Only a block whole_moe.py has
    bound for single rows is taken (its install proved the storage)."""
    from .. import whole_moe

    routes = whole_moe._ROUTES.get(id(block))
    stock = routes.get(1) if routes else None
    if stock is None or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] != 1 or x.dtype != mx.bfloat16:
        return None
    entry = _BOUND.get(id(block))
    if entry is None or entry[0] is not stock:
        made = whole_moe._binding(block) if enabled() else None
        bound = None if (made is None or isinstance(made, str)) else bind(made)
        entry = _BOUND[id(block)] = (stock, bound)
    return entry[1]
