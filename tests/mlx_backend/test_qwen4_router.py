"""The Qwen4 decode row's MoE router (archs/qwen4_router.py) against the
single-row stage 1 of whole_moe.py: the same expert ids, scores and shared
gate, bit for bit."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():  # pragma: no cover
    pytest.skip("needs Metal", allow_module_level=True)

from maxmlx.mlx_backend import _a3b_whole_moe_kernels as kernels  # noqa: E402
from maxmlx.mlx_backend import whole_moe  # noqa: E402
from maxmlx.mlx_backend.archs import qwen4_router  # noqa: E402


def _storage(rows: int, seed: int, spread: float):
    """8-bit affine storage of ``rows`` x 2048 weights in groups of 64."""
    rng = np.random.default_rng(seed)
    weight = mx.array(rng.integers(0, 256, (rows, 2048), dtype=np.uint8)).view(mx.uint32)
    scales = mx.array((rng.standard_normal((rows, 32)) * spread / 128).astype(np.float32)).astype(mx.bfloat16)
    biases = mx.array((rng.standard_normal((rows, 32)) * spread).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(weight, scales, biases)
    return SimpleNamespace(weight=weight, scales=scales, biases=biases)


def _binding(seed: int, spread: float = 0.02):
    return SimpleNamespace(
        router=_storage(256, seed, spread),
        shared_scalar_gate=_storage(1, seed + 1, spread),
    )


def _bits(a):
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


@pytest.mark.parametrize("spread", [0.002, 0.02, 0.2])
def test_the_router_is_the_whole_moe_stage(spread):
    binding = _binding(7, spread)
    mx.random.seed(11)
    for trial in range(24):
        scale = (0.01, 0.3, 1.0, 4.0, 30.0, 300.0)[trial % 6]
        value = (mx.random.normal((1, 1, 2048)) * scale).astype(mx.bfloat16)
        want = kernels.target_m1_stage1(value, binding)
        got = qwen4_router.stage1(value, binding)
        mx.eval(*want, *got)
        for name, a, b in zip(("expert ids", "scores", "shared gate"), want, got):
            assert a.shape == b.shape and a.dtype == b.dtype, name
            assert np.array_equal(_bits(a), _bits(b)), (name, trial, np.array(a), np.array(b))
        assert len(set(np.array(got[0]).reshape(-1).tolist())) == 8


def test_equal_logits_pick_the_same_experts():
    """Ties (all rows equal) take the vendored stage's order."""
    binding = _binding(3)
    row = binding.router
    tied = SimpleNamespace(
        weight=mx.broadcast_to(row.weight[:1], row.weight.shape) + 0,
        scales=mx.broadcast_to(row.scales[:1], row.scales.shape) + 0,
        biases=mx.broadcast_to(row.biases[:1], row.biases.shape) + 0,
    )
    binding = SimpleNamespace(router=tied, shared_scalar_gate=binding.shared_scalar_gate)
    value = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
    want = kernels.target_m1_stage1(value, binding)
    got = qwen4_router.stage1(value, binding)
    mx.eval(*want, *got)
    for a, b in zip(want, got):
        assert np.array_equal(_bits(a), _bits(b))


def test_a_block_without_a_whole_moe_route_keeps_its_own_call():
    block = object()
    x = mx.zeros((1, 1, 2048), dtype=mx.bfloat16)
    assert qwen4_router.route(block, x) is None
    # ... and so does a window or another dtype on a bound block.
    whole_moe._ROUTES[id(block)] = {1: lambda value: value}
    try:
        assert qwen4_router.route(block, mx.zeros((1, 2, 2048), dtype=mx.bfloat16)) is None
        assert qwen4_router.route(block, mx.zeros((1, 1, 2048), dtype=mx.float32)) is None
    finally:
        whole_moe._ROUTES.pop(id(block), None)
        qwen4_router._BOUND.pop(id(block), None)
