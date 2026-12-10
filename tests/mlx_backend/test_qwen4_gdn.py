"""Qwen4's delta net as one kernel (archs/qwen4_gdn.py): the stock chain's
output and states, bit for bit, for decode rows and window rows."""

import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="the arch needs MLX")
pytest.importorskip("mlx_lm")

sys.path.insert(0, os.path.dirname(__file__))

from test_qwen4_moe_arch import TEXT  # noqa: E402

from maxmlx.mlx_backend.archs import qwen4_gdn, qwen4_moe  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


def _net(seed, *, hk=2, hv=4, hidden=96):
    """A delta net with the real head width (128) and bf16 weights."""
    text = dict(TEXT)
    text.update(
        hidden_size=hidden, linear_num_key_heads=hk, linear_num_value_heads=hv,
        linear_key_head_dim=128, linear_value_head_dim=128, output_gate_type="sigmoid",
    )
    args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": text}).text
    net = qwen4_moe.GatedDeltaNet(args)
    net.eval()  # the kernels are for inference
    mx.random.seed(seed)
    from mlx.utils import tree_flatten, tree_unflatten

    flat = []
    for name, value in tree_flatten(net.parameters()):
        scale = 0.5 if name.endswith("conv1d.weight") else (1.0 if "norm" in name or name in ("A_log", "dt_bias") else hidden**-0.5)
        new = mx.random.normal(value.shape) * scale
        if name == "norm.weight":
            new = 1 + 0.2 * new
        flat.append((name, new.astype(mx.bfloat16)))
    net.update(tree_unflatten(flat))
    net.A_log = net.A_log.astype(mx.float32)
    mx.eval(net.parameters())
    return net, args


def _cache(net):
    from mlx_lm.models.cache import ArraysCache

    return ArraysCache(2)


def _bits(a):
    a = mx.array(a) if not isinstance(a, mx.array) else a
    return np.array(a.view(mx.uint8) if a.dtype != mx.float32 else a.view(mx.uint32))


def _run(net, rows, fused, hidden):
    """Outputs and final states of a row plan (`rows`: window widths) with or
    without the kernel."""
    net._step = None if fused else False
    cache = _cache(net)
    mx.random.seed(7)
    outs = []
    first = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
    outs.append(net(first, None, cache))  # the stock path makes the states
    for t in rows:
        x = mx.random.normal((1, t, hidden)).astype(mx.bfloat16) * 1.5
        outs.append(net(x, None, cache))
        mx.eval(outs[-1], cache[0], cache[1])
    return outs, cache[0], cache[1]


@pytest.mark.parametrize("hk,hv", [(2, 4), (2, 2), (1, 3)])
def test_the_kernel_is_the_stock_chain(hk, hv):
    net, args = _net(3, hk=hk, hv=hv)
    assert qwen4_gdn.bind(net) is not None
    plan = [1] * 12 + [2, 3, 4, 1, 1, 8, 5, 1]
    want, conv_w, state_w = _run(net, plan, False, args.hidden_size)
    got, conv_g, state_g = _run(net, plan, True, args.hidden_size)
    assert callable(net._step)
    for i, (a, b) in enumerate(zip(got, want)):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(_bits(a), _bits(b)), f"output {i} (rows {([1] + plan)[i]})"
    assert conv_g.shape == conv_w.shape and np.array_equal(_bits(conv_g), _bits(conv_w))
    assert state_g.dtype == state_w.dtype == mx.float32
    assert np.array_equal(_bits(state_g), _bits(state_w))


def test_a_refused_threadgroup_keeps_the_stock_chain(monkeypatch):
    net, args = _net(5)
    assert qwen4_gdn.bind(net) is not None

    def refused(*shape):
        def launch(**kw):
            raise ValueError("Thread group size (1024) is greater than the maximum allowed threads per threadgroup (896).")

        return launch

    monkeypatch.setattr(qwen4_gdn, "_kernel", refused)
    assert qwen4_gdn.bind(net) is None
    plan = [1, 1, 2]
    want, conv_w, state_w = _run(net, plan, False, args.hidden_size)
    got, conv_g, state_g = _run(net, plan, True, args.hidden_size)
    assert net._step is False
    for a, b in zip(got, want):
        assert np.array_equal(_bits(a), _bits(b))
    assert np.array_equal(_bits(state_g), _bits(state_w))


def test_the_kernel_leaves_other_calls_to_the_stock_chain(monkeypatch):
    net, args = _net(5)
    from mlx_lm.models.cache import ArraysCache

    x = mx.random.normal((2, 3, args.hidden_size)).astype(mx.bfloat16)
    net(x, None, ArraysCache(2))  # two sequences
    assert net._step is None
    cache = ArraysCache(2)
    net(x[:1], None, cache)  # no state yet
    assert net._step is None
    net(mx.random.normal((1, qwen4_gdn.MAX_ROWS + 1, args.hidden_size)).astype(mx.bfloat16), None, cache)
    assert net._step is None
    monkeypatch.setenv("MAXMLX_QWEN4_GDN_STEP", "0")
    net(x[:1], None, cache)
    assert net._step is False


def test_a_recorded_window_keeps_its_first_rows():
    from maxmlx.mlx_backend.archs import qwen4_prefix

    net, args = _net(9)
    hidden = args.hidden_size
    mx.random.seed(11)
    rows = mx.random.normal((1, 5, hidden)).astype(mx.bfloat16)
    first = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
    for keep in (1, 2, 4, 5):
        cache = _cache(net)
        net(first, None, cache)
        records = {}
        qwen4_prefix._SINK = records
        try:
            net(rows, None, cache)
        finally:
            qwen4_prefix._SINK = None
        rec = records[id(net)]
        assert isinstance(rec[0], str) and net.recorded_rows(rec) == 5
        conv, state = net.kept(rec, keep)
        want = _cache(net)
        net(first, None, want)
        net(rows[:, :keep], None, want)
        mx.eval(conv, state, want[0], want[1])
        assert np.array_equal(_bits(conv), _bits(want[0])), keep
        assert np.array_equal(_bits(state), _bits(want[1])), keep
