"""The top-k support and draw kernels (topk_kernel.py) against the stock
sampler path (spec_sample) and a host computation."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="the kernels need MLX")

from maxmlx.mlx_backend import spec_sample, topk_kernel  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


def _rows(r, v, seed=0, dtype=None, scale=3.0):
    rng = np.random.default_rng(seed)
    x = mx.array((rng.standard_normal((r, v)) * scale).astype(np.float32))
    return x.astype(dtype or mx.bfloat16)


def _host(row, temperature, k, top_p):
    """ids (largest first), shares, shaped probabilities of one row, on the host in float64."""
    x = np.asarray(row, dtype=np.float64) / temperature
    x = np.where(np.isnan(x), -np.inf, x)
    order = np.argsort(-x, kind="stable")[:k]
    m = x.max()
    lse = m + np.log(np.exp(x - m).sum())
    shares = np.exp(x[order] - lse)
    kept = shares.copy()
    if top_p:
        kept = np.where((np.cumsum(shares) - shares) < top_p, shares, 0.0)
    return order, shares, kept / kept.sum()


@pytest.mark.parametrize("v,k", [(4096, 20), (5000, 20), (1024, 8), (2500, 1), (248320, 20), (300, 32), (70000, 64)])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_support_is_the_k_largest_with_their_shares(v, k, dtype):
    dt = getattr(mx, dtype)
    x = _rows(3, v, seed=v + k, dtype=dt)
    # float32 rows have no equal values at the edge of the support; bf16 rows can.
    _, ids, shares = topk_kernel.draw(x, 0.7, k, 0.0)
    ids, shares = np.array(ids), np.array(shares)
    xf = np.array(x.astype(mx.float32))
    for r in range(3):
        want_ids, want_shares, _ = _host(xf[r], 0.7, k, 0.0)
        got_vals = xf[r][ids[r]]
        assert len(set(ids[r].tolist())) == k
        assert np.all(np.diff(got_vals) <= 0)  # largest first
        assert np.array_equal(got_vals, xf[r][want_ids])  # the same values (equal ones may swap)
        assert np.allclose(shares[r], want_shares, rtol=2e-5, atol=1e-9)
        if dtype == "float32":
            assert ids[r].tolist() == want_ids.tolist()


def test_support_matches_the_stock_support():
    spec = spec_sample.SamplerSpec(0.8, 20, 0.95)
    x = _rows(2, 248320, seed=5, dtype=mx.float32)
    ids, probs = (np.array(a) for a in topk_kernel.support(x, spec))
    ref_ids, ref_probs = (np.array(a) for a in spec_sample.support(x, spec))
    for r in range(2):
        want = dict(zip(ref_ids[r].tolist(), ref_probs[r].tolist()))
        assert set(ids[r].tolist()) == set(want)
        for t, p in zip(ids[r].tolist(), probs[r].tolist()):
            assert abs(p - want[t]) <= 2e-5 * want[t] + 1e-9


@pytest.mark.parametrize("top_p", [0.0, 0.6, 0.95])
def test_the_draw_is_the_inverse_of_the_cumulative_distribution(top_p):
    k, v, t = 20, 6000, 0.9
    x = _rows(1, v, seed=11, dtype=mx.float32, scale=2.0)
    order, _, shaped = _host(np.array(x)[0], t, k, top_p)
    cdf = np.cumsum(shaped)
    us = np.linspace(0.0, 0.999, 97, dtype=np.float32)
    rows = mx.broadcast_to(x, (len(us), v))
    tokens, _, _ = topk_kernel.draw(rows, t, k, top_p, u=mx.array(us))
    tokens = np.array(tokens)
    edge = 0
    for u, token in zip(us.tolist(), tokens.tolist()):
        j = int(np.searchsorted(cdf, u, side="right"))
        j = min(j, int(np.nonzero(shaped > 0)[0][-1]))
        if abs(cdf[j] - u) < 1e-5 or (j and abs(cdf[j - 1] - u) < 1e-5):
            edge += 1  # float32 against float64 at a boundary
            continue
        assert token == int(order[j])
    assert edge < 5
    if top_p:
        assert set(tokens.tolist()) <= set(order[shaped > 0].tolist())


def test_the_sampler_draws_the_shaped_distribution():
    """Many draws of one row against the host's shaped probabilities."""
    spec = spec_sample.SamplerSpec(1.0, 20, 0.9)
    x = _rows(1, 3000, seed=3, dtype=mx.float32, scale=1.5)
    order, _, shaped = _host(np.array(x)[0], 1.0, 20, 0.9)
    n = 20000
    mx.random.seed(7)
    sample = topk_kernel.sampler(spec)
    tokens = np.array(sample(mx.broadcast_to(x - mx.logsumexp(x, axis=-1, keepdims=True), (n, 3000))))
    counts = {int(t): 0 for t in order}
    for t in tokens.tolist():
        assert t in counts
        counts[t] += 1
    for t, p in zip(order.tolist(), shaped.tolist()):
        assert abs(counts[t] / n - p) < 4 * np.sqrt(max(p * (1 - p), 1e-9) / n) + 1e-3
    assert tokens.dtype == np.int32


def test_masked_columns_and_nan_are_never_drawn():
    v, k = 2100, 8
    x = np.full((2, v), -np.inf, dtype=np.float32)
    x[0, [5, 900, 2099]] = [1.0, 2.0, 0.5]  # fewer finite columns than k
    x[1, :] = 0.0
    x[1, 7] = np.nan
    x[1, 1500] = 3.0
    mx.random.seed(1)
    for _ in range(20):
        tokens, ids, shares = (np.array(a) for a in topk_kernel.draw(mx.array(x), 1.0, k, 0.0))
        assert tokens[0] in (5, 900, 2099) and tokens[1] != 7
    assert ids[0][:3].tolist() == [900, 5, 2099]
    assert np.allclose(shares[0][:3], np.exp([2.0, 1.0, 0.5]) / np.exp([2.0, 1.0, 0.5]).sum(), rtol=1e-5)
    assert np.all(shares[0][3:] == 0.0) and 7 not in ids[1].tolist()


def test_top_gives_the_columns_and_their_values():
    x = _rows(4, 9000, seed=21, dtype=mx.bfloat16)
    ids, values = (np.array(a) for a in topk_kernel.top(x, 16))
    xf = np.array(x.astype(mx.float32))
    for r in range(4):
        want = np.sort(xf[r])[::-1][:16]
        assert np.array_equal(values[r], want)
        assert np.array_equal(xf[r][ids[r]], want) and len(set(ids[r].tolist())) == 16
    assert ids.dtype == np.int32 and values.dtype == np.float32


def test_what_the_kernels_take():
    assert topk_kernel.fits(248320, 20) and topk_kernel.fits(4096, 1)
    assert topk_kernel.fits(248320, 64) and not topk_kernel.fits(248320, 65)
    assert not topk_kernel.fits(3_000_000, 20)  # more blocks than a lane keeps positions for
    assert not topk_kernel.fits(10, 20) and not topk_kernel.fits(1000, 0)
