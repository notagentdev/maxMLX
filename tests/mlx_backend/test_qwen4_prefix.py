"""Qwen4's prefix commit (archs/qwen4_prefix.py): a verify window that keeps
only its first rows leaves the caches as a forward of those rows alone does."""

import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="the arch needs MLX")
pytest.importorskip("mlx_lm")

sys.path.insert(0, os.path.dirname(__file__))

from test_qwen4_moe_arch import _float_model, _ids  # noqa: E402

from maxmlx.mlx_backend.archs import qwen4_moe, qwen4_prefix  # noqa: E402

PROMPT, WINDOW = 14, 4


@pytest.fixture(scope="module")
def model():
    return _float_model(seed=23)


@pytest.fixture(scope="module")
def ids():
    return [int(t) for t in _ids(seed=9, n=PROMPT + WINDOW + 6)[0]]


def _forward(model, tokens, cache):
    logits = model(mx.array(tokens)[None], cache=cache)
    mx.eval(logits)
    return logits


def _arrays(cache):
    """Every array a set of caches holds, as the next forward reads them."""
    out = []
    for entry in cache:
        parts = entry.caches if hasattr(entry, "caches") else [entry]
        for part in parts:
            out.extend(None if a is None else np.array(a.astype(mx.float32)) for a in part.state)
    return out


def _same(a, b, what):
    assert len(a) == len(b), what
    for i, (x, y) in enumerate(zip(a, b)):
        assert (x is None) == (y is None), f"{what}: array {i}"
        if x is not None:
            assert x.shape == y.shape, f"{what}: array {i} {x.shape} vs {y.shape}"
            assert np.allclose(x, y, rtol=1e-4, atol=1e-5), f"{what}: array {i}, max diff {np.abs(x - y).max()}"


def _window(model, ids, keep):
    """The caches after the window kept `keep` of its rows."""
    cache = model.make_cache()
    _forward(model, ids[:PROMPT], cache)
    with qwen4_prefix.capture(model) as records:
        _forward(model, ids[PROMPT : PROMPT + WINDOW], cache)
    assert qwen4_prefix.sink() is None
    assert qwen4_prefix.commit_prefix(model, cache, records, keep, WINDOW)
    return cache


@pytest.mark.parametrize("keep", range(1, WINDOW + 1))
def test_a_kept_prefix_is_the_forward_of_its_rows(model, ids, keep):
    got = _window(model, ids, keep)
    want = model.make_cache()
    _forward(model, ids[:PROMPT], want)
    _forward(model, ids[PROMPT : PROMPT + keep], want)
    _same(_arrays(got), _arrays(want), f"caches after {keep} of {WINDOW} rows")
    # And the text goes on the same way: a window, then single rows.
    nxt = ids[PROMPT + WINDOW :]
    for tokens in (nxt[:3], nxt[3:4], nxt[4:5]):
        a, b = _forward(model, tokens, got), _forward(model, tokens, want)
        assert np.allclose(np.array(a), np.array(b), rtol=1e-4, atol=1e-4), f"logits after keeping {keep}"
    _same(_arrays(got), _arrays(want), f"caches {len(nxt[:5])} rows later")


def test_the_layers_record_only_inside_a_capture(model, ids):
    cache = model.make_cache()
    assert qwen4_prefix.supported(model)
    with qwen4_prefix.capture(model) as records:
        _forward(model, ids[:PROMPT], cache)
    layers = model.language_model.model.layers
    delta = [layer.linear_attn for layer in layers if hasattr(layer, "linear_attn")]
    assert all(id(m) in records for m in delta)
    ple = [layer.ple for layer in layers if layer.ple is not None]
    assert ple and all(id(p) in records and id(p.ple_embedding) in records for p in ple)
    assert len(records) == len(delta) + 2 * len(ple)
    # No capture: nothing is recorded and no forward keeps a reference.
    _forward(model, ids[PROMPT : PROMPT + 2], cache)
    assert qwen4_prefix.sink() is None and len(records) == len(delta) + 2 * len(ple)


def test_a_window_the_records_do_not_cover_is_declined(model, ids):
    cache = model.make_cache()
    _forward(model, ids[:PROMPT], cache)
    with qwen4_prefix.capture(model) as records:
        _forward(model, ids[PROMPT : PROMPT + WINDOW], cache)
    before = _arrays(cache)
    first = next(layer.linear_attn for layer in model.language_model.model.layers if hasattr(layer, "linear_attn"))
    assert not qwen4_prefix.commit_prefix(model, cache, {}, 2, WINDOW)
    assert not qwen4_prefix.commit_prefix(model, cache, records, 0, WINDOW)
    assert not qwen4_prefix.commit_prefix(model, cache, records, WINDOW + 1, WINDOW)
    # Records of a window of another width, and records with a layer missing.
    assert not qwen4_prefix.commit_prefix(model, cache, records, 2, WINDOW + 1)
    partial = {k: v for k, v in records.items() if k != id(first)}
    assert not qwen4_prefix.commit_prefix(model, cache, partial, 2, WINDOW)
    _same(_arrays(cache), before, "a declined commit changes nothing")
    # The whole window kept: nothing to do, and that is a commit.
    assert qwen4_prefix.commit_prefix(model, cache, records, WINDOW, WINDOW)
    _same(_arrays(cache), before, "the whole window kept")


def test_the_switch_turns_the_capture_off(model, ids, monkeypatch):
    monkeypatch.setenv("MAXMLX_QWEN4_PREFIX_COMMIT", "0")
    assert not qwen4_prefix.supported(model)
    cache = model.make_cache()
    with qwen4_prefix.capture(model) as records:
        _forward(model, ids[:PROMPT], cache)
    assert records == {}
    with qwen4_prefix.capture(None) as records:
        assert records == {}


def test_the_arch_names_its_capture():
    """The speculative loop finds it as the text model's module attribute."""
    assert qwen4_moe.prefix_capture is qwen4_prefix
    for name in ("supported", "capture", "commit_prefix"):
        assert callable(getattr(qwen4_moe.prefix_capture, name))
