"""Qwen4-35B-A3B (``qwen4_moe``) as a maxMLX arch.

A tiny pack is written the way the published MLX packs store the model: the
norm scales as ``w`` (for ``1 + w``) in bf16, the hyper-connection's mix down
and block inject as two linears, the n-gram table as quantized row shards with
its hash constants beside it. Loaded through ``mlx_lm.utils.load_model`` it
must reproduce the model it was written from, read the n-gram rows bit for bit
with either reader, and give the same logits with and without a cache. The
hyper-connection decode kernels must equal the stock ops bit for bit.

An independent check of the architecture itself is at the end: mlx-vlm's own
implementation, when it is installed.
"""

import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="the arch needs MLX")
pytest.importorskip("mlx_lm")

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from maxmlx.mlx_backend.archs import qwen4_hc, qwen4_moe, qwen4_mtp, qwen4_ngram, qwen4_window  # noqa: E402

TEXT = {
    "model_type": "qwen4_moe_text",
    "max_position_embeddings": 4096,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 500,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [2, 1, 1],
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
    "eos_token_id": 3,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 64,
    "indexer_n_heads": 16,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 4000,  # 16 k rows: the mapped table spans 80 pages
    "ple_embed_dim": 256,  # 4 hash heads of 64 dims: two quantization groups a row
    "ple_layer_ids": [2],
    "full_attention_interval": 4,
    "output_gate_type": "sigmoid",
    "hidden_act": "silu",
}
SHARDS = 4
HEAD_DIM = 64
NGRAM = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding."


class _MemoryStore:
    """The quantized table in memory, read like ``NGramStore``."""

    lazy = False

    def __init__(self, weight, scales, biases):
        self.parts = (weight, scales, biases)
        self.rows = int(weight.shape[0])
        self.lookups = 0

    def dequantize(self, rows):
        idx = mx.array(np.asarray(rows).reshape(-1).astype(np.int32))
        w, s, b = (p[idx] for p in self.parts)
        return mx.dequantize(w, s, b, group_size=32, bits=4)


def _source_model(seed: int = 0):
    """A quantized bf16 model with float32 norm scales, and its n-gram table."""
    mx.random.seed(seed)
    args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": dict(TEXT)})
    model = qwen4_moe.Model(args)
    nn.quantize(model, group_size=64, bits=4)
    model.set_dtype(mx.bfloat16)
    # The checkpoint's `w`: small, so that bf16 cannot hold `1 + w`.
    small = {}
    for name, value in tree_flatten(model.parameters()):
        if name.endswith(qwen4_moe._FOLD_ONE):
            small[name] = (0.02 * mx.random.normal(value.shape)).astype(mx.bfloat16)
    model.load_weights([(k, 1.0 + v.astype(mx.float32)) for k, v in small.items()], strict=False)

    emb = model.layers[1].ple.ple_embedding
    rows = -(-emb.table_rows // SHARDS) * SHARDS
    table = mx.random.normal((rows, emb.head_dim)) * 0.5
    w, s, b = mx.quantize(table, group_size=32, bits=4)
    s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
    emb._store = _MemoryStore(w, s, b)
    model.eval()
    mx.eval(model.parameters(), w, s, b)
    return model, small, (w, s, b)


class _FloatStore:
    lazy = False

    def __init__(self, table):
        self.table = table
        self.rows = int(table.shape[0])

    def dequantize(self, rows):
        return self.table[mx.array(np.asarray(rows).reshape(-1).astype(np.int32))]


def _jitter(module, scale=0.2):
    """Move every 1-D parameter (the norm scales) off its initial value."""
    noisy = [
        (k, v + scale * mx.random.normal(v.shape))
        for k, v in tree_flatten(module.parameters())
        if v.ndim == 1 and mx.issubdtype(v.dtype, mx.floating)
    ]
    module.load_weights(noisy, strict=False)


def _float_model(seed=21):
    """Float32 weights and table: every path then agrees to float32 rounding
    (a bf16 pack differs by its rounding between MLX's 1-row and N-row kernels)."""
    mx.random.seed(seed)
    args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": dict(TEXT)})
    model = qwen4_moe.Model(args)
    _jitter(model)
    emb = model.layers[1].ple.ple_embedding
    emb._store = _FloatStore(mx.random.normal((emb.table_rows, emb.head_dim)) * 0.5)
    model.eval()
    mx.eval(model.parameters(), emb._store.table)
    return model


@pytest.fixture(scope="module")
def float_model():
    return _float_model()


def _write_pack(path, model, small, table, *, break_constant: bool = False):
    """The checkpoint of ``model`` in the published layout."""
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        if name in small:
            weights[name] = small[name]
        elif ".mix_down." in name:
            module, part = name.rsplit(".mix_down.", 1)
            rank = TEXT["hc_lowrank"]
            weights[f"{module}.input_mix_weight_down.{part}"] = value[:rank]
            if value.shape[0] > rank:
                weights[f"{module}.block_inject_weight.{part}"] = value[rank:]
        else:
            weights[name] = value
    emb = model.layers[1].ple.ple_embedding
    per = table[0].shape[0] // SHARDS
    for i in range(SHARDS):
        for part, arr in zip(("weight", "scales", "biases"), table):
            weights[f"{NGRAM}shards.{i}.{part}"] = arr[i * per : (i + 1) * per]
    base = NGRAM[: -len("ngram_embedding.")]
    mults = emb._mults + (2 if break_constant else 0)
    weights[base + "layer_multipliers"] = mults
    weights[base + "ngram_heads_vocab_sizes"] = emb._sizes
    weights[base + "ngram_heads_offsets"] = emb._offsets
    os.makedirs(path, exist_ok=True)
    mx.save_safetensors(os.path.join(path, "model.safetensors"), weights)
    config = {
        "model_type": "qwen4_moe",
        "text_config": dict(TEXT),
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)


def _load(path):
    from pathlib import Path

    from mlx_lm.utils import load_model

    model, _ = load_model(Path(path), lazy=False)
    model.eval()
    return model


def _ids(seed: int = 5, n: int = 40):
    rng = np.random.default_rng(seed)
    ids = rng.integers(4, TEXT["vocab_size"], size=(1, n))
    ids[0, 7] = TEXT["eos_token_id"]  # an EOS inside the text resets the n-grams
    if n >= 23:
        ids[0, 20:23] = ids[0, 10:13]  # a repeated trigram reads the same rows
    return ids


def _logits(model, ids, cache=None):
    """Float32 activations: the comparison is then free of bf16 rounding."""
    x = mx.array(ids)
    emb = model.language_model.model.embed_tokens(x).astype(mx.float32)
    out = model(x, cache=cache, input_embeddings=emb)
    mx.eval(out)
    return out


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4")
    model, small, table = _source_model()
    _write_pack(str(root / "pack"), model, small, table)
    return {"dir": str(root / "pack"), "cache": str(root / "cache"), "model": model,
            "small": small, "table": table}


@pytest.fixture()
def loaded(pack, monkeypatch):
    monkeypatch.setenv("MAXMLX_MLX_FTW_DIR", pack["cache"])
    monkeypatch.delenv("MAXMLX_QWEN4_NGRAM", raising=False)
    monkeypatch.delenv("MAXMLX_QWEN4_DIR", raising=False)
    return _load(pack["dir"])


# -- the load path -----------------------------------------------------------------


def test_norm_scales_are_one_plus_w_in_float32(pack, loaded):
    """bf16 has steps of 1/128 at 1: a `1 + w` folded in bf16 loses `w`
    (measured on the real pack: every such scale off by 0.1-0.17% on average)."""
    got = dict(tree_flatten(loaded.parameters()))
    assert pack["small"], "the fixture has no folded norms"
    for name, w in pack["small"].items():
        assert got[name].dtype == mx.float32, name
        exact = 1.0 + np.array(w.astype(mx.float32))
        assert np.array_equal(np.array(got[name]), exact), name
        rounded = np.array((1.0 + w).astype(mx.float32))
        assert not np.array_equal(rounded, exact), "the fixture does not exercise the rounding"


def test_cast_predicate_keeps_the_norm_scales(loaded):
    keep = loaded.cast_predicate
    assert not keep("language_model.model.layers.0.attn_hyper_connection.hc_norm.weight")
    assert not keep("language_model.model.layers.3.self_attn.q_norm.weight")
    assert keep("language_model.model.layers.0.linear_attn.norm.weight")
    assert keep("language_model.model.layers.0.mlp.gate.scales")


def test_mix_down_holds_the_block_inject_rows(pack, loaded):
    rank, hc = TEXT["hc_lowrank"], TEXT["hc_count"]
    src = pack["model"].layers[2].mlp_hyper_connection.mix_down
    got = loaded.layers[2].mlp_hyper_connection.mix_down
    assert got.weight.shape[0] == rank + hc
    for part in ("weight", "scales", "biases"):
        assert mx.array_equal(getattr(got, part), getattr(src, part)), part
    mixer = loaded.language_model.model.hyper_connection_mixer.mix_down
    assert mixer.weight.shape[0] == rank


def test_loaded_pack_reproduces_its_source(pack, loaded):
    store = loaded.layers[1].ple.ple_embedding.store
    assert isinstance(store, qwen4_ngram.MappedNGramTable)
    ids = _ids()
    want = np.array(_logits(pack["model"], ids))
    got = np.array(_logits(loaded, ids))
    assert got.shape == (1, ids.shape[1], TEXT["vocab_size"])
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


def test_host_reader_gives_the_same_logits(pack, loaded, monkeypatch):
    monkeypatch.setenv("MAXMLX_QWEN4_NGRAM", "host")
    host = _load(pack["dir"])
    assert isinstance(host.layers[1].ple.ple_embedding.store, qwen4_ngram.NGramStore)
    ids = _ids(seed=9)
    assert np.array_equal(np.array(_logits(host, ids)), np.array(_logits(loaded, ids)))


def test_cache_and_chunks_agree_with_one_forward(float_model):
    """Prefill in two chunks, then one token at a time: the sparse attention
    decode path, the conv and n-gram states and the delta-net recurrence."""
    model = float_model
    ids = _ids(seed=7)
    whole = np.array(_logits(model, ids))
    cache = model.make_cache()
    parts = [_logits(model, ids[:, :10], cache), _logits(model, ids[:, 10:24], cache)]
    parts += [_logits(model, ids[:, t : t + 1], cache) for t in range(24, ids.shape[1])]
    stepped = np.array(mx.concatenate(parts, axis=1))
    np.testing.assert_allclose(stepped, whole, rtol=0, atol=2e-4)
    assert (stepped.argmax(-1) == whole.argmax(-1)).all()


def test_batch_rows_equal_single_rows(float_model):
    rng = np.random.default_rng(3)
    ids = rng.integers(4, TEXT["vocab_size"], size=(2, 12))
    both = np.array(_logits(float_model, ids))
    for row in range(2):
        one = np.array(_logits(float_model, ids[row : row + 1]))
        np.testing.assert_allclose(both[row : row + 1], one, rtol=0, atol=2e-4)


def test_hash_constants_are_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("MAXMLX_MLX_FTW_DIR", str(tmp_path / "cache"))
    model, small, table = _source_model(seed=1)
    _write_pack(str(tmp_path / "pack"), model, small, table, break_constant=True)
    with pytest.raises(ValueError, match="n-gram hash constants"):
        _load(str(tmp_path / "pack"))


def test_loads_under_the_fast_quantized_loader(pack, loaded, monkeypatch):
    """`mt serve` loads with mlx-optiq's loader, which installs checkpoint
    arrays by parameter path: the merged mix down must not share the path of
    the checkpoint's shorter one (it failed with a shape error before)."""
    fast = pytest.importorskip("optiq.runtime.fast_load")
    monkeypatch.setenv("MAXMLX_MLX_FTW_DIR", pack["cache"])
    with fast.fast_quantized_load():
        model = _load(pack["dir"])
    ids = _ids(seed=11, n=16)
    assert np.array_equal(np.array(_logits(model, ids)), np.array(_logits(loaded, ids)))


# -- the n-gram readers --------------------------------------------------------------


def _rows(store, n=3000, seed=2):
    rng = np.random.default_rng(seed)
    edge = np.array([0, 1, store.rows_per_shard - 1, store.rows_per_shard, store.rows - 1])
    return np.concatenate([edge, rng.integers(0, store.rows, n)])


def test_host_reader_reads_the_checkpoint_rows(pack):
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    w, s, b = pack["table"]
    assert (store.rows, store.words, store.groups) == (w.shape[0], w.shape[1], s.shape[1])
    assert (store.bits, store.group_size, store.shards) == (4, 32, SHARDS)
    rows = _rows(store)
    gw, gs, gb = store.gather(rows)
    assert np.array_equal(gw, np.array(w)[rows])
    assert np.array_equal(gs, np.array(s.view(mx.uint16))[rows])
    assert np.array_equal(gb, np.array(b.view(mx.uint16))[rows])
    want = mx.dequantize(w, s, b, group_size=32, bits=4)[mx.array(rows)]
    assert mx.array_equal(store.dequantize(rows), want)
    with pytest.raises(IndexError):
        store.gather(np.array([store.rows]))


def test_mapped_table_equals_the_host_reader(pack, tmp_path):
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    before = mx.get_active_memory()
    table = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    # MLX holds one page of the mapping, not the table.
    assert table.nbytes > 8 * qwen4_ngram._PAGE
    assert mx.get_active_memory() - before < table.nbytes // 2
    assert table.lazy and table.rows == store.rows
    rows = _rows(store)
    got = table.lookup(mx.array(rows))
    assert got.dtype == mx.bfloat16 and got.shape == (rows.size, HEAD_DIM)
    assert mx.array_equal(got, store.dequantize(rows))
    assert mx.array_equal(table.dequantize(rows), store.dequantize(rows))
    with pytest.raises(IndexError):
        table.dequantize(np.array([store.rows]))


def test_mapped_table_is_reused_and_rebuilt(pack, tmp_path):
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    first = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    stamp = os.stat(first.path).st_mtime_ns
    again = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    assert os.stat(again.path).st_mtime_ns == stamp
    # An older or foreign table is written again.
    manifest = os.path.join(str(tmp_path), "ngram-L1.json")
    meta = json.load(open(manifest))
    meta["source"]["size"] += 1
    json.dump(meta, open(manifest, "w"))
    rebuilt = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    assert json.load(open(manifest))["source"] == qwen4_ngram.MappedNGramTable._stamp(store)
    rows = _rows(store, n=200)
    assert mx.array_equal(rebuilt.dequantize(rows), store.dequantize(rows))


def test_read_advice_names_the_pages_of_the_rows(pack, tmp_path, monkeypatch):
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    table = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    rows = _rows(store, n=300)
    # The real call: a hint, the rows read after it are the file's.
    assert table.advise(rows) > 0 and table._advise
    assert mx.array_equal(table.lookup(mx.array(rows)), store.dequantize(rows))
    named = []
    monkeypatch.setattr(qwen4_ngram, "_read_advice", lambda fd, pages: named.append(pages.tolist()))
    width, page = (table.words + table.groups) * 4, qwen4_ngram._PAGE
    # Every page a row has a byte on, each once, in file order.
    want = sorted({b // page for r in rows.tolist() for b in (r * width, r * width + width - 1)})
    before = table.advised
    assert table.advise(rows) == len(want) and named == [want]
    assert table.advised == before + len(want)
    # A row outside the file names nothing; a failure turns the advice off.
    assert table.advise(np.array([-5, table.nbytes])) == 0 and named[-1] == []

    def fail(fd, pages):
        raise OSError("no advice")

    monkeypatch.setattr(qwen4_ngram, "_read_advice", fail)
    assert table.advise(rows) == 0 and not table._advise
    assert table.advise(rows) == 0
    assert mx.array_equal(table.lookup(mx.array(rows)), store.dequantize(rows))


def test_read_ahead_names_a_short_lookup_one_forward_later(pack, tmp_path, monkeypatch):
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    table = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    named = []
    monkeypatch.setattr(table, "advise", lambda rows: named.append(np.array(rows).reshape(-1).tolist()) or 0)
    # A decode row's rows hash a token the GPU may still compute: kept, not read back.
    first = mx.array(_rows(store, n=11)).reshape(1, 1, -1) + 0
    table.read_ahead(first)
    assert named == []
    second = mx.array(_rows(store, n=27, seed=3)).reshape(1, 2, -1) + 0
    table.read_ahead(second)
    assert named == [first.reshape(-1).tolist()]
    table.advise_watched()
    assert named[1:] == [second.reshape(-1).tolist()]
    table.advise_watched()
    assert len(named) == 2
    # A prefill chunk's rows are named before its gather is scheduled.
    chunk = mx.array(np.arange(qwen4_ngram._SHORT_ROWS + 16) % store.rows) + 0
    table.read_ahead(chunk)
    assert named[2:] == [chunk.tolist()]
    table.advise_watched()
    assert len(named) == 3


def test_read_advice_switch(pack, tmp_path, monkeypatch):
    monkeypatch.setenv("MAXMLX_QWEN4_NGRAM_ADVISE", "0")
    store = qwen4_ngram.NGramStore(pack["dir"], NGRAM, HEAD_DIM)
    table = qwen4_ngram.MappedNGramTable.open(store, str(tmp_path), "ngram-L1")
    rows = _rows(store, n=50)
    assert table.advise(rows) == 0 and table._fd is None
    table.read_ahead(mx.array(rows))
    assert table._watched is None and table.advised == 0


def test_decode_with_read_advice_gives_the_same_logits(pack, loaded):
    from mlx_lm.models.cache import make_prompt_cache

    store = loaded.layers[1].ple.ple_embedding.store
    assert isinstance(store, qwen4_ngram.MappedNGramTable)
    ids = _ids(seed=11, n=30)

    def run():
        cache = make_prompt_cache(loaded)
        out = [np.array(_logits(loaded, ids[:, :24], cache))]
        for t in range(24, ids.shape[1]):
            out.append(np.array(_logits(loaded, ids[:, t : t + 1], cache)))
        return np.concatenate(out, axis=1)

    assert store._advise
    before = store.advised
    with_advice = run()
    # A decode row with a cache dispatches its layers as it is built: it names
    # its own rows at its end. The prompt's rows are named by the next forward.
    assert store.advised > before and store._watched is None
    cache = make_prompt_cache(loaded)
    loaded(mx.array(ids[:, :3]), cache=cache)
    loaded(mx.array(ids[:, 3:4]), cache=cache)
    assert store._watched is None
    loaded(mx.array(np.concatenate([ids[:, :2], ids[:, :2]])))  # a batch, no cache: nothing is dispatched
    assert store._watched is not None
    store._advise = False
    store._watched = None
    try:
        without = run()
    finally:
        store._advise = True
    assert np.array_equal(with_advice, without)


def test_open_ngram_honors_the_host_switch(pack, monkeypatch, tmp_path):
    monkeypatch.setenv("MAXMLX_MLX_FTW_DIR", str(tmp_path))
    monkeypatch.setenv("MAXMLX_QWEN4_NGRAM", "host")
    assert isinstance(qwen4_ngram.open_ngram(pack["dir"], NGRAM, HEAD_DIM), qwen4_ngram.NGramStore)
    assert not os.listdir(str(tmp_path))
    monkeypatch.setenv("MAXMLX_QWEN4_NGRAM", "mapped")
    assert isinstance(qwen4_ngram.open_ngram(pack["dir"], NGRAM, HEAD_DIM), qwen4_ngram.MappedNGramTable)


# -- the hyper-connection decode kernels ---------------------------------------------


class _HCArgs:
    def __init__(self, hc, d, rank):
        self.hc_count, self.hidden_size, self.hc_lowrank, self.rms_norm_eps = hc, d, rank, 1e-6


def _hyper_connection(hc, d, rank, group, combine, seed=3):
    mx.random.seed(seed)
    mod = qwen4_moe.GatedResidual(_HCArgs(hc, d, rank), use_combine=combine)
    nn.quantize(mod, group_size=group, bits=4)
    mod.set_dtype(mx.bfloat16)
    mod.hc_norm.weight = 1.0 + 0.3 * mx.random.normal((hc * d,))  # float32, as loaded
    mod.eval()
    mx.eval(mod.parameters())
    return mod


def _bits(a):
    return np.array(a.view(mx.uint16))


@pytest.mark.parametrize(
    "hc,d,rank,group,combine",
    [
        (4, 2048, 256, 64, True),  # a Qwen4-35B-A3B layer: MLX's qmv both ways
        (4, 2048, 256, 64, False),  # its final mixer: qmv_fast down
        (4, 256, 256, 64, True),
        (4, 512, 256, 32, True),
        (2, 512, 512, 64, True),
    ],
)
def test_hc_kernels_equal_the_stock_ops_bit_for_bit(hc, d, rank, group, combine, monkeypatch):
    monkeypatch.delenv("MAXMLX_QWEN4_HC_KERNEL", raising=False)
    mod = _hyper_connection(hc, d, rank, group, combine)
    fused = qwen4_hc.bind(mod)
    assert fused is not None
    for t in range(12):
        x = (mx.random.normal((1, 1, hc * d)) * (0.2 + 1.5 * t)).astype(mx.bfloat16)
        mod._fused = False  # the stock ops
        want = mod(x)
        mod._fused = None  # bound at this call
        got = mod(x)
        assert mod._fused, "the forward did not take the kernels"
        if combine:
            assert np.array_equal(_bits(got[0]), _bits(want[0])), f"mixed, input {t}"
            assert np.array_equal(_bits(got[1]), _bits(want[1])), f"inject, input {t}"
            assert got[0].shape == (1, 1, d) and got[1].shape == (1, 1, hc)
        else:
            assert np.array_equal(_bits(got), _bits(want)), f"mixed, input {t}"


@pytest.mark.parametrize("hc,d,rank,group,combine", [(4, 2048, 256, 64, True), (4, 2048, 256, 64, False), (2, 512, 512, 64, True)])
def test_hc_kernels_give_a_window_row_the_decode_row(hc, d, rank, group, combine, monkeypatch, request):
    """A window's rows run in the same two launches; each is bit for bit the
    row the kernels (and so the stock ops) give for it alone."""
    monkeypatch.delenv("MAXMLX_QWEN4_HC_KERNEL", raising=False)
    monkeypatch.setenv("MAXMLX_QWEN4_HC_ROWS", str(qwen4_hc.MAX_ROWS))
    qwen4_hc.max_rows.cache_clear()
    request.addfinalizer(qwen4_hc.max_rows.cache_clear)
    mod = _hyper_connection(hc, d, rank, group, combine)
    for rows in (2, 3, 4, qwen4_hc.MAX_ROWS):
        scale = mx.array([0.05, 0.4, 1.0, 3.0, 9.0, 0.7, 20.0, 1.3][:rows])[None, :, None]
        x = (mx.random.normal((1, rows, hc * d)) * scale).astype(mx.bfloat16)
        got = mod(x)
        assert mod._fused, "the window did not take the kernels"
        mod._fused = False  # the stock ops, one row at a time
        want = [mod(x[:, r : r + 1]) for r in range(rows)]
        mod._fused = None
        mixed = got[0] if combine else got
        assert mixed.shape == (1, rows, d)
        for r in range(rows):
            one = want[r][0] if combine else want[r]
            assert np.array_equal(_bits(mixed[:, r : r + 1]), _bits(one)), f"mixed, {rows} rows, row {r}"
            if combine:
                assert np.array_equal(_bits(got[1][:, r : r + 1]), _bits(want[r][1])), f"inject, {rows} rows, row {r}"


@pytest.mark.parametrize(
    "hc,d,rank,group,combine",
    [(4, 2048, 256, 64, True), (4, 2048, 256, 64, False), (4, 256, 256, 64, True), (2, 512, 512, 64, True)],
)
def test_hc_kernels_add_the_write_as_the_stock_ops_do(hc, d, rank, group, combine, monkeypatch, request):
    """`read(streams, write)`: the first kernel adds the block output; the
    streams, the mix and the gains are the stock add's and read's bits (of a
    window: row by row, as the kernels compute a window)."""
    monkeypatch.delenv("MAXMLX_QWEN4_HC_KERNEL", raising=False)
    monkeypatch.setenv("MAXMLX_QWEN4_HC_ROWS", str(qwen4_hc.MAX_ROWS))
    qwen4_hc.max_rows.cache_clear()
    request.addfinalizer(qwen4_hc.max_rows.cache_clear)
    mod = _hyper_connection(hc, d, rank, group, combine)
    for t, rows in enumerate((1, 1, 1, 1, 1, 1, 2, 3, qwen4_hc.MAX_ROWS)):
        scale = (0.01, 0.3, 1.0, 4.0, 40.0, 1.0)[t % 6]
        streams = (mx.random.normal((1, rows, hc * d)) * scale).astype(mx.bfloat16)
        out = (mx.random.normal((1, rows, d)) * scale * (3.0 if t != 5 else 1e-3)).astype(mx.bfloat16)
        gains = mx.random.uniform(0, 2, (1, rows, hc)).astype(mx.bfloat16)
        mod._fused = False  # the stock ops, one row at a time
        want = [
            mod.read(qwen4_moe._inject(streams[:, r : r + 1], out[:, r : r + 1], gains[:, r : r + 1]))
            for r in range(rows)
        ]
        mod._fused = None
        got = mod.read(streams, (out, gains))
        assert mod._fused, "the read did not take the kernels"
        assert got[0].shape == streams.shape and got[1].shape == (1, rows, d)
        for r in range(rows):
            for name, a, b in zip(("streams", "mixed", "inject"), want[r], got):
                if a is None:
                    assert b is None and not combine
                else:
                    assert np.array_equal(_bits(a), _bits(b[:, r : r + 1])), f"{name}, input {t}, row {r} of {rows}"


def test_a_write_the_kernels_do_not_take_is_added_first():
    """Another dtype of the block output: the stock add, then the kernels."""
    mod = _hyper_connection(4, 256, 256, 64, True)
    streams = mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16)
    out = mx.random.normal((1, 1, 256))  # float32
    gains = mx.random.uniform(0, 2, (1, 1, 4)).astype(mx.bfloat16)
    want = mod.read(qwen4_moe._inject(streams, out, gains).astype(mx.bfloat16))
    got = mod.read(streams.astype(mx.float32), (out, gains))
    assert got[0].dtype == mx.float32  # the stock path: float32 streams
    for a, b in zip(want[1:], got[1:]):
        assert a.shape == b.shape


def test_hc_kernels_leave_windows_alone_when_told(monkeypatch):
    monkeypatch.setenv("MAXMLX_QWEN4_HC_ROWS", "1")
    qwen4_hc.max_rows.cache_clear()
    try:
        mod = _hyper_connection(4, 256, 256, 64, True)
        mod(mx.random.normal((1, 3, 4 * 256)).astype(mx.bfloat16))
        assert mod._fused is None
        mod(mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16))
        assert mod._fused
    finally:
        monkeypatch.delenv("MAXMLX_QWEN4_HC_ROWS")
        qwen4_hc.max_rows.cache_clear()


def test_hc_gate_tables_are_the_stock_ops():
    """mx.sigmoid (precompiled) and nn.silu (compiled at run time) round
    metal::exp differently for a few bf16 values, so each has its own table."""
    values = mx.array(np.arange(65536, dtype=np.uint16)).view(mx.bfloat16)
    sigmoid, silu = qwen4_hc._gate_tables()
    assert np.array_equal(_bits(sigmoid), _bits(mx.sigmoid(values)))
    assert np.array_equal(_bits(silu), _bits(nn.silu(values)))


def test_hc_kernels_keep_to_their_shapes(monkeypatch):
    # A partial block of MLX's matmul kernel, bf16 norm scales: the stock ops.
    assert qwen4_hc.bind(_hyper_connection(4, 256, 64, 64, True)) is None
    mod = _hyper_connection(4, 256, 256, 64, True)
    mod.hc_norm.weight = mod.hc_norm.weight.astype(mx.bfloat16)
    assert qwen4_hc.bind(mod) is None
    # More rows than the kernels take, more than one sequence, and the switch.
    monkeypatch.delenv("MAXMLX_QWEN4_HC_ROWS", raising=False)
    qwen4_hc.max_rows.cache_clear()
    mod = _hyper_connection(4, 256, 256, 64, True)
    for shape in ((1, qwen4_hc.DEFAULT_ROWS + 1, 4 * 256), (2, 1, 4 * 256)):
        mixed, inject = mod(mx.random.normal(shape).astype(mx.bfloat16))
        assert mod._fused is None and mixed.shape == (*shape[:2], 256) and inject.shape == (*shape[:2], 4)
    monkeypatch.setenv("MAXMLX_QWEN4_HC_KERNEL", "0")
    mod(mx.random.normal((1, 1, 4 * 256)).astype(mx.bfloat16))
    assert mod._fused is False


# -- the gated delta net's stacked input projection ----------------------------------


def _delta_net(seed=4):
    # Rows in multiples of 8 and 512 inputs: MLX's qmv_fast, as in Qwen4-35B-A3B.
    text = dict(TEXT, hidden_size=512, linear_num_key_heads=2, linear_key_head_dim=64,
                linear_num_value_heads=8, linear_value_head_dim=32)
    args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": text}).text
    mx.random.seed(seed)
    net = qwen4_moe.GatedDeltaNet(args)
    nn.quantize(net, group_size=64, bits=4)
    net.set_dtype(mx.bfloat16)
    net.eval()
    mx.eval(net.parameters())
    return net


def _delta_run(net, xs):
    from mlx_lm.models.cache import ArraysCache

    cache = ArraysCache(2)
    outs = [net(xs[:, :5], None, cache)] + [
        net(xs[:, t : t + 1], None, cache) for t in range(5, xs.shape[1])
    ]
    out = mx.concatenate(outs, axis=1)
    mx.eval(out)
    return out


def test_stacked_delta_projection_equals_the_four_layers(monkeypatch):
    monkeypatch.delenv("MAXMLX_QWEN4_GDN_FUSED", raising=False)
    net = _delta_net()
    xs = mx.random.normal((1, 17, 512)).astype(mx.bfloat16)
    state = mx.random.state[0] if hasattr(mx.random, "state") else None
    net._fused = False  # the four layers
    want = _delta_run(net, xs)
    net._fused = None
    got = _delta_run(net, xs)
    assert net._fused, "the decode rows did not take the stacked projection"
    assert np.array_equal(_bits(got), _bits(want))
    if state is not None:
        # The probe row has its own key: the global random state did not move.
        assert mx.array_equal(mx.random.state[0], state)


def test_stacked_delta_projection_keeps_to_decode_rows(monkeypatch):
    net = _delta_net()
    net(mx.random.normal((1, 4, 512)).astype(mx.bfloat16))
    assert net._fused is None
    net(mx.random.normal((2, 1, 512)).astype(mx.bfloat16))
    assert net._fused is None
    monkeypatch.setenv("MAXMLX_QWEN4_GDN_FUSED", "0")
    net(mx.random.normal((1, 1, 512)).astype(mx.bfloat16))
    assert net._fused is False


# -- the MTP head as the drafter -----------------------------------------------------


def test_streams_output_keeps_the_logits(loaded):
    """The trunk hands out its streams and the head mixes them: the same
    logits bit for bit, for a window and for decode rows (the mix kernels)."""
    text = loaded.language_model
    ids = mx.array(_ids(seed=13, n=12))

    def run():
        cache = loaded.make_cache()
        outs = [loaded(ids[:, :9], cache=cache)]
        outs += [loaded(ids[:, t : t + 1], cache=cache) for t in range(9, 12)]
        out = mx.concatenate(outs, axis=1)
        mx.eval(out)
        return out

    before = run()
    mixed = text.model(ids)
    qwen4_moe.streams_output(text)
    qwen4_moe.streams_output(text)  # a second drafter on the same trunk
    # Derived once, from the head's class: the wide-window projection (qwen4_window.py).
    assert type(text.lm_head).__mro__[1:3] == (qwen4_window.WindowLinear, nn.QuantizedLinear)
    streams = text.model(ids)
    assert streams.shape == (1, 12, TEXT["hc_count"] * TEXT["hidden_size"])
    assert np.array_equal(_bits(text.model.hyper_connection_mixer(streams)), _bits(mixed))
    assert np.array_equal(_bits(text.lm_head(streams)), _bits(text.lm_head(mixed)))
    assert np.array_equal(_bits(run()), _bits(before))


def _float_head(model, seed=41):
    """A head for ``model`` with float32 weights, and its norm `w` values."""
    mx.random.seed(seed)
    head = qwen4_mtp.MtpHead(model.language_model.args)
    small = {
        name: (0.3 * mx.random.normal(value.shape)).astype(mx.bfloat16)
        for name, value in tree_flatten(head.parameters())
        if name.endswith(qwen4_mtp._FOLD_ONE)
    }
    head.load_weights([(k, 1.0 + v.astype(mx.float32)) for k, v in small.items()], strict=False)
    head.eval()
    mx.eval(head.parameters())
    return head, small


def _write_head(model_dir, head, small, *, rename=lambda k: k, config=None):
    """``head`` as a pack ships it: ``mtp/model.safetensors`` with the norm
    scales as `w` and the mix down and block inject as two linears."""
    rank = TEXT["hc_lowrank"]
    weights = {}
    for name, value in tree_flatten(head.parameters()):
        if name in small:
            weights[name] = small[name]
        elif "mix_down." in name:
            module, part = name.rsplit("mix_down.", 1)
            weights[f"{module}input_mix_weight_down.{part}"] = value[:rank]
            if value.shape[0] > rank:
                weights[f"{module}block_inject_weight.{part}"] = value[rank:]
        else:
            weights[name] = value
    os.makedirs(os.path.join(model_dir, "mtp"), exist_ok=True)
    path = os.path.join(model_dir, "mtp", "model.safetensors")
    mx.save_safetensors(path, {rename(k): v for k, v in weights.items()})
    if config is not None:
        with open(os.path.join(model_dir, "mtp", "config.json"), "w") as f:
            json.dump(config, f)
    return path


def test_mtp_head_loads_the_pack_layout(tmp_path):
    model = _float_model(seed=22)
    head, small = _float_head(model)
    config = {"model_type": "qwen4_exp_mtp", "block_size": 2, "text_config": dict(TEXT)}
    path = _write_head(str(tmp_path), head, small, config=config)
    assert qwen4_mtp.find_head(str(tmp_path)) == path

    drafter = qwen4_moe.load_mtp_drafter(model, str(tmp_path), 2)
    assert isinstance(drafter, qwen4_mtp.Qwen4MtpDrafter) and drafter.k == 2
    assert model.language_model.model.streams_out
    want = dict(tree_flatten(head.parameters()))
    got = dict(tree_flatten(drafter.head.parameters()))
    assert set(got) == set(want)
    for name, value in want.items():
        assert got[name].dtype == value.dtype and mx.array_equal(got[name], value), name
    for name, w in small.items():
        # `1 + w` in float32, which bf16 cannot hold.
        assert got[name].dtype == mx.float32
        assert not np.array_equal(np.array((1.0 + w).astype(mx.float32)), np.array(got[name]))
    mix = drafter.head.layers[0].mlp_hyper_connection.mix_down.weight
    assert mix.shape[0] == TEXT["hc_lowrank"] + TEXT["hc_count"]


def test_mtp_head_refuses_what_it_cannot_read(tmp_path):
    model = _float_model(seed=22)
    head, small = _float_head(model)
    # MTPLX names: its norm scales are in another convention.
    _write_head(str(tmp_path / "a"), head, small, rename=lambda k: "mtp." + k)
    with pytest.raises(ValueError, match="MTPLX layout"):
        qwen4_mtp.load(model, str(tmp_path / "a"), 2)
    # A quantized head.
    _write_head(str(tmp_path / "b"), head, small,
                rename=lambda k: k.replace("fc_hidden.weight", "fc_hidden.scales"))
    with pytest.raises(ValueError, match="quantized MTP head"):
        qwen4_mtp.load(model, str(tmp_path / "b"), 2)
    # A head of another model.
    other = {"text_config": dict(TEXT, hc_count=2)}
    _write_head(str(tmp_path / "c"), head, small, config=other)
    with pytest.raises(ValueError, match="another model"):
        qwen4_mtp.load(model, str(tmp_path / "c"), 2)
    assert not model.language_model.model.streams_out
    with pytest.raises(ValueError, match="ships no MTP head"):
        qwen4_mtp.load(model, str(tmp_path / "none"), 2)


def _plain_decode(model, prompt, n):
    cache = model.make_cache()
    logits = model(mx.array(prompt)[None], cache=cache)
    out = [int(mx.argmax(logits[0, -1]).item())]
    while len(out) < n:
        logits = model(mx.array([[out[-1]]]), cache=cache)
        out.append(int(mx.argmax(logits[0, -1]).item()))
    return out


def _speculative_decode(model, drafter, prompt, n, drafts_for):
    """The rounds of the worker's speculative loop for a greedy request (its
    snapshot and rollback path): ``drafts_for(position, own_drafts, round)``
    gives the round's drafts for the new tokens from ``position`` on."""
    from maxmlx.mlx_backend.worker import MlxScheduler

    text = model.language_model
    cache = model.make_cache()
    drafter.start(prompt)
    hidden = text.model(mx.array(prompt[:-1])[None], cache=cache)
    mx.eval(hidden)
    drafter.extend_history(hidden, prompt[1:])
    pending, out, accepts = [int(prompt[-1])], [], []
    max_window = drafter.k + 1
    rounds = 0
    while len(out) < n:
        room = max_window - len(pending)
        own = drafter.draft() if room > 0 else []
        # As in the worker: no drafts of any source before the head has a
        # state (the first round), nor in a round that only carries.
        drafts = drafts_for(len(out), own, rounds)[:room] if own else []
        rounds += bool(own)
        window = pending + drafts
        off = len(pending) - 1
        snaps = [MlxScheduler._cache_snapshot(c) for c in cache]
        hidden = text.model(mx.array(window)[None], cache=cache)
        outs = mx.argmax(text.lm_head(hidden)[0], axis=-1).tolist()
        accepted = 0
        while accepted < len(drafts) and drafts[accepted] == outs[off + accepted]:
            accepted += 1
        committed = outs[off : off + accepted + 1]
        drafter.absorb(committed, hidden[:, off : off + len(committed), :])
        if accepted < len(drafts):
            for c, snap in zip(cache, snaps, strict=True):
                MlxScheduler._cache_rollback(c, snap, len(window))
            pending = pending + drafts[:accepted] + committed[-1:]
            drafter.commit(accepted, committed[-1:])
        else:
            pending = committed[-1:]
            drafter.commit(accepted, (drafts[-1:] + committed[-1:]) if drafts else committed[-1:])
        drafter.set_hidden(hidden[:, off + accepted : off + accepted + 1, :])
        out += committed
        if drafts:
            accepts.append((len(drafts), accepted))
    return out, accepts


@pytest.fixture(scope="module")
def drafted(tmp_path_factory):
    """A float trunk, its plain greedy text, and a drafter from a head file."""
    root = str(tmp_path_factory.mktemp("qwen4-mtp"))
    model = _float_model(seed=23)
    prompt = [int(t) for t in _ids(seed=17, n=14)[0]]
    truth = _plain_decode(model, prompt, 40)
    head, small = _float_head(model)
    _write_head(root, head, small)
    drafter = qwen4_mtp.load(model, root, 2)
    return model, drafter, prompt, truth


def test_speculative_rounds_with_the_head_equal_plain_decode(drafted):
    """The head's own drafts (a random head: nearly all are rejected, so every
    round rolls the trunk's caches back)."""
    model, drafter, prompt, truth = drafted
    out, accepts = _speculative_decode(model, drafter, prompt, 24, lambda pos, own, i: own)
    assert out[:24] == truth[:24]
    assert len(accepts) >= 8


def test_speculative_rounds_with_good_drafts_equal_plain_decode(drafted):
    """Drafts that are right, right then wrong, and wrong: accepted prefixes of
    every length, with the head absorbing each round."""
    model, drafter, prompt, truth = drafted
    vocab = TEXT["vocab_size"]

    def drafts_for(pos, own, i):
        good = truth[pos : pos + 2]
        kind = i % 3
        if kind == 1:
            good = good[:1] + [(t + 1) % vocab for t in good[1:]]
        elif kind == 2:
            good = [(t + 1) % vocab for t in good]
        return good

    out, accepts = _speculative_decode(model, drafter, prompt, 36, drafts_for)
    assert out[:36] == truth[:36]
    assert {a for _, a in accepts} == {0, 1, 2}

    # The head's history is the committed stream: a drafter that reads the
    # whole stream in one piece is in the same state.
    seq = prompt + out
    text = model.language_model
    streams = text.model(mx.array(seq)[None])
    last = len(seq) - 1
    fresh = qwen4_mtp.Qwen4MtpDrafter(drafter.head, text, 2)
    fresh.start(seq)
    fresh.extend_history(streams[:, : last - 1], seq[1:last])
    fresh.set_hidden(streams[:, last - 1 : last])
    drafter._trim_to(drafter._hist_len)
    assert int(drafter.cache[0][0].offset) == int(fresh.cache[0][0].offset) == last - 1
    token = mx.array([[seq[-1]]])
    got, got_streams = drafter._step(drafter._hidden, token)
    want, want_streams = fresh._step(fresh._hidden, token)
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=0, atol=5e-4)
    np.testing.assert_allclose(np.array(got_streams), np.array(want_streams), rtol=0, atol=5e-4)
    # A chain trims back to the history, and continues on the head's streams.
    assert len(drafter.draft()) == 2 and int(drafter.cache[0][0].offset) == last + 1
    drafter._trim_to(drafter._hist_len)
    assert int(drafter.cache[0][0].offset) == last - 1
    lazy = drafter.draft_lazy(2, None)
    assert lazy.n == 2 and lazy.tokens.tolist() == drafter.draft()


def test_mtp_head_matches_mlx_vlm():
    """mlx-vlm's Qwen4 MTP head on the same weights: the fused input, the
    block with its cache, and the head's mixer."""
    pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    ref_mod = pytest.importorskip("mlx_vlm.speculative.drafters.qwen4_exp_mtp")
    from mlx.utils import tree_map

    text = dict(TEXT, model_type="qwen4_exp", make_ngram_vocab_size_divisible_by=4,
                split_ngram_parts=SHARDS, seed=1234)
    text["rope_parameters"] = dict(text["rope_parameters"], type="default")
    mx.random.seed(12)
    ref = ref_mod.Model(ref_mod.ModelConfig(text_config=ref_mod.TextConfig(**text)))
    ref.update(tree_map(
        lambda p: p + 0.2 * mx.random.normal(p.shape) if p.ndim == 1 else p, ref.parameters()
    ))
    ref.eval()
    mx.eval(ref.parameters())

    args = qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": dict(TEXT)}).text
    ours = qwen4_mtp.MtpHead(args)
    ours.load_weights(
        list(qwen4_mtp.sanitize(dict(tree_flatten(ref.parameters()))).items()), strict=True
    )
    ours.eval()

    d, hc, n = TEXT["hidden_size"], TEXT["hc_count"], 15
    emb = mx.random.normal((1, n, d))
    streams = mx.random.normal((1, n, hc * d))
    tokens = mx.zeros((1, n), dtype=mx.int32)
    np.testing.assert_allclose(
        np.array(ours.fuse(emb, streams)), np.array(ref.fuse_inputs(emb, streams)),
        rtol=0, atol=1e-5,
    )
    ref_cache, our_cache = ref.make_cache(), qwen4_mtp.Qwen4MtpDrafter.make_cache(None)[0]
    ref._next_position = 0
    for a, b in ((0, 12), (12, 13), (13, 14), (14, 15)):
        want_mixed, want = ref._forward_hidden(
            emb[:, a:b], streams[:, a:b], tokens[:, a:b], ref_cache
        )
        ref._next_position += b - a
        got = ours(emb[:, a:b], streams[:, a:b], our_cache)
        np.testing.assert_allclose(np.array(got), np.array(want), rtol=0, atol=2e-4)
        np.testing.assert_allclose(
            np.array(ours.hyper_connection_mixer(got)), np.array(want_mixed), rtol=0, atol=2e-4
        )


# -- an independent implementation -------------------------------------------------


def test_matches_mlx_vlm(monkeypatch):
    """mlx-vlm's qwen4_exp on the same float weights (measured 2026-12-05 on
    the real pack too: every hidden state of all 40 layers within 1.3e-6)."""
    config = pytest.importorskip("mlx_vlm.models.qwen4_exp.config")
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    from mlx.utils import tree_map

    text = dict(TEXT, model_type="qwen4_exp", make_ngram_vocab_size_divisible_by=4,
                split_ngram_parts=SHARDS, seed=1234)
    text["rope_parameters"] = dict(text["rope_parameters"], type="default")
    mx.random.seed(11)
    tc = config.TextConfig(**text)
    ref = language.LanguageModel(
        tc,
        config.ModelConfig(text_config=tc, vision_config=config.VisionConfig(),
                           model_type="qwen4_exp", vocab_size=text["vocab_size"],
                           eos_token_id=text["eos_token_id"]),
    )

    def jitter(p):
        if mx.issubdtype(p.dtype, mx.floating) and p.ndim == 1:
            return p + mx.random.normal(p.shape) * 0.2
        return p

    ref.update(tree_map(jitter, ref.parameters()))
    ref.eval()
    mx.eval(ref.parameters())
    weights = {"language_model." + k: v for k, v in tree_flatten(ref.parameters())}

    ours = qwen4_moe.Model(
        qwen4_moe.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": dict(TEXT)})
    )
    ours.load_weights(list(ours.sanitize(dict(weights)).items()), strict=True)
    ours.eval()

    class FloatStore:
        lazy = False

        def __init__(self, shards):
            self.table = mx.concatenate([s.weight for s in shards], axis=0)
            self.rows = int(self.table.shape[0])

        def dequantize(self, rows):
            return self.table[mx.array(np.asarray(rows).reshape(-1).astype(np.int32))]

    emb = ours.layers[1].ple.ple_embedding
    emb._store = FloatStore(ref.model.layers[1].ple.ple_embedding.ngram_embedding.shards)

    ids = _ids()
    x = mx.array(ids)
    want = np.array(ref(x).logits.astype(mx.float32))
    got = np.array(ours(x).astype(mx.float32))
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-4)

    cache_r, cache_o = ref.make_cache(), ours.make_cache()
    for a, b in ((0, 10), (10, 24)) + tuple((t, t + 1) for t in range(24, ids.shape[1])):
        want = np.array(ref(x[:, a:b], cache=cache_r).logits.astype(mx.float32))
        got = np.array(ours(x[:, a:b], cache=cache_o).astype(mx.float32))
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-4)


def test_a_wide_window_goes_through_the_moe_kernels_in_parts(monkeypatch):
    """The fused whole-block kernels serve windows of 2 or 3 rows. A wider
    window is cut into parts for them: the block has no term across rows."""
    from maxmlx.mlx_backend import whole_moe

    assert qwen4_moe._moe_parts(4, 3) == (2, 2)
    assert qwen4_moe._moe_parts(5, 3) == (3, 2)
    assert qwen4_moe._moe_parts(7, 3) == (3, 2, 2)
    assert qwen4_moe._moe_parts(3, 2) == (2, 1)

    model = _float_model()
    block = model.layers[0].mlp
    x = (mx.random.normal((1, 5, TEXT["hidden_size"])) * 0.5).astype(mx.bfloat16)
    stock = type(block).__call__
    want = block(x)
    calls = []

    def kernel(part):
        calls.append(part.shape[1])
        return stock(block, part)

    # No kernels bound: the block's own call takes the whole window.
    assert np.array_equal(np.array(qwen4_moe._moe_rows(block, x).astype(mx.float32)), np.array(want.astype(mx.float32)))
    # As decode_fusion routes a block: the kernels for the rows they are bound for.
    monkeypatch.setitem(whole_moe._ROUTES, id(block), {2: kernel, 3: kernel})
    monkeypatch.setattr(type(block), "__call__", lambda self, part: kernel(part) if part.shape[1] in (2, 3) else stock(self, part))
    got = qwen4_moe._moe_rows(block, x)
    assert calls == [3, 2]
    assert np.allclose(np.array(got.astype(mx.float32)), np.array(want.astype(mx.float32)), atol=1e-5)
    # A window the kernels take whole is one call; the switch keeps a wide one whole.
    del calls[:]
    qwen4_moe._moe_rows(block, x[:, :3])
    assert calls == [3]
    monkeypatch.setattr(qwen4_moe, "_MOE_PART", 0)
    del calls[:]
    qwen4_moe._moe_rows(block, x)
    assert calls == []


# -- a paced prefill evaluates its attention in blocks -------------------------------


def _attention(seed: int = 3):
    mx.random.seed(seed)
    layer = qwen4_moe.Attention(qwen4_moe.TextArgs.from_dict(dict(TEXT)))
    _jitter(layer)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _settles(monkeypatch):
    """Count the evaluations a paced prefill makes."""
    calls = []
    settle = qwen4_moe._settle

    def counted(*arrays):
        calls.append(len(arrays))
        settle(*arrays)

    monkeypatch.setattr(qwen4_moe, "_settle", counted)
    return calls


def _chunks(layer, xs, monkeypatch, *, pace: int):
    """The layer's rows over the chunks `xs`, with one cache, as the model calls it."""
    from mlx_lm.models.cache import CacheList, KVCache

    monkeypatch.setenv("MAXMLX_MLX_PREFILL_PACE", str(pace))
    cache = CacheList(KVCache(), KVCache())
    outs = []
    for x in xs:
        outs.append(layer(x, "causal" if x.shape[1] > 1 else None, cache))
        mx.eval(outs[-1])
    return np.array(mx.concatenate(outs, axis=1))


def _hidden(*lengths, seed: int = 11):
    mx.random.seed(seed)
    return [mx.random.normal((1, n, TEXT["hidden_size"])) for n in lengths]


def test_masked_block_follows_the_cache_length():
    assert qwen4_moe._masked_block(8192) == 256
    assert qwen4_moe._masked_block(32768) == 256
    assert qwen4_moe._masked_block(65536) == 128
    assert qwen4_moe._masked_block(1 << 20) == 32


def test_masked_prefill_in_query_blocks_equals_the_whole_chunk(monkeypatch):
    """24 rows fill the cache past the indexer's budget; a chunk of 80 rows is
    then scored in blocks of 32 queries, each evaluated, with the same bits."""
    layer = _attention()
    xs = _hidden(24, 80)
    monkeypatch.setattr(qwen4_moe, "_MASKED_QUERY_BLOCK", 32)
    calls = _settles(monkeypatch)
    whole = _chunks(layer, xs, monkeypatch, pace=0)
    assert calls == []
    blocks = _chunks(layer, xs, monkeypatch, pace=4)
    assert calls == [1, 1, 1]
    assert np.array_equal(blocks, whole)


def test_gather_prefill_settles_each_query_block(monkeypatch):
    layer = _attention()
    layer.sparse_prefill_min_context = 0
    xs = _hidden(24, 80)
    monkeypatch.setattr(qwen4_moe, "_QUERY_BLOCK", 32)
    calls = _settles(monkeypatch)
    chained = _chunks(layer, xs, monkeypatch, pace=0)
    assert calls == []
    settled = _chunks(layer, xs, monkeypatch, pace=4)
    assert calls == [1, 1, 1]
    assert np.array_equal(settled, chained)
    # The gather path reads the same keys as the masked path.
    layer.sparse_prefill_min_context = 1 << 30
    np.testing.assert_allclose(settled, _chunks(layer, xs, monkeypatch, pace=0), rtol=0, atol=1e-5)


def test_indexer_settles_its_key_block_steps(monkeypatch):
    """104 keys are 26 blocks: steps of 8 key blocks settle the running top k
    three times, and pick the keys the chained steps pick."""
    from mlx_lm.models.cache import KVCache

    layer = _attention()
    xs = _hidden(24, 80)
    monkeypatch.setattr(qwen4_moe, "_TOPK_KEY_BLOCK", 8)
    calls = _settles(monkeypatch)
    picked = {}
    for pace in (0, 4):
        monkeypatch.setenv("MAXMLX_MLX_PREFILL_PACE", str(pace))
        cache = KVCache()
        layer.indexer(xs[0], cache)
        tok, valid = layer.indexer(xs[1], cache)
        mx.eval(tok, valid)
        picked[pace] = (np.array(tok), np.array(valid))
        assert calls == ([] if pace == 0 else [2, 2, 2])
    assert np.array_equal(picked[0][0], picked[4][0])
    assert np.array_equal(picked[0][1], picked[4][1])


def test_decode_rows_and_windows_do_not_settle(monkeypatch):
    layer = _attention()
    monkeypatch.setattr(qwen4_moe, "_MASKED_QUERY_BLOCK", 4)
    monkeypatch.setattr(qwen4_moe, "_QUERY_BLOCK", 4)
    monkeypatch.setattr(qwen4_moe, "_TOPK_KEY_BLOCK", 4)
    calls = _settles(monkeypatch)
    _chunks(layer, _hidden(24, 1, 8, 31), monkeypatch, pace=4)
    assert calls == []


def test_paced_prefill_gives_the_logits_of_an_unpaced_one(float_model, monkeypatch):
    """The whole model, a prompt in chunks of 24 and 96 tokens: the blocks of
    the attention and the layer loop's own evaluations change no bit."""
    monkeypatch.setattr(qwen4_moe, "_MASKED_QUERY_BLOCK", 32)
    monkeypatch.setattr(qwen4_moe, "_TOPK_KEY_BLOCK", 8)
    ids = _ids(seed=13, n=120)
    calls = _settles(monkeypatch)
    out = {}
    for pace in (0, 4):
        monkeypatch.setenv("MAXMLX_MLX_PREFILL_PACE", str(pace))
        cache = float_model.make_cache()
        parts = [_logits(float_model, ids[:, :24], cache), _logits(float_model, ids[:, 24:], cache)]
        out[pace] = np.array(mx.concatenate(parts, axis=1))
        assert bool(calls) == bool(pace)
    assert np.array_equal(out[0], out[4])


# -- the indexer's cache --------------------------------------------------------------


def _picked(selection):
    """The key positions each query reads, sorted; -1 where it reads none."""
    tok, valid = (np.array(v) for v in selection)
    return np.sort(np.where(valid, tok, -1), axis=-1)


def _block_cache():
    return qwen4_moe.QSAIndexerCache(TEXT["indexer_compress_ratio"])


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_block_key_cache_picks_what_the_token_rows_pick(dtype):
    """One sequence in chunks, single rows and windows that lose part of their
    rows again: the block keys and the picked keys equal those of a `KVCache`
    in token rows, bit for bit."""
    from mlx_lm.models.cache import KVCache

    layer = _attention()
    layer.set_dtype(dtype)
    ix, r = layer.indexer, TEXT["indexer_compress_ratio"]
    mx.random.seed(5)
    rows, blocks = KVCache(), _block_cache()
    steps = [24, 80, 1, 1, 1, 1, 1, 7, -5, 3, -2, 1, 6, -6, 9, 1, 130, -60, 2]
    for n in steps:
        if n < 0:
            assert rows.trim(-n) == blocks.trim(-n) == -n
            continue
        x = mx.random.normal((1, n, TEXT["hidden_size"])).astype(dtype)
        want, got = ix(x, rows), ix(x, blocks)
        assert blocks.size() == rows.offset and blocks.offset == rows.offset
        nb = rows.offset // r
        assert mx.array_equal(blocks.block_keys(nb, x), rows.values[:, 0, r - 1 : nb * r : r])
        assert (want is None) == (got is None)
        if want is not None:
            assert mx.array_equal(want[0], got[0]) and mx.array_equal(want[1], got[1])
    # 48 block keys and the newest 64 raw keys, against 195 raw keys and 195 block keys.
    state = blocks.state
    assert [tuple(a.shape[1:]) for a in state] == [(195 // r, 32), (64, 32)]


def test_block_key_cache_refuses_a_trim_past_its_raw_keys():
    """A trim leaves a block unfinished. Its raw keys are in the tail for a trim
    of up to 2 * keep - 3 rows; a longer trim has to raise."""
    ix = _attention().indexer
    cache = qwen4_moe.QSAIndexerCache(4, keep=8)
    ix(mx.random.normal((1, 42, TEXT["hidden_size"])), cache)
    assert cache.trim(13) == 13 and cache.size() == 29  # 16 raw keys: 29 % 4 = 1 <= 16 - 13
    ix(mx.random.normal((1, 3, TEXT["hidden_size"])), cache)
    with pytest.raises(ValueError, match="needs older ones"):
        cache.trim(5)  # 6 raw keys are left: 27 % 4 = 3 > 6 - 5
    assert cache.size() == 32
    assert cache.trim(4) == 4  # to a block boundary: no raw key is needed


def test_block_key_cache_state():
    """The state is the block keys and the newest `keep` raw keys, whatever
    path led to it; with its meta state it gives the cache back, also through
    `CacheList.from_state` (mlx-lm finds the class by name)."""
    from mlx_lm.models.cache import CacheList, KVCache

    ix = _attention().indexer
    xs = _hidden(150, 9, 4, seed=2)
    straight, trimmed = _block_cache(), _block_cache()
    for x in xs[:2]:
        ix(x, straight)
        ix(x, trimmed)
    ix(xs[2], trimmed)
    trimmed.trim(4)
    assert trimmed.meta_state == straight.meta_state == ("159", "4", "64", "", "64")
    for a, b in zip(straight.state, trimmed.state):
        assert mx.array_equal(a, b)
    assert [tuple(a.shape) for a in straight.state] == [(1, 39, 32), (1, 64, 32)]

    entry = CacheList(KVCache(), straight)
    entry[0].state = (mx.zeros((1, 2, 159, 4)), mx.zeros((1, 2, 159, 4)))
    again = CacheList.from_state(entry.state, entry.meta_state)
    assert isinstance(again[1], qwen4_moe.QSAIndexerCache) and again[1].size() == 159
    more = _hidden(1, 3, 1, seed=3)
    for x in more:
        want, got = ix(x, straight), ix(x, again[1])
        assert mx.array_equal(want[0], got[0]) and mx.array_equal(want[1], got[1])
    # A state alone does not say where the sequence ends.
    bare = _block_cache()
    bare.state = straight.state
    with pytest.raises(ValueError, match="meta state"):
        ix(more[0], bare)


def test_a_batch_cache_gives_its_positions_before_the_update():
    """`BatchKVCache` adds the new rows to its offset array in place. The
    indexer reads the positions of its queries before it updates the cache: one
    sequence picks the same keys in a batch cache as in a `KVCache`."""
    from mlx_lm.models.cache import KVCache

    ix = _attention().indexer
    xs = _hidden(24, 40, 1, 1, 1, 1, 1, seed=4)
    one, batch = KVCache(), KVCache.merge([KVCache()])
    for x in xs:
        want, got = ix(x, one), ix(x, batch)
        if want is not None:
            assert np.array_equal(_picked(want), _picked(got))


def test_block_key_cache_in_a_batch():
    """The calls of mlx-lm's batch generator (merge, a right-padded prompt,
    decode rows, a request that joins, one that leaves, extract): every real
    query picks the keys it picks with `BatchKVCache` token rows."""
    from mlx_lm.models.cache import KVCache

    ix = _attention().indexer
    H = TEXT["hidden_size"]
    mx.random.seed(9)

    def step(n, a, b, real):
        x = mx.random.normal((len(real), n, H))
        want, got = ix(x, a), ix(x, b)
        assert a.size() == b.size() and (want is None) == (got is None)
        if want is not None:
            want, got = _picked(want), _picked(got)
            for row, queries in enumerate(real):
                assert np.array_equal(want[row, :queries], got[row, :queries])

    def both(call, *args, **kwargs):
        for cache in (a, b):
            getattr(cache, call)(*args, **kwargs)
        assert a.left_padding.tolist() == b.left_padding.tolist()
        assert a.offset.tolist() == b.offset.tolist()

    a = KVCache.merge([KVCache(), KVCache()])
    b = qwen4_moe.QSAIndexerCache.merge([_block_cache(), _block_cache()])
    assert b.empty() and b.left_padding.tolist() == [0, 0]
    # A prompt of 30 and 21 tokens in chunks of 16 and 14 columns.
    both("prepare", lengths=[30, 21], right_padding=[0, 9])
    step(16, a, b, [16, 16])
    step(14, a, b, [14, 5])
    both("finalize")
    assert b.left_padding.tolist() == [0, 9]
    for _ in range(6):
        step(1, a, b, [1, 1])
    # A request with 40 tokens of history joins.
    history = (KVCache(), _block_cache())
    x = mx.random.normal((1, 40, H))
    for cache in history:
        ix(x, cache)
    a.extend(KVCache.merge([history[0]]))
    b.extend(qwen4_moe.QSAIndexerCache.merge([history[1]]))
    assert a.left_padding.tolist() == b.left_padding.tolist() == [4, 13, 0]
    for _ in range(5):
        step(1, a, b, [1, 1, 1])
    both("prepare", lengths=[9, 4, 7], right_padding=[0, 5, 2])
    step(9, a, b, [9, 4, 7])
    both("finalize")
    for _ in range(5):
        step(1, a, b, [1, 1, 1])
    # The first request leaves: the others lose the padding they share.
    both("filter", [1, 2])
    assert b.left_padding.tolist() == [16, 0] and b.size() == 57
    for _ in range(6):
        step(1, a, b, [1, 1])
    # The second request goes on alone, with a window that is cut back.
    a, b = a.extract(0), b.extract(0)
    assert b.size() == a.offset == 47 and b.left_padding is None
    for n in (1, 5, 1):
        step(n, a, b, [n])
    assert a.trim(3) == b.trim(3) == 3
    for n in (1, 1, 1, 1):
        step(n, a, b, [n])


def _cache_kinds(model, monkeypatch):
    """A cache with token-row indexer caches and one with block keys."""
    monkeypatch.setenv("MAXMLX_QWEN4_INDEXER_CACHE", "tokens")
    rows = model.make_cache()
    monkeypatch.delenv("MAXMLX_QWEN4_INDEXER_CACHE")
    blocks = model.make_cache()
    kinds = [{type(c[1]).__name__ for c in cache if hasattr(c, "caches")} for cache in (rows, blocks)]
    assert kinds == [{"KVCache"}, {"QSAIndexerCache"}]
    return rows, blocks


def test_block_key_caches_keep_the_logits(float_model, monkeypatch):
    """The whole model, a prompt in two chunks, single rows and a verify window
    that is rolled back: the logits with block-key indexer caches equal those
    with token rows bit for bit, and the indexer caches are an eighth."""
    ids = _ids(seed=17, n=140)
    out = []
    for cache in _cache_kinds(float_model, monkeypatch):
        parts = [_logits(float_model, ids[:, :24], cache), _logits(float_model, ids[:, 24:110], cache)]
        parts += [_logits(float_model, ids[:, t : t + 1], cache) for t in range(110, 116)]
        # A window of 5 rows, rolled back as the worker does it; then other rows.
        kept = [None if c.is_trimmable() else (list(c.state), c.meta_state) for c in cache]
        parts.append(_logits(float_model, ids[:, 116:121], cache))
        for c, snap in zip(cache, kept):
            if snap is None:
                c.trim(5)
            else:
                c.state, c.meta_state = list(snap[0]), snap[1]
        parts += [_logits(float_model, ids[:, 121:124], cache), _logits(float_model, ids[:, 124:125], cache)]
        out.append((np.array(mx.concatenate(parts, axis=1)), cache))
    (want, rows), (got, blocks) = out
    assert np.array_equal(want, got)
    r, d = TEXT["indexer_compress_ratio"], TEXT["indexer_head_dim"]
    for a, b in zip(rows, blocks):
        if hasattr(a, "caches"):
            assert a[0].offset == b[1].size() == 120
            assert sum(v.nbytes for v in a[1].state) == 2 * 120 * d * 4
            assert sum(v.nbytes for v in b[1].state) == (120 // r + 64) * d * 4


def test_prefix_store_gives_block_key_caches_back(float_model):
    """A snapshot of the caches in the prefix store, restored into new caches:
    the next rows give the logits of the cache the snapshot was taken from."""
    from maxmlx.mlx_backend.prefix_cache import PrefixStore

    ids = _ids(seed=19, n=110)
    tokens = ids[0].tolist()
    cache = float_model.make_cache()
    _logits(float_model, ids[:, :96], cache)
    store = PrefixStore(1 << 30)
    store.insert(tokens[:96], cache)
    want = [np.array(_logits(float_model, ids[:, t : t + 1], cache)) for t in range(96, 110)]
    entry, usable = store.lookup(tokens)
    assert usable == 96
    restored = store.restore(float_model, entry, usable)
    assert isinstance(restored[float_model.language_model.model.first_attention][1], qwen4_moe.QSAIndexerCache)
    got = [np.array(_logits(float_model, ids[:, t : t + 1], restored)) for t in range(96, 110)]
    assert all(np.array_equal(a, b) for a, b in zip(want, got))


def test_batch_generator_with_block_key_caches(float_model, monkeypatch):
    """mlx-lm's batch generator (the server's engine without a drafter) on three
    prompts of unequal lengths: block-key indexer caches give the tokens that
    token rows give."""
    from mlx_lm.generate import BatchGenerator

    rng = np.random.default_rng(21)
    prompts = [rng.integers(4, TEXT["vocab_size"], size=n).tolist() for n in (70, 41, 23)]
    out = {}
    for kind in ("tokens", "blocks"):
        monkeypatch.setenv("MAXMLX_QWEN4_INDEXER_CACHE", kind)
        gen = BatchGenerator(float_model, completion_batch_size=4, prefill_batch_size=4, prefill_step_size=32)
        uids = gen.insert(prompts, [12, 20, 30])
        tokens, classes = {u: [] for u in uids}, set()
        while responses := gen.next_generated():
            classes |= {type(c[1]).__name__ for c in gen._generation_batch.prompt_cache if hasattr(c, "caches")}
            for r in responses:
                if r.finish_reason != "stop":
                    tokens[r.uid].append(int(r.token))
        gen.close()
        out[kind] = [tokens[u] for u in uids]
        assert classes == {"BatchKVCache" if kind == "tokens" else "QSAIndexerCache"}
    assert out["tokens"] == out["blocks"]
    assert [len(t) for t in out["blocks"]] == [12, 20, 30]
