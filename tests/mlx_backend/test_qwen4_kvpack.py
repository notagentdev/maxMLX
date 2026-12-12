"""The lossless coder for bf16 attention keys and values (archs/qwen4_kvpack.py)."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from maxmlx.mlx_backend.archs import qwen4_kvpack as kv  # noqa: E402


def _values(heads=2, tokens=37, dims=24, seed=0, scale=None):
    """bf16 values like a cache tensor's: a scale a column, as their bits."""
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.02, 8.0, size=(heads, 1, dims)) if scale is None else scale
    x = (rng.standard_normal((heads, tokens, dims)) * scale).astype(np.float32)
    return np.array(mx.array(x).astype(mx.bfloat16).view(mx.uint16)), scale


def _huffman_cost(weights) -> int:
    import heapq

    heap = [int(w) for w in weights]
    heapq.heapify(heap)
    cost = 0
    while len(heap) > 1:
        merged = heapq.heappop(heap) + heapq.heappop(heap)
        cost += merged
        heapq.heappush(heap, merged)
    return cost


def test_code_lengths_are_a_prefix_code_within_the_limit():
    rng = np.random.default_rng(1)
    weights = np.stack([
        np.ones(512, dtype=np.int64), rng.integers(1, 10, 512), 2 ** rng.integers(0, 40, 512), np.arange(1, 513) ** 6,
    ])
    lengths = kv._code_lengths(weights)
    assert lengths.min() >= 1 and lengths.max() <= kv.LIMIT
    for row in lengths:
        assert sum(2.0 ** -int(n) for n in row) == 1.0  # complete: every bit pattern is a code
    codes, order, ends, firsts, lut = kv._canonical(lengths)
    assert (np.sort(order, axis=1) == np.arange(512)).all() and (ends[:, kv.LIMIT] == 1 << kv.LIMIT).all()
    # Without the limit the lengths are Huffman's (the cost is the sum of all merged
    # weights); with it (a lightest symbol at 2 ** -20 of the weight) they cost a little
    # more. All columns are worked at once: a column alone gets the same lengths.
    for top, slack in ((2000, 0.0), (1 << 20, 1e-4)):
        weights = rng.integers(1000 if top == 2000 else 1, top, (5, 512))
        lengths = kv._code_lengths(weights)
        for w, row in zip(weights, lengths):
            cost = int((w * row.astype(np.int64)).sum())
            assert _huffman_cost(w) <= cost <= _huffman_cost(w) * (1 + slack)
            assert (row.max() == kv.LIMIT) == (top != 2000)
            assert np.array_equal(kv._code_lengths(w[None])[0], row)


def test_the_lookup_holds_the_short_codes():
    """An entry of the lookup is the code its bits start with, or 0 for a longer
    code; the canonical codes are a prefix code in the order of the tables."""
    values, _ = _values(tokens=300, seed=2)
    tables = kv.fit(values)
    lut = np.array(tables.lut).reshape(tables.columns, 1 << tables.lut_bits)
    for col in (0, 17, tables.columns - 1):
        lengths, codes = tables.lengths[col].astype(int), tables.codes[col].astype(int)
        want = np.zeros(1 << tables.lut_bits, dtype=np.uint16)
        for symbol in range(512):
            n = lengths[symbol]
            if n <= tables.lut_bits:
                first = codes[symbol] << (tables.lut_bits - n)
                want[first : first + (1 << (tables.lut_bits - n))] = (n << 9) | symbol
        assert np.array_equal(lut[col], want)
        assert (lengths > tables.lut_bits).any() and (want != 0).any()
        # Codes of one length count up with the symbol; a shorter code is not the start of a longer one.
        by_code = sorted(range(512), key=lambda i: (lengths[i], i))
        assert by_code == tables.order[col].tolist()
        starts = {(codes[i] >> (lengths[i] - n), n) for i in range(512) for n in range(1, lengths[i])}
        assert not starts & {(codes[i], lengths[i]) for i in range(512)}
    joined = kv.joined(tables, tables)
    assert joined.heads == 4 and np.array_equal(joined.lengths[: tables.columns], tables.lengths)
    both = np.concatenate([values, values])
    packed = kv.pack(mx.array(both), joined)
    assert np.array_equal(np.array(kv.unpack(packed, joined).view(mx.uint16)), both)


def test_kernels_write_the_reference_streams_and_read_them_back():
    """The Metal kernels and the plain Python coder agree word for word; both
    give the values back bit for bit. 37 tokens: the last stream is short (in
    a stream of 8 tokens its last parts are empty). The reference reads every
    stream from its start and checks the parts' places; the kernel reads a
    stream in its parts."""
    values, _ = _values()
    tables = kv.fit(values)
    for span, parts in ((4, 1), (4, 2), (4, 3), (4, 4), (4, 16), (4, 96), (8, 8), (8, 32), (64, 1), (64, 6)):
        words, starts = kv.Reference.pack(values, tables, span, parts)
        packed = kv.pack(mx.array(values), tables, span, parts)
        assert packed.parts == parts
        assert np.array_equal(np.array(packed.starts), starts)
        assert np.array_equal(np.array(packed.words), words)
        assert packed.blocks == -(-37 // span) and packed.raw_nbytes == values.nbytes
        assert np.array_equal(kv.Reference.unpack(words, starts, tables, 37, span, parts=parts), values)
        out = kv.unpack(packed, tables)
        assert out.dtype == mx.bfloat16 and out.shape == (2, 37, 24)
        assert np.array_equal(np.array(out.view(mx.uint16)), values)


def test_a_stream_is_read_in_parts():
    """Without a number, a stream gets `PARTS` parts where its values divide
    into them and their places fit 16 bits. A wrong place does not pass the
    reference."""
    values, _ = _values()
    tables = kv.fit(values)
    packed = kv.pack(mx.array(values), tables)
    assert packed.parts == kv.PARTS and (4 * 24) % kv.PARTS == 0
    assert kv.pack(mx.array(values), tables, span=5).parts == 1  # 120 values do not divide
    long, _ = _values(tokens=256, dims=24)
    assert kv.pack(mx.array(long), kv.fit(long), span=128).parts == 1  # places past 16 bits
    with pytest.raises(ValueError, match="does not divide"):
        kv.pack(mx.array(values), tables, parts=7)
    with pytest.raises(ValueError, match="too long"):
        kv.pack(mx.array(long), kv.fit(long), span=128, parts=2)
    words, starts = np.array(packed.words), np.array(packed.starts)
    assert np.array_equal(kv.Reference.pack(values, tables)[0], words)  # the reference has the same rule
    assert np.array_equal(kv.Reference.unpack(words, starts, tables, 37), values)
    words[int(starts[1]) - 1] += 1 << 16  # a place in the first stream's last pair
    with pytest.raises(ValueError, match="not at its place"):
        kv.Reference.unpack(words, starts, tables, 37)


def test_every_bit_pattern_packs():
    """Values the sample never showed (all 65536 patterns: NaNs, infinities,
    denormals, both zeros) have codes too, and come back as they were."""
    sample, _ = _values(tokens=64, dims=16)
    tables = kv.fit(sample)
    values = np.arange(65536, dtype=np.uint16).reshape(2, 2048, 16)
    packed = kv.pack(mx.array(values), tables)
    assert np.array_equal(np.array(kv.unpack(packed, tables).view(mx.uint16)), values)
    # The cache's own type and shape go in as they are.
    cache = mx.array(values).view(mx.bfloat16)[None]
    again = kv.pack(cache, tables)
    assert np.array_equal(np.array(again.words), np.array(packed.words))


def test_blocks_unpack_alone():
    """A read of some blocks, in the order asked, also the short last block
    (its missing rows are zero) and a block twice."""
    values, _ = _values(tokens=37, seed=3)
    tables = kv.fit(values)
    packed = kv.pack(mx.array(values), tables)
    ids = [9, 0, 3, 3, 7]
    out = np.array(kv.unpack(packed, tables, ids).view(mx.uint16))
    assert out.shape == (2, 20, 24)
    padded = np.zeros((2, 40, 24), dtype=np.uint16)
    padded[:, :37] = values
    want = np.concatenate([padded[:, 4 * i : 4 * i + 4] for i in ids], axis=1)
    assert np.array_equal(out, want)
    assert np.array_equal(
        kv.Reference.unpack(np.array(packed.words), np.array(packed.starts), tables, 37, 4, ids, parts=packed.parts), want
    )
    one = kv.pack(mx.array(values), tables, parts=1)
    assert np.array_equal(np.array(kv.unpack(one, tables, ids).view(mx.uint16)), want)
    assert kv.unpack(packed, tables, []).shape == (2, 0, 24)
    assert np.array_equal(np.array(kv.unpack(packed, tables, mx.array([2])).view(mx.uint16)), values[:, 8:12])


def test_packed_size_is_what_the_tables_say():
    """Values of one scale a column: about 10.4 bits a value (16 unpacked). The
    packed words are the tables' bits plus less than a word a stream, and with
    parts a place (16 bits) for each part but the first, to a whole word."""
    values, scale = _values(heads=2, tokens=4096, dims=64, seed=5)
    tables = kv.fit(values[:, :1024])  # tables from the first quarter
    bits = tables.bits(kv.symbol_counts(values))
    in_parts = kv.pack(mx.array(values), tables, parts=8)
    packed = kv.pack(mx.array(values), tables, parts=1)
    streams = packed.blocks * 2
    assert in_parts.words.size == packed.words.size + 4 * streams
    assert bits <= packed.words.size * 32 < bits + 32 * streams
    assert 10.2 < bits / values.size < 10.8
    assert values.nbytes / packed.nbytes > 1.45
    assert np.array_equal(np.array(kv.unpack(packed, tables).view(mx.uint16)), values)
    # Tables of another tensor still pack exactly, only larger.
    other, _ = _values(heads=2, tokens=1024, dims=64, seed=6, scale=scale * 37.0)
    packed = kv.pack(mx.array(other), tables)
    assert np.array_equal(np.array(kv.unpack(packed, tables).view(mx.uint16)), other)


def test_tables_must_fit_the_tensor():
    values, _ = _values(dims=24)
    tables = kv.fit(values)
    with pytest.raises(ValueError, match="tables are for"):
        kv.pack(mx.zeros((2, 8, 32), dtype=mx.bfloat16), tables)
    with pytest.raises(ValueError, match="bf16"):
        kv.pack(mx.zeros((2, 8, 24), dtype=mx.float32), tables)
