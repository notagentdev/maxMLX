"""Lossless packing of bf16 attention keys and values (Qwen4's context cache).

A bf16 value is a sign bit, 8 exponent bits and 7 mantissa bits. In a tensor of
attention keys or values [heads, tokens, dims], the sign and exponent of one
column (a head's dimension) take few values, and the mantissa is close to
uniform. The coder writes each value as

* a Huffman code for its 9 sign and exponent bits, from the table of its column,
* then its 7 mantissa bits as they are.

The tables are static: `fit` builds them from a sample of the tensor, and every
one of the 512 symbols of a column has a code, so values the sample did not
show still pack (with a long code).

A stream holds `span` tokens of one head, in the order token, dimension. It
starts at a 32-bit word, so that a part of the tensor unpacks alone: `unpack`
takes the numbers of the blocks to read. With the default span of 4 tokens a
block is one block of the indexer.

Packing and unpacking run in Metal kernels, one thread a stream. `Reference` is
the same format in plain Python, for the tests.

Bits are written from the high end of a word (the first bit of a stream is bit
31 of its first word). A code is read by its value in the next `LIMIT` bits:
the codes are canonical (shorter codes first, then by symbol), so the codes of
one length are a range of those values.

A thread reads its values one after the other, and a value's place is known
only after the value before it: the time of a read is the time of its longest
thread, however few blocks it takes. So

* the reader keeps the stream's next bits in a register and takes a code of up
  to `LUT_BITS` bits from one table load (`Tables.lut`); only longer codes
  (rare) walk the ranges;
* a stream is read in `parts`: after its values (padded to a word) it holds the
  bit at which each part but the first starts, 16 bits a part (the first in the
  high half of a word), and a thread reads one part.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

import mlx.core as mx
import numpy as np

SYMBOLS = 512  # sign and exponent
MANTISSA = 7
LIMIT = 16  # the longest code; with the mantissa a value takes at most 23 bits
SPAN = 4  # tokens a stream: one block of the indexer
# A count of the sample weighs this much against the one count every symbol gets.
_SAMPLE_WEIGHT = 64
# Codes up to this length are read with one load from a table of 2 ** LUT_BITS entries a column.
LUT_BITS = 8
# The parts a stream is read in (threads a stream), where its values divide into them
# and their places fit 16 bits; else 1.
PARTS = 16


# -- the tables --------------------------------------------------------------------------


def _depths(weights: np.ndarray) -> np.ndarray:
    """The depths of the leaves in the Huffman trees of weights [columns, symbols]
    (int64, above zero): all columns at once, a step of the loop is one merge in
    every column. With the weights in order, the two lightest nodes are among the
    next leaf and the next merged node (merged nodes come in order of weight); a
    leaf goes first when they are equal, which gives the flattest of the trees."""
    columns, n = weights.shape
    rows = np.arange(columns)
    order = np.argsort(weights, axis=1, kind="stable")
    never = np.iinfo(np.int64).max
    leaf = np.concatenate([np.take_along_axis(weights, order, axis=1), np.full((columns, 1), never)], axis=1)
    merged = np.full((columns, n), never, dtype=np.int64)  # node k is the k-th merge
    leaf_parent = np.zeros((columns, n), dtype=np.int64)
    merged_parent = np.zeros((columns, n), dtype=np.int64)
    next_leaf = np.zeros(columns, dtype=np.int64)
    next_merged = np.zeros(columns, dtype=np.int64)
    for k in range(n - 1):
        total = np.zeros(columns, dtype=np.int64)
        for _ in range(2):
            a, b = leaf[rows, next_leaf], merged[rows, next_merged]
            is_leaf = a <= b
            total += np.where(is_leaf, a, b)
            leaf_parent[rows[is_leaf], next_leaf[is_leaf]] = k
            merged_parent[rows[~is_leaf], next_merged[~is_leaf]] = k
            next_leaf += is_leaf
            next_merged += ~is_leaf
        merged[:, k] = total
    depth = np.zeros((columns, n), dtype=np.int64)  # of the merged nodes; the last merge is the root
    for k in range(n - 3, -1, -1):
        depth[:, k] = depth[rows, merged_parent[:, k]] + 1
    out = np.empty((columns, n), dtype=np.int64)
    np.put_along_axis(out, order, np.take_along_axis(depth, leaf_parent, axis=1) + 1, axis=1)
    return out


def _code_lengths(weights: np.ndarray, limit: int = LIMIT) -> np.ndarray:
    """The Huffman code lengths of symbols with these weights [columns, symbols]
    (whole numbers above zero), none longer than `limit`: a column's weights are
    halved until its tree fits."""
    w = np.array(weights, dtype=np.int64)
    out = np.zeros(w.shape, dtype=np.uint8)
    todo = np.arange(w.shape[0])
    while todo.size:
        depths = _depths(w[todo])
        fits = depths.max(axis=1) <= limit
        out[todo[fits]] = depths[fits]
        todo = todo[~fits]
        w[todo] = (w[todo] + 1) // 2
    return out


def _canonical(lengths: np.ndarray):
    """For code lengths [columns, 512]: the code of each symbol, the symbols in
    code order, by length the end of its codes' values in `LIMIT` bits and the
    place of its first symbol in that order, and the lookup of `LUT_BITS` bits:
    by the next bits of a stream, `length << 9 | symbol` of the code they start
    with, or 0 when that code is longer."""
    columns = lengths.shape[0]
    L = lengths.astype(np.int64)
    if L.min() < 1 or L.max() > LIMIT:
        raise ValueError("the code lengths are not a complete prefix code")
    order = np.argsort(L * SYMBOLS + np.arange(SYMBOLS), axis=1)  # shorter codes first, then by symbol
    in_order = np.take_along_axis(L, order, axis=1)
    width = np.int64(1) << (LIMIT - in_order)  # the values in `LIMIT` bits that start with a code
    value = np.cumsum(width, axis=1) - width
    if (value[:, -1] + width[:, -1] != 1 << LIMIT).any():
        raise ValueError("the code lengths are not a complete prefix code")
    codes = np.zeros((columns, SYMBOLS), dtype=np.uint32)
    np.put_along_axis(codes, order, (value >> (LIMIT - in_order)).astype(np.uint32), axis=1)
    by_length = (in_order[:, :, None] == np.arange(LIMIT + 1)).sum(axis=1)
    firsts = np.cumsum(by_length, axis=1) - by_length
    ends = np.cumsum(by_length << (LIMIT - np.arange(LIMIT + 1)), axis=1)
    # The lookup: the code of a table entry is the last one whose first value is not above the entry's.
    apart = (np.arange(columns, dtype=np.int64) << (LIMIT + 1))[:, None]
    entries = np.arange(1 << LUT_BITS, dtype=np.int64) << (LIMIT - LUT_BITS)
    at = np.searchsorted((value + apart).ravel(), (entries[None] + apart).ravel(), side="right") - 1
    at = at.reshape(columns, -1) - (np.arange(columns) * SYMBOLS)[:, None]
    length = np.take_along_axis(in_order, at, axis=1)
    lut = np.where(length <= LUT_BITS, (length << 9) | np.take_along_axis(order, at, axis=1), 0)
    return codes, order.astype(np.uint16), ends.astype(np.uint32), firsts.astype(np.uint32), lut.astype(np.uint16)


@dataclass(frozen=True)
class Tables:
    """The codes of one tensor [heads, tokens, dims]: a table a column."""

    heads: int
    dims: int
    lengths: np.ndarray  # [columns, 512] uint8
    codes: np.ndarray  # [columns, 512] uint32, the code in its low bits
    order: np.ndarray  # [columns, 512] uint16: the symbols in code order
    ends: np.ndarray  # [columns, LIMIT + 1] uint32
    firsts: np.ndarray  # [columns, LIMIT + 1] uint32
    # The same for the kernels.
    enc: Any  # [columns * 512] uint32: length << 16 | code
    dec: Any  # [columns * 2 * (LIMIT + 1)] uint32: the ends, then the firsts
    symbols: Any  # [columns * 512] uint16
    lut: Any  # [columns << lut_bits] uint16: see `_canonical`
    lut_bits: int

    @property
    def columns(self) -> int:
        return self.heads * self.dims

    @property
    def nbytes(self) -> int:
        return int(self.enc.nbytes + self.dec.nbytes + self.symbols.nbytes + self.lut.nbytes)

    def bits(self, counts: np.ndarray) -> float:
        """The bits of values with these symbol counts [columns, 512] (no stream padding)."""
        return float((counts * (self.lengths.astype(np.int64) + MANTISSA)).sum())


def tables_from_lengths(lengths: np.ndarray, heads: int, dims: int) -> Tables:
    lengths = np.ascontiguousarray(lengths, dtype=np.uint8).reshape(heads * dims, SYMBOLS)
    codes, order, ends, firsts, lut = _canonical(lengths)
    enc = (lengths.astype(np.uint32) << 16) | codes
    dec = np.concatenate([ends, firsts], axis=1)
    return Tables(
        heads, dims, lengths, codes, order, ends, firsts,
        enc=mx.array(enc.reshape(-1)), dec=mx.array(dec.reshape(-1)), symbols=mx.array(order.reshape(-1)),
        lut=mx.array(lut.reshape(-1)), lut_bits=LUT_BITS,
    )


def joined(*tables: Tables) -> Tables:
    """The tables of tensors stacked along their heads (a layer's keys and values
    as one tensor: one read gives both)."""
    if len({t.dims for t in tables}) != 1:
        raise ValueError("tables of tensors with different dims do not join")
    lengths = np.concatenate([t.lengths for t in tables])
    return tables_from_lengths(lengths, sum(t.heads for t in tables), tables[0].dims)


def symbol_counts(values: np.ndarray) -> np.ndarray:
    """How often each sign and exponent occurs in each column of uint16 values
    [heads, tokens, dims]: [heads * dims, 512]."""
    heads, _, dims = values.shape
    out = np.zeros((heads * dims, SYMBOLS), dtype=np.int64)
    for h in range(heads):
        cols = (values[h] >> MANTISSA).T.astype(np.int64)  # [dims, tokens]
        cols += (np.arange(dims, dtype=np.int64) * SYMBOLS)[:, None]
        out[h * dims : (h + 1) * dims] = np.bincount(cols.ravel(), minlength=dims * SYMBOLS).reshape(dims, SYMBOLS)
    return out


def fit(sample: Any) -> Tables:
    """Tables for tensors like `sample` [heads, tokens, dims] (bf16, or its bits as uint16)."""
    values = _host_bits(sample)
    heads, _, dims = values.shape
    lengths = _code_lengths(symbol_counts(values) * _SAMPLE_WEIGHT + 1)
    return tables_from_lengths(lengths, heads, dims)


def _host_bits(x: Any) -> np.ndarray:
    if isinstance(x, mx.array):
        x = np.array(_bits(x))
    x = np.asarray(x)
    if x.dtype != np.uint16:
        raise ValueError(f"expected bf16 values or their bits as uint16, got {x.dtype}")
    return x.reshape(x.shape[-3:])


def _bits(x: mx.array) -> mx.array:
    """A cache tensor's bits [heads, tokens, dims] as uint16."""
    if x.dtype == mx.bfloat16:
        x = x.view(mx.uint16)
    elif x.dtype != mx.uint16:
        raise ValueError(f"expected bf16 values or their bits as uint16, got {x.dtype}")
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 3:
        raise ValueError(f"expected [heads, tokens, dims], got {x.shape}")
    return x


# -- the kernels --------------------------------------------------------------------------

_DIMS = """
    const uint H = dims[0], D = dims[1], span = dims[2], T = dims[3], parts = dims[4];
"""

_STREAM = """
    const uint stream = thread_position_in_grid.x;
""" + _DIMS + """
    const uint head = stream % H;
    const uint first = (stream / H) * span;
    const uint tokens = min(span, T - first);
"""

_SIZES = _STREAM + f"""
    uint bits = 0;
    for (uint t = 0; t < tokens; ++t) {{
        const uint at = (head * T + first + t) * D;
        for (uint d = 0; d < D; ++d) {{
            const uint symbol = uint(x[at + d]) >> {MANTISSA};
            bits += (enc[(head * D + d) * {SYMBOLS} + symbol] >> 16) + {MANTISSA};
        }}
    }}
    sizes[stream] = ((bits + 31) >> 5) + (parts >> 1);
"""

_WRITE = _STREAM + f"""
    const uint base = starts[stream];
    const uint places = starts[stream + 1] - (parts >> 1);  // the words of the parts' places
    const uint per = span * D / parts;
    uint word = base;
    uint held = 0, used = 0;  // the bits of the word in work, from its high end
    uint left = per, field = 0, pair = 0;
    for (uint t = 0; t < tokens; ++t) {{
        const uint at = (head * T + first + t) * D;
        for (uint d = 0; d < D; ++d) {{
            if (left == 0) {{  // a part starts at this bit
                const uint place = (word - base) * 32 + used;
                if (field & 1) words[places + (field >> 1)] = pair | place; else pair = place << 16;
                ++field;
                left = per;
            }}
            --left;
            const uint value = uint(x[at + d]);
            const uint entry = enc[(head * D + d) * {SYMBOLS} + (value >> {MANTISSA})];
            const uint n = (entry >> 16) + {MANTISSA};
            const uint field_bits = ((entry & 0xFFFFu) << {MANTISSA}) | (value & {(1 << MANTISSA) - 1}u);
            const uint room = 32 - used;
            if (n < room) {{
                held |= field_bits << (room - n);
                used += n;
            }} else {{
                words[word++] = held | (field_bits >> (n - room));
                used = n - room;
                held = used ? field_bits << (32 - used) : 0u;
            }}
        }}
    }}
    if (used) words[word] = held;
    // The parts a short last block does not reach start at the stream's end.
    const uint end = (word - base) * 32 + used;
    for (; field + 1 < parts; ++field) {{
        if (field & 1) words[places + (field >> 1)] = pair | end; else pair = end << 16;
    }}
    if ((parts & 1) == 0) words[places + ((parts - 1) >> 1)] = pair;
"""

_READ = """
    const uint gid = thread_position_in_grid.x;
""" + _DIMS + f"""
    const uint last = dims[5] - 1;  // the last word of the packed tensor
    const uint rows = dims[6];  // the tokens of `out`
    const uint lut_bits = dims[7];
    const uint part = gid % parts, stream = gid / parts;
    const uint head = stream % H, slot = stream / H;
    const uint block = ids[slot];
    const uint tokens = min(span, T - block * span);
    const uint per = span * D / parts;
    const uint at = block * H + head;
    uint word = starts[at];
    uint bit = 0;
    if (part) {{
        const uint pair = words[starts[at + 1] - (parts >> 1) + ((part - 1) >> 1)];
        const uint place = ((part - 1) & 1) ? (pair & 0xFFFFu) : (pair >> 16);
        word += place >> 5;
        bit = place & 31;
    }}
    // The next bits, from the high end; `have` of them are read from the words.
    ulong held = ((ulong(words[min(word, last)]) << 32) | ulong(words[min(word + 1, last)])) << bit;
    uint have = 64 - bit;
    word += 2;
    const uint to = (head * rows + slot * span) * D;
    const uint v0 = part * per;
    const uint v1 = min(v0 + per, tokens * D);
    uint d = v0 % D;
    for (uint v = v0; v < v1; ++v) {{
        if (have < 32) {{
            held |= ulong(words[min(word, last)]) << (32 - have);
            have += 32;
            ++word;
        }}
        const uint next = uint(held >> 32);
        const uint code = next >> {32 - LIMIT};
        const uint column = head * D + d;
        const uint entry = lut[(column << lut_bits) + (code >> ({LIMIT} - lut_bits))];
        uint n = entry >> 9;
        uint symbol = entry & {SYMBOLS - 1}u;
        if (entry == 0) {{  // a code longer than the table's bits
            const uint table = column * {2 * (LIMIT + 1)};
            n = lut_bits + 1;
            while (n < {LIMIT} && code >= dec[table + n]) ++n;
            const uint place = dec[table + {LIMIT + 1} + n] + ((code - dec[table + n - 1]) >> ({LIMIT} - n));
            symbol = symbols[column * {SYMBOLS} + place];
        }}
        const uint mantissa = (next >> ({32 - MANTISSA} - n)) & {(1 << MANTISSA) - 1}u;
        out[to + v] = ushort((symbol << {MANTISSA}) | mantissa);
        held <<= n + {MANTISSA};
        have -= n + {MANTISSA};
        if (++d == D) d = 0;
    }}
    // The tensor's last block can be short: the rest of its rows in a read of blocks is zero.
    const uint v2 = min(v0 + per, min(span, rows - slot * span) * D);
    for (uint v = max(v0, tokens * D); v < v2; ++v) out[to + v] = 0;
"""


@functools.lru_cache(maxsize=1)
def _kernels():
    sizes = mx.fast.metal_kernel(
        name="qwen4_kvpack_sizes", input_names=["x", "enc", "dims"], output_names=["sizes"], source=_SIZES,
    )
    write = mx.fast.metal_kernel(
        name="qwen4_kvpack_write", input_names=["x", "enc", "dims", "starts"], output_names=["words"], source=_WRITE,
    )
    read = mx.fast.metal_kernel(
        name="qwen4_kvpack_read",
        input_names=["words", "starts", "ids", "dec", "symbols", "lut", "dims"],
        output_names=["out"],
        source=_READ,
    )
    return sizes, write, read


def _group(threads: int) -> tuple:
    return (max(1, min(threads, 32)), 1, 1)


def _parts(span: int, dims: int, parts: Optional[int]) -> int:
    """The parts of a stream of `span` tokens: the asked number, or `PARTS` where a stream allows it."""
    values = span * dims
    fits = values * (LIMIT + MANTISSA) < 1 << 16  # a part's place is 16 bits
    if parts is None:
        return PARTS if fits and values % PARTS == 0 else 1
    if parts < 1 or values % parts:
        raise ValueError(f"a stream of {values} values does not divide into {parts} parts")
    if parts > 1 and not fits:
        raise ValueError(f"a stream of {values} values is too long for parts")
    return parts


@dataclass(frozen=True)
class Packed:
    """A packed tensor. `starts[i]` is the first word of stream i (block i // heads,
    head i % heads); its last entry is the number of words."""

    words: mx.array  # uint32
    starts: mx.array  # [streams + 1] uint32
    heads: int
    tokens: int
    dims: int
    span: int
    parts: int = 1

    @property
    def blocks(self) -> int:
        return -(-self.tokens // self.span)

    @property
    def nbytes(self) -> int:
        return int(self.words.nbytes + self.starts.nbytes)

    @property
    def raw_nbytes(self) -> int:
        return self.heads * self.tokens * self.dims * 2


def pack(x: mx.array, tables: Tables, span: int = SPAN, parts: Optional[int] = None) -> Packed:
    """Pack bf16 values [heads, tokens, dims] (or their bits). Evaluates the
    stream sizes: the packed size is not known before."""
    bits = _bits(x)
    heads, tokens, dims_ = bits.shape
    if (heads, dims_) != (tables.heads, tables.dims):
        raise ValueError(f"the tables are for {tables.heads} heads of {tables.dims}, the tensor has {heads} of {dims_}")
    if tokens == 0:
        raise ValueError("nothing to pack")
    parts = _parts(span, dims_, parts)
    streams = -(-tokens // span) * heads
    sizes_k, write_k, _ = _kernels()
    dims = mx.array([heads, dims_, span, tokens, parts], dtype=mx.uint32)
    sizes = sizes_k(
        inputs=[bits, tables.enc, dims], grid=(streams, 1, 1), threadgroup=_group(streams),
        output_shapes=[(streams,)], output_dtypes=[mx.uint32],
    )[0]
    starts = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), mx.cumsum(sizes).astype(mx.uint32)])
    total = int(starts[-1].item())
    words = write_k(
        inputs=[bits, tables.enc, dims, starts], grid=(streams, 1, 1), threadgroup=_group(streams),
        output_shapes=[(total,)], output_dtypes=[mx.uint32],
    )[0]
    return Packed(words, starts, heads, tokens, dims_, span, parts)


def unpack(packed: Packed, tables: Tables, blocks: Optional[Any] = None) -> mx.array:
    """The bf16 values [heads, tokens, dims] of a packed tensor, or of the
    blocks of `span` tokens with the given numbers, in that order."""
    full = blocks is None
    if full:
        ids = mx.arange(packed.blocks, dtype=mx.uint32)
        tokens = packed.tokens
    else:
        ids = blocks if isinstance(blocks, mx.array) else mx.array(np.asarray(blocks, dtype=np.uint32))
        ids = ids.astype(mx.uint32).reshape(-1)
        tokens = ids.size * packed.span
    if tokens == 0:
        return mx.zeros((packed.heads, 0, packed.dims), dtype=mx.bfloat16)
    _, _, read_k = _kernels()
    threads = ids.size * packed.heads * packed.parts
    dims = mx.array(
        [packed.heads, packed.dims, packed.span, packed.tokens, packed.parts, packed.words.size, tokens,
         tables.lut_bits],
        dtype=mx.uint32,
    )
    out = read_k(
        inputs=[packed.words, packed.starts, ids, tables.dec, tables.symbols, tables.lut, dims],
        grid=(threads, 1, 1), threadgroup=_group(threads),
        output_shapes=[(packed.heads, tokens, packed.dims)], output_dtypes=[mx.uint16],
    )[0]
    return out.view(mx.bfloat16)


# -- the format in plain Python (tests) -----------------------------------------------------


class Reference:
    """The same streams without a kernel: slow, and easy to check by eye."""

    @staticmethod
    def pack(values: np.ndarray, tables: Tables, span: int = SPAN, parts: Optional[int] = None):
        """uint16 values [heads, tokens, dims] -> (words, starts) as numpy arrays."""
        heads, tokens, dims = values.shape
        parts = _parts(span, dims, parts)
        per = span * dims // parts
        words: List[int] = []
        starts = [0]
        for block in range(-(-tokens // span)):
            for head in range(heads):
                acc, n, count, places = 0, 0, 0, []
                for t in range(block * span, min(tokens, (block + 1) * span)):
                    for d in range(dims):
                        if count and count % per == 0:
                            places.append(n)
                        count += 1
                        v = int(values[head, t, d])
                        col = head * dims + d
                        length = int(tables.lengths[col, v >> MANTISSA])
                        acc = (acc << length) | int(tables.codes[col, v >> MANTISSA])
                        acc = (acc << MANTISSA) | (v & ((1 << MANTISSA) - 1))
                        n += length + MANTISSA
                places += [n] * (parts - 1 - len(places))
                pad = -n % 32
                acc <<= pad
                count = (n + pad) // 32
                words += [(acc >> (32 * (count - 1 - i))) & 0xFFFFFFFF for i in range(count)]
                places.append(0)
                words += [(places[2 * i] << 16) | places[2 * i + 1] for i in range(parts // 2)]
                starts.append(len(words))
        return np.array(words, dtype=np.uint32), np.array(starts, dtype=np.uint32)

    @staticmethod
    def unpack(words: np.ndarray, starts: np.ndarray, tables: Tables, tokens: int, span: int = SPAN,
               blocks: Optional[Sequence[int]] = None, parts: Optional[int] = None) -> np.ndarray:
        """Reads every stream from its start, and checks the places of its parts on the way."""
        heads, dims = tables.heads, tables.dims
        parts = _parts(span, dims, parts)
        per = span * dims // parts
        whole = blocks is None
        blocks = list(range(-(-tokens // span))) if whole else list(blocks)
        out = np.zeros((heads, tokens if whole else len(blocks) * span, dims), dtype=np.uint16)
        for k, block in enumerate(blocks):
            rows = min(span, tokens - block * span)
            for head in range(heads):
                a, b = int(starts[block * heads + head]), int(starts[block * heads + head + 1]) - parts // 2
                pairs = [int(w) for w in words[b : b + parts // 2]]
                places = [p for pair in pairs for p in (pair >> 16, pair & 0xFFFF)][: parts - 1]
                acc = 0
                for w in words[a:b]:
                    acc = (acc << 32) | int(w)
                size = left = 32 * (b - a)  # bits in all, bits not read yet
                count = 0
                for t in range(rows):
                    for d in range(dims):
                        if count and count % per == 0 and places[count // per - 1] != size - left:
                            raise ValueError(f"block {block}, head {head}: part {count // per} is not at its place")
                        count += 1
                        col = head * dims + d
                        # The next LIMIT bits (zeros past the stream's end).
                        code = acc >> (left - LIMIT) if left >= LIMIT else acc << (LIMIT - left)
                        code &= (1 << LIMIT) - 1
                        n = 1
                        while n < LIMIT and code >= int(tables.ends[col, n]):
                            n += 1
                        place = int(tables.firsts[col, n]) + ((code - int(tables.ends[col, n - 1])) >> (LIMIT - n))
                        symbol = int(tables.order[col, place])
                        left -= n + MANTISSA
                        mantissa = (acc >> left) & ((1 << MANTISSA) - 1)
                        out[head, k * span + t, d] = (symbol << MANTISSA) | mantissa
                if any(p != size - left for p in places[-(-count // per) - 1 :] if count):
                    raise ValueError(f"block {block}, head {head}: a part past the tokens is not at the end")
        return out
