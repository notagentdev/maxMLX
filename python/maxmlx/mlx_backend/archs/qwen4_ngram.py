"""Qwen4's n-gram embedding table, read from the SSD.

Qwen4-35B-A3B carries a hashed n-gram table of 160 M rows x 128 dims (20.5 B
parameters, 11.9 GiB at 4-bit g32) beside its 35 B language model. A token
reads 16 rows of it: 8 hash heads for its bigram and 8 for its trigram. As a
model parameter the table would be loaded whole; here it stays in the
checkpoint's own shard files, mapped read-only, and a lookup copies just the
rows it names. The rest of the table never leaves the page cache's reach.

The checkpoint stores the table as equal row shards
(``...ngram_embedding.shards.{i}.{weight,scales,biases}``); the hash heads
address it by one global row index (head offset + hash % head size), so shard
``row // rows_per_shard`` holds a row at ``row % rows_per_shard``.

Metal cannot fault mapped pages in, so a GPU gather would make the table
wholly resident (the reason the expert store needs its 17 GiB). Two readers:

``MappedNGramTable`` (default): the shards repacked once into ONE file of
interleaved rows (packed weights, scales, biases: 80 bytes a row), mapped
read-only. A lookup is a gather on MLX's CPU stream: the CPU faults in the
pages of the rows it reads, and the gather is lazy like any other op, so a
decode step does not have to stop for the row indices (measured 2026-12-05:
24.8 -> 19.5 ms/token against the host gather below).

MLX is given only the FIRST PAGE of the mapping as a buffer (imported, not
copied), widened to the whole table with ``mx.as_strided``, which by its
documentation does not check bounds. Imported whole, MLX counts the 11.9 GiB
as active memory, and under a wired limit -- mlx-lm's generators set one --
its residency set wires the table (measured 2026-12-05: set_wired_limit took
5.5 s, the next decode reached 27 GB wired, and `mt serve` answered its first
request with a Metal out-of-memory error). The view is for CPU-stream ops
only: a Metal kernel would read past the one-page buffer.

``NGramStore``: maps over the checkpoint's own shard files and a host gather.
No extra file, but one host sync per forward (MAXMLX_QWEN4_NGRAM=host).

Read advice (``MappedNGramTable.read_ahead``, MAXMLX_QWEN4_NGRAM_ADVISE=0
turns it off). A row is 80 bytes on a page of its own, and new text hashes
to rows nothing has read: the gather takes one page fault per row, one after
the other, from the SSD. Measured 2026-12-06 on rows never read before: a
token's 16 rows 2.0-2.9 ms (0.27 ms once the pages are cached) -- on the
token's dependent chain, behind only layer 0 -- and a prefill chunk of 2048
tokens 3.2-3.8 s. The host therefore names a lookup's pages to the kernel
(fcntl F_RDADVISE: an asynchronous read into the page cache), and the faults
find the reads under way: 0.65 ms for a token's rows when the advice comes
up to 100 us after the gather started, 0.17-0.30 s for the 2048 tokens. The
values read are the same; only the wait changes. Decode on new text
(sampled, another prompt each time): 14.8-15.0 -> 12.5-12.6 ms/token; a
benchmark that repeats one text reads cached rows and shows none of this.
Tried instead: the gather
split over 4 CPU streams (0.87-0.95 ms, 8 or 16 streams are slower again),
MADV_RANDOM on the mapping (no gain), madvise WILLNEED (as good before the
gather, 0.9 ms when it races the faults), 8 host threads (0.7-1.0 s for the
chunk).
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import struct
import sys
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_PAGE = 16384
_TABLE_VERSION = 1
# Lookups of up to this many rows hash tokens the GPU may still be computing
# (a decode row, a verify window): their rows are read back a forward later.
# Longer ones (prefill) hash ids the host has: their rows are evaluated at once.
_SHORT_ROWS = 1024
_NP = {"U32": np.uint32, "BF16": np.uint16}
_PARTS = ("weight", "scales", "biases")
_SHARD_RE = re.compile(r"shards\.(\d+)\.(weight|scales|biases)")


class NGramStore:
    """Read-only maps over one n-gram table's row shards."""

    # A lookup needs the row indices on the host.
    lazy = False

    def __init__(self, model_dir: str, prefix: str, dims: int):
        """``prefix`` is the checkpoint name of the table up to and including
        ``ngram_embedding.``; ``dims`` the width of one row once dequantized."""
        found: Dict[Tuple[int, str], Tuple[str, int, Tuple[int, ...], str]] = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "model*.safetensors"))):
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if not name.startswith(prefix):
                    continue
                m = _SHARD_RE.fullmatch(name[len(prefix):])
                if m is None:
                    continue
                found[(int(m[1]), m[2])] = (
                    path,
                    8 + n + int(meta["data_offsets"][0]),
                    tuple(int(d) for d in meta["shape"]),
                    str(meta["dtype"]),
                )
        count = len({i for i, _ in found})
        if count == 0 or len(found) != 3 * count or {i for i, _ in found} != set(range(count)):
            raise ValueError(f"n-gram shards under {prefix!r} are missing or incomplete in {model_dir}")
        self.model_dir = model_dir
        self.prefix = prefix
        self.dims = int(dims)
        self.maps: Dict[str, List[np.memmap]] = {part: [] for part in _PARTS}
        # (file, byte offset) of every shard tensor, for a reader without the maps.
        self.sources: Dict[str, List[Tuple[str, int]]] = {part: [] for part in _PARTS}
        for i in range(count):
            for part in _PARTS:
                path, offset, shape, dtype = found[(i, part)]
                if dtype != ("U32" if part == "weight" else "BF16") or len(shape) != 2:
                    raise ValueError(f"{prefix}shards.{i}.{part}: unexpected {dtype}{list(shape)}")
                self.maps[part].append(
                    np.memmap(path, dtype=_NP[dtype], mode="r", offset=offset, shape=shape)
                )
                self.sources[part].append((path, offset))
        first = self.maps["weight"][0]
        self.rows_per_shard = int(first.shape[0])
        self.words = int(first.shape[1])
        self.groups = int(self.maps["scales"][0].shape[1])
        for part, width in (("weight", self.words), ("scales", self.groups), ("biases", self.groups)):
            for i, mm in enumerate(self.maps[part]):
                if mm.shape != (self.rows_per_shard, width):
                    raise ValueError(f"{prefix}shards.{i}.{part}: shards differ in shape")
        self.shards = count
        self.rows = count * self.rows_per_shard
        bits, rem = divmod(self.words * 32, self.dims)
        group_size, rem2 = divmod(self.dims, self.groups)
        if rem or rem2 or bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(
                f"{prefix}: {self.words} words and {self.groups} groups do not pack {self.dims} dims"
            )
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.nbytes = self.rows * (self.words * 4 + self.groups * 4)
        self.lookups = 0

    def gather(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The packed rows ``rows`` (global indices, any order, repeats allowed):
        (weight uint32 [n, words], scales and biases as raw bf16 bits [n, groups])."""
        rows = np.ascontiguousarray(rows, dtype=np.int64).reshape(-1)
        n = int(rows.size)
        if n and (int(rows.min()) < 0 or int(rows.max()) >= self.rows):
            raise IndexError(f"n-gram row outside the table of {self.rows} rows")
        self.lookups += n
        out = (
            np.empty((n, self.words), np.uint32),
            np.empty((n, self.groups), np.uint16),
            np.empty((n, self.groups), np.uint16),
        )
        if n == 0:
            return out
        # Ascending rows: one pass over the file per shard, and repeats read once.
        uniq, inverse = np.unique(rows, return_inverse=True)
        shard = uniq // self.rows_per_shard
        local = uniq - shard * self.rows_per_shard
        bounds = np.flatnonzero(np.diff(shard)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [uniq.size]))
        for part, dst in zip(_PARTS, out):
            maps = self.maps[part]
            buf = np.empty((uniq.size, dst.shape[1]), dst.dtype)
            for a, b in zip(starts, ends):
                buf[a:b] = maps[int(shard[a])][local[a:b]]
            dst[:] = buf[inverse]
        return out

    def dequantize(self, rows: np.ndarray):
        """Rows ``rows`` as an mx array [n, dims] (bfloat16)."""
        import mlx.core as mx

        w, s, b = self.gather(rows)
        return mx.dequantize(
            mx.array(w),
            mx.array(s).view(mx.bfloat16),
            mx.array(b).view(mx.bfloat16),
            group_size=self.group_size,
            bits=self.bits,
        )


def _nocache(fd: int) -> None:
    """Keep a large sequential copy out of the page cache (macOS F_NOCACHE)."""
    try:
        import fcntl

        fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
    except (ImportError, OSError):
        pass


def _read_advice(fd: int, pages: np.ndarray) -> None:
    """Start the read of ``pages`` (page numbers of the file ``fd``) into the
    page cache without waiting for it."""
    if sys.platform == "darwin":
        import fcntl

        command = getattr(fcntl, "F_RDADVISE", 44)
        for page in pages.tolist():
            # struct radvisory { off_t ra_offset; int ra_count; }
            fcntl.fcntl(fd, command, struct.pack("qi4x", page * _PAGE, _PAGE))
    else:
        for page in pages.tolist():
            os.posix_fadvise(fd, page * _PAGE, _PAGE, os.POSIX_FADV_WILLNEED)


class MappedNGramTable:
    """One n-gram table as a file of interleaved rows, mapped read-only and
    read by a lazy gather on MLX's CPU stream.

    A row is ``words`` uint32 of packed weights, then the scales and the biases
    of its groups (bf16 bits, two to a uint32)."""

    lazy = True

    def __init__(self, path: str, meta: Dict[str, int]):
        import mlx.core as mx

        self._mx = mx
        self.path = path
        self.rows = int(meta["rows"])
        self.words = int(meta["words"])
        self.groups = int(meta["groups"])
        self.dims = int(meta["dims"])
        self.bits = int(meta["bits"])
        self.group_size = int(meta["group_size"])
        padded = int(meta["rows_padded"])
        width = self.words + self.groups
        self.nbytes = padded * width * 4
        if os.path.getsize(path) != self.nbytes or self.nbytes < _PAGE:
            raise ValueError(f"{path}: size does not match its manifest")
        self._base = np.memmap(path, dtype=np.uint32, mode="r", shape=(padded, width))
        # MLX imports an aligned page as the memory itself and copies anything
        # else; the view below would then read past the copy. So: same address.
        head = mx.from_dlpack(self._base.reshape(-1)[: _PAGE // 4])
        mx.eval(head)
        if np.asarray(head).ctypes.data != self._base.ctypes.data:
            raise ValueError(f"{path}: MLX copied the mapped page instead of importing it")
        # The whole table behind that page, for CPU-stream ops only (see above).
        self.table = mx.as_strided(head, shape=(padded, width))
        mx.eval(self.table)
        rows = np.unique(np.linspace(0, padded - 1, 64).astype(np.int64))
        seen = mx.take(self.table, mx.array(rows), axis=0, stream=mx.cpu)
        if not np.array_equal(np.array(seen), self._base[rows]):
            raise ValueError(f"{path}: rows read through MLX differ from the file")
        self.lookups = 0
        # Read advice: the file handle (opened on first use), the pages named
        # so far, and the rows of the last short lookup (see `read_ahead`).
        self._advise = os.environ.get("MAXMLX_QWEN4_NGRAM_ADVISE", "1") != "0" and (
            sys.platform == "darwin" or hasattr(os, "posix_fadvise")
        )
        self._fd = None
        self._watched = None
        self.advised = 0

    def __del__(self):
        fd, self._fd = getattr(self, "_fd", None), None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    @staticmethod
    def _stamp(store: NGramStore) -> Dict[str, int]:
        files = sorted({path for part in _PARTS for path, _ in store.sources[part]})
        return {
            "size": sum(os.path.getsize(f) for f in files),
            "mtime": max(int(os.path.getmtime(f)) for f in files),
        }

    @classmethod
    def open(cls, store: NGramStore, cache_dir: str, name: str) -> "MappedNGramTable":
        """Map the table of ``store`` from ``cache_dir``, writing it first when
        it is missing or older than the checkpoint."""
        if store.groups % 2:
            raise ValueError("an odd number of groups does not pack into uint32 rows")
        width = store.words + store.groups
        # The file ends on a page: rows up to a multiple of page / gcd(row, page).
        step = _PAGE // np.gcd(width * 4, _PAGE)
        padded = -(-store.rows // step) * step
        meta = {
            "version": _TABLE_VERSION,
            "source": cls._stamp(store),
            "rows": store.rows,
            "rows_padded": int(padded),
            "words": store.words,
            "groups": store.groups,
            "dims": store.dims,
            "bits": store.bits,
            "group_size": store.group_size,
        }
        path = os.path.join(cache_dir, name + ".u32")
        manifest = os.path.join(cache_dir, name + ".json")
        current = None
        if os.path.exists(path) and os.path.exists(manifest):
            try:
                current = json.load(open(manifest))
            except (OSError, ValueError):
                current = None
        if current != meta:
            os.makedirs(cache_dir, exist_ok=True)
            cls._write(store, path, int(padded))
            with open(manifest, "w") as f:
                json.dump(meta, f)
            logger.info(
                f"n-gram table: repacked {store.shards} shards "
                f"({os.path.getsize(path) / 2**30:.2f} GiB) into {path}"
            )
        table = cls(path, meta)
        logger.info(
            f"n-gram table: {table.rows} rows, {table.nbytes / 2**30:.2f} GiB mapped "
            "(page cache; rows are read on the CPU stream)"
        )
        return table

    @staticmethod
    def _write(store: NGramStore, path: str, padded: int) -> None:
        rows, words, half = store.rows_per_shard, store.words, store.groups // 2
        width = words + store.groups
        row = np.empty((rows, width), np.uint32)
        handles: Dict[str, int] = {}

        def read(part: str, i: int, dtype, cols: int) -> np.ndarray:
            src, offset = store.sources[part][i]
            fd = handles.get(src)
            if fd is None:
                fd = handles[src] = os.open(src, os.O_RDONLY)
                _nocache(fd)
            out = np.empty((rows, cols), dtype)
            view = memoryview(out).cast("B")
            done = 0
            while done < len(view):
                n = os.preadv(fd, [view[done : done + (64 << 20)]], offset + done)
                if n <= 0:
                    raise OSError(f"{src}: short read")
                done += n
            return out

        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as out:
                _nocache(out.fileno())
                for i in range(store.shards):
                    row[:, :words] = read("weight", i, np.uint32, words)
                    row[:, words : words + half] = read("scales", i, np.uint16, 2 * half).view(np.uint32)
                    row[:, words + half :] = read("biases", i, np.uint16, 2 * half).view(np.uint32)
                    out.write(memoryview(row).cast("B"))
                out.write(bytes((padded - store.rows) * width * 4))
        finally:
            for fd in handles.values():
                os.close(fd)
        os.replace(tmp, path)

    def advise(self, rows) -> int:
        """Ask the kernel to read the pages of the host rows ``rows`` now,
        without waiting for them. Returns the number of pages named. A hint
        only: a failure turns it off for this table."""
        if not self._advise:
            return 0
        width = (self.words + self.groups) * 4
        first = np.asarray(rows, dtype=np.int64).reshape(-1) * width
        pages = np.unique(np.concatenate([first // _PAGE, (first + width - 1) // _PAGE]))
        pages = pages[(pages >= 0) & (pages < self.nbytes // _PAGE)]
        try:
            if self._fd is None:
                self._fd = os.open(self.path, os.O_RDONLY)
            _read_advice(self._fd, pages)
        except OSError as exc:
            self._advise = False
            logger.warning(f"n-gram table: read advice off ({exc})")
            return 0
        self.advised += len(pages)
        return len(pages)

    def advise_watched(self) -> int:
        """Name the pages of the last short lookup (see `read_ahead`). This
        WAITS for its rows, that is for the token they hash."""
        rows, self._watched = self._watched, None
        if rows is None:
            return 0
        try:
            return self.advise(np.array(rows, copy=False))
        except (RuntimeError, ValueError):  # the forward that made them failed
            return 0

    def read_ahead(self, rows) -> None:
        """Let the host name the pages of the lookup of ``rows`` (the lazy index
        array given to `lookup`) to the kernel, so that the gather's page
        faults do not start their reads one after the other.

        A long lookup (a prefill chunk) hashes ids the host has: its rows are
        evaluated here and named before the gather is scheduled. A short one
        (a decode row, a verify window) hashes a token the GPU may still be
        computing. Its rows are scheduled alone, so that they have their own
        event, and kept; `advise_watched` waits for them and names them. The
        model calls it at the end of a forward whose layers are dispatched
        while it is built (the gather waits on the same event: it starts as
        the advice does), otherwise at the start of the next forward (the
        loop has evaluated the token by then)."""
        if not self._advise:
            return
        mx = self._mx
        self.advise_watched()
        if rows.size > _SHORT_ROWS:
            mx.eval(rows)
            self.advise(np.array(rows, copy=False))
        else:
            mx.async_eval(rows)
            self._watched = rows

    def lookup(self, rows):
        """Rows ``rows`` (a lazy mx index array [n]) as [n, dims] bfloat16. Nothing
        is evaluated: the gather runs on the CPU stream when the result is."""
        mx = self._mx
        self.lookups += int(rows.size)
        words, half = self.words, self.groups // 2
        packed = mx.take(self.table, rows, axis=0, stream=mx.cpu)
        # Only the gather is on the CPU stream. mx.dequantize reads its inputs
        # from the start of their buffers, so each column range is copied out
        # first (a slice gave wrong rows); and it stays on the GPU, where the
        # stock embedding runs it (the CPU kernel rounds differently, 4e-3).
        return mx.dequantize(
            mx.contiguous(packed[:, :words]),
            mx.contiguous(packed[:, words : words + half]).view(mx.bfloat16),
            mx.contiguous(packed[:, words + half :]).view(mx.bfloat16),
            group_size=self.group_size,
            bits=self.bits,
        )

    def dequantize(self, rows: np.ndarray):
        """NGramStore's interface: host row indices in, [n, dims] out."""
        mx = self._mx
        rows = np.ascontiguousarray(rows, dtype=np.int64).reshape(-1)
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= self.rows):
            raise IndexError(f"n-gram row outside the table of {self.rows} rows")
        return self.lookup(mx.array(rows))


def open_ngram(model_dir: str, prefix: str, dims: int):
    """The reader for one table: the mapped table, or the checkpoint's own
    shards with a host gather (MAXMLX_QWEN4_NGRAM=host, or when the table
    cannot be mapped)."""
    store = NGramStore(model_dir, prefix, dims)
    if os.environ.get("MAXMLX_QWEN4_NGRAM", "mapped").strip().lower() == "host":
        return store
    from ..ftw_mlx import _cache_dir

    m = re.search(r"layers\.(\d+)\.", prefix)
    name = f"ngram-L{m[1]}" if m else "ngram-" + re.sub(r"[^A-Za-z0-9]+", "_", prefix).strip("_")
    try:
        return MappedNGramTable.open(store, _cache_dir(model_dir), name)
    except (OSError, ValueError) as exc:
        logger.warning(f"n-gram table: not mapped ({exc}); reading the shards on the host")
        return store
