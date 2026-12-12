"""Can the context cache of Qwen4-35B-A3B be held compressed, losslessly, with only the needed part unpacked?

Two facts decide it, and this script measures both on real weights:

1. How far a fast lossless coder shrinks the attention keys and values (bf16). A bf16 value has 1 sign bit, 8
   exponent bits and 7 mantissa bits; for values of one scale the sign and the exponent carry about 3.5 bits of
   information, so an entropy coder on them should reach about 1.5x while a pure LZ coder should not.
2. How much the indexer's choice of key blocks changes from one token to the next. A query reads 512 blocks of 4
   keys in each attention layer; only blocks it did not read a moment ago would have to be unpacked.

    capture   the first N layers of the model (real weights) prefill a text in the worker's own chunks; writes the
              keys and values of the attention layers among them, and every query's chosen blocks
    analyze   no model: entropies, real codecs (macOS libcompression, zlib) with their rates, and the block statistics
    huffman   no model: the coder of archs/qwen4_kvpack.py on the captured keys and values (packed size, rates of
              its kernels, reads of single blocks alone and as a link of a chain of dependent work)
    selftest  the analysis on synthetic normal values (checks the 1.5x expectation and the codec round trips)

    WD_MIN_FREE=1.5 MLX_MAX_OPS_PER_BUFFER=400 MLX_MAX_MB_PER_BUFFER=1024 PYTHONPATH=python .venv/bin/python -u \
        benchmarks/qwen4_kv_compress.py capture <pack dir> --out <dir> [--layers 8] [--tokens 40960]
    .venv/bin/python -u benchmarks/qwen4_kv_compress.py analyze --out <dir>
    PYTHONPATH=python .venv/bin/python -u benchmarks/qwen4_kv_compress.py huffman --out <dir> [--spans 4,64,256]

The first N layers give the exact keys, values and choices of their attention layers: a layer reads only the layers
below it. The chosen blocks are those of a text the model reads (prefill queries); a query's choice does not depend
on how many queries share its forward.
"""
import argparse
import ctypes
import ctypes.util
import glob
import heapq
import json
import os
import subprocess
import sys
import time
import zlib

import numpy as np

GIB = float(1 << 30)
UNPICKED = 0xFFFFFFFF  # block ids are uint32: a context past 262,144 tokens has more than 65,536 blocks


# -- capture ---------------------------------------------------------------------------------------------------------


def capture(args) -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from types import SimpleNamespace  # noqa: F401

    from bench_mlx_decode import Watchdog, vm_gb

    wd = Watchdog(float(os.environ.get("WD_MIN_FREE", "1.5")), 26.0)
    wd.start()

    import mlx.core as mx

    import maxmlx.mlx_backend.archs.qwen4_moe as arch
    from maxmlx.mlx_backend import decode_fusion, ftw_mlx, prefill_gemm, verify_qmm
    from maxmlx.mlx_backend.worker import MlxScheduler
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    def gpu() -> str:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
        i = out.find('"Device Utilization %"=')
        return out[i + 23 : i + 27].split(",")[0].split("}")[0] if i >= 0 else "?"

    os.makedirs(args.out, exist_ok=True)
    mx.set_cache_limit(int(args.cache_gb * (1 << 30)))
    print("GPU utilization before the load: %s%% | wired %.1f GB, available %.1f GB" % (gpu(), *vm_gb()), flush=True)
    d = os.path.abspath(args.model)
    model, tok = load(d, lazy=True)
    ftw_mlx.attach_mapped_experts(model, d)
    text_model = getattr(model, "language_model", model)
    inner = text_model.model
    total = len(inner.layers)
    # The layers above are never built into a graph: their weights stay on the disk.
    inner.layers = inner.layers[: args.layers]
    mx.eval(model.parameters())
    verify_qmm.install()
    decode_fusion.install(model)
    prefill_gemm.install()
    attention = [i for i, layer in enumerate(inner.layers) if layer.layer_type == "full_attention"]
    print("layers 0..%d of %d, attention layers %s" % (args.layers - 1, total, attention), flush=True)

    # Every prefill query's chosen blocks, as the indexer returns them.
    of_indexer = {id(inner.layers[i].self_attn.indexer): i for i in attention}
    chosen = []
    original = arch.QSAIndexer.__call__

    def call(self, x, cache=None):
        selection = original(self, x, cache)
        if selection is not None and x.shape[1] > 1 and id(self) in of_indexer:
            chosen.append((of_indexer[id(self)], int(cache.offset), selection))
        return selection

    arch.QSAIndexer.__call__ = call

    s = MlxScheduler.__new__(MlxScheduler)
    s._mx, s.model, s.draft, s.offload_state = mx, model, None, None
    s.eos_token_ids, s.prefix_store = frozenset(), None

    patterns = [p for p in args.text.split(",") if p] or [
        "python/maxmlx/mlx_backend/*.py", "python/maxmlx/mlx_backend/archs/*.py", "python/maxmlx/server/*.py"]
    files = []
    for pattern in patterns:  # in the order given
        files += [f for f in sorted(glob.glob(pattern, recursive=True)) if os.path.isfile(f) and f not in files]
    text = ""
    for f in files:
        text += open(f, errors="replace").read() + "\n"
        if len(text) > 8 * (args.tokens + 4096):
            break
    ids = [int(i) for i in tok.encode(text)]
    print("text: %d files, %d tokens" % (len(files), len(ids)), flush=True)
    tokens = min(args.tokens, (len(ids) - 1) // args.chunk * args.chunk)

    cache = make_prompt_cache(model)
    s._prefill_into(make_prompt_cache(model), ids[:9], 0, on_hidden=lambda h, a, b: None)  # warm outside the numbers
    del chosen[:]
    r = inner.layers[attention[0]].self_attn.indexer.compress_ratio
    rows, pos = [], 0
    print("columns: tokens in the cache | s of the chunk | working memory GiB (MLX peak - active before) | wired GB | available GB", flush=True)
    while pos + args.chunk <= tokens:
        mx.synchronize()
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        s._prefill_into(cache, ids[: pos + args.chunk + 1], pos, on_hidden=lambda h, a, b: None)
        dt = time.perf_counter() - t0
        work = (mx.get_peak_memory() - before) / GIB
        for layer, kv_len, (tk, valid) in chosen:
            if kv_len < args.sel_from:
                continue
            k = tk.shape[-1] // r - 1
            blocks = mx.where(valid[0, :, : k * r : r], (tk[0, :, : k * r : r] // r).astype(mx.uint32), mx.array(UNPICKED, mx.uint32))
            np.save(os.path.join(args.out, "sel_L%02d_%06d.npy" % (layer, kv_len)), np.array(blocks.astype(mx.uint32)))
        del chosen[:]
        pos += args.chunk
        wired, avail = vm_gb()
        rows.append({"tokens": pos, "seconds": dt, "work_gib": work, "wired_gb": wired, "available_gb": avail})
        print("%7d | %6.2f s | %5.2f GiB | wired %.1f | available %.1f" % (pos, dt, work, wired, avail), flush=True)
        if avail <= args.stop_available or wired >= args.stop_wired:
            print("STOP: available %.1f GB (limit %.1f) or wired %.1f GB (limit %.1f)" % (avail, args.stop_available, wired, args.stop_wired), flush=True)
            break

    sizes = {}
    for i in attention:
        kv, idx = cache[i].caches[0], cache[i].caches[1]
        n = int(kv.offset)
        parts = [("K", kv.keys[0, :, :n]), ("V", kv.values[0, :, :n])]
        if isinstance(idx, arch.QSAIndexerCache):  # block keys and the newest raw keys
            blocks, tail = idx.state
            parts += [("IB", blocks[0]), ("IT", tail[0])]
            held = idx.nbytes
        else:  # token rows: raw keys, and the block key at each block's last row
            parts += [("IK", idx.keys[0, 0, :n]), ("IV", idx.values[0, 0, :n])]
            held = idx.keys[..., :n, :].nbytes + idx.values[..., :n, :].nbytes
        sizes[i] = {"kv": kv.keys[..., :n, :].nbytes + kv.values[..., :n, :].nbytes, "indexer": held,
                    "indexer_cache": type(idx).__name__}
        print("layer %d at %d tokens: keys and values %.1f B a token, indexer cache (%s) %.1f B a token" % (
            i, n, sizes[i]["kv"] / n, type(idx).__name__, held / n), flush=True)
        for name, a in parts if not args.no_kv else []:
            assert a.dtype == mx.bfloat16, a.dtype
            np.save(os.path.join(args.out, "%s_L%02d.npy" % (name, i)), np.array(a.view(mx.uint16)))
    meta = {"model": d, "layers": args.layers, "attention": attention, "tokens": pos, "chunk": args.chunk, "ratio": int(r),
            "budget": int(inner.layers[attention[0]].self_attn.indexer.token_budget), "files": len(files), "chunks": rows,
            "cache_bytes": sizes}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    wd.stop.set()
    print("peak wired %.1f GB, min available %.2f GB over the run | GPU %s%%" % (wd.peak_wired, wd.min_free, gpu()), flush=True)


# -- codecs ----------------------------------------------------------------------------------------------------------

_LIB = None
_ALGOS = {"lz4": 0x100, "lzfse": 0x801, "zlib-5 (Apple)": 0x205}


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(ctypes.util.find_library("compression") or "libcompression.dylib")
        for fn in (_LIB.compression_encode_buffer, _LIB.compression_decode_buffer):
            fn.restype = ctypes.c_size_t
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
    return _LIB


def _apple(algo: int):
    def enc(src: bytes) -> bytes:
        dst = ctypes.create_string_buffer(len(src) + len(src) // 8 + 65536)
        n = _lib().compression_encode_buffer(dst, len(dst), src, len(src), None, algo)
        if n == 0:
            raise RuntimeError("the encoder gave nothing")
        return dst.raw[:n]

    def dec(blob: bytes, size: int) -> bytes:
        dst = ctypes.create_string_buffer(size)
        n = _lib().compression_decode_buffer(dst, size, blob, len(blob), None, algo)
        return dst.raw[:n]

    return enc, dec


def codecs():
    out = {name: _apple(algo) for name, algo in _ALGOS.items()}
    out["zlib-1"] = (lambda b: zlib.compress(b, 1), lambda blob, size: zlib.decompress(blob))
    return out


# -- layouts of a [heads, tokens, dims] uint16 tensor ----------------------------------------------------------------


def planes(a: np.ndarray) -> bytes:
    """The high bytes, then the low bytes (a byte shuffle)."""
    return (a >> 8).astype(np.uint8).tobytes() + (a & 0xFF).astype(np.uint8).tobytes()


def layouts(a: np.ndarray, names):
    """(name, bytes) one at a time: a large tensor's layouts do not fit side by side."""
    by_token = a.transpose(1, 0, 2)  # as the cache grows: token, head, dim
    for name in names:
        if name == "as stored":
            yield name, np.ascontiguousarray(by_token).tobytes()
        elif name == "byte planes":
            yield name, planes(np.ascontiguousarray(by_token))
        elif name == "byte planes, by dimension":  # each dimension's values over the tokens
            yield name, planes(np.ascontiguousarray(a.transpose(0, 2, 1)))
        elif name == "byte planes, xor with the token before":  # bit for bit reversible
            xor = np.ascontiguousarray(by_token)
            xor[1:] ^= by_token[:-1]
            yield name, planes(xor)


ALL_LAYOUTS = ("as stored", "byte planes", "byte planes, by dimension", "byte planes, xor with the token before")


# -- entropies and a static Huffman code -----------------------------------------------------------------------------


def entropy(counts: np.ndarray) -> float:
    """Bits a symbol under the counts' own distribution."""
    c = counts[counts > 0].astype(np.float64)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_bits(counts: np.ndarray) -> float:
    """Total bits of the symbols under a Huffman code built from their counts."""
    heap = [(int(c), i) for i, c in enumerate(counts) if c > 0]
    if len(heap) < 2:
        return float(sum(c for c, _ in heap))
    heapq.heapify(heap)
    total, tie = 0, len(counts)
    while len(heap) > 1:
        a, _ = heapq.heappop(heap)
        b, _ = heapq.heappop(heap)
        total += a + b  # every merge adds one bit to all symbols below it
        heapq.heappush(heap, (a + b, tie))
        tie += 1
    return float(total)


def hist(values: np.ndarray, size: int, step: int = 1 << 24) -> np.ndarray:
    flat = values.reshape(-1)
    out = np.zeros(size, dtype=np.int64)
    for i in range(0, flat.size, step):
        out += np.bincount(flat[i : i + step].astype(np.int64), minlength=size)
    return out


def column_hists(sym: np.ndarray, size: int, group: int = 32):
    """The counts of each column's symbols (head x dim), a few columns at a time; `sym` is [heads, tokens, dims]."""
    for head in range(sym.shape[0]):
        cols = sym[head].T  # [dims, tokens]
        for d0 in range(0, cols.shape[0], group):
            part = cols[d0 : d0 + group].astype(np.int64)
            part += (np.arange(part.shape[0], dtype=np.int64) * size)[:, None]
            yield from np.bincount(part.ravel(), minlength=part.shape[0] * size).reshape(part.shape[0], size)


def bit_budget(a: np.ndarray) -> dict:
    """Bits a value of the tensor under several simple models."""
    n = a.size
    out = {"16-bit symbols, one table": entropy(hist(a, 65536))}
    out["high byte + low byte, one table each"] = entropy(hist(a >> 8, 256)) + entropy(hist(a & 0xFF, 256))
    se, man = a >> 7, a & 0x7F  # sign + exponent, mantissa
    h_man = entropy(hist(man, 128))
    out["sign/exponent + mantissa, one table each"] = entropy(hist(se, 512)) + h_man
    ideal = huff = 0.0
    for counts in column_hists(se, 512):
        ideal += entropy(counts) * counts.sum()
        huff += huffman_bits(counts)
    out["sign/exponent with a table a dimension + mantissa"] = ideal / n + h_man
    # Real code lengths (512 entries a dimension): what a static Huffman coder writes.
    out["Huffman on sign/exponent (tables a dimension), mantissa as 7 raw bits"] = huff / n + 7.0
    return out


def rate(fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t0


def chunked(a: np.ndarray, enc, tokens: int, by_dimension: bool) -> int:
    """Bytes of the tensor packed in independent chunks of `tokens` tokens (what an unpack of a part needs)."""
    by_token = a.transpose(1, 0, 2)
    packed = 0
    for t in range(0, by_token.shape[0], tokens):
        c = by_token[t : t + tokens]
        packed += len(enc(planes(np.ascontiguousarray(c.transpose(1, 2, 0) if by_dimension else c))))
    return packed


def report_tensor(name: str, a: np.ndarray, *, names=None, layout_names=ALL_LAYOUTS, chunk_tokens=(4, 64, 256, 4096)) -> dict:
    raw = a.size * 2
    print("\n%s: %s, %.1f MiB" % (name, "x".join(str(v) for v in a.shape), raw / 2**20), flush=True)
    budget = bit_budget(a)
    for model, bits in budget.items():
        print("    %-72s %5.2f bits a value = %.2fx" % (model, bits, 16.0 / bits), flush=True)
    result = {"huffman": 16.0 / budget["Huffman on sign/exponent (tables a dimension), mantissa as 7 raw bits"]}
    table = codecs()
    names = [n for n in (names or table) if n in table]
    print("    codec, layout: ratio | compress MB/s | unpack MB/s (one thread)", flush=True)
    for lname, data in layouts(a, layout_names):
        for cname in names:
            enc, dec = table[cname]
            blob, t_enc = rate(enc, data)
            back, t_dec = rate(dec, blob, len(data))
            assert back == data, (cname, lname)
            print("    %-16s %-40s %5.2fx | %7.0f | %7.0f" % (
                cname, lname, len(data) / len(blob), len(data) / 2**20 / t_enc, len(data) / 2**20 / t_dec), flush=True)
            del blob, back
        del data
    # Independent chunks: bytes in token order, and each dimension's values together inside the chunk.
    cname = "lzfse" if "lzfse" in names else names[0]
    enc, _ = table[cname]
    for tokens in chunk_tokens:
        if tokens > a.shape[1]:
            continue
        plain = raw / chunked(a, enc, tokens, False)
        by_dim = raw / chunked(a, enc, tokens, True) if tokens >= 64 else float("nan")
        print("    %s, independent chunks of %4d tokens (%7.1f KiB): byte planes %5.2fx, byte planes by dimension %5.2fx" % (
            cname, tokens, tokens * a.shape[0] * a.shape[2] * 2 / 1024, plain, by_dim), flush=True)
        if tokens == 256:
            result["lzfse_256"] = by_dim
    return result


# -- the indexer's choices -------------------------------------------------------------------------------------------


def report_choices(out: str, layer: int, ratio: int, contexts) -> dict:
    files = sorted(glob.glob(os.path.join(out, "sel_L%02d_*.npy" % layer)))
    if not files:
        return {}
    at = {int(os.path.basename(f).split("_")[-1].split(".")[0]): f for f in files}
    if contexts:
        at = {k: at[k] for k in sorted({min(at, key=lambda have: abs(have - want)) for want in contexts})}
    print("\nlayer %d: the blocks a query reads (%d of %d chunks; a block is %d keys)" % (layer, len(at), len(files), ratio), flush=True)
    print("    context | blocks there | read a query | new against the query before: mean, median, p90, max | "
          "not read by any of the last 8 / 64 / 512 queries (mean) | blocks the last 8 / 64 / 512 queries read together | "
          "the whole chunk reads | a block of 64 / 256 queries reads | share within the last 4096 tokens", flush=True)
    last = {}
    for kv_len, f in at.items():
        stored = np.load(f)  # [queries, k]
        unpicked = int(np.iinfo(stored.dtype).max)
        sel = stored.astype(np.int64)
        S = sel.shape[0]
        n_blocks = kv_len // ratio
        if n_blocks > unpicked:
            print("    %7d | skipped: %d blocks do not fit the stored ids (%s)" % (kv_len, n_blocks, stored.dtype), flush=True)
            continue
        bm = np.zeros((S, n_blocks + 1), dtype=bool)
        np.put_along_axis(bm, np.where(sel == unpicked, n_blocks, sel), True, axis=1)
        bm = bm[:, :n_blocks]
        read = bm.sum(axis=1)
        new = (bm[1:] & ~bm[:-1]).sum(axis=1)
        cs = np.concatenate([np.zeros((1, n_blocks), np.int16), np.cumsum(bm, axis=0, dtype=np.int16)])
        miss, hot = [], []
        for w in (8, 64, 512):
            union = (cs[w:S] - cs[: S - w]) > 0  # the w queries before query i, i = w .. S - 1
            miss.append(float((bm[w:] & ~union).sum(axis=1).mean()))
            hot.append(float(union.sum(axis=1).mean()))
            del union
        parts = [float(np.mean([bm[s0 : s0 + q].any(axis=0).sum() for s0 in range(0, S, q)])) for q in (64, 256)]
        # The first key of a block against the query's position.
        pos = (kv_len - S + np.arange(S))[:, None]
        near = ((sel != unpicked) & (pos - sel * ratio <= 4096)).sum() / max(1, (sel != unpicked).sum())
        whole = int(bm.any(axis=0).sum())
        print("    %7d | %6d | %5.0f | %5.1f %4.0f %4.0f %4d | %5.1f %5.1f %5.1f | %5.0f %5.0f %5.0f | %5d (%.0f%%) | %5.0f %5.0f | %.0f%%" % (
            kv_len, n_blocks, read.mean(), new.mean(), np.median(new), np.percentile(new, 90), new.max(),
            miss[0], miss[1], miss[2], hot[0], hot[1], hot[2], whole, 100.0 * whole / n_blocks,
            parts[0], parts[1], 100.0 * near), flush=True)
        last = {"context": kv_len, "hot512": hot[2], "miss512": miss[2], "hot64": hot[1], "miss64": miss[1], "chunk": whole}
        del bm, cs
    return last


def analyze(args) -> None:
    meta = json.load(open(os.path.join(args.out, "meta.json")))
    ratio, tokens = meta["ratio"], meta["tokens"]
    print("captured: %d tokens, layers 0..%d, attention layers %s, indexer budget %d, ratio %d" % (
        tokens, meta["layers"] - 1, meta["attention"], meta["budget"], ratio), flush=True)
    names = [n for n in args.codecs.split(",") if n]
    lay = [n for n in ALL_LAYOUTS if not args.lean or n in ("byte planes", "byte planes, by dimension")]
    packs, hots = [], []
    for layer in meta["attention"]:
        for name in ("K", "V"):
            a = np.load(os.path.join(args.out, "%s_L%02d.npy" % (name, layer)))
            packs.append(report_tensor("layer %d %s" % (layer, name), a, names=names, layout_names=lay,
                                       chunk_tokens=(256, 1024) if args.lean else (4, 64, 256, 4096)))
            del a
        if not args.lean and os.path.exists(os.path.join(args.out, "IK_L%02d.npy" % layer)):
            ik = np.load(os.path.join(args.out, "IK_L%02d.npy" % layer))[None]
            iv = np.load(os.path.join(args.out, "IV_L%02d.npy" % layer))[None, ratio - 1 :: ratio]
            report_tensor("layer %d indexer raw keys" % layer, ik, names=names, chunk_tokens=(256,))
            report_tensor("layer %d indexer block keys" % layer, iv, names=names, chunk_tokens=(256,))
    contexts = [int(c) for c in args.contexts.split(",") if c]
    for layer in meta["attention"]:
        hots.append(report_choices(args.out, layer, ratio, contexts))

    # Does the context fit? Ten attention layers like the measured ones (an assumption for the layers not captured).
    kv = np.load(os.path.join(args.out, "K_L%02d.npy" % meta["attention"][0]), mmap_mode="r")
    heads, _, dims = kv.shape
    kv_bytes = heads * dims * 2 * 2  # keys and values of a token in one layer
    first = meta["attention"][0]
    name = next(n for n in ("IK", "IB") if os.path.exists(os.path.join(args.out, "%s_L%02d.npy" % (n, first))))
    block_key = np.load(os.path.join(args.out, "%s_L%02d.npy" % (name, first)), mmap_mode="r").shape[-1] * 2 / ratio
    hot_blocks = float(np.mean([h["hot512"] for h in hots if h]))
    layers, fixed, budget = 10, 61.5 * 2**20, args.budget_gb * 1e9
    print("\ndoes it fit? %d attention layers as the measured ones; a token's keys and values %d B a layer; block keys %.0f B a "
          "token a layer (the indexer cache cut to what is read); hot set = the blocks of the last 512 queries at %d tokens: "
          "%.0f blocks = %.0f tokens a layer; fixed states %.1f MiB; budget %.1f GB" % (
              layers, kv_bytes, block_key, hots[0]["context"], hot_blocks, hot_blocks * ratio, fixed / 2**20, args.budget_gb), flush=True)
    for label, key in (("own Huffman code (computed code lengths)", "huffman"), ("LZFSE, chunks of 256 tokens (real)", "lzfse_256")):
        c = float(np.mean([p[key] for p in packs]))
        per_token = layers * (kv_bytes / c + block_key)
        hot = layers * hot_blocks * ratio * kv_bytes * (1 - 1 / c)
        total = tokens * per_token + hot + fixed
        fits = (budget - hot - fixed) / per_token
        print("    %-44s %.2fx | %5.2f KB a token | hot set unpacked +%.2f GB | %d tokens take %.2f GB | the budget holds %.0f tokens" % (
            label, c, per_token / 1e3, hot / 1e9, tokens, total / 1e9, fits), flush=True)
    plain = layers * (kv_bytes + 2 * block_key * ratio)
    print("    %-44s       | %5.2f KB a token |                           | %d tokens take %.2f GB | the budget holds %.0f tokens" % (
        "as the cache is today", plain / 1e3, tokens, (tokens * plain + fixed) / 1e9, (budget - fixed) / plain), flush=True)


def huffman(args) -> None:
    """The coder of archs/qwen4_kvpack.py on the captured keys and values: the packed size with tables from
    a sample of the first tokens, the rates of the Metal kernels, and reads of single blocks: alone, and as a
    link of a chain of dependent work (what a decode pays for a read), beside the gather of the same blocks
    from the unpacked tensor."""
    import mlx.core as mx

    from maxmlx.mlx_backend.archs import qwen4_kvpack as kv

    def timed(fn):
        mx.synchronize()
        t0 = time.perf_counter()
        out = fn()
        mx.eval(*out) if isinstance(out, tuple) else mx.eval(out)
        mx.synchronize()
        return out, time.perf_counter() - t0

    def link_ms(read, ids, links=20, reps=12):
        """What a read adds to a chain: reads that each wait for the one before, less the same chain without reads."""
        def chain(fn):
            out, i = mx.zeros((1,), dtype=mx.uint16), ids
            for _ in range(links):
                i = i + (out.reshape(-1)[:1].astype(mx.uint32) & 0)
                out = i if fn is None else fn(i)
            return out

        def median(fn):
            return float(np.median([timed(lambda: chain(fn))[1] for _ in range(reps)][2:]))

        return (median(read) - median(None)) / links * 1e3

    def reads(x, packed, tables, span, counts):
        grid = x.reshape(x.shape[0], -1, span * x.shape[2]) if x.shape[1] % span == 0 else None
        for n in counts:
            if n > packed.blocks:
                continue
            ids = mx.array(np.sort(rng.choice(packed.blocks, n, replace=False)).astype(np.uint32))
            alone = min(timed(lambda: kv.unpack(packed, tables, ids))[1] for _ in range(5))
            link = link_ms(lambda i: kv.unpack(packed, tables, i).view(mx.uint16), ids)
            part = kv.unpack(packed, tables, ids).view(mx.uint16)
            if grid is None:
                gather, same = float("nan"), "not checked"
            else:
                gather = link_ms(lambda i: mx.take(grid, i, axis=1), ids)
                same = bool(mx.array_equal(part, mx.take(grid, ids, axis=1).reshape(part.shape)).item())
            print("        read of %5d blocks (%5.2f MiB unpacked): alone %5.2f ms | a link of a chain %6.3f ms "
                  "(the gather from the unpacked tensor %6.3f ms) | bit-equal %s" % (
                      n, n * span * x.shape[0] * x.shape[2] * 2 / 2**20, alone * 1e3, link, gather, same), flush=True)

    meta = json.load(open(os.path.join(args.out, "meta.json")))
    samples = [int(v) for v in args.samples.split(",") if v]
    spans = [int(v) for v in args.spans.split(",") if v]
    rng = np.random.default_rng(0)
    ratios = []
    for layer in meta["attention"]:
        both = {}
        for name in ("K", "V"):
            a = np.load(os.path.join(args.out, "%s_L%02d.npy" % (name, layer)))
            tokens, raw = a.shape[1], a.nbytes
            print("\nlayer %d %s: %s, %.1f MiB" % (layer, name, "x".join(str(v) for v in a.shape), raw / 2**20), flush=True)
            counts = kv.symbol_counts(a)
            tables = None
            for sample in samples + [tokens]:
                t0 = time.perf_counter()
                fitted = kv.fit(a[:, :sample])
                dt = time.perf_counter() - t0
                bits = fitted.bits(counts)
                print("    tables from the first %7d tokens (%.2f s, %.2f MiB): %.3f bits a value = %.3fx (no stream padding)" % (
                    min(sample, tokens), dt, fitted.nbytes / 2**20, bits / a.size, 16.0 * a.size / bits), flush=True)
                if sample == args.sample:
                    tables = fitted
            x = mx.array(a)
            mx.eval(x)
            both[name] = (x, tables)
            for span in spans:
                for attempt in range(2):  # the first builds the kernels
                    packed, t_pack = timed(lambda: (lambda p: (p.words, p.starts, p))(kv.pack(x, tables, span))[:2])
                    packed = kv.pack(x, tables, span)
                    mx.eval(packed.words, packed.starts)
                    out, t_unpack = timed(lambda: kv.unpack(packed, tables))
                exact = bool(mx.array_equal(out.view(mx.uint16), x).item())
                ratio = raw / packed.nbytes
                print("    span %4d tokens in %2d parts, tables of %d tokens: %.1f MiB = %.3fx | pack %6.0f MiB/s | "
                      "unpack %6.0f MiB/s | bit-equal %s" % (
                          span, packed.parts, args.sample, packed.nbytes / 2**20, ratio, raw / 2**20 / t_pack,
                          raw / 2**20 / t_unpack, exact), flush=True)
                if span == spans[0]:
                    ratios.append(ratio)
                    reads(x, packed, tables, span, (8, 64, 512, 4096))
                del packed, out
            del x
            mx.clear_cache()
        # A layer's keys and values as one tensor: one read gives both.
        x = mx.concatenate([both["K"][0], both["V"][0]], axis=0)
        tables = kv.joined(both["K"][1], both["V"][1])
        packed = kv.pack(x, tables, spans[0])
        mx.eval(x, packed.words, packed.starts)
        print("    layer %d, keys and values in one tensor, span %d in %d parts: %.1f MiB = %.3fx" % (
            layer, spans[0], packed.parts, packed.nbytes / 2**20, packed.raw_nbytes / packed.nbytes), flush=True)
        reads(x, packed, tables, spans[0], (8, 64, 512))
        del both, x, packed
        mx.clear_cache()
    print("\nmean packed ratio at span %d with tables of %d tokens: %.3fx" % (spans[0], args.sample, float(np.mean(ratios))))


def selftest(args) -> None:
    """Normal values of one scale in bf16: the expectation is about 10.4 bits a value."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 16384, 256), dtype=np.float32)
    bits = x.view(np.uint32)
    bf16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
    report_tensor("synthetic normal values", bf16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("model")
    c.add_argument("--out", required=True)
    c.add_argument("--layers", type=int, default=8)
    c.add_argument("--tokens", type=int, default=40960)
    c.add_argument("--chunk", type=int, default=2048)
    c.add_argument("--text", default="", help="globs of text files (comma-separated, ** allowed) instead of the default sources")
    c.add_argument("--cache-gb", type=float, default=0.5, help="MLX's buffer cache limit for the run")
    c.add_argument("--stop-available", type=float, default=2.5)
    c.add_argument("--stop-wired", type=float, default=24.0)
    c.add_argument("--sel-from", type=int, default=0, help="write the chosen blocks only from this cache length on")
    c.add_argument("--no-kv", action="store_true", help="do not write the keys and values (a repeat for the choices)")
    a = sub.add_parser("analyze")
    a.add_argument("--out", required=True)
    a.add_argument("--codecs", default="lz4,lzfse,zlib-5 (Apple),zlib-1")
    a.add_argument("--lean", action="store_true", help="a large capture: two layouts, no indexer tensors")
    a.add_argument("--contexts", default="", help="context lengths whose chunks are analyzed (nearest; default all)")
    a.add_argument("--budget-gb", type=float, default=5.1, help="memory for the context (GB)")
    h = sub.add_parser("huffman")
    h.add_argument("--out", required=True)
    h.add_argument("--samples", default="2048,8192,32768", help="sample sizes (tokens) whose tables are compared")
    h.add_argument("--sample", type=int, default=8192, help="the sample whose tables pack (one of --samples)")
    h.add_argument("--spans", default="4,64,256", help="tokens a stream; block reads use the first")
    sub.add_parser("selftest")
    args = ap.parse_args()
    {"capture": capture, "analyze": analyze, "huffman": huffman, "selftest": selftest}[args.cmd](args)
