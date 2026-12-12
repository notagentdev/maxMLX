<div align="center">

# maxMLX

**Serve MoE models bigger than your memory — on the Mac you already own.**

An Apple-silicon-first fork of [FlashML's FreeToken](https://github.com/FlashML-org/FreeToken):
maximum tokens out of minimum memory, through OpenAI- and Anthropic-compatible APIs.

</div>

## What it is

maxMLX is a local inference server for Apple silicon, built on
[MLX](https://github.com/ml-explore/mlx). Its core is serving
Mixture-of-Experts models whose weights do not fit the memory you want to give
them: the dense core stays resident, and the routed experts come either from a
zero-copy memory-mapped store (when the model fits, at resident-kernel speed)
or from a hard-budgeted slot cache backed by direct SSD reads (when it does
not).

Around that it ships speculative decoding with exact rejection sampling,
hand-written Metal decode kernels, a prefix cache that survives restarts, a
web console with chat, and image and video generation in the same chat.

## Measured

32 GB M1 Max, through the real HTTP serving path unless noted:

| Model | Memory | Decode |
|---|---|---|
| DeepSeek-V4-Flash 2-bit (304 B, 86 GiB checkpoint) | **13 GiB** hard budget | ~3.3 tok/s |
| Qwen3-Coder-Next-**80B**-A3B 4-bit (42 GiB checkpoint) | **10 GiB** hard budget | 7.4–10 tok/s |
| Qwen3-Coder-Next-80B-A3B 4-bit | **3.4 GiB** hard budget | ~5 tok/s |
| Ornith-1.5-**35B**-A3B 4-bit (18 GiB checkpoint) | 1.3 GiB owned + page cache | 75–77 tok/s |
| Ornith-1.5-35B-A3B + its native MTP head (k=2) | + 1.7 GiB head | **109–111 tok/s** English/math, 75–80 German chat |
| Qwen4-**35B**-A3B 4-bit (`qwen4_moe`, 33 GiB checkpoint) | 18.4 GiB resident, 16.9 GiB of it the file-backed expert store | **76–77 tok/s**, 80.9–82.8 in-process; context cache 21 KB a token |
| Recursive **Flint 40B**-A2.5B, 3-bit experts (17.8 GB checkpoint) | resident | **94 tok/s**, 83 at 4k context, 67 at 16k (in-process) |
| Qwen3.8-**27B** dense hybrid + native MTP head (k=3) | 14 GiB resident | 32–35 tok/s English/math, 24–27 German chat; two streams ~40 tok/s aggregate |
| MiMo-V2.6-Qwen-**9B**-MTPLX 6-bit + its MTP head (k=3) | 8.5 GiB resident | **70–74 tok/s** English/math, ~43 German chat |
| Qwen3.8-Flash-Next **Niwaki-99B**-A5B 3-bit (`qwen4_exp`, 34 GiB checkpoint) | ~3.5 GiB owned + page cache | 17 tok/s, prefill 277 tok/s (spike path) |

Notes on the rows:

- **80B and DeepSeek** are the point of the project: a checkpoint 1.3× and
  2.7× the machine's RAM, serving usable tokens. The 80B range is a cold
  server (7.4 tok/s right after start) against a warm one (~10 tok/s once the
  slot cache has settled). Both rows predate 2026-09-02 and were taken under
  a background-QoS clamp, so read them as lower bounds.
- **Speculative rows** draft with the checkpoint's own multi-token-prediction
  head. Acceptance depends on the text: on Ornith at k=2 ~2.7 tokens per
  verify on English/math, ~1.9 on free-form German chat.
- **Qwen4-35B-A3B** (`lesa80/Qwen4-35B-A3B-MLX-Q4`, measured 2026-12-06 to
  2026-12-10) is the model current work targets: 40 layers of three gated
  delta nets and one sparse attention layer, four hyper-connection streams,
  and a hashed n-gram embedding whose 11.9 GiB table stays in a mapped file.
  Plain decode went from 57.9 to 80.9–82.8 tok/s in-process (79.5 on new
  text, 76–77 served). Its MTP head and a DFlash2 block drafter are supported
  but off by default: on this machine they do not reliably beat the plain
  decode. It is served as text only (the vision tower is not loaded), and it
  is not in the architecture registry yet (see Quick start).
- **Flint** was measured in-process on 2026-10-22, not through HTTP.
  Speculation does not pay on Flint (no MTP head; each extra verify row costs
  ~6–7 ms).
- **Niwaki** is a preview architecture mlx-lm cannot load:
  `benchmarks/qwen4_exp/` runs mlx-vlm's implementation with maxMLX's stores
  attached behind a small OpenAI-style server. Integration into `mt serve` is
  not done.

> An informal comparison, not a benchmark: in LM Studio on the same machine
> the 35B served about 10 tok/s slower, and the 42 GiB 80B could not be
> loaded at all, because resident-only runtimes need the whole model inside
> Metal's working-set limit.

## What's in it

**Serving modes** ([docs/mlx.md](docs/mlx.md))
- *Resident*: plain mlx-lm execution, the whole model in memory.
- *Mapped expert store* (`--moe-backend offload`): experts repacked once into a
  page-aligned store and mapped read-only into MLX, zero copies, residency
  managed by the OS.
- *Expert slot cache* (`--moe-cache-size` / `-rate` / `-auto`): a hard budget
  of expert slots, misses read from the SSD, resizable live from the console or
  `/admin/cache/rebuild`. Decode speculates on residency and redoes a step
  only on a miss.
- *Per-expert residency* (`MAXMLX_MLX_EXPERT_RESIDENCY=expert`, opt-in): only
  experts actually routed become resident. Slower, but flat under memory
  pressure.

**Speculative decoding**
- Native MTP heads (`--draft-model mtp`) or a separate draft model, verified
  with distribution-exact rejection sampling. The output distribution is the
  model's own.
- Prompt lookup drafts (`MAXMLX_MLX_LOOKUP=1`) for edits and quoted input.
- Qwen4-35B-A3B: its MTP head, or a DFlash2 block drafter
  (`--draft-model <draft dir>`), with verify windows of up to 8 rows.

**Decode kernels** (Metal, via `mx.fast.metal_kernel`)
- Whole-MoE verify kernels for Qwen3.5-family A3B models: router, top-8,
  gate/up, SwiGLU, down and shared expert in four launches per layer.
- Small-M quantized matmul for 2–4-row verify windows (4- and 6-bit).
- Flint: fp32-accumulating router matvec and a two-launch routed-expert kernel
  (3- and 4-bit).
- Qwen4-35B-A3B: kernels for the hyper-connection mix, the gated-delta-net
  step and the MoE router of a decode row, and the small-M kernel for verify
  windows of 5–8 rows (8 rows 61 → 45 ms).
- Long context: a tail KV cache plus a split-K attention kernel, so decode
  no longer copies the whole KV buffer every token (Flint 16k 45 → 67 tok/s;
  Ornith's attention layers 5.7 → 2.6 ms per token at 16k, synthetic).

**Long context on Qwen4-35B-A3B** (sparse attention: a query reads 512 blocks
of 4 tokens, chosen by an indexer)
- The prefill evaluates its attention in blocks. One layer's working memory
  for a 2048-token chunk stays at 0.36–0.93 GiB up to 262k tokens of context
  (the model's sizes, random weights); before, the gather path held about
  10 GiB from 32k tokens on.
- The indexer's cache holds what the indexer reads: one key per block and the
  newest raw keys, 65 B instead of 512 B a token a layer, with the same
  choices bit for bit. The context cache takes 21 KB a token (was 25.6):
  100k tokens of context cost 2.1 GB.
- Measured on the full model up to 32.8k tokens (prefill 213–244 tok/s to 16k,
  180–207 at 24k–32k) and on its first 8 layers up to 350k tokens. The full
  model past 32.8k is not measured yet.
- Not wired in yet: a lossless coder for the cached bf16 keys and values
  (`archs/qwen4_kvpack.py`: a Huffman table per column for sign and exponent,
  the mantissa as it is, Metal kernels that read single blocks). On real keys
  and values it packs 1.47×, exact for every bit pattern. The cache that
  would hold packed blocks is not built.

**Server**
- OpenAI- and Anthropic-compatible APIs with streaming, tools and reasoning
  parsers. Claude Code, Codex and other agents connect directly
  (`mt launch claude`).
- Structured output: `response_format` JSON schemas decoded under a grammar
  (`pip install 'maxmlx[grammar]'`).
- Continuous batching, and a prefix cache with an SSD tier that survives
  restarts (an agent's 9k-token system prompt restores in ~0.5 s). The SSD
  tier does not store Qwen4's cache layout yet; its in-memory prefix cache
  works.

**Web console** at `http://localhost:1919/`
- Dashboard with live throughput, memory and request log.
- Settings, saved per model to `~/.maxmlx/settings.json`.
- Chat with conversation list, branches, regenerate, reasoning view and
  system-prompt profiles.
- Model switch on the same port, and a downloader for Hugging Face and
  ModelScope.

**Images and video in the chat**
- Images with FLUX.2 Klein through [mflux](https://github.com/filipstrand/mflux)
  (`pip install -e .[images]`): ~30 s for 1024² on the M1 Max, reference
  images supported, also on `POST /v1/images/generations`.
- Short clips with sound through LTX-2.x
  ([ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx)), as background jobs.
- Both run in worker processes of their own that exit when idle and return
  their memory to the language model.

**Command line**
- `mt serve`: the server.
- `mt shell`: chat in the terminal, attached or self-serving.
- `mt ctl`: health, stats and request log of a running server, live cache resize.
- `mt launch <agent>`: configure and start a coding agent against it.
- `mt daemon`: a torch-free supervisor that keeps `mt serve` running
  ([design](python/maxmlx/daemon/README.md)).

## Hardware reality

Do not expect a CUDA engine's throughput from a Mac. The ceiling is the
hardware, and most of the software headroom is already spent.

- **Bandwidth is the wall.** Unified memory moves ~100–400 GB/s (Air → Max),
  a desktop GPU 1–2 TB/s. The offload source here is the SSD (~3–7 GB/s).
  On the 80B the expert reads alone cost ~60 ms per token.
- **Most CUDA tricks do not port.** Under MLX, file I/O cannot be issued from
  inside the lazy graph and every routing decision costs a host sync. The
  substitutes we tried, and the ones that lost, are in
  [docs/mlx.md](docs/mlx.md).
- **What the Mac does have** is unified memory: file-backed weights can be
  mapped zero-copy and their residency is elastic. That only holds for a
  read-only shared mapping. A copy-on-write mapping (0.2.1 and earlier)
  turned the store into ~17 GiB of anonymous memory: 13.6 s first-request
  TTFT instead of 0.3 s.
- **No lossy shortcuts.** Speedups that change the output, such as skipping
  low-weight experts, are measured and left out. Speculation is
  distribution-exact.

## Quick start

```bash
git clone https://github.com/notagentdev/maxMLX.git && cd maxMLX
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# a model that fits: zero-copy mapped experts, resident speed
mt serve --model ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit --moe-backend offload

# a model that does NOT fit: hard memory budget via the expert slot cache
mt serve --model mlx-community/Qwen3-Coder-Next-4bit \
    --moe-backend offload --moe-cache-rate 0.2

# speculative decoding from the checkpoint's own MTP head
mt serve --model ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit --moe-backend offload \
    --draft-model mtp --draft-tokens 2

# Qwen4-35B-A3B from a local copy of lesa80/Qwen4-35B-A3B-MLX-Q4
# (not in the architecture registry yet: pre-import its module)
MAXMLX_MLX_PREIMPORT=maxmlx.mlx_backend.archs.qwen4_moe \
    mt serve --model-path downloads/Qwen4-35B-A3B-MLX-Q4 --moe-backend offload \
    --reasoning-parser qwen3
```

Then open `http://localhost:1919/`, or point any OpenAI or Anthropic client at
it.

**Start the server from a regular shell**, not from a background launcher.
macOS clamps a background task's Metal threads, the clamp is inherited, and it
halved batched decode in our measurement.

## Documentation

| | |
|---|---|
| [docs/install.md](docs/install.md) | requirements and install |
| [docs/quickstart.md](docs/quickstart.md) | first server, first request, terminal chat, coding agents |
| [docs/cli.md](docs/cli.md) | every `mt` command and flag |
| [docs/models.md](docs/models.md) | checkpoints measured here, serving modes |
| [docs/mlx.md](docs/mlx.md) | the full macOS guide: modes, console, images, video, benchmarks, negative results |
| [benchmarks/README.md](benchmarks/README.md) | benchmark scripts |
| [tests/README.md](tests/README.md) | the test suite |
| [CHANGELOG.md](CHANGELOG.md) | changes per release |

maxMLX is Apple-silicon only. The upstream CUDA engine was removed: it could
not be built or tested on this platform and forced a torch dependency on every
install. Installing pulls no torch, triton or CUDA packages.

## Relationship to FreeToken

maxMLX began as the upstream FreeToken engine (forked 2026-08-23) and diverged
into its own project. Developed here: the MLX backend, the zero-copy mapped
store, the MLX expert slot cache, the prefix cache with SSD tier, continuous
batching on MLX, speculative decoding with the verify kernels, the decode
kernels, and the web console. The module layout still follows upstream's so
diffs against it stay readable.

If you use the underlying engine for research, cite the FreeToken
[paper](https://arxiv.org/abs/2608.16157):

```bibtex
@article{yang2026freetoken,
  title={FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution},
  author={Yang, Shuo and Fan, Xiaoze and Pan, Melissa and Xi, Haocheng and Wang, Zhe and Sun, Shanlin and Keutzer, Kurt and Han, Song and Zaharia, Matei and Xu, Chenfeng and Stoica, Ion},
  journal={arXiv preprint arXiv:2608.16157},
  year={2026}
}
```

## Acknowledgment

Upstream FreeToken was inspired by [mini-sglang](https://github.com/sgl-project/mini-sglang)
and reused design and code from [SGLang](https://github.com/sgl-project/sglang),
[vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[LightLLM](https://github.com/ModelTC/lightllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
The MLX backend also learned from [mlx-lm](https://github.com/ml-explore/mlx-lm),
llama.cpp's Metal mmap path, and the measured ablations of
[Vates](https://github.com/AMOS144/Vates). The Qwen4 architecture file is
vendored from mlx-lm (`qwen4_exp`, with PR #2140; MIT). The speculative verify path is
inspired by [MTPLX](https://github.com/youssofal/MTPLX) (Apache-2.0), and the
prompt lookup drafter is ported from [Strata](https://github.com/Niko1221/Strata).

## License

[Apache License 2.0](LICENSE).
