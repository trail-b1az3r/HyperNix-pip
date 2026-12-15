# ggml-hnx — the HyperNix types for llama.cpp

A patch that teaches llama.cpp every GGML type HyperNix writes (ids 200
to 211: the sub-bit tiers, `INT1`, `HNX_1375BIT`, and the `INT8`,
`INT4`, `INT3`, `INT2`, `FP2` and `FP8` codebooks) and gives upstream's
`Q8_K` the weight kernel it lacks. Everything hyprslug writes, the
`hnx_Q6_H` hybrids included, runs in a llama.cpp built this way.

## The problem this solves

A HyperNix sub-bit model does not load in stock llama.cpp, and no amount
of header rewriting changes that. `IQ0.5_XXXL` is not a llama.cpp
quantisation under a different name — it is different arithmetic.
`hyprslug-headers` can make a file *identify* as something llama.cpp
knows, and that is genuinely useful for tools that only inspect
metadata, but the tensors inside are still packed the HyperNix way. A
loader that believes the rewritten header reads a 30-byte block as
though it were a 210-byte Q3_K one, and what comes out is noise.

So: the decoder, in C, compiled into llama.cpp. LM Studio runs
llama.cpp, so a llama.cpp that understands these types is the route to
LM Studio understanding them too.

## The format, briefly

Below one bit per weight you cannot store a fraction of a bit. What you
can do is store **fewer signs than weights** and reconstruct the rest.
Every type keeps one FP16 scale per 256-weight block and discards the
magnitudes entirely — the scale stands in for all of them. What
separates the types is how many signs survive:

| type | group | kept | block bytes | bits/weight |
|---|---|---|---|---|
| `IQ0.9_L` | 8 | 7 | 30 | 0.938 |
| `IQ0.75_M` | 4 | 3 | 26 | 0.812 |
| `IQ0.5_XXXL` | 4 | 2 | 18 | 0.562 |
| `IQ0.25_UXL` | 16 | 3 | 8 | 0.250 |
| `INT1` | 1 | 1 | 34 | 1.062 |

Within each group the **first** `kept` signs are the stored ones, and the
positions after them repeat the last stored sign. That mapping is fixed
and has to be — there are no bits left to describe a cleverer choice, so
encoder and decoder can only agree on "the first k, always". Repeating
rather than alternating is deliberate too: adjacent weights in a row
correlate, so a repeat is right more often than a coin.

Bit order is LSB-first within each byte and continuous across the block
payload.

### The codebook types, and Q8_K

The other family stores every weight, as a code into a fixed table,
against the same FP16 block scale:

| type | id | code bits | block bytes | bits/weight |
|---|---|---|---|---|
| `INT4` | 205 | 4 | 130 | 4.062 |
| `FP2` | 206 | 2 | 66 | 2.062 |
| `INT8` | 208 | 8 | 258 | 8.062 |
| `INT2` | 209 | 2 | 66 | 2.062 |
| `INT3` | 210 | 3 | 98 | 3.062 |
| `FP8` | 211 | 8 | 258 | 8.062 |

`FP8`'s codes are E4M3 bytes, decoded through a 256-entry table. The two
NaN codes read as zero, and hyprslug never writes them.

The patch also gives upstream's `Q8_K` what a weight type needs. It adds
a `to_float` in `ggml.c`, and a `vec_dot` against Q8_K activations in
`ggml-cpu.c`: an int8 x int8 sum per block, times the two FP32 scales.
Both go *inside* upstream's own `[GGML_TYPE_Q8_K]` entries. A second
initialiser for the same index would come first, and C keeps the last
one. hyprslug's `Q8_K` and `hnx_Q6_H_k` targets need this.

`hnx_selftest` checks every one of these against vectors from Python,
exactly, including all 256 FP8 codes.

## Build it

```bash
./build.sh                      # clone llama.cpp, patch, build
./build.sh /path/to/llama.cpp   # patch and build an existing checkout
./build.sh --check /path        # report what would change, touch nothing
./build.sh --archs-only         # only the architectures below, not the quant types
```

GPU backends are upstream's, untouched: `-DGGML_CUDA=ON` and
`-DGGML_HIPBLAS=ON` are passed straight through.

When it finishes, `build.sh` writes the build directory to
`~/.hypernix/llama-build`. The T1 runner, `hnx runtime` and `hnx doctor`
read it, so a server installed with pip uses this build rather than a
stock llama.cpp it finds first (`HNX_LLAMA_BUILD` still overrides it).
They also check the build per type: one patched before INT3 and FP8
existed is reported as needing a rebuild, not handed a model it cannot
open. See [Runtime](../../wiki/Runtime.md#which-build-it-uses).

Test the decoder on its own, without cloning 200 MB of upstream:

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

### If the build fails in a file we never touch

`build.sh` pins a llama.cpp revision, and upstream has a long tail of
files that get their fixed-width integer types (`uint32_t` and friends)
from somebody else's header rather than from `<cstdint>`. That worked
while libstdc++ handed `<cstdint>` out behind `<vector>` and `<memory>`.
GCC 15 and 16 stopped doing that, so an older pin dies with:

```
llama-mmap.h:26:5: error: 'uint32_t' does not name a type
note: 'uint32_t' is defined in header '<cstdint>'
```

followed by a pile of *no declaration matches* errors, because once the
compiler has guessed `int` for the return type nothing lines up any
more. None of it is the HyperNix patch — the patcher never opens
`src/llama-mmap.h`.

Two things handle it. The pin moved to a revision where upstream fixed
that file, and `build.sh` passes `-include cstdint` (and `-include
stdint.h` for C) so every translation unit gets the declaration before
its first line, whatever revision you are on and whichever file trips
next. Set `HNX_FORCE_STDINT=0` to turn that off — MSVC spells the flag
`/FI`.

If you already have a checkout, `build.sh` reuses it rather than
re-cloning, and now says so along with the pin it expected. To move to
the pinned revision:

```bash
rm -rf native/ggml-hnx/llama.cpp && ./build.sh
```

## The HyperNix architectures

The same patcher teaches llama.cpp four model architectures, each a graph
in one file under `arch/` that is copied into `src/models/`:

| arch | model | how it runs |
|---|---|---|
| `hnx0xv2` | Brewer's HyperNix0xV2 | llama.cpp's own KV cache, with the sliding window on odd layers (its standard SWA, keys 0..W-1 back). Exact at the whole trained context, where the stock `llama` export stops at the window. `brew export --format gguf --arch hnx0xv2` |
| `hnx0xv3` | HyperNix0xV3 (Tidepool + Keel) | the token history in the recurrent state, the context recomputed per ubatch: exact, but a token costs more as the context grows. `brew export --format gguf` |
| `hnx0xv3-2` | HyperNix0xV3-2 (looped core, gates, tool layer) | as `hnx0xv3` |
| `hnx0xv3-3` | HyperNix0xV3-3 (V3-2 weights + TurboQuant cache settings) | loads through the exact V3-2 graph; this llama.cpp integration recomputes history and does not yet apply the TurboQuant KV cache. |
| `hnx0xv4` | HyperNix0xV4 and V4-MoE (Gated DeltaNet-2, sliding-window attention, n-gram memory) | a sliding-window KV cache plus recurrent rows: constant work per token. `brew export --format gguf` |
| `hnx0xv4-1` | HyperNix0xV4.1 and V4.1-MoE (V4 + Tidepool, Keel, looped core) | as `hnx0xv3`: the history recomputed per ubatch, exact. Needs a format-2 file (hypernix 0.73.3.dev1 or later). `brew export --format gguf` |

`hnx0xv3-3` is weight-compatible with V3-2: its cache is a serving optimization, not a new tensor layout. The Transformers backend implements its TurboQuant cache; llama.cpp currently uses the exact full-history fallback, so it loads and computes correctly but does not get V3-3 cache compression or its decode-speed benefit.

`MultiLlama` auto-reads `general.architecture` and routes HNX GGUFs to this local HyperNix build. It deliberately does not accept an arbitrary stock `llama-server` from PATH for these models.

`--archs-only` (on `build.sh` or `tools/patch_llamacpp.py`) registers them
without the quant types, leaving ggml exactly as upstream has it. The
patch is checked against the pinned revision and current master;
`tests/quant/test_llama_hnx0xv3.py` compares each architecture's logits
with PyTorch's (a prompt at once, in ubatches, a token at a time) when
`HNX_LLAMA_SRC` names a built checkout, and CI runs it.

`hnx runtime status` lists the architectures a build has, and the runner
uses them by itself: a brewed V2 goes to `hnx0xv2` and a V3 folder to its
own architecture when the build has it, and otherwise as before.

## How it is put together

| file | what |
|---|---|
| `ggml-hnx.h` / `.c` | the decoder. Plain C99, no ggml headers. |
| `ggml-hnx-shim.h` / `.c` | ggml's calling convention over the decoder. |
| `ggml-hnx-cuda.cu` / `-cuda.h` | the GPU kernels. Opt-in; see below. |
| `hnx_selftest.c` | the checks, including the cross-check against Python. |
| `tools/gen_vectors.py` | packs blocks with `hypernix.quant.subbit` and `hypernix.quant.lowbit` and records what they decode them to. |
| `tools/patch_llamacpp.py` | registers the types in a checkout. |
| `build.sh` | clone, patch, verify, build. |

Two decisions worth knowing before changing anything.

**The decoder has no ggml dependency.** That is what let the bit order be
verified against the Python encoder before any of this touched upstream,
and it is what keeps a llama.cpp rebase from ever needing the arithmetic
rewritten. Only `ggml-hnx-shim.c` speaks ggml, and all it does is adapt
signatures.

**The registration is a patcher, not a `.patch` file.** llama.cpp moves
fast and a diff against line numbers rots within weeks: you get a
rejected hunk, no idea which half applied, and a half-patched tree that
compiles. `patch_llamacpp.py` finds each registration point by pattern,
edits them all in memory, and writes nothing at all if any anchor has
moved — so a failed run leaves the tree untouched and names what
upstream changed. It is idempotent, so it is safe after every `git pull`,
and `--revert` undoes it.

## The test that matters

If the C decoder and the Python encoder disagree by one bit of one byte,
the model loads, runs at full speed, and emits fluent nonsense. Nothing
about that looks like a failure from the outside.

So `tools/gen_vectors.py` has the Python side — which wrote every
HyperNix sub-bit file in existence — pack blocks and record its own
decoding of them, and `hnx_selftest` compares element by element,
**exactly**. No tolerance: both implementations multiply the same FP16
scale by ±1, so there is no rounding to forgive, and a tolerance would
hide precisely the errors this exists to catch. The vectors include
all-positive, all-negative, alternating and group-aligned blocks,
because a uniform block passes with the bit order reversed.

The codebook types are checked the same way and just as exactly, since
both sides compute `level × scale` in float32 from the same table: nine
blocks of each of the six, 99 records in all, with every FP8 byte
reachable. `hnx_selftest` also checks each codebook's round trip and
dot product, and the Q8_K dot product against hand-built blocks.

`tests/quant/test_ggml_hnx.py` runs all of it from the Python suite, so it is
covered by CI rather than by remembering to run `ctest`.

## Using it with LM Studio

LM Studio ships its own llama.cpp runtime. `hnx runtime` handles the
two ways to use this build with it:

```bash
hnx runtime serve model.gguf    # an OpenAI-compatible server LM Studio can point at; changes nothing
hnx runtime install --yes       # replace the libraries LM Studio bundles (backed up)
hnx runtime restore --yes       # put them back
```

`install` is version-specific, will break when LM Studio updates, and is
unsupported by LM Studio. See [Runtime](../../wiki/Runtime.md).

HyperNix's own stack also loads these types directly, without this
build: `hypernix chat` and `hypernix generate` (through
[HnxRun](../../wiki/HnxRun.md)), the T1 API's runner and `/inference/*`,
and HyperNix Studio.

## What this does not do

**It does not make a sub-bit model good.** Below roughly 1.5 bits per
weight a model stops being a slightly worse version of itself and
becomes a different, much worse model. This makes such a file loadable
and *correct*; accuracy is not something a decoder can give back.

**In llama.cpp, these types run on the CPU backend.** In a CUDA build
their tensors are computed on the CPU and the rest of the graph goes to
the GPU. The patch does not register a CUDA kernel for any of them.

**CUDA kernels exist for the five sign-only types** (`IQ0.9_L`,
`IQ0.75_M`, `IQ0.5_XXXL`, `IQ0.25_UXL`, `INT1`), in the standalone
library only: `cmake -DGGML_HNX_CUDA=ON` in this folder builds
`ggml-hnx-cuda.cu`. `tests/quant/test_ggml_hnx.py` checks their
compile-time geometry against the CPU table and, where `nvcc` is
installed, that they compile to the expected kernels. Nothing yet runs
them against the CPU decoder on a GPU, and wiring them into llama.cpp's
CUDA backend is not done either. Two
kernels per type, one warp per row, a shuffle
reduction and no shared memory. The dot product never materialises a
row — every weight is ±scale, so a block reduces to `scale · Σ(±y)`,
which means a row that would be 1 KB in F32 is 30 bytes of L2 and the
kernel is bound by reading the activations rather than the weights. That
is the compensation for discarding the magnitudes, and the reason these
types are worth having beyond the file size.

Off by default, because the CPU decoder has to build with a C compiler
and nothing else. `sm_61` is first in the architecture list: Pascal is
this project's floor, a GTX 1080 is exactly the card a sub-bit model
exists for, and 61 is not in nvcc's default set.

Without CUDA a sub-bit tensor is dequantised on the CPU and the rest of
the graph runs wherever you sent it — slower, and much faster than not
loading at all.

**Quantising to these types is not exposed to `llama-quantize`.** The
`from_float` slots are deliberately NULL, so `llama-quantize -> IQ0.5_XXXL`
refuses cleanly rather than producing a file that is the right size and
wrong inside. Which signs survive is the whole decision at these rates,
and it needs the importance matrix that `hyprslug` has and llama.cpp
does not.
