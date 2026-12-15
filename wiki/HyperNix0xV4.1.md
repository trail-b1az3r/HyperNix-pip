# HyperNix0xV4.1

New in 0.73.3.dev1, experimental. Module: `hypernix.models.hnx0xv4_1`;
built with `hnx brew new --preset NAME -E v4.1`, or `-E v4.1-moe` for
**HyperNix0xV4.1-MoE**.

```bash
hnx brew new --preset cpu-tiny -E v4.1 --name my-v41    # writes the hnx47847 tokenizer beside it
hnx brew train --name my-v41 --data corpus.txt
hnx strife chat ~/.hypernix/brewer/my-v41               # Strife runs it (through PyTorch)
```

Every layer of every preset, with its parameters and what it keeps while
decoding: [HyperNix0xV4.1 layers](architecture/HyperNix0xV4.1.html) and
[HyperNix0xV4.1-MoE layers](architecture/HyperNix0xV4.1-MoE.html).

V4.1 keeps everything [HyperNix0xV4](HyperNix0xV4.md) has: Gated DeltaNet-2
as the main token mixer, attention every `attn_every`-th layer, the Engram
n-gram memory, SwiGLU or experts, and the hnx47847 tokenizer. It brings back
three things from the V3 family:

* **Both attention types**, sliding-window attention and Tidepool.
* **Memory**: Keel slots on the Tidepool layers, and the TurboQuant KV cache.
* **Looping back**: a prelude, a core run several times with shared weights,
  and a coda.

Nothing here claims V4.1 is better than V4. It is an architecture to train
and measure.

## Both attention types

V4's attention layers were all sliding-window attention (SWA). In V4.1 each
attention layer takes its type from `attn_types`, in turn. The default is
`["swa", "tidepool"]`, so the attention layers go SWA, Tidepool, SWA, ...

* **`swa`**: V4's grouped-query attention over the last `window` tokens.
* **`tidepool`**: [Tidepool](HyperNix0xV3.md) attention from V3. It sees the
  same local window, plus one salience-pooled summary for every earlier
  chunk of `tide_chunk` tokens, all in one softmax. Text far outside the
  window stays reachable through the summaries.

`attn_types=["tidepool"]` makes every attention layer Tidepool;
`["swa"]` gives V4's layout back.

## Memory

Every Tidepool layer also gets V3's **Keel** state back: `n_slots` memory
slots of `slot_dim` (half the width by default). Every token reads them by
attention, and a gated write updates them once per chunk. Keel's output is
added through a per-channel gate that starts at 0.1, so a new model starts
close to V4.

Decoding keeps the attention windows and Tidepool's chunk summaries in the
**TurboQuant** cache from [HyperNix0xV3-3](HyperNix0xV3-3.md): the newest
`kv_recent` keys and values exactly, older ones at `kv_bits` bits.

| Setting | Default | What it does |
| --- | --- | --- |
| `kv_bits` | 3.0 | bits per stored key and value; 0 keeps the cache lossless |
| `kv_key_quant` | `mse` | how keys are quantized (`mse` or `prod`) |
| `kv_recent` | 32 | the newest keys and values kept exact |
| `kv_qat` | 0.25 | the share of training steps that see quantized keys and values |

With `kv_bits=0`, decoding a token at a time gives the same logits as a
full pass over the whole sequence. The tests check this for 1, 2 and 3
loops.

## Looping back

As in [HyperNix0xV3-2](HyperNix0xV3-2.md), the layers are split into a
prelude (`n_prelude`, a quarter of the layers by default), a core and a coda
(`n_coda`, a quarter). The core runs `n_loops` times (2 by default) with the
same weights. Before each pass, the prelude's output is added back:

```
h ← h + α ⊙ RMSNorm(e) + loop_embed[pass]
```

`α` is per channel and starts at 0.1; `loop_embed` has one row per pass and
starts at zero. `model(ids, loops=n)` runs between 1 and `max_loops`
passes (`2 × n_loops` by default). Each pass keeps its own cache, because a
shared layer sees different inputs on each pass.

## Presets

V4's presets, with Tidepool's chunk and Keel's slots set by size. Depth is
the number of layers run per token at the default 2 loops.

| Preset | Width | Layers (SWA + Tidepool) | Prelude + core + coda | Depth | Parameters | V4 at the same preset |
| --- | --- | --- | --- | --- | --- | --- |
| `cpu-nano` | 128 | 4 (1 + 1) | 1 + 2 + 1 | 6 | 7.5 M | 7.4 M |
| `cpu-tiny` | 256 | 6 (2 + 1) | 1 + 4 + 1 | 10 | 19.9 M | 19.6 M |
| `small`, `gtx1080` | 768 | 12 (3 + 3) | 3 + 6 + 3 | 18 | 169.6 M | 162.0 M |
| `medium` | 1024 | 24 (6 + 6) | 6 + 12 + 6 | 36 | 516.1 M | 489.3 M |
| `large` | 2048 | 24 (6 + 6) | 6 + 12 + 6 | 36 | 1.96 B | 1.86 B |

## Running it

* **Training and generation:** a V4.1 folder trains and generates
  wherever a V4 folder does in PyTorch (`hnx brew`, NeoOven, HyperLink's
  PyTorch server). `generate` decodes one token at a time through
  `V41Cache`.
* **GGUF:** `brew export --format gguf` (or `hnx quant convert`) writes
  the `hnx0xv4-1` architecture (`hypernix.models.hnx0xv4_1_gguf`, format
  2): V4's tensor layout for what V4.1 shares with V4, V3's names for
  Tidepool, Keel and the loop, the whole config, the n-gram hashing
  tables, and the hnx47847 tokenizer with its chat template. Files from
  before format 2 still run in Strife; the llama.cpp fork asks for them
  to be exported again.
* **Strife:** runs `hnx0xv4-1` files, and brewed V4.1 folders, through
  PyTorch, with the model's own cache. See [Strife](Strife.md).
* **llama.cpp:** the fork (`native/ggml-hnx/build.sh`) runs `hnx0xv4-1`
  (`arch/hnx0xv4_1.cpp`): dense and MoE, both attention types, Keel, the
  loops and the n-gram memory. Like the V3 graph, it keeps a sequence's
  token history and recomputes the model over it for each batch, so its
  logits are PyTorch's full forward pass (checked to 1e-6 in
  `tests/quant/test_llama_hnx0xv4_1.py`) and a token's cost grows with
  the context; it does not use the TurboQuant cache. Stock llama.cpp and
  Ollama do not know the architecture.

**What is left before V4.1 leaves experimental:** the same as V4 (a
stable checkpoint format, trained reference checkpoints evaluated against
V4, V3 and V2, and measured cost on the supported GPUs), a native Strife
graph, and a llama.cpp graph that keeps its state instead of recomputing
the history.
