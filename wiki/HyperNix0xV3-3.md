# HyperNix0xV3-3 — V3-2 with a compact TurboQuant KV cache

New in 0.73.2.dev1; stable since 0.73.3.dev4 ([format](HyperNix0xV3.md#stability)). Module: `hypernix.models.hnx0xv3_3`
(the quantizer is `hypernix.models.turbokv`); built with
`hnx brew new --preset NAME --arch v3-3`.

```bash
hnx brew new --preset gtx1080 --arch v3-3 --name my-v33
hnx brew train my-v33 --data corpus.txt
```

Every layer of every preset, in colour, with its parameters and what it
keeps while decoding: [HyperNix0xV3-3 layers](architecture/HyperNix0xV3-3.html).

V3-3 is [HyperNix0xV3-2](HyperNix0xV3-2.md) — looped blocks, layer
skipping, the tool layer — with the same weights, name for name, and a
cache. V3 and V3-2 have no cache: every new token recomputes the whole
sequence. V3-3 decodes one token at a time from a per-layer cache that is
several times smaller than a conventional fp16 KV cache, and grows with
`window + T/chunk` instead of `T`.

## What the cache keeps

One cache per block **and per pass** of the looped core (a shared block
sees different inputs on each pass, so its keys differ):

| | Kept | Stored as |
|---|---|---|
| Tidepool's window | the last `window − 1` rotated keys and values | newest `kv_recent` exact; older ones TurboQuant at `kv_bits` |
| Chunk summaries | one key/value per completed chunk, plus its salience | TurboQuant at `kv_bits`; salience fp32 |
| Chunk in progress | its unrotated keys/values (≤ `chunk`) | exact, until the chunk's summary is pooled |
| Keel | the `n_slots × slot_dim` state and the chunk's writes | exact |
| Skip gates | one running sum per gated block | exact |

With `max_summaries` set, a summary is **dropped for good** once no query
head in its group ranks it in its top `max_summaries`. Summaries never
change after they are made and new ones only add competition, so a
dropped summary could never be chosen again: the cache stays at most
`max_summaries` × the group size per KV head, and nothing a later token
could use is lost (salience eviction, in the spirit of H2O's heavy
hitters, but exact).

## TurboQuant

After TurboQuant (Zandieh et al., arXiv 2504.19874; Google Research,
"TurboQuant: redefining AI efficiency with extreme compression") and QJL
(arXiv 2406.03482):

* **`mse`** (values, and keys by default): keep `‖x‖` in fp16, rotate
  `x/‖x‖` by a fixed random orthogonal matrix, and round every coordinate
  to a Lloyd-Max codebook for the law a rotated unit vector's coordinates
  follow, `(1 − t²)^((d−3)/2)` (≈ N(0, 1/d)). The law is known, so there is
  no per-block scale or zero-point to store. The codebooks reproduce the
  paper's (±0.798/√d at 1 bit; ±0.453/√d, ±1.51/√d at 2) and its
  distortion (0.36, 0.117, 0.03, 0.009 at 1–4 bits).
* **`prod`** (keys, `kv_key_quant="prod"`): `b − 1` bits of `mse`, then one
  QJL bit per coordinate on the residual, `sign(S r)`, and `‖r‖`: every
  inner product with the dequantized key is an *unbiased* estimate of the
  true attention score.
* **Fractional bits** (`kv_bits=2.5`, `3.5`): each KV head's highest-
  magnitude channels, picked from the first vectors a layer stores, get one
  bit more, as the paper's 2.5-bit setting does.
* Codes are bit-packed: a 3-bit 64-dimensional value is 24 bytes of codes
  and 2 of norm, against 128 in fp16.

Rotations, projections and codebooks are fixed functions of
`(head_dim, kv_bits, kv_seed)`. Nothing in the cache is a weight.

Measured on a small V3-3 with deliberately sharp attention, 600 tokens,
decoded through the cache, against lossless logits:

| keys | values | KL | top-1 agreement | cache vs fp32 every-token |
|---|---|---|---|---|
| 4-bit `prod` | 4-bit | 0.0016 | 100% | 13.9× smaller |
| 3-bit `prod` | 3-bit | 0.0036 | 100% | 14.9× |
| **3-bit `mse`** | 3-bit | **0.0013** | 100% | 15.2× |
| 2.5-bit `prod` | 2.5-bit | 0.0052 | 100% | 14.7× |
| 2-bit `prod` | 2-bit | 0.0071 | 100% | 16.1× |

The QJL sketch's variance cost the softmax more than its bias saved, so
`mse` keys are the default; `prod` is there to measure on your own model.
At full context, `cache_bytes()` puts the `small` preset's cache at 51×
and `large`'s at 89× smaller than an fp16 cache of every token.

## Settings

| Setting | Default | |
|---|---|---|
| `kv_bits` | 3.0 | 1–8, fractional allowed; **0 keeps the cache lossless** |
| `kv_key_quant` | `mse` | `mse` or `prod` |
| `kv_recent` | 32 | newest tokens per layer kept exactly |
| `kv_qat` | 0.25 | chance a training step sees quantized keys/values |
| `kv_seed` | 0 | the rotations' and projections' seed |

## Exactness

With `kv_bits=0`, decoding through the cache gives V3-2's full-pass logits
(to float rounding: about 1e-6), one token at a time, in one prefill or in
uneven pieces, with loop exit, skip gates and the tool layer. One exception
by design: when `max_summaries` binds, a token decoded through the cache
keeps the summaries chosen when *it* was decoded, where a full recompute
re-chooses them for every earlier token too, which is not causal.

Blocks always run when decoding through the cache, even where a skip gate
is 0, so later tokens find their keys; the block's update is still zeroed
exactly as in the full pass.

## Training: cache-aware

With probability `kv_qat` per step, every Tidepool layer reads its window
keys/values and its chunk summaries through the quantizer, straight-
through (quantized forward, identity backward), so the model learns to
read keys the way the cache will hand them to it. Inference without a
cache is exactly V3-2's.

## Serving

`model.generate(ids)` and NeoOven (so `hnx brew` chat, HyperLink's PyTorch
server and anything else built on it) decode V3-3 through the cache: a
token costs the same however long the conversation. `model(ids, cache=c)`
continues the sequences in `c` (`c = model.new_cache()`); `c.stats()`
reports the bytes held against an every-token cache.

The llama.cpp fork serves a V3-3 checkpoint as `hnx0xv3-2` — the same
tensors — without this cache, recomputing as it does for V3-2.

Nothing here claims V3-3 models better than V3-2: it is the same
architecture, made cheaper to serve.
