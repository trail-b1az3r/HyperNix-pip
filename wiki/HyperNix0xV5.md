# HyperNix0xV5

New in 0.73.4.dev1, experimental. Module: `hypernix.models.hnx0xv5`; built
with `hnx brew new --preset NAME -E v5`. Every preset is under **15M
parameters** on the hnx-mini tokenizer.

```bash
hnx brew new --preset gtx1080 -E v5 --name tiny-v5
hnx brew train --name tiny-v5 --data corpus.txt --device cuda
```

V5 is [HyperNix0xV4.2.5](HyperNix0xV4.2.5.md) with its coda, the layers after
the looped core, replaced by **Retcon layers**. These are the weight-shared
dual-stream layers of J. Jones, *Millennium Vector Attention and Retcon
Layers* (Dec 2026), Sec. 2.2.

In a causal model every token's keys and values are fixed when it is written.
If a later token clears up a pronoun or a number, the earlier entry stays
ambiguous. A Retcon layer revises each chunk of `retcon_chunk` tokens once,
using one chunk of lookahead, and later tokens read the revised version.

## How it works

Positions fall into chunks `c(t) = ⌊t / C⌋`. At the first Retcon layer a
second stream, the *retcon* stream, starts as a copy of the live one. Each
Retcon layer runs two passes with the **same** QKV, output and SwiGLU
weights. Each stream has its own RMSNorms, and the retcon stream adds a
learned bias `e_ret`.

1. **Encoder.** A retcon-stream query reads retcon keys of chunks
   `c(j) ≤ c(i)` and live keys of the next chunk, `c(j) = c(i) + 1`. The result
   is the revised state.
2. **Live decoder.** Keys and values re-projected from the revised state
   become the *settled* keys. A live query reads settled keys of chunks
   `c(j) ≤ c(i) − 2`, and live keys causally for `c(j) ≥ c(i) − 1`, with
   Millennium Vector Attention's topic bias over both key sets.

The model stays exactly causal (the paper's Proposition 1).
`hypernix.models.hnx0xv5.leakage(model)` changes each token in turn and
reports the largest change it causes at any earlier position; the tests
require it to be under 1e-5. During decoding, chunk c is revised through
every Retcon layer as soon as chunk c + 1 is complete, so generation streams
with no lookahead at the output. The cached decoder matches the full pass
however the input is split into calls.

As in the paper, the encoder pass is plain attention and the live pass is MVA
attention. V5 takes MVA's forget sums from the live stream, which is causal.
Retcon layers keep V4.2.5's sliding window and prompt anchors, and have no
Canon convolutions, Keel slots or n-gram tables.

## Presets

| Preset | Params | Layers | Retcon layers | Chunk |
| --- | --- | --- | --- | --- |
| `mini-3m` | 3.5M | 1 + 2×2 + 2 | 2 | 4 |
| `mini-8m` | 8.4M | 1 + 3×2 + 3 | 3 | 4 |
| `mini-14m` | 14.6M | 2 + 4×2 + 3 | 3 | 4 |
| `gtx1080` | 14.6M | `mini-14m`, `precision: fp32` | 3 | 4 |

## What it costs, and what the paper found

A Retcon layer runs attention and its MLP twice, so the coda costs about
twice as much to train. In the paper the whole Canon-Retcon-MVA model took
1.66× the FLOPs of Canon-MVA. At about 8M parameters and 500M tokens, adding
Retcon to Canon-MVA lowered validation loss from 2.8820 to 2.8708 (two-seed
mean 2.8688) and raised LAMBADA final-word accuracy from 14.88% to 18.09%.
On a KDA backbone the gain was smaller: −0.022 nats and +0.52 LAMBADA points.

Not yet done: a mixture-of-experts form, GGUF export, and fused kernels for
the two Retcon passes. The paper's Triton kernels need tensor cores; on a
GTX 1080, V5 uses PyTorch's attention for these layers. Nothing here claims
V5 beats V4.2.5. It needs to be trained and measured.
