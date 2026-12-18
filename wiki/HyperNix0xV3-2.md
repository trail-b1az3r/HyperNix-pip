# HyperNix0xV3-2 — looped blocks, layer skipping, a tool layer

New in 0.73.1; stable since 0.73.3.dev4 ([format](HyperNix0xV3.md#stability)). Module: `hypernix.models.hnx0xv3_2`;
built with `hnx brew new --preset NAME --arch v3-2` (`--arch v3` is
[HyperNix0xV3](HyperNix0xV3.md); `--arch v3-3` builds HyperNix0xV3-3, which uses
the same layers and adds TurboQuant cache settings).

```bash
hnx brew new --preset gtx1080 --arch v3-2 --name my-v32
hnx brew train --name my-v32 --data corpus.txt
```

V3-2 uses V3's layers unchanged (Tidepool attention, Keel state, SwiGLU or
mixture of experts) and arranges them differently, with three additions. It
is an architecture to train and measure: nothing here claims it beats V3 or
V2 until that has been measured on real data.

## Looped blocks

```
tokens → embed → prelude (P blocks) ──e──┐
                                         ▼
             ┌─→ h ← h + α ⊙ RMSNorm(e) + loop_embed[i]
             │   core (K blocks, the same weights every pass)
             └── another pass?
                                         ▼
               coda (Q blocks) → tool layer → RMSNorm → LM head
```

The core's `K` blocks run `n_loops` times with **shared weights**: depth
`P + K·loops + Q` for the parameters of `P + K + Q`. Each pass re-injects
the prelude's output (`α` is learned per channel and starts at 0.1) so later
passes stay tied to the input, and adds an embedding for the pass number so
a shared block can tell passes apart. `loops` is also an inference dial:
`model(ids, loops=n)` runs up to `max_loops` (2 × `n_loops` by default)
passes for a hard input, or fewer for speed.

## Layer skipping

| | In training | At inference |
|---|---|---|
| **Depth dropout** | each core/coda block's update is dropped per sequence with a probability rising with depth to `layer_drop` (0.1), so later layers learn to manage without it | — |
| **Early exit** | every pass but the last is also trained to predict the next token through the shared head (`early_exit_weight`, 0.1) | `loop_exit_threshold`: stop looping once a pass changes the last position by less than that fraction |
| **Skip gates** | each block has a gate `σ(w·mean(x) + b)` on its update, started on (`b = 3`), with a small cost (`skip_cost`) for using it | `skip_threshold`: a block whose gate is below it for the whole batch is not run |

## The tool layer

One extra block after the coda, for tool calling. A per-token gate decides
how much of it each token uses. Set `tool_token_ids: [start, end]` (the ids
of e.g. `<tool_call>` and `</tool_call>`) and the gate is taught where calls
are: on from a start token through its end token. At inference the layer is
skipped when no token's gate reaches `tool_threshold` (0.5), so plain text
does not pay for it, and `model.last_run["tool_probability"]` reports the
last token's gate. Because it is one layer it can be tuned alone:

```python
model.freeze_all_but_tool_layer()     # only the tool layer and its gate train
```

## Presets

Every V3 preset name, with V3's block count split into prelude (¼), core and
coda (¼) and two passes; plus **`gtx1080`**: width 768, 12 heads, a 4k
context, 8 blocks at depth 16 (prelude 1, core 4 × 3 passes, coda 2, tool
layer), 84M parameters, fp32 (Pascal's fp16 is 1/64 rate and it has no
bf16). Its weights, fp32 master copy, Adam state and gradients come to about
1.6 GB, leaving the rest of the card for activations; train it with
[Simmer](Simmer.md)'s `--vram-limit` to share the card.

## Running it

Brewer trains it (the early-exit, gate and tool losses are added through
`model.auxiliary_loss(targets)`), and HyperLink's runner serves it in
PyTorch. The llama.cpp fork's support for `hypernix0x-v3` and
`hypernix0x-v3-2` is described in [HyperNix0xV3](HyperNix0xV3.md).
