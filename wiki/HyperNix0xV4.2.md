# HyperNix0xV4.2

New in 0.73.4.dev1, experimental. Module: `hypernix.models.hnx0xv4_2`;
built with `hnx brew new --preset NAME -E v4.2`, or `-E v4.2-moe` for
**HyperNix0xV4.2-MoE**.

```bash
hnx brew new --preset cpu-tiny -E v4.2 --name my-v42    # writes the hnx47847 tokenizer beside it
hnx brew train --name my-v42 --data corpus.txt
hnx brew export --name my-v42 --format pt
```

V4.2 is [HyperNix0xV4.1](HyperNix0xV4.1.md) with five changes that research on
small language models found helpful. Everything V4.1 has stays: Gated
DeltaNet-2, sliding-window (SWA) and Tidepool attention in turn, Keel memory,
the Engram n-gram tables, the looped core and the TurboQuant KV cache. The
presets are V4.1's, with every change switched on.

Each change has its own setting in `config.json`, so it can be switched off
and measured on its own. Together they add well under 5% to the parameter
count.

| Setting | Default | What it does | Source |
| --- | --- | --- | --- |
| `value_residual` | `true` | Every SWA layer after the first mixes its values with the first SWA layer's: `v = a·v + (1−a)·v_first`, with `a` learned per layer and starting at ½. | ResFormer, [arXiv:2410.17897](https://arxiv.org/abs/2410.17897) |
| `attn_gate` | `true` | A sigmoid gate per attention head, computed from the layer's input, scales that head's output before the output projection. | Gated Attention, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708) |
| `qk_norm` | `true` | Queries and keys are RMS-normalised per head before RoPE. | IMU-1, [arXiv:2602.02522](https://arxiv.org/abs/2602.02522) |
| `canon_kernel` | `4` | Canon layers: a causal depthwise convolution over the last few tokens, added after the norm in front of the mixer and in front of the feed-forward block. `0` turns them off. | Physics of LMs Part 4.1, [arXiv:2512.17351](https://arxiv.org/abs/2512.17351) |
| `ln_scaling` | `true` | Each norm's output is scaled by `1/√(layer+1)`, so deep layers keep contributing. | IMU-1 |

A new model starts close to V4.1. The Canon convolutions start at zero, the
value mix at ½ and the head gates at ½.

The value residual, gate and QK-norm are on the SWA layers. The Tidepool
layers are V4.1's, unchanged.

## Decoding

`model.new_cache()` and `model(ids, cache=cache)` decode as in V4.1. Each Canon
layer also keeps its last `canon_kernel − 1` inputs in the cache. With
`kv_bits=0`, decoding a token at a time gives the same logits as the full
pass. The tests check this with and without Tidepool, and for 1 and 2 loops.

## Averaging checkpoints

`hypernix.models.hnx0xv4_2.ema_merge(state_dicts, decay=0.8)` averages saved
checkpoints, oldest first, as an exponential moving average. IMU-1 reports
gains from this post-hoc EMA. It averages floating-point tensors and takes
everything else (step counters, the n-gram compression table) from the newest
checkpoint.

```python
import torch
from hypernix.models.hnx0xv4_2 import ema_merge

sds = [torch.load(p, map_location="cpu") for p in ["ckpt_8000.pt", "ckpt_9000.pt", "ckpt_10000.pt"]]
model.load_state_dict(ema_merge(sds, decay=0.8))
```

## What it does not do yet

* There is no GGUF or HNXG export: `brew export --format gguf` says so. Use `--format pt`.
* Strife, the llama.cpp fork and hyperNix0xv4ximage do not know V4.2 yet.
* Nothing here claims V4.2 beats V4.1. Each change helped in its paper, at
  that paper's scale. Together, on this architecture, they still need to be
  trained and measured.

## Other ideas from the same research

These were considered and left out of V4.2:

* **Deep-and-thin layouts and block-wise weight sharing** (MobileLLM,
  [arXiv:2402.14905](https://arxiv.org/abs/2402.14905)). V4.1's looped core
  already shares weights across depth.
* **Embedding sharing** (MobileLLM, Super Tiny Language Models). The presets
  already tie embeddings.
* **Optimizer and schedule work**: NorMuon with cautious weight decay, μP,
  and a three-stage schedule (IMU-1). Also tokenizer compression and
  multi-round training ([arXiv:2402.02791](https://arxiv.org/abs/2402.02791)),
  and the warmup-stable-decay schedule (MiniCPM,
  [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)). These are training
  choices, not architecture.
