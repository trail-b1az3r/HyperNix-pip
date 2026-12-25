# HyperNix0xV4.2.5

New in 0.73.4.dev1, experimental. Module: `hypernix.models.hnx0xv4_2_5`;
built with `hnx brew new --preset NAME -E v4.2.5` (`-E v4.2.5-moe` for the
mixture of experts). Every preset is under **15M parameters** and uses the
**hnx-mini** tokenizer (7,498 tokens).

```bash
hnx brew new --preset gtx1080 -E v4.2.5 --name tiny    # writes hnx-mini beside it
hnx brew train --name tiny --data corpus.txt --device cuda
python -m hypernix.pascalfuse build                    # optional: the fused GTX 1080 kernels
```

V4.2.5 is [HyperNix0xV4.2](HyperNix0xV4.2.md) adjusted for tiny models and
for training them on a GTX 1080. It has three goals: stay on the prompt, get
more quality out of a small model, and keep improving as you spend more
compute per parameter (loops) rather than more parameters. Everything V4.2
has stays. The changes below each have a `config.json` switch.

| Setting | Default | What it does | Source |
| --- | --- | --- | --- |
| `mixer` | `"kda+"` | The recurrent layers use KDA+ instead of Gated DeltaNet-2: the erase operator is made symmetric (`u = √b ⊙ k`, `S ← (I − u uᵀ) D S + (u + r) zᵀ`, `r = √(1 − d²) ⊙ (k − u)`), so the state never grows by itself and stays within `√(3T/2)·V`. `"gdn2"` keeps V4.2's. | KDA+, [arXiv:2611.34051](https://arxiv.org/abs/2611.34051) |
| `decay_group_size` | `16` | One decay gate per 16 key channels instead of one per channel: a 16× smaller decay projection. `0` is per channel. | Solar Delta Attention, [arXiv:2612.08728](https://arxiv.org/abs/2612.08728) |
| `mva_topics` | `8` | Millennium Vector Attention in the sliding-window layers: per-key topic and salience, per-topic cumulative forgetting, and a query-time wake vector that can bring a faded topic back. The logit is `q·k/√d + s_j + (P_i − P_j)·u_j + w_i·u_j`, computed as extra query/key columns, so no T×T bias is built. `0` turns it off. | J. Jones, *Millennium Vector Attention and Retcon Layers* (Dec 2026) |
| `anchor_tokens` | `32`–`64` | The first N tokens stay visible to every sliding-window query after they leave the window, so a long reply can still read the prompt. The cache keeps them exactly. | Attention sinks; SinkTrack, [arXiv:2604.10027](https://arxiv.org/abs/2604.10027) |
| `loop_renorm` | `true` | The residual stream is RMS-normalised before each pass of the looped core after the first, so its magnitude cannot grow pass after pass. | Attention Drift, [arXiv:2605.09992](https://arxiv.org/abs/2605.09992) |
| `mtp_weight`, `mtp_offset` | `0.1`, `2` | LightMTP: a small MLP reads the last hidden state at `t` and predicts the (stop-gradient) hidden state entering the coda at `t + 2`, with a cosine loss. Used only in training. | LightMTP, [arXiv:2610.06031](https://arxiv.org/abs/2610.06031) |
| `z_loss` | `1e-4` | Keeps the softmax normaliser near zero. | IMU-1, [arXiv:2602.02522](https://arxiv.org/abs/2602.02522) |
| `ce_chunk` | `2048` | `training_loss` runs the LM head and the loss a chunk of tokens at a time, so the full `(tokens × vocab)` logits never exist at once. | LLMQ, [arXiv:2512.15306](https://arxiv.org/abs/2512.15306) |
| `repetition_penalty`, `repetition_window` | `1.1`, `256` | `generate()` divides the positive logit of a token seen in the last 256 tokens by 1.1 (and multiplies a negative one), so a tiny model decoded greedily does not fall into a loop. `generate(..., repetition_penalty=1.0)` turns it off for one call. | CTRL, [arXiv:1909.05858](https://arxiv.org/abs/1909.05858) |
| `no_repeat_ngram` | `0` | Bans the token that would repeat an n-gram already in the text. Off by default, since code repeats short n-grams on purpose. | — |
| `fused_kernels` | `true` | RMSNorm, SwiGLU, the LM-head loss and the KDA+ decoding step use [`hypernix.pascalfuse`](#the-gtx-1080-kernels) where those kernels are built and verified, and PyTorch everywhere else. | — |

A new model starts with MVA's forget biases spread over [1.5, 5.0] (half-lives
of about 3.5 to 100 tokens) and the head gates at +1.5, as in the MVA paper.
With `kv_bits=0`, `new_cache()` and `forward(ids, cache=)` decode exactly what
the full pass computes, KDA+, MVA and anchors included.

## Presets

| Preset | Params | d_model | Layers (prelude + core × loops + coda) | Context | Window |
| --- | --- | --- | --- | --- | --- |
| `mini-3m` | 3.2M | 160 | 4 (1 + 2×2 + 1) | 512 | 256 |
| `mini-8m` | 7.9M | 256 | 6 (1 + 4×2 + 1) | 1024 | 512 |
| `mini-14m` | 14.4M | 320 | 8 (2 + 4×2 + 2) | 1024 | 512 |
| `gtx1080` | 14.4M | 320 | `mini-14m` with `precision: fp32` | 1024 | 512 |
| MoE `mini-3m` / `mini-8m` | 4.6M / 12.7M | | 4 experts, 1 active, plus the shared one | | |

The counts include the training-only LightMTP head, which adds 0.1–0.4M
(`cfg.inference_params()` leaves it out). The `mini-8m` preset is the MVA
paper's scale: d = 256 and four 64-wide heads. More quality per parameter
comes from more loops: `model(ids, loops=n)` runs up to `max_loops` (twice
`n_loops`) at inference.

`hypernix.models.hnx0xv4_2_5.TRAINING_RECIPE` is a starting point taken from
the papers: AdamW at 3e-3, betas (0.9, 0.95), weight decay 0.1, 1% warmup, a
flat phase, then a 20% decay (`scheduler: "wsd"` in `hypernix.full.train`,
with IMU-1's 1 − √t shape), and fp32 on Pascal. `training_recipe(cfg)` fills
it in for one config: it trains at the config's `max_seq_len`, and above 15M
parameters the rate shrinks with 1/√size, to 6e-4 at the least (3e-3 was
measured at 8M, not at 77M). `hnx brew train` uses it when no `--lr` is given.

A tiny model wants a rate this high: hyperNix.4.0.1-nano-core (3.5M, V3)
trained at a peak of 2e-4 and ended underfit, looping in its samples. If you
train with your own script, check that every data source actually delivered
its tokens: a source whose text sits under another column name (english_quotes
keeps it under `quote`) can give nothing without an error.

## The hnx-mini tokenizer

`hnx-mini` is hnx47847's first 7,498 tokens: the same 32 special tokens, the
256 bytes, and the first 7,210 merges. BPE learns merges greedily, most
frequent first, so a cut-off BPE is what training stopped at that size would
have produced on the same text, up to ties. Every hnx-mini id means the same
token in hnx47847, so an hnx47847 model can teach an hnx-mini one in the
first 7,498 logits. Text takes about 30% more tokens than with hnx47847, and
the embedding is 6.4× smaller: 1.9M parameters at d = 256 instead of 12.2M.

```python
from hypernix.vocab import load_tokenizer
tok = load_tokenizer("hnx-mini")
```

`python -m hypernix.vocab.train --mini` rebuilds it from the shipped
hnx47847. Recent work found no tokenizer statistic that reliably predicts
downstream quality ([arXiv:2610.21679](https://arxiv.org/abs/2610.21679)) and
that small models are not very sensitive to vocabulary size within a sensible
range ([arXiv:2611.04215](https://arxiv.org/abs/2611.04215),
[arXiv:2608.11361](https://arxiv.org/abs/2608.11361)). The MVA paper's 8M
models used 4,096 tokens.

## The GTX 1080 kernels

A GTX 1080 (Pascal, sm_61, 8 GB) runs fp32 at full rate. It has no tensor
cores, runs fp16 arithmetic at 1/64 of the fp32 rate, and has no bf16. Triton,
which `torch.compile` uses on GPUs, needs compute capability 7.0. So
`hypernix.pascalfuse` is plain CUDA C compiled at run time by NVRTC, like
FlashLegacy (no CUDA toolkit needed; on Pascal that means CUDA 12's NVRTC, see
`hnx cuda-cc61`), all fp32:

| Kernel | Saves |
| --- | --- |
| `pk_rmsnorm_fwd`, `pk_rmsnorm_bwd` | PyTorch's eager RMSNorm is several kernels and full-size temporaries; this is one pass each way, keeping `rstd` for the backward pass. |
| `pk_swiglu_fwd`, `pk_swiglu_bwd` | `silu(g)·u` and both gradients in one pass. |
| `pk_ce_rows` | Log-softmax cross-entropy over a chunk of logits, with the gradient written over the logits in place, so the chunked LM head holds one buffer. |
| `pk_kda_step` | One KDA+ decoding step, state updated in place: one block per (batch, head), one thread per value column. |

```bash
python -m hypernix.pascalfuse build    # compile for this GPU, check each kernel against PyTorch in float64
python -m hypernix.pascalfuse status
```

Nothing is compiled unless you ask: until `build` has run, every op uses
PyTorch, with the same results. `HNX_PASCALFUSE=build` builds on first use and
`off` ignores a build. A kernel is used only if it matched the float64
reference on this GPU. The tests run the kernels' own CUDA source on the CPU
through an emulator. **No GPU speed has been measured yet**; numbers from a
real GTX 1080 are welcome.

On a 1080, train in fp32 (`dtype: "float32"`). The chunked LM head is what
lets a larger batch fit in 8 GB.

## Papers

The two papers given for this work were read in full: the MVA paper (from
the uploaded PDF) and KDA+. For the others, the abstract and, where needed,
the method section were read. A one-line reason is given for each one not used.

**Used in V4.2.5**

| Paper | What it gave |
| --- | --- |
| J. Jones, *Millennium Vector Attention and Retcon Layers* (Dec 2026) | MVA in the SWA layers; the 8M scale, the small vocabulary and the AdamW + 20%-decay recipe. Retcon layers are in [HyperNix0xV5](HyperNix0xV5.md). |
| KDA+, [arXiv:2611.34051](https://arxiv.org/abs/2611.34051) | The recurrent mixer, with the chunkwise form (Eqs. 19–24) checked against the recurrence. |
| Solar Delta Attention, [arXiv:2612.08728](https://arxiv.org/abs/2612.08728) | Channel-grouped decay gates (16 channels per gate). |
| SinkTrack, [arXiv:2604.10027](https://arxiv.org/abs/2604.10027) | Anchoring generation to the context; V4.2.5 keeps the prompt's first tokens visible, which is simpler than SinkTrack's own method. |
| Attention Drift, [arXiv:2605.09992](https://arxiv.org/abs/2605.09992) | An unnormalised residual grows with depth and attention drifts; hence `loop_renorm`. |
| LightMTP, [arXiv:2610.06031](https://arxiv.org/abs/2610.06031) | Latent multi-token prediction with a cosine loss; token-level MTP hurt LM quality there. |
| IMU-1, [arXiv:2602.02522](https://arxiv.org/abs/2602.02522) | z-loss 1e-4; WSD with a 1 − √t decay over 20% (matched cosine at 70M). |
| Optimal LR schedules under functional scaling laws, [arXiv:2602.06797](https://arxiv.org/abs/2602.06797) | Theory for why a WSD-like schedule suits hard tasks. |
| LLMQ, [arXiv:2512.15306](https://arxiv.org/abs/2512.15306) | Consumer-GPU training: chunked LM head, fused cross-entropy, fused RMSNorm. |
| L20-Edu-135M, [arXiv:2606.22189](https://arxiv.org/abs/2606.22189) | Single-GPU speed tricks (SDPA, fused kernels, checkpointing). Its `torch.compile` gain is not available on Pascal. |
| *One Simple Trick* (chunking), [arXiv:2609.11936](https://arxiv.org/abs/2609.11936) | Chunked LM-head work also smooths power and clocks (1–2%). |
| Looped GPT-BERT, [arXiv:2609.09691](https://arxiv.org/abs/2609.09691) | Looping 4 layers 12 times gave a 12M model the training loss of a 30M one; supports keeping V4.1's loops at this size. |
| No single tokenizer feature predicts performance, [arXiv:2610.21679](https://arxiv.org/abs/2610.21679); Tokenizer myths, [arXiv:2611.04215](https://arxiv.org/abs/2611.04215); Lifecycle-optimal tokenization, [arXiv:2608.11361](https://arxiv.org/abs/2608.11361) | Support for a small vocabulary (hnx-mini) at this scale. |
| cuDNN Linear Attention, [arXiv:2611.36424](https://arxiv.org/abs/2611.36424) | Fused delta-rule kernels pay off, but its kernels target Blackwell; pascalfuse is the Pascal answer. |

**Read and not used here**

| Paper | Why not |
| --- | --- |
| Leviathan (continuous embedding generator), [arXiv:2601.22040](https://arxiv.org/abs/2601.22040) | A real density gain at 1.2B, but a 9% per-step overhead and an untied head; with hnx-mini the embedding is already small. A candidate for a later version. |
| Variance-Adaptive Muon, [arXiv:2601.14603](https://arxiv.org/abs/2601.14603); Muon river-valley, [arXiv:2606.21514](https://arxiv.org/abs/2606.21514) | Optimizer work: belongs with the Pressure Cooker optimizers, not the architecture. |
| Strong Teacher Not Needed, [arXiv:2605.23857](https://arxiv.org/abs/2605.23857); Perturbing Inputs Improves Distillation, [arXiv:2611.11598](https://arxiv.org/abs/2611.11598); Fused chunked KL, [arXiv:2608.03796](https://arxiv.org/abs/2608.03796) | Distillation is a trainer feature. hnx-mini's shared ids make distilling from an hnx47847 model possible later. |
| GLoBo / length volatility, [arXiv:2605.01357](https://arxiv.org/abs/2605.01357); SyRuP, [arXiv:2607.23991](https://arxiv.org/abs/2607.23991) | Decoding-time methods for long structured output and system-prompt adherence, not architecture. |
| Prompt echoing in small models, [arXiv:2609.15045](https://arxiv.org/abs/2609.15045); Task competence ≠ instruction following, [arXiv:2607.19608](https://arxiv.org/abs/2607.19608) | Analyses (echoing is driven by induction heads; small models ignore unusual instructions). Worth measuring on trained V4.2.5 models, which no change here does. |
| Sequence-length compression, [arXiv:2612.02368](https://arxiv.org/abs/2612.02368) | Near parity only from 537M up. |
| MDN, [arXiv:2605.05838](https://arxiv.org/abs/2605.05838); CARVE, [arXiv:2606.27229](https://arxiv.org/abs/2606.27229); Q-Delta, [arXiv:2606.08804](https://arxiv.org/abs/2606.08804) | Other delta-rule variants; KDA+ was chosen for its stability proof. |
| Dataset Decomposition, [arXiv:2405.13226](https://arxiv.org/abs/2405.13226) | A length curriculum: a data-pipeline feature. |

Nothing here claims V4.2.5 beats V4.2. Each change helped in its own paper, at
that paper's scale. Together, on this architecture, they still need to be
trained and measured.
