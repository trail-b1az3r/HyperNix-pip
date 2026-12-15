# HyperNix0xV4

New in 0.73.2, experimental. Module: `hypernix.models.hnx0xv4`;
built with `hnx brew new --preset NAME -E v4`, or `-E v4-moe` for
**HyperNix0xV4-MoE**.

```bash
hnx brew new --preset cpu-tiny -E v4 --name my-v4        # writes the hnx47847 tokenizer beside it
hnx brew train --name my-v4 --data corpus.txt            # trains on the tokenizer's tokens
```

Every layer of every preset, in colour, with its parameters and what it
keeps while decoding: [HyperNix0xV4 layers](architecture/HyperNix0xV4.html) and
[HyperNix0xV4-MoE layers](architecture/HyperNix0xV4-MoE.html).
How V4 grew out of Qwen2, 0xV2 and 0xV3, step by step at any preset:
[the architecture lineage](architecture/HyperNix-Lineage.html).
[HyperNix0xV4.1](HyperNix0xV4.1.md) adds Tidepool attention, Keel memory,
looping and a TurboQuant cache to V4.

V4 has three new parts:

* Gated DeltaNet-2 as the main token mixer.
* Sliding-window attention between the DeltaNet-2 layers.
* An n-gram memory whose size grows with the model.

It uses its own 47,847-token tokenizer.

## Gated DeltaNet-2

From Hatamizadeh, Choi and Kautz, [*Gated DeltaNet-2: Decoupling Erase and
Write in Linear Attention*](https://arxiv.org/abs/2605.22791).

Each head keeps a `d_k × d_v` state and updates it once per token:

```
S_t = (I − k_t (b_t ⊙ k_t)ᵀ) Diag(α_t) S_{t−1} + k_t (w_t ⊙ v_t)ᵀ        o_t = S_tᵀ q_t
```

Gated DeltaNet (and KDA) gate erasing and writing with one scalar `β`.
DeltaNet-2 gives each its own channel-wise gate:

* **Erase gate** `b_t = σ(W_b x)`, over the key dimension. `erase_range=2`
  allows `[0, 2]`, the paper's variant for state tracking.
* **Write gate** `w_t = σ(W_w x)`, over the value dimension.
* **Decay** `α_t = exp(−exp(a) ⊙ softplus(W_f x + δ))`, per channel, with
  `a` per head.

The queries, keys and values pass through:

1. A short causal convolution.
2. SiLU.
3. Per-head L2 normalisation (queries and keys only).

The output is RMS-normalised per head and gated by `SiLU(W_g x)`.

Training uses the paper's chunkwise form: one unit-triangular solve per
64-token chunk, then the state is carried from chunk to chunk. Decoding
runs the recurrence one token at a time. The tests check that the two
agree, and that tying the two gates (`b = w = β`, a scalar `α`) gives
exactly Gated DeltaNet's update.

**Difference from the paper:** the per-token log-decay has a floor of
`decay_floor` (−1 by default). Each step therefore keeps at least e⁻¹ of
each channel, and the chunk form's `exp(−G)` factors stay inside float32.
Content is still removed as fast as the model wants: the erase gate does
that, not the decay.

## Sliding-window attention

Every `attn_every`-th layer is grouped-query attention with RoPE over the
last `window` tokens. The default `attn_every=2` alternates DeltaNet-2 and
attention layers, which is the paper's hybrid cell [GDN-2, MLP, SWA, MLP].
`attn_every=0` gives a purely recurrent model.

## N-gram memory (Engram)

From DeepSeek, [*Conditional Memory via Scalable
Lookup*](https://arxiv.org/abs/2601.07372).

The memory sits at two layers: an early one and the middle one, as in
Engram's layers 2 and 15 of 30. At those layers, before the token mixer:

1. **Fold variants.** Tokens that differ only in case, accents or spacing
   are folded into one id. hnx47847 folds 13,199 of its tokens this way.
2. **Hash.** The last 2 and 3 tokens are hashed into prime-sized
   embedding tables by `ngram_heads` hash heads per order.
3. **Gate.** The concatenated lookups are gated by their agreement with
   the hidden state: a signed square root, then a sigmoid.
4. **Convolve.** The result passes a zero-initialised causal depthwise
   convolution, so a new model starts with the memory adding only its
   gated values.

The tables train at `ngram_lr_scale` (5×) the base learning rate, with no
weight decay. `model.param_groups(lr)` returns the optimizer groups, and
brew uses them.

**The memory grows with the model.** A lookup costs almost nothing, so the
tables are where V4 adds parameters without adding compute. Unless
`ngram_table` sets the rows per table:

* **V4:** the tables are sized to `ngram_ratio` (0.3) of the backbone's
  parameters.
* **V4-MoE:** they are sized to `moe_memory_share` (a quarter) of the
  sparse budget, with the experts that are not active taking the other
  three quarters. That is the split Engram found best (about 20–25% to
  memory).

| preset | V4 | of which n-gram tables | V4-MoE | V4-MoE per token |
|---|---|---|---|---|
| cpu-nano | 7.4 M | 0.36 M | 8.3 M (0.3 M tables) | 7.4 M |
| cpu-tiny | 19.6 M | 1.9 M | 32.6 M (3.5 M tables) | 19.6 M |
| small | 162 M | 31 M | 691 M (135 M tables) | 162 M |
| medium | 489 M | 105 M | 4.5 B (0.95 B tables) | 694 M |
| large | 1.86 B | 0.42 B | 34.9 B (7.9 B tables) | 3.5 B |

(Most of each model's parameters at the small sizes are hnx47847's 47,847-row
embedding, tied to the output head.)

## V4-MoE

Each MLP becomes `n_shared_experts` always-on experts plus `n_experts`
routed ones. Each token uses `experts_active` routed experts, chosen by
softmax top-k. A switch-style balance loss is added in `aux_loss`.

## The tokenizer: hnx47847

`hypernix.vocab` ships hnx47847: a byte-level BPE of exactly 47,847
tokens. It was trained on:

* FineWeb-Edu.
* The Stack's small permissive split, in 20 languages.
* Wikipedia in eight other languages.

Its properties:

* Every string encodes and decodes back exactly.
* Digits are split one by one.
* The special tokens have fixed ids: ChatML (`<|im_start|>`, `<|im_end|>`),
  tool calls, `<think>`, fill-in-the-middle, and 16 reserved.

`python -m hypernix.vocab.train` rebuilds it.

## Running it

* **Generation and serving:** a V4 folder runs everywhere a V3 folder runs
  in PyTorch: NeoOven and HyperLink's PyTorch server, `hypernix.wrap`
  (Transformers, lm-eval), and Benchie.
* **Decoding:** generation decodes one token at a time through `V4Cache`:
  the DeltaNet-2 states, the attention window and the n-gram history.
  Cached decoding equals the full pass.
* **GGUF:** `brew export --format gguf` (or `hnx quant convert`) writes
  the `hnx0xv4` architecture (`hypernix.models.hnx0xv4_gguf`): the
  DeltaNet-2 tensors, the attention, the experts and the n-gram tables,
  with the hashing (table sizes, int64 multipliers, token folding), the
  hnx47847 tokenizer and its chat template in the metadata.
* **Strife:** runs `hnx0xv4` files on the CPU, and its OpenAI-compatible
  server serves them (`python -m hypernix.strife.server --model m.gguf`,
  HyperLink's `strife` backend, the Lab's Strife engine). Logits equal
  PyTorch's to 1e-5, for whole prompts and token by token.
* **llama.cpp fork:** `native/ggml-hnx/build.sh` adds `hnx0xv4`
  (`arch/hnx0xv4.cpp`). It uses hybrid memory: a sliding-window KV cache,
  plus recurrent rows for the DeltaNet-2 and n-gram state. The recurrence
  and the hashing run as CPU custom ops. Logits equal PyTorch's within the
  f16 KV window, and `llama-server` serves it. Stock llama.cpp cannot load
  it.
