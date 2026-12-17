# HyperNix0xV3

HyperNix0xV3 is the architecture after hyperNix0x-v2. It is in 0.73.0 as an
option; it is **stable since 0.73.3.dev3** (see [Stability](#stability)). `brew new` still builds V2
unless you pass `--arch` (`-E` works too):

```bash
brew new --preset cpu-nano --arch v3 --name my-v3   # HyperNix0xV3
brew new --preset cpu-nano --name my-v2      # hyperNix0x-v2, as before
brew new --preset xl --arch v3                      # xl exists only for V3
```

`brew new --arch v3` prints what the model will cost: parameters, the attention
window and chunk, the state slots, and how much smaller its cache is than
full attention at the model's context length.

Where V3 sits between 0xV2 and 0xV4, drawn layer by layer at any preset:
[the architecture lineage](architecture/HyperNix-Lineage.html).

## The layer

Every block has two token mixers and a feed-forward, each behind a learned
gate:

- **Tidepool attention.** Each token attends, in one softmax, to:
  - the tokens in its local window (`window`, causal);
  - one summary for every earlier chunk of `chunk` tokens. A summary is
    the chunk's keys and values pooled by a learned salience score, so the
    tokens that matter most weigh most.

  Only finished chunks are summarised, so a token never sees its own
  chunk's future. Distant text stays reachable at a cost that grows with
  the number of chunks, not the number of tokens.
- **Keel state.** A small set of memory slots (`n_slots` × `slot_dim`).
  Every token reads them by attention. At the end of each chunk the slots
  are updated by a gated write from that chunk, so information can travel
  through the state without being looked up again.
- **SwiGLU feed-forward**, or a mixture of experts (`n_experts`,
  `experts_active` routed per token, with a balance loss) for `xl`.

RMSNorm before each part, rotary positions (NeoX style), grouped-query
attention, and a tied output head by default.

## Presets

| Preset | d_model | Layers | Context | Window / chunk | Slots | Parameters |
|---|---|---|---|---|---|---|
| `cpu-nano` | 128 | 4 | 1,024 | 128 / 32 | 8 | 2.0 M |
| `cpu-tiny` | 256 | 6 | 2,048 | 128 / 32 | 8 | 7.4 M |
| `cpu-small` | 384 | 8 | 4,096 | 256 / 64 | 12 | 21.0 M |
| `33m`, `micro` | 512 | 6 | 8,192 | 256 / 64 | 16 | 36.8 M |
| `small` | 1024 | 9 | 32,768 | 512 / 64 | 24 | 153 M |
| `medium` | 1280 | 18 | 65,536 | 1024 / 128 | 32 | 422 M |
| `large` | 2048 | 36 | 131,072 | 2048 / 128 | 48 | 2.0 B |
| `xl` | 4096 | 48 | 262,144 | 4096 / 256 | 64 | 106.6 B total, 16.3 B active (16 experts) |

The counts are exact (the model is built on the `meta` device to count).

## What works

- Brewer builds, trains (`brew train`; the expert balance loss is added
  for `xl`), saves (`config.json` + `model.safetensors`), reloads and
  exports to `.pt`.
- The brewer adapter and NeoOven load a V3 folder, so the runner's PyTorch
  server and HyperLink serve it. The HyperLink catalogue labels it
  `hyperNix0x-v3`.
- `config.json` carries `"arch": "hypernix0x-v3"`. That tag is how every
  loader tells V3 from V2.

## In llama.cpp

The fork that `native/ggml-hnx/build.sh` builds (`--archs-only` for these
without the quant types) knows `hnx0xv3` and `hnx0xv3-2`
([HyperNix0xV3-2](HyperNix0xV3-2.md)) as of 0.73.1, and `hnx0xv2` for V2:

```bash
hnx brew export --name my-v3 --format gguf   # → my-v3.f16.gguf, for the fork
```

The runner converts a V3 folder by itself when its llama.cpp build reports
the architecture (`hnx runtime status` lists it under `archs`), and otherwise serves it in
PyTorch as before. The graph (`native/ggml-hnx/arch/hnx0xv3.cpp`) computes
exactly what PyTorch does: `tests/quant/test_llama_hnx0xv3.py` compares the
logits, a prompt at once and a token at a time, to within 1e-4 (in practice
about 1e-7), and CI runs it against the llama.cpp it builds.

## What does not, yet

- **Constant cost per token in llama.cpp.** The fork keeps each sequence's
  token history and recomputes the context for every ubatch, so a token
  costs more as the context grows. Keeping Tidepool's window and summaries
  and Keel's slots as the state instead is the next step.
- **Experts and `max_summaries`** (the `large` and `xl` presets) are not in
  the fork yet: exporting such a model says so, and the runner serves it in
  PyTorch.
- Generation in PyTorch recomputes the whole sequence for each token.

## Stability

V3, V3-2 and V3-3 are stable since 0.73.3.dev3. The checkpoint format —
`config.json` keys and the tensor names and shapes in `model.safetensors` — is
frozen and pinned by `tests/models/test_v3x_checkpoint_format.py`: a checkpoint
made now keeps loading in later releases, and a format change would come with a
migration in `hnx-v3convert`. New config fields only ever arrive with defaults.
Presets may gain sizes; existing presets keep their shapes.
