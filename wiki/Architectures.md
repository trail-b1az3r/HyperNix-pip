# Architectures — `ARCH_PRESETS` & `KNOWN_MODELS`

`hypernix` ships two registries. They solve different problems:

| Registry | Keys are | Values hold | Used by |
|---|---|---|---|
| `KNOWN_MODELS` | short names (`"nix2.5"`, `"gemma-4-e4b"`) | `ModelInfo(repo_id, arch, notes)` | `download_model`, `old_oven.preheat`, `hypernix chat` |
| `ARCH_PRESETS` | arch names (`"qwen2.5"`, `"gemma4"`, `"nix"`) | dict of config knobs | `new_oven(arch=...)` |

**`KNOWN_MODELS` resolves short names for *loading* pretrained
checkpoints.** You never need an ARCH_PRESET to load a pretrained
model — non-HyperNix `model_type` values route through
`transformers.AutoModelForCausalLM`.

**`ARCH_PRESETS` is for *building* a fresh parametric model** in the
shape of a known family. `new_oven(arch="qwen3.5", hidden_size=..., ...)`
stamps out an untrained model with the Qwen 3.5 config knobs set
correctly (rope_theta=1e7, tied embeddings, no qkv bias).

## `ARCH_PRESETS`

```python
from hypernix import ARCH_PRESETS

ARCH_PRESETS["gemma4"]
# {"attention_bias": False,
#  "model_type": "llama",       # runtime class we use for this shape
#  "rope_theta": 1_000_000.0,
#  "rms_norm_eps": 1e-6,
#  "tie_word_embeddings": True}
```

Full list at 0.73.3:

**HyperNix**
- `hypernix`

**Llama**
- `llama` — Llama 2 defaults (rope_theta=10k, untied)
- `llama3` / `llama3.1` / `llama3.3` / `llama4` — rope_theta=500k, untied
- `llama3.2` — rope_theta=500k, **tied** (small 1B/3B variants)

**Qwen**
- `qwen2` / `qwen2.5` — Qwen2 shape, attention_bias=True, rope_theta=1M, tied
- `qwen3` — Qwen3 shape, attention_bias=False, rope_theta=1M, tied
- `qwen3.5` — rope_theta=**10M**, tied
- `qwen3.6` — rope_theta=10M, **untied** (MoE)
- `qwen4` / `qwen4-35b` — Qwen4 MoE text shape, rope_theta=10M, rms_norm_eps=1e-6, untied (0.73.3)

**Mistral / Nemotron**
- `mistral` — attention_bias=False, rope_theta=1M
- `nemotron` — Llama-shape, rope_theta=500k
- `nemotron3.5-lightning` / `nemotron-3.5-lightning` — Nemotron-H hybrid (Mamba, MoE, attention), rope_theta=10k, untied (0.73.3)

**Gemma**
- `gemma` / `gemma2` — Llama-backed, rope_theta=10k, tied
- `gemma3` — rope_theta=1M, tied
- `gemma4` — rope_theta=1M, tied (matches Gemma4ForConditionalGeneration)

**Phi**
- `phi3` — rope_theta=10k, untied
- `phi4` — rope_theta=**250k**, untied

**GLM**
- `glm4` — Qwen2-backed (has qkv bias), untied
- `glm5` / `glm5.1` — Llama-backed, rope_theta=1M, untied
- `glm5.2` / `glm5.3` — GLM MoE with DSA attention, rope_theta=8M, rms_norm_eps=1e-5, no qkv bias, untied (0.73.3; `glm5.3` was a guess before and is now checked against the release)

**DeepSeek**
- `deepseek` / `deepseek-r1` — Llama-backed R1-distill shape
- `deepseek4.1-flash` — DeepSeek V4.1 Flash, rms_norm_eps=1e-20, rope_theta=10k, untied (0.73.3; see below)

**OpenAI / Nix**
- `gpt-oss` / `gptoss` — Llama-backed, rope_theta=500k
- `nix` / `nix2` — Qwen2-backed, **no qkv bias** (unlike stock Qwen2), tied

### `model_type` inside presets

Because HyperNix implements Llama and Qwen2 natively, every preset
`model_type` is one of `"hypernix"`, `"llama"`, `"qwen2"`, or
`"mistral"` — the four arches the `HyperNixModel` class can realize
directly. Presets for other families (Gemma, Phi, GLM, Nemotron, etc.)
pick whichever of those four backs their shape most closely:

- bf16-friendly, no qkv bias → `"llama"`
- needs qkv bias (like GLM4) → `"qwen2"`
- exactly Mistral's conventions → `"mistral"`

`neo_oven.ARCH_PRESETS` holds the same names with the real transformers
`model_type` instead (`glm_moe_dsa`, `qwen4_moe_text`, `nemotron_h`, …).
One of the 0.73.3 presets has no such class yet: DeepSeek V4.1 Flash's
config says `deepseek_v41`, which transformers 5.27.1 does not register
and the repo ships no code for. Its neo preset builds `deepseek_v4`
instead and `neo_oven.PROXY_MODEL_TYPES` records the swap, so
`new_oven("deepseek4.1-flash")` gives a model of V4's shape, not V4.1's.
Loading the released checkpoint needs a transformers that knows
`deepseek_v41`.

This is why, for example, `ARCH_PRESETS["gemma4"]["model_type"]` is
`"llama"`. It's the runtime-class proxy, not the HF-side `model_type`.

## `KNOWN_MODELS`

```python
from hypernix import KNOWN_MODELS, resolve_repo_id, resolve_model_info

resolve_repo_id("nix2.5")          # -> "ray0rf1re/Nix2.5"
resolve_model_info("gemma-4-e4b")  # -> ModelInfo(repo_id="google/gemma-4-E4B-it",
                                   #             arch="auto",
                                   #             notes="Gemma 4 E4B it …")
```

Key sections (see the source for the full list — 60+ entries at v0.41):

### HyperNix native
`hyper-nix.1`, `hyper-nix`, `hypernix`, `nano-nano-v4`, `nano-nano`,
`nano-mini-6.99-v2`, `nano-mini`, `nano-nano-927-v3`, `nano-nano-927`

### Nix (ray0rf1re/nix collection, Qwen2-shape)
`nix`, `nix2.5`, `nix2.6`, `nix2.6-m`, `nix2.6-mm`, `nix-2.7a`, `nix2.7`

### Llama 3.x (gated)
`llama-3.1-8b`, `llama-3.1-8b-instruct`, `llama-3.2-1b`, `llama-3.2-3b`,
`llama-3.3-70b-instruct`

### Qwen 2.5 / 3 / 3.5 / 3.6
`qwen2.5-0.5b`, `qwen2.5-7b`, `qwen2.5-7b-instruct`, `qwen2.5-coder-7b`,
`qwen3-0.6b`, `qwen3-8b`,
`qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`, `qwen3.5-9b`,
`qwen3.5-27b`, `qwen3.5-35b-a3b`, `qwen3.5-122b-a10b`, `qwen3.5-397b-a17b`,
`qwen3.6-35b-a3b`, `qwen4-35b-a3b` (also `qwen4-35b`), `qwen4-35b-a3b-fp8`

### Gemma 2 / 3 / 4
`gemma-2-2b`, `gemma-2-9b`, `gemma-2-27b`,
`gemma-3-1b`, `gemma-3-4b`,
`gemma-4-e2b`, `gemma-4-e4b`, `gemma-4-26b-a4b`, `gemma-4-31b`

### Phi
`phi-3-mini`, `phi-3.5-mini`, `phi-4`

### DeepSeek
`deepseek-r1-distill-llama-8b`, `deepseek-r1-distill-qwen-7b`,
`deepseek-v2-lite`, `deepseek-v3`, `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017`

### GLM
`glm-4-9b-chat`, `glm-4.1v`, `glm-5`, `glm-5.1`, `glm-5.1-fp8`, `glm-5.2`, `glm-5.2-fp8`, `glm-5.3`, `glm-5.3-bf16`

### Mistral / NVIDIA / gpt-oss
`mistral-7b-instruct`, `mixtral-8x7b-instruct`,
`nemotron-4-15b`, `llama-3.1-nemotron-70b-instruct`, `mistral-nemo-12b`,
`nemotron-3.5-lightning`, `nemotron-3.5-lightning-nvfp4`, `nemotron-3.5-lightning-base`,
`gpt-oss-20b`, `gpt-oss-120b`

### New in v0.71.4b2
`kimi-k3`, `claude-sonnet-4.6` (API), `claude-sonnet-5` (API), `claude-opus-4.8` (API),
`claude-haiku-4.5` (API), `fable-5`, `gpt-4o` (API), `gpt-5.6-terra` (API),
`gpt-5.6-sol` (API), `gpt-5.5` (API), `deepseek-r1`, `deekseek-v4flash`,
`qwen3.7-plus`, `gemma-4-27b`

### New in 0.73.3

| Name | Repo | Shape (from the release's `config.json`) |
|---|---|---|
| `glm-5.2`, `glm-5.2-fp8` | `zai-org/GLM-5.2` | `glm_moe_dsa`: 78 layers, width 6144, 256 experts (8 routed + 1 shared), 1M context |
| `glm-5.3`, `glm-5.3-bf16` | `zai-org/GLM-5.3` | the same shape as 5.2; the main repo's weights are FP8 |
| `qwen4-35b-a3b`, `qwen4-35b`, `qwen4-35b-a3b-fp8` | `Qwen/Qwen4-35B-A3B` | `qwen4_moe`: 40 layers (3 linear-attention to 1 full), width 2048, 256 experts top-8, vision tower |
| `nemotron-3.5-lightning` (`-nvfp4`, `-base`) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `nemotron_h`: 52 layers of Mamba, MoE and attention, width 2688, 128 experts top-6 |
| `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017` | `deepseek-ai/DeepSeek-V4.1-Flash` | `deepseek_v41`: 40 layers, width 5120, 384 experts top-6; needs a transformers with `deepseek_v41` |

## HyperNix's own architectures

HyperNix builds five generations of its own decoder. The
[architecture lineage page](architecture/HyperNix-Lineage.html) draws
them one step at a time, from a Qwen2 decoder to 0xV4, at every preset,
with each layer's parameters and the decode cache. Every number below
is read from the model code (built on PyTorch's `meta` device); run
`python scripts/render_arch_lineage.py` to redraw the page.

| Architecture | Module | What it adds | Page |
|---|---|---|---|
| hyperNix0x-v2 | `hypernix.training.brewer` | sliding-window attention on odd layers, no qkv bias | below |
| HyperNix 0xV3 | `hypernix.models.hnx0xv3` | Tidepool attention (window + pooled chunk summaries) and the Keel slot state | [HyperNix0xV3](HyperNix0xV3.md) |
| HyperNix 0xV3-2 | `hypernix.models.hnx0xv3_2` | a looped core with shared weights, skip gates, a tool layer | [HyperNix0xV3-2](HyperNix0xV3-2.md) |
| HyperNix 0xV3-3 | `hypernix.models.hnx0xv3_3` | V3-2 with a TurboQuant compact KV cache | [HyperNix0xV3-3](HyperNix0xV3-3.md) |
| HyperNix 0xV4 / 0xV4-MoE | `hypernix.models.hnx0xv4` | Gated DeltaNet-2, sliding-window attention every second layer, Engram n-gram memory; MoE variant | [HyperNix0xV4](HyperNix0xV4.md) |
| HyperNix 0xV4.1 / 0xV4.1-MoE | `hypernix.models.hnx0xv4_1` | V4 with sliding-window and Tidepool attention in turn, Keel memory on the Tidepool layers, a looped core and a TurboQuant KV cache | [HyperNix0xV4.1](HyperNix0xV4.1.md) |
| HyperNix 0xV4.2 / 0xV4.2-MoE | `hypernix.models.hnx0xv4_2` | V4.1 with value residuals, gated attention, QK-norm, Canon layers and LayerNorm scaling (experimental, 0.73.4.dev1) | [HyperNix0xV4.2](HyperNix0xV4.2.md) |
| HyperNix 0xV4.2.5 / 0xV4.2.5-MoE | `hypernix.models.hnx0xv4_2_5` | V4.2 for models under 15M parameters on the hnx-mini tokenizer: KDA+, grouped decay, Millennium Vector Attention, prompt anchors, loop renorm, LightMTP; fused GTX 1080 kernels (experimental, 0.73.4.dev1) | [HyperNix0xV4.2.5](HyperNix0xV4.2.5.md) |
| HyperNix 0xV5 | `hypernix.models.hnx0xv5` | V4.2.5 whose coda is weight-shared dual-stream Retcon layers (chunk revision with one chunk of lookahead, exactly causal), under 15M parameters (experimental, 0.73.4.dev1) | [HyperNix0xV5](HyperNix0xV5.md) |
| hyperVox | `hypernix.models.hypervox` | text-to-speech: a 1.175M-parameter character-to-waveform model (FastSpeech-style acoustic model, learned alignment, Vocos-style iSTFT vocoder) for open female-voice datasets, trainable on a GTX 1080; architecture only, untrained (experimental, 0.73.4.dev3) | [HyperVox](HyperVox.md) |
| hyperNix0xv4ximage | `hypernix.models.hnx0xv4ximage` | images into V4.x: a Qwen3.8, Qwen4 or LFM3 vision encoder and an adapter in front of a V4 or V4.1 model | [HNX0xV4xImage](HNX0xV4xImage.md) |

### Brewer presets (`hnx brew`): hyperNix0x-v2

The `hypernix.brewer` module defines the **hyperNix0x-v2** family of from-scratch
architecture presets. These are used for building new models, not loading pretrained checkpoints.

| Preset | CLI alias | Layers | d_model | Params | ctx |
|---|---|---|---|---|---|
| `hypernix0x_v2_cpu_nano` | `cpu-nano` | 4 | 128 | 2.07M | 512 |
| `hypernix0x_v2_cpu_tiny` | `cpu-tiny` | 6 | 256 | 9.21M | 1024 |
| `hypernix0x_v2_cpu_small` | `cpu-small` | 8 | 384 | 26.5M | 2048 |
| `hypernix0x_v2_33m` | `33m`, `micro` | 6 | 512 | 33.6M | 4096 |
| `hypernix0x_v2_small` | `small` | 9 | 1024 | 134M | 20482 |
| `hypernix0x_v2_medium` | `medium` | 18 | 1280 | 362M | 40964 |
| `hypernix0x_v2_large` | `large` | 36 | 2048 | 1.69B | 103724 |

Embeddings are tied, so each is counted once. Before 0.73.3 this table
gave ~458M, ~918M and ~3.5B for small, medium and large; the code builds
the sizes above.

The three `cpu-*` presets are sized to train on a CPU in a sitting
rather than to be good — they exist so the pipeline can be exercised
end to end without a GPU.

The **33m** preset (`hypernix0x_v2_33m`) was added in v0.71.4b2. It targets lightweight edge
devices, fast inference, and image text-to-text models (Vision support), with 33,630,720 parameters
(`n_layers=6`, `d_model=512`, `n_heads=16`, `n_kv_heads=4`, GQA, sliding window `1024`).

### HyperNix 0xV3 and 0xV3-2 / 0xV3-3 presets

0xV3-3 has V3-2's weights, so the two share a parameter count. Depth run
is prelude + core × passes + coda + the tool layer.

| Preset | 0xV3 layers | 0xV3 params | V3-2/V3-3 blocks (prelude + core × passes + coda) | Depth run | V3-2/V3-3 params | d_model | ctx |
|---|---|---|---|---|---|---|---|
| `cpu-nano` | 4 | 2.03M | 1 + 2 × 2 + 1 | 7 | 2.28M | 128 | 1024 |
| `cpu-tiny` | 6 | 7.35M | 1 + 4 × 2 + 1 | 11 | 8.24M | 256 | 2048 |
| `cpu-small` | 8 | 21.0M | 2 + 4 × 2 + 2 | 13 | 22.9M | 384 | 4096 |
| `33m` (`micro`) | 6 | 36.8M | 1 + 4 × 2 + 1 | 11 | 40.2M | 512 | 8192 |
| `small` | 9 | 153M | 2 + 5 × 2 + 2 | 15 | 167M | 1024 | 32768 |
| `medium` | 18 | 422M | 4 + 10 × 2 + 4 | 29 | 443M | 1280 | 65536 |
| `large` | 36 | 1.99B | 9 + 18 × 2 + 9 | 55 | 2.05B | 2048 | 131072 |
| `xl` | 48 | 107B (16.3B active, 16 experts) | 12 + 24 × 2 + 12 | 73 | 109B (16.6B active) | 4096 | 262144 |
| `gtx1080` | — | — | 1 + 4 × 3 + 2 | 16 | 83.9M | 768 | 4096 |

0xV3-3 keeps the newest 32 keys and values per layer exact and stores the
rest at 3 bits by default.

### HyperNix 0xV4 and 0xV4-MoE presets

| Preset | Layers | d_model | 0xV4 params (active) | 0xV4-MoE params (active) | Experts | ctx |
|---|---|---|---|---|---|---|
| `cpu-nano` | 4 | 128 | 7.44M (7.16M) | 8.30M (7.45M) | 4 | 512 |
| `cpu-tiny` | 6 | 256 | 19.6M (18.0M) | 32.6M (19.6M) | 8 | 1024 |
| `small` | 12 | 768 | 162M (134M) | 691M (162M) | 16 | 4096 |
| `medium` | 24 | 1024 | 489M (389M) | 4.48B (694M) | 32 | 4096 |
| `large` | 24 | 2048 | 1.86B (1.46B) | 34.9B (3.49B) | 64 | 8192 |
| `gtx1080` | 12 | 768 | 162M (134M) | 691M (162M) | 16 | 2048 |

Active leaves out the experts not chosen and every n-gram table row but
the one looked up. Layer by layer:
[0xV4](architecture/HyperNix0xV4.html), [0xV4-MoE](architecture/HyperNix0xV4-MoE.html),
[0xV3-3](architecture/HyperNix0xV3-3.html).

### hyperNix0x-v2 in Neo oven

Since 0.72.4.dev10, Neo oven loads and trains the Brewer family
directly. `hypernix.models.brewer_adapter` is the bridge:

```python
from hypernix.models import neo_oven

model, config = neo_oven.preheat_brewed("./checkpoints/run-3.pt")
fresh        = neo_oven.new_brewed("small")
```

Plain `neo_oven.preheat(path)` also works: it recognises a Brewer
checkpoint and routes itself, so a path that used to fail now loads.

Recognition looks inside the file rather than trusting the extension. A
directory is identified by `d_model` and `n_layers` in its
`config.json` — together those are Brewer's and nothing else's, since
`HyperNixConfig` and every HF config use `hidden_size` and
`num_hidden_layers`. A `.pt` is a zip whose `data.pkl` member holds the
pickled object graph, so the top-level keys are read out of the first
64 KB of that member as literal bytes. Nothing is unpickled to answer
the question: `torch.load` on an untrusted file executes code, and
*"is this one of ours"* must never be the reason to run it.

The adapter is an `nn.Module` subclass rather than a proxy, so `.to()`,
`.parameters()`, `state_dict()`, gradient checkpointing and the
optimizer all keep working without knowing it exists. What it exists for
is one argument position:

```python
BrewerModel.forward(input_ids, attn_mask)   -> logits
neo_oven  calls  model(ids, labels=labels)  -> {"loss": ...}
```

Passed straight through, `labels` binds to `attn_mask`, and a tensor of
token ids gets used as an additive attention mask. That runs. It stays
finite. It trains into noise and never raises, which is the worst shape
a bug can have — so the binding is the adapter's whole job.

`wrap()` is idempotent and a no-op for anything that already speaks the
convention, so passing an HF model or an already-wrapped one back
through returns it unchanged.

### `arch="auto"` vs native

`ModelInfo.arch == "auto"` means the loader will use
`transformers.AutoModelForCausalLM`. This is correct for model types
without a native HyperNixModel implementation (`gemma4`, `qwen3_5`,
`qwen3_5_moe`, `glm_moe_dsa`, `phi3`, …). The other values
(`"hypernix"`, `"llama"`, `"qwen2"`, `"mistral"`) pick the matching
native path.

## Adding new entries

`KNOWN_MODELS` lives in
[`src/hypernix/models/download.py`](../src/hypernix/models/download.py).
`ARCH_PRESETS` lives in
[`src/hypernix/models/old_oven.py`](../src/hypernix/models/old_oven.py). Both are plain
Python dicts — add an entry, run the tests, open a PR.

For a KNOWN_MODELS entry, confirm the HF repo with a quick
`huggingface_hub.snapshot_download(..., allow_patterns=["config.json"])`
and make sure the `arch` string matches what `load_snapshot` will do
with it (`"auto"` for unfamiliar model_types).

For an ARCH_PRESET, verify against the official config.json on the
Hub: `rope_theta`, `rms_norm_eps`, `tie_word_embeddings`,
`attention_bias` are the four knobs that matter.
