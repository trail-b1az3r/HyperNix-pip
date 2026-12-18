# hyperNix0xv4ximage — images into HyperNix0xV4 and V4.1

New in 0.73.3.dev5, experimental. Modules: `hypernix.models.hnx0xv4ximage`
(the fused model), `hypernix.models.hnx0xv4ximage_encoders` (the encoders);
CLI: `hnx image4`.

hyperNix0xv4ximage gives a [HyperNix0xV4](HyperNix0xV4.md) or
[HyperNix0xV4.1](HyperNix0xV4.1.md) model (dense or MoE) eyes borrowed from
a released vision-language model. [hnx0xv2image](HNX0xV2Image.md) trains its
own small vision transformer and fuses with hyperNix0x-v2, LFM2.5 and
Qwen3.5; hyperNix0xv4ximage is the V4.x counterpart and starts from a
pretrained encoder instead.

```bash
hnx image4 encoders                                    # qwen3.8, qwen4, lfm3 and their repos
hnx image4 get-encoder qwen4 -o ./qwen4-eye            # just the encoder, under 1 GB
hnx brew new --preset cpu-tiny -E v4.1 --name my-v41
hnx image4 fuse ./qwen4-eye ~/.hypernix/brewer/my-v41 -o ./v41-eye
hnx image4 train ./v41-eye --data captions.jsonl --stage adapter --steps 2000
hnx image4 caption ./v41-eye photo.jpg -p "What is in this picture?"
hnx image4 info ./v41-eye
```

## The three encoders

| Name | Taken from | Tower | Output per token |
|---|---|---|---|
| `qwen3.8` | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0) | 27-layer ViT, 1152 wide, 16 heads, 16-pixel patches, learned position table plus 2D RoPE | 5120 (Qwen3.8's own merger) |
| `qwen4` | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) | the same ViT shape as Qwen3.8 | 2048 (Qwen4's own merger) |
| `lfm3` | [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B) (LFM licence) | 14 layers of gated depthwise convolution and grouped-query attention, 1024 wide, axial RoPE | 2048 (LFM3-VL's projector) |

Every encoder turns each 2x2 block of 16-pixel patches into one token, so a
512x512 image is 256 tokens. Images are resized (keeping the aspect) to give
between 16 and `--max-image-tokens` (default 256) tokens.

Qwen3.8 and Qwen4 are Qwen3-VL-style towers; the Qwen3.8 repos are
`qwen3_5` checkpoints and Qwen4's are `qwen4_moe`. `--repo` takes another repo
of the same family, for example another Qwen3.8 size or a mirror; a repo
that stores the vision tensors in FP8 is refused (use the BF16 repo).

## Download and extract

`hnx image4 get-encoder NAME -o DIR` (Python:
`hnx0xv4ximage_encoders.download(name, dir)`) does not download the model.
It reads `model.safetensors.index.json` to find the shards that hold vision
tensors, reads each of those shards' safetensors header, and then fetches
only the byte ranges of the vision tensors (`model.visual.*` for Qwen,
`vision_tower.*` and `multi_modal_projector.*` for LFM3) through
`huggingface_hub`'s file system. Qwen4-35B-A3B is about 115 GB; its encoder
is about 0.9 GB. The folder it writes:

| File | What it is |
|---|---|
| `encoder.json` | the encoder's name, family, source repo and revision, its `vision_config` (and LFM3's projector settings), and the image settings (patch, merge, mean, std) |
| `encoder.safetensors` | the tower and its merger or projector, in the checkpoint's dtype, nothing else |
| `preprocessor_config.json`, `LICENSE` | copied from the repo when it has them |

`--revision` pins a branch, tag or commit; `HF_TOKEN` is used for gated
repos. `--from DIR` extracts from a model already on disk (an `hf download`
folder) instead. The extracted weights are loaded into the tower before the
command finishes, so a repo whose tensors do not fit is an error at
download time, not at fuse time.

The towers are plain PyTorch re-implementations; running an encoder needs
neither `transformers` nor the repos' own code.

## The fused model

| Part | Trained by default | What it is |
|---|---|---|
| encoder | no (`--stage encoder` or `all`) | the extracted tower |
| adapter | yes | RMSNorm, then Linear, GELU, Linear from the encoder's width to the V4.x model's `d_model` |
| V4.x model | no (`--stage text` or `all`) | the `-E v4`, `v4-moe`, `v4.1` or `v4.1-moe` folder, unchanged |

Each `<image>` in the prompt (one is put first when the prompt has none) is
replaced by the image's tokens at the embedding level, through the new
`inputs_embeds=` argument of `HyperNix0xV4Model.forward` and
`HyperNix0xV41Model.forward`. The Engram n-gram memory sees the model's pad
id at image positions. Prompts use the hnx47847 ChatML turns
(`<|im_start|>user ... <|im_end|>`), and generation stops at `<|im_end|>` or
`<|endoftext|>`. Decoding uses the V4 and V4.1 caches, so each new token costs
one step.

Training data is JSONL: `{"image": PATH, "text": CAPTION}` or
`{"image": PATH, "prompt": ..., "response": ...}`; `image` may be a list, and
a relative path is read from beside the file. The loss is on the answer only.

`hnx image4 fuse ... --link` (`model.save(folder, text=False,
encoder=False)`) refers to the encoder and V4.x folders instead of copying
them.

## What is not done yet

* The towers were checked against each repo's tensor names and shapes and
  each model's published code, not against the original models' outputs on
  real images: nobody has yet compared a real Qwen3.8, Qwen4 or LFM3
  encoder's features from hypernix with transformers' on the same image.
* No GGUF export and no Strife or llama.cpp path: a fused model runs in
  PyTorch only.
* Video is not supported (each image is one frame, repeated over the
  temporal patch as the models' processors do).
* No trained reference adapter has been published.
