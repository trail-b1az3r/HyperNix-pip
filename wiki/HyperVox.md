# HyperVox

New in 0.73.4.dev3, experimental.

## hyperVox v2 (Phonon architecture)

Module: `hypernix.models.hypervox_flow`. It needs Transformers 5.21 or later.

hyperVox v2 replaces the FastSpeech-style model below with the architecture of
Gradium's [Phonon](https://huggingface.co/gradium/phonon-31m-en) (Apache 2.0),
which builds on Kyutai's Pocket TTS:

- A causal transformer reads the text (Phonon's SentencePiece tokenizer), then
  the audio as continuous 32-dimensional codec latents, one per 80 ms frame
  (12.5 Hz).
- A flow head turns each position's hidden state into the next latent. It is
  trained with Lagrangian self-distillation (LSD), so it samples in one step.
  An end-of-speech head says when to stop.
- A neural codec turns the latents into 24 kHz audio.

The network is `transformers`' `GradiumPhononTTSForConditionalGeneration`,
built from a config, and its loss is Kyutai's LSD recipe.

Gradium publishes only its codec's decoder. hyperVox v2 therefore uses Kyutai's
Pocket TTS codec (`eustlb/pocket-tts-audio-tokenizer`, a conversion of Kyutai's
CC BY 4.0 codec): its encoder makes the training targets and its decoder speaks
them. The two codecs' latent spaces differ. On one LJSpeech clip, Kyutai latents
decoded by Gradium's decoder scored 2.45 mel L1, against 0.65 with Kyutai's own
decoder. So Phonon's released weights cannot be fine-tuned on new audio, and
hyperVox v2 trains from scratch. phonon-6.8m-en and phonon-40m-en are gated and
CC BY-NC 4.0, so the `7m` and `40m` presets are our own scalings of
phonon-31m-en's configuration, not copies of those models.

| Preset | Parameters | Shape (d_model / FFN / layers / heads; flow head width × layers) |
| --- | --- | --- |
| `7m` | 7,115,969 | 224 / 896 / 6 / 4; 256 × 6 |
| `31m` | 30,786,113 | 512 / 2048 / 6 / 8; 512 × 6 (phonon-31m-en's own) |
| `40m` | 39,522,113 | 512 / 2048 / 8 / 8; 576 × 6 |

Each parameter count leaves out the training-only loss weighting (2,241
parameters) and the codec (20.1M, kept frozen).

All sources train together as **one voice**, in one run:

```bash
# once per source, as before: ClipStores at their own rates
python -m hypernix.models.hypervox_train prepare --datasets ljspeech,tiny-voca,genshin --out data/female3
# encode every store to 24 kHz codec latents in one LatentStore (50 held-out clips per source)
python -m hypernix.models.hypervox_flow prepare --stores data/female3,data/librivox-f,data/anispeech-f --out data/v2
# train; run it again to resume from OUT/ckpt.pt
python -m hypernix.models.hypervox_flow train --data data/v2 --out runs/hypervox-v2 --preset 31m \
    --hub-repo you/Tessa --name Tessa
```

The trainer trains in fp32 with AdamW, warmup and a cosine schedule. Its batches
hold about `--max-frames` frames (2,000 frames is 160 s of audio). Every
`--save-every` steps it computes the validation loss and writes a sample of a
fixed sentence. It also saves `ckpt.pt` and `model/`, the weights for
`from_pretrained`. With `--hub-repo` it uploads that step as a version, and the
model card lists every version with audio, plus the credits of each source.
On GPUs below compute capability 7.5 cuDNN is switched off. If torchvision is
installed but fails to import (for example, it was built for another CUDA than
PyTorch), transformers is told it is missing, because TTS does not use it.

## hyperVox v1 (FastSpeech style)

Module: `hypernix.models.hypervox`.

hyperVox is a text-to-speech family with two presets. Both are sized to train
in fp32 on one GTX 1080 (8 GB).

| Preset | Inference parameters | Target |
| --- | --- | --- |
| `1m` (hyperVox) | 1,175,453 | 1.175M |
| `mini` (hyperVox-mini) | 562,869 | 563.5K |
| `plus` (hyperVox-plus, looped) | 2,463,077 | 4.125 × 563.5K + 137.5K = 2,461,938 |

`hypernix.models.hypervox_train` prepares LJSpeech and trains either preset
(see [Training](#training)). No trained weights are published yet, and nothing
here claims a quality level.

```python
import torch
from hypernix.models import hypervox as hv

cfg = hv.preset("1m")
model = hv.HyperVoxModel(cfg)
print(model.param_report())          # inference_total: 1175339

tok = hv.HyperVoxTokenizer()
ids = torch.tensor([tok.encode("Hello there.")])
wav, mel = model.eval().synthesize(ids)   # noise until it is trained
```

## How it works

```
characters ─► TextEncoder ─► DurationPredictor ─┐
                 (FFT blocks)  pitch + energy ─────┴─► length regulator
                               (VarianceAdaptor)              │
                                                              ▼
waveform ◄─ iSTFT ◄─ Vocoder (ConvNeXt) ◄─ log-mel ◄─ MelDecoder (FFT blocks)
```

| Part | What it is | `1m` | `mini` |
| --- | --- | --- | --- |
| `encoder` | character embedding and feed-forward Transformer blocks (self-attention plus conv FFN): 3 at d = 96 (`1m`), 2 at d = 64 (`mini`) | 302,016 | 102,400 |
| `duration` | 2 conv layers predicting `log(1 + frames)` per character | 55,969 | 25,025 |
| `variance` | pitch and energy predictors (2 conv layers each) and their embeddings, added back to the encoder output | 86,370 | 33,442 |
| `decoder` | 3 feed-forward Transformer blocks and a projection to 80 mel bands | 305,936 | 154,896 |
| `vocoder` | Vocos-style: 3 ConvNeXt blocks (width 128 / 80) predict STFT magnitude and phase, inverse STFT (n_fft 1024, hop 256) | 425,162 | 247,106 |
| **inference total** | | **1,175,453** | **562,869** |
| `aligner` (training only) | RAD-TTS-style key/query convs scoring each (mel frame, character) pair | 128,848 | 92,944 |
| `Discriminator` (training only, separate module) | multi-period (2, 3, 5, 7, 11) and multi-resolution spectrogram | 240,864 | 240,864 |

- **Pitch and energy (intonation).** Without them the decoder has to guess
  the melody of a sentence, and speech comes out flat. `pitch_track` measures
  the pitch of every frame during training, on the GPU (YIN: the first dip of
  the normalised difference function under 0.25, refined to its minimum, so
  there are no octave errors). Frame pitch and loudness are averaged per
  character over the learned alignment. Two predictors learn them from text,
  and their values are embedded and added to the encoder output, as in
  FastPitch / FastSpeech 2. Training feeds the measured values in; synthesis
  uses the predicted ones. `synthesize(pitch_shift=semitones,
  pitch_range=factor)` moves or widens the voice's pitch. Configs saved
  before this have `variance: false` and load as they were.
- **Looped (`plus`).** `loops: 2` runs the encoder's 2 blocks and the
  decoder's 3 twice each with the same weights, with a learned loop embedding
  telling each pass which it is. That gives an effective depth of 4 + 6 for
  the parameters of 2 + 3 blocks. `plus` has d_model 128, 4 heads, FFN 384
  and a width-176 vocoder, 2,463,077 parameters in all. `loops: 1`, the
  default, is the plain model and adds nothing.
- **Text is characters, not phonemes.** The model needs no espeak (GPL) or
  other G2P tool. `HyperVoxTokenizer` strips accents, lower-cases, spells out
  integers (including `1,205`) and turns any character outside its 40
  symbols into a space. Abbreviations such as "Dr." are not expanded.
- **Alignment is learned.** The aligner is trained with the forward-sum (CTC)
  loss. `maximum_path` (monotonic alignment search) turns it into hard
  durations, which train the duration predictor and expand the encoder output
  for the decoder. `beta_binomial_prior` speeds up early alignment. No
  external aligner or pre-computed durations are needed.
- **The vocoder does not upsample.** It works at the mel frame rate and
  lets the inverse STFT make the samples. That is what lets a vocoder this
  small fit in the budget.
- **Several voices.** `n_speakers > 1` adds a speaker embedding for training
  on several female speakers at once. It adds `n_speakers × 96` parameters.

## Losses

- `acoustic_losses(out, mel, text_lens, mel_lens, bin_weight)`: mel L1,
  log-duration MSE, forward-sum alignment, and the binarisation loss (set
  `bin_weight` to 1 once alignments settle, as in RAD-TTS).
- `vocoder_losses(fake, real, mel_fn, disc)`: mel L1 (weight 45) and a
  multi-resolution STFT loss, plus LSGAN and feature matching when a
  `Discriminator` is passed.
- `discriminator_loss(disc, fake, real)`.

`MelSpectrogram` computes the targets with the same HTK filterbank as
`hypernix.audio.features`.

## Datasets

`hv.DATASETS` lists open, non-gated sets with permissive licences. The
licences were checked on the Hugging Face dataset cards on 2026-12-30. Check
them again before training.

| Dataset | Licence | Use |
| --- | --- | --- |
| `keithito/lj_speech` | Unlicense (public domain) | one female speaker, about 24 h, 22.05 kHz. The natural first stage. |
| `mythicinfinity/libritts_r` | CC BY 4.0 | keep the speakers marked F in its speaker list; resample from 24 kHz |
| `MikhailT/hifi-tts` | CC BY 4.0 | keep the female speakers; resample from 44.1 kHz |

CC BY 4.0 needs attribution in the model card.

## Training

`pip install 'hypernix[tts]'` adds pyarrow, which reading the Hub's Parquet
export needs. Then:

```bash
# once: download LJSpeech (about 3.8 GB) and write it as int16 audio plus an index
python -m hypernix.models.hypervox_train prepare --out data/ljspeech

# train hyperVox-mini on the GTX 1080; run the same command again to resume
python -m hypernix.models.hypervox_train train --data data/ljspeech \
    --out runs/hypervox-mini --preset mini --device cuda
```

To train on more than one voice, name the sets:
`prepare --datasets ljspeech,tiny-voca`. Each becomes its own speaker, the
model gets a speaker embedding (`n_speakers`, 64 parameters per voice on
`mini`), and validation holds out `--val` clips per speaker.

| `--datasets` name | Source | Licence | What is kept |
| --- | --- | --- | --- |
| `ljspeech` | `keithito/lj_speech` | Unlicense (public domain) | everything (one female speaker) |
| `tiny-voca` | `n4ze3m/tiny-voca` | CC BY 4.0 | the female voice F2, and only clips whose ASR check scored a WER of 0.1 or less. It is synthetic speech made with Qwen3-TTS from LibriTTS-R text. |
| `genshin` | `simon3000/genshin-voice` | **All rights reserved** (COGNOSPHERE) | the English (US) lines of Lumine ("Heroine"), Amber, Jean and Raiden Shogun (with "Ei"), merged into one voice. Lines with markup, placeholders or fewer than two words, and clips under 0.8 s, are dropped. |
| `librivox-characters` | `RPGForgeAI/librivox-character-voices` | CC0 (LibriVox drama) / CC BY 4.0 (LibriTTS-R, VCTK) | the 1,855 female clips (its `gender` label), 5–30 s each, one acted or read voice per clip; train with `--max-seconds 30` and a smaller batch |
| `anispeech` | `ShoukanLabs/AniSpeech` | MIT per its card; the clips are anime voice acting, whose rights belong to their owners | the first 8 of 38 shards, and only voices whose median pitch is 185 Hz or more, as a stand-in for female (it has no gender labels) |

`genshin` is not openly licensed: the voice lines belong to the game's
publisher. Use it only where you are entitled to. The four characters are
merged into one speaker, so a trained model has no switch for any one
character's voice. With `--hub-repo`, the model card gets a Credits section:
Genshin Impact, © COGNOSPHERE (HoYoverse); English voices Sarah Miller-Crews
(Lumine), Kelly Baskin (Amber), Stephanie Southerland (Jean) and Anne Yatco
(Raiden Shogun / Ei), per the published cast; and the dataset's collectors.

Audio at another rate (tiny-voca is 24 kHz) is resampled to 22,050 Hz with
scipy's polyphase filter when scipy is installed. tiny-voca is FLAC, which
`soundfile` reads.

On a GPU below compute capability 7.5, such as the GTX 1080, the trainer
switches cuDNN off. cuDNN 9.x refuses those cards, while PyTorch's own CUDA
kernels still run on them.

One loop trains both halves from the same batches:

- **Acoustic model** on whole utterances (up to `--max-seconds`, default 12).
  The binarisation loss starts at `--bin-start` (5,000).
- **Vocoder** on random `--segment`-sample crops of the real audio (8,192). The
  discriminator and the GAN losses run from the first step (`--disc-start 0`),
  as HiFi-GAN and Vocos train. A later start trains faster at first, but the
  vocoder sounds buzzy until the GAN begins.

The defaults are batch 16, 200,000 steps and AdamW. The acoustic learning
rate is 1e-3 and the vocoder's 5e-4, each with a 2,000-step warmup and a
cosine decay to 10%. Every option has a `--flag`; see `--help`.

The run directory holds:

- `ckpt.pt`: model, discriminator, optimisers, schedulers, step and RNG.
  It is written atomically every `--save-every` steps and on Ctrl-C, and
  `train` resumes from it.
- `model/`: the latest weights (`HyperVoxModel.from_pretrained`).
- `metrics.jsonl`: losses, learning rate and seconds per step. Validation
  losses on the 100 held-out clips are added at each save.
- `samples/`: every `--sample-every` steps, a synthesised sentence
  (`*_tts.wav`) and a vocoder resynthesis of a held-out clip (`*_vocoder.wav`).

**Sharing a vocoder.** The vocoder only sees mel spectrograms, so models
with the same mel settings can swap vocoders. `swap_vocoder(model, donor)`,
or `python -m hypernix.models.hypervox_train swap-vocoder --model
RUN/model-merged --vocoder-from OTHER/model-merged --out both/`, keeps a
model's text side and takes the donor's vocoder, with its size and weights.
For example, one-voice mini with the `1m` preset's larger vocoder has 740,925
inference parameters (562,869 − 247,106 + 425,162) rather than 562,869.

**Changing the learning rate on resume.** `--lr` and `--voc-lr` take effect
when a run resumes, keeping the schedule's shape and position. Before this,
the scheduler restored its saved base rates and ignored them. On the GTX 1080
run of `mini` with 3 voices, validation mel loss went from 1.03 to 0.65 in the
first 20,000 steps and only to 0.62 over the next 29,000. Every part's weights
still moved 13–27% per 10,000 steps, and the TTS samples wandered from version
to version instead of converging: the cosine schedule had the acoustic rate
still near its 1e-3 peak. That run resumed at step 49,000 with `--lr 3e-4
--voc-lr 1.5e-4`. A 563K-parameter model will still plateau earlier than a
large one.

**Phases.** `--init-from RUN` starts a new run from a finished one: its
weights (from `model-merged/` when it merged), its discriminator, fresh
optimisers with their own warmup, and its step count and version history, so
samples and the card carry on numbering. The new data must have the model's
number of voices, one after a merge. For example, after the 200,000-step run:

```bash
python -m hypernix.models.hypervox_train prepare --datasets librivox-characters --out data/librivox-f
python -m hypernix.models.hypervox_train train --data data/librivox-f --out runs/phase-librivox \
    --init-from runs/hypervox-mini-v2 --steps 17500 --max-seconds 30 --batch-size 6 --lr 3e-4 --voc-lr 1.5e-4 \
    --warmup 500 --disc-every 4 --device cuda --hub-repo you/hypervox-mini
```

One batch of eight 30-second clips peaked at 5.5 GB of process memory on CPU
(four: 2.9 GB), so on an 8 GB card that also drives a desktop, use batch 6 or
less for librivox-character-voices.

When a run with several voices reaches `--steps`, it **merges them into
one**. `merge_voices` takes the weighted mean of the speaker embeddings
(`--merge-weights 1,1,2`, equal by default) and folds it into the bias of the
encoder's final LayerNorm, where the speaker vector is added. That is exact:
the merged model speaks as the original would with the blended speaker
vector, has one voice and no speaker embedding, and is back at the preset's
size. It is saved as `RUN/model-merged/` with a sample in
`samples/merged_tts.wav`, and with `--hub-repo` the card gets a "Merged voice"
section. A run stopped before `--steps` does not merge. To merge any saved
model by hand, run
`python -m hypernix.models.hypervox_train merge --model RUN/model --out merged/ [--weights 1,1,2]`.

With `--hub-repo you/hypervox-mini`, every checkpoint is also uploaded to that
Hub repo as a new version, in a background thread so training does not wait.
Each version gets its own samples, synthesised at that step: the test sentence
and a vocoder resynthesis of a held-out clip. The model card shows every version
newest first, with its losses and audio players, and `versions.json` holds the
same table as data. Create the repo first (private is fine) and log in with
`hf auth login`.

GTX 1080 notes:

- Use fp32. Pascal has no tensor cores and runs fp16 slowly.
- One `1m` acoustic step at batch 16 with 10-second clips peaked at about
  1.7 GB of process memory on CPU. Neither preset has been measured on a
  GTX 1080 yet.
- `maximum_path` runs in NumPy on the CPU for the whole batch at once. As GPU
  kernels it spent most of each step on launch overhead.
- Measured on a GTX 1080 with cuDNN off, `mini` with 2 speakers, batch 16 of
  8-second clips, before pitch and energy were added: **0.20 s per step**
  without the discriminator and **0.65 s** with it, at 1.8 GB peak
  GPU memory. The discriminator's 2-D convolutions are what slow the GAN phase
  without cuDNN.
- Profiled on a GTX 1080 with real batches (`mini` with pitch and energy, 3
  voices, batch 16), the discriminator is **86% of a step**: 0.94 s for its
  update and 0.68 s for the vocoder's adversarial and feature-matching losses,
  against 0.26 s for everything else. The spectrogram discriminators cost
  most (0.13 s a pass at n_fft 2048); the period ones cost 0.006 s each.
  `--disc-every 4` runs the GAN on every 4th step, and the mel and STFT
  losses on every step, for about 0.66 s a step instead of 1.88 s at the same
  clock. It is a training option, so a run can resume with it from its
  checkpoint. The discriminator then gets a quarter as many updates.
