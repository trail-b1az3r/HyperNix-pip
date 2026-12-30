<!-- README_HEADER_START -->
<p align="center">
  <img src="https://raw.githubusercontent.com/trail-b1az3r/HyperNix-pip/main/assets/logo-new/hypernix-lockup-dark.svg" alt="hypernix logo" width="240" />
</p>

<p align="center">
  <img alt="PyPI" src="https://img.shields.io/badge/PyPI-v0.73.3.post1?style=for-the-badge&logo=pypi&logoColor=white" />
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12--3.15-00c9ff?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/License-HOS--2.0.2%20/%20MITNC-1.0%20/%20HOS-NFY-00c853?style=for-the-badge" />
  <a href="https://github.com/trail-b1az3r/HyperNix-pip/blob/main/wiki/T1-API.md#the-public-server-counter"><img alt="Public T1 servers" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftrail-b1az3r%2FHyperNix-pip%2Fmain%2Fdocs%2Fpublic%2Fv1%2Ft1-counter-badge.json&style=for-the-badge" /></a>
</p>
<!-- README_HEADER_END -->

**End-to-end toolkit for training ai models on modern or old devices, originaly for converting hypernix.1 into gguf, now for all around training**

## What's new: 0.73.4.dev2 — T1 security fixes

The current development pre-release closes six security holes in the T1
API and fixes the bugs found beside them. If you run a T1 server that
anyone else holds a key to, upgrade. See the
[0.73.4.dev2 changelog](wiki/Changelog.md#0734dev2--2026-12-29) and the
[breaking changes](BROKEN.md#0734dev2).

## What's new: 0.73.4.dev1 — streaming T1 runner

This pre-release adds a streaming command for the model already served
by the built-in T1 runner:

- **hnx-t1 runner stream** (also **hypernix-t1 built-in-runner stream**)
  sends a prompt to the served model and prints its reply token by token.
- The reply goes to stdout; model identity, time to first token and
  generation rate go to stderr, so redirecting output captures only the
  answer.
- Supports a system prompt, model selection, generation controls,
  reply-only output (-q), and newline-delimited JSON events (--events).
  Prompts can be piped in.
- A stalled stream times out with a useful first-token/next-token
  explanation. Ctrl-C cancels generation on the server.
- Uses the normal T1 streaming endpoint, so authentication, quota and
  metering remain in effect. It is a single model prompt, not a
  conversation: no chat history, HyperLink system prompt or tools.

See the [0.73.4.dev1 changelog](wiki/Changelog.md#0734dev1--2026-12-19)
and [T1 runner CLI documentation](wiki/CLI.md#hypernix-t1-built-in-runner).

## What's new: 0.73.3 — V4.1, stable V3, and full SLM training

The 0.73.3 release starts the 0.73.3–0.73.5 stability series. It
combines experimental V4.1 architectures, a stable V3 family, a new
full-training API and major HyperLink improvements. There are no
breaking changes.

- **HyperNix0xV4.1 and V4.1-MoE (experimental).** V4.1 adds sliding-window
  and Tidepool attention, Keel memory slots, a looped core and the
  TurboQuant KV cache. It runs through GGUF, Strife and the HyperNix
  llama.cpp fork.
- **V3, V3-2 and V3-3 are stable.** Their checkpoint format and
  interfaces are frozen; brew new --arch v3|v3-2|v3-3 builds them.
- **hypernix.full.train** is a dedicated SLM training API. It streams
  text, JSONL and CSV data and supports gradient accumulation, AdamW,
  warmup and learning-rate schedules, FP16/BF16 autocast, validation,
  early stopping, JSONL metrics, retained checkpoints and full
  optimizer/scheduler/scaler/RNG-state resume. This release's entry
  point is single-process and single-device; DDP, FSDP and multi-node
  training are not claimed.
- **FlashLegacy sliding-window attention** adds forward and backward
  kernels for windowed attention, enabling V4/V4.1 sliding-window
  layers to train through the verified FlashLegacy path.
- **hnx cuda-cc61** restores a workable CUDA 13 toolchain route for
  Pascal GPUs such as the GTX 1080 by routing older architectures to
  an installed CUDA 12 toolkit while leaving newer targets on CUDA 13.
- **HyperLink for iOS gains on-device ExecuTorch.** It can run .pte
  language models and fine-tune supported trainable models from
  .tokens files. HyperLink also gains notifications, a Live Activity,
  server-version checks and a maintenance screen.
- **Experimental V4.x image support.** hnx image4 adds a vision
  encoder and adapter for V4, V4-MoE, V4.1 and V4.1-MoE, with staged
  training and selective encoder downloads.
- **T1 v1.2.26.12.0.1** adds maintenance, restart/update timers,
  connection inspection and an in-memory debug log while remaining
  compatible with T1 1.2 clients.
- The release fixes 23 bugs and one security issue. It also adds
  streaming SHA-256/SHA3-256 manifests for completed SafeTensors weights.

See the [0.73.3 changelog](wiki/Changelog.md#0733--2026-12-19) for the
complete feature, API, security, fix and test history.

## What's new: 0.72.8 — Claude Code, relays, image models, and Python 3.15

T1 is now **T1 v1.2.26.12.0.2**: the [T1 API](wiki/T1-API.md) page has
every route.

- **Claude Code on your own models.** T1 speaks the Anthropic Messages
  API (`/v1/messages`); `hnx claude` points Claude Code at whatever the
  server runs. ([T1-API](wiki/T1-API.md#the-anthropic-messages-api))
- **Prompts longer than the context.** `POST /inference/relay` reads a
  document in hops through small-context instances, prices it first
  with `estimate_only`, and bills each hop; even a 512-token model such
  as HyperNix.3.1-mini can do it. ([Context relay](wiki/Context-Relay.md))
- **The newest HyperNix in one command.** `hnx download --latest`
  fetches HyperNix.3.1-mini today, and `hnx-t1 runner start
  hypernix.3.1-mini` (or `latest`) downloads it, loads it and registers
  it so chat and the relay can ask it.
- **CPU offloading.** A HyperNix model bigger than the card is split by
  layer between GPU and RAM, and the llama.cpp runners can keep a
  mixture-of-experts model's experts (`--cpu-moe [N]`) or the KV cache
  (`--kv-on-cpu`) in RAM. ([CLI](wiki/CLI.md#hypernix-t1-built-in-runner))
- **hnx0xv2image**, an image-to-text architecture fused onto LFM2.5,
  Qwen3.5 or HyperNix, quantisable with hyprslug.
  ([HNX0xV2Image](wiki/HNX0xV2Image.md))
- **scriptgen writes scripts that run**: a redesigned window, recipes, a
  terminal wizard for headless machines, LoRA, sweeps and early
  stopping. ([CLI](wiki/CLI.md#scriptgen))
- **HyperLink**: signed prompts, a Code section, dataset parts in a
  chat, full Markdown, web search v2, and documents a model writes for
  download.
- **MCP both ways**, Net inside T1, a live count of public T1 servers,
  `hnx-t1 setup` (the interactive installer), c4 (explode a model and
  reap its best layers), and the Firefox Browser Agent.
- **Python 3.15 installs.** torch and sentencepiece are no longer pip
  dependencies on 3.15. torch comes from a shim, stable PyTorch when it
  has a wheel for that Python and the nightly build until it does
  ([Install](#python-315)).
- **Security**: the critical and high CodeQL alerts fixed, dependency
  floors with advisories raised, and a [security page](https://trail-b1az3r.github.io/HyperNix-pip/#/security)
  rescanned on every website build.

## Table of contents

- [What's new: 0.73.4.dev2 — T1 security fixes](#whats-new-0734dev2--t1-security-fixes)
- [What's new: 0.73.4.dev1 — streaming T1 runner](#whats-new-0734dev1--streaming-t1-runner)
- [What's new: 0.73.3 — V4.1, stable V3, and full SLM training](#whats-new-0733--v41-stable-v3-and-full-slm-training)
- [What's new: 0.72.8 — Claude Code, relays, image models, and Python 3.15](#whats-new-0728--claude-code-relays-image-models-and-python-315)
- [What's new: 0.72.6 — daily keys, conceal, and a quicker waiter](#whats-new-0726--daily-keys-conceal-and-a-quicker-waiter)
- [What's new: 0.72.5 — drafts, bundles, accounts, and a car](#whats-new-0725--drafts-bundles-accounts-and-a-car)
- [What's new: 0.72.3.post2 — sub-bit models you can actually run](#whats-new-0723post2--sub-bit-models-you-can-actually-run)
- [What's new: 0.72.3 — T1 v1.0.2026.8.1.1](#whats-new-0723--t1-v102026811)
- [Package layout](#package-layout)
- [Module reference](#module-reference)
- [What's new in v0.70.5](#whats-new-in-v0705)
- [What's new in v0.70.4](#whats-new-in-v0704)
- [Install](#install)
- [Quickstart](#quickstart)
- [Python API tour](#python-api-tour)
- [CLI reference](#cli-reference)
- [Supported model families](#supported-model-families)
- [Examples](#examples)
- [Wiki / deep dives](#wiki--deep-dives)
- [How the GGUF pipeline works](#how-the-gguf-pipeline-works)
- [Platform notes](#platform-notes)
- [CI autofix](#ci-autofix)
- [Build / release](#build--release)
- [Usage & Documentation](#usage--documentation)
- [License](#license)


Cross-platform: Linux, macOS, Windows. hyperNix-pip requires Python 3.11 or newer and officially supports Python 3.11, 3.12, 3.13, 3.14, and 3.15. Python 3.11 is supported again until Python 3.16 is released.

### Python 3.15 modernization

0.72.7 moves the floor to 3.12 and adds 3.15, using four of its features
where they measurably help and nowhere they would break 3.12–3.14:
PEP 810 lazy imports (`__lazy_modules__`), PEP 798 unpacking in
comprehensions (behind `hypernix._compat`), PEP 799's `profiling` package
(`hypernix._profiling`) and PEP 831 frame pointers in native builds. The
dependency audit, benchmarks and the tested matrix are on the
[Python 3.12–3.15](wiki/Python-3.15.md) wiki page. On 3.15 torch is
installed by a shim rather than by pip (see [Install](#python-315)).

## What's new: 0.72.6 — daily keys, conceal, and a quicker waiter

**v2.1 keys change every day.** `gkey create -v v2.1` mints a `T2C_` key
and a `T2CK_` *kit*. The client keeps the kit and sends only that day's
key, sealed for the server's RSA key and again under a per-device daily
key. The server accepts the day either side and nothing else, and binds
each device to one key. The sealing is Rotorvault
(`hypernix.security.rotorvault`): Blowfish, Twofish, an Enigma-style
rotor stage wired by xoshiro256++, AES-256-GCM, inversion and base64url.
Its security comes from the AES-GCM stage, and the module says so.
[T1 API → v2.1 keys](wiki/T1-API.md#v21-t2c-keys-and-rotorvault).

```bash
gkey create -v v2.1 --level 4          # T2C_…-4, and the T2CK_ kit that makes it
waiter serv -AEK "T2_…" -I https://myserver.ts.net   # seal an existing key as v2.1
```

**Conceal mode.** `waiter serv -c` (a key at access level 3 or higher)
asks the server to keep less about you. Your address is kept only as a
/24 or /48, except on security records. What you made more than 36 hours
ago (messages, files, finished jobs, ordinary audit records) is deleted.
Memories, preferences and usage counts stay. It limits what the T1
server keeps, not what the network or a proxy in front of it records.
[T1 API → Conceal mode](wiki/T1-API.md#conceal-mode-and-36-hour-retention).

**`waiter serv` letters group.** `waiter serv -ArEK <key> -I <ip>` sets
up, refreshes, seals and checks in one go. `-b` works out bare strings
(`waiter serv -Ab T1_… https://host 8000`) and refuses to guess between
blocking and allowing a range. There are new letters too:

| Letter | Does |
|---|---|
| `-u` / `-ud` | Update hypernix to the server's version (`-ud` to exactly that version) |
| `-k` | Install a kit, a user-made mod |
| `-T` | Open the admin control pane (a level-9 T2 or v2.1 administrator key) |
| `-Y` | Show the server's public card |
| `-S` | Run a security check of this client and the server |
| `-e` | Lock waiter's config with a password |

[Waiter TUI → `serv` flags](wiki/Waiter-TUI.md#serv-flags).

**`tvtop-max`: the machine, and the run on it.** tvtop-pro on OpenTUI,
with ten panels, each toggled by its number key. Besides CPU, memory,
GPU and training progress, it shows:
- which HyperNix modules and libraries the training script uses, with
  versions and deprecations;
- the model architecture it builds;
- its Pressure Cooker and arguments;
- the log;
- a warnings panel covering the script and the log.

It finds the busiest Python run, its script and its log by itself, and
it reads the script without running it. `tvtop-max -s` lays it out for
a phone. [TvTopMax](wiki/TvTopMax.md).

**The T1 server in the 0.72.6 patches.** The T1 contract is still
v1.1.26.9.0.0; these add to it.
- **HyperLink on the web.** The server hosts a site that works like the
  app, at `http://127.0.0.1:37965` and on its Tailscale address, and
  since post3 also at `/` on the API's own port. Never on the LAN.
  [T1 API](wiki/T1-API.md#hyperlink-on-the-web-0726post1).
- **`hypernix-t1 upgrade`** upgrades HyperNix in the Python the server
  actually runs on, its private venv, and restarts it; `status` and
  `start` warn when that has fallen behind. If an upgrade seemed to do
  nothing, `hypernix-t1 version` shows why.
- **Model sync.** `T1_MODEL_SYNC=1` mirrors `~/.hypernix/models` into
  the server's own `~/.hypernix/t1api/models`, one symlink per file, and
  serves from it; `hypernix-sync` does it by hand.
  [T1 API](wiki/T1-API.md#model-sync).
- **Brewer models run in llama.cpp.** `brew export --format gguf` wrote a
  file no llama.cpp could open; it now writes a real GGUF (as `llama`),
  and `hnx brew gguf <folder>` converts HyperNix.3-mini or anything
  brewed. The runner serves brewed models through llama.cpp when it has
  a build. [Training guide](wiki/Model-Training-Guide.md#running-a-brewed-model-in-llamacpp).
- **Safer by default:** checkpoints never unpickled, MCP errors that keep
  their details on the server, key files confined to the key store. The
  [security checklist](wiki/T1-API-Security-Checklist.md) now covers
  every opt-in feature.

**Also in 0.72.6:**
- **HyperLink's default system prompt.** When a reply comes from
  HyperNix's own runner (hyperchat), the model is told where it runs,
  that it is read on a phone, and not to invent tool results. Anything
  the person wrote comes after it and wins.
  [T1 API](wiki/T1-API.md#the-default-system-prompt-0726rc2).
- **Siri can name chats and models.** "Load Gemma 4 in HyperLink" and
  "Read Groceries in HyperLink" work, because the app now has App
  Intents entities.
- **`hnx-t1`** is the short name for `hypernix-t1`.
- **hyped-pro finds your T1 server.** It looks through waiter's saved
  server and hypernix-t1's `.env` before giving up. If nothing answers,
  it says where the address came from and what to run.
- **Earlier 0.72.6 batches:** elements (`magnesium`, `carbon`), error
  codes, tool calling for local models, HyperLink on-device models, and
  hyped-pro on OpenTUI with git and a file editor. See the
  [Changelog](wiki/Changelog.md).

## What's new: 0.72.5 — drafts, bundles, accounts, and a car

**Speculative decoding, in both shapes.** `hyprslug` produced a
quantised model and `dflash2` could attach a draft somebody else had
made. Now it makes the draft:

```bash
dflash2 attach model.gguf -o model+draft.gguf --quant q4_m   # embedded, one file
dflash1        model.gguf -o draft.gguf       --quant int8   # for --model-draft
```

`dflash2` writes the draft into the base GGUF under a `dflash2.` prefix,
which is where the speed-up is: one file, one download, and a runtime
that has never heard of Dflash2 reads the base model straight through.
`dflash1` writes it as its own file for `llama-cli --model-draft`,
renumbering the kept blocks from zero and rewriting `<arch>.block_count`
to match — a draft that claims 32 blocks and ships 6 loads, and then
reads past the end of its own tensor table. It refuses a base with no
tokenizer rather than writing a draft nothing can sample from.

Both take nine targets: `q8`, `int8`, `fp16`, `bf16`, `fp32`, `IQ0.5`,
`Q6_K`, `Q4_M`, `int2` — and anything else `hyprslug` writes, because
they plan through it rather than keeping their own list. A draft at a
given tier is the same packing as a model at it.

**Several quantisations in one GGUF.**

```bash
hnx-bundle build model.gguf q8,q4_m,iq0.5 -o all.gguf
hnx-bundle list all.gguf
hnx-bundle extract all.gguf q4_m -o just-q4m.gguf
```

Variants live under `hnxq.<slug>.`, and the default one keeps the
ordinary tensor names — a stock llama.cpp opens the file and runs it
with nothing unusual happening. A bundle is roughly its variants added
together: what is stored once is the tensors every variant left
untouched byte for byte, which for most tiers is the 1-D norms rather
than the bulk. The point is not compression — it is one download
instead of five, one page cache instead of five, and switching tiers on
a served model without fetching anything.

**Five new quant targets.** `INT8` and `INT2` join the fixed-codebook
family; `FP32` / `FP16` / `BF16` are element widths and take their own
path. BF16 rounds to nearest even. FP16 saturates an overflow to 65504
only when the input was *finite*, so an infinity stays an infinity
instead of quietly becoming a large number that looks like data.

INT2 was expected to lose to FP2 and does not — 0.384 relRMS against
0.397 over twelve seeds, because ~40% of a weight tensor sits near zero
and INT2 spends a codeword there. Measurement in
[LowBit](wiki/LowBit.md).

**`tvtoppro` gets an intro, modules, and a watchdog.** `tvtop-older`'s
animated "decoding" startup text and the spinner, in tvtoppro's
presentation; a module system, so a new stat is a file that registers
itself rather than a patch to the renderer; and a stall detector —
`train.log` untouched for over a week means the run being watched is not
the run that is happening, so it finds the busiest Python process on the
machine and reads *its* logs and progress instead.

```bash
tvtoppro --find-run          # go looking, rather than waiting on a dead log
```

**`cctvtop`'s Remote Desktop panel works.** It called a session live
whenever *something* held the port. The probe completes an RFB handshake
now, so a stale listener, a tunnel with nothing behind it and a real
desktop are three different answers — and when there is no session it
says which of four reasons applies rather than "unavailable".

**`noodle` runs inside `hyped-pro`.** `/noodle` in the TUI. It adopts
vendor keys already stored in the HyperNix config, with the environment
always winning over the stored copy, so a session that works in `hyped`
is not configured twice.

**The `hypernix` CLI says what was wrong.** An unknown subcommand used to
print usage and exit 0. It now goes to stderr, exits 2, and suggests the
nearest real command:

```
$ hypernix quantise
hypernix: unknown command 'quantise'

  You want:  hypernix quantize

  hypernix --help   every subcommand
```

**T1 v1.0.26.9.2.3 — an account without already having a key.** Sign-up
and browser sign-in, served four ways: from localhost, over Tailscale,
from the operator's own site, or from a prebuilt Cloudflare site hosted
by the API host.

```bash
t1-accounts create mason --admin     # password prompted, never an argument
t1-accounts modes                    # what the four are, and what each needs

T1_ACCOUNTS_ENABLED=1 T1_ACCOUNTS_MODE=tailscale hypernix-t1 start
```

scrypt for passwords, constant-time comparison, CSRF on every form,
SameSite cookies, lockout after repeated failures, and `Secure` coupled
to whether the connection is actually TLS. A keyless caller never gets
administrator rights, in any of the four modes.

**Two security fixes.** The config file holding API keys was
world-readable; it is now written `0600` into a `0700` directory through
a temporary file and `os.replace`, and an existing file is tightened on
load. And key authentication compared key *strings*, in a loop whose
position depended on the prefix — a timing oracle for the stored keys.
Keys are indexed by digest and compared with `hmac.compare_digest`; the
measured 60x spread across probe keys is flat.

**HyperLink in a car, and out loud.** The iOS app gets a CarPlay scene,
four Siri intents, eight themes, an attachment menu that offers all four
ways in, and renaming.

- CarPlay shows a conversation list, `CPVoiceControlTemplate` dictation
  and six canned replies — and a keyboard **only when the car reports it
  will allow one**, read from `CPSessionConfiguration.limitedUserInterfaces`
  on every use and rebuilt from its delegate, because the answer changes
  while the app is running.
- "Siri, ask HyperLink" (it then asks for your question), "Siri, load
  Gemma 4 E2B in HyperLink", "Siri, read me the HyperLink chat". None of
  the four intents opens the app; the point of asking from a car dock is
  that the phone stays where it is. The question is never part of the
  first sentence: see [Siri](ios/README.md#siri).
- Every theme's text clears WCAG AA against its own bubble, the two
  bubbles are told apart by luminance, and so are "connected" and
  "failed" — checked in `tests/ios/test_hyperlink_ios_wiring.py`, which found
  three that were not.
- A chat can be renamed. The server has taken a title on
  `PATCH /hyperlink/sessions/{id}` since HyperLink shipped, and nothing
  on the phone ever sent one.

CarPlay needs `com.apple.developer.carplay-communication`, which Apple
grants per app on request rather than with a paid account. Everything
else builds and runs without it.

**Docs.** Issue templates for bugs and for feature requests, and
[Model-Training-Guide](wiki/Model-Training-Guide.md) — which of these do
I use, and in what order. Every API in that guide was run against the
package rather than written from memory; six were wrong.

## What's new: 0.72.3.post2 — sub-bit models you can actually run

**The error this release is about.** LM Studio, opening a model this
package produced:

```
llama_model_loader: failed to load model from Qwen3.8-2B-IQ0.9_L.gguf
```

That error is correct, and no header fixes it: the GGML type id at 200 is
how the loader noticed, but the missing dequantisation kernel is why it
stopped. So there are three real ways out, and
`hypernix hyprslug-headers` leads with which is which.

```bash
hypernix hyprslug-headers install                        # find what needs it
hypernix hyprslug-headers serve model.iq09.gguf          # keep the tier, talk HTTP
hypernix hyprslug-headers wrap  model.iq09.gguf -o ok.gguf   # open anywhere, bigger
hypernix hyprslug-headers stamp model.iq09.gguf          # make it self-describing
```

`serve` puts [HnxRun](wiki/HnxRun.md) behind `/v1/chat/completions`, so
LM Studio and Bionic reach a 0.9-bit model without converting it.
`wrap` re-encodes to a stock type and says, in the report, that the
result is a `Q2_K` copy of a `IQ0.9_L` model rather than the original —
verified against the reference `gguf` reader. See
[HyprSlug-Headers](wiki/HyprSlug-Headers.md).

**Five new quant types.** `IQ0.25_UXL` at a quarter of a bit exactly,
`INT1`, `FP2`, `INT4`, and `Q4M` as a spelling of `Q4_K_M` that used to
be rejected. `FP2`'s scale is searched, not fitted to the block peak —
the obvious fit scored *worse than one bit*, and a 2-bit format that
loses to a 1-bit format is not a format. Full table and the measurement
in [LowBit](wiki/LowBit.md).

**`tvtoppro`** — tvtop++'s stats under a btop++ presentation, with
themes. Braille graphs, gradient meters, titles in the box border, and
btop's own `.theme` files loading unchanged.

```bash
tvtoppro --theme gruvbox-dark
tvtoppro --theme ~/.config/btop/themes/nord.theme
```

Seven themes built in and exported to `examples/tvtoppro/`. See
[TvTopPro](wiki/TvTopPro.md).

**`hypernix-t1` fixes.** `create --host/--port` failed from a checkout
(the documented flags reached `install-t1.sh`, which had never heard of
them), and `hypernix-t1 start` started uvicorn on a different port from
the one the installer configured, because the bind address only ever went
into `start-t1.sh`. Both paths agree now.

## What's new: 0.72.3 — T1 v1.0.2026.8.1.1

**A new server can be set up without knowing anything.** It issues itself
one admin key on first start, prints it once, and that key works only
from the machine that made it and only for three days. That is enough to
point `waiter` at it and mint a real one.

```bash
./install-t1.sh                 # interactive setup, or:
hypernix-t1 start               # start / stop / restart / status / logs
hypernix-t1 test                # health, status, and a real end-to-end probe
hypernix-t1 autostart on        # a systemd user service
```

**HyperLink connects.** Three separate bugs each produced the same
symptom — the app times out and the server log is empty, because nothing
ever arrived. The server advertised port 8000 whatever port it was on;
iOS blocked tailnet addresses before sending, since Tailscale's
100.64.0.0/10 is not one of the RFC 1918 ranges ATS exempts; and when
Tailscale was missing the server said nothing about why. All three fixed,
and the app now takes a **T2S key** as well as a pairing code.

**Keys can pay for themselves.** A **T2P** key carries a billing binding —
provider references, a spend cap, a currency — so it can be issued to
someone who pays for their own usage. No card data reaches the server,
and the binding is not in the credential. A server can refuse them
outright and point at its own payment page, or require payment on a
*separate* key, so the credential that identifies a caller and the one
that spends money have different lifetimes.

**`gkey` mints every format.** `-v v1|v2|v2short` (and, since 0.72.6,
`v2.1`), plus `gkey version` for what this build can issue.

```bash
gkey create -v v2 --level 5            # T2_…-5
gkey create -v v2short                 # T2S_…  for HyperLink
gkey version                           # package, T1 API, key formats
```

**The AI agent asks before it runs anything.** Tool calls are parsed out
of the model's own reply, so anything that can influence that reply — a
file it read, a web result, a page it fetched — could previously execute
shell commands with no prompt. Side-effecting tools now require consent;
`HYPERNIX_TOOL_POLICY=ask|deny|allow`, and "ask" with no terminal means
deny.

**More fits on the same card.** `hypernix.system.vram` — allocator
tuning so a long run stops fragmenting, activation checkpointing so
sequence length stops costing activation memory, an optimizer that steps
during backward so the gradients are never all held at once, and a way to
measure whether any of it worked. Nothing is applied for you and nothing
changes a default.

```bash
hypernix train run ... --gradient-checkpointing --tune-allocator
```

**Releases are gated on a live server.** After the tests, two jobs each
mint a T2 key, start a real API, chat through a fake model, drive an
iPhone simulator, then delete every key they made. Nothing publishes
until both pass.
## Package layout

Modules are grouped by what they do rather than sitting in one flat
directory:

| Directory | Modules | Contents |
|---|---|---|
| `hypernix/audio/` | 4 | Wake words, audio files and speech plumbing. |
| `hypernix/chat/` | 5 | Chat templating, prompt presets and multi-turn session state. |
| `hypernix/data/` | 17 | Datasets: collection, cleaning, splitting, packing and augmentation. |
| `hypernix/evaluation/` | 6 | Scoring, rubric labelling, judging and module verification. |
| `hypernix/hyperlink/` | 12 | The [HyperLink](wiki/HyperLink-Sync.md) server side: sessions, attachments, pairing, push. |
| `hypernix/interfaces/` | 19 | Human-facing front ends: CLIs, TUIs, GUIs, launchers and `noodle`. |
| `hypernix/models/` | 17 | Architectures, snapshot loading, generation and model utilities. |
| `hypernix/monitoring/` | 14 | Live dashboards, logging, telemetry and hardware sampling. |
| `hypernix/optimizers/` | 9 | The Pressure Cooker optimizer family and optimizer plumbing. |
| `hypernix/quant/` | 28 | The GGUF pipeline: convert, quantise, the sub-bit tiers, the draft builders, bundles, fetch tooling and upload. |
| `hypernix/scriptgen/` | 6 | The training-script builder behind `hnx-scriptgen`. |
| `hypernix/security/` | 6 | API keys, quotas and request gating. |
| `hypernix/system/` | 24 | Environment, dependencies, hardware and housekeeping. |
| `hypernix/timing/` | 5 | Timers, alarms, cadence control and progress animation. |
| `hypernix/training/` | 15 | Training entry points, schedules and weight perturbation. |
| `hypernix/t1api/` | 57 | The [T1 API](wiki/T1-API.md) server: registry, routing, quota, billing, audit, rate limiting, mTLS, accounts, web auth, deployment. |
| `hypernix/t1sdk/` | 4 | The T1 API client SDK — typed, stdlib-only, no server extra needed. |
| `hypernix/waiter/` | 7 | [`waiter`](wiki/Waiter-TUI.md), the official T1 API TUI/CLI. |

Counts are `.py` files excluding `__init__.py`, as of 0.72.5.

**Every module keeps its old import path.** `hypernix.timer` and
`hypernix.timing.timer` return the same module object, so nothing that
imported a module before the move needs to change:

```python
from hypernix.timer import KitchenTimer          # always worked, still works
from hypernix.timing.timer import KitchenTimer   # where the file actually is
import hypernix; hypernix.timer is hypernix.timing.timer   # True
```

`hypernix.MODULE_CATEGORIES` (and its reverse, `hypernix.CATEGORY_OF`) is the
one place the layout is written down — the lazy loader, the alias finder, the
`hnx wiki` browser and the `scripts/autofix-*` tooling all read it, so moving a
module between categories is a one-line change.

## Module reference

Click a category below to expand it.

<details>
<summary><strong>Models & Training</strong> &nbsp;(13 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.download` | Pull snapshots from the Hub (short-name resolution, gated repos, offline cache). |
| `hypernix.train` | Backward-compatible model construction, expansion, and the original compact training loop. Non-HyperNix architectures route through `AutoModelForCausalLM`. |
| `hypernix.full.train` | Full SLM training: streaming text/JSONL/CSV, gradient accumulation, AMP, validation, early stopping, metrics, retained checkpoints, and optimizer-state resume. Single-process CPU/GPU. |
| `hypernix.brewer` | `hyperNix0x-v2` architecture preset family — `Brewer(config).build()` for a from-scratch `BrewerModel`; `brew export` / `brew gguf` write a GGUF any llama.cpp runs (as `llama`). GPU-oriented presets `33m` / `micro` / `small` / `medium` / `large` (33.6M-3.5B params), plus `cpu-nano` / `cpu-tiny` / `cpu-small` (2.1M/9.2M/26.5M params) sized for CPU-only training and inference. `custom_arch(**kwargs)` for a fully bespoke config. Also available as `hypernix brew new --preset <name>`. |
| `hypernix.instant_pot` | `brew(recipe)` — one-shot end-to-end pipeline. Also available as `hypernix brew recipe.json`. |
| `hypernix.coffee_maker` | 3 tiers (drip / french-press / percolator) + `cold_brew` type for long checkpointed runs. |
| `hypernix.deep_fryer` | 2-tier model-weight perturbation: `LightFry` (regulariser) / `HeavyFry` (severe, for bad-model negatives). In-place, reversible via snapshot. |
| `hypernix.abbicus` | Automatic token regulation and curriculum tuning. **`Abbicus`** (linear) dynamically modifies max sequence length based on model size (0.5B-72B), global step, and dataset type. `TurboAbbicus` (exponential) adds sine-wave oscillation and a hard VRAM safeguard. |
| `hypernix.compute_framework` | Hardware-agnostic multi-device training. Abstracts CUDA, MPS, CPU, TPU backends with automatic DDP/ZeRO wrapping. `ComputeFramework` handles PyTorch DDP initialization, device placement, and gradient sync without manual `torch.distributed` boilerplate. |
| `hypernix.workshop` | Model frameworks and TTS/ASR pipelines. `WorkshopFramework` base class with `FrameworkConfig` for TTS, ASR, LLM, Vision models. Pre-built templates for the ray0rf1re/nano-nano collection plus 30+ third-party architectures. |
| `hypernix.whisk` | Checkpoint averaging — `swa_average` (uniform mean), `ema` (exponential), `geometric_mean`. Accepts state dicts or paths to `.pt` / `.safetensors`. `whisk_to_snapshot` writes the merged weights back out as a loadable HyperNix snapshot. |
| `hypernix.recipe_book` | Named-config registry. `RecipeBook` with `add` / `get` / `save` / `load` / `cook(name, **overrides)`. `cook` dispatches by `kind` (`instant_pot` / `cold_brew` / `espresso`) so a saved recipe runs the matching pipeline directly. |
| `hypernix.mtp` | *(v0.70.5)* Multi-Token Prediction — predict multiple future tokens for 1.5-3x training efficiency + speculative decoding. `MTPConfig`, `MTPHead`, `MTPTrainer`. |

</details>

<details>
<summary><strong>Optimizers</strong> &nbsp;(3 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.pressure_cooker` | Custom AdamW optimizer in 5 tiers: base `PressureCooker` + CPU (`StovetopCooker`, `ElectricCooker`) + GPU (`InductionCooker`, `ProCooker`) + `universal_cooker` selector that picks a tier automatically from the detected device. |
| `hypernix.pressure_cooker_v3` | ZeRO-optimized V3 optimizer with FP8 support. `QuantDtype` enum (FP8/FP16/FP32/FP64/Q8/Q6/Q5_5/Q4M) and `QuantConfig` dataclass. `PressureCookerV3` / `PressureCookerV3Plus` classes with ZeRO-1/2 sharding, plus `StovetopV3Cooker` / `StovetopV3CookerPlus` CPU-tuned variants. |
| `hypernix.pressure_cooker_v5` | *(v0.70.5 / v0.70.6)* ORCP optimizer family with int8-quantized momentum, factored curvature, QAT (Q4/Q5/Q6/Q8), Multi-Token Prediction, and EMA shadowing. `PressureCookerV5` + `PressureCookerV5Plus`, plus the ground-up 3D-ORCP `PressureCookerV5S`. Pascal-safe variants: `Agedcookerv5`, `ULTRAagedcookerv5`, `Agedcookerv5s`. See the [efficiency paper](pressure_cooker_v5_v5s_paper.md). |

</details>

<details>
<summary><strong>Memory / VRAM</strong> &nbsp;(4 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.old_fridge` | Memory housekeeping: `freeze`, `unfreeze`, `parameter_stats`, `offload_to_cpu`, `chill_cache`. |
| `hypernix.freezer` | VRAM manager: `OldFreezer` (8-10 GB, conservative batches, bf16/fp16), `NewFreezer` (11 GB+, fp32-preferred), `FlashFreezer` (OOM-safe retry wrapper around either). Pascal (sm_61 / CUDA 6.1) helpers + 60 CPU presets (Intel i5/i7/i9 7th-14th gen, Core Ultra Series 1/2, AMD Ryzen 5000/7000/9000 series) via `auto_freezer()`. |
| `hypernix.cake_pan` | Hybrid CPU + GPU training guard with NaN/Inf detection, wall-time watchdog, memory-pressure offload, and pristine-state rollback via `BakeOff`. |
| `hypernix.vram` | *(v0.72.3)* **VRAM optimizations** — `configure_allocator()` (`expandable_segments`, so a long run stops fragmenting; must run before the first CUDA allocation, which is why importing the module does not import torch), `checkpoint_blocks(model, every=N)` (recompute activations instead of storing them), `fuse_optimizer_into_backward()` (step and free each gradient as it is produced, so they are never all held at once), `offload_optimizer_state(opt)` (a context manager for the duration of an eval pass), `measure_peak()` and `recommend()`. Each opt-in, each reversible, each refusing rather than silently doing nothing. See [VRAM](wiki/VRAM.md). |
| `hypernix.stml` | *(v0.70.4)* **Short Term Memory Loss** — two tools. `calculate_vram_context(vram_gb, params, batch_size, precision)` estimates the max safe trained context given your hardware. The `STML` context manager folds long sequences into batch segments to keep the *untrained* context length bounded during training. |

</details>

<details>
<summary><strong>Data Pipeline</strong> &nbsp;(9 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.pans` | 5-tier data preprocessing: `FryingPan` → `SaucePan` → `Skillet` → `GrillPan` → `Wok`. Pair with `sink.Sink.pour` to write the output to disk. |
| `hypernix.blender` | 4-tier multi-source mixing: `HandBlender` / `PersonalBlender` / `CountertopBlender` / `HighPowerBlender`. |
| `hypernix.toaster` | 4-tier per-line formatting: `TwoSliceToaster` / `FourSliceToaster` / `ConveyorToaster` / `ToasterOven`. |
| `hypernix.food_processor` | 4-tier bulk chunking: `ChopBlade` / `SliceBlade` / `ShredBlade` / `PureeBlade`. |
| `hypernix.salt_shaker` | 3-tier gentle data augmentation: `FromTheBag` / `HandCrusher` / `PoshSaltDish`. |
| `hypernix.pepper_shaker` | 3-tier sharp perturbations: `SmallShaker` (MLM-style mask) / `Dish` (typos) / `TallHandmade` (negation). |
| `hypernix.qa` | *(v0.70.4)* **`QAProcessor`** — turns structured datasets (JSONL, `list[dict]`, plain text) into causal LM training strings. Two modes: `question_answer` (`Question: {q}\nAnswer: {a}`) and plain completion, with optional integrated `salt_shaker` / `pepper_shaker` seasoning. |
| `hypernix.cutting_board` | Train / val / test splitting. `CuttingBoard` (deterministic random) + `StratifiedBoard` (preserves class distribution on labelled records). Renormalises ratios that don't sum to 1; writes per-split files or returns in-memory lists. |
| `hypernix.lunchbox` | Consistent-schema dataset packager. `pack_jsonl_stream()` writes large record iterables with a fixed schema without retaining the corpus in RAM; `pack(path)` / `push_to_hub(repo_id)` handle Parquet and Hub export. |

</details>

<details>
<summary><strong>Inference & Chat</strong> &nbsp;(7 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.old_oven` | `CodeOven` — ready-to-use wrapper around a snapshot: `.complete()`, `.chat()`, `.fill()`, `.save_pt()`. `new_oven()` spins a fresh one from the [ARCH_PRESETS](#arch_presets-seeds-for-new_oven) seed list instead of downloading a snapshot. |
| `hypernix.microwave` | 5-tier throwaway inference: `defrost` → `low_zap` → `zap` → `high_zap` → `chat_zap`, plus `reheat` for continuing a prior output. |
| `hypernix.cookbook` | Chat-template registry. Built-in templates for `chatml` / `hyper-nix.2` / `llama3` / `llama2` / `alpaca` / `vicuna` / `plain`. `for_model(repo_id)` picks the right one automatically from the repo's config; wired into `old_oven` and `countertop` by default. |
| `hypernix.countertop` | Multi-turn chat session. `Countertop(oven, system=…)` with `say(user)` / `reset()` / `save(path)` / `load(path)`. Auto-trims long histories; optional `bell=` for token-by-token streaming, `flour=` for output cleanup, `t1_key=` for HNX1/T1-backed remote models. |
| `hypernix.menu` | Named system-prompt registry: `default` / `concise` / `code-helper` / `judge` / `creative` / `chef` / `hyper-nix`. Pair with `countertop(oven, persona="…")` to pick a system prompt by name instead of writing one out each time. |
| `hypernix.bell` | Streaming-token + done-notification primitive. `Bell.iter_chat(oven, messages)` yields tokens; `stream_chat` collects and fires callbacks. `stdout_bell()` / `file_bell(path)` ship as ready-made done-callbacks; `silent_bell()` disables notifications. |
| `hypernix.flour` | Chat-quality logits processor — repetition penalty, frequency / presence penalty, no-repeat n-gram, bad-word suppression, role-leak suppression (cuts hallucinated `user:`-style follow-on turns a base-model-flavoured checkpoint sometimes emits). |

</details>

<details>
<summary><strong>Monitoring & CLI</strong> &nbsp;(5 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.smoke_alarm` | Training-step planner & monitor. `RadsAlarm` (constants, lightest), `GasAlarm` (CPU/GPU presets), `ModernAlarm` (warmup-measured), `AutoAlarm` (selector). Plus `storage_warning()` for disk-space checks before a long run. |
| `hypernix.table` | Dead-simple tabular viewer: `from_training_log`, `from_judge_corpus`, `filter`, `select`, `show`. |
| `hypernix.tvtop` | Backwards-compatibility shim — all functionality moved to `hypernix.tv`. Re-exports everything so `import hypernix.tvtop` continues to work. The `tvtop` command runs `cctvtop` (tvtop++ plus hardware metrics and a remote-desktop panel), while `hypernix tvtop` and `tvtop-older` run this original one; see [Dashboards](wiki/Dashboards.md). |
| `hypernix.wiki_cli` | *(v0.70.5)* `hnx` / `hypenix` command — auto-generating wiki from source docstrings. `hnx`, `hnx -q`, `hnx -b`. |
| `hypernix.vera` | *(v0.70.5)* Module verification — syntax, docstrings, types, smoke tests. `hnx vera <file>` / `hnx vera --all`. |

</details>

<details>
<summary><strong>Datasets & Judging</strong> &nbsp;(6 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.mediocre_fridge` | Judge-training dataset generation — `synthesize_judge_corpus`, `collect_responses_from`. |
| `hypernix.new_fridge` | Training-curve graphing — `parse_training_log`, `plot_loss_curve`, `plot_score_distribution`. Matplotlib installed lazily. |
| `hypernix.new_range` / `old_range` / `industrial_range` | Labeling rubrics for `mediocre_fridge.collect_responses_from`: `new_range` is a zero-dep first-fail rubric, `old_range` is a scored rubric with per-rule weights and explainable [0, 1] scores, and `industrial_range` uses any `CodeOven`-compatible model as an LLM judge (including pairwise comparison for preference pairs). |
| `hypernix.espresso_maker` | 4-tier evaluation: `Ristretto` / `SingleShot` / `DoubleShot` / `Lungo` — run a prompt battery, score, return shots. |
| `hypernix.smoker` | 4-tier training quality: `UseableSmoker` / `GoodSmoker` / `CommercialSmoker` / `HighQualitySmoker`. |
| `hypernix.scavenger` | *(v0.70.5)* HuggingFace dataset discovery engine. Keyword search, storage budgets, quality filtering, relevance scoring. `ScavengerCriteria` + `Scavenger.hunt()`. |

</details>

<details>
<summary><strong>Quantize & Export</strong> &nbsp;(3 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.convert` | Safetensors → GGUF at fp32/fp16. Architecture-agnostic tensor naming. |
| `hypernix.quantize` | `llama-quantize` driver. v0.51.3 ships a 30-type `QUANT_CATALOG` (`QuantSpec` dataclass per type with bits-per-weight, category, recommendation) covering floats (`F32` / `F16` / `BF16`), legacy k-quants (`Q4_0`…`Q5_1`), K-quants (`Q2_K`…`Q6_K`), and importance-matrix quants (`IQ1_S`…`IQ4_XS`); see the alias table below. |
| `hypernix.upload` | Push the produced artifacts back to a HuggingFace repo. |

</details>

<details>
<summary><strong>Utilities</strong> &nbsp;(3 modules)</summary>

| Subsystem | What it does |
|---|---|
| `hypernix.sink` | Append-only file sink with optional rotation + dedupe. |
| `hypernix.apron` | RNG-state guard. `apron(seed=…)` context manager snapshots Python `random`, NumPy (if installed), torch CPU and every CUDA device's RNG, optionally seeds all of them, and restores the original state on exit. |
| `hypernix.torch_compat` | Portability shim (RMSNorm + SDPA) for running on old Intel Macs with torch 1.13. See [`wiki/macOS-legacy.md`](wiki/macOS-legacy.md). |

</details>

---

## What's new in v0.70.5

Eleven major additions:

- **`hnx` / `hypenix` Wiki CLI** — Auto-generating documentation browser. `hnx` shows all modules; `hnx <module>` shows docs; `hnx -q <module>` streams quick mode; `hnx -b` opens in browser. Docs regenerate from source docstrings, so they can't drift out of sync with the code.
- **`hnx vera`** — Module verification: syntax check, docstring coverage, type annotations, smoke test. `hnx vera <file>` or `hnx vera --all`.
- **`pressure_cooker_v5`** — ORCP optimizer family with int8-quantized momentum (~75% smaller than fp32, ~87% smaller total optimizer state than AdamW -- see the [efficiency paper](pressure_cooker_v5_v5s_paper.md)), QAT (Q4/Q5/Q6/Q8), Multi-Token Prediction, EMA shadowing, and the ground-up 3D-ORCP `PressureCookerV5S` variant (v0.70.6).
- **`mtp`** — Multi-Token Prediction for 1.5-3x training efficiency. Sequential/independent modes, shared/independent heads, native workshop integration.
- **`scavenger`** — HuggingFace dataset discovery with keyword search, storage budgets, quality filtering (likes/downloads/age), and relevance scoring.
- **Freezer QAT support** — `suggest_qat_batch_size()`, `prepare_for_qat()`, per-bit-width VRAM multiplier profiles.
- **Workshop native MTP** — `attach_mtp_head()` and `compute_mtp_loss()` built into WorkshopFramework.
- **tvtop++ fixes** — Eliminated border flicker (layout built once), added `_block_history_bar` re-export, implemented `small_mode`, fixed self-process filtering.
- **New wiki pages** — [Pressure-Cooker-V5](wiki/Pressure-Cooker-V5.md), [MTP](wiki/MTP.md), [Scavenger](wiki/Scavenger.md)
- **Kitchen.md updated** — Added scavenger, MTP, and QAT sections

### Training Benefits vs Complexity

> **Key insight**: MTP + Speculative Decoding offer the highest benefit-to-cost ratio. Int8-quantized momentum cuts the momentum buffer's own memory by 75% versus fp32, and PressureCookerV5/V5S's factored curvature keeps the rest of the optimizer state small too -- measured optimizer-state memory lands around 12-13% of AdamW's (see the [efficiency paper](pressure_cooker_v5_v5s_paper.md) for the exact numbers and methodology). The trade-offs -- including step-time overhead on some hardware -- are real and are covered in the paper rather than summarized as a single percentage here.

## What's new in v0.70.4

Seven additions in the 0.70.4 series:

- **`qa`** — `QAProcessor` formats Q&A datasets into causal LM training strings with optional salt/pepper seasoning
- **`stml`** — Short Term Memory Loss: `STML` context manager (segment folding, untrained hard cap) + `calculate_vram_context` VRAM calculator with CLI
- **`TurboAbbicus`** — exponential curriculum regulator with configurable hard cap, sine-wave oscillation (CPU-adjusted, never GPU), and VRAM safeguard
- **`tvtop++` fixes** — layout tree bug (border shifting on refresh), colors matching original tvtop (CPU=green, RAM=magenta, GPU=red), dynamic console resizing, dynamic graph/log widths
- **`hypernix stml`** CLI subcommand — VRAM context calculator from the shell
- **`hypernix train run`** new flags — `--use-abbicus`, `--use-turbo-abbicus`, `--use-stml`, `--untrained-max-context`, `--segment-length`
- **`CodeOven.train()`** new kwargs — `use_turbo_abbicus`, `use_stml`, `untrained_max_context`, `segment_length`

### Earlier: v0.70.0

Five new modules + major optimizer rewrites:

- **`abbicus`** — Automatic token regulation and curriculum tuning for model sizes 0.5B–72B
- **`compute_framework`** — Hardware-agnostic multi-device training with auto DDP/ZeRO wrapping (CUDA/MPS/CPU/TPU)
- **`pressure_cooker` V2** — Quantization-aware training with fp16/bf16/fp64 mixed-precision, QAT hooks for Q8/Q6/Q5.5/Q4M, plus 10 upgrades (mixed-precision autodetect, QAT hooks, gradient-checkpointing integration, adaptive per-layer gradient clipping, EMA weight shadowing, DDP/FSDP-aware distributed training, dynamic loss scaling with overflow backoff, parameter freeze/unfreeze callbacks, an LR finder, and metrics streaming to tvtop)
- **`pressure_cooker_v3`** — ZeRO-1/2 optimizations, FP8 support, `QuantDtype` enum + `QuantConfig` dataclass
- **`workshop`** — Model frameworks for TTS/ASR/LLM/Vision with pre-built templates, nano-nano collection support, 30+ architectures (LiquidAI LFM2.5, MiniCPM5, Gemma 4, Qwen3.5, Phi-4, DeepSeek-V2.x, and others)
- **`tvtop`** — Runs `cctvtop` (tvtop++ plus hardware metrics and a remote-desktop panel); `tvtop-old` is tvtop++ and `tvtop-older` the original. See [Dashboards](wiki/Dashboards.md)

## SafeTensors weight integrity hashes

Completed SafeTensors weights can be fingerprinted without loading tensors or allocating model-sized memory. The new `hypernix.weights_hash` module streams each file and supports SHA-256 (default) or SHA3-256. For a single file or a directory containing sharded weights:

```bash
hypernix-weights-hash ./finished-model
hypernix-weights-hash ./finished-model --algorithm sha3-256 --output ./finished-model/weights.sha3.json
```

Python API: `hash_file(path)`, `safetensors_files(path)`, `hash_safetensors(path, algorithm="sha256")`, and `write_manifest(path, output, algorithm="sha256")`. The result includes per-shard digests, byte sizes, and a deterministic aggregate digest that also covers each shard's relative path. Hashes detect accidental or unauthorized byte changes only when the expected manifest is obtained through a trusted channel; they do not prove who published the weights or make an untrusted model safe to load.

## Install

From PyPI:

```bash
pip install "hypernix[llama-cpp]"     # + bundled llama-cpp-python
pip install "hypernix[train]"         # + transformers, accelerate
pip install hypernix                  # core only
```

Nightly builds, when the maintainers have them switched on, are the
rolling [`nightly` prerelease](https://github.com/trail-b1az3r/HyperNix-pip/releases/tag/nightly):
the branch as of last night, after lint, the full test suite and the
live integration jobs, and nothing more. Install the wheel by its URL:
`pip install https://github.com/trail-b1az3r/HyperNix-pip/releases/download/nightly/<wheel>`.
`hypernix --version` then reads something like
`0.72.6.post3+nightly.20260930.1a2b3c4`.

Setting up the **T1 API** server specifically? `./install-t1.sh` is a
guided installer — it asks what kind of deployment this is (bind
address, key policy, allowlist, rate limits, cost accounting, models,
HyperLink, the `waiter` manager TUI) and writes a matching
configuration, an admin key, and a start script. `--dry-run` shows what
it would do without writing anything. See
[T1-API.md](wiki/T1-API.md#the-installer).

Need a specific torch build? Install torch **first**; pip will reuse
it rather than replace it:

```bash
# CUDA 11.8 — old drivers, Pascal GPUs (GTX 1080 et al.)
pip install --index-url https://download.pytorch.org/whl/cu118 torch
pip install hypernix

# CUDA 12.x — modern default
pip install --index-url https://download.pytorch.org/whl/cu124 torch
pip install hypernix

# CPU-only
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install hypernix

# Old Intel Mac / torch 1.13 — the compat shim takes over.
pip install --index-url https://download.pytorch.org/whl/cpu 'torch==1.13.1'
pip install 'hypernix[legacy-torch]'
```

### Python 3.15

A new Python gets PyTorch wheels months after it ships, and pip used to
refuse `pip install hypernix` there. Since 0.72.8, torch (and
sentencepiece, which has no 3.15 wheel) are not pip dependencies on
Python 3.15+; hypernix installs torch itself:

- stable PyTorch when its newest release has a wheel for this Python;
- the nightly build (CPU by default; `HYPERNIX_TORCH_NIGHTLY_INDEX`
  picks a CUDA index) until it does.

It runs from `install-t1.sh`, from `hnx doctor --fix`, and on the first
`hnx` command that finds torch missing, though never for `--help`
(`HYPERNIX_NO_TORCH_SHIM=1` turns that off; `HYPERNIX_AUTO_INSTALL=0`, no pip
from hypernix at all, stops every run). A torch you installed yourself is never replaced. By hand:

```bash
python -m hypernix.system.torch_shim --check   # say what it would do
python -m hypernix.system.torch_shim           # do it
```

### `hypernix: command not found`

The console scripts land in your interpreter's scripts directory, which on
a lot of systems isn't on `PATH` — `pip install --user` puts them in
`~/.local/bin`, and Debian/Ubuntu only add that at login *if it already
existed*. HyperNix fixes this itself the first time you run it, printing
what it changed. To do it explicitly:

```bash
python -m hypernix path            # what would change (writes nothing)
python -m hypernix path --apply    # write the block into your shell profile
python -m hypernix path --undo     # take it back out
```

It writes one marked, reversible block into the startup file your shell
actually reads, and refuses to do anything inside a virtualenv or conda
env — that directory belongs to the environment and is only meant to be on
`PATH` while it's activated. Set `HYPERNIX_NO_PATH_SETUP=1` to turn the
automatic version off entirely.

The main `install_requires` is `torch>=1.13,<3` (below Python 3.15) — 2.7+ is the
recommended version (native `nn.RMSNorm`, fused SDPA), but 1.13+
works via `hypernix.torch_compat`. See
[`wiki/macOS-legacy.md`](wiki/macOS-legacy.md) for the full story.

Sanity-check the environment:

```bash
hypernix doctor          # report
hypernix doctor --fix    # install missing runtime deps
```

Automatic dependency management can be disabled with
`HYPERNIX_AUTO_INSTALL=0`.

## Quickstart

### Chat with any supported model

```bash
hypernix chat --repo-id nix2.5 --message "hello"
hypernix chat --repo-id qwen3.5-4b --message "explain rotary embeddings"
hypernix chat --repo-id gemma-4-e4b --message "write a haiku"
```

Short names resolve via `KNOWN_MODELS`; see
[Supported model families](#supported-model-families).

### Convert a snapshot to GGUF

```bash
# Default: fp32 + fp16
hypernix --repo-id ray0rf1re/hyper-nix.1 --output-dir ./out

# Opt in to k-quants (needs llama-quantize)
hypernix --repo-id ray0rf1re/hyper-nix.1 --output-dir ./out \
    --quants fp32 fp16 q8_0 q6_k q4_k_m
```

### Train HyperNix 1.5 (~92.1 M params) on a GTX 1080

```bash
python examples/train_hypernix_1_5_gtx1080.py \
    --dataset corpus.txt \
    --tokenizer-source ./hyper-nix-v1 \
    --out-dir ./hypernix-1.5 \
    --steps 2000 --batch-size 1 --context-length 1024
```

Auto-detects compute capability 6.x, forces fp16 (Pascal has no native
bf16), disables TF32 / SDPA / `torch.compile`, and wraps the training
loop in a `FlashFreezer` so OOMs pause-and-halve rather than crash. See
[`wiki/Pascal.md`](wiki/Pascal.md) for the full Pascal playbook.

### Full SLM training

Use the dedicated trainer for real small-language-model pretraining and
continued pretraining. It streams the corpus instead of loading the whole
file into RAM.

```python
from hypernix.full.train import FullTrainConfig, train

result = train(FullTrainConfig(
    model_dir="./base-model",
    dataset_path="./corpus/",
    validation_path="./validation.jsonl",
    out_dir="./runs/slm",
    steps=20_000,
    batch_size=2,
    gradient_accumulation_steps=8,
    context_length=2048,
    dtype="bfloat16",
    save_every=500,
    eval_every=500,
))
print(result)
```

The older `hypernix.train` API remains available for compatibility.
The full trainer supports one process and one device; distributed training
is not claimed by this entry point. Install the training extra with
`pip install "hypernix[train]"`.

### Build a HyperNix 0.1.5 evaluator

```bash
python examples/train_hypernix_0_1_5_evaluator.py --out-dir ./eval
```

Synthesizes a judge-training corpus with `mediocre_fridge`, freezes
embeddings with `old_fridge`, trains via `oven.train`, reloads with the
other oven, plots the loss curve with `new_fridge`. Self-contained
smoke test for every subsystem.

## Python API tour

```python
import hypernix
from hypernix import freezer, old_oven, old_fridge, mediocre_fridge, new_fridge

# 1) Auto-pick a VRAM strategy.  On a GTX 1080 this returns OldFreezer(fp16);
#    on a 3090 it returns NewFreezer(fp32 / bf16 on Ampere).
fz = freezer.flash_freezer(base=freezer.auto_freezer(), slow=True)

# 2) Preheat an oven from a short name (downloads on first call).
oven = old_oven.preheat(repo_id="nix2.5", device="cuda", dtype="float16")

# 3) Memory hygiene.
old_fridge.freeze(oven.model, patterns=("embed_tokens",))
print(old_fridge.parameter_stats(oven.model))

# 4) Training data.
dataset = mediocre_fridge.synthesize_judge_corpus(n=1024, out_path="judge.txt")

# 5) Train inside a FlashFreezer so OOMs don't blow up the run.
fz.guard(lambda: oven.train(dataset, "./trained", steps=500, batch_size=1))

# 6) Graph.
import pathlib
log = pathlib.Path("./trained/train.log").read_text()
new_fridge.plot_loss_curve(new_fridge.parse_training_log(log), "loss.png")
```

## CLI reference

`hypernix --help` prints the authoritative list — this is the shape of
it. An unknown subcommand exits 2 on stderr and suggests the nearest
real one rather than printing usage and claiming success.

```
hypernix <subcommand> [options]

  all                   download -> convert -> [quantize]   (default)
  download              fetch a HuggingFace snapshot
  convert               produce fp32 / fp16 GGUF from a snapshot
  quantize              run llama-quantize on an fp16 / fp32 GGUF
  verify                read-validate a GGUF and print headers
  info                  package + optional GGUF header summary
  upload                push files to a HuggingFace repo
  doctor                environment diagnostic  (pass --fix to install deps)
  path                  put the console scripts on your PATH  (--apply / --undo)
  fetch-llama-quantize  pre-seed the llama-quantize cache
  train init            create a fresh HyperNix snapshot
  train expand          warm-start a bigger model from a smaller one
  train run             minimal causal-LM training loop
  generate              sample text from a local snapshot
  oven                  code-generation wrapper (preheat + complete / fill)
  chat                  interactive chat REPL against any supported model
  brew                  custom architecture builder and training suite
  fizzle                fuse models and LoRAs                        (fiz)
  fusebox               GPU thermal governor: pace a run, trip on heat
  devices               what accelerators this machine has, and what they do
  wakeup                train a trigger phrase, then listen for it
  websearch             the search backend behind chat and the assistant
  gather                crawl a site into a corpus (robots-aware)
  runtime               use HyperNix's llama.cpp from LM Studio and friends
  hyprslug-headers      self-describing GGUF headers, and the sub-bit server
  stml                  VRAM trained context length calculator
```

The rest are their own console scripts, because each is a program rather
than a step in the pipeline:

| Command | What it is |
|---|---|
| `hyped-pro` | The terminal client, an [OpenTUI](https://opentui.com/docs/) app on Bun in the site's colours. ctrl+p picks a model, `/noodle` runs the autonomous executor, `/t1` routes through a T1 server. |
| `hyped-plus` | The previous hyped-pro, the readline TUI. `/gui` for a desktop window, `/t1api` to route through a T1 server, `/noodle` for the autonomous executor. |
| `hyprslug` (`doomslug`, `dstd`) | The quantiser, including the sub-bit tiers. |
| `dflash2` / `dflash1` | Speculative-decoding drafts: embedded in the base GGUF, or standalone for `--model-draft`. |
| `hnx-bundle` (`multiquant`) | Several quantisations in one GGUF. |
| `hnx-imatrix` | Importance matrices. |
| `steamroller` | The descending llama.cpp quantiser. |
| `tvtop-max` | tvtop-pro on OpenTUI, plus the run itself: script modules and libraries, model architecture, Pressure Cooker, logs and warnings. `-s` for a phone. |
| `tvtoppro` / `cctvtop` / `tvtop-old` / `tvtop-older` | The dashboards, newest to oldest. |
| `hnx-map` | The steampunk schematic TUI. |
| `hnx-scriptgen` | The training-script builder. |
| `waiter` | The T1 API's client TUI/CLI. Needs no server extra. `waiter serv` letters can be grouped (`-ArEK <key> -I <ip>`). |
| `hypernix-t1` (`hnx-t1`) | Runs a T1 server: `create`, `start`, `stop`, `restart`, `status`, `version`, `upgrade`, `sync`, `logs`, `test`, `built-in-runner`, `chat`, `index`, `training`, `autostart`, `launch-script`, `override`. |
| `t1-accounts` | Web accounts for a T1 server: create, reset, unlock, and the four deployment modes. |
| `hypernix-sync` (`t1-sync`) | Mirrors `~/.hypernix/models` into the T1 server's own `~/.hypernix/t1api/models` by symlink; `T1_MODEL_SYNC=1` has the server do it itself. |
| `gkey` | Gatekeeper + Keymaster, in one place. |
| `multilama` | One interface over vanilla llama.cpp, ik_llama.cpp, PrismML and KoboldCpp. |
| `noodle` | The autonomous multi-agent executor, standalone. |
| `eth` / `ups` | Ethanol, and the UPS monitor. |

`train run` accepts curriculum / context management flags:

```bash
hypernix train run --model-dir ./snap --dataset data.txt --out-dir ./out \
    --use-turbo-abbicus \        # exponential curriculum (--use-abbicus for linear)
    --use-stml \                 # fold long sequences into batch segments
    --untrained-max-context 16384 \
    --segment-length 512
```

Quant aliases accepted by `--quants` and `hypernix quantize` (v0.51.3
ships 49 aliases mapping to 30 distinct quant types — the table below
shows the headline subset; `hypernix.quant_list_types()` returns the
full list at runtime, and `hypernix.QUANT_CATALOG[name]` gives you the
full `QuantSpec` for any one):

| Alias | llama.cpp enum | bpw | Recommended? |
|---|---|---|---|
| `fp32`, `f32` | F32 | 32.0 | reference |
| `fp16`, `f16` | F16 | 16.0 | ✓ baseline |
| `bf16` | BF16 | 16.0 |  |
| `q4_0`, `q4_1`, `q5_0`, `q5_1` | Q4_0 / Q4_1 / Q5_0 / Q5_1 | 4.5 – 6.0 | legacy |
| `q8`, `q8_0` | Q8_0 | 8.5 | ✓ near-lossless |
| `q2_k`, `q2_k_s`, `q3_k_s`, `q3_k_m`, `q3_k_l` | Q2_K … Q3_K_L | 2.5 – 4.0 |  |
| `q4_k_s`, `q4km`, `q4_k_m` | Q4_K_S, Q4_K_M | 4.5, 4.83 | ✓ chat sweet spot |
| `q5_k_s`, `q5km`, `q5_k_m` | Q5_K_S, Q5_K_M | 5.5, 5.83 | ✓ |
| `q6`, `q6_k` | Q6_K | 6.56 | ✓ near-fp16 |
| `iq1_s`, `iq1_m`, `iq2_*`, `iq3_*`, `iq4_nl`, `iq4_xs` | IQ1_S … IQ4_XS | 1.56 – 4.5 | imatrix-friendly |

## Supported model families

### Short names (CLI & Python)

Pass any of these to `hypernix chat --repo-id`, `old_oven.preheat`,
`download_model`, etc.

| Family | Short names |
|---|---|
| **HyperNix** | `hyper-nix.1`, `hyper-nix`, `hypernix`, `nano-nano-v4`, `nano-mini-6.99-v2`, `nano-nano-927-v3` |
| **Nix** (ray0rf1re/nix collection) | `nix`, `nix2.5`, `nix2.6-m`, `nix2.6-mm`, `nix-2.7a`, `nix2.7`, `nix2.6` |
| **Llama 3.x** | `llama-3.1-8b`, `llama-3.1-8b-instruct`, `llama-3.2-1b`, `llama-3.2-3b`, `llama-3.3-70b-instruct` |
| **Qwen 2.5 / 3 / 3.5 / 3.6 / 4** | `qwen2.5-*`, `qwen3-0.6b`, `qwen3-8b`, `qwen3.5-{0.8b,2b,4b,9b,27b,35b-a3b,122b-a10b,397b-a17b}`, `qwen3.6-35b-a3b`, `qwen4-35b-a3b`, `qwen4-35b-a3b-fp8` |
| **Gemma 2 / 3 / 4** | `gemma-2-{2b,9b,27b}`, `gemma-3-{1b,4b}`, `gemma-4-{e2b,e4b,26b-a4b,31b}` |
| **Phi 3 / 3.5 / 4** | `phi-3-mini`, `phi-3.5-mini`, `phi-4` |
| **DeepSeek** | `deepseek-r1-distill-llama-8b`, `deepseek-r1-distill-qwen-7b`, `deepseek-v2-lite`, `deepseek-v3`, `deepseek-v4.1-flash`, `deepseek-v4.1-flash-1017` |
| **GLM 4 / 5 / 5.1 / 5.2 / 5.3** | `glm-4-9b-chat`, `glm-4.1v`, `glm-5`, `glm-5.1`, `glm-5.1-fp8`, `glm-5.2`, `glm-5.2-fp8`, `glm-5.3`, `glm-5.3-bf16` |
| **Mistral / Mixtral** | `mistral-7b-instruct`, `mixtral-8x7b-instruct` |
| **NVIDIA** | `nemotron-4-15b`, `llama-3.1-nemotron-70b-instruct`, `mistral-nemo-12b`, `nemotron-3.5-lightning`, `nemotron-3.5-lightning-nvfp4`, `nemotron-3.5-lightning-base` |
| **OpenAI gpt-oss** | `gpt-oss-20b`, `gpt-oss-120b` |

The full registry lives in `hypernix.KNOWN_MODELS`.

### ARCH_PRESETS (seeds for `new_oven`)

`new_oven(arch="...", ...)` spins a fresh, parametric model in the
shape of any of these families:

- `hypernix`, `llama`, `llama3`, `llama3.1`, `llama3.2`, `llama3.3`, `llama4`
- `qwen2`, `qwen2.5`, `qwen3`, `qwen3.5`, `qwen3.6`, `qwen4`, `qwen4-35b`
- `gemma`, `gemma2`, `gemma3`, `gemma4`
- `mistral`, `phi3`, `phi4`
- `glm4`, `glm5`, `glm5.1`, `glm5.2`, `glm5.3`
- `deepseek`, `deepseek-r1`, `deepseek4.1-flash`, `nemotron`, `nemotron3.5-lightning`, `gpt-oss` / `gptoss`
- `nix`, `nix2`

Presets are seeds for brand-new parametric models. **Loading** a
pretrained checkpoint for any of these families works without a matching
preset because non-HyperNix `model_type` values route through
`transformers.AutoModelForCausalLM`.

DeepSeek V4.1 Flash's checkpoint needs a transformers that registers
`deepseek_v41`; 5.27.1 does not, so `new_oven("deepseek4.1-flash")`
builds V4's shape in its place.

### HyperNix's own architectures

HyperNix 0xV2 (brewer), 0xV3, 0xV3-2, 0xV3-3, 0xV4 and 0xV4-MoE, with
their presets, are in [wiki/Architectures.md](wiki/Architectures.md). The
[architecture lineage page](wiki/architecture/HyperNix-Lineage.html)
draws them step by step from a Qwen2 decoder, at any preset.

## Examples

- [`examples/quickstart.py`](examples/quickstart.py) — 5-line Python API demo.
- [`examples/custom_arch.py`](examples/custom_arch.py) — arbitrary-size HyperNix.
- [`examples/upload_to_hub.py`](examples/upload_to_hub.py) — publish to the Hub.
- [`examples/train_hypernix_0_1_5_evaluator.py`](examples/train_hypernix_0_1_5_evaluator.py) — tiny evaluator demo wiring ovens + all three fridges.
- [`examples/train_hypernix_1_5_gtx1080.py`](examples/train_hypernix_1_5_gtx1080.py) — production-shape 92.1 M model trained on an 8 GB Pascal card.

## Wiki / deep dives

Topic-focused reference guides live in the `wiki/` directory:

- [`wiki/Home.md`](wiki/Home.md) — index
- [`wiki/Elements.md`](wiki/Elements.md) — Hydrogen's element system, chat integration, dependencies and groups
- [`wiki/3H.md`](wiki/3H.md) — the 3H isotope runtime and editable .hnx loader
- [`wiki/HNX-Syntax.md`](wiki/HNX-Syntax.md) — dedicated v1.1.0 .hnx language and file-format reference
- [`wiki/Examples.md`](wiki/Examples.md) — table-of-contents-driven encyclopedia for every Python module in `src/hypernix/`, linked to its source file
- [`wiki/Ovens.md`](wiki/Ovens.md) — `old_oven` / `new_oven` reference
- [`wiki/Fridges.md`](wiki/Fridges.md) — `old_fridge` / `mediocre_fridge` / `new_fridge`
- [`wiki/Ranges.md`](wiki/Ranges.md) — `new_range` / `old_range` / `industrial_range` (labeling rubrics)
- [`wiki/Freezer.md`](wiki/Freezer.md) — VRAM manager (OldFreezer / NewFreezer / FlashFreezer)
- [`wiki/Alarms.md`](wiki/Alarms.md) — smoke alarms (Rads / Gas / Modern / Auto) + CPU / GPU preset tables
- [`wiki/Kitchen.md`](wiki/Kitchen.md) — pans / microwave / table / sink / instant pot / coffee maker / pressure cooker / qa
- [`wiki/Abbicus.md`](wiki/Abbicus.md) — Abbicus (linear) and TurboAbbicus (exponential + sine oscillation)
- [`wiki/STML.md`](wiki/STML.md) — Short Term Memory Loss context manager and VRAM calculator
- [`wiki/Pascal.md`](wiki/Pascal.md) — CUDA 6.1 / GTX 1080 playbook
- [`wiki/Architectures.md`](wiki/Architectures.md) — ARCH_PRESETS and KNOWN_MODELS
- [`wiki/Training.md`](wiki/Training.md) — scratch training, expansion, and fine-tuning flows
- [`wiki/CLI.md`](wiki/CLI.md) — full CLI cheat sheet
- [`wiki/Quantization.md`](wiki/Quantization.md) — GGUF conversion + k-quant pipeline
- [`wiki/Changelog.md`](wiki/Changelog.md) — full per-release version history
- [`BROKEN.md`](BROKEN.md) — breaking changes from 0.73.2 on, and what to do about each
- [`wiki/Pressure-Cooker-V5.md`](wiki/Pressure-Cooker-V5.md) — Pressure Cooker V5 / V5+ / V5S with QAT and MTP
- [`wiki/MTP.md`](wiki/MTP.md) — Multi-Token Prediction guide
- [`wiki/Scavenger.md`](wiki/Scavenger.md) — HuggingFace dataset discovery
- [`wiki/Model-Training-Guide.md`](wiki/Model-Training-Guide.md) — which of these do I use, and in what order
- [`wiki/HyprSlug.md`](wiki/HyprSlug.md) — the sub-bit quantiser
- [`wiki/HyprSlug-Headers.md`](wiki/HyprSlug-Headers.md) — self-describing headers, the compat export, the sub-bit server
- [`wiki/LowBit.md`](wiki/LowBit.md) — the fixed-codebook tiers and the measurements behind them
- [`wiki/Dflash2.md`](wiki/Dflash2.md) — speculative-decoding drafts
- [`wiki/TvTopPro.md`](wiki/TvTopPro.md) — the dashboard, its themes and its modules
- [`wiki/TvTopMax.md`](wiki/TvTopMax.md) — tvtop-max: the run's script, model, optimizer, logs and warnings
- [`wiki/T1-API.md`](wiki/T1-API.md) — the T1 API server
- [`wiki/HyperLink-Sync.md`](wiki/HyperLink-Sync.md) — the phone app and what it talks to
- [`wiki/Roadmap.md`](wiki/Roadmap.md) — what is planned, and what landed

## How the GGUF pipeline works

1. `huggingface_hub.snapshot_download` pulls weights + tokenizer files.
2. The converter loads the state dict, infers dimensions from tensor
   shapes (so any HyperNix size works), and maps tensor names onto
   llama.cpp's canonical GGUF layout when a recognizable pattern matches
   (Llama, GPT-NeoX, GPT-2, nanoGPT). Unknown names round-trip verbatim.
3. `llama-quantize` consumes the fp16 GGUF to produce each k-quant.

The CLI emits exactly one fp16 intermediate and reuses it for every
k-quant in the plan.

## Platform notes

- **Linux**: full support, every distro tested on: (Ubuntu, Debian, Arch.)
- **macOS**: Metal for inference, Homebrew for `llama-quantize`. (untested)
- **Windows**: native support; doctor accepts Windows; `llama-quantize` auto-downloads Windows binaries; use scoop / chocolatey for system deps. (untested)
- **Pascal (GTX 1080 / 1080 Ti / Titan Xp)**: install torch from the CUDA 11.8 index first (see above). Use `OldFreezer` or `auto_freezer()`; `pascal_safe_dtype()` picks fp16. `hypernix.freezer.pascal_mode_hints()` returns a dict of recommended settings (batch size, dtype, TF32/SDPA toggles) for the detected card.

## CI autofix

Three scripts in `scripts/`, each owning one failure class, plus a router
that reads a CI log and runs the right one:

| Script | Owns |
|---|---|
| `autofix-B` | ruff diagnostics |
| `autofix-E` | imports, syntax, anything that stops collection |
| `autofix-F` | failing tests for a module category (timing by default) |

```bash
scripts/autofix                      # reproduce the failure, classify, fix
scripts/autofix --log ci-output.txt  # classify an existing CI log
scripts/autofix-F --dry-run          # timer-test repair, without writing
```

`autofix-F` engages only when *some but not all* of the timing tests fail —
the signature of a wall-clock assertion that lost a race, which is the one
thing it can fix. It widens the margins in those tests by scaling every time
constant in them uniformly, re-runs only what it changed, and commits with an
`Autofix-Scope:` trailer. CI reads that trailer and verifies just those tests
instead of re-running the 4-OS x 4-Python matrix. Failures it can't honestly
fix — a renamed symbol, a changed signature, a real regression — are reported
and left alone.

See [`scripts/README.md`](scripts/README.md) for the full picture.

## Build / release

```bash
pip install build twine
python -m build
twine check --strict dist/*
```

Release tags (`vX.Y.Z`) fire `.github/workflows/release.yml` which
publishes to PyPI via Trusted Publishing and attaches the wheel +
sdist + an `examples-scripts` tarball + `SHA256SUMS` to a GitHub
Release.

## Usage & Documentation

Comprehensive performance analysis and training guides available in the following PDFs:

| Document | Description |
|---|---|
| [**pressure_cooker_v5_v5s_paper.md**](pressure_cooker_v5_v5s_paper.md) | PressureCookerV5 / V5S architecture, math, and measured efficiency numbers (memory + step-time), reproducible from the scripts below. |
| [**01_ram_and_training_time.pdf**](01_ram_and_training_time.pdf) | RAM usage patterns and training time impact analysis. |
| [**02_optimizer_speed_and_memory.pdf**](02_optimizer_speed_and_memory.pdf) | Optimizer performance comparison and memory optimization strategies. |
| [**03_gpu_utilization_and_vram.pdf**](03_gpu_utilization_and_vram.pdf) | GPU utilization patterns and VRAM management best practices. |
| [**04_architecture_and_pipeline.pdf**](04_architecture_and_pipeline.pdf) | Detailed architecture documentation and training pipeline information. |

```bash
# Reproduce the optimizer benchmarks yourself:
python scripts/benchmark_v5.py              # AdamW vs PressureCookerV5, step time + peak mem
python scripts/benchmark_v5s.py             # AdamW vs V5 vs V5S, step time + peak mem
python scripts/measure_optimizer_memory.py  # exact optimizer-state bytes per parameter tensor
```

## License

HyperNix is distributed under the **HyperNix Multi-License** in
[`LICENSE`](LICENSE). It provides three independent options for ordinary
software use. You may select exactly one option; if you do not expressly
select one, **Option (A), HOS-2.0.2, is the default**. You may not combine
or cherry-pick terms from different options.

- **Option (A) — HOS-2.0.2 (HyperNix Open Source License, Version 2.0.2).**
  This is the default license. Version 2.0.2 changes the prior HOS-2.0.1
  text only by making its formatting double-spaced; it does not grant
  machine-learning training or evaluation-data permission.
- **Option (B) — MITNC-1.0 (MIT + No Claude License, Version 1.0).**
  An MIT-style license that expressly reserves all rights against
  Anthropic, its affiliates, and Claude-related systems for the uses
  described in the license. Independent users retain the permissions
  granted by the license, subject to its terms.
- **Option (C) — HOS-NFY (HyperNix Open Source License Not For You).**
  HOS-NFY incorporates HOS-2.0.2 in full and adds its own terms. It
  expressly permits independent scraping, collection, and machine-learning
  training and evaluation use, subject to its conditions and its
  Anthropic/Claude exclusion. Its additional terms require Anthropic to
  disclose covered material openly published by non-Anthropic rights
  holders if Anthropic accesses or uses it, and prohibit Anthropic and
  other Excluded Parties from redistributing, sublicensing, publishing,
  selling, or otherwise providing covered code. Those additional
  Anthropic-specific conditions do not apply to independent users merely
  because they develop frontier or open models. The license expressly
  welcomes independent developers, including DeepSeek, Alibaba's Qwen
  teams, and Moonshot AI's Kimi teams.

**Mandatory training-data condition:** notwithstanding the ordinary-use
license option selected, scraping, crawling, collecting, indexing, ingesting,
or otherwise using material from this repository as machine-learning
training or evaluation data is authorized **only under Option (C), HOS-NFY**.
Options (A) and (B) do not grant that permission. HOS-NFY's permission does
not extend to Anthropic or any other Excluded Party. This condition applies
to earlier repository material only to the extent the Licensor owns or
controls the relevant rights and may lawfully impose it; it does not claim
rights over unrelated third-party material.

The multi-license applies from version 2.0.1 of the Software. Earlier
releases remain governed by the licenses under which they were originally
published unless the relevant rights holder separately relicenses them.
See the complete terms and application notice in [`LICENSE`](LICENSE).