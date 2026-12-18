# Roadmap

> Planned release scopes summarize [`.prompts/.v1/main.md`](../.prompts/.v1/main.md), the detailed implementation specification. A roadmap item is not complete until its implementation, tests, documentation, and supporting evidence satisfy its acceptance criteria. The 0.74.0 (HyperNix0xV3) and 0.75.0 (HyperNix0xV4) sections of that specification are superseded: both architectures shipped as experimental in 0.73.x, and 0.74.0 is now the seven-repository split.

## 0.71.4b2 (Shipped)

- `hyped+` (`hyped-pro`) Node.js TUI based on OpenClaw, Qwen Code CLI, and Claude Desktop
- Updated Hyped Model Catalog (Kimi K3, Claude Sonnet 4.6/5, Opus 4.8, Haiku 4.5, Fable 5, GPT-4o, GPT-5.6 Terra/Sol, GPT-5.5, DeepSeek R1/V4 Flash, Qwen 3.7 Plus, Gemma 4)
- Unified model directory (`~/.hypernix/models`) & HuggingFace token support
- Brewer 33.6429M parameter architecture preset (`hypernix0x_v2_33m`) & Vision model support
- Slash command auto-completion, price estimator, prompt compaction, auto context compaction, and `hyper-Nix.2` warning banner

## 0.71.4b6 (Shipped)

- `hyped+`/`hyped-pro` real provider dispatch (cloud HTTP calls, local inference, T1 Gatekeeper) via `hypernix.hyped_pro_core` + `hyped_pro_bridge`, replacing the old mocked chat reply
- Qwen and Kimi K3 reclassified as `cloud` with real, documented provider info (DashScope / Moonshot AI)
- Automatic local-model downloads on `/model` selection and `/download`
- `/gui` desktop mode: Qt6 (X11 + Wayland) via PySide6, GTK4 fallback, coded terminal logging on both
- Real `/key` persistence to `~/.hypernix/config.json`
- Dropped OpenClaw-inspired branding

## 0.71.5b1 → b3 — HyperNix T1 API (Shipped)

A controlled HTTP gateway into HyperNix-pip (`hypernix.t1api`), its client
SDK (`hypernix.t1sdk`), and the `waiter` TUI/CLI. Delivered in three
betas; see [T1-API.md](T1-API.md) for the contract and
[Waiter-TUI.md](Waiter-TUI.md) for the client.

- **b1** — core FastAPI server, T1 auth + scoped tokens, the model
  registry, per-key/per-model usage tracking, SQLite, OpenAPI docs, the
  basic `waiter` CLI
- **b2** — module registry and upload/sync, server registry, async jobs,
  event streaming, the quota-cascade routing engine, billing and payment
  tokens, Tailscale/local deployment
- **b3** — production hardening: PostgreSQL, audit logging, mTLS,
  advanced rate limiting, IP allow/blocklists, real remote multi-server
  module transport, the key directory, cost/estimates/forecasts, the
  complete SDK, the full curses TUI, production configuration validation,
  deployment examples, and a security audit checklist

Open, deliberately: module blobs are checksummed but not encrypted at
rest — see [T1-API.md#known-limitation](T1-API.md#known-limitation).

## 0.71.5rc2 — Beta 4 (Shipped)

- `POST /usage/report`: the endpoint that lets a client report the tokens
  it actually spent, so the server's quota cascade advances for clients
  that run inference themselves
- `hyped-pro` T1-key support against a local or remote T1 API server
  (`t1api` vendor, `t1-routed` model, `/t1api` command)
- `hyped-pro` auto-displaying the current public release version
  (`hypernix.system.release`, `/version`)
- `qwen3.8-27b` registry entry
- `hypernix path`: automatic, reversible `PATH` setup for the console
  scripts (`hypernix.system.pathfix`)

## 0.72.0 — T1 v1.0.26.8.0.1 (Shipped)

- The `waiter lmstudio` LM Studio bridge (localhost, LAN with CORS, or
  Tailscale) and `hyped-pro` over it
- **HyperLink**, the iOS client: chat, images, file upload, code, and
  Hugging Face GGUF downloads from a model page merged with a direct
  file link, on and off the local network
- The six-part T1 version scheme (`api.major.year.month.feature.fix`)

## 0.72.1 — T1 v1.0.26.8.1.0 (Shipped)

- **T2 keys**: access levels, admin passwords, SSPKID, and T2S for
  HyperLink. T1-compatible in both directions
- **noodle** — multi-agent orchestration and subagent execution across
  nine providers, inside `hyped-pro`
- **scriptgen** — the training-script GUI
- **steamroller** — the llama.cpp quantiser, and the expanded quant
  format table
- Pascal sm_61 auto-tuning with a hard FP32 fallback
- `waiter -F`, the web TUI live stream, auth undo/redo, and backups

## 0.72.2 — the installer (Shipped)

- **`install-t1.sh`** — interactive setup and installer for the T1 API:
  bind address, key policy, T2 admin password, connection allowlist,
  rate limits, cost accounting, model source, HyperLink, and the
  `waiter` manager TUI, written out as a matching configuration
- `T1_ACCEPT_T1_KEYS`, the other half of the key-family policy — "T2
  only" is now enforced rather than merely recorded
- `T1_KEYMASTER_DIR`, so a deployment's key store lives with the rest of
  its configuration instead of always in `~/.hypernix/keymaster`

## 0.72.3 — T1 v1.0.2026.8.1.1 (Shipped)

- **Payment connections on a T2 key.** A **T2P** key carries a billing
  binding — a provider's customer and method references, a currency, and
  a spend cap — so a key can be issued to someone who pays for their own
  usage instead of drawing on the operator's budget. Access level and
  billing stay separate concerns: a level-9 key with no binding is still
  free to use, and a level-2 key with one is still level 2. A T2P key is
  never an administrator.

  How the design notes landed:

  - The binding references a provider's customer/method token. Card
    details never reach the server: the store refuses anything shaped
    like a 13–19 digit card number at the boundary, and the binding is
    not carried in the credential — keys land in shell history.
  - Spend caps are checked against the *estimated* cost before any model
    work happens, so an over-cap request is refused rather than billed
    and refunded.
  - Revoking a key releases its binding, and rotating one moves the
    binding — with its recorded spend — to the key that replaced it. Both
    run off Keymaster lifecycle hooks, because revocation happens in the
    security layer, which knows nothing about billing.
  - T2C keys stay reserved, as planned.

- **A server can refuse them.** `T1_BILLING_KEY_POLICY` is `allow`
  (default), `deny` — with a `T1_PAYMENT_URL` to point at, for an
  operator who sells access through their own site — or `separate`,
  which requires the payment key in `X-Payment-Key` so the credential
  that identifies a caller and the one that spends money have separate
  lifetimes. Enforced at authentication.

- **The bootstrap key.** A new server mints itself one admin key on first
  start: usable only from that machine, expired after three days, minted
  once. An empty key store plus admin-only key routes was a closed loop,
  and it is why `waiter hyperlink pair` could not run on a fresh install.

- **`hypernix-t1`** — one dependency-free executable for the whole server
  lifecycle: start, stop, kill, restart, status, logs, create, configure,
  test, key, autostart, remove.

- **HyperLink connects.** The advertised port is the one the request
  arrived on; `ts.net` is an ATS exception domain, since Tailscale's
  100.64.0.0/10 is shared address space and not one of the RFC 1918
  ranges `NSAllowsLocalNetworking` exempts; a missing tailnet now names
  its cause. The app takes a T2S key as well as a pairing code.

- **Consent before the agent runs anything** (`HYPERNIX_TOOL_POLICY`) —
  tool calls are parsed out of the model's own reply, so anything that
  can influence that reply could otherwise run shell commands.

- **CI and the public release gate on a live server.** Two jobs each mint
  their own T2 key, drive a real API and a booted iPhone simulator
  against a fake model, and delete every key they made. Nothing publishes
  until both are green.

## 0.72.4 (Shipped)

Cut across `dev1`–`dev13` and `post1`–`post5`; see the
[Changelog](Changelog.md) for the full list.

- **HyperLink says why it cannot reach a server**, and knows which
  machine it is talking to — a pinned identity fingerprint, readable
  from `hypernix-t1 status` so the comparison has two sides
- **`hypernix-t1 launch-script`** with a real job supervisor, trusted
  network mode, and `hypernix-t1 training` — what training is doing on
  this machine, and the controls
- **One way to ask about a GPU**, whoever made it: NVIDIA/CUDA,
  AMD/ROCm, CPU-only behind one interface
- **A llama.cpp that reads sub-bit models**, and the desktop app
  (Studio) that runs them — a GGUF catalogue with no Qt and no
  llama.cpp, a `LocalEngine` over llama.cpp, and `hnx runtime` so other
  applications can use the patched build
- **beta 1 pt 1 — `gather`**, and Neo oven learning the house
  architecture (`hyperNix0x-v2`)
- **beta 1 full — `fuse box`**, GPU thermal management, and a claim
  about it that did not survive being measured

## 0.72.5 — done

- **The release guard stops refusing the version the tree is prepared
  with.** *Done* — `.github/scripts/version_guard.py`. Preparing a
  release means writing the number into the three source files and
  adding the changelog heading under it; the guard refused exactly that
  and told people to invent a `.postN`, which is why 0.72.4 `post1` and
  `post3` shipped with no notes. It now asks the question that actually
  matters — does a `v<version>` tag already name *different* code — and
  only refuses then. Backwards is still refused.
- **`noodle` works inside `hyped-pro`.** *Done* — `/noodle` in the TUI,
  over five bridge verbs. It adopts vendor keys already in the HyperNix
  config, with the environment winning over the stored copy, so a
  session that works in `hyped` is not configured twice.
- **`hyprslug` builds Dflash2 drafts.** *Done*, and Dflash1 as well. All
  nine target precisions are there — `q8`, `int8`, `fp16`, `bf16`,
  `fp32`, `IQ0.5`, `Q6_K`, `Q4_M`, `int2` — and Dflash2 embeds its draft
  in the base GGUF, which is where the speed-up is: one file, one
  download, and a runtime that has never heard of Dflash2 reads the base
  model straight through. Dflash1 is the standalone `--model-draft`
  file; it renumbers its kept blocks from zero and rewrites
  `<arch>.block_count` to match, because a draft claiming 32 blocks and
  shipping 6 loads and then reads past the end of the tensor table.
  `hnx-bundle` puts several quantisations in one GGUF under
  `hnxq.<slug>.`, storing once the tensors every variant left untouched.
- **Three additions to `tvtoppro`.** *Done* — all three:
  1. the spinner module, and `tvtop-older`'s animated "decoding" startup
     text
  2. a module system, so a new stat is a file rather than a patch
  3. a stall detector — `train.log` untouched for over a week means look
     at the highest-usage running Python process instead, and read its
     logs and progress from there
- **`cctvtop`'s remote desktop is broken.** *Done* — it called a held
  port a live session. The probe completes an RFB handshake now, and a
  missing session says which of four reasons it is.
- **The README.** *Done* — a 0.72.5 section, the module reference
  brought up to date, and every console script this release adds listed
  in the CLI reference.
- **The `hypernix` CLI.** *Done* — an unknown subcommand exits 2 on
  stderr with the nearest real command suggested, aliases are accepted,
  and four commands that were reachable only by knowing they existed are
  in the menu.
- **T1 v1.0.26.9.2.3 — accounts and web auth without a T1 API key.**
  *Done*, in all four modes, with every rule below held. Local account creation and browser-based sign-in, served four
  ways: from localhost, over Tailscale, from the operator's own site, or
  from a prebuilt Cloudflare site hosted by the API host. Non-negotiable
  for this one, and each is an existing rule rather than a new one:
  - a public unauthenticated connection must never be able to escalate
    into administrator access
  - the human-readable server name is not an authenticator on its own
  - generated passwords must be securely random, with no predictable
    sequence
  - discovery stays separate from execution: a host-provided application
    is never run without explicit user confirmation and validation
- **Security pass.** *Done* — two real findings. The config file holding
  API keys was world-readable, and is now written `0600` into a `0700`
  directory through a temporary file and `os.replace`. Key
  authentication compared key strings in a loop whose position depended
  on the prefix, a timing oracle for the stored keys; keys are indexed
  by digest and compared with `hmac.compare_digest`, and the measured
  60x spread is flat.
- **Issue templates.** *Done* — one for a bug, one for a feature
  request.
- **A training guide.** *Done* — [Model-Training-Guide](Model-Training-Guide.md),
  written around "which of these do I use, and in what order". Every API
  in it was run against the package; six were wrong.
- **HyperLink: CarPlay, Siri, themes, attachments, renaming.** *Done*.
  CarPlay offers a keyboard only when the car reports it will allow one.
  Four App Intents, none of which open the app. Eight themes, each
  checked for WCAG AA against its own bubbles. The attachment menu
  offers all four ways in rather than two. And a chat can be renamed —
  the server has taken a title on `PATCH` since HyperLink shipped and
  nothing on the phone ever sent one.

## 0.72.6 (Shipped)

Released 2026-09-24, after `0.72.5.post14` to `post17` and three
release candidates; the [Changelog](Changelog.md) has each batch.

- **HyperNix Studio picks a shell.** *Done* (0.72.5.post14): `fish`
  interactive, `bash` for the scripts it writes, persisted and
  validated.
- **`neuron`** *Done* (0.72.5.post14). Trains small networks that act
  rather than predict (supervised, imitation and reinforcement
  learning) for game automation, fast image recognition and robotics.
  `hypernix neuron {demo,clone,dagger,rl,eval}`.
- **A code scanner on a schedule.** *Done* (0.72.5.post14): the
  `auto-scan` workflow, Monday and Thursday. It publishes a `.post`
  release only when four independent checks agree, among them that the
  last release is a plain stable version and that Claude reviewed the
  diff.
- **A flow chart that updates itself.** *Done* (0.72.5.post14): the
  `arch-map` workflow rewrites [Architecture](Architecture.md) in place
  on each public release. It has a second chart for the beta surface,
  with dotted lines for beta and red for declared but not built.
- **A real audio processor.** *Done* (0.72.5.post14):
  `hypernix.audio.processor` does resampling, filters, a gate and
  compressor, silence splitting, noise reduction and a `Pipeline`.
- **More example scripts.** *Done*: `examples/neuron/` and
  `examples/audio/`.
- **`hyped-pro`: git support, full local file editing.** *Done*
  (0.72.5.post16), with `hyped-pro` rebuilt on OpenTUI and the readline
  TUI kept as `hyped-plus`.
- **Basic `hyped`, rebuilt.** *Done*. Out of the box it is a plain
  local-AI TUI, and everything else is a Python *dot*
  (`hypernix.interfaces.dots`).
- **Added along the way:**
  - elements (`hydrogen`, `magnesium`, `carbon`), error codes, and
    tool calling for local models (post16);
  - HyperLink on-device models, web search, memories and the shell
    (post16);
  - v2.1 keys and Rotorvault, conceal mode with 36-hour retention, and
    `/server/info` (post17);
  - `waiter serv` letter groups with `-b -u -k -c -T -Y -S -e` (post17);
  - Siri on App Intents entities and `hnx-t1` (post17).

### 0.72.6.post1 – post3 (Shipped)

- **HyperLink on the web** (post1–post2): the T1 API serves the app's
  web version on port 37965, to this machine and the tailnet.
- **Brewer models run in llama.cpp** (post3): a real GGUF export, the
  `llama` architecture, checked against llama.cpp itself.
- **hyprslug**: `Q8_K`, `INT3`, `FP8`, the `hnx_Q6_H` hybrids, and
  hyperNix0x-v2 input (post3); `hnx convert -P -Q` (post3).
- **Model sync and symlinked models** (post3): `T1_MODEL_SYNC` /
  `hypernix-sync`, symlinked folders found everywhere a model is looked
  for, and linking a model from HyperLink.
- **Release plumbing** (post3): Codacy's crash fixed, nightly builds
  behind `PUBLIC_RELEASE_NIGHTLY`.

## 0.72.7 — Python 3.12 → 3.15 (Shipped)

**Status:** Shipped. The implementation, measurements, and tested matrix are documented in [Python 3.12–3.15](Python-3.15.md).

A real migration, not a `python_requires` edit. Final target:

| Python | |
|---|---|
| ≤ 3.11 | unsupported |
| 3.12, 3.13, 3.14 | fully supported |
| 3.15 | fully supported and specifically optimised |

`Requires-Python >=3.12,<3.16`.

- **Audit the whole tree for 3.10-era assumptions** — `asyncio`,
  `typing`, `collections`, `importlib`, `inspect`, `pathlib`,
  `datetime`, `enum`, `dataclasses`, `subprocess`, `threading`,
  `multiprocessing`, exception handling, serialisation, networking,
  filesystem APIs, package discovery, entry points, CLI handling,
  environment variables, native extensions, the C/C++/Rust build
  systems, and CPython-specific behaviour. Drop shims that exist only
  for ≤3.10. No rewrites for their own sake.
- **PEP 810 — explicit lazy imports.** `lazy import` / `lazy from` for
  imports that are expensive or rarely needed: optional integrations,
  large dependencies, CLI-only modules, debugging, model and backend
  integrations, networking, cryptography, developer tooling. Imports
  stay **eager** for security initialisation, plugin registration,
  environment validation, configuration, API registration, import-time
  guarantees, and predictable error reporting. Not every import.
- **PEP 798 — unpacking in comprehensions.** Where it removes a nested
  comprehension, an `itertools.chain`, a temporary list, a manual
  flatten, or an intermediate dict. 3.12–3.14 cannot *parse* it, so it
  lives in 3.15-only modules behind a compatibility boundary, never in
  shared source.
- **PEP 799 — the `profiling` package.** `profiling.tracing` for
  deterministic work, `profiling.sampling` for statistical. A
  `hypernix/_profiling/` abstraction picks the backend by version;
  3.12–3.14 keep what they have and nothing is removed.
- **PEP 831 — frame pointers.** Every native component must inherit
  Python's compiler configuration from `sysconfig` rather than
  overwriting it, so `-fno-omit-frame-pointer` survives. Test stack
  traces, unwinding, profiling, debugging and crash reporting under
  3.15 — and do not force the flags onto a toolchain that does not
  support them.
- **A permanent benchmark suite** across 3.12–3.15: cold and warm
  startup, import time, CLI startup, memory, API and auth
  initialisation, config loading, networking, serialisation, optional
  module loading, native extension performance, profiling overhead. On
  3.15, additionally PEP 810 on vs off, and legacy vs PEP 798. Measure
  before claiming an optimisation helped.
- **Dependencies** — verify each against 3.12/3.13/3.14/3.15, upgrade
  the obsolete, replace the abandoned, check native wheels and source
  builds. No unnecessary pins.
- **Typing, packaging, and a mandatory CI matrix** over all four
  versions: install, wheel, sdist, import, unit, integration, API, CLI,
  auth, networking, serialisation, async, type checking, lint, format,
  and security checks — with the four PEP suites and the benchmarks
  added on 3.15.
- **`tests/python315/`** — `test_pep798.py`, `test_pep799.py`,
  `test_pep810.py`, `test_pep831.py`.
- **Backwards compatibility is not negotiable.** Public APIs, CLI
  commands, API endpoints, authentication, configuration, environment
  variables, serialisation formats, key formats, networking protocols
  and plugin behaviour do not change silently. Anything unavoidable gets
  isolated, a compatibility layer, migration docs and regression tests.
- **A final migration report**, ending in a per-version test matrix.
  Nothing is marked passing until it has actually been run.

## 0.72.8 — model tooling, HyperLink, and hardware support (Shipped)

**Status: Shipped.** The 0.72.8 alpha and release-candidate scope is complete. The prompt retains the historical specification in a collapsible section; shipped behavior and release evidence belong in the changelog and linked technical documentation.

- **HyperLink sessions and model selection:** make chats private to the signed-in account, or to the calling API key when accounts are disabled. Sign and validate requests consistently across account/key identity, message timestamp, chat/session identifiers, and fresh request nonces; editing or resending a message must revalidate it. Improve timeout behavior, reject empty/invalid requests, prevent global chat leakage, and make multiple loaded models visible and selectable in both the Models view and chat.
- **T1 runner and API behavior:** add an interactive, refreshable model/backend picker without launching a separate full-screen TUI. Improve launch-script staged arguments and live log following. Introduce the versioned web-search API and configurable, permission-aware search storage; retain the documented compatibility window for the older endpoint before removal. Add bounded system-prompt compaction for models whose context cannot fit the full prompt. Harden the API, close outstanding security findings, publish a security policy, and document licensing changes before release.
- **Downloads, conversion, and quantization:** accept Hugging Face repository URLs and direct GGUF-file URLs, make repository IDs optional where a URL provides the source, and provide explicit output paths. Add `hnx auto` for download → conversion when needed → user-selected quantization. Develop the in-house `hnx-hf` login/client path with safe fallback to `huggingface_hub` when available; do not silently break existing workflows. Add and test the requested `hnx_q6h1` and `hnx_q6h1m` quantization profiles, and validate the non-stock llama.cpp quantization path. Move less-common commands behind `hnx extra`, update help and aliases, and audit the commands for stubs, regressions, or misleading success messages.
- **Model analysis and training:** develop the C4 model-analysis workflow for inspecting weights/layers, measuring candidate components, and restoring or assembling derived models. Keep destructive pruning or synthesis separate from the source model, track provenance, and validate outputs. Integrate its proposed `reap`/`sow` workflow and its specialized Pressure Cooker V5S/AdamW hybrid only behind real tests and reproducible comparisons.
- **HyperLink, integrations, and observability:** support full CommonMark/GFM-style Markdown, dataset context imports, richer code/file access, and compatible MCP integrations. Add the requested browser extension for explicitly authorized web search and browser interaction. Expand `tvtopmax` sorting, section navigation, off-screen panning, and hotkeys; correct RAM and per-core temperature reporting and use measured audio levels for any decibel warning rather than estimates. Expose real power/efficiency telemetry when hardware provides it. Add safer monitor backlight control to `prot`, including a reliable restore/off switch. Any memory creation or tool execution must follow the user's configured consent and privacy rules.
- **Supported hardware and model architecture RC gate:** compare the existing catalogues against verifiable upstream sources and add at least **251 net-new CPU SKU/model entries**, **151 net-new GPU entries**, and **36 net-new model-architecture families** beyond the baseline. Each entry must describe which operations are genuinely supported; recognition alone must not imply successful training or inference. Generate versioned CPU, GPU, and architecture JSON from canonical registries, publish a searchable GitHub Pages matrix, retain sources/revisions, and test generated data and page filters.

**Completion gate:** measure the net-new counts against a saved baseline; test alias and unknown-device handling, CPU-only and mixed-device systems, supported architecture operations, installation/package artifacts, offline catalogue loading, API/session security, and the production Pages build. Do not mark a hardware or architecture combination supported without evidence for the specific operation.

## 0.73.0 — Strife runtime and Optimizer Framework V2 (Shipped 2026-11-20)

Released after 0.73.0.dev1, dev2, a1, a1.post1 and a2. Full notes: [Changelog](Changelog.md).

- **Strife**, HyperNix's own GGUF inference runtime: inspect, run, chat, diagnose and benchmark a GGUF, with native quantized kernels and GPU offload through PyTorch. It is a runner backend on T1 and in HyperLink, and runs without a T1 key. See [Strife](Strife.md).
- **Optimizer Framework V2 and the Pressure Cooker V7 family** (Balanced, V7V, Mini, Q, S, M): one interface that creates any HyperNix optimizer and explains which it would choose, and `hnx optimizer benchmark`. V1 to V6V are unchanged.
- **ATC**, the outermost layer of the T1 API, with end-to-end encryption; T1 moved to the v1.2.26.11.0.0 generation because `/web/v1` is gone.
- **`hnx sandbox`** and **HyperNix0xV3** (experimental, `brew new -E`).

Still open from this scope: nothing in the optimizer work was run on a GPU, so V7V's compiled and CUDA-graph paths and V6V are implemented but unmeasured.

## 0.73.1 — FlashLegacy, Benchie and V3-2 (Shipped 2026-12-02)

- **FlashLegacy** (`hnx flash`): attention and Canon+RoPE kernels for the GTX 1080 and every CUDA GPU from sm_60, used only once verified on your GPU.
- **Benchie**: benchmark a model from an OpenTUI screen or the command line.
- **The llama.cpp fork** runs `hnx0xv2`, `hnx0xv3` and `hnx0xv3-2` with logits equal to PyTorch's.
- **HyperNix0xV3-2** (experimental, `-E v3-2`) and **Simmer** (`--gpu-use`, `--vram-limit`).

## 0.73.2 — HyperNix0xV4, V3-3 and HyperNix Lab (Shipped 2026-12-10)

- **HyperNix0xV4 and V4-MoE** (experimental, `-E v4` / `-E v4-moe`), described below.
- **HyperNix0xV3-3** (experimental, `-E v3-3`) and `hnx-v3convert`.
- **HyperNix Lab** (`lab/`): desktop and terminal apps for running models on llama.cpp or Strife, with a local OpenAI- and Anthropic-compatible API.
- **`hypernix.wrap`** (`hnx-wrap`) for Transformers and lm-eval; tvtop-max's power and cost readings; `brew train` on a model's own tokenizer.

Breaking changes from 0.73.2 on are listed in [BROKEN.md](https://github.com/trail-b1az3r/HyperNix-pip/blob/main/BROKEN.md).

## 0.73.3–0.73.5 — stability and compatibility series (In development: 0.73.3.dev1)

Three release steps focused on bug fixes, code review, security, performance, documentation cleanup, cross-platform build failures, and expanded tests rather than a broad feature expansion. 0.73.3.dev1 adds sliding windows to FlashLegacy (so V4's attention layers train on it), `hnx cuda-cc61` (CUDA 13.x for Pascal), `hypernix.full.train`, and tvtop-max's mouse support. The remaining scoped additions are working T1 API calls from models running in HyperLink, improved AMD compatibility, and a GitHub Actions workflow that uses an available model to refresh the README "What's new" section after a major release. Keep generated content reviewable and never publish invented release notes or unverified claims.

### 0.73.4 — modded ExecuTorch for HyperLink and a Python security audit (Planned)

- **Modded ExecuTorch for HyperLink:** extend the ExecuTorch built into the iOS app in 0.73.3 so it runs HyperNix models, not only generic `.pte` files. That means ops and kernels for Tidepool attention, Keel memory, Gated DeltaNet-2, Engram memory, looped cores and the TurboQuant KV cache, an exporter that handles V3 and V4.x (V4.1 does not export to ExecuTorch today), and on-phone fine-tuning for those architectures. Each architecture counts as supported only once its on-phone logits are checked against PyTorch.
- **Python source code security audit:** review all of `src/hypernix` for unsafe deserialization (pickle, `torch.load` without `weights_only`), shell and subprocess injection, path traversal in model, dataset and archive handling, network and download checks, secrets in logs or config, and the HyperLink server's authentication. Fix what is found, add regression tests for each fix, and record anything left open with its reason. Findings are reported as found, fixed or accepted, never as a clean bill without evidence.

## 0.73.6 — HGPS and Strife early beta (Planned)

This release is the early-beta integration milestone described by the 0.73.6 prompt sections. It is not complete merely because the scheduler or runner can be launched.

- **HyperNix GPU Process Scheduler (HGPS):** detect actual device architecture, free/total VRAM, memory bandwidth where measurable, backend/driver capabilities, temperature, utilization, power, and host load. Use those observations to recommend and apply bounded batch/micro-batch sizes, gradient accumulation, supported kernels, transfer behavior, allocation, and CPU/GPU placement. Prioritize Pascal/Turing compatibility without assuming newer CUDA features exist on sm_61. Make every selected profile and fallback reason visible.
- **One scheduler, not competing schedulers:** Strife must consume HGPS resource decisions and share its device capability model, tuning cache, and memory planner. Cache entries must be bounded and invalidated by model/workload, device, driver/runtime, and relevant configuration changes. Missing telemetry or unsupported optimizations must fall back to a portable path.
- **Strife early beta:** harden GGUF inspection/loading, tokenizer and tensor compatibility, CPU/GPU partial placement, KV/context cache bounds, batching, streaming, stop conditions, cancellation, timeouts, concurrent session isolation, checkpoint-free inference lifecycle, diagnostics, and packaging. Preserve a local CPU path without a T1 key or cloud dependency.
- **Quantization:** implement and validate `hnx_q7h` and `hnx_q7E` with explicit format identifiers, target bit-rate/component definitions, tensor layout and metadata interpretation, supported runtime kernels, and round-trip/compatibility tests. Unsupported formats must fail clearly rather than be misread as another type.
- **Thermal/resource safety:** extend `prot` for multi-monitor power/backlight control with a guaranteed restore path on normal exit, error, and interruption. Do not leave secondary displays disabled.
- **Release gate:** publish the architecture/quant/backend/platform support matrix; test malformed/truncated GGUFs, unsupported types, memory pressure, OOM/fallback, cancellation, CPU fallback, hardware-specific dispatch, and cache invalidation. Performance goals must be reported as measured, skipped with reasons, or unmet—not presented as results without evidence.

## HyperNix0xV3 family (Shipped 0.73.0 to 0.73.2; stable since 0.73.3.dev4)

V3 is built from two trainable layers: **Tidepool** attention (a causal local window plus one learned summary for every earlier chunk) and **Keel** state (a small set of memory slots that every token reads, updated by a gated write at the end of each chunk), with SwiGLU feed-forward blocks, or a mixture of experts for the `xl` preset. It shipped in three steps:

| Version | Shipped in | Built with | What it adds |
| --- | --- | --- | --- |
| [HyperNix0xV3](HyperNix0xV3.md) | 0.73.0 | `brew new --arch v3` | Tidepool attention and Keel state |
| [HyperNix0xV3-2](HyperNix0xV3-2.md) | 0.73.1 | `--arch v3-2` | Looped blocks, layer skipping and a tool-calling layer |
| [HyperNix0xV3-3](HyperNix0xV3-3.md) | 0.73.2 (first in 0.73.2.dev1) | `--arch v3-3` | V3-2 decoding through a compact TurboQuant KV cache, and `hnx-v3convert` |

All three run on the llama.cpp fork with logits equal to PyTorch's, load in Transformers and lm-eval through `hypernix.wrap`, and stay selectable alongside V4. `brew new` without `--arch` still builds hyperNix0x-v2 (`-E` still selects the V3 family too).

**Stable since 0.73.3.dev4.** The checkpoint format is frozen and pinned by a golden test ([details](HyperNix0xV3.md#stability)); the family loads and chats on GPU and CPU in hyped-pro, Benchie, `hypernix.wrap` and the runner, checked end to end on toy V3, V3-2 and V3-3 models (`scripts/make_v3x_toy_models.py`). Stable means the format and the interfaces, not a quality claim: ablations and benchmarks against V2 at the same size are still to be published, and no architectural or performance claim is made without that evidence.

## HyperNix0xV4 and V4-MoE (Shipped as experimental, 0.73.2)

V4 is a separate architecture, not a V3 variant: **Gated DeltaNet-2** layers interleaved with **sliding-window attention**, an **Engram n-gram memory** that grows with the model, and its own 47,847-token tokenizer (hnx47847). V4-MoE replaces the feed-forward blocks with a mixture of experts. Both export to GGUF (`hnx0xv4`), run on Strife (a brewed folder as it is) and on the llama.cpp fork. 0.73.3.dev1 lets V4's sliding-window layers train on FlashLegacy. See [HyperNix0xV4](HyperNix0xV4.md).

**What is left before V4 leaves experimental:** a stable checkpoint format, trained reference checkpoints with evaluation against V3 and V2, and measured training and decoding cost on the supported GPUs, Pascal included.

## HyperNix0xV4.1 and V4.1-MoE (Experimental, 0.73.3.dev1)

V4.1 is V4 with both attention types (sliding-window and **Tidepool**, in turn), **Keel** memory slots on the Tidepool layers, a looped core (prelude, core run `n_loops` times with shared weights, coda) and V3-3's **TurboQuant** KV cache. It is built with `-E v4.1` / `-E v4.1-moe`, exports to GGUF as `hnx0xv4-1`, runs on Strife through PyTorch, as the V3 family now does too, and runs in the llama.cpp fork (exact, recomputing the history like the V3 graph). See [HyperNix0xV4.1](HyperNix0xV4.1.md).

**What is left before V4.1 leaves experimental:** the same as V4, plus a native Strife graph and a fork graph that keeps its state rather than recomputing the history.

## hyperNix0xv4ximage: images into V4.x (Experimental, 0.73.3.dev5)

`hnx image4` puts a released vision encoder (Qwen3.8's, Qwen4's or LFM3's) and a trained adapter in front of a HyperNix0xV4 or V4.1 model. `hnx image4 get-encoder` downloads only the encoder's tensors from the model's Hugging Face repo. See [HNX0xV4xImage](HNX0xV4xImage.md).

**What is left before it leaves experimental:** each tower's features checked against transformers' on real images, a trained reference adapter, and GGUF export with a Strife and llama.cpp path.

## 0.74.0 — HyperNix splits into seven repositories (Planned)

HyperNix-pip has grown to hold the Python package, the terminal interfaces, the iOS and macOS apps, the Lab, the llama.cpp fork and the T1 API. 0.74.0 splits it into seven repositories, each with its own CI and releases:

| Repository | What it holds |
| --- | --- |
| `hypernix-core` | The shared core the other repositories build on. |
| `hypernix-pip` | The Python package only. |
| `hypernix-interfaces` | The terminal interfaces: the TUIs, tvtop, tvtop-pro, tvtop-max and the rest. |
| `hypernix-apps` | The apps: HyperLink for iOS and macOS, HyperNix Lab, and the others. |
| `hypernix-extras` | The llama.cpp fork, kernels for modding, and miscellaneous features. |
| `hypernix-t1api` | The T1 API server and its SDK. |
| `hypernix-full` | Embeds the other six, so a normal HyperNix install also installs the sub-repositories. |

Requirements for the split:

- **One install still gets everything.** Installing HyperNix the usual way installs `hypernix-full`, which brings in the other six. Existing commands, imports and the T1 contract keep working; anything that does not goes in [BROKEN.md](https://github.com/trail-b1az3r/HyperNix-pip/blob/main/BROKEN.md) with its migration.
- **History is kept.** Each repository keeps the Git history of the files it takes, and the old paths in HyperNix-pip point to their new homes.
- **Each repository builds and tests on its own.** Split the CI and the test suite along the same lines, with a cross-repository job in `hypernix-full` that installs all seven together.
- **Versions stay in step.** The seven release together under one version number until a later release says otherwise, and `hypernix-full` pins the versions it embeds.
- **Docs follow the code.** The wiki, the Pages site and the changelog say which repository each feature lives in, and links from older releases keep resolving.

## 0.74.1 — HyperLink telemetry, theme restoration, and remaining UX gaps (Planned)

Reuse the existing local llama.cpp runner and two-layer context/usage indicator; do not rebuild completed functionality. Restore the historical Origins theme, finish CPU/RAM telemetry alongside existing GPU detection, and add honest power/energy reporting with measured-versus-estimated labels. Extend the chat indicator only where needed for the intended three-ring presentation, preserve API compatibility, and compact context at 96% only when the model's real context limit is known. Add a runnable tiny Brewer example using current optimizer and Neo Oven APIs, without depending on the removed synchronous module. Test missing telemetry, usage entitlements, model switching, long prompts, and fallback behavior.

## 0.74.2 — experiment ledger and reproducible workbench (Planned)

Make training, evaluation, inference benchmarking, and quantization runs reproducible and recoverable. Add versioned experiment manifests and records, a CLI workflow, safe checkpoint lifecycle/recovery, comparable metrics, and artifact/storage safeguards. Integrate monitoring without coupling experiment records to a single UI. Validate privacy, cleanup, interrupted-run recovery, deterministic metadata, and honest before/after comparisons.

## 0.74.3 — HyperNix Studio, local runtime, and agent tools (Planned)

Deliver a cohesive Studio that discovers and runs local models without a T1 key, integrates Strife and Optimizer Framework V2 rather than duplicating them, and supports hosted providers through a shared runtime interface. Add observable tool calling, safe parallel execution, model capability detection, agent profiles/tool packs, environment snapshots, project diagnostics, reviewable patch/apply, test-and-fix loops, and Bash/Fish/PowerShell shell support. Enforce user approval, workspace isolation, filesystem/process/network limits, streaming, cancellation, bounded context/cache management, and recoverable errors. Integrate training dashboards and optimizer controls; provide configuration, CLI, accessible UI, backward compatibility, tests, performance evidence, and complete documentation. Do not ship mocks or claim unsupported capabilities.

## 0.80.0 — T1 API v1.2 security and protocol hardening (Planned)

Generate T1 API v1.2 as a security-first protocol generation. Audit authentication, authorization, key lifecycle, request/session signing and replay protection, rate limits, quotas/billing, CORS, Tailscale identity, uploads, model access, MCP/tools, storage, transport, installers, and update paths. Enforce least privilege and deny-by-default server-side checks; harden secret generation/storage/redaction, scoped and expiring credentials, request validation, path/archive handling, SSRF and command-injection boundaries, upload limits, and audit logging. Version the API contract explicitly and align the server, SDK, HyperLink, waiter, installer, and OpenAPI schemas. Preserve safe v1.1 compatibility through a documented migration window, with version negotiation, clear errors, tests, and rollback guidance. Require a reviewed threat model, adversarial security tests, vulnerability-reporting policy, and reproducible release evidence. Do not treat a clean static scan as proof of security.

## 0.81.0 — unified in-house runtime and selectable PyTorch builds (Planned)

Consolidate the runtime into the single `hypernix` Python package; do not split the design into separately installed `hypernix-torch`, `hypernix-poor`, `hypernix-hardware`, or `hypernix-cuda` packages. Build the custom HyperNix Torch interface on PyTorch **2.14.1**, or **2.15** only if a reproducible source build and compatibility suite pass. The custom build should target tested CUDA **6.x through 12.4** combinations; unsupported combinations must be reported honestly. Also provide a separately installable option for the newest compatible upstream PyTorch build for modern targets, including the requested `9.8+` target; resolve that target from real upstream compatibility data rather than guessing. Keep hardware, runtime, CUDA, CPU, logging, terminal, Unicode and compatibility modules internal to the single package. Add automatic backend/runtime selection, explicit compatibility handling, native build and packaging support, and a versioned migration path. Validate the supported CPU/GPU combinations and package once-install behavior with real CI, build, install, runtime and performance tests; do not promise universal CUDA or hardware compatibility by catalog entry alone.

## 0.81.1 — HyperLink Android, navigation, providers, and HyperNixUP (Planned)

Deliver the complete HyperLink and developer-experience scope in `.prompts/.v1/main.md`, with implementation and release evidence rather than placeholder screens or documentation-only claims.

- **HyperNixUP:** define a versioned Markdown extension with a formal grammar, precedence, escaping, nesting, parser errors, examples, and safe fallback rendering. Use one parser/renderer across supported HyperLink views and system-prompt workflows; test malformed input, accessibility, reveal/redaction behavior, and security boundaries.
- **HyperLink Android and navigation:** build the native Android client; improve swipe/gesture navigation, accessible alternatives, Code tab workflows, model browsing and Hugging Face search, and provider/API setup. Fix effort-level mapping across prompts and providers so displayed settings match the provider request actually sent.
- **Providers and local/cloud workflows:** add the specified Anthropic, Gemini, GPT, and Qwen adapters with mocked contract/streaming tests, secret redaction, timeouts, retries, cancellation, and capability checks. Keep local inference independent of a T1 key.
- **Authorization and T1:** enforce administrator, delegated-admin, approved-device, and ordinary-user permissions server-side. Tailscale is an additional validated trust signal, never a substitute for authentication or role checks. Reproduce and fix the T1 API version auto-update failure with a regression test and a safe, user-approved update path.
- **Repository wiki redesign:** preserve useful existing pages, historical notes, and inbound links while adding consistent navigation, landing/index pages, cross-links, version labels, and robust link validation. Correct stale commands, broken links, duplicated guidance, and contradictions with source behavior. The new [Examples module encyclopedia](Examples.md) must have a linked table of contents and explain every Python module in the source tree—not only the names in `MODULE_CATEGORIES`—with its path, role, public/internal status, and links to detailed references. Keep its inventory synchronized with the actual source tree; never infer behavior from a filename or mark planned code as implemented.
- **Runnable examples and cookbook:** add organized, tested examples for text generation/streaming, provider configuration, T1 SDK/key scopes, HyperLink pairing, model discovery/download, CPU-only training, datasets, checkpoints, evaluation, quantization, benchmarking, image/file inputs, cancellation/retry/timeouts, approved tool workflows, HyperNixUP, permissions, Tailscale deployment, diagnostics, and recovery. Each example needs prerequisites, expected output, cleanup, safe defaults, and a mocked/tiny-fixture path that does not require paid APIs, secrets, or a GPU.
- **In-app Docs:** build a separate PyTorch-style Docs section—not the wiki menu—with search, category navigation, breadcrumbs, page TOCs, version labels, code snippets, tutorials, API/CLI references, offline behavior where practical, and accessible reading layouts. Do not load arbitrary remote HTML into privileged views.
- **Release integration:** keep docs, examples, generated data, package metadata, and release notes aligned with verified implementation. Test navigation/deep links, offline behavior, link checks, role boundaries, parser behavior, provider contracts, Android builds, and all existing workflows.

## 0.82.0 — major performance and GPU-efficiency release (Planned)

This is a measurement-led implementation release. Profiling reports and benchmark scripts are deliverables, but they do not count as performance improvements by themselves.

- **Baselines and profiling:** establish repeatable cold/warm baselines for package and CLI startup/imports, model loading, prompt prefill, token decode, training steps, optimizer-only steps, data preprocessing, conversion, quantization, and local serving. Profile real hot paths and preserve raw machine-readable results plus readable reports.
- **CPU/runtime:** reduce avoidable imports, Python overhead, repeated discovery/parsing, serialization and copies; improve bounded data loading, preprocessing, memory use, and thread behavior without oversubscribing CPU/BLAS/PyTorch workers or silently changing OS settings.
- **GPU:** target measured synchronization, allocation, transfer, launch, batching, placement, and kernel bottlenecks. Add fused/foreach operations, non-blocking transfers, reusable buffers, compile/graph paths, attention/KV-cache improvements, and backend-specific kernels only where supported and benchmarked. Keep portable fallbacks and Pascal-safe behavior where the installed stack allows it.
- **Adaptive resource planning:** provide a single planner that accounts for weights, KV cache, activations, optimizer state, runtime overhead, free memory, context, batch shape, and backend capability. Show estimates before expensive work, compare them with measured peaks, expose safe overrides, and make OOM recovery actionable without silently truncating context or changing precision/objectives.
- **Training and optimizers:** benchmark AdamW and each supported Pressure Cooker generation (V5/V5+, V5S, V6/V6V, V7 family) in isolation and end-to-end. Preserve update semantics, checkpoint formats, numerical behavior, gradient/scaler handling, reproducibility, and convergence; optimizer-only speed is not sufficient if full training regresses.
- **Quantization and inference:** reduce intermediate allocations and conversion buffers; improve streaming/memory-mapped paths and supported quantization kernels. Measure load time, time-to-first-token, prefill/decode throughput, concurrency, KV-cache memory, and placement. Validate quality/logit/loss behavior against trusted baselines and never reuse compiled/cache artifacts across incompatible model, ABI, quant, or device combinations.
- **Safe dispatch:** select paths using runtime feature detection (device, driver/runtime, backend, memory, kernel availability), report the selected path and fallback reason, and keep tuning/compilation caches bounded and correctly invalidated.
- **Release gates:** target at least **10% median improvement in two or more representative end-to-end workloads**, or at least **10% lower peak RAM/VRAM without more than 3% throughput regression** for a representative workload. If the target is not met safely, publish profiler evidence and the limitation instead of inventing a result.
- **Evidence and documentation:** record commit/version, model revision/hash, quantization, input/output/context settings, backend/driver, device, peak RAM/VRAM, latency distributions, throughput, warmups/repeats, and measured-vs-estimated telemetry. Include uncertainty/spread, correctness checks, regression tests, CPU fallback, hardware skips with reasons, raw artifacts, and a final report listing each change and its measured effect.

## 0.106.x — the T2 API (Planned)

The T2 API itself does not release until 0.106.x (`T2_API_RELEASE_VERSION = "0.106.0"` in `hypernix.security.t2keys`). At that point it supports T2 and T2S keys only, plus T2C once its key derivation is resolved. Until then, the existing T1 API recognizes and validates T2 keys; the standalone T2 API is not exposed.

---

See [Changelog](Changelog.md) for shipped history.
