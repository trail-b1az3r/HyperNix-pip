### non web and non python package and non hyperlink changelog here (mainly for security issues and breaking changes)
### empty as of public release of 0.72.7.post1

## 0.73.4.dev3

<details>
<summary>0.73.4.dev3 — pre-release: breaking changes and security</summary>

- **Breaking:** none.
- **Security:** operator-forced limits apply to servers, and to T2 keys and paired phones on HyperLink.

</details>

## 0.73.3.post1

<details>
<summary>0.73.3.post1 — patch 1: breaking changes and security</summary>

- **Breaking:** the 3 of 0.73.4.dev2, in [BROKEN.md](BROKEN.md#0734dev2).
- **Security:** the six fixes of 0.73.4.dev2, the bootstrap-key fix of 0.73.4.dev1 and the forced-limit fix of 0.73.4.dev3, for 0.73.3.

</details>

## 0.73.4.dev2

<details>
<summary>0.73.4.dev2 — pre-release: breaking changes and security</summary>

- **Breaking:** 3, in [BROKEN.md](BROKEN.md#0734dev2): `/auth/t1/rotate` needs the key itself; `/jobs/{id}` and `/events` need a credential; git in a `/code` sandbox refuses unusual repository settings.
- **Security:** six fixes in the T1 API. A scoped token or T2S key could be rotated into the full key, admin included; undoing a promotion left the old key an admin; jobs and events were readable, and jobs cancellable, without a key; rotating a key dropped its model list, limits and used-up quota; operator-forced per-key limits were never enforced; git in a `/code` sandbox ran programs named by the sandbox's own `.git/config`.
- **T1 v1.2.26.12.0.2:** same generation, so every 1.2 client still connects.
- **Dependencies:** none changed.

</details>

## 0.73.3

<details>
<summary>0.73.3 — release: breaking changes and security</summary>

- **Breaking:** none. Everything from 0.73.3.dev1 applies (FlashLegacy kernel ABI 2, T1 v1.2.26.12.0.1, the Tailscale ATS exception and the widget provisioning profile for signed HyperLink builds).
- **Security:** the Lab TUI's `lru` goes from 0.12.5 to 0.18.5 (Dependabot alert); lm-eval's and llama-cpp-python's pickle caches stay off.
- **New:** `hnx image4 get-encoder` downloads only an encoder's tensors from Hugging Face; set `HF_TOKEN` for gated repos.

</details>

## 0.73.3.dev1

<details>
<summary>0.73.3.dev1 — pre-release: breaking changes and security</summary>

- **Breaking:** none. FlashLegacy's kernel ABI is 2 (the parameter blocks carry a window); a build made by an older hypernix is not used, and `hnx flash build` (or first use) builds again.
- **Behaviour change:** revoked and rotated key records in the Keymaster archive are deleted after 14 days, so they can no longer be un-revoked after that (`HNX_KEY_ARCHIVE_DAYS=0` keeps them). The T1 server re-reads its model registry file when it changes, and the runner writes models it loads into that file.
- **Security:** none.
- **T1 v1.2.26.12.0.1:** adds `/maintenance/ping`, `/maintenance/reboot-timer`, `/maintenance/update-timer`, `/util/get-connections` and `/util/debug/log`. Scheduling or cancelling a timer needs an admin token and `?confirm=true`. Same generation, so every 1.2 client still connects.
- **HyperLink for iOS:** plain-HTTP Tailscale IPs (100.64.0.0/10, fd7a:115c:a1e0::/48) are allowed through App Transport Security, so a server reached by its Tailscale IP no longer times out. A signed build now needs a second provisioning profile, for the Live Activity widget (`com.hypernix.hyperlink.widgets`).

</details>

## 0.73.2

<details>
<summary>0.73.2 — release: breaking changes and security</summary>

- **Breaking:** none. The llama.cpp pin is `b13132` for desktop and iOS; V3-3 and V4 GGUFs need a fork built from this version's `native/ggml-hnx`.
- **Security:** no changes beyond 0.73.2.dev1's.
- **Not included:** the HyperLink DMGs for the Mac, still paused.

</details>

## 0.73.2.dev1

<details>
<summary>0.73.2.dev1 — pre-release: breaking changes and security</summary>

- **Breaking changes:** none for released versions. HyperNix0xV3-3 is new; V3 and V3-2 are unchanged. V3-3 GGUFs are written as `hnx0xv3-3`, which needs a llama.cpp fork built from this version's `native/ggml-hnx` (it was `hnx0xv3-2` earlier in this dev cycle).
- **Security:** `hnx-wrap export` folders load with `trust_remote_code=True`; their `modeling_hypernix.py` only imports the installed HyperNix package.

</details>

## 0.73.1

<details>
<summary>0.73.1 — release: breaking changes and security</summary>

- **Breaking:** none. `-k`/`-K` on its own now asks for the key; the llama.cpp pin is `b12774` for desktop and iOS.
- **Security:** `hnx-t1 launch-script` keys need never be on a command line; Benchie's fetches go through the `safeurl` guard.
- **Not included:** the HyperLink DMGs for the Mac, paused until 0.73.2.

</details>

## 0.73.1.dev2

<details>
<summary>0.73.1.dev2 — pre-release: breaking changes and security</summary>

- **Breaking changes:** none. `-k`/`-K` with no value now asks for the key instead of being an error.
- **Security:** `hnx-t1 launch-script` takes the key without echo, from standard input or from a file, so it need not appear on a command line or in `ps`; Benchie's fetches go through the `safeurl` guard.

</details>

## 0.73.1.dev1

<details>
<summary>0.73.1.dev1 — pre-release: breaking changes and security</summary>

- **Breaking changes:** none.
- **Security:** FlashLegacy's compiled kernels are written owner-only and refused if others can write them; Benchie takes API keys only from environment variables and never executes model-written code.
- **Not measured:** no GPU was available; FlashLegacy's kernels are verified on a CPU through an emulator and unmeasured on a GTX 1080.

</details>

## 0.73.0

<details>
<summary>0.73.0 — release: breaking changes and security</summary>

- **Breaking:** T1 `/web/v1` answers `410 Gone` (T1 v1.2.26.11.0.0). `hnx chat` never downloads a model unless one is named with `-r HF_ID`.
- **Security:** the six fixes of 0.73.0.dev1 to 0.73.0a1.post1, listed in their entries below. Nothing new since 0.73.0a2.
- **Not included:** the HyperLink DMGs for the Mac, paused until 0.73.2.

</details>

## 0.73.0a2

<details>
<summary>0.73.0a2 — alpha 2: breaking changes and security</summary>

- **Breaking changes:** none. V1 to V6V optimizers are unchanged; V7 and Optimizer Framework V2 are additions.
- **Security:** no security changes in this alpha.
- **FIXED DURING DEVELOPMENT — introduced by this update:** V7 checkpoints did not carry the oscillation reading that gates pressure diffusion, so a resumed run could diffuse differently from an uninterrupted one; caught while writing the resume test, before release.
- **FIXED DURING DEVELOPMENT — introduced by this update:** on a CPU, `state_dtype="auto"` switched V7 to int8 momentum when fp32 would take a quarter of free memory, which at 749M parameters made a step about 2.5 times slower with 9 GiB free; a CPU now needs fp32 to take more than half. The benchmark's band mode also kept each optimizer alive into the next one's run and skipped them as not fitting. Both caught by the benchmark's own runs, before release.
- **Superseded during development:** this entry's first draft said V7S and V7M trained to a lower loss than V5, V5+ and V5S on every workload. With a learning-rate grid wide enough for V5's rates, that holds for held-out loss on five of six workloads and for training loss on three.
- **Not measured:** no CUDA device was available. V7V's compiled and CUDA-graph paths and V6V are implemented and unmeasured.

</details>

## 0.73.0a1.post1

<details>
<summary>0.73.0a1.post1 — In-development bug-fix log</summary>

- **Security:** Strife's kernel library is written `0600` instead of `0700`.
- **FIXED DURING DEVELOPMENT — introduced by this update:** the new `ignore_eos` and `timings` options were added to `Engine.stream` but not passed to the decode loop, which broke every generation; caught by the Strife tests before commit.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). `jinja2>=3.1.4` is now declared (PyTorch already required it).

</details>

## 0.73.0a1

<details>
<summary>0.73.0a1 — alpha 1: breaking changes and security</summary>

- **Breaking:** `hnx chat` no longer downloads a model unless one is named with `-r HF_ID`. `-M PATH` (a folder, or a `.gguf` file) never downloads. With neither, it exits with an explanation instead of fetching `ray0rf1re/hyper-nix.1`.
- **Security:** Strife's native kernel library (`~/.hypernix/strife/kernels/`) is written owner-only and not loaded if others can write it. It is compiled only when `hnx strife kernels build` is run.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). No version changes. GPU offload uses PyTorch when it is installed; it is not a new requirement.

</details>

## 0.73.0.dev2

<details>
<summary>0.73.0.dev2 — pre-alpha 2: security</summary>

- **Security:** Strife chat templates refuse underscore attributes however they are spelled.
- **Security:** the Strife build registry (`~/.hypernix/strife/builds.json`) is written owner-only and refused if others can write it. The T1 API selects builds by registered name only.

</details>

## 0.73.0.dev1

<details>
<summary>0.73.0.dev1 — pre-alpha 1: breaking changes and security</summary>

- **Breaking:** T1 `/web/v1` is removed and answers 410 with its `/web/v2` successor. The T1 API is now generation 1.2 (v1.2.26.11.0.0), and 1.1 clients are told to upgrade.
- **Security:** ATC is the outermost layer of the T1 API. It jails addresses that probe, guess keys or map the API, limits bodies and in-flight requests, and offers `hypernix-atc/1` end-to-end encryption (`/atc/handshake`, `/atc/tunnel`).
- **Security:** a T2 key's stated access level is held to the level it was granted.
- `hnx sandbox` confines a command to one directory: no web, no writes outside it, hidden home folder.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). No version changes; `setup.cfg` no longer repeats the dependency list.

</details>

## 0.72.8.post2

<details>
<summary>0.72.8.post2 — In-development bug-fix log</summary>

- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). Unchanged.

</details>

## 0.72.8.post1

<details>
<summary>0.72.8.post1 — In-development bug-fix log</summary>

- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). Unchanged.

</details>

## 0.72.8

<details>
<summary>0.72.8 — In-development bug-fix log</summary>

- **FIXED DURING DEVELOPMENT — introduced by this update:** `pip install .` in the 3.15 test rewrote the tracked `src/hypernix.egg-info` files; they were restored, not committed.
- **FIXED DURING DEVELOPMENT — introduced by this update:** the torch-pin test matched only an unmarked `"torch>=…,<…"`; it accepts the 3.15 marker now and still checks the floor and ceiling.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). Changed: torch and sentencepiece carry `python_version < '3.15'`.

</details>

## 0.72.8rc1

<details>
<summary>0.72.8rc1 — In-development bug-fix log</summary>

- **FIXED DURING DEVELOPMENT — introduced by this update:** the runner sent the default model (HyperNix.3-mini, now also a known release) down the new release download path, which changed how it is fetched; the existing test caught it.
- **FIXED DURING DEVELOPMENT — introduced by this update:** every learning-rate sweep trial saved a full model; trials keep none.
- **FIXED DURING DEVELOPMENT — introduced by this update:** scriptgen's sidebar badge was squeezed by long section titles, and the log slider drew its value over the entry beside it.
- **FIXED DURING DEVELOPMENT — introduced by this update:** the security page's Pages build wrote docs/public/v1, so the docs-conflict test counted it as a data writer; writers are now the workflows that push.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/), Bun (hyped-pro, tvtop-max). Raised: cryptography (to 50).

</details>

## 0.72.8a5

<details>
<summary>0.72.8a5 — In-development bug-fix log</summary>

- **FIXED DURING DEVELOPMENT — introduced by this update:** `hnx0xv2image_gguf.load_gguf` decoded plain-string metadata (the text family) as JSON and failed on every load; caught by the new tests before release.
- **FIXED DURING DEVELOPMENT — introduced by this update:** the new T1 audit test first used high-entropy fake secrets that gitleaks would have reported; they are runs of one letter.
- Dependencies reviewed across the repository: Python (pyproject.toml, setup.cfg), npm (docs/, src/hypernix/), Bun (hyped-pro, tvtop-max). Raised: Pillow, cryptography, python-multipart, transformers, pillow-heif, pydantic, python-dotenv, tqdm, pytest.

</details>

