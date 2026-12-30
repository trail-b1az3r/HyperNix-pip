# HyperNix T1 API

A controlled HTTP gateway into HyperNix-pip. Built as `hypernix.t1api`,
mountable into any Python server. The client requests an operation; the
server decides what exists, what's available, and how much is left — see
[Design principle](#design-principle).

**Status: T1 v1.2.26.12.0.2** (long form `1.2.2026.12.0.2`) in
`0.73.4.dev3` (pre-alpha 1): the 1.2 generation. It is new because
`/web/v1` was removed (it answers `410` with its `/web/v2` successor),
and it adds [ATC](#atc-api-traffic-control), with end-to-end encryption.
Before it came the 1.1 generation, which began with T1 v1.1.26.9.0.0 in
`0.72.5.post15`, plus [web search v2](#web-search-v2),
[signed prompts](#signed-prompts-and-the-ping),
[chats owned by an account or a key](#ownership),
[the Anthropic Messages API](#the-anthropic-messages-api) for Claude Code,
[remote MCP servers](#remote-mcp-servers-hugging-faces-and-others),
[Net](#net), [the public-server counter](#the-public-server-counter), and
[dataset parts and code sessions in HyperLink](#datasets-code-sessions-and-markdown-0728a3), and in
0.72.8 itself [the runner's CPU offloading, HyperNix releases by name, and
models registered as they load](#the-runner-in-0728). The betas ended at
v1.0.26.8.0.1. This page is the living contract for what's actually
implemented vs. planned; cross-reference against the
[Roadmap](#roadmap) before assuming an endpoint exists.

The T1 API no longer tracks the `hypernix` package version. The two ship
together but answer different questions — "which pip release is this"
versus "which API contract is this" — and a client pinning a contract
could never derive one from `0.71.5rc2`. See
[Versioning](#versioning).

## Contents

- [Quickstart](#quickstart)
- [Versioning](#versioning)
- [Installation](#installation)
- [Architecture](#architecture)
- [Model registry](#model-registry)
- [Authentication](#authentication)
- [v2.1 (T2C) keys and Rotorvault](#v21-t2c-keys-and-rotorvault)
- [Conceal mode and 36-hour retention](#conceal-mode-and-36-hour-retention)
- [Server info](#server-info)
- [Quota & usage](#quota--usage)
- [Model routing & quota cascade](#model-routing--quota-cascade)
- [Keys, plans, and assignment](#keys-plans-and-assignment)
- [Servers](#servers)
- [Modules](#modules)
- [Remote multi-server deployment](#remote-multi-server-deployment)
- [Jobs](#jobs)
- [Events](#events)
- [Billing](#billing)
- [Cost, estimates, and forecasts](#cost-estimates-and-forecasts)
- [Audit log](#audit-log)
- [ATC: API traffic control](#atc-api-traffic-control)
- [Rate limiting](#rate-limiting)
- [Network policy](#network-policy)
- [TLS and mTLS](#tls-and-mtls)
- [PostgreSQL](#postgresql)
- [Production deployment](#production-deployment)
- [The LM Studio bridge](#the-lm-studio-bridge)
- [HyperLink](#hyperlink)
- [Hugging Face link merging](#hugging-face-link-merging)
- [Web accounts](#web-accounts)
- [MCP](#mcp)
- [Net](#net)
- [The public-server counter](#the-public-server-counter)
- [Backup and restore](#backup-and-restore)
- [Governed inference](#governed-inference)
- [The Anthropic Messages API](#the-anthropic-messages-api)
- [Model sync](#model-sync)
- [The SDK](#the-sdk)
- [Endpoint reference](#endpoint-reference)
- [Trusted network mode](#trusted-network-mode)
- [Training](#training)
- [Configuration](#configuration)
- [Security](#security)
- [Roadmap](#roadmap)
- [Design principle](#design-principle)

## Quickstart

```bash
pip install 'hypernix[t1api]'
hnx-t1 setup                  # the installer (b1): asks, writes ~/.hypernix/t1api/.env, starts it
hnx-t1 status                 # the address, the version, and HyperLink on the web
hnx-t1 upgrade -S all         # later: HyperNix in the server's Python, then its .env
# → http://127.0.0.1:8000/docs (Swagger UI)
```

Or by hand, without the service manager:

```bash
cp examples/t1api/.env.example .env   # fill in T1_TOKEN_SECRET at minimum
python3 -m uvicorn hypernix.t1api.app:create_app --factory --reload
```

`hnx-t1 setup` (0.72.8a4) is the interactive installer, and needs no
checkout: it asks about the server, access, models, HyperLink, Claude
Code, MCP and code sandboxes, writes the configuration and starts the
server, and run again it keeps the token secret and the answers. See
[CLI § hypernix-t1](CLI.md#hypernix-t1). `hypernix-t1 create` still hands
off to `install-t1.sh` from a checkout, which installs into a private
venv, and the server runs from there. Upgrade that one with
`hypernix-t1 upgrade`: a `pip install -U` in your own shell upgrades a
different environment, and `hypernix-t1 version` shows which Python the
server really runs as.

Mint yourself a T1 key with the existing `gkey` CLI (T1 keys are
`hypernix.keymaster` keys — the T1 API doesn't create its own key format):

```bash
gkey create --type admin --scopes admin,read,write
```

Then drive the server with `waiter` (see
[wiki/Waiter-TUI.md](Waiter-TUI.md)):

```bash
waiter serv -A -I http://127.0.0.1:8000 -K <the T1 key from gkey create> -E
waiter models
```

## Versioning

The T1 API has its own version, in six parts:

```
1   .   1    .   2026  .  9    .   0     .  0
│       │        │        │        │        │
│       │        │        │        │        └── bug fix + assorted minor features
│       │        │        │        └─────────── new feature
│       │        │        └──────────────────── month of the release
│       │        └───────────────────────────── year of the release
│       └────────────────────────────────────── major update
└────────────────────────────────────────────── T1 API generation
```

Two spellings of the same version:

| | | |
|---|---|---|
| **short** | `1.1.26.9.0.0` | two-digit year. The wire form — what `__t1api_version__`, `GET /status`, `waiter --version` and every response carry, because it is the form people type. |
| **long** | `1.1.2026.9.0.0` | four-digit year. The changelog form. |

Both parse, with or without a `v` / `t1 v` prefix, and they compare
equal:

```python
from hypernix.t1api.version import T1Version, T1_VERSION

T1Version.parse("t1 v1.1.2026.9.0.0") == T1Version.parse("1.1.26.9.0.0")   # True
T1Version.parse("1.1.26.9.0.0") < "1.1.26.10.0.0"                           # True
T1_VERSION.generation                                                        # "1.1"
T1_VERSION.release                                                           # "2026-09"
```

A three-digit year (`1.0.202.8.0.1`) raises rather than being guessed at:
a typo that parses is worse than one that does not.

**What a client should pin.** `generation` (`api.major`) is the
compatibility boundary. Within a generation the API only adds; across one
it may remove. `T1Version.compatible_with()` is that check.

`GET /status` reports all of it:

```json
{
  "t1_api_version": "1.1.26.9.0.0",
  "t1_api_version_long": "1.1.2026.9.0.0",
  "beta": "t1-1.0",
  "t1_version": {"generation": "1.1", "release": "2026-09", "year": 2026, "month": 9, "...": "..."}
}
```

The `beta` field keeps its name, and its value: it used to say `beta4`,
has said `t1-1.0` since the betas ended, and still does on the 1.1
generation. Beta 3 clients read it, and changing it is a breaking change
for a cosmetic win. Read `t1_version.generation` for the generation.

**Package version.** The pip package (`hypernix`) versions
independently: `0.72.3` shipped T1 v1.0.26.8.1.1, and `0.72.5.post15`
through `0.72.6.post3` ship T1 v1.1.26.9.0.0. The 0.72.6 releases added
endpoints within the 1.1 generation (only additions, so the contract did
not change), HyperLink on the web, and `hypernix-t1 upgrade`. `GET /status` reports both, as
`t1_api_version` and `hypernix_version`.

## Installation

### The installer

`install-t1.sh` is the guided path: it installs the package, asks what
kind of deployment this is, and writes a configuration that matches the
answers.

```bash
./install-t1.sh                     # interactive
curl -fsSL <raw-url>/install-t1.sh | bash
./install-t1.sh --dry-run           # show what it would do, write nothing
./install-t1.sh --non-interactive   # defaults, no prompts (CI, images)
```

It asks about identity and bind address, deployment kind, which key
families may connect, the T2 admin password, the connection allowlist,
rate limits, cost accounting, the model source, HyperLink, and the
`waiter` manager TUI — then writes `.env` (mode 0600), a start script,
optionally a systemd unit and a model-registry template, mints an admin
key, and seeds the allowlist.

Three properties worth knowing:

- **It is re-runnable.** An existing `.env` is backed up with a timestamp
  rather than overwritten.
- **Secrets never reach your shell history or a world-readable file.**
  The T2 admin password is read with terminal echo off, and generated
  files are created at their final mode *before* any content is written.
- **It verifies rather than assumes.** The allowlist is read back from
  the database after seeding, because being told the whitelist is
  configured when it is not means locking yourself out of your own
  server.

`--config-dir` puts everything, including the key store, under one
directory, so two T1 servers on one machine do not share credentials.

Requires bash 3.2+ (the stock macOS shell), Python 3.11–3.15, and pip.
On Python 3.15 torch is not a pip dependency of the package (0.72.8): a
new Python gets PyTorch wheels months after it ships, and pip used to
refuse the whole install. The installer runs
`python -m hypernix.system.torch_shim` after the package, which installs
stable PyTorch when it has a wheel for that Python and the nightly build
until it does; `hnx doctor --fix` and the first `hnx` command that finds
torch missing do the same.
On native Windows shells (Git Bash, MSYS2, Cygwin) `start`,
`start-foreground` and `restart` refuse and say what to do instead: run
`hypernix-t1` inside WSL, or start the server directly with
`python -m uvicorn hypernix.t1api.app:create_app --factory`. Starting
and tracking a server needs POSIX process control those shells only
emulate. Everything else (`status`, `stop`, `create`, `key`, `runner`,
`chat`, `index`, `sync`, …) works there.

### By hand

`hypernix.t1api`'s **core** (registry, storage, usage, auth, config,
errors) is pure Python + stdlib and imports fine with a base `hypernix`
install — same as `hypernix.keymaster` / `hypernix.gatekeeper`, which it
wraps rather than duplicates. The **HTTP layer**
(`hypernix.t1api.create_app`, the routers, Pydantic schemas) needs the
optional extra:

```bash
pip install 'hypernix[t1api]'   # fastapi, uvicorn, pydantic, python-dotenv
```

Importing `hypernix.t1api.create_app` without the extra raises a clear
`ImportError` telling you to install it, instead of failing deep inside
FastAPI's own import chain.

### Local / Tailscale deployment

No separate deployment mode needed — a Tailscale or LAN deployment is the
same `create_app()` + `uvicorn` command as anything else. Two things
change:

1. **Bind to the Tailscale/LAN interface**, not just loopback:
   ```bash
   uvicorn hypernix.t1api.app:create_app --factory --host 0.0.0.0 --port 8000
   ```
2. **Pass `allow_private_address=True`** wherever you register something
   at a private address — `POST /servers/register`'s
   `allow_private_address` field, or `ServerRegistry.register(...,
   allow_private_address=True)` directly. Without it, `t1api.security`'s
   SSRF guard rejects RFC1918/loopback/Tailscale (`100.64.0.0/10`)
   addresses by default (see [Security](#security)) — that's the correct
   default for "register a remote server" in general, and the explicit
   opt-in is what makes a local deployment's private addresses expected
   rather than suspicious.

`waiter serv -L` (`--local-only`) records this intent client-side in the
saved config (see [Waiter-TUI.md](Waiter-TUI.md)) but doesn't itself
change server-side behavior — the two flags above are what actually
matter on the server.

### Behind a Cloudflare tunnel

A named [Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/) puts T1 on a public hostname with no open port. Point the tunnel's public hostname at a reverse proxy on the same machine (caddy, nginx), not at T1's port directly, and **don't** list `127.0.0.1` in `T1_TRUSTED_PROXIES`:

- Everything the tunnel brings arrives from `127.0.0.1` with an `X-Forwarded-For` header. With no trusted proxy configured, [nettrust](#authentication) calls such a request *public*, so keyless trusted-network mode never applies to it and every call needs a key, even with `T1_TRUSTED_NETWORK=1`.
- Listing `127.0.0.1` as a trusted proxy would make T1 believe the header's last hop, which a local proxy sets to `127.0.0.1` itself, and the whole internet would be keyless.
- A bootstrap key is refused through the tunnel as well (0.73.4).
- Per-client rate limiting sees one client (the proxy). Turn on Cloudflare's own rate limiting for the hostname if you need it per visitor.

A caddy site that exposes only the API and the pages people need:

```caddyfile
:8089 {
	bind 127.0.0.1
	@open path /authme /authme/* /ai/v1/* /auth/token /auth/t1/validate /health /health/*
	handle @open {
		reverse_proxy 127.0.0.1:8001
	}
	handle {
		respond "Not found" 404
	}
}
```

Then add the hostname to the tunnel with the service `http://127.0.0.1:8089`.

## Architecture

```
hypernix/t1api/
  errors.py     stable T1ErrorCode enum + T1APIError             (stdlib only)
  registry.py   ModelRegistry / ModelEntry — the model registry  (stdlib only)
  db.py         SQLiteBackend / PostgresBackend + translation    (stdlib only*)
  storage.py    UsageStore — usage events, history, aggregates   (stdlib only*)
  usage.py      UsageMeter — per-key/model usage + exhaustion    (stdlib only)
  cost.py       CostCalculator — pricing, estimates, forecasts   (stdlib only)
  auth.py       T1AuthService — wraps Keymaster + Gatekeeper     (stdlib only)
  keys.py       KeyDirectory — plans, assignment, model narrowing(stdlib only)
  routing.py    RoutingEngine — plan cascades, quota fallback    (stdlib only)
  servers.py    ServerRegistry — registration + trust levels     (stdlib only)
  modules.py    ModuleRegistry — blobs, checksums, versioning    (stdlib only)
  transport.py  ModuleTransport — signed push, guarded fetch     (stdlib only)
  deploy.py     DeploymentCoordinator — the job handlers         (stdlib only)
  jobs.py       JobQueue — queued/running/succeeded/failed/...   (stdlib only)
  events.py     EventBus — in-process pub/sub                    (stdlib only)
  billing.py    BillingLedger — balances, payment tokens         (stdlib only)
  audit.py      AuditLog — durable, queryable, secret-scrubbed   (stdlib only)
  ratelimit.py  RateLimiter — token bucket + sliding window      (stdlib only)
  netpolicy.py  NetworkPolicy — IP allow/block, forced limits    (stdlib only)
  mtls.py       TLSSettings / ClientCertVerifier                 (stdlib only)
  security.py   SSRF + path-traversal guards                     (stdlib only)
  config.py     T1APIConfig — env vars + production validation   (stdlib only)
  schemas.py    Pydantic request/response models                  (needs [t1api])
  deps.py       FastAPI Depends() wiring                           (needs [t1api])
  app.py        create_app() factory + middleware stack            (needs [t1api])
  routers/      health auth models usage config servers modules
                jobs events billing keys audit security           (needs [t1api])

hypernix/t1sdk/    the client SDK          (stdlib only, no server extra needed)
hypernix/waiter/   the waiter TUI/CLI      (stdlib only, sits on the SDK)
```

\* `db.py` and `storage.py` import psycopg lazily, and only when
`T1_DATABASE_URL` is actually set.

The core/HTTP split is deliberate: routing, quota math, and registry
enforcement are testable (and reusable, e.g. from `waiter` or a future
non-HTTP embedding) without pulling in FastAPI. `tests/t1api/test_t1api_core.py`
and `tests/security/test_t1api_auth.py` exercise the core directly and need no
extra beyond base `hypernix`; only `tests/t1api/test_t1api_http.py` needs
`pip install hypernix[t1api-test]` (fastapi/pydantic/uvicorn *and* httpx,
which Starlette's `TestClient` requires and which plain `[t1api]` doesn't
pull in).

### Mounting into an existing server

```python
from hypernix.t1api import create_app

# Standalone
app = create_app()

# Mounted under a prefix inside an existing FastAPI app
existing_app.mount("/t1", create_app(mount_prefix="/t1"))

# Or merge routes directly into an existing app's own router
t1 = create_app()
for route in t1.routes:
    existing_app.router.routes.append(route)
```

Every dependency (`Keymaster`, `Gatekeeper`, `ModelRegistry`,
`UsageStore`) is injectable into `create_app(...)` — useful for tests, or
for sharing one `Keymaster` instance between the T1 API and another
service in the same process.

## Model registry

**Hard requirement: the T1 API only exposes models explicitly registered
in the model registry.** Nothing discovers models from HyperNix-pip's
checkpoint cache, HuggingFace Hub, or a client-supplied path. An
unregistered `model_id` always fails the same way:

```json
{"error": {"code": "MODEL_NOT_SUPPORTED", "message": "...", "details": {"model_id": "..."}}, "request_id": "..."}
```

### Example registry data

`hypernix/t1api/data/model_registry.example.json` ships the nine models
from the original T1 API spec (HyperNix 1, Ryiver 1, nanoNix, ...). The
spec is explicit that these are placeholders, so every seed entry loads
with `status: "example"` / `is_example_entry: true` and **is invisible**
to `GET /models`, `require()`, etc. unless:

- `T1_ENABLE_EXAMPLE_MODELS=1` is set, or
- the registry is constructed with `ModelRegistry.load(include_examples=True)`.

This is what makes the "only registered models" rule mean something in
practice — until you swap in real entries, the registry is empty from the
API's point of view, not silently populated with spec placeholders.

### Adding real models

Data change, not a code change. Either:

1. Write a JSON file in the same shape as `model_registry.example.json`
   and point `T1_MODEL_REGISTRY_PATH` (or `ModelRegistry.load(path=...)`)
   at it, or
2. Call `registry.register(entry)` from an admin-only code path (the
   registry itself doesn't check scopes — the caller must).

Required fields, per the spec: `model_id` (a stable slug — **never** a
parameter-count string, e.g. `nanonix-mini-lite` not `85b-25.25b`),
`display_name`, `version`, `total_parameters`, `active_parameters`,
`architecture`, `supported_tasks`, `availability`, `minimum_plan`,
`free_tier_available`, `api_available`, `local_available`,
`remote_available`, `context_limit`, `input_token_limit`,
`output_token_limit`, `tool_call_limit`, `pricing`, `routing_priority`,
`fallback_model`, `license`, `status`.

`routing_priority` and `fallback_model` are recorded starting in Beta 1
but not yet *acted on* — the router/cascade engine that walks the
fallback chain is Beta 2 (see [Roadmap](#roadmap)).

## OpenAI API (`/ai/v1`)

New in 0.73.4. Any OpenAI client works against a T1 server: set its base URL to `https://<server>/ai/v1` and its API key to a T1 key (or a scoped token from `POST /auth/token`).

| Route | What it does |
| --- | --- |
| `GET /ai/v1/models`, `GET /ai/v1/models/{id}` | The models this key may name (a key assigned a model list sees only those) |
| `POST /ai/v1/chat/completions` | Chat. `"stream": true` streams server-sent events ending in `data: [DONE]`; `stream_options.include_usage` adds a usage chunk |
| `POST /ai/v1/completions` | Legacy text completion; the prompt is sent as one user turn. One prompt per request: token ids and several prompts are a `400` |
| `POST /ai/v1/embeddings` | Embeddings from a registry model |

The model is chosen as for [`/v1/messages`](#authentication): a registry model under the key's plan, assignment and quota, or else the model the built-in runner has loaded. `default`, `hypernix`, `local`, an empty name and the `gpt-*`/`o1`-style names clients send by default all mean the runner's model (or `T1_CLAUDE_CODE_MODEL` when set), unless a model of exactly that name, such as `gpt-oss-20b`, is registered or loaded. The reply's `model` is the model that ran. `temperature`, `top_p`, `max_tokens` (or `max_completion_tokens`), `stop`, `tools`, `tool_choice`, `seed`, `response_format` and the usual sampling options are passed to the backend. Usage is metered with `feature=openai`. Errors use OpenAI's `{"error": {"message", "type", "param", "code"}}` envelope.

```python
from openai import OpenAI
client = OpenAI(base_url="https://t1.example/ai/v1", api_key=T1_KEY)
print(client.chat.completions.create(model="default",
      messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```

`T1_OPENAI_ENABLED=0` turns the routes off (404).

## authme

`GET /authme` is a page for checking a key: paste it, and it shows the key's type, scopes and expiry, the models it can call, the `/ai/v1` base URL with curl and Python examples, and a button that makes a short-lived token. The key is kept in the page only, never stored or put in a URL. `GET /authme/whoami` answers the same as JSON for `Authorization: Bearer <key>` (401 without one, outside keyless trusted-network mode). `T1_AUTHME_ENABLED=0` turns both off.

## Authentication

Two credential types, both accepted on every authenticated route via
`Authorization: Bearer <credential>`:

1. **Raw T1 keys** — `hypernix.keymaster.Keymaster` keys (`T1_...`
   strings), created with `gkey create` or `Keymaster.create()`.
   `POST /auth/t1/validate` checks one without consuming it for anything
   else.
2. **Scoped tokens** — short-lived, obtained by exchanging a raw key via
   `POST /auth/token`. Format: `T1S.<payload_b64>.<sig_b64>`, HMAC-SHA256
   signed with `T1_TOKEN_SECRET`. Deliberately *not* a full JWT — no new
   required dependency for something this small. A token's scopes must be
   a subset of the underlying key's scopes (narrowing only, never
   widening). Rotating `T1_TOKEN_SECRET` invalidates every outstanding
   token immediately — that's the revocation story for a stateless token.

### Which key families this server accepts

T1 v1.0.26.8.1.0 accepts T2 keys alongside T1 ones. Two switches control
which spellings a given deployment will take, and both default to on —
the release's whole point is that existing clients keep working:

| Setting | Default | Effect when `0` |
| --- | --- | --- |
| `T1_ACCEPT_T2_KEYS` | `1` | T2 and T2S keys are refused. For a deployment staying strictly T1 through a migration window. |
| `T1_ACCEPT_T1_KEYS` | `1` | The bare T1 spelling is refused. For a deployment that has finished moving to T2. |

Setting both to `0` is refused at startup rather than served: nothing
could authenticate, and every request would then fail with a message
about the key rather than about the configuration.

`T1_ACCEPT_T1_KEYS=0` narrows the accepted **spelling**, not the key
store. A T2 key authenticates against the T1 key behind it either way, so
turning it off orphans no existing key — it requires the holder to present
the T2 form, and the refusal says exactly that. Wrap an existing key with
`T2KeyGenerator.from_t1(key, access_level=...)`.

One caveat worth stating plainly: **admin authority comes from the key
store** (key type plus scopes), not from the T2 password component. A key
wrapped from an admin T1 key is still an admin. That is what makes
`T1_ACCEPT_T1_KEYS=0` survivable — otherwise turning it on with only a T1
admin key in hand would lock you out with no way to change the setting
back. `install-t1.sh` handles this by handing you the T2 form of the
admin key it minted whenever you choose the T2-only policy.

### Minting keys in each format

`gkey create -v` chooses which spelling a new key is issued in, and
`gkey version` reports what this install can mint:

```bash
gkey create -v v1                       # T1_…            (default)
gkey create -v v2 --level 5             # T2_…-5
gkey create -v v2 --type admin          # T2_<password>_…-9
gkey create -v v2short                  # T2S_…-1         for HyperLink
gkey create -v v2.1 --level 4           # T2C_…-4 and its T2CK_… kit
gkey version                            # package, T1 API, and key formats
```

| `-v` | Prefix | What it is |
| --- | --- | --- |
| `v1` | `T1_` | The long-standing key. Accepted everywhere. |
| `v2` | `T2_` | Access level 1–9, optional admin password, SSPKID. |
| `v2short` | `T2S_` | A 26-character body so it can be typed. Never an admin. |
| `v2.1` | `T2C_` | A v2 key sealed with Rotorvault; the key sent changes daily. See [v2.1 keys](#v21-t2c-keys-and-rotorvault). |

The mechanism is worth stating because it explains the constraints: **a
v2 key is a spelling of a v1 key, not a separate credential.** `gkey`
mints the key into the store in its v1 form and then presents it in the
requested one; the server converts it back on every request. So both
spellings of a key work, `gkey revoke <key-id>` kills both, and the
access level and password ride on the presentation rather than on the
stored record.

Two consequences fall out of that:

- A `v2short` key's body length is fixed at mint time. Presentation
  cannot shorten a body that is already in the store, so `--body-len`
  conflicting with `v2short` is refused rather than quietly ignored.
- `--type admin -v v2` attaches a password component, but the authority
  it grants comes from the key store, not the password. The two are
  checked together: `gkey` refuses to present a non-admin key in the
  admin form, because a key that looks administrative in its prefix and
  is refused by every admin endpoint is worse than one that never
  claimed to be.

Every impossible combination is refused *before* the key is minted. A key
created and then found unpresentable would still be in the store — valid,
usable, and known to nobody, since the operator saw only an error.

### Billing keys (T2P), and refusing them

A **T2P** key is an ordinary T2 key with a billing binding attached, so a
key can be issued to someone who pays for their own usage rather than
drawing on the operator's budget.

Two things are deliberately not in the credential:

- **No card data, anywhere.** A binding holds provider-issued references —
  a customer token and a method token — and the store refuses anything
  shaped like a card number at the boundary. This server is not in the
  cardholder data path.
- **No binding in the key.** Keys get pasted into terminals and config
  files and land in shell history. The key says only *that* it is
  billing-bearing; the server looks the binding up by key ID.

A T2P key is **never an administrator**. Spending money and reconfiguring
a server are separate authorities with no reason to travel together.

#### A server does not have to accept one

Somebody else's payment arrangement is somebody else's business
relationship. `T1_BILLING_KEY_POLICY`:

| Policy | Behaviour |
| --- | --- |
| `allow` (default) | Accept the key and use its binding. Nothing changes for existing servers. |
| `deny` | Refuse with `402 BILLING_KEY_REFUSED`, pointing at `T1_PAYMENT_URL` — for an operator who sells access through their own site. |
| `separate` | Accept the request but never bill the authenticating key. Payment must arrive as a distinct T2P key in `X-Payment-Key`. |

`separate` exists so the credential that identifies a caller and the one
that spends money are different objects with different lifetimes: either
can be rotated without disturbing the other, and a leaked auth key does
not spend anything.

The policy is enforced at **authentication**, not at charge time.
Refusing after the work is done is a refund, not a policy — the operator
has already paid for the inference.

#### Spend caps

A cap is in currency, not tokens, and is checked against the *estimated*
cost before the work runs, in the same cascade that already tracks
per-key cost. Revoking a key releases its binding: a binding that
outlives its key is a standing authorisation to charge someone for a
credential that no longer exists.

### The first key a new server has

A fresh server starts with an empty key store, and every route that could
put something in it is admin-only. That is a closed loop, and it is why
`waiter hyperlink pair` could not be run on a new install: pairing is
admin-only and there was no admin.

So a new server issues itself one credential and prints it, once:

```
  ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
  ┃  First start — here is a key to set this server up with.     ┃
  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

    T2_Nc2npsJZgGXD_kNg7ZHWo2TZgsT9yggwWAyP3kn@[[*^/2-9

    Works only from this machine, and only for 72 more hours.
```

Three limits are what make printing an admin key acceptable:

| Limit | What enforces it |
| --- | --- |
| **Loopback only** | Checked on every request against the address the network policy already resolved. A key that leaks off the box authenticates nowhere — 403 `bootstrap_key_is_local_only`. |
| **Three days** | The key store's own expiry. Nothing extra runs to enforce it. |
| **Once** | Minted only when there is no live bootstrap key, so restarts do not accumulate admin credentials. On day four, an expired one is replaced rather than leaving you locked out. |

It is a T2 admin key because you are going to type it into `waiter`, and
because admin on a T2 key is carried by the password component — so the
credential itself says which one is the powerful one.

```bash
waiter serv -A -I http://127.0.0.1:8000 -K '<the key>' -L
waiter hyperlink pair --label "my iPhone"       # now works on a new server
```

Then mint a real key and let this one expire:

```bash
gkey create --type admin --scopes admin,read,write
```

`T1_BOOTSTRAP_KEY=0` turns it off for a deployment that provisions
credentials some other way.

The banner does not print a port unless the deployment was configured
with one (`T1_HYPERLINK_PUBLIC_URL`): uvicorn owns the bind address, so
anything else would be a guess printed as an instruction.

### Using a T2S key

A T2S key is 26 typeable characters, meant for a phone. Two things about
it surprise people, and both are by design:

**It must be minted on the server.** A T2 key is a spelling of a T1 key,
not a separate credential — it is converted back to its T1 form and
looked up in the key store. A key produced by `T2KeyGenerator.generate()`
belongs to no key store and authenticates as nothing, however well-formed
it is. Mint one with:

```bash
gkey create -v v2short --scopes read,write
```

**It can never be an administrator.** Admin authority rides on the
password component of a T2 prefix, and the T2S format has no room for
one. Widening the underlying key's scopes does not change this. So a T2S
key cannot mint pairing codes (`POST /hyperlink/pair` is admin-only);
pair from the PC with an admin key, and use the T2S key afterwards.

Outside HyperLink a T2S key is further narrowed to read and non-admin
write, whatever the underlying key allows. That narrowing is what makes a
typeable credential acceptable rather than a liability.

Both failures name themselves. An unregistered key gets `AUTH_INVALID_KEY`
with `details.reason = "not_in_key_store"` and the command that mints a
real one; the admin refusal gets `AUTH_ADMIN_REQUIRED` with
`details.reason = "t2s_is_never_admin"` and the route that works.

### Admin rotate / promote

`POST /auth/t1/admin/rotate` is admin-only (`AUTH_ADMIN_REQUIRED`
otherwise) and implements the spec's "convert a normal T1 token into an
admin token only when the authenticated user has the required
permission": the *requester* must already hold an admin-scoped key. It
rotates the target key (never mutates a live key's scopes in place —
consistent with how `Keymaster.rotate()` already treats rotation as
"replace, don't mutate") and, if `promote_to_admin: true`, reissues it as
`KeyType.ADMIN`.

### Access levels and promotion (0.72.9)

A T2 key states its access level (1-9) in its last character, `…-5`.
That is the holder's claim. The grant is the key's record on the server
(its `access_level` tag, written by `gkey create --level N`), and a
presented level is held to it: rewriting `-1` as `-9` authenticates at
level 1. A key with no recorded level keeps the level it states, as
before.

`POST /auth/t1/admin/access-level` (admin only) changes the grant:

```json
{"key": "T2_…-2", "access_level": 7}
```

It answers with `previous_level` and the key spelled at its new level
(`"key": "T2_…-7"`), which is the spelling its holder uses from then on.
A T1 key is given its T2 spelling; a T2C key is refused (its level is
sealed on its device record). It is recorded as a `level_change` and can
be undone. From the command line:

```bash
waiter serv -Pro "T2_…-2" -K "<admin key>" -L 7
```

### Undoing an authentication change

```
POST /t1/auth/undo      reverse the last reversible change
POST /t1/auth/redo      re-apply the one just undone
GET  /t1/auth/history   what is on record, and whether undo/redo is possible
```

(Also reachable as `/auth/t1/undo`, `/auth/t1/redo`, `/auth/t1/history`.)

A rotation is recorded with the previous key material, so undoing it puts
the old key back — **without changing the key ID**, so anything holding a
reference to the key keeps working. Redo re-applies the rotation. A new
operation clears the redo stack: once history diverges, replaying the old
future produces a state nobody asked for.

The history stores key material for rotations, and encrypts it with
Keymaster's own Fernet when the `security` extra is installed. `GET
/t1/auth/history` never returns it — `describe()` withholds the secret
fields.

Two refusals worth knowing:

- **Nothing to undo** (`404`) — no reversible change on record.
- **The key is gone** (`409`) — the history outlives the keys it refers
  to, so a rotation whose key has since been revoked cannot be reversed.
  The entry is left in place rather than silently discarded.

Recording is best-effort: a rotation that succeeds is not failed
afterwards because the history could not be written. The new key is
already in the response, and reporting a failure that did not happen
would lose it.

## v2.1 (T2C) keys and Rotorvault

A **v2.1** key (0.72.6) is a v2 key that is never written down in the
clear. The client keeps a **kit**; what it sends is that day's **key**:

```text
kit   T2CK_<base64 json>            kept by the client, never sent
key   T2C_<device>.<seal>-<level>   sent, and different every UTC day
```

**Getting one.** Either `gkey create -v v2.1` on the server, which prints
today's key and the kit, or let a client seal a key it already holds:
`waiter serv -E` (or `T1Client.seal_key()` in the SDK) fetches the
server's public key, registers a device and keeps only the kit.

**How a key is built.** Two layers, both sealed with **Rotorvault**:

1. *Inner* (stable): the T2 key sealed for the server's RSA public key —
   RSA-OAEP-SHA256 wraps a fresh content key. Only the server can open
   it, and a client can make it without the server's help.
2. *Outer* (daily): the inner sealed again under the device's key for the
   day — HMAC-SHA256 of the device secret and the UTC date.

The server opens a key with the device's secret for today, then
yesterday, then tomorrow (clock skew), then its RSA private key, then
looks the T2 key up exactly like every other spelling. A device is bound
to the key it was registered with, and the visible access level must
match the one sealed inside.

**Rotorvault** seals in six stages: Blowfish (CTR), Twofish (CTR), an
Enigma-style rotor stage — three stepping rotors and a plugboard, wired by
xoshiro256++ — then AES-256-GCM (Rijndael), inversion (every bit flipped,
byte order reversed) and base64url. Every stage has its own key from
HKDF-SHA256 and a fresh salt. Said plainly: **the security is the
AES-256-GCM stage**, which is confidential and authenticated on its own.
Blowfish and Twofish add a little depth; the rotor stage and the
inversion add none. xoshiro256++ only wires the rotors from key material
HKDF already made secret — it never makes a secret. Blowfish and Twofish
are pure Python and checked against their published test vectors.

**What it protects against.** A leaked config file or shell history no
longer holds a key that works forever; a key read off the wire works for
at most three calendar days. It is still a bearer credential inside that
window, and the kit makes keys, so protect it (`waiter serv -e` locks the
config with a password). Revoke a device to end it at once.

| Endpoint | |
| --- | --- |
| `GET /auth/t2c/public-key` | The server's RSA public key and fingerprint. No credential. |
| `POST /auth/t2c/devices` | `{key, wrapped_secret, label, access_level}` — register a device for the key in the body. The secret is RSA-OAEP encrypted for the public key. Not a token, not a T2C key. |
| `GET /auth/t2c/devices` | The caller's devices. |
| `DELETE /auth/t2c/devices/{id}` | Revoke one of the caller's devices (an admin may revoke any). |

A kit sent as a credential is refused with a message saying it is a kit:
it should never leave the client. The server's RSA key and device secrets
are kept in `<keymaster dir>/t2c/`, owner-only, created on first use.
They are not encrypted at rest, because the key to decrypt them would
have to live on the same disk.

## Conceal mode and 36-hour retention

`POST /privacy/conceal` (`waiter serv -c`) conceals the calling key. It
needs access level 3 or more — a T2 or v2.1 key at level 3+, or a T1 key,
which predates levels. While it is on:

- **The key's address is not kept.** Its audit records store a masked
  address (`203.0.113.0/24`, `2001:db8:1::/48`). Security records keep
  the full address, because they are what the operator blocks abuse with.
  Nothing else the server stores or shows carries a client's address.
- **What it makes is kept 36 hours.** A sweep — when conceal is turned
  on, then every ten minutes while the server runs — deletes chat
  messages and the sessions they empty, uploaded files, finished jobs and
  non-security audit records older than 36 hours.
- **What stays:** memories and preferences (the profile), usage counts
  (token numbers only; deleting them would reset the quota), and security
  audit records.

What conceal cannot do: every server sees the address a connection comes
from. Conceal stops this server keeping or showing it; it is not a proxy.
`GET /privacy/conceal` reports the state; `DELETE /privacy/conceal` turns
it off (nothing already deleted comes back).

## Server info

`GET /server/info` (`waiter serv -Y`) is a server's public card, no
credential needed: `name`, `description`, `owner`, `url`, `public`,
`environment`, the hypernix and T1 versions, ids, and `features`
(v2.1 keys, conceal and its minimum level, retention hours, accounts,
HyperLink). Set them with `T1_SERVER_NAME`, `T1_SERVER_DESCRIPTION`,
`T1_SERVER_OWNER` and `T1_SERVER_URL`. Nothing here should be secret.

`POST /auth/t1/validate` also returns `key_family` (`T1`, `T2`, `T2S`,
`T2P`, `T2C`) and `access_level`, which `waiter serv -T` uses.

## Quota & usage

Beta 1 ships **basic per-key/per-model usage tracking**, not the full
routing/cascade engine (Beta 2). What's enforced today:

- Every usage record validates its `model_id` against the registry first
  — you cannot record usage against an unregistered model.
- A model's allowance is **fully exhausted** the moment *either* its input
  token cap *or* its output token cap is reached — independently, not
  averaged. `assert_not_exhausted()` raises `MODEL_QUOTA_EXHAUSTED`;
  `GET /usage/remaining` reports it without raising.
- Accounting is per-key **and** per-model — exhausting one model never
  touches another model's quota, matching the spec's "each model has
  independent accounting."
- The reset window is a fixed rolling period (`T1_USAGE_RESET_PERIOD_SECONDS`,
  default 24h) — a config value, not hard-coded logic.
- An admin can restart one key's window for one model early
  (`POST /models/{model_id}/usage/reset`, or `R` in the `waiter` TUI).
  This records a reset marker; usage history and cost statements are
  untouched.
- An admin can change a model's limits (`PATCH /models/{model_id}/limits`
  with any of `input_token_limit`, `output_token_limit`, `context_limit`,
  `tool_call_limit`, or `L` in the `waiter` TUI). It applies to the next
  request and is written to the registry file; `persisted_to` in the
  response says where, or is null when the file cannot be written.
- The server follows its registry file: an edit to it (a new limit, a new
  model, a removed one) applies to the next request without a restart. A
  half-written file keeps the last good entries. Models the runner
  registers when it loads them are written to the file too, starting at
  1,000,000 input and 250,000 output tokens a day.
- `T1_ADMIN_UNLIMITED=1` takes every limit off admin keys: the per-model
  token quota (reported as `unlimited: true`), the Gatekeeper's lifetime
  request/token caps and rate windows, and the HTTP rate limiter —
  including operator-forced per-key limits. It is decided per request from
  the key's own type and scopes (admin type **and** the `admin` scope), so
  keys minted later are covered at once and a demoted or revoked key is not.
  Usage is still recorded, so statements and history stay complete. Other
  keys, and a key that fails authentication, are limited as before. Key
  expiry is not a limit and still applies. Off by default.
- `T1_FREE_PLAN_INPUT_TOKEN_LIMIT` / `T1_FREE_PLAN_OUTPUT_TOKEN_LIMIT`
  set default per-model token caps for keys on the `free` plan (0 =
  unset, use the registry's limits). They only lower a limit; they
  cannot exceed the model's registry cap.

**Not yet implemented** (Beta 2): automatic fallback when a model is
exhausted, plan-aware cascade hierarchies (free vs. paired-plan fallback
chains), manual-selection-of-an-exhausted-model handling beyond the raw
error, multi-tier reset windows.

## Model routing & quota cascade

`hypernix.t1api.routing` — not in the spec's literal endpoint list, but
its "MODEL ROUTING" / "QUOTA CASCADE" sections describe the engine in
detail, so Beta 2 gives it one: `POST /models/route`.

```bash
curl -X POST $HOST/models/route -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"plan": "free", "input_tokens": 2000}'
# → {"model_id": "nanonix-mini-plus", "reason": "...", "cascade_position": 0, ...}
```

Cascades are data, not code — `t1api/data/routing_policies.example.json`
ships the spec's own free-tier and paired-plan examples verbatim (short
prompts route to `nanonanonano-n3`, long prompts to `nanonix-mini-lite`,
then `nanonix-nano`, then `nanonanonanonano-n4`; the paired plan falls
back to `nanonix-mini` instead of `nanonix-mini-lite` after N^3). Point
`T1_MODEL_REGISTRY_PATH`/a custom `RoutingTable.load(path=...)` at your
own file to replace it.

Manual selection (`model_id` set in the request body) never silently
substitutes a different model — an exhausted model raises
`MODEL_QUOTA_EXHAUSTED` unless `automatic_fallback: true` is set, in
which case it walks the cascade starting after the requested model's
position. Every model, whether reached automatically or manually, still
goes through `ModelRegistry.require()` — a routing request can't name an
unregistered model any more than any other endpoint can.

## Servers

`hypernix.t1api.servers` — tracks which servers exist and whether
they're trusted. A server starts `untrusted` on registration; only an
admin can promote it (`PATCH /servers/{id}`) to `trusted`, or mark it
`local` at registration time for the operator's own loopback/Tailscale
address. `require_trusted()` is the enforcement point other subsystems
(module sync) call before treating a server as a valid target — see
[Security](#security) for the SSRF guard on `address`.

## Modules

`hypernix.t1api.modules` — module creation, local upload, remote-source
*registration* (not fetching — see below), versioning (`(name, version)`
is unique), and sync-tracking against the server registry.

**What "sync" means in this beta**: `POST /modules/{id}/sync` queues a
`module_sync` job. The handler checks the target server is trusted
(`ServerRegistry.require_trusted`) and then records the association
(`deployed_servers`) — there is no real network transport pushing module
bytes to a live remote server, because Beta 2 has no second real server
to test that against safely. The trust-gating and job-tracking pipeline
is real and tested end-to-end (`tests/t1api/test_t1api_http_beta2.py`); actual
byte transport is Beta 3 scope.

**What "remote upload" means in this beta**: `POST /modules/upload/remote`
validates the source URL (SSRF guard, same as server registration) and
marks the module `pending_fetch`. It does not fetch the URL. Fetching is
deliberately not wired to a job kind yet — there's no safe way to exercise
an actual outbound HTTP fetch in the sandbox this was built in, and doing
it without testing it felt worse than shipping the validation/tracking
half honestly and leaving the fetch itself for Beta 3.

The registry never executes anything it stores — see the module docstring
in `t1api/modules.py` for why that's a hard design constraint, not an
oversight.

## Jobs

`hypernix.t1api.jobs` — `queued → running → succeeded|failed|cancelled`,
exactly the state machine the spec specifies. Job *kinds* are a plugin-
style handler registry (`JobQueue.register_handler`); submitting an
unregistered kind returns `NOT_SUPPORTED` rather than inventing behavior.
Beta 2 registers exactly one real handler, `module_sync` (composed in
`t1api/app.py` from `ModuleRegistry` + `ServerRegistry`, since it's the
one place allowed to depend on both).

Execution is a small in-process `ThreadPoolExecutor`, not an external task
queue — consistent with "SQLite for development" scale. Cancellation is
cooperative (`threading.Event`) and was tested against a real
in-flight background job, not just simulated.

## Events

`hypernix.t1api.events` — an in-process pub/sub bus. `GET /events`
matches the spec's literal endpoint (polling, with `since_id`/`type`/
`limit` filters). `GET /events/stream` is an addition beyond the spec's
list — a Server-Sent-Events live tail, since "event streaming" reads most
naturally as a stream and a pure poll can't be that.

Every job state transition auto-publishes a `job.<status>` event with no
per-handler code required (`JobQueue(event_bus=...)`); server/module
mutations publish from their routers directly
(`server.registered`, `module.uploaded`, etc). `GET /events` therefore
gives a unified timeline across all of Beta 2's subsystems, not one feed
per subsystem.

## Billing

`hypernix.t1api.billing` — **an internal ledger, not a payment processor
integration.** There is no Stripe/card-network call anywhere in this
module. A "payment token" is an admin-minted, single-use redeemable
credit code (think: a gift-card code), matching the spec's own wording
("payment token"). Real money-in (charging an actual card) is a
different, much larger integration this spec doesn't describe and this
implementation doesn't attempt.

- `POST /billing/payment-token` (admin-only) mints a token and returns
  the raw value exactly once — it is never retrievable again; only its
  SHA-256 hash is persisted.
- `POST /billing/redeem` credits an account and marks the token spent;
  redeeming twice returns `PAYMENT_TOKEN_ALREADY_REDEEMED`.
- `POST /billing/add-balance` (admin-only) is a direct credit with no
  token trail — the most trusted operation in this module.
- Every transaction is masked in API responses (`txn_abcd1234…`) — see
  `Transaction.to_dict()` / `PaymentTokenRecord.to_dict()`.
- `BillingLedger.charge()` exists (a debit that raises
  `INSUFFICIENT_BALANCE` rather than going negative) but is **not**
  automatically wired to usage metering yet — cost-per-request billing
  integration (the spec's "actual cost"/"estimated cost" usage endpoints)
  is Beta 3 scope.

## Keys, plans, and assignment

`GET /keys`, `POST /keys/import`, `POST /keys/assign` — and the thing they
imply that matters more than the endpoints.

**A plan is not something a client can name.** It is a property of an
*assignment* an administrator records against a key:

```bash
waiter keys --assign <KEY_ID> --plan paired --account acct-42
waiter keys --assign <KEY_ID> --models nanonix-nano,nanonix-mini-lite
```

`POST /models/route` then resolves the plan from that assignment. Passing
`plan` in the request body is an *assertion*, not a selection: matching is
accepted, mismatching returns `AUTH_INSUFFICIENT_SCOPE`. That makes the
body field useful as a guard ("fail if this key isn't on the plan I
expect") and useless as an escalation.

`allowed_models` narrows a key to a subset of the registry. Every entry is
validated against the registry when the assignment is written, so an
assignment can never smuggle in a model id the registry never heard of.
The narrowing is checked on manual selection *and* on the model automatic
routing lands on — the cascade is plan-shaped and the narrowing is
key-shaped, so the two can disagree and the outcome is checked too.

**No endpoint here ever returns a raw key.** `GET /keys` returns masked
ids and metadata; `POST /keys/import` returns counts and masked ids even
though it must read key material to do its job. The only endpoint in the
entire API that hands back a key string is rotation, which mints a new
one.

Division of responsibility: `hypernix.security.keymaster` owns key
*lifecycle* (creation, the raw string, encryption at rest, rotation,
revocation). `t1api.keys` owns T1-specific *assignment* in its own table.
A rotated key has a new `key_id`; its assignment, forced limits, conceal
setting, usage, quota resets, jobs and place in its web account move to it
(`hypernix.t1api.rotation`), so rotating is not a way out of a limit.
HyperLink chats and files are filed under their own owner and do not move.

## Remote multi-server deployment

Beta 2's module "sync" was bookkeeping: it trust-gated a target and
recorded that a sync happened, moving no bytes, and said so. Beta 3 moves
the bytes.

```bash
waiter servers --register deploy-01 --address https://deploy-01.example.com
waiter servers                          # note the server_id
# promote it — an admin action, audited, and the gate every push checks
waiter security --help                  # (trust promotion is PATCH /servers/{id})
waiter deploy <MODULE_ID> --to <SERVER_ID_1>,<SERVER_ID_2> --wait
```

Four rules, each enforced in code rather than documented as an
expectation:

1. **The target must already be trusted.** A push goes only to a server an
   admin promoted to `trusted`/`local`. The caller names a *server_id*;
   the address comes from the registry. There is no code path anywhere
   that pushes to a URL a client supplied.
2. **Every transfer is authenticated and integrity-checked.** Pushes carry
   an HMAC-SHA256 signature over `method|path|timestamp|body-digest` using
   `T1_DEPLOY_SECRET`, plus the payload's SHA-256. The receiver
   (`POST /modules/receive`) recomputes both. A signature that is missing,
   stale (outside a 300-second window), or wrong is rejected before the
   body is stored. The sender then compares the digest the receiver echoes
   back: a cheerful `200` with the wrong digest fails the deployment.
3. **Bytes are never executed, imported, or interpreted** — on either
   side. A module is an opaque blob with a checksum. That is the whole
   answer to "prevent arbitrary remote code execution through module
   upload/deployment": there is no deserialization step to attack.
4. **Fetches are bounded and pinned.** `POST /modules/{id}/fetch` stages a
   *registered* remote source — the URL comes from the registry entry that
   `POST /modules/upload/remote` validated, never from the job payload.
   Redirects are refused outright, because following one is precisely how
   an SSRF check gets bypassed: the first hop passes validation, the
   second goes wherever the attacker wants.

`POST /modules/receive` authenticates with the shared deployment secret
rather than a T1 key, because a peer server is not a user and giving every
deployment target an admin key just to receive bytes would be a far larger
grant than it needs.

## Cost, estimates, and forecasts

`GET /usage/cost`, `POST /usage/estimate`, and the cost half of
`GET /usage/history`.

Every number comes from two places and nowhere else: recorded usage events
and the registry entry's `pricing` block. There is no second price list — a
model's price is a registry fact, so changing it is a registry change, and
a model that isn't registered has no price and cannot be costed.

### The itemised statement (t1.statement/2)

`GET /usage/statement` (0.72.8) is the whole bill for a range
(`?range=24h|7d|30d|all`, or `since`/`until`), scoped to the caller's own
usage unless admin. `/usage/cost` prices tokens along one dimension; the
statement lists every **feature** that was used, with a line per model
and unit under each:

| Feature | What is counted |
|---|---|
| `inference` | `/inference/chat`, `/completions`, `/chat/stream` tokens |
| `relay` | each hop of `/inference/relay` |
| `embeddings` | embedding input tokens |
| `compact` | tokens a model spent writing a `/chat/compact/*` summary (quoting is free) |
| `code` | `code_second`: wall-clock seconds of a sandbox run |
| `web_search` | `web_search`: one search that ran |
| `reported` | `/usage/report` |

```json
{"format": "t1.statement/2", "currency": "USD", "total": 1.75, "requests": 42,
 "features": [{"feature": "code", "label": "Code sandboxes", "units": {"code_second": 12.5},
   "subtotal": 0.125, "items": [{"model_id": "", "unit": "code_second", "units": 12.5,
   "unit_price": 0.01, "unit_cost": 0.125, "total": 0.125, "priced": true}]}],
 "unpriced": [{"feature": "compact", "model_id": "", "unit": ""}]}
```

Tokens are priced from the model's registry entry. Other units are
priced from the model's `pricing.unit_prices` (e.g. `{"image": 0.002}`)
or, for every model, from `T1_FEATURE_PRICES`
(`{"code_second": 0.0002, "web_search": 0.005}`). Anything nothing
prices is listed under `unpriced` and counted at 0 — never guessed.
Usage recorded before 0.72.8 has no feature; its endpoint gives it one.

### Reporting what was actually spent

`POST /usage/report` (Beta 4) is the counterpart to routing. The T1 API is
a control plane with no inference endpoint, so for any client that runs the
model itself the server would otherwise never learn what the call cost —
per-model counters would stay at zero, the quota cascade would never
advance past its first model, and every per-model limit would be
unenforceable in practice. `UsageMeter.record` existed from Beta 1; Beta 4
gives it an HTTP surface.

Three rules make it safe to expose to every authenticated key:

- **Usage is recorded against the caller's own key.** There is no
  `key_id` field in the request body. A body-supplied one would let any
  valid key burn another key's quota — the same class of mistake as Beta
  2's client-supplied `plan`.
- **The model must be registered *and* allowed for that key.** A report
  can't invent a model or a budget line.
- **Counts are non-negative and capped.** A report can add usage, never
  subtract it. A client that could report negative tokens could refund
  itself quota, which would make every limit in the system advisory.

A report that pushes a model past its cap still succeeds and is recorded —
the tokens really were spent — and the response says `exhausted: true`. The
refusal belongs on the *next* `POST /models/route`, not on the accounting
for work already done.

Two honesty rules shape the API:

- **Estimates are labelled estimates.** `POST /usage/estimate` records
  nothing and reserves nothing. Omitting `output_tokens` gives an *upper*
  bound using the model's `output_token_limit`, so an estimate is never an
  optimistic guess a caller could be surprised by.
- **Forecasts state their basis.** A forecast returns the observation
  window it extrapolated from and a confidence band, because "you will
  spend $340 this month" derived from eleven minutes of history is a
  number that should arrive with that context attached.

Usage recorded against a model that has since left the registry is still
reported — priced at zero and listed in `unpriced_models`, so the gap is
visible rather than silently folded into the total.

```bash
waiter cost --range 30d --group-by model_id --forecast
waiter cost --estimate-model nanonix-nano --input-tokens 5000
```

## Audit log

`GET /audit`, admin-only, and reading it is itself audited — otherwise
"who has been reading the audit trail" is the one question it cannot
answer.

Three categories are recorded: **administrator actions** (anything gated by
`require_admin`), **security events** (auth failures, scope denials,
rate-limit trips, blocked IPs, SSRF and path-traversal rejections, mTLS
failures), and **state-changing writes**.

What is never recorded is secrets. `mask_identifier` is the only way an
identifier reaches a record, and `scrub_details` drops any field whose
*name* looks secret-ish — `key`, `token`, `secret`, `password`,
`authorization`, `dsn`, `credential` — regardless of what the caller
passed. That is deny-by-name at write time, so a future call site that
accidentally hands over a raw key cannot write it to disk. Identifiers
that merely *look* like secrets by name (`key_id`, `payment_token_id`) are
carved out, because stripping them would remove exactly what makes a
record useful.

An audit write never takes down the request it describes: `record()`
catches and logs storage failures. `record_strict()` exists for the
handful of cases where an unrecorded success is worse than a failed
request.

```bash
waiter audit --category admin --limit 20
waiter audit --outcome denied
```

## ATC: API traffic control

*New in 0.73.0 pre-alpha 1.* `hypernix.atc` is the outermost layer of
the T1 API. Everything below runs before the request ID, the network
policy, mTLS and the rate limiter, and it is on by default
(`T1_ATC_ENABLED=0` takes it out).

| Stage | What happens |
|---|---|
| Jail | A jailed address is answered `429` with `Retry-After` (`details.reason: atc_jailed`). |
| Probes | `/.env`, `/.git/`, `/wp-admin`, `../`, `${jndi:` and similar are answered `404` without reaching the app. Three (`T1_ATC_PROBE_STRIKES`) mean jail. |
| Guessing | More than `T1_ATC_AUTH_FAIL_LIMIT` (30) 401/403s or `T1_ATC_NOTFOUND_LIMIT` (120) 404s in `T1_ATC_WINDOW_SECONDS` (60) mean jail. |
| Body size | A body over `T1_ATC_MAX_BODY_MB` (128) is answered `413`. |
| In flight | Over `T1_ATC_MAX_INFLIGHT` (256) requests at once, or `T1_ATC_CLIENT_INFLIGHT` (32) from one address, gets `503` with `Retry-After: 1`. `/health` and `/status` always get through. |
| Compression | A JSON or text reply of 1 KiB or more with a declared length is gzipped for a client that sends `Accept-Encoding: gzip`. Streams are never held back. |

A jail starts at `T1_ATC_JAIL_SECONDS` (60) and doubles on each repeat,
up to `T1_ATC_JAIL_MAX_SECONDS` (3600). This machine's own addresses are
never jailed unless `T1_ATC_JAIL_LOOPBACK=1`, so a broken local script
cannot lock its operator out. Loopback is also held only to the
server-wide in-flight limit, because a local reverse proxy (cloudflared,
`tailscale serve`) speaks for everyone. Behind one, set
`T1_TRUSTED_PROXIES` so ATC sees the real addresses, or the jail and
`T1_ATC_E2E_REQUIRED` cannot tell clients apart.

### End-to-end encryption (`hypernix-atc/1`)

TLS ends wherever it ends: at a reverse proxy, a tunnel, an inspection
box. ATC seals the request and the reply themselves, so the key, the
route, the prompt and the answer are readable only by the client and
this server.

1. `POST /atc/handshake` with `{"public_key": "<X25519, base64url>"}`. No
   credential is needed. The answer holds the server's X25519 key, a
   `session_id`, `expires_at`, and an RSA-PSS `signature` made with the
   server's T2C identity key (`server_fingerprint`, the same one
   `GET /auth/t2c/public-key` gives). Check it against the fingerprint
   you pinned.
2. Both sides derive one ChaCha20-Poly1305 key per direction with
   HKDF-SHA256 (salt: the session ID).
3. `POST /atc/tunnel` with `X-ATC-Session`, `X-ATC-Seq` (never reused, with
   a replay window of 1024) and the sealed real request as the body. The
   real request runs through every layer like any other.
4. The reply is `200 application/vnd.hypernix.atc` holding sealed frames.
   Frame 0 carries the real status and headers; the others carry the body
   as it was produced, so streams still stream.

From Python:

```python
from hypernix.atc.client import ATCTunnel

tunnel = ATCTunnel("https://t1.example.com", pin="<server fingerprint>")
status, headers, body = tunnel.request(
    "GET", "/hyperlink/sessions", headers={"Authorization": "Bearer T2_..."})
```

`T1_ATC_E2E_REQUIRED=1` refuses every request from another machine
that did not come through the tunnel (`403`, `details.reason:
e2e_required`). The exceptions are `/atc/handshake`, `/health`,
`/status`, `/server/info` and `/auth/t2c/public-key`. Encryption needs
`cryptography` (`hypernix[security]`). Without it, the handshake
answers `501`.

### Admin routes

| Route | |
|---|---|
| `GET /atc/status` | Settings, sessions, the jail, in-flight counts, per-route requests, status classes, bytes and p50/p95 latency |
| `POST /atc/jail` `{"client": "203.0.113.9", "reason": "..."}` | Jail an address by hand |
| `POST /atc/release` `{"client": "203.0.113.9"}` | Let it go (`404` if it was not jailed) |

## Rate limiting

Middleware, running **before** the route handler — which is what the
spec's "apply rate limits before expensive model operations" means in
practice. A limiter that runs after routing and metering have already
happened has not protected anything.

Two algorithms, because they answer different questions:

- A **token bucket** answers "may this caller make a request right now?",
  allowing a short burst above the steady rate. That is the right shape
  for interactive clients like the waiter TUI, which idles and then fires
  several calls when you open a pane.
- A **sliding window** answers "has this caller exceeded N in the last M
  seconds?" with no burst allowance. That is the right shape for the
  forced limits an operator sets with `waiter -r`, where a hard ceiling is
  the entire point.

A request is checked against every rule that matches it and denied by the
first refusal, so a caller is bounded by both their key's rate and their
address's rate — neither can be escaped by varying the other. Expensive
endpoints declare a higher `cost`, so one module upload consumes more
budget than ten `GET /health`s.

Forced limits (`waiter -r`, `POST /security/limits`) apply *in addition
to* the configured rules, so `-r` can only ever tighten.
A limit on a key covers its scoped tokens and the phones it paired. A
limit on a server is shared: on this server's own id (`T1_SERVER_ID`) it
covers every authenticated request, and on another server's id the
requests here of the keys assigned to it. `/health` and other routes that
need no key are not counted, and an admin can always reach
`/security/limits` to take a limit off.

Callers can see their own remaining budget at `GET /security/rate-limits`
and back off before a 429 rather than after one.

**Multi-worker caveat, stated rather than papered over:** limits are
per-process. Four uvicorn workers means a configured 120/min behaves as
480/min in aggregate. Either run one worker, or set the configured value
to your intended limit divided by the worker count.

## Network policy

`GET/POST/DELETE /security/network*` — the server side of `waiter`'s
`-B`/`-W`/`-a` flags, which Beta 1/2 could only record locally.

The decision order is deliberate and the tests pin it:

1. **Blocklist wins over everything.** A blocked address is denied even if
   it also appears on the allowlist — a later allowlist entry must never
   silently un-block something an operator explicitly blocked. To restore
   access you *appeal* (remove the block); that is what an appeal is.
2. **Allowlisted → allowed**, regardless of `allow_unlisted`.
3. **Neither** → allowed only if `T1_ALLOW_UNLISTED_CLIENTS` is on.

That third case is the design principle's own bullet — "if the non
whitelisted user/person trying to get access is both, not black listed and
that the server allows non whitelisted users to connect" — which is why
`allow_unlisted` is a first-class server-side setting rather than an
implied default.

Entries are single addresses or CIDR ranges, matched with `ipaddress`, so
`10.1.2.3` matches a `10.0.0.0/8` rule without string prefix guesswork.
Anything unparseable is rejected at write time rather than stored as a
rule that can never match. Blocking a range that covers your own address
is refused: locking yourself out has no undo through this API.

```bash
waiter security --block 203.0.113.9 --reason abuse
waiter security --allow 100.64.0.0/10 --reason tailnet
waiter security --appeal 203.0.113.9
waiter security --allow-unlisted off          # allowlist-only mode
```

## TLS and mTLS

Two genuinely different deployments, both supported explicitly because
conflating them is the usual way mTLS ends up decorative.

**Direct termination** — uvicorn holds the certificates.
`TLSSettings.uvicorn_kwargs()` produces exactly what `uvicorn.run()` needs,
including `ssl_cert_reqs=CERT_REQUIRED`. The client's certificate is
verified by the TLS stack before a byte of HTTP is parsed. Strongest
position, and the one this module steers toward.

**Reverse-proxy termination** — nginx/Caddy/Traefik holds the certificates
and forwards `X-Client-*` headers. The handshake happens before the
request reaches Python, so the app can only learn about the certificate
from headers, and that is trustworthy only if:

- the connection genuinely came from a trusted proxy (`T1_TRUSTED_PROXIES`),
  because otherwise any client able to reach the app directly can simply
  *send* `X-Client-Verify: SUCCESS`; and
- the proxy said verification actually succeeded — a present-but-unverified
  certificate is a failure, not a pass.

Getting the first wrong turns mTLS into a header anyone can set, so the
verifier **refuses to trust proxy headers at all when `T1_TRUSTED_PROXIES`
is empty**. That combination is a misconfiguration and it fails closed.
`waiter doctor` reports it.

`/health` is exempt from the client-certificate requirement so load
balancers keep working; it exposes nothing but liveness.

Optional allowlisting by certificate subject or fingerprint is supported
for the "only these three machines" case, checked *in addition to* CA
verification and never instead of it. Fingerprints are normalized before
comparison (`AA:BB:CC`, `sha256/aabbcc` and `aabbcc` all match), because
proxies format them inconsistently and an allowlist that silently never
matches is worse than none.

See `examples/t1api/nginx.conf` for a working proxy configuration.

## PostgreSQL

"SQLite for development, PostgreSQL for production", switched with one
environment variable:

```bash
pip install 'hypernix[t1api-pg]'
export T1_DATABASE_URL=postgresql://t1:...@localhost:5432/t1api
```

That moves **every** store — usage, servers, modules, jobs, billing,
audit, network policy, key assignments — and changes nothing else. It
works because the portability lives in one place (`t1api/db.py`) rather
than being sprinkled through five modules as `if postgres:` branches: a
connection wrapper normalizes placeholders (`?` → `%s`, skipping string
literals), row-by-name access, DDL dialect, and transaction/close
semantics, so every store's queries are written once against one contract.

Connection pooling comes from `psycopg_pool` when installed; without it
the backend opens a connection per call, which is the same short-lived
model SQLite already uses. Correctness never depends on the pool being
present, only throughput.

Schema creation is idempotent and runs at startup, including the online
migration that adds Beta 3's `user_id`/`account_id` columns to an existing
Beta 1/2 `usage_events` table — an upgrade in place, not a dump and
reload.

## Production deployment

`T1_ENVIRONMENT=production` turns on **configuration validation**:
`create_app()` refuses to start when the deployment is unsafe, and lists
every problem at once rather than one per restart.

```
T1APIError: [CONFIG_INVALID] This configuration is not safe for a production deployment:
  - T1_TOKEN_SECRET is not set. Scoped tokens would be signed with an ephemeral...
  - T1_DATABASE_URL is not set. SQLite is the documented development backend...
  - No TLS configured (T1_TLS_CERTFILE/T1_TLS_KEYFILE) and not marked as running behind...
```

A bad production config should fail the deploy, not surface later as a
puzzling 500. The same list is available without the raising — over HTTP
at `GET /status` (`production_warnings`), or from a client:

```bash
waiter doctor          # exits non-zero if a production server has warnings
waiter smoke           # end-to-end: auth, registry, quota, limits, authorization
waiter smoke --write   # also creates and removes a scratch module
```

Worked examples, all runnable:

| File | Deployment |
|---|---|
| `examples/t1api/run_local.sh` | Development: SQLite, loopback, docs on |
| `examples/t1api/run_tailscale.sh` | Tailnet: binds the 100.x address, allowlist-only, private deploy targets enabled |
| `examples/t1api/Dockerfile` | Production image: two-stage, non-root, CPU torch, healthcheck |
| `examples/t1api/docker-compose.yml` | API + PostgreSQL + nginx; the API is never published to the host |
| `examples/t1api/nginx.conf` | TLS termination and optional mTLS header forwarding |
| `examples/t1api/hypernix-t1api.service` | systemd unit with a real sandbox |
| `examples/t1api/.env.example` | Every variable, with why it matters |
| `examples/t1api/API-EXAMPLES.md` | Request/response for every endpoint, generated from a real server |
| `examples/t1api/openapi.json` | Exported schema |

Regenerate the last two after changing a response shape:

```bash
python scripts/t1api_examples.py
```

## The LM Studio bridge

*New in T1 v1.0.26.8.0.1.*

LM Studio serves an OpenAI-compatible API. The bridge borrows whatever
model is loaded in it — on localhost, across the LAN, or over a tailnet —
and exposes it through the T1 API.

```bash
export T1_LMSTUDIO_URL=http://localhost:1234
waiter lmstudio status      # reachable? anything loaded? CORS?
waiter lmstudio models      # what it has, loaded ones marked
waiter lmstudio chat "explain SIMD in one line"
waiter lmstudio local       # probe from *this* machine, no T1 server
```

**Why it goes through the T1 API rather than being called directly.**
Authentication, scopes, rate limiting, the audit log and usage accounting
all sit in front of this router because it is a router. LM Studio has
none of those. And LM Studio only has to be reachable from the *server*,
not from every client — which is what lets it stay bound to loopback on
the desktop while a phone still uses it.

**What it does not do.** Load, unload, or download models in LM Studio.
LM Studio owns its models; the bridge borrows what is loaded. When
nothing is loaded, the error says exactly that, with the address it asked
and the models it saw.

Two details worth knowing:

* The bridge prefers LM Studio's native `/api/v0/models` over `/v1/models`
  for the one fact the OpenAI shape cannot express: whether a model is
  actually **loaded**. `/v1/models` lists everything downloaded, and a
  chat against an unloaded model either stalls on a just-in-time load or
  fails outright.
* `waiter lmstudio status` reports the **CORS** state explicitly. It only
  matters for a browser or WKWebView talking to LM Studio directly — a
  Python client is not subject to it — but "works from curl, not from the
  app" is otherwise a long afternoon.

Over a LAN, plain HTTP means prompts cross the network in the clear, so
`T1_ENVIRONMENT=production` refuses to start with `T1_LMSTUDIO_URL`
pointing at a non-loopback, non-Tailscale `http://` address. Tailscale is
exempt: WireGuard already encrypted it.

| Variable | Default | |
|---|---|---|
| `T1_LMSTUDIO_ENABLED` | `1` | master switch |
| `T1_LMSTUDIO_URL` | — | where LM Studio is |
| `T1_LMSTUDIO_API_KEY` | — | for a reverse proxy in front of it |
| `T1_LMSTUDIO_DISCOVERY` | `0` | allow admin-triggered tailnet sweeps |
| `T1_LMSTUDIO_TIMEOUT` | `300` | read timeout, seconds |

## HyperLink

*New in T1 v1.0.26.8.0.1.*

The phone-facing surface, and the backend for the
[HyperLink iOS app](../ios/README.md): pair a device, hold conversations
that live on the PC, attach images and code, and resolve model links.

### Pairing

A long `T1_...` key is not typeable on a phone. So enrolment is a
two-step exchange:

```bash
waiter hyperlink pair --label "my iPhone"
```

which prints a six-character code and the addresses this machine answers
on. The phone posts the code to `POST /hyperlink/pair/redeem` and gets a
device token back, once.

Properties, and why each:

* **The code is not the credential.** Six characters from an alphabet
  with no `0/O/1/I/L`, ten minutes, single use, five attempts. The
  credential it produces is 32 bytes of `secrets.token_urlsafe`.
* **Tokens are stored hashed.** A stolen `hypernix.db` does not hand over
  anyone's phone. Verification is `compare_digest` over the SHA-256.
* **Revocation is per-device.** Losing a phone revokes that phone.
* **A device is never an admin.** Whatever key paired it, a device token
  cannot mint pairing codes, list other devices, or unpair one — a stolen
  phone must not be able to enrol a second one. It *can* unpair itself:
  that is the app's "sign out", and requiring an admin would leave a wiped
  phone's token valid until somebody noticed.

`POST /hyperlink/pair/redeem` is the only unauthenticated endpoint in
HyperLink. Every failure against it is audited with the client address,
because a run of failures is what guessing looks like.

### Ownership

A device's **owner is the key that paired it**, not the device id. That
one decision is what makes a conversation started on the desktop
continue on the phone, while another operator's stays invisible.
Unpairing a phone does not orphan the threads started on it.

Since 0.72.8 chats are never global. With [web accounts](#web-accounts)
on and the key belonging to an account, the owner is `account:<id>`, so
every key and device of that account sees the same chats; otherwise it
is the key. The first time a key is seen as part of an account its chats,
files, memories and preferences move to the account. Keyless
trusted-network access is refused on chats, files, sync, memory and
compaction (401), unless `T1_HYPERLINK_SHARED_KEYLESS_CHATS=1` brings
back the one pool keyless devices shared before.

`GET /hyperlink/whoami` names the signer a client should sign as and the
server session id. `POST /hyperlink/login` (username and password) signs
an app in to its account once and returns a key it keeps, so data is
never lost to a re-pair.

### Signed prompts and the ping

When Send is pressed the client first sends `POST /hyperlink/ping` with
the time the button was pressed. The server answers without touching a
model; a client that gets no answer within **four seconds** says the
server is not answering rather than waiting. Once the ping is answered
the prompt itself has no timeout. An empty ping is a 422.

Every send, resend and edit then carries a `signature`: an HMAC-SHA256
(`hyperlink-sign/v1`) over, one per line, the signer (`account:<id>` or
`key:<id>` — a T1, T2 or T2.1 key), the Unix time Send was pressed, a
23–26 character random nonce, the chat (or code) session id, the server
session id from the ping, the action (`ping`, `send`, `resend`, `edit`)
and the SHA-256 of the text. The key is SHA-256 of `hyperlink-sign/v1:`
plus the credential the request already carries. The server refuses a
signature from another signer, outside five minutes, for a server
session that has ended (409: ping again), for another chat or other text,
or one already used. `T1_HYPERLINK_REQUIRE_SIGNED=1` refuses unsigned
prompts too; off by default so older apps keep working.

### Loaded models, documents, the ring and hypercompress (0.72.8)

* `GET /hyperlink/models/loaded` lists every model loaded now, on the
  runner and in LM Studio; a chat's `model_id` picks which one answers.
* `POST /hyperlink/files/document` keeps a document a model wrote
  (Markdown or text) as a file; the `create_document` tool calls it and
  the reply lists it under `metadata.documents` for the app to download.
* `GET /hyperlink/sessions/{id}/ring` is the two-layer ring beside the
  chat box: `inner` is the context the next turn uses; `outer` is the
  key's token allowance when the model has one, else GPU load, or CPU
  load when the model runs on the CPU.
* When a turn's prompt is bigger than the loaded model's context, the
  system prompt is compressed (no model needed) to a third of the
  context, or a fifth: `GET /chat/hypercompress/size?s?=1` or `s?=2`
  sets it per owner, and `POST /chat/hypercompress` compresses a text by
  hand. The reply's metadata says when it happened.
* A model saves a memory when asked, or when it judges a note useful;
  `T1_HYPERLINK_MEMORY_WHEN_TOLD=1` limits it to when asked.

### Sessions

Conversations live on the server (`/hyperlink/sessions`), append-only,
with the answering model recorded per message — people switch models
mid-thread and "which model said this" is the first question asked when
re-reading one.

Context is trimmed by **token budget**, not message count: a fixed "last
20 messages" either overflows a small context window or wastes a large
one. The system prompt is always kept and charged first, so a long one
eats into history rather than being dropped — dropping it changes the
assistant's behaviour mid-conversation.

`GET /hyperlink/sessions/{id}/messages?after_seq=N` is the incremental
sync hook.

### Attachments

Content-addressed by SHA-256 (`/hyperlink/files`). Re-sending the same
screenshot costs nothing, ids cannot be enumerated, and nothing is ever
overwritten. Deletion is reference-counted, so removing one message's
copy does not take another's bytes.

At the moment of inference each attachment is expanded differently:

| kind | becomes |
|---|---|
| image | an `image_url` part with an inline data URL — what vision models take |
| text/code | a fenced block in the message, with the filename in the fence info |
| anything else | a one-line note naming the file and its type, so the model can decline rather than hallucinate |

Content type is decided by **magic bytes first**, then the filename, then
the client's claim — a `.png` that is really a zip is labelled a zip.
Downloads are always `Content-Disposition: attachment` with `nosniff`:
this server can be reached from a WKWebView, and a stored file rendering
as HTML in the app's origin would be stored XSS.

### Endpoint advertisement

`GET /hyperlink/endpoints` returns every address this machine answers on,
ranked: Tailscale DNS name, Tailscale IP, LAN, loopback. The app tries
them in order and keeps the first that answers, so nothing has to change
when the phone leaves the house. Authenticated, despite looking
innocuous — a list of a machine's internal addresses is reconnaissance.

### Finding a server, and knowing which one it is

`GET /hyperlink/endpoints` answers "where can this machine be reached";
0.72.4 adds "and which machine is it".

```json
{
  "server_fingerprint": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
  "trusted_network": true,
  "keyless_available_here": true,
  "origin_trust": "tailnet"
}
```

**The fingerprint** is a hash of a random seed the server generated once
and keeps in `<config>/hyperlink/server-identity`, mode 0600. Stable
across restarts, upgrades, address changes and key rotations —
deliberately, because a fingerprint that moved on a routine secret
rotation would train people to click through the warning. It reveals
nothing about the seed, so it is safe to give any authenticated caller,
and it is served only to authenticated callers because a stable machine
identifier handed to anyone who can reach the port is reconnaissance for
nothing in return.

It exists because comparing the *server name* authenticates nothing. A
name is chosen by whoever set the machine up and advertised in the
clear; on a LAN or a tailnet anything can call itself `desktop`, and the
first machine to claim the name would win. HyperLink pins the
fingerprint at pairing time — when someone is standing at the PC reading
a six-character code off its screen, the one moment with independent
evidence of which machine it is — and compares it on every reconnection.
A mismatch is a banner and a refusal to send the admin credential; it is
never a silent re-pin, which would make the warning fire exactly once
ever.

This is not proof of identity on its own. Anyone who can read a
fingerprint can repeat it, exactly as with a TLS certificate
fingerprint. What it gives is the ability to *notice* that an address is
answering for a different machine than last time, which a name
comparison cannot do at all.

**`keyless_available_here`** answers the question a client can act on.
"This server allows keyless connections" and "this phone, on this
network, right now, can make one" are different, and an app told only
the first finds out about the second by failing.

`GET /hyperlink/peers` lists other machines on the tailnet, so someone
with a desktop and a laptop does not have to go and look up the laptop's
tailnet name. Admin-only — the answer is a map of somebody's private
network, and a phone's credential for one server is not authority to
enumerate every machine its owner runs.

Every row is `verified: false`, said in the payload rather than only
here. Discovery is not connection and connection is not trust: the probe
is a `GET /health` and the only use made of the reply is to copy two
strings out for display. Nothing in a peer's response selects a code
path, names a file, or reaches a shell. A client that acts on a row
still authenticates against it, and the fingerprint that comes back is
what says whether it found what it was looking for.

### Titles, compression, memory, images and the shell (0.72.5.post16)

| Route | What it does |
| --- | --- |
| `POST /hyperlink/sessions/{id}/title` | Ask the model to name the chat again from its first exchange. New chats are named this way automatically unless `model_titles` is off; the stream sends a `title` frame after `done`. |
| `POST /chat/compact/dynamic` | Summarise the older part of a session now. With `auto_compact` on (the default) chat does this itself at 85% of the context budget, sending a `compacted` frame. Messages are marked, never deleted. |
| `GET /memory/categories` | Each memory category with its count. |
| `POST /memory/categories/rename` | `{"from", "to"}` — moves a category, merging into an existing one. |
| `POST /memory/organise` | Files loose and model-written memories under topics; `dry_run` previews. A category a person chose is left alone. |
| `GET /memory/sync` | (0.72.6) `?cursor=N&limit=` — memories changed since a cursor, with the ids of deleted ones, or the whole set when `full` is true. See [HyperLink sync](HyperLink-Sync.md#memories-0726). `/chat/stream` sends a `memory` frame with the new cursor after `done` when a turn changed a memory. |
| `GET /hyperlink/models` | Each model now carries `supports_images`: true, false, or null when nothing says. |
| `GET /hyperlink/shell` | Whether the shell is enabled here, how to enable it, and its `root`. |
| `POST /hyperlink/shell` | `{"command", "cwd"}` — runs one command, returns stdout, stderr, exit code and timing. `cwd` must be inside the root. |

The shell is **off** unless `T1_HYPERLINK_SHELL=1`. A paired phone is never
an admin, and this is the one route that makes it more than a chat client,
so it is the operator's decision. Commands run as the server's user through
`bash -lc`, are written to the audit log before they run, have their output
capped, and are killed with their whole process group at the timeout. A
command starts inside `T1_HYPERLINK_SHELL_ROOT` (the server user's home by
default): a relative `cwd` is taken from there, and a path that leaves it,
including through a symlink, is refused. The model is never given a shell tool.

## Hugging Face link merging

*New in T1 v1.0.26.8.0.1.* `POST /hyperlink/models/resolve`, and
`waiter fetch`.

Somebody finds a GGUF they want. What they have is one or two URLs, and
neither is sufficient:

* a **model page** says which repository and what is in it, but not which
  of its fourteen quantisations you meant;
* a **direct download link** — the one behind the download arrow — says
  exactly which bytes, but nothing about the rest of the repo, and for a
  vision model or a split GGUF those bytes alone will not load.

Give it either or both and it returns one complete download plan:

```bash
waiter fetch https://huggingface.co/bartowski/Qwen3-8B-GGUF
waiter fetch --page <model page> --file <download-arrow link>
waiter fetch bartowski/Qwen3-8B-GGUF:Q5_K_M
waiter fetch <any link> --local --offline      # resolve here, no server
```

Three pieces of knowledge go into "so it runs properly":

1. **Split GGUFs.** `model-00001-of-00003.gguf` is one third of a model.
   The part someone happened to click gives a file llama.cpp refuses. The
   whole set is pulled, whichever part was named, and a missing part on
   the hub is reported.
2. **Vision projectors.** A VLM's `mmproj-*.gguf` is a separate file, and
   without it the model loads and then cannot see images — a much more
   confusing failure than not loading at all. The projector matching the
   weights' quantisation is preferred.
3. **Repository conflicts.** When the page and the file link name
   different repositories, that is two tabs open and the wrong one
   copied. It raises, unless `prefer` says which side wins (`file` for
   the bytes, `page` for the repository).

Accepted forms: full page URLs, `/tree/`, `/blob/`, `/resolve/` links,
`hf.co` and `hf-mirror.com`, `hf://owner/repo/file.gguf`, bare
`owner/repo`, and the Ollama-style `owner/repo:Q4_K_M` shorthand.

With no network — or with `offline: true` — a plan is still built from a
direct file link alone, split part names included, marked
`metadata_from_api: false`. A phone on a bad connection should still be
able to start a download it has the exact URL for.

## Web accounts

T1 v1.0.26.9.2.3 (0.72.5): a way for somebody to get their first T1 key
without already having one. Sign-up and browser sign-in, off unless
`T1_ACCOUNTS_ENABLED=1`, served from one of four places:

| `T1_ACCOUNTS_MODE` | Where | Cookies and client address |
|---|---|---|
| `local` (default) | `http://127.0.0.1:8000`, one machine | no TLS needed |
| `tailscale` | the tailnet address; WireGuard already encrypts and authenticates the link | no TLS needed |
| `site` | your own domain, TLS and reverse proxy; set `T1_ACCOUNTS_PUBLIC_URL` | `Secure`; client IP from `X-Forwarded-For`, which the proxy must set itself |
| `cloudflare` | behind a Cloudflare tunnel; set `T1_ACCOUNTS_PUBLIC_URL` | `Secure`; client IP from `CF-Connecting-IP` |

```bash
t1-accounts create mason --admin     # password prompted, never an argument
t1-accounts modes                    # the table above, with the command for each
T1_ACCOUNTS_ENABLED=1 T1_ACCOUNTS_MODE=tailscale hypernix-t1 start
```

Registration is `closed` until `T1_ACCOUNTS_REGISTRATION` says `open`,
`invite` (with `T1_ACCOUNTS_INVITE_CODES`, comma-separated) or
`first-user`. `t1-accounts` also lists, resets, disables, enables and
unlocks accounts, and shows or purges sessions.

Passwords are scrypt, compared in constant time. Every form carries a
CSRF token, cookies are `SameSite`, repeated failures lock the account,
and `Secure` follows whether the connection really is TLS. An account's
one purpose is minting and revoking its own T1 keys (`/accounts/keys`),
whose material is shown once; a keyless caller never gets administrator
rights in any mode.

What those keys may do is `T1_ACCOUNTS_DEFAULT_PERMISSIONS`:
comma-separated scopes, `read,write` when unset. `read` makes every
account read-only; `read,write,plugin` adds plugins. `admin` is never
given to an account's key whatever the variable says (mint admin keys with
`gkey`), an unknown name is left out with a warning in the log, and a
value that leaves nothing usable falls back to `read,write`. It applies to
keys minted from then on; existing keys keep their scopes.

## MCP

The server's models, runner, hardware and version, described over the
[Model Context Protocol](https://modelcontextprotocol.io) so an
assistant can discover and use them without being taught each endpoint.
Protocol revisions `2025-11-25`, `2025-06-18`, `2025-03-26` and
`2024-11-05`: a client gets the one it asks for (0.72.8a3; it used to get
`2025-06-18` whatever it asked). Off unless `T1_MCP_ENABLED=1`; while off, `/mcp`
answers 501 and says how to turn it on.

- `POST /mcp` takes one JSON-RPC message or a batch (up to 1 MB); a body
  of only notifications gets 202 and no body. `GET /mcp` describes the
  server for a person looking at it in a browser.
- The same key and scopes as every other route. Tools the caller's
  scopes cannot use are **hidden**, not offered and then refused, and the
  scope is checked before a handler runs.
- Built-in tools: `list_models`, `runner_status`, `hardware` (`read`),
  `runner_load` (`write`), `server_version` (any key), and the resource
  `hypernix://models`.
- A tool's failure comes back as `isError: true` with the reason, which
  the model can read. An unexpected error inside the server returns only
  an incident id (0.72.6.post3); the traceback is in the server's log
  under that id, so file paths and settings never reach the client.
- Plugins are Python objects registered at startup
  (`app.state.t1_mcp_plugins`) and namespaced; nothing is ever imported
  by a name a request supplies.
- Streamable HTTP as clients expect it (0.72.8a3): `initialize` hands
  out an `Mcp-Session-Id`; a `GET` asking for `text/event-stream` gets
  405 (there is no server-initiated stream); `DELETE` ends a session.
  Tested with the official MCP Python SDK.

### Remote MCP servers (Hugging Face's and others)

T1 is also an MCP **client** (0.72.8a3). Add a remote server — the
Hugging Face Hub's at `https://huggingface.co/mcp`, or any server
speaking streamable HTTP — and its tools appear on this server's `/mcp`
as `<server>.<tool>` and in HyperLink's tool loop as `<server>__<tool>`,
beside noodle's and T1's own.

```bash
curl -X POST "$T1/mcp/remote" -H "Authorization: Bearer $ADMIN" \
     -d '{"name": "hf", "url": "https://huggingface.co/mcp", "token_env": "HF_TOKEN"}'
```

| Route | |
|---|---|
| `GET /mcp/remote` | the servers, whether each has a token, the tools last seen, errors |
| `POST /mcp/remote` | add or replace one (admin); lists its tools to prove it answers |
| `DELETE /mcp/remote/{name}` | remove one (admin) |
| `GET /mcp/remote/{name}/tools` | its tools as it describes them (`?refresh=true` to ask again) |
| `POST /mcp/remote/{name}/call` | call one tool directly (admin), to check a server works |

Servers live in `mcp-servers.json` beside the database (owner-only), or
are fixed by the environment: `T1_MCP_REMOTE` (a JSON list) and
`T1_MCP_HF=1` (the Hugging Face server, with `HF_TOKEN`). A token comes
from the variable `token_env` names, or is stored in the file; neither
is ever returned. Because the token is the operator's, a server's tools
are offered to every authenticated caller unless it is added with
`"admin_only": true`. The client negotiates the protocol revision, keeps
the session id, starts a new session once if the server forgets it, and
answers a server's own requests on the stream with "not supported". A
server that cannot be reached is left out of a chat's tools (listing
waits at most 15 seconds, and a server that just failed is not asked
again for a minute) rather than failing the turn. `T1_MCP_REMOTE_ENABLED=0`
turns it all off.

## Net

`/net` (0.72.8a3) is everything `hnx net` did — which is now deprecated —
as the API, on the machine the server runs on. Every route needs an
**admin** key.

| `hnx net` | Route |
|---|---|
| `status` | `GET /net/status` — this node, its peers, whether Tailscale is up |
| `m-ip` | `GET /net/ip` |
| `connect IP` | `GET /net/peers/{peer}/ping` (`tailscale ping`; an SSH session is not an API call) |
| — | `GET /net/peers?online=false` |
| `config` | `GET` / `PUT /net/config` (`storage_dir`, `ports`, `hub`) |
| `mutli-a-port PORT` | `POST /net/ports`, `DELETE /net/ports/{port}` |
| `ex-port PORT [--apply]` | `POST /net/expose` — the command, or with `apply` (and `?confirm=true`) runs `tailscale serve --bg`, saying how to allow it if it needs an operator |
| `a-il` | `POST /net/peers/trust` — the peers' SSH host keys into `known_hosts` |
| `s-storage` | `POST /net/storage/sync` — rsync to the peers; `dry_run`, `peers` |
| `onef-all` | `GET` / `POST /net/hub` |
| `m-setup` / `auto-setup` | `GET /net/setup` (the steps) / `POST /net/setup` (`tailscale up`, returning its login link, and an SSH key) |
| `tail acheck FILE` | `POST /net/peers/check` |
| `tail acheck FILE -r` / `tail stop FILE` | `POST /net/peers/run` / `POST /net/peers/stop` — off unless `T1_NET_REMOTE_RUN=1` |

Routes that change something take `?confirm=true` where the server
requires confirmation. Commands are argv lists, a peer is passed after
`--`, a file name is quoted for the peer's shell, and SSH runs in batch
mode, so nothing waits for a password.

## The public-server counter

The README's **public T1 servers** badge counts, hourly, how many public
T1 servers are up (0.72.8a3).

**What is sent.** A server that is *public* — `T1_SERVER_URL` or
`T1_HYPERLINK_PUBLIC_URL` names an internet address (not this machine,
a private network, the tailnet or a `.local` name), or `T1_PUBLIC=1` —
and runs T1 v1.1.26.10.1.0 or newer sends one heartbeat an hour, unless
`T1_PUBLIC_COUNTER=0`:

```json
{"id": "<32 hex>", "t1_version": "1.2.26.12.0.2", "version": "0.73.4.dev3"}
```

`id` is a SHA-256 of a random value the server made once and keeps in
`counter-id` beside its database, so one server counts once without
saying which it is. No address, hostname, URL, model, key or usage is
sent, and a server that is not public sends nothing. The server logs at
start whether it is counted, and why not.

**Where it goes.** `T1_PUBLIC_COUNTER_URL`, else the `heartbeat` address
the project publishes in `docs/public/v1/t1-counter-endpoint.json` (read
once a day). While that names no counter, nothing is sent.

**The counter** is any T1 server with `T1_COUNTER_HOST=1`:
`POST /counter/heartbeat` (no key; bodies under 512 bytes; the sender's
address is never stored) and `GET /counter` — `{"up": N, "t1_versions":
{...}}` for servers heard from in the last two hours. The
`t1-public-counter` workflow reads it hourly (the repository variable
`T1_COUNTER_SUMMARY_URL`, else the published `summary`) and commits
`docs/public/v1/t1-counter.json` and the badge's
`t1-counter-badge.json`. Until a counter is hosted the badge says so
rather than showing a number nobody measured.

## Backup and restore

Snapshots of the deployment's state, admin-only:

```bash
curl -X POST  -H "Authorization: Bearer $ADMIN" http://127.0.0.1:8000/backup
curl          -H "Authorization: Bearer $ADMIN" http://127.0.0.1:8000/backup/list
curl -X POST  -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' \
     -d '{"backup_id": "…"}' http://127.0.0.1:8000/backup/restore                  # dry run
curl -X POST  -H "Authorization: Bearer $ADMIN" -H 'Content-Type: application/json' \
     -d '{"backup_id": "…"}' "http://127.0.0.1:8000/backup/restore?confirm=true"
```

`"sections": [...]` in the body restores only those.

A snapshot holds the configuration allowlist, the model registry,
routing policies, the server and module registries, the network policy
and the key directory's *metadata*. It never holds key material (a
restore re-creates key records; the keys are re-minted and handed out
again), usage counters, the audit log (an audit trail you can roll back
is not one) or attachment blobs (their hashes are recorded, so a restore
says what is missing).

A restore replaces the model registry with the snapshot's, in memory and
in the registry file, and adds back network rules that are gone; a rule
set since stays, so a restore never un-blocks an address. The other
sections are for reference: each section's `applied` says whether it was
restored, and `result` why not. A restore is a dry run reporting what would change
unless `confirm=true`, and both are audited. Snapshots live in
`T1_BACKUP_DIR` (default `~/.hypernix/t1api/backups`), and past
`T1_BACKUP_MAX_COUNT` (20) the oldest are deleted.

## Governed inference

`/inference/*` (T1 v1.0.26.9.2.1) is inference under the same rules as
the rest of the API. `/bridge/lmstudio/*` hands the caller's model string
straight to LM Studio; these do not. Every call:

1. takes the plan from the key's **server-side assignment**, never the body;
2. requires the model through the registry (`MODEL_NOT_SUPPORTED` if it is not there);
3. checks the key's assignment allows that model;
4. refuses an exhausted key **before** anything runs;
5. dispatches to a backend that serves *that* model; and
6. meters the tokens actually spent, and prices them.

Fallback down the plan's cascade is opt-in (`allow_fallback: true`), and
the response names the model that really ran. `GET /inference/backends`
reports what can answer right now, so a client can tell "none configured"
from "down". `POST /inference/tokens` sizes and prices a request without
running it.

A caller that leaves `/inference/chat/stream` (or
`/bridge/lmstudio/chat/stream`) part-way stops the reply: T1 closes its
stream to the backend at once, and llama.cpp and LM Studio stop
generating. Before this, the `@app.middleware` stack hid the disconnect,
so T1 read the backend to the end of the reply and the runner's slot
stayed busy with it while later requests waited. The non-streaming
`/inference/chat` cannot do this: a client that gives up on it leaves the
backend writing the whole reply. Clients with a timeout should stream.

### Prompts longer than the context: `/inference/relay`

`POST /inference/relay` (0.72.8) reads a document longer than the
model's context in hops, with [the context relay](Context-Relay.md):

```json
{"model": "small-4k", "question": "What changed in v2?", "document": "…40,000 tokens…",
 "mode": "chain", "instances": 4, "context_tokens": 4096, "max_tokens": 512}
```

`chain` (the default) reads part by part, each hop carrying notes to the
next; `map` digests the parts side by side and folds the digests. The
hops rotate through `instances` copies of the model — the runner's pool
when it serves the model as one — capped by `T1_RELAY_MAX_INSTANCES`
(8). `context_tokens` defaults to the registry's `context_limit`.
`max_tokens`, the answer's length, defaults to a quarter of the usable
context, between 32 and 512 tokens (0.72.8rc1); a fixed 512 made a
512-token model such as HyperNix.3.1-mini refuse every document. A
model the runner loads is registered if the registry has no entry for
it (local, free, sized from the loaded context), so `/inference/chat`
and the relay can ask it; an operator's entry is left as it is.

HyperLink chats go through the same relay (0.73.0.dev2). A chat that fits
is sent unchanged; a longer one is condensed role by role. An answer the
context cuts off (finish reason `length`) is continued in a fresh call:
the cut answer joins the history (condensed if it no longer fits), and the
model resumes from its last words, in the same stream when streaming.
`T1_RELAY_CONTINUATIONS` (default 2, 0 to turn it off) is how many times.

Every gate of `/inference/chat` applies, sized by the largest single
call. Each hop is metered as it finishes, under the `relay` feature, so
a relay that fails part way has billed what ran. The response has the
answer, every hop (`instance`, `kind`, `part`, tokens, seconds), the plan
(parts, calls, worst-case tokens, `overhead_factor`), and three prices:
`cost` (what the hops spent), `estimated_cost` (the worst case planned
before they ran) and `direct_cost` (one big read, had the context been
large enough). `"estimate_only": true` plans and prices without running
anything.

### Backends

Two backends can answer, chosen per request for the model that is about to
run (after the cascade):

| Backend | `backend_name` | Serves |
|---|---|---|
| The built-in HyperNix runner | `hypernix` | exactly the model it has loaded (`POST /runner/load`, `hypernix-t1 built-in-runner start`) |
| The LM Studio bridge | `lmstudio` | whatever LM Studio can load (`T1_LMSTUDIO_URL`, `T1_LMSTUDIO_ENABLED=1`) |

The runner comes first for its own model; every other model goes to LM
Studio. HyperLink chat answers from whatever the runner has loaded, but
`/inference` never does: a caller asking for `model-b` while the runner
serves `model-a`, on a server without LM Studio, gets `MODEL_UNAVAILABLE`
(503) naming the loaded model, not an answer from `model-a`. With neither
backend available the refusal is `NOT_SUPPORTED` (501) and names both
remedies.

Responses carry `backend_name` (`hypernix` / `lmstudio`) next to `backend`
(the address, unchanged). `GET /inference/backends` lists `lmstudio` first
and `hypernix` second (with the loaded `model_id`), each probed; `default`
is the runner when it answers, otherwise LM Studio.

### The runner in 0.72.8

- **CPU offloading.** `POST /runner/load` takes `cpu_moe` (0 none, -1
  every layer's experts, N the first N layers') and `kv_on_cpu`, which
  keep a mixture-of-experts model's experts or the KV cache in system
  RAM on the llama.cpp runners (`--cpu-moe`, `--n-cpu-moe`,
  `--no-kv-offload`); KoboldCpp refuses them rather than ignoring them.
  A native HyperNix model bigger than the card is split by layer, the
  first blocks on the GPU and the rest in RAM, where it used to run
  wholly on the CPU. `POST /runner/plan` and `/runner/status` say what is
  in RAM; `runner auto` remembers both settings.
- **HyperNix releases by name.** `{"model_id": "hypernix.3.1-mini"}` (or
  `"latest"`) downloads that release into the models folder the first
  time, as the default model always was; `hnx download --latest` does it
  ahead of time.
- **Loaded models are registered.** The registry gets an entry (local,
  free, sized from the loaded context) for a model the runner loads that
  it did not list, so `/inference/chat` and the
  [relay](#prompts-longer-than-the-context-inferencerelay) can ask it; an
  operator's own entry is left as it is. Before, a downloaded model could
  be served and never asked (`MODEL_NOT_SUPPORTED`).

## The Anthropic Messages API

`POST /v1/messages` (T1 v1.1.26.10.2.0, 0.72.8a3) answers the Anthropic
Messages API from this server's models, so Claude Code — or any
Anthropic SDK — runs on a model HyperNix is serving:

```bash
hnx claude                                   # sets everything below and starts claude
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=$T1_KEY claude
```

| Route | |
|---|---|
| `POST /v1/messages` | a message; `"stream": true` for server-sent events |
| `POST /v1/messages/count_tokens` | input tokens (the runner's tokenizer when it has one, else an estimate) |
| `GET /v1/models` | the models a request may name, in Anthropic's list shape |

**What is translated.** `system`; text, image (base64 or URL) and text
`document` blocks; `tool_use` and `tool_result` (tool results go first in
their turn, as OpenAI requires); `tools` and `tool_choice`
(`auto`/`any`/`tool`/`none`); `max_tokens`, `temperature`, `top_p`,
`top_k`, `stop_sequences`. Back come `text` and `tool_use` blocks, the
stop reason (`end_turn`, `max_tokens`, `tool_use`, `stop_sequence`) and
usage. Streams are Anthropic's events — `message_start`,
`content_block_start/delta/stop` (`text_delta`, `input_json_delta`),
`message_delta`, `message_stop` — translated chunk by chunk, each block
closed before the next starts. `thinking` blocks a client sends back are
dropped; with `thinking` enabled, a model's `reasoning_content` comes
back as one. Tool arguments a small model writes as not-quite-JSON are
recovered from their first `{...}` when that parses.

**Which model answers.** A model in the registry is served exactly as
`/inference/chat` serves it — the key's plan and assignment, the quota
checked first, the tokens metered and priced. A request naming a Claude
model (Claude Code always does) gets `T1_CLAUDE_CODE_MODEL`, or the model
the built-in runner has loaded; the runner's model can also be named
directly. That usage is recorded against the key, unpriced, as
HyperLink's is. Anything else is a `not_found_error` listing what is
available. The response's `model` (and `x-hypernix-model`) is the model
that ran.

**Authentication** is this server's: `Authorization: Bearer` (Claude
Code's `ANTHROPIC_AUTH_TOKEN`) or `x-api-key` (`ANTHROPIC_API_KEY`).
`t1-keyless` means "no credential": it gets in only where
[trusted network mode](#trusted-network-mode) lets a keyless request in.
Errors are Anthropic's envelope (`{"type": "error", "error": {"type":
"authentication_error", ...}}`) with the matching status, so the client
reports them as it reports Anthropic's. `T1_ANTHROPIC_ENABLED=0` turns
the routes off.

## Model sync

`~/.hypernix/models` is shared: HyperLink's downloads land there, LM
Studio can be pointed at it, and people drop GGUFs in by hand. With
`T1_MODEL_SYNC=1` the server gets its own folder,
`~/.hypernix/t1api/models` (`T1_MODELS_DIR`), holding a symlink for every
file in the shared one (`T1_MODELS_SOURCE`, default
`~/.hypernix/models`), and serves its local models from there. New servers from `hypernix-t1 create` or
`install-t1.sh` have it on.

```bash
hypernix-sync               # also t1-sync, and hypernix-t1 sync
hypernix-sync --dry-run     # what would change
hypernix-sync --index       # then write the registry from the T1 folder
hypernix-sync --watch 30    # keep at it every 30 seconds
```

- **Folders are real, files are links.** One symlink per file rather than
  per folder, because `rglob` does not descend into a symlinked folder:
  a linked Hugging Face repo would look empty, and a HyperNix
  checkpoint's `config.json` would not be found beside its weights.
- **Both directions.** New files are linked, moved ones relinked, and a
  link whose file is gone is removed with any folder the sync made that
  is left empty (they are listed in `.hypernix-sync.json`).
- **Never yours.** A real file, or a symlink pointing anywhere but the
  shared folder, is left alone and reported. Hidden entries and downloads
  still in progress (`.part`, `.incomplete`, `.tmp`, `.lock`, `.aria2`)
  are skipped.
- **When the server does it:** at startup, after each download finishes,
  and before a model list (`GET /hyperlink/models`, runner loads, the MCP
  `list_models` tool), at most once every five seconds. A sync that fails
  is logged and the folder served as it is.
- Exit status: 0 synced, 1 could not sync (no source folder, or one
  folder inside the other), 2 synced but something was left alone or
  failed. `hypernix-t1 status` names both folders when sync is on.

Downloads go to `T1_HF_DOWNLOAD_DIR`. On an `install-t1.sh` server that
is the T1 folder itself, so a download lands there as a real file: served
at once, and left alone by the sync. `hypernix-t1 status` warns when the
two folders are the same or one is inside the other, since then nothing
can be synced.

## The SDK

`hypernix.t1sdk` — zero dependencies beyond the standard library, because
an SDK is a *client* and must import on machines that never install the
server extra.

```python
from hypernix.t1sdk import T1Client, T1QuotaError

client = T1Client("https://t1.example.com", credential=key)

for model in client.list_models():
    print(model.model_id, model.status, model.is_routable)

try:
    decision = client.route(input_tokens=1200)
except T1QuotaError as exc:
    print("exhausted:", exc.code, "retry after", exc.retry_after)

job = client.deploy_and_wait(module_id, ["srv-1", "srv-2"])
```

Errors are a hierarchy mapped from the server's stable codes, so you catch
the category you care about (`T1AuthError`, `T1QuotaError`,
`T1NotFoundError`) rather than matching strings — while `exc.code` keeps
the exact code for when the distinction matters. Every exception carries
the server's `request_id`, which is the single most useful thing to put in
a bug report.

Retries are automatic on connection failures, 502/503/504 and 429, honour
a server-sent `Retry-After` over the backoff curve, and are **never**
applied to a non-idempotent POST: replaying `POST /billing/redeem` after a
timeout could look like a double redemption, so the SDK would rather
surface the timeout.

mTLS and private CAs:

```python
from hypernix.t1sdk import T1Client, TLSConfig

client = T1Client("https://t1.internal", credential=key, tls=TLSConfig(
    client_certfile="client.crt", client_keyfile="client.key",
    ca_certs="internal-ca.pem",
))
```

0.72.6 adds `server_info()`, `conceal()` / `conceal_status()`,
`t2c_public_key()`, `t2c_devices()`, `t2c_revoke_device()` and
`seal_key()`, which turns a T1 or T2 key into a registered v2.1 kit. A
kit given as the `credential` is never sent: the transport derives the
day's `T2C_` key from it for every request.

```python
kit = T1Client(url, credential="T1_…").seal_key(label="laptop")
client = T1Client(url, credential=kit.to_text())   # sends T2C_… keys from now on
```

`client.call(method, path, ...)` is an escape hatch for an endpoint a
given SDK version doesn't wrap, with the same error handling and retries —
so a deployment running a newer server is never blocked on an SDK release.

## Endpoint reference

All responses include `request_id`. Errors use the envelope shown in
[Model registry](#model-registry) above with a code from
`hypernix.t1api.errors.T1ErrorCode`.

**Beta 1**

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/health` | none | liveness |
| GET | `/status` | none | version, model count, storage backend |
| GET | `/config` | none | explicit allowlist only — never secrets |
| POST | `/auth/t1/validate` | none (key in body) | validate a raw T1 key |
| POST | `/auth/token` | none (key in body) | exchange a key for a scoped token |
| POST | `/auth/t1/rotate` | bearer | rotate the caller's own key. Needs the key itself: a scoped token or a T2S key gets `403` |
| POST | `/auth/t1/admin/rotate` | bearer, admin | rotate/promote another key |
| POST | `/auth/t1/admin/access-level` | bearer, admin | grant a key an access level, 1-9 (`waiter serv -Pro`) |
| GET | `/models` | none | list registry entries |
| GET | `/models/{model_id}` | none | full entry detail |
| GET | `/models/{model_id}/availability` | none | registry-level availability |
| GET | `/models/{model_id}/usage` | bearer | caller's usage for this model |
| GET | `/usage/current` | bearer | all-time + current-window totals |
| GET | `/usage/remaining?model_id=` | bearer | remaining allowance for one model |

**Beta 2**

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/models/route` | bearer | routing/quota-cascade decision (addition, not in the spec's literal list) |
| GET | `/servers` | bearer | list registered servers |
| POST | `/servers/register` | bearer | register a server (starts `untrusted`) |
| PATCH | `/servers/{server_id}` | bearer, admin | trust-level/status/capability changes |
| DELETE | `/servers/{server_id}` | bearer, admin | deregister |
| GET | `/modules` | bearer | list modules (own, or all for admins) |
| POST | `/modules/create` | bearer | create a draft module entry |
| POST | `/modules/upload/local?module_id=` | bearer | multipart file upload, activates the module |
| POST | `/modules/upload/remote?module_id=` | bearer | register (not fetch) a remote source |
| GET | `/modules/{module_id}` | bearer | module detail |
| PATCH | `/modules/{module_id}` | bearer, owner/admin | metadata/status |
| DELETE | `/modules/{module_id}` | bearer, owner/admin | delete entry + stored file |
| POST | `/modules/{module_id}/sync` | bearer, owner/admin | queues a `module_sync` job |
| POST | `/jobs` | bearer | submit a job (`NOT_SUPPORTED` for unregistered kinds) |
| GET | `/jobs/{job_id}` | bearer | status/result/error of your own job (any job, for an admin); another key's is a `404` |
| POST | `/jobs/{job_id}/cancel` | bearer | cooperative cancellation, of your own job (any job, for an admin) |
| GET | `/events` | bearer | poll recent events (`since_id`/`type`/`limit`) |
| GET | `/events/stream` | bearer | SSE live tail (addition, not in the spec's literal list) |
| GET | `/billing/balance` | bearer | caller's own balance |
| GET | `/billing/transactions` | bearer | caller's own transaction history |
| POST | `/billing/payment-token` | bearer, admin | mint a redeemable token |
| POST | `/billing/redeem` | bearer | redeem a token into an account |
| POST | `/billing/add-balance` | bearer, admin | direct credit |

**Beta 3**

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/usage/history` | bearer | raw events, date-ranged and filtered; non-admins are pinned to their own |
| GET | `/usage/by?group_by=` | bearer | usage by model/key/server/module/user/account/endpoint |
| GET | `/usage/cost` | bearer | actual cost, breakdowns, optional forecast |
| POST | `/usage/estimate` | bearer | what an operation *would* cost; records nothing |
| GET | `/usage/statement` | bearer | the itemised bill, `t1.statement/2`, per feature, model and unit (0.72.8) |
| GET | `/keys` | bearer | admins see all, everyone else sees only their own |
| POST | `/keys/import` | bearer, admin | import a Keymaster export; returns masked ids only |
| POST | `/keys/assign` | bearer, admin | bind a key to a plan/account/user/servers/models |
| POST | `/modules/{module_id}/deploy` | bearer, owner/admin | push to several trusted servers as one job |
| POST | `/modules/{module_id}/fetch` | bearer, owner/admin | stage the module's registered remote source |
| POST | `/modules/receive` | HMAC (deploy secret) | inbound server-to-server push |
| GET | `/audit` | bearer, admin | the audit trail; reading it is audited |
| GET | `/security/network` | bearer, admin | allow/block entries and the unlisted-client posture |
| POST | `/security/network/blacklist` | bearer, admin | `waiter -B` |
| POST | `/security/network/whitelist` | bearer, admin | `waiter -W` |
| DELETE | `/security/network/{cidr}` | bearer, admin | `waiter -a` (appeal) |
| POST | `/security/network/allow-unlisted` | bearer, admin | open-unless-blocked vs allowlist-only |
| GET | `/security/limits` | bearer, admin | forced per-key/per-server limits |
| POST | `/security/limits` | bearer, admin | `waiter -r`; only ever tightens |
| DELETE | `/security/limits/{type}/{id}` | bearer, admin | clear a forced limit |
| GET | `/security/rate-limits` | bearer | the caller's own remaining budget |

**Beta 4**

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/usage/report` | bearer | report tokens actually consumed; always against the caller's own key |

Note the two `module_id`-as-query-parameter endpoints
(`/modules/upload/local`, `/modules/upload/remote`) — deliberate, matching
the spec's literal paths (`POST /modules/upload/local`, no `{module_id}`
in the template), unlike every other module endpoint which puts
`module_id` in the path.

Destructive operations (`DELETE /servers/{id}`, `DELETE /modules/{id}`)
require `?confirm=true` unless `T1_REQUIRE_DESTRUCTIVE_CONFIRMATION=0`.

**Full request/response examples** for every endpoint:
[`examples/t1api/API-EXAMPLES.md`](../examples/t1api/API-EXAMPLES.md).
That file is *generated by driving a real server*
(`scripts/t1api_examples.py`), not written by hand — a hand-written
example is a claim about the API, a generated one is a recording of it,
and regenerating shows the behaviour change as a diff. The exported schema
is `examples/t1api/openapi.json`; a running server also serves it at
`/openapi.json` with Swagger UI at `/docs`.

**T1 v1.0.26.8.0.1**

*The LM Studio bridge.* `base_url` is an admin-only per-request override:
useful when moving a model between two machines, and a server-side
request forgery primitive if anyone may set it.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/bridge/lmstudio/status` | bearer | reachable? loaded? CORS? (`?discover=true` is admin + opt-in) |
| GET | `/bridge/lmstudio/models` | bearer | every model, loaded ones marked |
| POST | `/bridge/lmstudio/chat` | bearer | one completion; reply lifted out of the envelope, full one in `raw` |
| POST | `/bridge/lmstudio/chat/stream` | bearer | SSE, relayed near-verbatim |

*HyperLink.* Every path accepts a device token **or** a T1 key, except
where noted.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/hyperlink/endpoints` | bearer | addresses this machine answers on, ranked |
| POST | `/hyperlink/pair` | bearer, **admin, not a device** | mint a pairing code |
| POST | `/hyperlink/pair/redeem` | **none** — the code is the credential | one device token, once |
| DELETE | `/hyperlink/pair/{code}` | bearer, admin | cancel an unredeemed code |
| GET | `/hyperlink/devices` | bearer, admin | paired devices |
| GET | `/hyperlink/devices/me` | device token | what this token resolves to |
| PATCH | `/hyperlink/devices/{id}` | admin, or the device itself | rename |
| DELETE | `/hyperlink/devices/{id}` | admin, or the device itself | unpair |
| GET/POST | `/hyperlink/sessions` | bearer | list / create |
| GET/PATCH/DELETE | `/hyperlink/sessions/{id}` | bearer | one session |
| GET | `/hyperlink/sessions/{id}/messages` | bearer | `?after_seq=` for incremental sync |
| POST | `/hyperlink/sessions/{id}/chat` | bearer | one turn; both messages persisted |
| POST | `/hyperlink/sessions/{id}/chat/stream` | bearer | the same turn, streamed |
| POST | `/hyperlink/files` | bearer | multipart upload. Images are converted on arrival: rasters to WebP (EXIF and GPS dropped, EXIF rotation applied, long edge capped at 2048, animation kept), SVG kept and sanitized. PNG, JPEG, GIF, WebP, BMP, TIFF, AVIF, JPEG 2000, ICO, QOI, PSD and DNG with Pillow; HEIC/HEIF, JPEG XL and raw development with `pip install 'hypernix[images]'`. What cannot be decoded is stored as sent, and `metadata.image` says why. `T1_HYPERLINK_IMAGE_COMPRESS=0` stores everything as sent |
| GET | `/hyperlink/files` | bearer | list; `?session_id=` to scope |
| GET/DELETE | `/hyperlink/files/{id}` | bearer | download (always `attachment`) / delete |
| POST | `/hyperlink/models/resolve` | bearer | merge a Hugging Face page + file link |
| GET | `/hyperlink/peers` | bearer, **admin, not a device** | other HyperNix machines on this tailnet, as unverified candidates (0.72.4) |

**0.72.4**

*Training administration.* Admin-only unless the server is in
[trusted-network mode](#trusted-network-mode); the destructive controls
need the second opt-in on top of that. See [Training](#training).

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/training/runs` | bearer, **admin or trusted** | every run, newest first; `?active=true` |
| GET | `/training/runs/{run_id}` | bearer, **admin or trusted** | one run; the job name resolves too |
| GET | `/training/runs/{run_id}/logs` | bearer, **admin or trusted** | tail of its output; `?tail=` (default 200) |
| GET | `/training/runs/{run_id}/checkpoints` | bearer, **admin or trusted** | with `exists`, so a deleted one shows |
| GET | `/training/resources` | bearer, **admin or trusted** | GPU/CPU/RAM right now |
| POST | `/training/runs/{run_id}/pause` | bearer, **admin or partial-admin** | SIGSTOP; does *not* free VRAM |
| POST | `/training/runs/{run_id}/resume` | bearer, **admin or partial-admin** | SIGCONT |
| POST | `/training/runs/{run_id}/stop` | bearer, **admin or partial-admin** | SIGTERM, so it can checkpoint |

**0.72.6 pt2**

*Keyless web search.* Search, summarise, and three settings written in
the request's own grammar. No search-engine API key is needed for any of
it — `s3` exists for people who have one and would rather use it. See
[Web search](#web-search).

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/web/v2/I?=query&q?=depth&mx?=max&sq?=read&&kpd?=keep` | bearer | search; `/web/v2/i` is the same route ([v2](#web-search-v2)) |
| POST | `/web/v2/summarize` | bearer | `text` or `url`; extractive with no model loaded |
| GET | `/web/v2/config` | bearer | the three settings — **never** the API key |
| GET | `/web/v2/config/s1?=k\|s2?:=…` | bearer, **admin** | change them; see the grammar below |
| any | `/web/v1/…` | none | **removed in 0.73.0**: `410 Gone`, naming the `/web/v2` route that replaced it |
| GET | `/code` | bearer | whether this server runs code, the installed languages, the permissions |
| GET | `/code/create` | bearer | what can be created, and the body each takes |
| POST | `/code/create` | bearer, **write** | run `code` once in a throwaway sandbox; needs `T1_CODE_SANDBOX` |
| GET | `/code/create/sandbox` | bearer | your sandboxes (every one, for an admin) |
| POST | `/code/create/sandbox` | bearer, **write** | a sandbox that stays: `{"name", "files": {path: text}}` |
| GET | `/code/create/sandbox/perms` | bearer | the seven sandbox permissions |
| GET | `/code/create/sandbox/perms/s2?:=on\|s3?:=…` | bearer; **admin** to change | read or change them; `perms\|s1=?;s2?:=on` works too — see below |
| GET, DELETE | `/code/sandbox/{id}` | bearer | one sandbox and its files; delete it |
| GET, PUT, DELETE | `/code/sandbox/{id}/files/{path}` | bearer; **write** to PUT | read, write (`{"content"}`) or delete a file |
| POST | `/code/sandbox/{id}/run` | bearer, **write** | `{"path"}` or `{"code", "language"}`, optional `stdin`, `args` |
| GET | `/runner/hyperchat` | bearer | pool or queue, the core budget, and the live queue depth |

**The rest of the surface (0.72.5 – 0.72.6.post3)**

Every route the server has, so nothing here is a surprise in `/docs`.
"bearer" on a HyperLink, memory, runner or compaction route means a
device token or a T1 key, or no key at all from an origin
[trusted-network mode](#trusted-network-mode) admits. "Partial admin"
is a key with `write`, or a trusted origin on a server with
`T1_TRUSTED_NETWORK_PARTIAL_ADMIN=1`.

*Server and install.*

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/version` | none | what is running, and whether it is what is installed |
| GET | `/hyperlink/upgrade` | bearer | what is installed here, and the exact commands to update it, each naming the interpreter |
| GET | `/hyperlink/uptime` | bearer | how long the server and the machine have been up |
| GET | `/hyperlink/hardware` | bearer, **admin or partial admin** | CPU, memory, swap, disks, GPUs |
| GET | `/docs`, `/redoc`, `/openapi.json` | none | the schema and its viewers; `T1_EXPOSE_DOCS=0` hides them |

*Governed inference* — see [Governed inference](#governed-inference).

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/inference/backends` | bearer | what can answer (LM Studio and the HyperNix runner), and whether it does |
| POST | `/inference/chat` | bearer | a chat completion through the registry, the cascade and the meter |
| POST | `/inference/chat/stream` | bearer | the same, streamed |
| POST | `/inference/completions` | bearer | a plain prompt, sent as one user turn |
| POST | `/inference/embeddings` | bearer | embeddings, under the same registry and quota rules |
| POST | `/inference/tokens` | bearer | size and price a request without running it |
| POST | `/inference/relay` | bearer | a document longer than the context, read in hops by small-context instances; `estimate_only` prices it (0.72.8) |

*The built-in runner* — see [Runtime](Runtime.md) and
`hypernix-t1 built-in-runner`.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/runner/status` | bearer | what is loaded, where its layers are, how long it has been up; `strife_builds`, the Strife builds registered with `hnx strife build` (0.73.0.dev2) |
| POST | `/runner/plan` | bearer | where a model's layers would go; changes nothing |
| POST | `/runner/load` | bearer, **admin, partial admin, or a switch grant** (`T1_RUNNER_SWITCH_PERM`) | load a model, replacing what was running; the default model is downloaded the first time; `cpu_moe` (0, -1 or N) and `kv_on_cpu` keep experts or the KV cache in RAM (0.72.8); a HyperNix release named by id (or `latest`) is downloaded too, and a model the registry does not list is registered (see [the runner in 0.72.8](#the-runner-in-0728)); with `"backend": "strife"`, `strife_build` names a registered Strife build (a name only; see [Strife](Strife.md#your-own-build-as-a-t1-runner)) |
| POST | `/runner/unload` | as `load` | stop serving; unloading nothing is a success |
| POST | `/runner/auto` | as `load` | load what this server usually runs: the last model loaded that is still here (`{"prefer": "most"}`: loaded most often), on the backend used most, with that model's last settings; `{"dry_run": true}` names it and loads nothing. With no history, the default model. `hypernix-t1 runner auto` |

*HyperLink, beyond pairing and sessions.* Sync, notifications and
search are covered in [HyperLink sync](HyperLink-Sync.md).

| Method | Path | Auth | Notes |
|---|---|---|---|
| PATCH | `/hyperlink/sessions/{id}/messages/{message_id}` | bearer | rewrite one of your own messages, dropping what came after it |
| DELETE | `/hyperlink/sessions/{id}/messages/{message_id}` | bearer | remove one message, keeping the rest |
| POST | `/hyperlink/sessions/{id}/chat/stop` | bearer | stop a reply still being streamed |
| GET | `/hyperlink/generations` | bearer | what is generating right now, for this caller |
| GET | `/hyperlink/backends` | bearer | what could answer a message, and what would now |
| GET/PATCH | `/hyperlink/preferences` | bearer | this person's settings and the bounds the server accepts; PATCH changes only the fields sent |
| POST | `/hyperlink/preferences/reset` | bearer | back to the defaults |
| POST | `/hyperlink/models/download` | bearer | download a model onto the **server**, as a job |
| GET | `/hyperlink/models/downloaded` | bearer | what is already on the server's disk |
| POST | `/hyperlink/models/link` | admin | list a model already on the server (a .gguf, a folder with one, or a hyperNix0x-v2 folder) by symlinking it into the models folder |
| DELETE | `/hyperlink/models/link/{name}` | admin | remove such a link; never the model it points at |
| GET | `/hyperlink/sync` | bearer | the change feed since a cursor |
| POST | `/hyperlink/sync/claim` | bearer | claim an idempotency key before sending a turn |
| GET/POST | `/hyperlink/push` | bearer | list / register this device's APNs token |
| PATCH/DELETE | `/hyperlink/push/{registration_id}` | bearer | change / remove a registration |
| GET | `/hyperlink/push/events` | none | what a device may subscribe to |
| GET | `/hyperlink/search` | bearer | search this owner's sessions and messages |

*Memory and compaction.*

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/memory/list` | bearer | everything remembered about this owner, pinned first |
| GET | `/memory/get` | bearer | one memory; somebody else's is a 404, like a missing one |
| POST | `/memory/create` / `/memory/edit` / `/memory/delete` | bearer | remember, change (only the fields sent), forget |
| POST | `/chat/compact/prompts` | bearer | summarise what the person sent, keeping the answers |
| POST | `/chat/compact/responses` | bearer | summarise the model's messages, keeping the questions |
| POST | `/chat/compact/prompts/system` | bearer | summarise the system prompt alone |
| POST | `/chat/compact/all` | bearer | summarise both sides, oldest first |

*noodle* — every route 404s unless `T1_NOODLE_ENABLED=1`.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/noodle/tools` | bearer, **admin or partial admin** | what this server lets noodle do |
| POST | `/noodle/run` | bearer, **admin or partial admin** | run one tool; running code needs `T1_NOODLE_ALLOW_EXECUTE=1` too |
| GET | `/noodle/workspace` | bearer, **admin or partial admin** | what is in this caller's workspace |

*Web accounts* — see [Web accounts](#web-accounts); only with
`T1_ACCOUNTS_ENABLED=1`. "Session" is the sign-in cookie; a write also
needs the CSRF token `/accounts/me` returns.

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/accounts`, `/accounts/login`, `/accounts/register` | none | the pages |
| GET | `/accounts/config` | none | what the sign-up page needs; no secrets |
| POST | `/accounts/register` / `/accounts/login` | none | create an account / sign in |
| POST | `/accounts/logout` | session | end this session |
| GET | `/accounts/me` | session | the account, and the CSRF token for the next write |
| POST | `/accounts/password` | session + CSRF | change the password, checking the old one |
| GET/POST | `/accounts/keys` | session (+ CSRF to mint) | this account's keys (metadata only) / mint one, shown once |
| DELETE | `/accounts/keys/{key_id}` | session + CSRF | revoke one |

*Backups and MCP.*

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/backup` | bearer, admin | take a snapshot now |
| GET | `/backup/list` | bearer, admin | every snapshot, newest first |
| POST | `/backup/restore` | bearer, admin | dry run unless `?confirm=true` |
| DELETE | `/backup/{backup_id}` | bearer, admin | delete a snapshot |
| GET/POST | `/mcp` | bearer | see [MCP](#mcp); 501 unless `T1_MCP_ENABLED=1` |

*Web search and HyperLink on the web.*

| Method | Path | Auth | Notes |
|---|---|---|---|
| POST | `/web/v2/summarise` | bearer | the same as `/web/v2/summarize` |
| GET | `/`, `/index.html`, `/web/app.js`, `/web/app.css`, `/web/icon.svg` | none, **this machine and the tailnet only** | [HyperLink on the web](#hyperlink-on-the-web-0726post1), on the API port since 0.72.6.post3; any other caller gets a 404 |

### Web search

The config grammar, in one line:

```
/web/v2/config/s1?=k|s2?:=duckduckgo|s3?:={key}?[brave]
```

* `|` divides the directives.
* `?` marks a setting.
* `=k` **keeps** the current value.
* `?:=` — a colon before the `=` — **sets** it.
* `?[...]` after a value is a hint; on `s3` it is the key's provider, or
  `auto` to work it out from the key itself.

The one thing to know: `s2?=google` does **not** set the engine to
Google. Without the colon `=` is a keep, and `k` is the only value a
keep takes. Silently discarding the `google` would leave you configured
for DuckDuckGo and certain you were on Google, so that form is refused
by name with the correct spelling in the message. It is the whole reason
the colon is in the grammar.

| Setting | What it chooses | Values |
|---|---|---|
| `s1` | which installed browser family to present as | `firefox`, `chromium`, `auto`, `none` |
| `s2` | the engine | `duckduckgo`, `google`, `wikipedia`, `allowlist` |
| `s3` | an API key, for people who have one | the key, `off` to go back to keyless |

`s2?:=allowlist` means **no engine is contacted at all** — only the
sites the deployment has allowed. That is a different promise from an
engine with a filter on the end, and it is the point for a deployment
that must not leak its queries.

Neither documented form is a URL in the ordinary sense: everything after
the first `?` is the query string as far as HTTP is concerned, so
`config/s1?=k|s2?:=x` arrives as a path of `config/s1` and a query of
`=k|s2?:=x`. Both are read from the raw query string and rejoined. The
ordinary `?q=cats&depth=2` works too, because no client library will
build a nameless query parameter for you.

The API key arrives in the URL, which is the one part of a request that
the access log, the error handler and the audit trail all record by
default. It is redacted on the way into all three — by the grammar, not
by comparison against a stored value, because a *refused* config string
still carried a key and at that moment there is nothing to compare it
to. No response ever contains it.

### Web search v2

`/web/v1` was removed in HyperNix 0.73.0 (deprecated since T1
v1.1.26.10.1.0). Every route it had is under `/web/v2` now — search,
`summarize`, `config` and `ai/config` — and a request to the old path is
answered `410 Gone` with `details.successor` naming the new one. Search:

```
/web/v2/I?=query&q?=depth&mx?=maxitems&sq?=#&&kpd?=true
```

* `q` is the depth (result pages), `mx` the most results, `sq` how many
  of the top-ranked sites to read and summarise (`sq?=1` reads only the
  first), `kpd` whether to keep the search and the sites' text.
* `&&` separates the `?=` parameters from the flag after them; it reads
  as one separator. `?q=cats&depth=2&max=10&read=1&keep=true` works too.

Five settings in `web.json`, set with `hypernix-t1 config web --set
NAME=VALUE` (`--json`, `--reset`):

| Setting | Meaning | Default |
|---|---|---|
| `store_enabled` | keep searches at all (AI search storage) | `false` |
| `store_format` | `jsonl` or `parquet` (needs pyarrow; else JSONL, said so) | `jsonl` |
| `max_items` | most results `mx` may ask for (1–100) | 20 |
| `max_read_sites` | most sites `sq` may read (1–20) | 5 |
| `ai_config` | who may let a model change settings: `off`, `partial`, `admin` | `partial` |

`GET`/`POST /web/v2/ai/config` lets a model read them and, with partial
admin, change the less risky three (`store_format`, `max_items`,
`max_read_sites`); turning storage on needs a full admin. The model's
`web_search` tool uses v2, and `web_settings` / `web_settings_set`
expose this endpoint.

### Code sandboxes

`/code` runs code on this server, in sandboxes. It is **off** unless the
person running the server sets `T1_CODE_SANDBOX=1`; until then the reads
say how to turn it on and everything that would run code is a `403`.
Creating a sandbox or running code needs an admin key or a key with
`write` — running code is a shell with extra steps, and a read-only token
is not a shell.

The permissions use the web search grammar above, with three additions:
`;` divides as well as `|`, a clause may follow `perms` directly, and
`s1=?` reads a setting.

```
/code/create/sandbox/perms/s2?:=on|s3?:=120
/code/create/sandbox/perms|s1=?;s2?:=on
```

| Setting | Name | Values | Default |
|---|---|---|---|
| `s1` | `execute` | `on`, `off` | on |
| `s2` | `network` | `off`, `on` | off |
| `s3` | `timeout` | 1–600 seconds | 30 |
| `s4` | `languages` | `python`, `bash`, `sh`, `node`, `fish`, or `all` | python, bash |
| `s5` | `disk` | 1–4096 MB per sandbox | 64 |
| `s6` | `memory` | 32–65536 MB per run | 512 |
| `s7` | `ttl` | 1–1440 minutes an idle sandbox is kept | 60 |

The names work in place of the numbers (`network?:=on`). `s1=` reads as
well as `s1=?`: a `?` that ends a URL is dropped by HTTP along with the
empty query after it, so `perms|s2=?` arrives as `perms|s2=`. `s2=on` —
an `=` with neither `?` nor colon — is refused with the right spelling in
the message, for the reason `s2?=google` is: it reads like a change, and
guessing either way would leave somebody wrong about whether their
sandbox has a network. A request that only reads is open to any
credential; one that changes something needs an admin key. Changes are
all or nothing, and are the server's until it restarts, like the web
search settings.

What a run gets:

* **No shell.** The code is written to a file and its interpreter is
  started with an argv list.
* **A minimal environment** — `PATH`, `HOME` (the sandbox), `LANG`,
  `TMPDIR` — so no API key the server holds reaches the code.
* **Paths inside the sandbox**, symlinks included, checked by noodle's
  `ToolContext`.
* **Limits set before the interpreter starts:** memory by `RLIMIT_DATA`
  (`RLIMIT_AS` stops Node from starting at all — V8 reserves gigabytes of
  address space it never uses), file size by `RLIMIT_FSIZE`, CPU by
  `RLIMIT_CPU`, and the whole process group killed at the timeout.
  Output past 200 000 characters a stream is cut, and marked `truncated`.
* **Network off** is a new network namespace (`unshare -rn`). Where that
  is not available — macOS, Windows, a kernel without user namespaces —
  a run with the network off is **refused**, not run with the network on.
  `s2?:=on` is how an admin accepts that. `GET /code` says which this
  machine is (`network_isolation`).

It is a boundary for code that is wrong, not for code that is hostile: a
sandbox is not a VM or a container, and code in one runs as the server's
user and can read what that user can read outside it. That is why it is
off by default. Sandboxes live in `T1_CODE_SANDBOX_DIR` (a temporary
folder by default); a caller may hold eight, another caller's sandbox is
a `404`, and every run is audited before it starts.

#### git, search and import (0.72.8a3)

| Route | What it does | Needs |
|---|---|---|
| `POST /code/sandbox/{id}/git` | `{"op": "status"}`, and `diff`, `log`, `show`, `branch`, `init`, `add`, `commit`, `checkout`, `restore`, `clone` | reading ops: any caller who may read the sandbox; the rest: admin or `write` |
| `GET /code/sandbox/{id}/search?q=&glob=&regex=` | lines containing `q` in the sandbox's text files | read |
| `POST /code/sandbox/{id}/import` | `{"file_id": "...", "path": "data/qa.jsonl"}` copies one of your HyperLink attachments in | admin or `write` |

```bash
curl -s -X POST "$T1/code/sandbox/$BOX/git" -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"op": "clone", "url": "https://github.com/owner/repo.git"}'
curl -s -X POST "$T1/code/sandbox/$BOX/git" -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"op": "commit", "message": "first", "all": true}'
```

Each op is a fixed argv run in the sandbox's folder, and git is told not
to run anything it finds there: hooks and `core.fsmonitor` are off, no
configuration but the repository's own is read, nothing waits for a
password, and a repository whose `.git/config` sets anything but the
ordinary settings (a filter, `textconv`, an `include`…), or whose git data
is outside the sandbox, is refused with a `403`. Only
`https://` is spoken: no `file://`, `ssh` or `ext::`. Cloning needs the
sandbox's network (`s2`). Paths are checked to stay in the sandbox and
refs to be refs. Every op that changes something is audited, and the
file list leaves out `.git`'s insides.

### Several prompts at once

`GET /runner/hyperchat` says whether prompts run side by side or wait in
line. With `T1_HYPERCHAT_MULTI` on, N copies of the model answer N
prompts at once; with it off, prompts wait in the order they arrived and
a client can ask how many are ahead of it.

Instances get two cores each and the machine keeps one for itself —
`(cores - 1) // 2`, capped at eight. The reserved core is not a rounding
convenience: llama.cpp takes every core it is given, and with all of
them spoken for, the process that has to accept the *next* request does
not get scheduled. A machine too small for two instances runs the queue
instead, which is a real answer rather than a degraded one.

| Setting | Default | What it does |
|---|---|---|
| `T1_HYPERCHAT_MULTI` | off | several instances at once |
| `T1_HYPERCHAT_INSTANCES` | `0` | how many; `0` is as many as the cores allow. A number here only ever lowers that |
| `T1_HYPERCHAT_MAX_QUEUED` | `256` | prompts allowed to pile up before new ones are refused |
| `T1_HYPERLINK_DEFAULT_PROMPT` | on | HyperLink's default system prompt on this backend (below) |
| `T1_HYPERLINK_TEACH_TOOLS` | on | Teach the written tool-call format in the system prompt; `runner` for the built-in runner only, `0` never |
| `T1_DEFAULT_MODEL` | `hypernix.3-mini` | What `hypernix-t1 runner start` loads when no model is named; empty turns the default off |
| `T1_WEB_ENABLED` | on | Host HyperLink on the web (below) |
| `T1_WEB_PORT` | `37965` | Its port; `0` turns it off |

#### Tools in a HyperLink chat (0.72.6.rc3)

A HyperLink model is offered three kinds of tool, on both `/chat` and
`/chat/stream`, each with its own switch:

| Tools | Offered when |
|---|---|
| The T1 API: status, version, hardware, uptime, the runner and its queue, models, web search and summaries, memories (read) | The caller has a credential (a device token or a key). They run with that credential, so they can never do more than the person could by hand. Loading and unloading models are offered only to a caller with `write` or admin. |
| `update_memory`, `read_memory` | The person's Auto-memory setting is on (the default) |
| noodle's workspace: files, archives, commands | The person turned on "Let the model use its workspace" **and** the server has `T1_NOODLE_ENABLED` |

Before rc3 the first two waited on both switches in the last row, which
are off by default. The streaming route, which the app uses, offered no
tools at all. So on a default server the model truthfully said it had
none.

On the streaming route, ordinary answers still arrive as they are
written. A tool call the model writes as text (`<tool_call>…`) is held
back rather than shown. Each tool it runs is announced in a
`{"type": "tool", "tool", "ok", "summary"}` frame, and the rounds are
kept in the reply's `metadata.tool_rounds`, as on `/chat`. On the
built-in runner, the tool format is added to the one system message,
after the person's instructions. It is never sent as a second system
message, which some backends drop.

**0.72.6.post1.** Three more things stopped a local model calling a tool,
and each is fixed:

- **The format is taught on every backend**, not only the built-in
  runner. On LM Studio the tools went only in the `tools` field, and a
  model whose chat template drops it (Gemma's does) never learned there
  were any. `T1_HYPERLINK_TEACH_TOOLS=0` turns this off, and `=runner`
  restores the old behaviour.
- **More conventions are read.** Besides `<tool_call>`, `<|python_tag|>`,
  `[TOOL_CALLS]` and fenced JSON, the loop reads LM Studio's
  `[TOOL_REQUEST]…[END_TOOL_REQUEST]`, Gemma's
  `<start_function_call>call:name{…}` and `<|tool_call>`, a fenced
  `tool_code` block or a bare `name(arg=…)` reply, Llama's `<function=name>{…}`,
  DeepSeek's `<｜tool▁call▁begin｜>` markers, and a JSON call written after
  a sentence. Python-style calls are read with `ast` and `literal_eval`,
  never run, and only for tools that were offered.
- **A backend that refuses `tools` no longer fails the message.**
  llama-server without `--jinja` rejects the field. That round is
  retried without it, and the rest of the turn uses the taught text
  convention, with tool results written back as `<tool_response>` turns.

#### The default system prompt (0.72.6.rc2)

When a HyperLink reply comes from this server's own runner, which is
where hyperchat serves prompts, a five-paragraph default system prompt
goes first. It tells the model:
- that it runs on the person's own computer, reached from their phone
  through HyperLink, and should not claim to be a hosted assistant;
- today's date;
- that its reply is read on a phone, sometimes aloud, so it should lead
  with the answer and keep Markdown and tables narrow;
- to be accurate before agreeable, and never to invent output,
  citations or file contents;
- to use a tool only when one is offered, and to report what it
  returned;
- that the person's own instructions follow and win where they differ.

LM Studio replies do not get it, because LM Studio's own preset already
speaks for the model there.

It sits *under* everything the person wrote. The composed system
message is, in order: the default, who the person is, their own system
prompt, the conversation's prompt, then their memories. A model follows
the later instruction when two conflict, so the person's settings
override it without having to argue with it. It is composed per turn
and never stored in the chat, so changing it never rewrites history.
The text is `hypernix.hyperlink.default_prompt.DEFAULT_PROMPT`, and
`T1_HYPERLINK_DEFAULT_PROMPT=0` turns it off.

#### HyperLink on the web (0.72.6.post1)

While the T1 API runs, it also hosts HyperLink as a website on port
**37965**: `http://127.0.0.1:37965` on the machine, and
`http://<its Tailscale address>:37965` from your other devices on the
tailnet. Since 0.72.6.post3 the same page is also at `/` on the API's
own port (`http://127.0.0.1:8000/`), for the same callers. It never listens on the LAN, and it notices a tailnet that
comes up after the server has started.

The site does most of what the app does: chats with streamed replies and
the tools the model ran, the model picker, the runner (load, unload,
move from LM Studio), memories, and settings. It is dark and fits a
phone. It shares the API's origin, so it signs in as any client does:
with no key where trusted-network mode allows that origin, otherwise
with a HyperLink pairing code or a key, which that browser keeps.

`T1_WEB_ENABLED=0` or `T1_WEB_PORT=0` turns it off. The page is served
from a fixed list of files with a strict content security policy,
and every other path is the T1 API itself.

If it does not open (0.72.6.post2):

- Nothing on either port, not even an error: check `hypernix-t1
  version`. If it says `hypernix 0.72.6`, the server runs a HyperNix
  from before the site existed, usually because `pip install -U` went to
  your shell's Python rather than the server's private venv (the "runs
  as" line). `hypernix-t1 upgrade` upgrades the right one and restarts.
- Before 0.72.6.post3, `http://127.0.0.1:<T1_PORT>/` answered 404: the
  site was only on port 37965. It now answers on both.
- `hypernix-t1 status` lists each address the site is on and whether
  the page answers there. Starting the server prints the same addresses
  in `hypernix-t1 logs`.
- From another device, use the Tailscale address `status` prints. The
  site is never on the LAN address, so `http://192.168.x.x:37965` is
  refused by design.
- No Tailscale address listed: before 0.72.6.post2 the site found the
  tailnet only through `tailscale` on PATH or psutil, which a systemd
  unit or the Mac App Store Tailscale often lacks. Upgrade; it now also
  asks the kernel for the route to Tailscale's own address.
- A message with no reply now shows why, in red. "No LM Studio server
  answering" means nothing is serving a model: load one from the Runner
  tab, or start LM Studio's server.

#### Datasets, code sessions and Markdown (0.72.8a3)

**Parts of datasets.** Attach a JSONL, JSON, Parquet, CSV/TSV, Arrow,
text or Markdown file and the model is given an excerpt of it with your
message: the first 20 rows, or the whole file when it is small. To
choose the part, send a `datasets` entry with the message (the web page's
▤ button on an attachment builds one and previews it):

```json
{"content": "Which answers are wrong?",
 "attachment_ids": ["file_2a93..."],
 "datasets": [{"file_id": "file_2a93...", "rows": "100-150", "columns": ["question", "answer"],
               "query": "re:^Why", "sample": 0, "style": "table", "max_chars": 12000}]}
```

| Field | Means |
|---|---|
| `rows` | `0-20`, `100-` (to the end), `5`, or `-10` (the last ten) |
| `columns` | only these columns |
| `query` | only rows (or lines) containing this; `re:<pattern>` for a regex. In a Markdown file with no `rows`, the section under the heading that matches |
| `sample` | a repeatable random sample (`seed`) of this many rows instead of a range |
| `style` | `auto`, `jsonl`, `table` or `text` |
| `max_chars` | 500–100 000; the excerpt says when it was cut |

`POST /hyperlink/datasets/preview` takes the same object and answers
with exactly the text the model would get, `rows_shown`, `rows_total`
(when known) and `columns`. The choice is kept with the message, so a
regenerate builds the same context.

**Code sessions.** `code_sandbox_id` on a chat request ties the
conversation to a [`/code` sandbox](#code-sandboxes). The model gets
tools for exactly that sandbox: `code_list_files`, `code_read_file` (by
line range), `code_search` and `code_git` for anyone who may read it,
and `code_write_file`, `code_edit_file` (replace one exact occurrence)
and `code_run` (when `s1` allows running) for a caller with `write` or
admin. They go through the same store as the routes, so the sandbox's
permissions and budgets bind the model exactly as they bind a person.
The web page's **Code** tab makes and edits sandboxes, runs files,
searches, copies attachments in, and does git, and its checkbox (or
*Chat about it*) binds the sandbox to the chat.

**Markdown.** Replies on the web are rendered as CommonMark, GitHub
Flavored Markdown (tables, task lists, strikethrough, autolinks,
footnotes) and Markdown Extra (heading ids and classes, definition
lists, abbreviations, fenced-code attributes) by `web/markdown.js`, which
escapes everything first: raw HTML is shown as text apart from a few
attribute-free inline tags (`kbd`, `sup`, `sub`, `mark`, ...), and links
are only `http`, `https`, `mailto` or relative. The iOS app renders the
same block types.

#### Images on the runner (0.72.7)

A model takes images on the runner when it is loaded with its vision
projector. `POST /runner/load` finds an `mmproj-*.gguf` beside the model
(or beside the file a link points at) and passes it to llama-server as
`--mmproj`; `"mmproj": "/path/to/mmproj.gguf"` names one, `"mmproj": ""`
loads none. `/runner/status` reports `mmproj` and `supports_images`.

Images are re-encoded to PNG (with transparency) or JPEG before they
reach the model, since llama.cpp cannot decode WebP. `/inference/chat`
and `/inference/chat/stream` accept OpenAI-style content parts
(`[{"type": "text", ...}, {"type": "image_url", "image_url": {"url":
"data:image/...;base64,..."}}]`); for a runner model without a
projector they answer 400, naming the missing `--mmproj`. HyperLink chat
instead replaces the picture with a note and still answers.

#### Moving a model out of LM Studio (0.72.6.post1)

| Route | What it does |
| --- | --- |
| `GET /runner/adopt` | Whether this caller may move LM Studio's model onto the runner (`allowed`, `why`), whether there is one to move (`available`), and what LM Studio has loaded |
| `POST /runner/adopt` | `{"model_id"?, "backend"?, "gpu_layers"?, "context_length"?}`. Unloads the model from LM Studio and loads the same GGUF on the runner. If the runner cannot load it, it goes back into LM Studio, and the refusal says whether that worked |

Only admins, and callers on this machine or its tailnet, may move a
model: the move ejects another application's model. The file is found
with `lms ls --json` when LM Studio's `lms` command is installed, and
otherwise by matching the model id against LM Studio's models folder. A
match that is not unique is refused, with the candidates listed.


#### Maintenance and diagnostics (T1 1.2.26.12.0.1)

Every route needs a HyperLink key (any paired device) and `hyperlink_enabled`.

| Route | Who | What it does |
| --- | --- | --- |
| `GET /maintenance/ping` | any device | `{pong, server_time, t1_version, version, uptime_seconds, pending[], request_id}`. A cheap authenticated liveness check; `pending` lists scheduled timers |
| `GET /maintenance/reboot-timer` | any device | `{kind, timer, action, available, unavailable_reason, last_result, request_id}`. `timer` is `null` or `{kind, due_at, seconds_remaining, reason, scheduled_by, scheduled_at}` |
| `POST /maintenance/reboot-timer?confirm=true` | admin | `{"delay_seconds": 10–86400, "reason"?}`. Restarts the T1 server process when the timer fires. Scheduling again replaces the pending timer |
| `DELETE /maintenance/reboot-timer?confirm=true` | admin | Cancels it; 404 when nothing is scheduled |
| `GET/POST/DELETE /maintenance/update-timer` | as above | Same shapes. When it fires, runs `pip install --upgrade hypernix` with the server's own interpreter and restarts only if pip succeeded. Refused (409 `CONFLICT`) on an editable install |
| `GET /util/get-connections` | operator | `{clients[], devices[], generations[], in_flight, window_seconds}`. Clients seen in the last 15 minutes (address, key label, request count, last path), paired devices' last activity, and replies being written now |
| `GET /util/debug/log?limit=&level=&after=` | admin | `{entries[], capacity, last_seq}`. The last 500 log records from the `hypernix` and `uvicorn` loggers, kept in memory. Poll with `after=last_seq` to tail |

"Reboot" restarts the server process (`os.execv` of the same command
line), not the computer. Timers live in memory, so restarting the
server cancels them. POST and DELETE need `?confirm=true` like the other
destructive routes, and answer 409 `CONFIRMATION_REQUIRED` without it.

## Trusted network mode

Off by default, and that default is the whole feature. A private address
is not consent: nothing is keyless until an administrator says so, with
`T1_TRUSTED_NETWORK=1` or `install-t1.sh --trusted-network`.

```bash
T1_TRUSTED_NETWORK=1                 # loopback + LAN + tailnet, keyless
T1_TRUSTED_NETWORK_LAN=1             # narrow it: 0 for tailnet-only
T1_TRUSTED_NETWORK_TAILNET=1
T1_TRUSTED_NETWORK_PARTIAL_ADMIN=0   # a second, separate opt-in
```

`hypernix.system.nettrust` classifies each connection as `loopback`,
`tailnet`, `lan` or `public`. The LAN ranges are enumerated explicitly
rather than taken from `ipaddress.is_private`, which is far broader than
RFC 1918 — it is true for the documentation ranges (192.0.2/24,
198.51.100/24, 203.0.113/24), for `0.0.0.0/8`, and for benchmarking and
reserved space. Treating all of that as "the LAN" would have granted
keyless access to addresses nobody would call local.

Three boundaries this mode never crosses:

**A public origin is never keyless.** `TrustPolicy.allows_keyless`
refuses `PUBLIC` before the configuration is consulted, so a hand-built
policy cannot express it either.

**A same-host reverse proxy cannot launder a caller.** nginx or caddy in
front of this process makes every request in the world arrive from
`127.0.0.1` — the *most* trusted level. An unverifiable `X-Forwarded-For`
therefore collapses the origin to public: set `T1_TRUSTED_PROXIES` before
enabling any of this. Failing closed here is what stops an operator
publishing a sofa-only server to the internet while believing otherwise.

**A bad key is not "no key".** The keyless path runs only when a request
brings no credential at all. If a rejected key fell through to it,
revoking a key would stop working from the LAN — the opposite of what
revoking means.

Partial admin never grants the `ADMIN` scope. A keyless caller gets
`READ`, plus `WRITE` when partial admin is on, so every endpoint that
checks for admin the ordinary way stays unreachable without a key. The
one surface that consults it directly is [Training](#training).

## Training

`hypernix.training.monitor` — a training run is the longest-lived and
least observable thing this package starts. It goes for hours, it is
usually launched over a connection that will not survive it, and reading
a log was the only way to know how it was going.

Two halves, deliberately separate. `ProgressReporter` is written *by* the
trainer: one atomic rewrite of a small JSON file per update, no lock and
no append, because the reader is a web request that can arrive halfway
through an epoch and a half-written status is worse than a stale one.
`TrainingMonitor` is read by everything else, and merges the file with
the actual process state — a crashed trainer leaves a record still saying
`running`, and believing it shows a healthy run that has not existed
since Tuesday. That case is reported as `stale`, with the last update's
age in `error`.

Nothing has to be wired up by the caller. `hypernix-t1 launch-script`
exports `HNX_RUN_ID` and `HNX_LOG_PATH`, and `train()` reads them, so a
detached run appears on its own:

```bash
hypernix-t1 launch-script ./train.py --name qwen-sft --detach
hypernix-t1 training                 # every run
hypernix-t1 training --show qwen-sft # one, in full
hypernix-t1 training --stop qwen-sft # SIGTERM, so it can checkpoint
```

The CLI takes no key. Its controls signal processes the invoking user
already owns and its records are files that user can already read, so
the access control is the filesystem's — the same one that decided
whether the command could run at all. Credentials are for the network,
and that path is the API below.

### Who may call the endpoints

| | admin key | trusted mode | + partial admin | public |
|---|---|---|---|---|
| read runs, logs, checkpoints, resources | ✅ | ✅ | ✅ | ❌ |
| stop / pause / resume | ✅ | ❌ | ✅ | ❌ |

Two tiers because the destructive half earns a second opt-in: killing six
hours of training is not something a device that presented no credential
gets to do because it happens to be on the same wifi. A public origin
never qualifies for either, whatever the configuration says —
`TrustPolicy.allows_keyless` refuses `PUBLIC` before the policy is
consulted. Every control is audited under `admin`, the same category as
rotating a key.

Presenting an ordinary read key does not lose you access you would have
had keyless from the same address; the stronger of the two decides.

### Two things worth saying out loud

**Pausing does not free the card.** `pause` is SIGSTOP, which freezes the
process with its GPU allocations intact. That is what makes `resume`
instant, and it is also why the card does not become available to
anything else. Both the API's `note` and the CLI say so, because it is
the thing people assume the opposite of.

**Stop is terminate, not kill.** A trainer that handles SIGTERM gets to
write a final checkpoint. Stopping a *paused* run sends SIGCONT first — a
stopped process cannot handle SIGTERM, so without it "stop" reports
success and leaves the run frozen forever. Stopping a run that has
already ended is a `409`, not a rewrite: overwriting `finished` with
`stopped` would leave the history saying an operator killed a job that in
fact completed.

`progress` and `eta_seconds` are `null` rather than `0` whenever they are
unknown — no declared schedule for the first, a run that is no longer
going for the second. A bar at 0% for a job two hours in, or `eta 6s` for
a trainer that died an hour ago, are both lies a dashboard tells
confidently.

## Configuration

See [`examples/t1api/.env.example`](../examples/t1api/.env.example) for
every variable, with a note on why each one matters. Each maps 1:1 to a
`T1APIConfig` field.

Nothing under `T1APIConfig.public_dict()` (what `GET /config` returns) can
leak a secret: it is an explicit allowlist, not "everything except a
blocklist", specifically so a newly-added secret field cannot quietly
start being served. `GET /status` reports which secrets are *set* —
booleans only, never values.

Setting `T1_ENVIRONMENT=production` additionally makes the configuration
**validated rather than assumed** — see
[Production deployment](#production-deployment).

T1 v1.0.26.8.0.1 added:

| Variable | Default | |
|---|---|---|
| `T1_LMSTUDIO_ENABLED` | `1` | the LM Studio bridge |
| `T1_LMSTUDIO_URL` | — | where LM Studio is; plaintext non-loopback is a production error |
| `T1_LMSTUDIO_API_KEY` | — | secret; reported as set/unset only |
| `T1_LMSTUDIO_DISCOVERY` | `0` | allow admin-triggered tailnet sweeps |
| `T1_LMSTUDIO_TIMEOUT` | `300` | read timeout, seconds |
| `T1_HYPERLINK_ENABLED` | `1` | the phone-facing surface |
| `T1_HYPERLINK_SHELL` | `0` | let paired phones run shell commands here (see below) |
| `T1_HYPERLINK_SHELL_TIMEOUT` | `60` | seconds before a shell command's process group is killed |
| `T1_HYPERLINK_SHELL_ROOT` | home directory | a shell command's working directory must be inside this directory |
| `T1_CODE_SANDBOX` | `0` | run code in sandboxes over `/code` (see Code sandboxes) |
| `T1_CODE_SANDBOX_DIR` | a temporary folder | where sandboxes live; only folders named like a sandbox are ever removed |
| `T1_SERVER_DESCRIPTION` | — | 0.72.6: shown by `GET /server/info` (`waiter serv -Y`) |
| `T1_SERVER_OWNER` | — | 0.72.6: who runs this server, for `/server/info` |
| `T1_SERVER_URL` | `T1_HYPERLINK_PUBLIC_URL` | 0.72.6: this server's public address, for `/server/info` |
| `T1_HYPERLINK_PUBLIC_URL` | — | a reverse proxy / tunnel address; ranked first |
| `T1_HYPERLINK_PORT` | `8000` | the port advertised to clients |
| `T1_HYPERLINK_FILES_DIR` | `~/.hypernix/hyperlink/files` | attachment blobs |
| `T1_HYPERLINK_MAX_UPLOAD_BYTES` | `67108864` | enforced on bytes read, not `Content-Length` |
| `T1_HYPERLINK_IMAGE_COMPRESS` | `1` | convert uploaded images to WebP (SVG: sanitized) on arrival; `0` stores them as sent |
| `T1_HYPERLINK_PAIRING_TTL` | `600` | how long a pairing code lives |
| `T1_HF_TOKEN` / `HF_TOKEN` | — | secret; for resolving gated repositories |

T1 v1.0.26.8.1.1 adds:

| Variable | Default | |
|---|---|---|
| `T1_BOOTSTRAP_KEY` | `1` | mint a local-only three-day admin key on a first start with an empty key store. `0` on a server that is provisioned some other way. |
| `T1_BILLING_KEY_POLICY` | `allow` | `allow` \| `deny` \| `separate` — whether a [T2P key](#billing-keys-t2p-and-refusing-them) may pay for its own request, must not, or must hand payment to a distinct key in `X-Payment-Key`. |
| `T1_PAYMENT_URL` | — | where a `deny`/`separate` server sends a caller instead. Returned in the refusal, so the error is actionable. |
| `T1_KEYMASTER_DIR` | `~/.hypernix/keymaster` | the key store. `gkey` reads the same variable, so a server and the tool that mints its keys cannot disagree about where keys live. |

Everything else the server reads. The feature switches are off unless
their row says otherwise.

| Variable | Default | |
|---|---|---|
| `T1_DB_PATH` | `~/.hypernix/t1api/t1api.sqlite3` | the SQLite file; `T1_DATABASE_URL` wins over it (see [PostgreSQL](#postgresql)) |
| `T1_MOUNT_PREFIX` | — | serve under a path prefix. HyperLink on the web is then only on its own port, since the page calls the API at its root. |
| `T1_EXPOSE_DOCS` | `1` | `/docs`, `/redoc` and `/openapi.json` |
| `T1_CORS_ALLOW_ORIGINS` | — | comma-separated; `*` is a production error |
| `T1_DEFAULT_PLAN` | `free` | the plan a key without an assignment gets |
| `T1_ROUTING_POLICY_PATH` | — | a routing-policy file for the [quota cascade](#model-routing--quota-cascade) |
| `T1_TOKEN_DEFAULT_TTL` | `3600` | seconds a scoped token from `POST /auth/token` lives |
| `T1_AUDIT_ENABLED` | `1` | the [audit log](#audit-log) |
| `T1_RATE_LIMIT_ENABLED` | `1` | [rate limiting](#rate-limiting) |
| `T1_RATE_LIMIT_RULES` | built-in rules | JSON, a list of rules or `{"rules": [...]}`; empty means the defaults, never "unlimited" |
| `T1_NETWORK_POLICY_ENABLED` | `1` | the [network policy](#network-policy) |
| `T1_TRUSTED_NETWORK_TAILNET_VERIFY` | `1` | ask tailscaled whether a 100.x peer really is one; `0` trusts the address range itself |
| `T1_TLS_CA_CERTS` | — | CA bundle for client certificates ([TLS and mTLS](#tls-and-mtls)) |
| `T1_MTLS_REQUIRE_CLIENT_CERT` | `0` | refuse a connection without a client certificate |
| `T1_MTLS_BEHIND_PROXY` | `0` | read the client certificate from a trusted proxy's headers |
| `T1_MTLS_ALLOWED_SUBJECTS` / `T1_MTLS_ALLOWED_FINGERPRINTS` | — | comma-separated allowlists |
| `T1_MAX_TRANSFER_BYTES` | `268435456` | the largest module a [remote deployment](#remote-multi-server-deployment) moves |
| `T1_ALLOW_PRIVATE_DEPLOY_TARGETS` | `0` | let a deployment push to private addresses |
| `T1_MODULE_STORAGE_DIR` | — | where uploaded modules are kept |
| `T1_HOST_ID` / `T1_SERVER_ID` | — | this deployment's issued Host ID and V1 Server ID |
| `T1_RUNNER_PORT` | `8781` | the llama.cpp server the built-in runner owns (not 8080, where somebody's own llama-server usually is) |
| `T1_RUNNER_SWITCH_PERM` | `0` | the access level that may load and unload models without being an admin; `0` means only admins and partial admins |
| `T1_HF_DOWNLOADS_ENABLED` | `1` | `POST /hyperlink/models/download` |
| `T1_HF_DOWNLOAD_DIR` | `~/.hypernix/models` | where it downloads to (`install-t1.sh` sets `<T1_CONFIG_DIR>/models`, so downloads land in the server's own folder as real files, which sync never touches) |
| `T1_MODELS_SOURCE` | `~/.hypernix/models` | the shared folder [model sync](#model-sync) mirrors; must be neither `T1_MODELS_DIR` nor inside it |
| `T1_MODEL_SYNC` | `0` (`1` in new configs) | mirror the shared folder into `T1_MODELS_DIR` by symlink and serve from it |
| `T1_MODELS_DIR` | `<T1_CONFIG_DIR>/models` | this server's own models folder, `~/.hypernix/t1api/models` |
| `T1_BACKUP_DIR` | `~/.hypernix/t1api/backups` | [snapshots](#backup-and-restore) |
| `T1_BACKUP_MAX_COUNT` | `20` | how many are kept |
| `T1_MCP_ENABLED` | `0` | [MCP](#mcp) |
| `T1_NOODLE_ALLOW_EXECUTE` | `0` | let noodle run what it writes, not only write it |
| `T1_NOODLE_WEB_SEARCH` | `1` | noodle's web search tool |
| `T1_NOODLE_MEMORY` | `0` | noodle's memory tool |
| `T1_NOODLE_WORKSPACE_DIR` | `~/.hypernix/noodle` | one directory per owner, which it cannot leave |
| `T1_NOODLE_EXECUTE_TIMEOUT` | `60` | seconds a command may run |
| `T1_ACCOUNTS_ENABLED` | `0` | [web accounts](#web-accounts) |
| `T1_ACCOUNTS_MODE` | `local` | `local`, `tailscale`, `site` or `cloudflare` |
| `T1_ACCOUNTS_PUBLIC_URL` | — | the public address for `site` and `cloudflare` |
| `T1_ACCOUNTS_ORIGINS` | — | more origins the forms accept, comma-separated |
| `T1_ACCOUNTS_REGISTRATION` | `closed` | `open`, `invite`, `first-user` or `closed` |
| `T1_ACCOUNTS_INVITE_CODES` | — | comma-separated, for `invite` |
| `T1_ACCOUNTS_DEFAULT_PERMISSIONS` | `read,write` | the scopes of keys an account mints: `read`, `write`, `plugin`, `service`; never `admin` |

Read by the tools around the server rather than the server itself:

| Variable | Default | |
|---|---|---|
| `T1_CONFIG_DIR` | `~/.hypernix/t1api` | where `hypernix-t1`, the runner and chat CLIs, hyped-pro and the training monitor find the server's `.env` |
| `T1_HOST` / `T1_PORT` | `127.0.0.1` / `8000` | the address `hypernix-t1` starts the server on, and the one the CLIs connect to |
| `T1_START_TIMEOUT` | `45` | seconds `hypernix-t1 start` waits for `/health` |
| `T1_URL` | from `T1_HOST`/`T1_PORT` | the server `hypernix-t1 chat` and `built-in-runner` talk to |
| `T1_ADMIN_KEY` | the `.env`'s `T1_ADMIN_KEY` or `T1_BOOTSTRAP_ADMIN_KEY` | the key `hypernix-t1 built-in-runner` uses |
| `T1_ADMIN_PASSWORD` | the `.env`'s `T1_T2_ADMIN_PASSWORD` | what `hypernix-t1 launch-script` checks |

## Security

- API keys/tokens are never logged. The exception-handling path logs the
  error *code*, not the credential.
- `GET /config` is an allowlist (see above).
- Scoped tokens can only narrow a key's scopes, never widen them.
- Admin operations (`/auth/t1/admin/rotate`, server trust promotion,
  billing mint/add-balance) require the *requester* to already hold
  `KeyType.ADMIN` + `KeyScope.ADMIN` — checked before anything else runs.
- **SSRF guard** (`t1api.security.validate_remote_address`): only
  `http`/`https` schemes are ever accepted; the cloud-metadata SSRF target
  (`169.254.169.254`) is always rejected; private/loopback/link-local
  addresses require explicit `allow_private=True` (surfaced as
  `allow_private_address` on server registration, `allow_private` on
  remote module source registration) — the knob a Tailscale/local
  deployment needs, without silently allowing SSRF for everyone else.
- **Path-traversal guard** (`t1api.security.sanitize_module_path`): every
  local module upload resolves its filename against a fixed storage
  directory and rejects anything that would escape it.
- **No code execution**: the module system never imports, executes, or
  interprets anything it stores — see the module docstring in
  `t1api/modules.py`.
- **Server trust gating**: `ServerRegistry.require_trusted()` blocks
  module sync to any server that isn't `trusted`/`local` — a fresh
  registration is always `untrusted` until an admin promotes it.
- **mTLS** — direct or proxy-terminated, with the trusted-proxy check that
  keeps forwarded headers from being forgeable. See
  [TLS and mTLS](#tls-and-mtls).
- **IP allow/blocklists** with an explicit unlisted-client posture. See
  [Network policy](#network-policy).
- **Rate limiting** in middleware, before the handler, with per-key,
  per-IP, per-endpoint rules and operator-forced ceilings. See
  [Rate limiting](#rate-limiting).
- **Audit logging** that is durable, queryable, and scrubs secret-shaped
  fields by name at write time. See [Audit log](#audit-log).
- **Signed module transfer** between servers, checksum-verified on both
  ends, with redirects refused on fetch. See
  [Remote multi-server deployment](#remote-multi-server-deployment).
- **Explicit confirmation** on destructive operations (`?confirm=true`).
- **Production configuration validation** refuses to start an unsafe
  production deployment, listing every problem at once.
- **Internal errors stay on the server.** An unexpected exception is a
  bare 500 with no detail; over [MCP](#mcp) it is an incident id, with
  the traceback in the server's log under that id (0.72.6.post3).
- **Key files stay inside the key store.** Beyond the key-id pattern, the
  normalised path of a key file must be under `T1_KEYMASTER_DIR` before
  it is read, written or deleted (0.72.6.post3).
- **Checkpoints are never unpickled.** Everything HyperNix loads with
  `torch.load` goes through `hypernix.security.safeload`, with
  `weights_only=True`; a file that needs full unpickling is refused unless
  `HYPERNIX_TRUST_PICKLE=1` (0.72.6.post3).
- **HyperLink on the web is loopback and tailnet only**, decided by the
  connection's address, on its own port and on the API's; the LAN gets a
  404. Its page is four fixed files under a strict content security
  policy.
- **Keyless access is opt-in and verified.** Trusted-network mode is off
  by default, a tailnet peer is confirmed with tailscaled rather than
  trusted for its 100.x address, and a keyless caller is never an
  administrator. See [Trusted network mode](#trusted-network-mode).
- Security response headers (`X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`, `Cache-Control: no-store`, and HSTS when TLS is on)
  are applied to every response, including error responses raised from
  middleware.

### Known limitation

**Module blobs are not encrypted at rest.** They are checksummed and
path-sanitized, and the store relies on filesystem permissions — the
systemd unit in `examples/t1api/` confines writes to a single directory
owned by the service user, and the container image runs as a non-root user
with the blob store on its own volume. Everything else that needs
protecting at rest already has it: T1 keys are encrypted by Keymaster,
payment tokens are stored only as SHA-256 hashes, and the waiter's local
config is Fernet-encrypted with `-E`. Encrypting the blob store itself is
the one Beta 3 line item deliberately left open rather than half-done, and
it is listed as such in the [Roadmap](#roadmap).

### Security audit checklist

Before exposing a deployment:
[`wiki/T1-API-Security-Checklist.md`](T1-API-Security-Checklist.md).

## SafeTensors weight integrity module

HyperNix also provides `hypernix.weights_hash` for finished model snapshots. It reads the raw bytes of `.safetensors` files in bounded chunks and does not deserialize or execute model content. The default algorithm is SHA-256; SHA3-256 is also supported. A directory is treated as a complete snapshot, including every sharded `.safetensors` file found recursively in deterministic relative-path order.

```bash
hypernix-weights-hash /path/to/finished-model
hypernix-weights-hash /path/to/finished-model -a sha3-256 -o weights.sha3.json
```

The JSON report records each shard's relative path, size and digest, plus an aggregate digest over the ordered path/digest pairs. Python callers can use `hash_safetensors(path, algorithm="sha256")` or `write_manifest(path, output, algorithm="sha256")`. Generate the manifest after the final save/export has completed; regenerate it after any weight-file change. Verify a received snapshot by computing its report again and comparing the manifest. Keep the expected manifest in a trusted, separately distributed location: an unsigned hash manifest is an integrity check, not publisher authentication, provenance, malware detection, or a substitute for safe loading.

## Roadmap

Matches the spec's own beta breakdown exactly — nothing here is
renumbered or reinterpreted.

| Beta | Scope | Status |
|---|---|---|
| **1** | Core FastAPI server, T1 auth + scoped tokens, model registry, basic per-key/model usage tracking, `/health` `/status` `/models` + auth/usage/config endpoints, basic `waiter` CLI, SQLite, OpenAPI docs | **Shipped** |
| **2** | Module registry, module upload/sync, server registry, async jobs, event streaming, quota cascade, model routing engine, billing/payment-token support, Tailscale/local deployment guide | **Shipped** |
| **3** | Production hardening, PostgreSQL backend, complete audit logging, mTLS, advanced rate limiting, remote multi-server deployment (real module byte transport + remote-source fetch), full `waiter` TUI (curses `-G`), complete SDK, complete test suite, deployment docs, security audit checklist, production configuration validation | **Shipped** (this doc). One item is deliberately still open: module blobs are checksummed but not encrypted at rest — the store relies on filesystem permissions. See [Security](#security). |
| **4** | `hyped-pro` T1-key support against a local T1 API server; `hyped-pro` auto-displaying the current public release version; `qwen3.8-27b` registry entry | **Shipped** |

The betas end there. Releases from **T1 v1.0.26.8.0.1** onward use the
six-part scheme in [Versioning](#versioning) rather than a beta number.

| Release | Scope | Status |
|---|---|---|
| **1.0.26.8.0.1** | The [LM Studio bridge](#the-lm-studio-bridge); [HyperLink](#hyperlink) pairing, sessions, attachments and endpoint advertisement; [Hugging Face link merging](#hugging-face-link-merging); the [HyperLink iOS app](../ios/README.md) | **Shipped** |
| **1.0.26.8.1.1** | The [bootstrap admin key](#the-first-key-a-new-server-has) a fresh server issues itself; [T2P billing keys](#billing-keys-t2p-and-refusing-them) and the server-side policy that can refuse them; the three HyperLink reachability fixes (advertised port, tailnet ATS, Tailscale diagnosis) and [T2S key](#using-a-t2s-key) entry from the app; [undoable](#undoing-an-authentication-change) auth changes and durable server ids | **Shipped** |
| **1.0.26.9.2.3** | [Web accounts](#web-accounts): sign-up and browser sign-in in four deployment modes (`t1-accounts`), with a keyless caller never an administrator | **Shipped** (0.72.5) |
| **1.1.26.10.2.0** | [The Anthropic Messages API](#the-anthropic-messages-api) (`/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`) for Claude Code; [remote MCP servers](#remote-mcp-servers-hugging-faces-and-others) (`/mcp/remote`) and MCP 2025-11-25; [Net](#net) (`/net`, replacing `hnx net`); [the public-server counter](#the-public-server-counter); HyperLink [dataset parts, code sessions and Markdown](#datasets-code-sessions-and-markdown-0728a3); [git, search and import](#git-search-and-import-0728a3) in `/code` sandboxes; [the relay](#prompts-longer-than-the-context-inferencerelay) and the [itemised statement](#the-itemised-statement-t1statement2); [the runner's offloading, releases by name and registration](#the-runner-in-0728) | **Shipped** (0.72.8; alpha from 0.72.8a3) |
| **1.1.26.10.1.0** | [Web search v2](#web-search-v2) and `/web/v1/ai/config`; [signed prompts and the ping](#signed-prompts-and-the-ping); chats [owned by an account or a key](#ownership), `/hyperlink/whoami` and `/hyperlink/login`; loaded models, documents, the ring and hypercompress | **Shipped** (0.72.8; alpha from 0.72.8a1) |
| **1.1.26.9.0.0** | The 1.1 generation, first shipped in `0.72.5.post15`; a 1.0 client is told to upgrade. The package releases after it added [HyperLink](#hyperlink) titles, compression, memory, images and the shell, [web search](#web-search), [v2.1 keys](#v21-t2c-keys-and-rotorvault), [conceal mode](#conceal-mode-and-36-hour-retention) and [server info](#server-info); the 0.72.6 patches added [HyperLink on the web](#hyperlink-on-the-web-0726post1), moving a model out of LM Studio, and `hypernix-t1 upgrade` — see the [Changelog](Changelog.md) | **Shipped** |

## Design principle

> The T1 API is a controlled gateway into HyperNix. The client must
> never be trusted to decide what it is allowed to access.

The server determines which models exist, which are available, which
limits apply, which fallbacks are allowed, how much usage remains, and
what an operation costs. The client only requests an operation.

That is not a slogan; it is a list of enforcement points, and each one is
a specific function you can go read:

| The server decides… | Enforced by |
|---|---|
| which models exist | `ModelRegistry.require()` — an unregistered id is `MODEL_NOT_SUPPORTED`, always |
| which models *this key* may use | `KeyDirectory.assert_model_allowed()` |
| which plan the caller is on | `KeyDirectory.resolve_plan()` — **not** the request body |
| which fallbacks are allowed | `RoutingEngine` walking a plan-scoped, data-driven cascade |
| how much usage remains | `UsageMeter.assert_not_exhausted()` |
| what an operation costs | `CostCalculator`, priced from the registry entry and nowhere else |
| which servers may receive a module | `ServerRegistry.require_trusted()` |
| whether a client may connect at all | `NetworkPolicy.require_allowed()` |
| how hard a caller may hit the API | `RateLimiter.check()`, in middleware, before the handler |

The Beta 3 change worth calling out is the third row. Beta 2's
`POST /models/route` took `plan` from the request body, which let a client
name the most generous plan it could think of. A plan is now a property of
an administrator-recorded assignment, and a client that asserts a
different one is refused rather than believed.
