# Recon map: LM Studio + Bionic GPT feature set, for HyperNix Lab (desktop)

Scope: the local-model desktop loop (find a GGUF, download it, load it on a
llama.cpp engine, chat, serve it over an OpenAI-compatible API) plus the
team-chat pieces of Bionic GPT that make sense on one machine: assistants,
datasets (RAG), API keys with limits, usage. Clean room: features and flows
only, from public documentation. Nothing of either product's code, copy,
icons or look; the Lab's interface is its own (dark, monochrome).
For: HyperNix users who want one desktop app for every llama.cpp engine,
including the HyperNix fork and Strife.
Date: 2026-12-08

## Sources

| # | source | URL | notes |
| --- | --- | --- | --- |
| 1 | LM Studio docs: app overview | https://lmstudio.ai/docs/app | screens, engines, shortcuts |
| 2 | LM Studio docs: chat | https://lmstudio.ai/docs/app/basics/chat | folders, duplicate, split view |
| 3 | LM Studio docs: download a model | https://lmstudio.ai/docs/app/basics/download-model | search, quant choice |
| 4 | LM Studio docs: chat with documents | https://lmstudio.ai/docs/app/basics/rag | full text vs retrieval |
| 5 | LM Studio docs: presets | https://lmstudio.ai/docs/app/presets | prompt + parameters |
| 6 | LM Studio docs: per-model defaults | https://lmstudio.ai/docs/app/advanced/per-model | saved load settings |
| 7 | LM Studio docs: speculative decoding | https://lmstudio.ai/docs/app/advanced/speculative-decoding | draft model |
| 8 | LM Studio docs: MCP | https://lmstudio.ai/docs/app/mcp | tools |
| 9 | LM Studio docs: server | https://lmstudio.ai/docs/developer/core/server | local API |
| 10 | LM Studio docs: TTL and auto-evict | https://lmstudio.ai/docs/developer/core/ttl-and-auto-evict | JIT model lifetime |
| 11 | LM Studio docs: structured output | https://lmstudio.ai/docs/developer/openai-compat/structured-output | JSON schema |
| 12 | LM Studio docs: CLI | https://lmstudio.ai/docs/cli | headless use |
| 13 | Bionic GPT docs | https://bionic-gpt.com/docs/ | overview |
| 14 | Bionic GPT: managing models | https://bionic-gpt.com/docs/guides/managing-models/ | model types |
| 15 | Bionic GPT: API | https://bionic-gpt.com/docs/guides/api/ | keys, OpenAI endpoints |
| 16 | Bionic GPT: RBAC | https://bionic-gpt.com/docs/configuration/rbac/ | roles (skipped: single user) |
| 17 | Bionic GPT: datasets | https://bionic-gpt.com/product/datasets/ | documents for grounded answers |
| 18 | Bionic GPT README | https://github.com/bionic-gpt/bionic-gpt | features |
| 19 | opencode: TUI | https://opencode.ai/docs/tui | layout, slash commands, sessions |
| 20 | opencode: keybinds | https://opencode.ai/docs/keybinds | leader key model, defaults |
| 21 | opencode: commands | https://opencode.ai/docs/commands | custom commands (not cloned) |
| 22 | opencode: themes | https://opencode.ai/docs/themes | themeable roles |
| 23 | opencode: models | https://opencode.ai/docs/models | model picker |

## Core loop

Find a model, download a quant, load it on an engine, chat with it, and hand
the same model to other programs over the local API.

## Screens

| ID | screen | route / how to reach | purpose | key components | states seen |
| --- | --- | --- | --- | --- | --- |
| S01 | Chat | nav 1 | conversations, messages, composer, params panel | list, message, composer, sliders | empty, streaming, error, no model loaded |
| S02 | Discover | nav 2 | search the Hub, files per quant, download | search field, result list, file table, progress | empty, searching, results, error |
| S03 | Models | nav 3 | local library, folders, load | table, load dialog | empty, filled |
| S04 | Load dialog | S03 / S01 model picker | context, GPU layers, flash attention, draft | sliders, switches, combo | default, saved per model |
| S05 | Engines | nav 4 | add an engine (git URL or folder), build, probe, default | list, log view | building, ready, failed |
| S06 | Developer | nav 5 | local server, keys, request log, usage | switch, key table, log | stopped, running |
| S07 | Assistants | nav 6 | saved instructions + model + datasets | form, list | empty, filled |
| S08 | Datasets | nav 7 | documents, ingest, search | upload, document list, search | empty, ingesting |
| S09 | Hardware | nav 8 | CPU, RAM, GPU, VRAM | cards | no GPU, GPU |
| S10 | Settings | nav 9 | paths, defaults, server autostart, JIT | form | |

### The terminal app (hnxlab-tui), after opencode's TUI

| ID | screen | route / how to reach | purpose | key components | states seen |
| --- | --- | --- | --- | --- | --- |
| T01 | Session | start | transcript, prompt at the bottom, status line (model, engine, tokens/s) | transcript, prompt, status | empty (home), streaming, error |
| T02 | Command palette | ctrl+p | every action by name, filtered as you type | filtered list | |
| T03 | Session list | /sessions, leader l | switch, rename, delete, pin | filtered list | empty |
| T04 | Model picker | /models, leader m | pick a local model; loads it (JIT) | filtered list with size/quant | none downloaded |
| T05 | Engine picker | /engines, leader g | pick the engine new loads use | list | none ready |
| T06 | Loaded models | /ps, leader s | what is running, unload | list | |
| T07 | Help | /help, leader ? | keys and commands | panel | |
| T08 | Sidebar | leader b | session info: model, params, system prompt, context used | panel | hidden, shown |

## Flows

```
F01 Find and download a model
    S02 search -> pick repo -> pick quant file -> download
    happy path clicks: 4
    edge: no GGUF files, download cancelled, disk full, gated repo
F02 Load and chat
    S03 load -> S04 settings -> S01 send
    happy path clicks: 3
    edge: engine missing, model too big, engine crashes mid-reply
F03 Add an engine from a git URL or a folder
    S05 add -> build log -> probe -> set default
    edge: build fails, folder has no llama-server, URL unreachable
F04 Serve over the API
    S06 start -> create key -> client calls /v1/chat/completions
    edge: port in use, unknown model (JIT load), rate limit, revoked key
F05 Ground answers in documents
    S08 create dataset -> upload -> S07 assistant with the dataset -> S01 chat
    edge: no embedding model, unreadable file, very long document
F06 Faster decoding with a draft model
    S04 pick a draft model -> load -> S01 chat
    edge: draft vocabulary differs, draft larger than the main model
```

F07 Chat from the terminal
    T01 type -> enter -> streamed reply
    happy path keys: prompt + enter (model picked once with leader m)
    edge: no model loaded (JIT loads the session's model), reply interrupted with esc, very long reply (scroll)
F08 Switch session in the terminal
    leader l -> type to filter -> enter
    edge: no sessions, deleted while open

## Components

| component | variants | states | used on |
| --- | --- | --- | --- |
| Button | primary, secondary, ghost, danger | default, hover, focus, disabled, busy | all |
| Field / Area | single, multi-line | default, focus, error, disabled | all |
| Slider + value (ParamRow) | int, float | default, dragging | S01, S04 |
| Switch | | on, off, disabled | S04, S06, S10 |
| Combo | | open, closed | S01, S04, S07 |
| List | conversations, models, engines, keys | empty, filled, selected | S01-S08 |
| Progress | determinate, indeterminate | | S02, S05, S08 |
| Badge | quant, arch, status | | S02, S03, S05 |
| Card | | | S09 |
| Nav item | | default, active | shell |

## Inferred data model

```
Conversation  id, title, folder, pinned, assistant_id, model, system_prompt, params, created, updated
              evidence: sources 2, 5   confidence: high
Message       id, conversation_id, role, content, reasoning, meta (tokens, speed, attachments)
              evidence: source 2   confidence: high
Preset        id, name, system_prompt, params            evidence: source 5   confidence: high
ModelDefaults path, context, gpu_layers, flash_attn, draft   evidence: source 6, 7   confidence: high
LoadedModel   id, path, engine, port, ttl, jit, last_used    evidence: source 10   confidence: high
Engine        id, kind (git | folder), url, dir, version, caps   our own (no equivalent)
ApiKey        id, name, prefix, hash, rate_per_minute, models, revoked   evidence: source 15   confidence: medium
Dataset       id, name, embedding_model; Document; Chunk(vector)   evidence: sources 4, 17   confidence: medium
Assistant     id, name, instructions, model, datasets            evidence: source 18   confidence: medium
```

## Feature matrix

See `features.csv`. The TUI rows (area tui) follow opencode's TUI; its agent,
tools, file editing, sharing and custom-command system are out of scope (the
Lab's TUI talks to local models, it is not a coding agent).

## Out of scope (cannot or should not be cloned)

- Teams, roles and single sign-on: Bionic is a multi-tenant server; the Lab is a single-user desktop app.
- The originals' model catalogue and hub publishing: their services, not features.
- opencode's coding agent: tools that edit files, run shells and share sessions.
  The TUI takes its layout and keyboard model, not its agent.
- Apple MLX: an Apple-only engine; the Lab runs llama.cpp engines (any of them) and Strife.

## Size

Screens 10, flows 6, entities 9. Hard parts: building and probing arbitrary
llama.cpp engines, one process per loaded model with JIT/TTL, MCP tools.
Size: L (most of it is built; see parity.md).
