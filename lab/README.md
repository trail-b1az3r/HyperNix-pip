# HyperNix Lab

A desktop app, and a terminal app, for running local models on **any llama.cpp
engine**: the official one, a fork (ik_llama.cpp, a HyperNix build), a branch or a
pinned release. You give it a GitHub URL or a folder. **Strife**, HyperNix's own
runtime, is an engine too, for models no llama.cpp runs (HyperNix0xV4).

* **Style:** dark only, in black, greys and white.
* **Core:** C++ (`core/`), for the engines, models and computing.
* **Interface:** Rust and Qt/QML (`app/`).

```bash
# Debian/Ubuntu
sudo apt install cmake ninja-build g++ qt6-base-dev qt6-declarative-dev qml6-module-qtquick-controls \
    qml6-module-qtquick-layouts qml6-module-qtquick-dialogs qml6-module-qtquick-window \
    libcurl4-openssl-dev libsqlite3-dev libssl-dev nlohmann-json3-dev
cd lab/app && QMAKE=/usr/lib/qt6/bin/qmake6 cargo build --release
./target/release/hypernix-lab

# the terminal app (no Qt needed)
cd lab/tui && cargo build --release && ./target/release/hnxlab-tui
```

## What it does

| Area | What it does |
|---|---|
| **Engines** | Add llama.cpp from a GitHub URL (`/tree/<branch>`, `/releases/tag/<tag>` or `#<ref>` picks the version) or from a folder. A folder that already holds `llama-server` is used as it is; a source tree is built with CMake for CPU, CUDA, Vulkan, Metal, HIP, SYCL or OpenCL. A CUDA build targets the GPUs in this machine; on a Pascal card (GTX 10-series), which CUDA 13 cannot build for, it uses a CUDA 12 toolkit installed beside it (`/opt/cuda-12*` or `/usr/local/cuda-12*`) and an older `g++` if the default is too new for it. Each engine shows its build log, version and the flags it supports. Engines can be updated, rebuilt or made the default, and each model can choose its engine. `strife` (or `strife:/path/to/python`) adds Strife, which serves a GGUF with `python -m hypernix.strife.server`; the load dialog picks it for a `hnx0xv4` model. |
| **Discover** | Search Hugging Face for GGUF models by downloads, likes, trending or recent. A repo's files are grouped by quantisation, with shards kept together, and each is labelled with how it fits this machine (full GPU offload, partial, CPU, too large). Read the model card. Downloads can be resumed and cancelled, and gated repos work with a token. |
| **My Models** | Every GGUF in your model folders, with architecture, parameters, quantisation, size and trained context read from the file. Shows memory needed at a given context. Load, delete, add folders. |
| **Loading** | Choose the engine, context length, GPU offload by layer, threads, flash attention, KV cache type, mmap and mlock, embeddings mode, and an identifier. A **draft model** (same vocabulary) turns on speculative decoding, with the flag each llama-server version takes. The settings can be **remembered per model**. Several models can be loaded at once. Models also load on demand when a chat or API request names them; such a model **unloads after it has been idle** (60 minutes by default, or the request's `ttl`), and loading another one **evicts** it. |
| **Chat** | Conversations with search, pin, rename, delete and copy as Markdown. Replies stream with Markdown rendering. Reasoning streams separately and folds away when the answer starts. Each reply shows tokens per second and time to first token. You can stop, regenerate, or edit and resend. Files can be attached. Each chat has its own model and system prompt. Chats can be duplicated. Sampling settings (temperature, top-p, top-k, min-p, repeat penalty, length) can be saved as presets, which export to and import from files, and structured output takes a JSON schema. **Split** opens a second chat beside the first, with its own chat and model, and one message can go to both, to compare two models on the same prompt. |
| **Tools** | MCP servers give the model tools in chat. A server is a command (stdio) or a URL (HTTP), set in `mcp.json` in the data folder or in Settings, in the `mcpServers` form Cursor and Claude Desktop use. Each call shows its arguments and result where the model made it, and waits for **Allow** or **Decline** unless its server is `trusted` or asking is off. A chat can turn tools off. A model whose chat template takes no tools answers without them. |
| **Assistants** | A name, instructions, a model, and the datasets it answers from, with citations to the source documents. |
| **Datasets** | Add files or folders of text, code, Markdown, HTML or PDF. Documents are chunked and embedded by a loaded embedding model, or searched by keywords if there is none. You can try searches against them. |
| **Developer** | One OpenAI-compatible endpoint for every loaded model: `/v1/models`, `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`, streamed or not. Anthropic's Messages API (`/v1/messages` and `/v1/messages/count_tokens`, key as `x-api-key`) works on any engine, as the Lab translates it to chat completions, tool use included. A model name the Lab does not have means the loaded model, so Anthropic's own clients work unchanged. API keys are hashed, revocable, rate-limited per minute and can be limited to certain models. CORS, local or network listening, and on-demand loading are settings. Each request is logged with token counts and per-key totals, and each loaded model's llama-server log is shown. |
| **Hardware** | CPU and its vector extensions, memory, and GPUs (NVIDIA, AMD). |
| **Terminal** | `hnxlab-tui`: the same core and data in a terminal, laid out like opencode's TUI. A transcript with Markdown and code blocks, the prompt at the bottom, a status line. `ctrl+x` is a leader (`n` new, `l` sessions, `m` models, `g` engines, `s` loaded, `b` sidebar, `t` tools, `u` undo, `r` retry, `x` export, `e` `$EDITOR`, `?` help, `q` quit). `/` opens a filtered command menu, and `ctrl+p` opens all commands. Pickers filter as you type. `esc` stops a reply, and `shift+enter` or `ctrl+j` adds a line. Tool calls show in the transcript; while one waits, `y` or `enter` allows it and `n` or `esc` declines it. `/tools` (`ctrl+x t`) lists the MCP servers and turns tools on or off for the session. |
| **Command line** | `hnxlab-cli METHOD [JSON]` calls any of the core methods (`hnxlab-cli methods` lists them). `hnxlab-cli serve --load MODEL --port 4848` runs the API with no window. |

## Layout

* **`core/`** is the C++17 library.
  * Engines, Hub, Library, Runtimes (one llama-server per loaded model), Chat, Rag, Mcp (the MCP clients), Gateway (with the Anthropic translation in `anthropic.cpp`) and a SQLite store.
  * It sits behind one C call: `hnxlab_call(lab, method, json) -> json`. Events (build logs, download progress, tokens) arrive through a callback.
  * `core/tests` checks the logic. With `HNXLAB_TEST_ENGINE` and `HNXLAB_TEST_MODEL` set, it also runs end to end against a real llama-server. `HNXLAB_TEST_ENGINE_URL` clones and builds an engine.
* **`app/`** is the Rust binary.
  * `bridge.rs` is the QObject QML talks to. Calls run on worker threads, and core events come back on the Qt thread.
  * `markdown.rs` renders chat Markdown in the app's style.
  * `qml/` holds the interface.
* **`tui/`** is the terminal app (Rust, ratatui), over the same C interface (`app/src/core.rs`).
* **`replica/`** maps the features the Lab rebuilds against LM Studio's, Bionic GPT's and opencode's public docs. It holds the feature matrix (`features.csv`), the parity score (`parity.md`) and screenshots of the terminal app.
* **Screenshots:** `HNXLAB_SCREENSHOTS=dir` saves every page as a PNG. Adding `HNXLAB_DEMO_PROMPT` first loads a model and asks it that.

Data lives in `~/.local/share/hypernix-lab`, or in `HNXLAB_DATA_DIR`:
* settings, readable only by you;
* the database;
* engines;
* downloads;
* `mcp.json`, the MCP servers:

```json
{
  "mcpServers": {
    "files": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/notes"] },
    "search": { "url": "http://127.0.0.1:8931/mcp", "headers": { "Authorization": "Bearer ..." } },
    "calc": { "command": "python3", "args": ["calc_server.py"], "trusted": true, "disabled": false }
  }
}
```
