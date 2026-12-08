# HyperNix Lab

New in 0.73.2. Source: `lab/` in the repository.

A desktop app for running local models on **any llama.cpp engine**: the official
one, a fork (ik_llama.cpp, a HyperNix build), a branch or a pinned release. You
give it a GitHub URL or a folder.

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
```

## What it does

| Area | What it does |
|---|---|
| **Engines** | Add llama.cpp from a GitHub URL (`/tree/<branch>`, `/releases/tag/<tag>` or `#<ref>` picks the version) or from a folder. A folder that already holds `llama-server` is used as it is; a source tree is built with CMake for CPU, CUDA, Vulkan, Metal, HIP, SYCL or OpenCL. Each engine shows its build log, version and the flags it supports. Engines can be updated, rebuilt or made the default, and each model can choose its engine. |
| **Discover** | Search Hugging Face for GGUF models by downloads, likes, trending or recent. A repo's files are grouped by quantisation, with shards kept together, and each is labelled with how it fits this machine (full GPU offload, partial, CPU, too large). Read the model card. Downloads can be resumed and cancelled, and gated repos work with a token. |
| **My Models** | Every GGUF in your model folders, with architecture, parameters, quantisation, size and trained context read from the file. Shows memory needed at a given context. Load, delete, add folders. |
| **Loading** | Choose the engine, context length, GPU offload by layer, threads, flash attention, KV cache type, mmap and mlock, embeddings mode, and an identifier. Several models can be loaded at once. Models also load on demand when a chat or API request names them. |
| **Chat** | Conversations with search, pin, rename, delete and copy as Markdown. Replies stream with Markdown rendering. Reasoning streams separately and folds away when the answer starts. Each reply shows tokens per second and time to first token. You can stop, regenerate, or edit and resend. Files can be attached. Each chat has its own model and system prompt. Sampling settings (temperature, top-p, top-k, min-p, repeat penalty, length) can be saved as presets, and structured output takes a JSON schema. |
| **Assistants** | A name, instructions, a model, and the datasets it answers from, with citations to the source documents. |
| **Datasets** | Add files or folders of text, code, Markdown, HTML or PDF. Documents are chunked and embedded by a loaded embedding model, or searched by keywords if there is none. You can try searches against them. |
| **Developer** | One OpenAI-compatible endpoint for every loaded model: `/v1/models`, `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`, streamed or not. API keys are hashed, revocable, rate-limited per minute and can be limited to certain models. CORS, local or network listening, and on-demand loading are settings. Each request is logged with token counts and per-key totals, and each loaded model's llama-server log is shown. |
| **Hardware** | CPU and its vector extensions, memory, and GPUs (NVIDIA, AMD). |
| **Command line** | `hnxlab-cli METHOD [JSON]` calls any of the 64 core methods (`hnxlab-cli methods` lists them). `hnxlab-cli serve --load MODEL --port 4848` runs the API with no window. |

## Layout

* **`core/`** is the C++17 library.
  * Engines, Hub, Library, Runtimes (one llama-server per loaded model), Chat, Rag, Gateway and a SQLite store.
  * It sits behind one C call: `hnxlab_call(lab, method, json) -> json`. Events (build logs, download progress, tokens) arrive through a callback.
  * `core/tests` checks the logic. With `HNXLAB_TEST_ENGINE` and `HNXLAB_TEST_MODEL` set, it also runs end to end against a real llama-server. `HNXLAB_TEST_ENGINE_URL` clones and builds an engine.
* **`app/`** is the Rust binary.
  * `bridge.rs` is the QObject QML talks to. Calls run on worker threads, and core events come back on the Qt thread.
  * `markdown.rs` renders chat Markdown in the app's style.
  * `qml/` holds the interface.
* **Screenshots:** `HNXLAB_SCREENSHOTS=dir` saves every page as a PNG. Adding `HNXLAB_DEMO_PROMPT` first loads a model and asks it that.

Data lives in `~/.local/share/hypernix-lab`, or in `HNXLAB_DATA_DIR`:
* settings, readable only by you;
* the database;
* engines;
* downloads.
