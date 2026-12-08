## Parity: 94.5 / 100

features 94.5  (66 counted, must-haves 26 of 26 done)

## By area, weakest first
- tools                          0.0  (2 features)
- settings                      50.0  (1 features)
- developer                     93.3  (7 features)
- chat                          93.9  (16 features)
- documents                    100.0  (1 features)
- presets                      100.0  (2 features)
- discover                     100.0  (4 features)
- models                       100.0  (4 features)
- loading                      100.0  (10 features)
- engines                      100.0  (2 features)
- assistants                   100.0  (1 features)
- datasets                     100.0  (2 features)
- hardware                     100.0  (1 features)
- tui                          100.0  (13 features)

## Missing, in build order
- [should] tools: MCP servers as tools for the model, no
- [should] tools: Tool calling in chat, no
- [should] settings: Settings: theme language paths, partial  (dark only by design; no languages)
- [could] chat: Side-by-side split view of two chats, no
- [could] chat: Text-to-speech playback, no
- [could] developer: Anthropic-compatible messages endpoint, no

## Left out on purpose (not scored)
- Teams and roles: single-user desktop app; Bionic's multi-tenant server model
- Single sign-on: server product feature; not for a desktop app
- Model catalogue and hub publishing: the original's own hub service
- Apple MLX engine: Apple-only engine; the Lab targets llama.cpp engines
- Coding agent tools (edit files run shells share sessions): opencode's agent; the Lab TUI chats with local models

## Yours, not in the original (not scored)
- Run on any llama.cpp engine (git URL or folder)
- HyperNix's own Strife runtime as an engine
