# hyped-pro

`hyped-pro` (also `hnx hypedpro`) is the HyperNix terminal client for chatting
with models that can read and edit your files. It runs on OpenTUI under Bun.
Since 0.73.4.dev1 it is laid out and driven like Claude Code. The older
readline client is still installed as `hyped-plus`.

```bash
cd my-project
hyped-pro                    # or: hyped-pro --model tiny-01
```

## The screen

```text
╭───────────────────────────────────────────╮
│ ✻ Welcome to hyped-pro 0.73.4-dev1        │
│                                           │
│   /help for help, /status for your setup  │
│                                           │
│   cwd: ~/my-project                       │
│   model: tiny-01                          │
╰───────────────────────────────────────────╯

> fix the typo in @README.md

⏺ Read(README.md)
  ⎿  42 lines

⏺ Update(README.md)
  ⎿  - teh
     + the

⏺ Fixed "teh" on line 3.
  tiny-01 · 4s · ↓ 18 tokens

✻ Brewing… (4s · ↑ 1.1k tokens · esc to interrupt)
╭───────────────────────────────────────────────────╮
│ >                                                 │
╰───────────────────────────────────────────────────╯
  ⏵⏵ accept edits on (shift+tab to cycle)    tiny-01 · main
```

* `>` lines are yours. `⏺` lines are the model's replies and the tools it
  ran. A tool's bullet is green if it worked and red if it failed. `⎿` is
  what came back.
* The working line shows how long the reply has taken and an estimate of the
  tokens sent (about four characters per token, since the bridge doesn't
  count them). **esc** interrupts the reply.
* The status line shows the mode on the left, and the model and git branch on
  the right.

## Modes

**shift+tab** cycles through three modes. `/mode default|accept|plan` sets one
directly.

| Mode | Edits (create, edit, write, move, `git add`) | Delete, commit, switch, restore |
| --- | --- | --- |
| default | asks first | asks first |
| accept edits | runs without asking | asks first |
| plan | refused | refused |

Plan mode also tells the model to read, search and finish with a numbered
plan. The Python bridge enforces each mode
(`hyped_pro_tools.PERMISSION_MODES`), not the screen. A client that sends no
mode, such as `hyped-plus`, keeps the old behaviour: edits run, and the other
four ask.

## Permission prompts

```text
╭ Tool use ───────────────────────────────────────────────╮
│ Git commit(Fix the typo)                                 │
│                                                          │
│ Do you want to proceed?                                  │
│ ❯ 1. Yes                                                 │
│   2. Yes, and don't ask again for git_commit this session│
│   3. No, and tell the model what to do differently (esc) │
╰──────────────────────────────────────────────────────────╯
```

Answer with **1**, **2** or **3**, with **y** or **n**, or with **↑ ↓** and
**enter**. **esc** means no. An edit's prompt shows the change as `-`/`+`
lines. `/permissions` lists the tools you said not to ask about again, and
`/permissions reset` makes them ask again.

## The prompt

| Type | What it does |
| --- | --- |
| `/` | A menu of commands. **↑ ↓** moves, **tab** fills one in, **enter** runs it. |
| `@path` | A menu of files and folders in the workspace. The files you mention are sent with the message, up to 60,000 characters in all. |
| `!command` | Runs the command in the workspace. Its output is shown, and is sent with your next message. |
| `#note` | Adds a note to `HYPERNIX.md`. |
| `?` | Keyboard shortcuts (on an empty prompt). |
| **↑ ↓** | Earlier prompts. They are kept in `~/.hypernix/hyped-pro-history.json`. |
| **esc esc** | Clears the prompt. |
| **ctrl+c** | Clears the prompt; on an empty prompt, press it twice to quit. |
| **ctrl+p** | Model picker. |
| **ctrl+n** | New conversation. |
| **ctrl+o** | Shows or hides thinking. |

## HYPERNIX.md

`HYPERNIX.md` in the workspace is sent to the model with every conversation,
as `CLAUDE.md` is for Claude Code (up to 8,000 characters). Add a line with
`#note` or `/memory note`. Show the file with `/memory`, or edit it with
`/edit HYPERNIX.md`.

## Commands

`/help` lists every command:

* `/status`: model, mode, workspace, git, memory and the T1 API.
* `/mode`, `/permissions`, `/memory`, `/shortcuts`.
* `/model` and `/models`, `/new` (or `/clear`), `/system`, `/thinking`,
  `/tools`, `/key`, `/t1`, `/noodle`, `/retry`, `/quit`.
* `/git`, `/diff`, `/files`, `/edit`.
