// The whole screen, in OpenTUI's test renderer, against a fake Python
// bridge: what the person sees and what the bridge is sent.

import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { mkdtempSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { createTestRenderer, type TestRendererSetup } from "@opentui/core/testing"

import { App } from "../src/app.ts"
import { Bridge } from "../src/bridge.ts"
import type { ShellResult } from "../src/shell.ts"

type Handler = (req: Record<string, any>) => any

const CATALOG = {
  t1_api_url: "http://localhost:9",
  providers: { t1: { vendor: "t1", kind: "cloud", label: "T1" } },
  models: [{ short: "tiny-01", repo: "hypernix/tiny-01", vendor: "t1", kind: "cloud" }],
}

class FakePython {
  sent: Record<string, any>[] = []
  handlers: Record<string, Handler> = {
    catalog: () => CATALOG,
    hello: () => ({}),
    git: () => ({ repository: true, branch: "main", ahead: 0, behind: 0, files: [], clean: true }),
    file_read: (req) => {
      if (req.path === "src/a.ts") return { path: "src/a.ts", content: "let a = 1\n", hash: "h", exists: true }
      return { path: req.path, content: "", hash: "", exists: false }
    },
    file_write: () => ({ message: "saved", hash: "h2" }),
    files_list: (req) =>
      req.path === "src"
        ? { root: "/w", path: "src", entries: [{ name: "a.ts", dir: false, size: 10 }, { name: "app.ts", dir: false, size: 99 }] }
        : { root: "/w", path: ".", entries: [{ name: "src", dir: true, size: 0 }, { name: "README.md", dir: false, size: 5 }] },
    chat: () => ({ reply: "Hello **there**.", thinking: null, cancelled: false }),
    consent_reply: () => ({ ok: true }),
  }
  bridge: Bridge

  constructor() {
    this.bridge = new Bridge({
      write: (line) => {
        const req = JSON.parse(line)
        this.sent.push(req)
        const handler = this.handlers[req.cmd]
        queueMicrotask(async () => {
          try {
            const data = handler ? await handler(req) : {}
            this.bridge.feed(JSON.stringify({ id: req.id, ok: true, data }) + "\n")
          } catch (e) {
            this.bridge.feed(JSON.stringify({ id: req.id, ok: false, code: "X", error: String(e) }) + "\n")
          }
        })
      },
      close: () => {},
    })
  }

  last(cmd: string): Record<string, any> | undefined {
    return [...this.sent].reverse().find((r) => r.cmd === cmd)
  }
}

let setup: TestRendererSetup
let py: FakePython
let app: App
let exited: number | null

beforeEach(async () => {
  process.env.HYPERNIX_HOME = mkdtempSync(join(tmpdir(), "hyped-screen-"))
  delete process.env.HYPED_PRO_MODEL
  setup = await createTestRenderer({ width: 100, height: 40, exitOnCtrlC: false })
  py = new FakePython()
  exited = null
  app = new App(setup.renderer, py.bridge, {
    cwd: "/work/project",
    historyFile: null,
    exit: (code) => {
      exited = code
    },
    shell: async (command: string): Promise<ShellResult> => ({ command, code: 0, stdout: "file1\nfile2\n", stderr: "", timedOut: false, ms: 5 }),
  })
  await app.start()
  await setup.renderOnce()
})

afterEach(() => {
  app.dispose()
  setup.renderer.destroy()
})

async function frame(): Promise<string> {
  await setup.flush()
  await setup.renderOnce()
  return setup.captureCharFrame()
}

async function frameWith(text: string): Promise<string> {
  let screen = ""
  for (let i = 0; i < 100; i++) {
    screen = await frame()
    if (screen.includes(text)) return screen
    await new Promise((r) => setTimeout(r, 10))
  }
  return screen
}

async function settle(predicate: () => boolean): Promise<void> {
  for (let i = 0; i < 200 && !predicate(); i++) await new Promise((r) => setTimeout(r, 5))
  expect(predicate()).toBe(true)
}

describe("the screen", () => {
  test("opens with the welcome box, the prompt and the status line", async () => {
    const screen = await frame()
    expect(screen).toContain("✻ Welcome to hyped-pro")
    expect(screen).toContain("cwd: /work/project")
    expect(screen).toContain("model: tiny-01")
    expect(screen).toContain("? for shortcuts")
    expect(screen).toContain("tiny-01 · main")
    expect(screen).toContain("> ")
  })

  test("a message gets a ⏺ reply, sent with the mode", async () => {
    await setup.mockInput.typeText("hi there")
    setup.mockInput.pressEnter()
    await settle(() => app.state.entries.some((e) => e.role === "assistant"))
    const screen = await frameWith("Hello there.")
    expect(screen).toContain("> hi there")
    expect(screen).toContain("⏺ Hello there.")
    const chat = py.last("chat")!
    expect(chat.permission_mode).toBe("default")
    expect(chat.messages).toEqual([{ role: "user", content: "hi there" }])
  })

  test("shift+tab cycles the modes and plan mode changes what is sent", async () => {
    setup.mockInput.pressTab({ shift: true })
    expect(app.state.mode).toBe("acceptEdits")
    expect(await frame()).toContain("accept edits on")
    setup.mockInput.pressTab({ shift: true })
    expect(app.state.mode).toBe("plan")
    expect(await frame()).toContain("plan mode on")
    await setup.mockInput.typeText("what next")
    setup.mockInput.pressEnter()
    await settle(() => py.last("chat") !== undefined)
    expect(py.last("chat")!.permission_mode).toBe("plan")
    expect(py.last("chat")!.system).toContain("plan mode")
  })

  test("typing / opens the command menu; tab fills it in", async () => {
    await setup.mockInput.typeText("/sta")
    await settle(() => app.state.menu?.kind === "slash")
    expect(await frame()).toContain("❯ /status")
    setup.mockInput.pressTab()
    expect(app.state.input).toBe("/status")
    setup.mockInput.pressEnter()
    await settle(() => app.state.entries.some((e) => e.text.includes("workspace  /work/project")))
  })

  test("@ completes paths from the bridge and sends the file with the message", async () => {
    await setup.mockInput.typeText("explain @sr")
    await settle(() => app.state.menu?.kind === "mention")
    setup.mockInput.pressTab()
    expect(app.state.input).toBe("explain @src/")
    await settle(() => app.state.menu?.items.some((i) => i.value === "src/a.ts") === true)
    setup.mockInput.pressTab()
    expect(app.state.input).toBe("explain @src/a.ts ")
    setup.mockInput.pressEnter()
    await settle(() => py.last("chat") !== undefined)
    const content = py.last("chat")!.messages[0].content
    expect(content).toContain('<file path="src/a.ts">\nlet a = 1')
    expect(await frame()).toContain("Read(src/a.ts)")
  })

  test("! runs a shell command and its output rides on the next message", async () => {
    await setup.mockInput.typeText("!ls")
    expect(await frame()).toContain("shell mode")
    setup.mockInput.pressEnter()
    await settle(() => app.state.entries.some((e) => e.role === "shell"))
    expect(await frame()).toContain("⎿  file1")
    await setup.mockInput.typeText("which is newest?")
    setup.mockInput.pressEnter()
    await settle(() => py.last("chat") !== undefined)
    const content = py.last("chat")!.messages[0].content
    expect(content.startsWith('<shell command="ls" status="exit code 0">')).toBe(true)
    expect(content.endsWith("which is newest?")).toBe(true)
  })

  test("# adds a note to HYPERNIX.md, and the notes go to the model", async () => {
    await setup.mockInput.typeText("#always run the tests")
    setup.mockInput.pressEnter()
    await settle(() => py.last("file_write") !== undefined)
    expect(py.last("file_write")!.path).toBe("HYPERNIX.md")
    expect(py.last("file_write")!.content).toContain("- always run the tests")
    await setup.mockInput.typeText("hello")
    setup.mockInput.pressEnter()
    await settle(() => py.last("chat") !== undefined)
    expect(py.last("chat")!.system).toContain("always run the tests")
  })

  test("a consent question is a permission prompt; 2 stops it asking again", async () => {
    py.handlers.chat = async (req) => {
      py.bridge.feed(JSON.stringify({ event: "consent", id: req.id, consent_id: 1, tool: "git_commit", detail: "Fix it" }) + "\n")
      await new Promise((r) => setTimeout(r, 30))
      py.bridge.feed(JSON.stringify({ event: "consent", id: req.id, consent_id: 2, tool: "git_commit", detail: "Again" }) + "\n")
      py.bridge.feed(JSON.stringify({ event: "tool", id: req.id, tool: "git_commit", detail: "Fix it", ok: true }) + "\n")
      return { reply: "Committed.", thinking: null, cancelled: false }
    }
    await setup.mockInput.typeText("commit")
    setup.mockInput.pressEnter()
    await settle(() => app.state.questions === 1)
    const screen = await frame()
    expect(screen).toContain("Git commit(Fix it)")
    expect(screen).toContain("Do you want to proceed?")
    expect(screen).toContain("❯ 1. Yes")
    expect(screen).toContain("don't ask again for git_commit")
    setup.mockInput.pressKey("2")
    await settle(() => app.state.entries.some((e) => e.role === "assistant"))
    const replies = py.sent.filter((r) => r.cmd === "consent_reply")
    expect(replies.map((r) => [r.consent_id, r.allow])).toEqual([[1, true], [2, true]])
    expect(app.state.allowed).toEqual(["git_commit"])
    expect(app.state.questions).toBe(0)
    expect(await frame()).toContain("⏺ Git commit(Fix it)")
  })

  test("esc refuses a permission prompt", async () => {
    py.handlers.chat = async (req) => {
      py.bridge.feed(JSON.stringify({ event: "consent", id: req.id, consent_id: 7, tool: "delete_file", detail: "a.txt" }) + "\n")
      await new Promise((r) => setTimeout(r, 40))
      return { reply: "ok", thinking: null, cancelled: false }
    }
    await setup.mockInput.typeText("delete it")
    setup.mockInput.pressEnter()
    await settle(() => app.state.questions === 1)
    setup.mockInput.pressEscape()
    await settle(() => py.last("consent_reply") !== undefined)
    expect(py.last("consent_reply")!.allow).toBe(false)
  })

  test("the working line shows while a reply is coming, and esc interrupts it", async () => {
    let release!: () => void
    py.handlers.chat = () => new Promise((resolve) => (release = () => resolve({ reply: "partial", thinking: null, cancelled: true })))
    py.handlers.cancel = () => {
      release()
      return { status: "stopped" }
    }
    await setup.mockInput.typeText("long one")
    setup.mockInput.pressEnter()
    await settle(() => app.state.busy)
    expect(await frame()).toMatch(/… \(\d+s · ↑ \d+ tokens · esc to interrupt\)/)
    setup.mockInput.pressEscape()
    await settle(() => !app.state.busy)
    expect(py.last("cancel")).toBeDefined()
    expect(await frame()).toContain("interrupted")
  })

  test("↑ brings back the last prompt; ? shows the shortcuts", async () => {
    await setup.mockInput.typeText("first")
    setup.mockInput.pressEnter()
    await settle(() => !app.state.busy && app.state.entries.some((e) => e.role === "assistant"))
    setup.mockInput.pressArrow("up")
    expect(app.state.input).toBe("first")
    setup.mockInput.pressKey("c", { ctrl: true }) // clears the prompt first
    expect(app.state.input).toBe("")
    await setup.mockInput.typeText("?")
    expect(app.state.input).toBe("")
    expect(await frame()).toContain("shift+tab to cycle modes")
  })

  test("ctrl+c twice quits", async () => {
    setup.mockInput.pressKey("c", { ctrl: true })
    expect(await frame()).toContain("Press Ctrl-C again to exit")
    expect(exited).toBeNull()
    setup.mockInput.pressKey("c", { ctrl: true })
    expect(exited).toBe(0)
  })
})
