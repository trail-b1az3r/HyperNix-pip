// 0.73.3: panels scroll up and down to every line they cut, and the mouse:
// click to select, the wheel to scroll, ⊟ to hide a panel, and in the
// processes panel ⎘ copies a pid and ✖ (twice) ends a process.

import { afterEach, describe, expect, test } from "bun:test"
import { createTestRenderer, type TestRendererSetup } from "@opentui/core/testing"

import { App, dockLayout, onMinimize, MINIMIZE_LABEL, Selection, VERTICAL_KEYS, WHEEL_STEP } from "../src/app.ts"
import { Bridge } from "../src/bridge.ts"
import { clipboardCommand, copyText } from "../src/clipboard.ts"
import { lineText, seg, type Line } from "../src/format.ts"
import {
  horizontalView,
  lineAtRow,
  panelText,
  procAtLine,
  procRows,
  PROC_BUTTONS_WIDTH,
  PROC_COPY_ICON,
  PROC_KILL_ICON,
  windowLines,
  type PanelContext,
  type ScrollReport,
} from "../src/panels.ts"
import type { Frame, Info } from "../src/types.ts"

const lines = (n: number): Line[] => Array.from({ length: n }, (_, i) => [seg(`line ${i}`)])
const texts = (ls: Line[]) => ls.map(lineText)

describe("a panel's window onto its lines", () => {
  test("lines that fit are shown as they are", () => {
    const { lines: out, report } = windowLines(lines(3), 5, 20)
    expect(texts(out)).toEqual(["line 0", "line 1", "line 2"])
    expect(report.maxOffset).toBe(0)
  })

  test("at the top it says how many more are below", () => {
    const { lines: out, report } = windowLines(lines(10), 4, 20)
    expect(texts(out)).toEqual(["line 0", "line 1", "line 2", "… 7 more ↓"])
    expect(report).toMatchObject({ offset: 0, maxOffset: 7, top: false, bottom: true })
  })

  test("in the middle it says what is above and below", () => {
    const { lines: out } = windowLines(lines(10), 4, 20, 3)
    expect(texts(out)).toEqual(["↑ 3 above", "line 3", "line 4", "… 5 more ↓"])
  })

  test("scrolled to the end the last line is on screen: nothing is out of reach", () => {
    const { lines: out, report } = windowLines(lines(10), 4, 20, 999)
    expect(report.offset).toBe(report.maxOffset)
    expect(texts(out)).toEqual(["↑ 7 above", "line 7", "line 8", "line 9"])
  })

  test("every line can be seen at some offset", () => {
    for (const [total, height] of [[10, 4], [9, 3], [30, 7], [5, 2]]) {
      const all = lines(total)
      const seen = new Set<string>()
      const max = windowLines(all, height, 20).report.maxOffset
      for (let o = 0; o <= max; o++) for (const t of texts(windowLines(all, height, 20, o).lines)) seen.add(t)
      for (const t of texts(all)) expect(seen.has(t)).toBe(true)
    }
  })

  test("lineAtRow maps a row on screen to the panel's own line", () => {
    const { lines: out, report } = windowLines(lines(10), 4, 20, 3)
    expect(lineAtRow(report, 0, out.length)).toBeNull() // ↑ above
    expect(lineAtRow(report, 1, out.length)).toBe(3)
    expect(lineAtRow(report, 2, out.length)).toBe(4)
    expect(lineAtRow(report, 3, out.length)).toBeNull() // … more
  })
})

const PROCS: Frame = {
  processes: [
    { pid: 30, command: "python a.py", cpu_percent: 5, rss_bytes: 9e9, age_seconds: 10 },
    { pid: 10, command: "python b.py", cpu_percent: 80, rss_bytes: 1e9, age_seconds: 99 },
    { pid: 20, command: "python c.py", cpu_percent: 40, rss_bytes: 2e9, age_seconds: 50 },
  ],
} as Frame

const ctx = (over: Partial<PanelContext> = {}): PanelContext => ({
  info: null, frame: PROCS, width: 60, height: 10, compact: false, ...over,
})

describe("the processes panel's buttons", () => {
  test("every process row starts with copy and kill", () => {
    const shown = panelText("procs", ctx())
    for (const row of shown.slice(1)) {
      expect(row.startsWith(`${PROC_COPY_ICON} ${PROC_KILL_ICON} `)).toBe(true)
    }
    expect(shown[0].startsWith(" ".repeat(PROC_BUTTONS_WIDTH))).toBe(true)
  })

  test("an armed process says a second click kills it", () => {
    const shown = panelText("procs", ctx({ armedPid: 20 }))
    expect(shown.find((l) => l.includes(" 20 "))).toContain("click ✖ again to kill")
    expect(shown.find((l) => l.includes(" 10 "))).not.toContain("again")
  })

  test("the buttons stay put when the panel scrolls sideways", () => {
    const narrow = ctx({ width: 24 })
    const view = horizontalView("procs", narrow, 8)
    expect(view.offset).toBeGreaterThan(0)
    for (const line of view.lines.slice(1)) expect(lineText(line).startsWith(`${PROC_COPY_ICON} ${PROC_KILL_ICON} `)).toBe(true)
  })

  test("a row on screen is the process drawn there, scrolled or not", () => {
    const report: ScrollReport = { total: 0, offset: 0, maxOffset: 0, top: false, bottom: false }
    const c = ctx({ height: 3, scrollY: 2, report })
    const shown = panelText("procs", c)
    const order = procRows(c).map((p) => p.pid)
    expect(order).toEqual([10, 20, 30])
    for (let row = 0; row < shown.length; row++) {
      const proc = procAtLine(c, lineAtRow(report, row, shown.length))
      if (proc) expect(shown[row]).toContain(` ${proc.pid} `.trimStart())
    }
    expect(procAtLine(c, lineAtRow(report, 1, shown.length))?.pid).toBe(20)
  })
})

describe("up and down on a selected panel", () => {
  test("scrolls within what the last draw found, and says when it cannot", () => {
    const s = new Selection()
    expect(s.scrollY("gpu", 1)).toEqual({ ok: false, message: "gpu fits: nothing to scroll" })
    s.setLimitY("gpu", 4, 0)
    expect(s.scrollY("gpu", 1).ok).toBe(true)
    expect(s.offsetY("gpu")).toBe(1)
    expect(s.scrollY("gpu", Infinity).ok).toBe(true)
    expect(s.offsetY("gpu")).toBe(4)
    expect(s.scrollY("gpu", 1)).toEqual({ ok: false, message: "gpu: already at the bottom" })
    expect(s.scrollY("gpu", -Infinity).ok).toBe(true)
    expect(s.offsetY("gpu")).toBe(0)
  })

  test("the keys move a panel down and up", () => {
    expect(VERTICAL_KEYS.down).toBe(1)
    expect(VERTICAL_KEYS.j).toBe(1)
    expect(VERTICAL_KEYS.up).toBe(-1)
    expect(VERTICAL_KEYS.pagedown).toBeGreaterThan(1)
    expect(VERTICAL_KEYS.home).toBe(-Infinity)
  })
})

describe("minimize and the dock", () => {
  test("the button is the right end of the bottom border", () => {
    const box = { x: 10, y: 5, width: 20, height: 6 }
    expect(onMinimize(box, 28, 10)).toBe(true)
    expect(onMinimize(box, 25, 10)).toBe(true)
    expect(onMinimize(box, 12, 10)).toBe(false)
    expect(onMinimize(box, 28, 9)).toBe(false)
  })

  test("the dock lists hidden panels where they can be clicked", () => {
    const { text, spans } = dockLayout(["gpu", "train"])
    expect(text).toContain("3 gpu")
    expect(text).toContain("4 training")
    for (const s of spans) expect(text.slice(s.from, s.to)).toContain(s.id === "gpu" ? "gpu" : "training")
  })
})

describe("the clipboard", () => {
  const has = (...names: string[]) => (c: string) => (names.includes(c) ? `/usr/bin/${c}` : null)

  test("Wayland uses wl-copy, X11 xclip, a Mac pbcopy, nothing without a desktop", () => {
    expect(clipboardCommand({ WAYLAND_DISPLAY: "wayland-1" }, has("wl-copy"), "linux")).toEqual(["wl-copy"])
    expect(clipboardCommand({ DISPLAY: ":0" }, has("xclip"), "linux")).toEqual(["xclip", "-selection", "clipboard"])
    expect(clipboardCommand({ DISPLAY: ":0" }, has("xsel"), "linux")).toEqual(["xsel", "--clipboard", "--input"])
    expect(clipboardCommand({}, has("pbcopy"), "darwin")).toEqual(["pbcopy"])
    expect(clipboardCommand({}, has("wl-copy", "xclip"), "linux")).toBeNull()
  })

  test("it copies with the terminal too, so it works over SSH", () => {
    const sent: string[] = []
    const result = copyText("1234", {}, has(), { osc52: (t) => (sent.push(t), true) })
    expect(result).toEqual({ ok: true, how: "terminal" })
    expect(sent).toEqual(["1234"])
    expect(copyText("1", {}, has(), { osc52: () => false }).ok).toBe(false)
  })
})

// -- the whole screen, driven by the mouse --------------------------------------

const INFO = { script: "/tmp/train.py", pid: 10 } as unknown as Info

function fakeBridge(frame: Frame, kills: number[]): Bridge {
  const bridge: Bridge = new Bridge({
    write(line: string) {
      const message = JSON.parse(line)
      let reply: Record<string, unknown>
      if (message.cmd === "frame") reply = { id: message.id, ok: true, data: frame }
      else if (message.cmd === "info") reply = { id: message.id, ok: true, data: INFO }
      else if (message.cmd === "kill") {
        kills.push(message.pid)
        reply = { id: message.id, ok: true, data: { pid: message.pid, name: "python" } }
      } else reply = { id: message.id, ok: true, data: {} }
      queueMicrotask(() => bridge.feed(JSON.stringify(reply) + "\n"))
    },
    close() {},
  })
  return bridge
}

const MANY: Frame = {
  processes: Array.from({ length: 6 }, (_, i) => ({ pid: 100 + i, command: `python job${i}.py`, cpu_percent: 60 - i * 10, rss_bytes: 1e9, age_seconds: 5 })),
  gpus: [],
} as unknown as Frame

let setup: TestRendererSetup | null = null
let app: App | null = null

afterEach(() => {
  app?.stop()
  setup?.renderer.destroy()
  app = null
  setup = null
})

async function screen(frame: Frame, kills: number[] = []) {
  setup = await createTestRenderer({ width: 120, height: 40 })
  app = new App(setup.renderer, fakeBridge(frame, kills), { mode: "wide", refreshMs: 60_000, shown: [] })
  await app.start()
  await new Promise((r) => setTimeout(r, 20))
  // Once laid out, the panels know their sizes.
  await setup.renderOnce()
  app.redraw()
  await setup.renderOnce()
  return setup
}

function find(frame: string, needle: string): { x: number; y: number } | null {
  const rows = frame.split("\n")
  for (let y = 0; y < rows.length; y++) {
    const x = rows[y].indexOf(needle)
    if (x >= 0) return { x, y }
  }
  return null
}

describe("the mouse on the real screen", () => {
  test("each panel has a minimize button that hides it, and the dock brings it back", async () => {
    const s = await screen(MANY)
    let frame = s.captureCharFrame()
    const title = find(frame, "0 processes")!
    expect(title).not.toBeNull()
    // The ⊟ on the bottom border below the processes title.
    const rows = frame.split("\n")
    let bottom = title.y + 1
    while (bottom < rows.length && !rows[bottom].slice(title.x).includes(MINIMIZE_LABEL.trim())) bottom++
    const x = rows[bottom].indexOf(MINIMIZE_LABEL.trim(), title.x)
    expect(x).toBeGreaterThan(title.x)
    await s.mockMouse.click(x, bottom)
    await s.renderOnce()
    frame = s.captureCharFrame()
    expect(frame).not.toContain("─ 0 processes")
    const docked = find(frame, "▣ 0 processes")!
    expect(docked).not.toBeNull()
    await s.mockMouse.click(docked.x + 2, docked.y)
    await s.renderOnce()
    app!.redraw()
    await s.renderOnce()
    frame = s.captureCharFrame()
    expect(frame).toContain("─ 0 processes")
    expect(frame).not.toContain("▣ 0 processes")
  })

  test("✖ kills a process only on the second click, and ⎘ copies its pid", async () => {
    const kills: number[] = []
    const s = await screen(MANY, kills)
    let frame = s.captureCharFrame()
    const row = find(frame, `${PROC_COPY_ICON} ${PROC_KILL_ICON} 102`)!
    expect(row).not.toBeNull()
    const copied: string[] = []
    s.renderer.copyToClipboardOSC52 = ((text: string) => (copied.push(text), true)) as typeof s.renderer.copyToClipboardOSC52
    await s.mockMouse.click(row.x, row.y)
    expect(copied).toEqual(["102"])

    await s.mockMouse.click(row.x + 2, row.y)
    await s.renderOnce()
    expect(kills).toEqual([])
    frame = s.captureCharFrame()
    expect(frame).toContain("click ✖ again")
    await s.mockMouse.click(row.x + 2, row.y)
    await new Promise((r) => setTimeout(r, 20))
    expect(kills).toEqual([102])
  })

  test("the wheel scrolls a panel to the lines it had cut", async () => {
    const tall: Frame = { ...MANY, processes: Array.from({ length: 40 }, (_, i) => ({ pid: 1000 + i, command: `p${i}`, cpu_percent: 100 - i, rss_bytes: 1, age_seconds: 1 })) } as unknown as Frame
    const s = await screen(tall)
    let frame = s.captureCharFrame()
    expect(frame).toContain("more ↓")
    expect(frame).not.toContain(" 1039 ")
    const title = find(frame, "0 processes")!
    for (let i = 0; i < 20; i++) await s.mockMouse.scroll(title.x + 4, title.y + 3, "down")
    await s.renderOnce()
    frame = s.captureCharFrame()
    expect(frame).toContain(" 1039 ")
    expect(frame).toContain("above")
  })
})

describe("the keys on the real screen", () => {
  test("a clicked panel scrolls down with ↓ to the lines it had cut, as other panels stay shown", async () => {
    const tall: Frame = { ...MANY, processes: Array.from({ length: 40 }, (_, i) => ({ pid: 1000 + i, command: `p${i}`, cpu_percent: 100 - i, rss_bytes: 1, age_seconds: 1 })) } as unknown as Frame
    const s = await screen(tall)
    let frame = s.captureCharFrame()
    const title = find(frame, "0 processes")!
    await s.mockMouse.click(title.x + 10, title.y + 2)
    for (let i = 0; i < 50; i++) await s.mockInput.pressArrow("down")
    await s.renderOnce()
    frame = s.captureCharFrame()
    expect(frame).toContain(" 1039 ")
    expect(frame).toContain("1 cpu") // nothing had to be hidden
    await s.mockInput.pressArrow("up")
    await s.renderOnce()
    expect(s.captureCharFrame()).toContain("↕")
  })
})

test("the wheel step is a few lines", () => {
  expect(WHEEL_STEP).toBeGreaterThanOrEqual(1)
})

test("--no-mouse leaves the mouse to the terminal", async () => {
  const { parseArgs } = await import("../src/index.ts")
  expect(parseArgs([]).mouse).toBe(true)
  expect(parseArgs(["--no-mouse"]).mouse).toBe(false)
})
