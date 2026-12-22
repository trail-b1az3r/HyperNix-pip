// The tvtop-max screen. Panels are bordered boxes with their number and
// name in the border, btop-style; their bodies come from panels.ts and
// their places from layout.ts, so this file only builds boxes, feeds them,
// and handles keys.

import {
  BoxRenderable,
  type MouseEvent,
  ScrollBoxRenderable,
  StyledText,
  TextRenderable,
  bold,
  fg,
  type CliRenderer,
  type KeyEvent,
  type TextChunk,
} from "@opentui/core"

import { Bridge, BridgeError } from "./bridge.ts"
import { copyText, spawnCopy } from "./clipboard.ts"
import { truncate, type Line } from "./format.ts"
import { chooseMode, drawOrder, phoneColumn, phoneWidth, wideRows, type Mode } from "./layout.ts"
import {
  bridgeStatus,
  horizontalView,
  lineAtRow,
  PANELS,
  panelForKey,
  panelTitle,
  procAtLine,
  PROC_COPY_COLUMN,
  PROC_KILL_COLUMN,
  type PanelId,
  type PanelSpec,
  type ScrollReport,
} from "./panels.ts"
import { theme } from "./theme.ts"
import type { Frame, Info } from "./types.ts"

export const VERSION = "0.73.4-dev1"

export interface AppOptions {
  mode: Mode | "auto"
  refreshMs: number
  hidden?: PanelId[]
  // Panels hidden by default (Shift+1 … Shift+5) to show from the start.
  shown?: PanelId[]
}

export const KEYS_WIDE = "q quit · 0-9 ⇧1-5 panels · ← or click select · ↑↓ wheel scroll it · → ⇧→ sideways · o sort · d deselect · ⊟ hide · s phone · p pause"
export const KEYS_PHONE = "q quit · ↑↓ scroll · ← or tap select · o sort · d deselect · ⊟ hide · s wide · p pause"

// The minimize button, at the right of each panel's bottom border.
export const MINIMIZE_LABEL = " ⊟ "

// Lines one notch of the mouse wheel scrolls a panel.
export const WHEEL_STEP = 3

// How long a first click on a process's ✖ waits for the second.
export const KILL_CONFIRM_MS = 5000

// ↑↓ and the paging keys on a selected panel: lines to move (±Infinity:
// to the top or the end).
export const VERTICAL_KEYS: Record<string, number> = {
  up: -1, k: -1, down: 1, j: 1, pageup: -10, pagedown: 10, space: 10,
  home: -Infinity, g: -Infinity, end: Infinity, f: Infinity,
}

// Whether a click at (x, y) on the screen is on a panel's minimize button:
// the right end of its bottom border.
export function onMinimize(box: { x: number; y: number; width: number; height: number }, x: number, y: number): boolean {
  if (y !== box.y + box.height - 1) return false
  return x >= box.x + box.width - 1 - MINIMIZE_LABEL.length - 1 && x < box.x + box.width
}

// The dock of minimized panels, as text and the columns each one takes.
export function dockLayout(ids: PanelId[]): { text: string; spans: { id: PanelId; from: number; to: number }[] } {
  let text = " hidden:"
  const spans: { id: PanelId; from: number; to: number }[] = []
  for (const id of ids) {
    const spec = PANELS.find((p) => p.id === id)!
    const label = ` ▣ ${spec.key} ${spec.title} `
    text += " "
    spans.push({ id, from: text.length, to: text.length + label.length })
    text += label
  }
  return { text, spans }
}

// Columns → and Shift+→ move a panel's view by.
export const SCROLL_STEP = 8

// Which panels start visible: every one not hidden by default, less
// --hide, plus --show.
export function initialVisible(hidden: PanelId[] = [], shown: PanelId[] = []): Set<PanelId> {
  return new Set(PANELS.filter((p) => (!p.hidden || shown.includes(p.id)) && !hidden.includes(p.id)).map((p) => p.id))
}

// What the selection, sorting and sideways scrolling keys do, kept apart
// from the screen so it can be tested.
export class Selection {
  selected: PanelId | null = null
  private sortIndex = new Map<PanelId, number>()
  private offsets = new Map<PanelId, number>()
  private limits = new Map<PanelId, number>()

  // ← moves to the next visible panel in drawing order (Shift+← back).
  cycle(order: PanelId[], backwards = false): PanelId | null {
    if (!order.length) return (this.selected = null)
    const at = this.selected ? order.indexOf(this.selected) : -1
    const next = at < 0 ? (backwards ? order.length - 1 : 0) : (at + (backwards ? order.length - 1 : 1)) % order.length
    return (this.selected = order[next])
  }

  clear(): void {
    this.selected = null
  }

  sort(id: PanelId): string | undefined {
    const spec = PANELS.find((p) => p.id === id)
    return spec?.sorts?.[(this.sortIndex.get(id) ?? 0) % spec.sorts.length]
  }

  // `o`: the selected panel's next sort, or why there is none.
  nextSort(): { ok: boolean; message: string } {
    if (!this.selected) return { ok: false, message: "select a panel with ← first, then o sorts it" }
    const spec = PANELS.find((p) => p.id === this.selected) as PanelSpec
    if (!spec.sorts?.length) return { ok: false, message: `${spec.title} has nothing to sort` }
    this.sortIndex.set(spec.id, (this.sortIndex.get(spec.id) ?? 0) + 1)
    return { ok: true, message: `${spec.title}: sorted by ${this.sort(spec.id)}` }
  }

  offset(id: PanelId): number {
    return this.offsets.get(id) ?? 0
  }

  // What the last draw found: how far the panel can scroll.
  setLimit(id: PanelId, maxOffset: number, offset: number): void {
    this.limits.set(id, maxOffset)
    this.offsets.set(id, offset)
  }

  // → (or Shift+→, the other way) on the selected panel.
  scroll(back: boolean): { ok: boolean; message: string } {
    if (!this.selected) return { ok: false, message: "select a panel with ← first, then → scrolls it" }
    return this.scrollX(this.selected, back)
  }

  scrollX(id: PanelId, back: boolean): { ok: boolean; message: string } {
    const spec = PANELS.find((p) => p.id === id) as PanelSpec
    const max = this.limits.get(spec.id) ?? 0
    if (!spec.scrollX || max <= 0) return { ok: false, message: `${spec.title} fits: nothing to scroll` }
    const now = this.offset(spec.id)
    this.offsets.set(spec.id, Math.max(0, Math.min(max, now + (back ? -SCROLL_STEP : SCROLL_STEP))))
    return { ok: true, message: "" }
  }

  // -- up and down ------------------------------------------------------------

  private offsetsY = new Map<PanelId, number>()
  private limitsY = new Map<PanelId, number>()

  offsetY(id: PanelId): number {
    return this.offsetsY.get(id) ?? 0
  }

  // What the last draw found: how many lines down the panel can go.
  setLimitY(id: PanelId, maxOffset: number, offset: number): void {
    this.limitsY.set(id, maxOffset)
    this.offsetsY.set(id, offset)
  }

  // ↑↓ or the wheel: `delta` lines down (negative: up). Every line a
  // panel cut ("… N more") can be reached this way.
  scrollY(id: PanelId, delta: number): { ok: boolean; message: string } {
    const spec = PANELS.find((p) => p.id === id) as PanelSpec
    const max = this.limitsY.get(id) ?? 0
    if (max <= 0) return { ok: false, message: `${spec.title} fits: nothing to scroll` }
    const now = this.offsetY(id)
    const next = Math.max(0, Math.min(max, now + delta))
    this.offsetsY.set(id, next)
    if (next === now) return { ok: false, message: `${spec.title}: already at the ${delta > 0 ? "bottom" : "top"}` }
    return { ok: true, message: "" }
  }
}

export function styled(lines: Line[]): StyledText {
  const chunks: TextChunk[] = []
  lines.forEach((line, index) => {
    if (index) chunks.push(fg(theme.text)("\n"))
    for (const s of line) {
      const chunk = fg(s.fg ?? theme.text)(s.text)
      chunks.push(s.bold ? bold(chunk) : chunk)
    }
  })
  return new StyledText(chunks)
}

type PanelView = { box: BoxRenderable; text: TextRenderable }

export class App {
  private info: Info | null = null
  private frame: Frame | null = null
  private visible: Set<PanelId>
  private mode: Mode
  private paused = false
  private logOffset = 0
  private error = ""
  private selection = new Selection()
  private flash: { text: string; until: number } | null = null
  private quitting = false
  private timer: ReturnType<typeof setInterval> | null = null
  private inFlight = false
  private readonly startedAt = Date.now()

  private header!: TextRenderable
  private footer!: TextRenderable
  private body: BoxRenderable | ScrollBoxRenderable | null = null
  private root!: BoxRenderable
  private views = new Map<PanelId, PanelView>()
  private dock!: TextRenderable
  private dockSpans: { id: PanelId; from: number; to: number }[] = []
  // Panels hidden with their ⊟ button, in the order they were hidden.
  private minimized: PanelId[] = []
  private reports = new Map<PanelId, { report: ScrollReport; shown: number }>()
  private armed: { pid: number; until: number } | null = null

  constructor(
    private renderer: CliRenderer,
    private bridge: Bridge,
    private options: AppOptions,
  ) {
    this.visible = initialVisible(options.hidden, options.shown)
    this.mode = chooseMode(options.mode, renderer.width)
    this.bridge.onLog = () => {} // the bridge's stderr stays off the screen
  }

  async start(): Promise<void> {
    this.renderer.setBackgroundColor(theme.background)
    this.build()
    this.renderer.keyInput.on("keypress", (key: KeyEvent) => this.onKey(key))
    // Drawn now, before the bridge has said anything: the first frame
    // can take seconds, and a screen of empty boxes with no header
    // looked broken. The footer says what it is waiting for.
    this.draw()
    void this.loadInfo()
    void this.tick()
    this.timer = setInterval(() => void this.tick(), this.options.refreshMs)
  }

  // -- layout ----------------------------------------------------------------

  private build(): void {
    const r = this.renderer
    this.root = new BoxRenderable(r, {
      id: "root",
      flexDirection: "column",
      width: "100%",
      height: "100%",
      backgroundColor: theme.background,
    })
    this.header = new TextRenderable(r, { id: "header", content: "", height: 1, flexShrink: 0 })
    this.footer = new TextRenderable(r, { id: "footer", content: "", fg: theme.hint, height: 1, flexShrink: 0 })
    this.dock = new TextRenderable(r, { id: "dock", content: "", height: 1, flexShrink: 0, visible: false })
    this.dock.onMouseDown = (event: MouseEvent) => this.onDockClick(event)
    this.root.add(this.header)
    this.root.add(this.dock)
    this.root.add(this.footer)
    r.root.add(this.root)
    this.buildBody()
  }

  private buildBody(): void {
    const r = this.renderer
    if (this.body) {
      this.root.remove(this.body)
      this.body.destroyRecursively()
    }
    this.views.clear()
    if (this.mode === "phone") {
      const width = phoneWidth(r.width)
      const scroll = new ScrollBoxRenderable(r, {
        id: "body",
        flexGrow: 1,
        // Without these the box takes its content's full height and the
        // footer (keys, and what tvtop-max is waiting for) is pushed off
        // the bottom of the screen.
        flexShrink: 1,
        minHeight: 0,
        width,
        contentOptions: { flexDirection: "column" },
      })
      for (const { id, height } of phoneColumn(this.visible)) scroll.add(this.panelBox(id, { height, flexShrink: 0 }))
      this.body = scroll
    } else {
      const column = new BoxRenderable(r, { id: "body", flexGrow: 1, flexDirection: "column" })
      wideRows(this.visible).forEach((row, index) => {
        const box = new BoxRenderable(r, { id: `row-${index}`, flexDirection: "row", flexGrow: row.grow, flexBasis: 0 })
        for (const panel of row.panels) box.add(this.panelBox(panel.id, { flexGrow: panel.grow, flexBasis: 0 }))
        column.add(box)
      })
      this.body = column
    }
    // Between the header and the footer.
    this.root.add(this.body, 1)
  }

  private panelBox(id: PanelId, size: Record<string, number>): BoxRenderable {
    const r = this.renderer
    const spec = PANELS.find((p) => p.id === id)!
    const box = new BoxRenderable(r, {
      id: `panel-${id}`,
      border: true,
      borderStyle: "rounded",
      borderColor: theme.border,
      title: ` ${spec.key} ${spec.title} `,
      titleColor: theme.title,
      bottomTitle: MINIMIZE_LABEL,
      bottomTitleAlignment: "right",
      backgroundColor: theme.background,
      flexDirection: "column",
      overflow: "hidden",
      ...size,
    })
    const text = new TextRenderable(r, { id: `panel-${id}-text`, content: "", flexGrow: 1, selectable: false })
    box.add(text)
    box.onMouseDown = (event: MouseEvent) => this.onPanelClick(id, event)
    box.onMouseScroll = (event: MouseEvent) => this.onPanelWheel(id, event)
    this.views.set(id, { box, text })
    return box
  }

  // -- data ------------------------------------------------------------------

  private async loadInfo(): Promise<void> {
    try {
      this.info = await this.bridge.call<Info>("info")
      this.error = ""
    } catch (error) {
      this.error = error instanceof BridgeError ? error.message : String(error)
    }
    this.draw()
  }

  private async tick(): Promise<void> {
    if (this.paused || this.inFlight || this.quitting) {
      this.draw()
      return
    }
    this.inFlight = true
    try {
      this.frame = await this.bridge.call<Frame>("frame")
      this.error = ""
    } catch (error) {
      this.error = error instanceof BridgeError ? error.message : String(error)
    } finally {
      this.inFlight = false
    }
    this.draw()
  }

  private draw(): void {
    if (this.quitting) return
    const width = this.renderer.width
    const script = this.info?.script ? this.info.script.split("/").pop() : "no script"
    const log = this.info?.console ? `${this.info.console} screen` : this.info?.log ? this.info.log.split("/").pop() : "no log"
    const where = this.info
      ? `${script} · ${log}${this.info.pid ? ` · pid ${this.info.pid}` : ""}`
      : "looking for the run…"
    // A loud or unsafe volume is said at the top, whichever panels are shown.
    const audio = this.frame?.audio
    const loud = audio?.warning && audio.level && audio.level !== "ok" ? audio : null
    this.header.content = styled([[
      { text: " tvtop-max ", fg: theme.accentText, bold: true },
      { text: `v${VERSION} `, fg: theme.hint },
      loud
        ? { text: truncate(`🔊 ${loud.warning}`, Math.max(0, width - 24)), fg: loud.level === "unsafe" ? theme.error : theme.warn, bold: true }
        : { text: truncate(where, Math.max(0, width - 24)), fg: theme.textDim },
      ...(this.paused ? [{ text: "  paused", fg: theme.warn }] : []),
    ]])
    const keys = this.mode === "phone" ? KEYS_PHONE : KEYS_WIDE
    const waiting = bridgeStatus({
      startedAt: this.startedAt, now: Date.now(), frame: this.frame, info: this.info, error: this.error,
    })
    const flash = this.flash && this.flash.until > Date.now() ? this.flash.text : ""
    this.footer.content = styled([[
      this.error
        ? { text: truncate(` ${this.error}`, width), fg: theme.error }
        : flash
          ? { text: truncate(` ${flash}`, width), fg: theme.accentText }
          : waiting
            ? { text: truncate(` ${waiting}`, width), fg: theme.warn }
            : { text: truncate(` ${keys}`, width), fg: theme.hint },
    ]])
    for (const spec of PANELS) {
      const view = this.views.get(spec.id)
      if (!view) continue
      const inner = { width: Math.max(4, view.box.width - 2), height: Math.max(1, view.box.height - 2) }
      const sort = this.selection.sort(spec.id)
      const report: ScrollReport = { total: 0, offset: 0, maxOffset: 0, top: false, bottom: false }
      const shown = horizontalView(spec.id, {
        info: this.info,
        frame: this.frame,
        width: inner.width,
        height: inner.height,
        compact: this.mode === "phone",
        logOffset: this.logOffset,
        sort,
        scrollY: this.selection.offsetY(spec.id),
        report,
        armedPid: this.armedPid(),
      }, this.selection.offset(spec.id))
      this.selection.setLimit(spec.id, shown.maxOffset, shown.offset)
      this.selection.setLimitY(spec.id, report.maxOffset, report.offset)
      this.reports.set(spec.id, { report, shown: shown.lines.length })
      view.text.content = styled(shown.lines)
      const selected = this.selection.selected === spec.id
      const sorted = sort && sort !== spec.sorts?.[0] ? ` · ${sort}` : ""
      const scrolled = shown.maxOffset ? (shown.offset ? ` ⇆ ${shown.offset}/${shown.maxOffset}` : " ⇆") : ""
      const down = spec.id !== "logs" && report.maxOffset ? ` ↕ ${report.offset}/${report.maxOffset}` : ""
      view.box.title = ` ${selected ? "▸ " : ""}${spec.key} ${panelTitle(spec, { info: this.info, frame: this.frame })}${sorted}${scrolled}${down} `
      view.box.borderColor = selected ? theme.borderFocused : theme.border
    }
    const dock = dockLayout(this.minimized)
    this.dockSpans = dock.spans
    this.dock.visible = this.minimized.length > 0
    this.dock.content = styled([[{ text: truncate(dock.text, width), fg: theme.textDim }]])
    this.renderer.requestRender()
  }

  // -- mouse -----------------------------------------------------------------

  private armedPid(): number | null {
    return this.armed && this.armed.until > Date.now() ? this.armed.pid : null
  }

  private onPanelClick(id: PanelId, event: MouseEvent): void {
    if (event.button !== 0) return
    event.stopPropagation()
    const view = this.views.get(id)
    if (!view) return
    if (onMinimize(view.box, event.x, event.y)) {
      this.minimize(id)
      return
    }
    this.selection.selected = id
    if (id === "procs") this.onProcessClick(event.x - view.box.x - 1, event.y - view.box.y - 1)
    this.draw()
  }

  // A click inside the processes panel: its ⎘ copies the pid, its ✖ arms
  // and then kills.
  private onProcessClick(column: number, row: number): void {
    const drawn = this.reports.get("procs")
    if (!drawn) return
    const index = lineAtRow(drawn.report, row, drawn.shown)
    const proc = procAtLine({ frame: this.frame, sort: this.selection.sort("procs") }, index)
    if (!proc) return
    const name = proc.command ?? proc.name ?? ""
    if (column === PROC_COPY_COLUMN || column === PROC_COPY_COLUMN + 1) {
      const result = copyText(String(proc.pid), process.env, (c) => Bun.which(c), {
        osc52: (text) => this.renderer.copyToClipboardOSC52(text),
        spawn: spawnCopy,
      })
      this.say(result.ok ? `copied pid ${proc.pid} (${result.how})` : `could not copy pid ${proc.pid}: ${result.how}`)
    } else if (column === PROC_KILL_COLUMN || column === PROC_KILL_COLUMN + 1) {
      if (this.armedPid() === proc.pid) {
        this.armed = null
        this.say(`killing ${proc.pid}…`)
        this.bridge.call<{ pid: number; name?: string }>("kill", { pid: proc.pid }).then(
          (done) => {
            this.say(`killed ${done.pid}${done.name ? ` (${done.name})` : ""}`)
            void this.tick()
          },
          (error) => this.say(`could not kill ${proc.pid}: ${error instanceof Error ? error.message : String(error)}`),
        )
      } else {
        this.armed = { pid: proc.pid, until: Date.now() + KILL_CONFIRM_MS }
        this.say(`click ✖ again to kill ${proc.pid} ${name}`.trim())
        setTimeout(() => this.draw(), KILL_CONFIRM_MS + 100)
      }
    }
  }

  private onPanelWheel(id: PanelId, event: MouseEvent): void {
    const direction = event.scroll?.direction
    if (!direction) return
    const notches = Math.max(1, event.scroll?.delta ?? 1)
    let moved = false
    if (direction === "left" || direction === "right" || event.modifiers.shift) {
      const back = direction === "left" || (event.modifiers.shift && direction === "up")
      moved = this.selection.scrollX(id, back).ok
    } else {
      moved = this.scrollPanel(id, (direction === "down" ? 1 : -1) * WHEEL_STEP * notches).ok
    }
    // On a phone the page itself scrolls once the panel has no further to go.
    if (moved || this.mode !== "phone") event.stopPropagation()
    if (moved) this.draw()
  }

  private onDockClick(event: MouseEvent): void {
    if (event.button !== 0) return
    event.stopPropagation()
    const column = event.x - this.dock.x
    const hit = this.dockSpans.find((s) => column >= s.from && column < s.to)
    if (hit) this.restore(hit.id)
  }

  // ⊟: hide a panel. It waits in the dock above the footer, and its key or
  // a click there brings it back.
  minimize(id: PanelId): void {
    if (!this.visible.has(id)) return
    this.visible.delete(id)
    if (!this.minimized.includes(id)) this.minimized.push(id)
    if (this.selection.selected === id) this.selection.clear()
    const spec = PANELS.find((p) => p.id === id)!
    this.buildBody()
    this.say(`${spec.title} hidden · ${spec.key} or a click below shows it`)
    this.draw()
  }

  restore(id: PanelId): void {
    this.minimized = this.minimized.filter((m) => m !== id)
    this.visible.add(id)
    this.buildBody()
    this.draw()
  }

  // Move a panel's view down `delta` lines (up when negative). The log
  // counts back from its end, so it goes the other way round.
  scrollPanel(id: PanelId, delta: number): { ok: boolean; message: string } {
    if (id !== "logs") return this.selection.scrollY(id, delta)
    const lines = this.frame?.log_lines?.length ?? 0
    const drawn = this.reports.get("logs")?.report
    const back = drawn?.maxOffset ?? lines
    if (back <= 0) return { ok: false, message: "logs fits: nothing to scroll" }
    const before = this.logOffset
    this.logOffset = Math.max(0, Math.min(back, this.logOffset - delta))
    if (this.logOffset === before) return { ok: false, message: `logs: already at the ${delta > 0 ? "end" : "start"}` }
    return { ok: true, message: "" }
  }

  // -- keys ------------------------------------------------------------------

  private onKey(key: KeyEvent): void {
    const name = key.name
    if ((key.ctrl && name === "c") || name === "q" || name === "escape") {
      this.quit()
      return
    }
    const spec = panelForKey(name, key.shift)
    if (spec) {
      if (this.visible.has(spec.id)) {
        this.visible.delete(spec.id)
        if (this.selection.selected === spec.id) this.selection.clear()
      } else {
        this.visible.add(spec.id)
        this.minimized = this.minimized.filter((m) => m !== spec.id)
      }
      this.buildBody()
    } else if (name === "left") {
      const id = this.selection.cycle(drawOrder(this.mode, this.visible), key.shift)
      const picked = PANELS.find((p) => p.id === id)
      this.say(picked ? `${picked.title} selected · ↑↓ scroll${picked.sorts ? " · o sorts" : ""}${picked.scrollX ? " · → sideways" : ""}` : "no panels shown")
    } else if (name === "right") {
      const result = this.selection.scroll(key.shift)
      if (result.message) this.say(result.message)
    } else if (name === "o") {
      this.say(this.selection.nextSort().message)
    } else if (name === "d") {
      this.selection.clear()
      this.say("nothing selected")
    } else if (name === "s") {
      this.mode = this.mode === "phone" ? "wide" : "phone"
      this.buildBody()
    } else if (name === "p") {
      this.paused = !this.paused
    } else if (name === "r") {
      this.info = null
      void this.bridge.call("rescan").then(() => this.loadInfo(), () => this.loadInfo())
    } else if (this.selection.selected && name in VERTICAL_KEYS) {
      // A selected panel scrolls itself, so its "… N more" lines can be read
      // without hiding the other panels.
      const result = this.scrollPanel(this.selection.selected, VERTICAL_KEYS[name] * (key.shift ? 5 : 1))
      if (result.message) this.say(result.message)
    } else if (this.mode === "phone" && this.body instanceof ScrollBoxRenderable) {
      const step = name === "pagedown" || name === "space" ? 10 : name === "pageup" ? -10 : name === "down" || name === "j" ? 2 : name === "up" || name === "k" ? -2 : 0
      if (step) this.body.scrollBy(step)
      if (name === "home" || name === "g") this.body.scrollTop = 0
    } else {
      const lines = this.frame?.log_lines?.length ?? 0
      if (name === "up" || name === "k") this.logOffset = Math.min(lines, this.logOffset + 1)
      else if (name === "down" || name === "j") this.logOffset = Math.max(0, this.logOffset - 1)
      else if (name === "pageup") this.logOffset = Math.min(lines, this.logOffset + 10)
      else if (name === "pagedown") this.logOffset = Math.max(0, this.logOffset - 10)
      else if (name === "end" || name === "f") this.logOffset = 0
    }
    this.draw()
  }

  private say(text: string): void {
    this.flash = { text, until: Date.now() + 2500 }
    setTimeout(() => this.draw(), 2600)
  }

  redraw(): void {
    this.draw()
  }

  // Stops sampling; the tests end an App this way.
  stop(): void {
    this.quitting = true
    if (this.timer) clearInterval(this.timer)
    this.timer = null
  }

  quit(): void {
    if (this.quitting) return
    this.stop()
    this.bridge.close()
    this.renderer.destroy()
    process.exit(0)
  }
}
