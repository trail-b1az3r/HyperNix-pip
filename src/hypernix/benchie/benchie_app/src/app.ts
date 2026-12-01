// The Benchie screen: a list of benchmarks on the left, the selected one on
// the right, a key line at the bottom. Enter on a runnable benchmark opens
// the model form; a run shows its progress with a red spinner and pulse
// (red is for animation only); l shows leaderboards, h this machine's runs.

import {
  BoxRenderable,
  InputRenderable,
  InputRenderableEvents,
  StyledText,
  TextRenderable,
  bold,
  fg,
  type CliRenderer,
  type KeyEvent,
  type TextChunk,
} from "@opentui/core"

import { Bridge, BridgeError } from "./bridge.ts"
import {
  applyEvent,
  BADGE,
  boardLines,
  EMPTY_FORM,
  FIELD_LABEL,
  filterBenchmarks,
  formFields,
  KIND_HINT,
  listRow,
  modelSpec,
  newRun,
  pad,
  percent,
  progressBar,
  runLines,
  spinner,
  type Benchmark,
  type ModelForm,
  type RunState,
} from "./state.ts"
import { theme } from "./theme.ts"

export const VERSION = "0.73.1-dev1"

type Screen = "list" | "form" | "run" | "board" | "history"

export const KEYS: Record<Screen, string> = {
  list: "↑↓ select · enter run · / filter · l leaderboard · h history · q quit",
  form: "tab next field · ctrl+b backend · enter start · esc back",
  run: "c cancel · esc back (the run keeps going) · q quit",
  board: "esc back · q quit",
  history: "esc back · q quit",
}

type Line = { text: string; fg?: string; bold?: boolean }[]

function styled(lines: Line[]): StyledText {
  const chunks: TextChunk[] = []
  lines.forEach((line, i) => {
    if (i) chunks.push(fg(theme.text)("\n"))
    for (const part of line) {
      const chunk = fg(part.fg ?? theme.text)(part.text)
      chunks.push(part.bold ? bold(chunk) : chunk)
    }
  })
  return new StyledText(chunks)
}

const plain = (text: string, colour: string = theme.text): Line => [{ text, fg: colour }]

export class App {
  private benchmarks: Benchmark[] = []
  private query = ""
  private filtering = false
  private selected = 0
  private screen: Screen = "list"
  private form: ModelForm = { ...EMPTY_FORM }
  private field = 0
  private run: RunState | null = null
  private runRequest: number | null = null
  private boardText: Line[] = []
  private message = ""
  private frame = 0
  private timer: ReturnType<typeof setInterval> | null = null

  private root!: BoxRenderable
  private header!: TextRenderable
  private listBox!: BoxRenderable
  private listText!: TextRenderable
  private detailBox!: BoxRenderable
  private detailText!: TextRenderable
  private input!: InputRenderable
  private footer!: TextRenderable

  constructor(private renderer: CliRenderer, private bridge: Bridge) {
    this.bridge.onEvent = (event) => {
      if (!this.run) return
      this.run = applyEvent(this.run, event)
      this.draw()
    }
  }

  async start(): Promise<void> {
    this.renderer.setBackgroundColor(theme.background)
    this.build()
    this.renderer.keyInput.on("keypress", (key: KeyEvent) => this.onKey(key))
    this.draw()
    // The animation: only while something is running.
    this.timer = setInterval(() => {
      if (this.run && (this.run.status === "running" || this.run.status === "starting")) {
        this.frame += 1
        this.draw()
      }
    }, 100)
    try {
      this.benchmarks = await this.bridge.call<Benchmark[]>("list")
    } catch (error) {
      this.message = error instanceof BridgeError ? error.message : String(error)
    }
    this.draw()
  }

  private build(): void {
    const r = this.renderer
    this.root = new BoxRenderable(r, { id: "root", flexDirection: "column", width: "100%", height: "100%", backgroundColor: theme.background })
    this.header = new TextRenderable(r, { id: "header", content: "", height: 1, flexShrink: 0 })
    const body = new BoxRenderable(r, { id: "body", flexDirection: "row", flexGrow: 1, minHeight: 0 })
    this.listBox = new BoxRenderable(r, { id: "list", flexGrow: 3, border: true, borderStyle: "single", borderColor: theme.borderFocused, title: " benchmarks ", titleColor: theme.textDim, backgroundColor: theme.panel, paddingLeft: 1 })
    this.listText = new TextRenderable(r, { id: "list-text", content: "" })
    this.listBox.add(this.listText)
    this.detailBox = new BoxRenderable(r, { id: "detail", flexGrow: 2, border: true, borderStyle: "single", borderColor: theme.border, title: " details ", titleColor: theme.textDim, backgroundColor: theme.panel, paddingLeft: 1, flexDirection: "column" })
    this.detailText = new TextRenderable(r, { id: "detail-text", content: "", flexGrow: 1 })
    this.input = new InputRenderable(r, {
      id: "field", flexShrink: 0, placeholder: "", backgroundColor: theme.selection, focusedBackgroundColor: theme.selection,
      textColor: theme.text, focusedTextColor: theme.text, placeholderColor: theme.hint,
    })
    this.input.on(InputRenderableEvents.INPUT, () => this.onType())
    this.input.on(InputRenderableEvents.ENTER, () => this.onEnter())
    this.detailBox.add(this.detailText)
    this.detailBox.add(this.input)
    body.add(this.listBox)
    body.add(this.detailBox)
    this.footer = new TextRenderable(r, { id: "footer", content: "", fg: theme.hint, height: 1, flexShrink: 0 })
    this.root.add(this.header)
    this.root.add(body)
    this.root.add(this.footer)
    r.root.add(this.root)
    this.input.visible = false
  }

  private get visibleList(): Benchmark[] {
    return filterBenchmarks(this.benchmarks, this.query)
  }

  private get current(): Benchmark | undefined {
    return this.visibleList[this.selected]
  }

  // -- drawing ------------------------------------------------------------------

  private draw(): void {
    const width = Math.max(40, this.renderer.width)
    const running = this.run && (this.run.status === "running" || this.run.status === "starting")
    const head: Line = [{ text: " benchie ", fg: theme.text, bold: true }, { text: `${VERSION}  ·  bench a model on any benchmark`, fg: theme.textDim }]
    if (running) head.push({ text: `   ${spinner(this.frame)} `, fg: theme.pulse }, { text: `running ${this.run!.benchmark}`, fg: theme.textDim })
    this.header.content = styled([head])

    const listWidth = Math.max(30, Math.floor((width * 3) / 5) - 4)
    const rows = this.visibleList
    const lines: Line[] = []
    if (this.filtering || this.query) lines.push(plain(`/ ${this.query}${this.filtering ? "▏" : ""}`, theme.textDim))
    if (!rows.length) lines.push(plain(this.benchmarks.length ? "nothing matches the filter" : "loading…", theme.textMuted))
    rows.forEach((b, i) => {
      const text = listRow(b, listWidth)
      const on = i === this.selected
      lines.push([{ text: on ? "▸ " : "  ", fg: theme.text }, { text, fg: on ? theme.text : b.kind === "runnable" ? theme.textDim : theme.textMuted, bold: on }])
    })
    this.listText.content = styled(lines)
    this.listBox.borderColor = this.screen === "list" ? theme.borderFocused : theme.border
    this.detailBox.borderColor = this.screen === "list" ? theme.border : theme.borderFocused
    this.detailText.content = styled(this.detailLines(Math.max(20, width - listWidth - 8)))
    this.input.visible = this.screen === "form"
    const msg = this.message ? `   ${this.message}` : ""
    this.footer.content = styled([[{ text: KEYS[this.screen], fg: theme.hint }, { text: msg, fg: theme.textDim }]])
  }

  private detailLines(width: number): Line[] {
    const b = this.current
    if (this.screen === "run" && this.run) return this.runView(width)
    if (this.screen === "board" || this.screen === "history") return this.boardText
    if (!b) return [plain("no benchmark selected", theme.textMuted)]
    const lines: Line[] = [
      [{ text: `${b.icon} ${b.name}`, bold: true }],
      plain(`${BADGE[b.kind]} · by ${b.author}${b.gated ? " · gated" : ""}`, theme.textDim),
      plain(""),
      ...wrap(b.summary, width).map((t) => plain(t)),
      plain(""),
    ]
    if (b.dataset) lines.push(plain(`dataset  ${b.dataset} [${b.config ?? "default"}/${b.split ?? "test"}]`, theme.textDim))
    if (b.rows) lines.push(plain(`items    ${b.rows.toLocaleString()}`, theme.textDim))
    if (b.license) lines.push(plain(`license  ${b.license}`, theme.textDim))
    lines.push(plain(""))
    for (const t of wrap(KIND_HINT[b.kind], width)) lines.push(plain(t, theme.text))
    if (b.note) {
      lines.push(plain(""))
      for (const t of wrap(b.note, width)) lines.push(plain(t, theme.textMuted))
    }
    if (this.screen === "form") {
      lines.push(plain(""), [{ text: "model", bold: true }], plain(`backend  ${this.form.backend}   (ctrl+b to switch)`, theme.textDim))
      const fields = formFields(this.form)
      fields.forEach((f, i) => {
        const on = i === this.field
        lines.push([{ text: on ? "▸ " : "  " }, { text: pad(FIELD_LABEL[f], 26), fg: on ? theme.text : theme.textDim }, { text: on ? "" : String(this.form[f]), fg: theme.textDim }])
      })
    }
    return lines
  }

  private runView(width: number): Line[] {
    const run = this.run!
    const live = run.status === "running" || run.status === "starting"
    const bar = progressBar(run.seen, run.total, Math.max(10, width - 12))
    const lines: Line[] = [
      [{ text: live ? `${spinner(this.frame)} ` : run.status === "done" ? "✓ " : "· ", fg: live ? theme.pulse : theme.text }, { text: run.benchmark, bold: true }],
      plain(""),
      // The filled part pulses red while the run is going, and turns white when it ends.
      [{ text: bar.filled, fg: live ? (this.frame % 10 < 5 ? theme.pulse : theme.pulseDim) : theme.text }, { text: bar.rest, fg: theme.textMuted }, { text: `  ${percent(run.accuracy)}`, fg: theme.text }],
      plain(""),
      ...runLines(run).map((t) => plain(t, theme.textDim)),
    ]
    if (run.last) lines.push(plain(""), plain(`last  ${run.last.id}: ${run.last.skipped ? "skipped" : run.last.correct ? "right" : "wrong"}`, theme.textMuted))
    return lines
  }

  // -- keys ---------------------------------------------------------------------

  private onKey(key: KeyEvent): void {
    this.message = ""
    if (key.ctrl && key.name === "c") return this.quit()
    if (this.screen === "form") return this.formKey(key)
    if (this.filtering) return this.filterKey(key)
    if (key.name === "q") return this.quit()
    if (key.name === "escape") {
      this.screen = "list"
      return this.draw()
    }
    if (this.screen === "run" && key.name === "c" && this.runRequest !== null) {
      void this.bridge.call("cancel", { request: this.runRequest })
      this.message = "cancelling after the current item"
      return this.draw()
    }
    if (this.screen !== "list") return
    const n = this.visibleList.length
    if (key.name === "up" || key.name === "k") this.selected = Math.max(0, this.selected - 1)
    else if (key.name === "down" || key.name === "j") this.selected = Math.min(Math.max(0, n - 1), this.selected + 1)
    else if (key.name === "/" || key.sequence === "/") this.filtering = true
    else if (key.name === "return" || key.name === "enter") this.openForm()
    else if (key.name === "l") void this.showBoard()
    else if (key.name === "h") void this.showHistory()
    this.draw()
  }

  private filterKey(key: KeyEvent): void {
    if (key.name === "escape" || key.name === "return" || key.name === "enter") this.filtering = false
    else if (key.name === "backspace") this.query = this.query.slice(0, -1)
    else if (key.sequence && key.sequence.length === 1 && key.sequence >= " ") this.query += key.sequence
    this.selected = 0
    this.draw()
  }

  private openForm(): void {
    const b = this.current
    if (!b) return
    if (b.kind !== "runnable") {
      this.message = `${b.name}: ${KIND_HINT[b.kind]}`
      return
    }
    if (this.run && (this.run.status === "running" || this.run.status === "starting")) {
      this.screen = "run"
      return
    }
    this.screen = "form"
    this.field = 0
    // On the next tick: the Enter that opened the form is still being
    // dispatched, and a focused input would take it as "next field".
    setTimeout(() => this.loadField(), 0)
  }

  private loadField(): void {
    const f = formFields(this.form)[this.field]
    this.input.value = String(this.form[f])
    this.input.placeholder = FIELD_LABEL[f]
    // Visible before focus: OpenTUI does not focus a hidden renderable.
    this.input.visible = true
    this.input.focus()
    this.draw()
  }

  private onType(): void {
    if (this.screen !== "form") return
    const f = formFields(this.form)[this.field]
    ;(this.form as any)[f] = this.input.value
  }

  private formKey(key: KeyEvent): void {
    const fields = formFields(this.form)
    if (key.name === "escape") {
      this.input.blur()
      this.screen = "list"
      return this.draw()
    }
    if (key.name === "tab") {
      this.field = (this.field + (key.shift ? fields.length - 1 : 1)) % fields.length
      return this.loadField()
    }
    if (key.ctrl && key.name === "b") {
      this.form.backend = this.form.backend === "openai" ? "strife" : "openai"
      this.field = 0
      return this.loadField()
    }
  }

  private onEnter(): void {
    if (this.screen !== "form") return
    const fields = formFields(this.form)
    if (this.field < fields.length - 1) {
      this.field += 1
      return this.loadField()
    }
    void this.startRun()
  }

  private async startRun(): Promise<void> {
    const b = this.current
    if (!b) return
    const { spec, limit, error } = modelSpec(this.form)
    if (error || !spec) {
      this.message = error ?? "the model is not set"
      return this.draw()
    }
    this.input.blur()
    this.screen = "run"
    this.run = newRun(b.name, String(spec.model ?? spec.path), limit ?? b.rows)
    const request = this.bridge.request("run", { benchmark: b.id, model: spec, limit })
    this.runRequest = request.id
    this.draw()
    try {
      const record = await request.done
      if (this.run) this.run = applyEvent(this.run, { event: "done", status: record.status, summary: record.summary })
    } catch (err) {
      if (this.run) this.run = applyEvent(this.run, { event: "error", message: err instanceof Error ? err.message : String(err) })
    }
    this.runRequest = null
    this.draw()
  }

  private async showBoard(): Promise<void> {
    const b = this.current
    if (!b) return
    this.screen = "board"
    this.boardText = [plain(`${b.name}: loading leaderboards…`, theme.textDim)]
    this.draw()
    const width = Math.max(30, Math.floor(this.renderer.width / 2) - 6)
    try {
      const data = await this.bridge.call<any>("leaderboard", { benchmark: b.id })
      const lines: Line[] = [[{ text: `${b.icon} ${b.name}`, bold: true }], plain("")]
      if (data.published) {
        lines.push(plain(`published · ${data.published.page}`, theme.textDim))
        for (const t of boardLines("", data.published.rows, width).slice(1)) lines.push(plain(t))
        lines.push(plain(""))
      }
      const local = (data.local ?? []).map((r: any) => ({ model: `${r.model} (n=${r.scored})`, score: r.accuracy }))
      for (const t of boardLines("this machine", local, width, true)) lines.push(plain(t, theme.textDim))
      this.boardText = lines
    } catch (err) {
      this.boardText = [plain(`${b.name}: ${err instanceof Error ? err.message : String(err)}`, theme.textDim)]
    }
    this.draw()
  }

  private async showHistory(): Promise<void> {
    this.screen = "history"
    this.boardText = [plain("loading runs…", theme.textDim)]
    this.draw()
    try {
      const runs = await this.bridge.call<any[]>("runs")
      this.boardText = [[{ text: "runs on this machine", bold: true }], plain("")]
      if (!runs.length) this.boardText.push(plain("none yet", theme.textMuted))
      for (const r of runs.slice(0, 40)) {
        const acc = r.summary?.accuracy
        this.boardText.push(plain(`${pad(r.benchmark, 16)} ${pad(String(r.model), 22)} ${pad(r.status, 9)} ${acc === null || acc === undefined ? "" : percent(acc)}`, theme.textDim))
      }
    } catch (err) {
      this.boardText = [plain(err instanceof Error ? err.message : String(err), theme.textDim)]
    }
    this.draw()
  }

  quit(): void {
    if (this.timer) clearInterval(this.timer)
    void this.bridge.call("quit").catch(() => {})
    this.bridge.close()
    this.renderer.destroy()
    process.exit(0)
  }
}

export function wrap(text: string, width: number): string[] {
  const out: string[] = []
  let line = ""
  for (const word of text.split(/\s+/).filter(Boolean)) {
    if ((line + " " + word).trim().length > width && line) {
      out.push(line)
      line = word
    } else line = (line + " " + word).trim()
  }
  if (line) out.push(line)
  return out
}
