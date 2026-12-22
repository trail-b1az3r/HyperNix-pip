// The hyped-pro screen, laid out the way Claude Code's is: a welcome box,
// the conversation as a transcript ("> " for the person, "⏺" for the model
// and the tools it ran, "⎿" for what came back), a working line with a
// spinner, elapsed time and tokens, a bordered prompt with menus for /
// commands and @ files, permission prompts, and a status line with the
// mode shift+tab cycles. Colours come from theme.ts, the site's palette.

import {
  BoxRenderable,
  DiffRenderable,
  InputRenderable,
  InputRenderableEvents,
  MarkdownRenderable,
  ScrollBoxRenderable,
  SelectRenderable,
  SelectRenderableEvents,
  SyntaxStyle,
  TextAttributes,
  TextareaRenderable,
  TextRenderable,
  type CliRenderer,
  type KeyEvent,
  type Renderable,
} from "@opentui/core"

import { Bridge, BridgeError } from "./bridge.ts"
import { COMMANDS, completions, modeFromWord, parseInput, type Command } from "./commands.ts"
import { EditorState, listingOptions, lineCount, type Listing } from "./files.ts"
import { branchBadge, diffStats, GIT_USAGE, logLines, parseGit, splitDiff, statusLines, type RepoStatus } from "./git.ts"
import { historyPath, PromptHistory } from "./history.ts"
import { MEMORY_FILE, addNote, systemWithMemory } from "./memory.ts"
import { applyCompletion, extractMentions, mentionAt, rankNames, splitQuery, withAttachments, type Attached, type Mention } from "./mentions.ts"
import { Allowances, CHOICES, modeLabel, nextMode, systemFor, type Choice, type Mode } from "./modes.ts"
import { loadPrefs, savePrefs, type Prefs } from "./prefs.ts"
import {
  describeNoodleEvent,
  findModel,
  displayName,
  modelLabel,
  needsDownload,
  Session,
  type Catalog,
  type Entry,
  type ModelInfo,
} from "./session.ts"
import { clip, runShell, shellContext, type ShellResult } from "./shell.ts"
import { doneLine, estimateTokens, pickVerb, shortcutsText, workingLine } from "./status.ts"
import { theme } from "./theme.ts"
import { BULLET, TIPS, hanging, tildify, toolTitle, welcomeLines } from "./transcript.ts"

export const VERSION = "0.73.4-dev1"

const MENU_ROWS = 8
const ARM_MS = 2000

export interface AppOptions {
  model?: string
  // For tests: where the workspace is, how to leave, how ! commands run,
  // and whether prompt history is kept on disk.
  cwd?: string
  exit?: (code: number) => void
  shell?: (command: string, cwd: string) => Promise<ShellResult>
  historyFile?: string | null
}

interface MenuItem {
  label: string
  detail: string
  value: string
  dir?: boolean
}

interface Menu {
  kind: "slash" | "mention"
  items: MenuItem[]
  selected: number
  mention?: Mention
}

interface Question {
  title: string
  detail: string
  prompt: string
  options: { label: string; choice: Choice }[]
  selected: number
  resolve: (choice: Choice) => void
}

interface Busy {
  verb: string
  startedAt: number
  tokens: number
  requestId?: number
  noodle?: string
  interruptible: boolean
}

export class App {
  private session = new Session()
  private catalog: Catalog | null = null
  private model: ModelInfo | undefined
  private prefs: Prefs
  private mode: Mode = "default"
  private allowances = new Allowances()
  private history: PromptHistory
  private busy: Busy | null = null
  private frame = 0
  private ticker: ReturnType<typeof setInterval> | null = null
  private showThinking = false
  private enableTools = true
  private lastLog = ""
  private git: RepoStatus | null = null
  private memory: string | null = null
  private pendingShell: string[] = []
  private menu: Menu | null = null
  private menuToken = 0
  private listings = new Map<string, Listing>()
  private questions: Question[] = []
  private ctrlCArmedUntil = 0
  private escArmedUntil = 0
  private pickerMode: "models" | "files" = "models"
  private editor: { state: EditorState; box: BoxRenderable; area: TextareaRenderable; status: TextRenderable; armed: boolean } | null = null
  private quitting = false
  private ids = 0
  private readonly cwd: string

  private readonly markdownStyle: SyntaxStyle
  private root!: BoxRenderable
  private transcript!: ScrollBoxRenderable
  private working!: TextRenderable
  private consentBox!: BoxRenderable
  private consentText!: TextRenderable
  private pickerBox!: BoxRenderable
  private picker!: SelectRenderable
  private promptBox!: BoxRenderable
  private promptMark!: TextRenderable
  private input!: InputRenderable
  private menuBox!: BoxRenderable
  private menuRows: TextRenderable[] = []
  private shortcuts!: TextRenderable
  private footerLeft!: TextRenderable
  private footerRight!: TextRenderable

  constructor(
    private renderer: CliRenderer,
    private bridge: Bridge,
    private options: AppOptions = {},
  ) {
    this.cwd = options.cwd ?? process.env.HYPED_PRO_WORKSPACE ?? process.cwd()
    this.prefs = loadPrefs()
    this.showThinking = this.prefs.showThinking ?? false
    this.enableTools = this.prefs.enableTools ?? true
    const file = options.historyFile === undefined ? historyPath() : options.historyFile
    this.history = file ? PromptHistory.load(file) : new PromptHistory()
    this.markdownStyle = SyntaxStyle.fromStyles({
      default: { fg: theme.text },
      "markup.heading": { fg: theme.accentText, bold: true },
      "markup.strong": { fg: theme.text, bold: true },
      "markup.italic": { fg: theme.text, italic: true },
      "markup.strikethrough": { fg: theme.textMuted },
      "markup.raw": { fg: theme.accentText },
      "markup.raw.block": { fg: theme.textDim },
      "markup.quote": { fg: theme.textMuted, italic: true },
      "markup.list": { fg: theme.accent },
      "markup.link": { fg: theme.accentText, underline: true },
      "markup.link.label": { fg: theme.accentText },
      "markup.link.url": { fg: theme.textMuted, underline: true },
      keyword: { fg: theme.accentText },
      string: { fg: theme.ok },
      comment: { fg: theme.hint, italic: true },
      number: { fg: theme.accentText },
      function: { fg: theme.text, bold: true },
      type: { fg: theme.textDim },
    })
    this.bridge.onLog = (line) => this.onBridgeLog(line)
    this.bridge.onEvent = (event) => this.onBridgeEvent(event)
  }

  // For tests: what the app holds, without reaching into the screen.
  get state(): { mode: Mode; busy: boolean; menu: Menu | null; questions: number; entries: Entry[]; input: string; memory: string | null; allowed: string[] } {
    return {
      mode: this.mode,
      busy: this.busy !== null,
      menu: this.menu,
      questions: this.questions.length,
      entries: this.session.entries,
      input: this.input?.value ?? "",
      memory: this.memory,
      allowed: this.allowances.list,
    }
  }

  async start(): Promise<void> {
    this.renderer.setBackgroundColor(theme.background)
    this.build()
    this.renderer.keyInput.on("keypress", (key: KeyEvent) => this.onKey(key))
    this.welcome()
    this.input.focus()
    await this.loadCatalog()
    try {
      // Tell the bridge this client can answer consent questions and show
      // tool activity. An older bridge answers "unknown command"; then
      // gated tools are refused there, which is the safe way round.
      await this.bridge.call("hello", { features: ["consent", "events"] })
    } catch {
      // older bridge
    }
    await Promise.all([this.refreshGit(), this.loadMemory()])
    this.refreshFooter()
  }

  private nextId(prefix: string): string {
    return `${prefix}-${++this.ids}`
  }

  // -- layout -------------------------------------------------------------

  private build(): void {
    const r = this.renderer
    this.root = new BoxRenderable(r, {
      id: "root",
      flexDirection: "column",
      width: "100%",
      height: "100%",
      backgroundColor: theme.background,
      paddingLeft: 1,
      paddingRight: 1,
      paddingTop: 1,
    })

    this.transcript = new ScrollBoxRenderable(r, {
      id: "transcript",
      flexGrow: 1,
      stickyScroll: true,
      stickyStart: "bottom",
      contentOptions: { flexDirection: "column", gap: 1, paddingRight: 1 },
      scrollbarOptions: { trackOptions: { foregroundColor: theme.borderFocused, backgroundColor: theme.panel } },
    })

    this.working = new TextRenderable(r, { id: "working", content: "", fg: theme.accentText, height: 1, flexShrink: 0, marginTop: 1, visible: false })

    this.consentBox = new BoxRenderable(r, {
      id: "consent",
      border: true,
      borderStyle: "rounded",
      borderColor: theme.accent,
      backgroundColor: theme.background,
      flexShrink: 0,
      marginTop: 1,
      paddingLeft: 1,
      paddingRight: 1,
      visible: false,
    })
    this.consentText = new TextRenderable(r, { id: "consent-text", content: "", fg: theme.text, wrapMode: "word" })
    this.consentBox.add(this.consentText)

    this.pickerBox = new BoxRenderable(r, {
      id: "picker",
      border: true,
      borderStyle: "rounded",
      borderColor: theme.accent,
      title: " models ",
      titleColor: theme.accentText,
      backgroundColor: theme.panel,
      height: 14,
      flexShrink: 0,
      marginTop: 1,
      visible: false,
    })
    this.picker = new SelectRenderable(r, {
      id: "picker-list",
      flexGrow: 1,
      backgroundColor: theme.panel,
      focusedBackgroundColor: theme.panel,
      textColor: theme.text,
      focusedTextColor: theme.text,
      selectedBackgroundColor: theme.selection,
      selectedTextColor: theme.accentText,
      descriptionColor: theme.hint,
      selectedDescriptionColor: theme.textDim,
      showDescription: true,
      showScrollIndicator: true,
      wrapSelection: true,
    })
    this.picker.on(SelectRenderableEvents.ITEM_SELECTED, (_index: number, option: { value?: any }) => {
      if (this.pickerMode === "files") {
        const value = option?.value as { path: string; dir: boolean } | undefined
        if (!value) return
        if (value.dir) void this.browse(value.path)
        else {
          this.closePicker()
          void this.openEditor(value.path)
        }
        return
      }
      if (option?.value) this.selectModel(option.value as ModelInfo)
      this.closePicker()
    })
    this.pickerBox.add(this.picker)

    this.promptBox = new BoxRenderable(r, {
      id: "prompt",
      flexDirection: "row",
      border: true,
      borderStyle: "rounded",
      borderColor: theme.promptBorder,
      backgroundColor: theme.background,
      height: 3,
      flexShrink: 0,
      marginTop: 1,
      paddingLeft: 1,
      paddingRight: 1,
    })
    this.promptMark = new TextRenderable(r, { id: "prompt-mark", content: "> ", fg: theme.text, width: 2, flexShrink: 0 })
    this.input = new InputRenderable(r, {
      id: "prompt-input",
      flexGrow: 1,
      placeholder: 'Try "explain @src/app.ts" — ? for shortcuts',
      backgroundColor: theme.background,
      focusedBackgroundColor: theme.background,
      textColor: theme.text,
      focusedTextColor: theme.text,
      placeholderColor: theme.hint,
    })
    this.input.on(InputRenderableEvents.ENTER, () => this.submit())
    this.input.on(InputRenderableEvents.INPUT, () => this.onInput())
    this.promptBox.add(this.promptMark)
    this.promptBox.add(this.input)

    this.menuBox = new BoxRenderable(r, { id: "menu", flexDirection: "column", flexShrink: 0, paddingLeft: 2, visible: false })
    for (let i = 0; i < MENU_ROWS; i++) {
      const row = new TextRenderable(r, { id: `menu-${i}`, content: "", fg: theme.textDim, height: 1, visible: false })
      this.menuRows.push(row)
      this.menuBox.add(row)
    }

    this.shortcuts = new TextRenderable(r, { id: "shortcuts", content: shortcutsText(), fg: theme.textDim, flexShrink: 0, paddingLeft: 2, visible: false })

    const footer = new BoxRenderable(r, { id: "footer", flexDirection: "row", height: 1, flexShrink: 0, paddingLeft: 2 })
    this.footerLeft = new TextRenderable(r, { id: "footer-left", content: "? for shortcuts", fg: theme.hint })
    this.footerRight = new TextRenderable(r, { id: "footer-right", content: "", fg: theme.hint, flexShrink: 0 })
    footer.add(this.footerLeft)
    footer.add(new BoxRenderable(r, { id: "footer-spacer", flexGrow: 1 }))
    footer.add(this.footerRight)

    this.root.add(this.transcript)
    this.root.add(this.working)
    this.root.add(this.consentBox)
    this.root.add(this.pickerBox)
    this.root.add(this.promptBox)
    this.root.add(this.menuBox)
    this.root.add(this.shortcuts)
    this.root.add(footer)
    r.root.add(this.root)
    this.refreshFooter()
  }

  // -- transcript -----------------------------------------------------------

  private welcome(): void {
    const r = this.renderer
    const outer = new BoxRenderable(r, { id: this.nextId("welcome"), flexDirection: "column" })
    const box = new BoxRenderable(r, {
      id: this.nextId("welcome-box"),
      border: true,
      borderStyle: "rounded",
      borderColor: theme.accent,
      flexDirection: "column",
      paddingLeft: 1,
      paddingRight: 1,
      alignSelf: "flex-start",
    })
    const lines = welcomeLines({
      version: VERSION,
      cwd: tildify(this.cwd),
      model: this.model ? modelLabel(this.model) : undefined,
    })
    for (const [i, line] of lines.entries()) {
      box.add(new TextRenderable(r, {
        id: this.nextId("welcome-line"),
        content: line,
        fg: i === 0 ? theme.text : theme.textDim,
        attributes: i === 0 ? TextAttributes.BOLD : 0,
      }))
    }
    outer.add(box)
    outer.add(new TextRenderable(r, { id: this.nextId("tips"), content: "\n" + TIPS.join("\n"), fg: theme.textDim, paddingLeft: 1 }))
    this.transcript.add(outer)
  }

  private renderEntry(entry: Entry): Renderable {
    const r = this.renderer
    const id = `entry-${entry.id}`
    if (entry.role === "user") {
      return new TextRenderable(r, { id, content: `> ${entry.text}`, fg: theme.textDim, wrapMode: "word" })
    }
    if (entry.role === "note" || entry.role === "error") {
      return new TextRenderable(r, {
        id,
        content: entry.text,
        fg: entry.role === "error" ? theme.error : theme.textDim,
        wrapMode: "word",
        paddingLeft: 2,
      })
    }
    if (entry.role === "tool" || entry.role === "shell") {
      const box = new BoxRenderable(r, { id, flexDirection: "column" })
      const head = new BoxRenderable(r, { id: `${id}-head`, flexDirection: "row" })
      const color = entry.ok === false ? theme.error : entry.ok ? theme.ok : theme.textDim
      head.add(new TextRenderable(r, { id: `${id}-bullet`, content: entry.role === "shell" ? "! " : `${BULLET} `, fg: entry.role === "shell" ? theme.accentText : color, width: 2, flexShrink: 0 }))
      head.add(new TextRenderable(r, { id: `${id}-title`, content: entry.text, fg: theme.text, attributes: TextAttributes.BOLD, wrapMode: "word" }))
      box.add(head)
      if (entry.output !== undefined) {
        const { lines, hidden } = clip(entry.output, entry.role === "shell" ? 12 : 6)
        box.add(new TextRenderable(r, { id: `${id}-out`, content: hanging(lines, hidden), fg: entry.ok === false ? theme.error : theme.textDim, wrapMode: "char" }))
      }
      return box
    }

    const row = new BoxRenderable(r, { id, flexDirection: "row" })
    row.add(new TextRenderable(r, { id: `${id}-bullet`, content: `${BULLET} `, fg: theme.text, width: 2, flexShrink: 0 }))
    const body = new BoxRenderable(r, { id: `${id}-body-box`, flexDirection: "column", flexGrow: 1, flexShrink: 1 })
    if (entry.thinking && this.showThinking) {
      body.add(new TextRenderable(r, {
        id: `${id}-thinking`,
        content: `✻ Thinking…\n${entry.thinking.trim()}`,
        fg: theme.textMuted,
        attributes: TextAttributes.ITALIC,
        wrapMode: "word",
        marginBottom: 1,
      }))
    }
    body.add(this.markdown(`${id}-body`, entry.text || "(no reply)"))
    const meta = [
      entry.model ? displayName(entry.model) : "",
      entry.ms !== undefined ? doneLine(entry.ms, entry.tokens ?? 0) : "",
      entry.cancelled ? "interrupted" : "",
    ].filter(Boolean).join(" · ")
    if (meta) body.add(new TextRenderable(r, { id: `${id}-meta`, content: meta, fg: theme.hint }))
    row.add(body)
    return row
  }

  private markdown(id: string, text: string): Renderable {
    try {
      return new MarkdownRenderable(this.renderer, { id, content: text, syntaxStyle: this.markdownStyle, fg: theme.text, conceal: true })
    } catch {
      return new TextRenderable(this.renderer, { id, content: text, fg: theme.text, wrapMode: "word" })
    }
  }

  private show(entry: Entry): void {
    this.transcript.add(this.renderEntry(entry))
  }

  private note(text: string): void {
    this.show(this.session.add("note", text))
  }

  private error(text: string, code?: string): void {
    this.show(this.session.add("error", code ? `${code}  ${text}` : text))
  }

  private clearTranscript(): void {
    for (const child of [...this.transcript.getChildren()]) {
      this.transcript.remove(child)
      child.destroyRecursively()
    }
  }

  private redrawTranscript(): void {
    this.clearTranscript()
    this.welcome()
    for (const entry of this.session.entries) this.show(entry)
  }

  // -- status -----------------------------------------------------------------

  private refreshFooter(): void {
    if (this.quitting) return
    const now = Date.now()
    let left = "? for shortcuts"
    let color: string = theme.hint
    if (now < this.ctrlCArmedUntil) left = "Press Ctrl-C again to exit"
    else if (now < this.escArmedUntil) left = "Esc again to clear"
    else if (this.input?.value.startsWith("!")) {
      left = "! shell mode — runs in the workspace"
      color = theme.accentText
    } else if (this.input?.value.startsWith("#")) {
      left = `# adds a note to ${MEMORY_FILE}`
      color = theme.textDim
    } else if (modeLabel(this.mode)) {
      left = modeLabel(this.mode)
      color = this.mode === "plan" ? theme.textDim : theme.accentText
    }
    this.footerLeft.content = left
    this.footerLeft.fg = color
    const model = this.model ? modelLabel(this.model) : this.catalog ? "no model" : "loading models…"
    this.footerRight.content = [
      model,
      this.git ? branchBadge(this.git, 24) : "",
      this.enableTools ? "" : "tools off",
    ].filter(Boolean).join(" · ")
  }

  private refreshPromptMark(): void {
    if (this.quitting) return
    const value = this.input.value
    const shell = value.startsWith("!")
    const memo = value.startsWith("#")
    this.promptMark.content = shell ? "! " : memo ? "# " : "> "
    this.promptMark.fg = shell ? theme.accentText : memo ? theme.textDim : theme.text
    this.promptBox.borderColor = shell ? theme.accent : this.busy ? theme.border : theme.promptBorder
  }

  private refreshWorking(): void {
    if (this.quitting) return
    const busy = this.busy
    if (!busy) {
      this.working.visible = false
      return
    }
    this.working.visible = true
    this.working.content = workingLine({
      frame: this.frame,
      verb: busy.verb,
      startedAt: busy.startedAt,
      now: Date.now(),
      tokens: busy.tokens,
      detail: this.lastLog,
      interruptible: busy.interruptible,
    })
  }

  private setBusy(verb: string | null, extra: Partial<Busy> = {}): void {
    if (verb === null) {
      this.busy = null
      if (this.ticker) clearInterval(this.ticker)
      this.ticker = null
      this.lastLog = ""
    } else {
      this.busy = { verb, startedAt: Date.now(), tokens: 0, interruptible: true, ...extra }
      if (!this.ticker) {
        this.ticker = setInterval(() => {
          this.frame++
          this.refreshWorking()
          if (this.ctrlCArmedUntil || this.escArmedUntil) this.refreshFooter()
        }, 120)
      }
    }
    this.refreshWorking()
    this.refreshPromptMark()
  }

  private onBridgeLog(line: string): void {
    this.lastLog = line.replace(/^\[hyped-pro-bridge\]\s*/, "").slice(0, 80)
    if (this.busy) this.refreshWorking()
  }

  // -- the prompt's menus ---------------------------------------------------

  private onInput(): void {
    this.shortcuts.visible = false
    this.escArmedUntil = 0
    this.refreshPromptMark()
    this.refreshFooter()
    void this.refreshMenu()
  }

  private async refreshMenu(): Promise<void> {
    const value = this.input.value
    const token = ++this.menuToken
    const slash = completions(value)
    if (slash.length) {
      this.setMenu({
        kind: "slash",
        selected: 0,
        items: slash.slice(0, MENU_ROWS).map((c: Command) => ({ label: c.usage, detail: c.summary, value: c.name })),
      })
      return
    }
    const cursor = Math.min(this.input.cursorOffset ?? value.length, value.length)
    const mention = value.startsWith("!") ? null : mentionAt(value, cursor)
    if (!mention) {
      this.setMenu(null)
      return
    }
    const { dir, name } = splitQuery(mention.query)
    let listing = this.listings.get(dir)
    if (!listing) {
      try {
        listing = await this.bridge.call<Listing>("files_list", { path: dir })
        this.listings.set(dir, listing)
      } catch {
        if (token === this.menuToken) this.setMenu(null)
        return
      }
    }
    if (token !== this.menuToken) return // typed on meanwhile
    const byName = new Map(listing.entries.map((e) => [e.name, e]))
    const names = rankNames(listing.entries.map((e) => e.name), name, MENU_ROWS)
    const prefix = dir === "." ? "" : `${dir.replace(/\/+$/, "")}/`
    const items = names.map((n) => {
      const e = byName.get(n)!
      return { label: `@${prefix}${n}${e.dir ? "/" : ""}`, detail: e.dir ? "folder" : "", value: `${prefix}${n}`, dir: e.dir }
    })
    this.setMenu(items.length ? { kind: "mention", items, selected: 0, mention } : null)
  }

  private setMenu(menu: Menu | null): void {
    this.menu = menu && menu.items.length ? menu : null
    this.drawMenu()
  }

  private drawMenu(): void {
    if (this.quitting) return
    const menu = this.menu
    this.menuBox.visible = menu !== null
    const width = menu ? Math.max(...menu.items.map((i) => i.label.length)) + 2 : 0
    for (const [i, row] of this.menuRows.entries()) {
      const item = menu?.items[i]
      row.visible = Boolean(item)
      if (!item || !menu) continue
      const selected = i === menu.selected
      row.content = `${selected ? "❯ " : "  "}${item.label.padEnd(width)}${item.detail}`
      row.fg = selected ? theme.accentText : theme.textDim
    }
  }

  // Tab, or enter on a highlighted row: fill it in. A command that takes
  // no arguments runs at once on enter.
  private acceptMenu(run: boolean): void {
    const menu = this.menu
    if (!menu) return
    const item = menu.items[menu.selected]
    if (!item) return
    if (menu.kind === "slash") {
      const command = COMMANDS.find((c) => c.name === item.value)
      const takesArgs = Boolean(command && /[<[]/.test(command.usage))
      this.input.value = `/${item.value}${takesArgs ? " " : ""}`
      this.input.cursorOffset = this.input.value.length
      this.setMenu(null)
      if (run && !takesArgs) this.submit()
      return
    }
    if (menu.mention) {
      const { text, cursor } = applyCompletion(this.input.value, menu.mention, item.value, Boolean(item.dir))
      this.input.value = text
      this.input.cursorOffset = cursor
      if (item.dir) void this.refreshMenu()
      else this.setMenu(null)
    }
  }

  // -- keys -------------------------------------------------------------------

  private onKey(key: KeyEvent): void {
    const now = Date.now()
    if (key.ctrl && key.name === "c") {
      key.preventDefault()
      if (this.editor) {
        this.closeEditor()
        return
      }
      if (this.input.value) {
        this.input.value = ""
        this.onInput()
        return
      }
      if (now < this.ctrlCArmedUntil) {
        this.quit()
        return
      }
      this.ctrlCArmedUntil = now + ARM_MS
      this.refreshFooter()
      setTimeout(() => this.refreshFooter(), ARM_MS + 50)
      return
    }
    if (this.questions.length) {
      key.preventDefault()
      this.answerKey(key)
      return
    }
    if (this.editor) {
      if (key.ctrl && key.name === "s") {
        void this.saveEditor()
        return
      }
      if (key.name === "escape") {
        this.closeEditor()
        return
      }
      if (this.editor.armed) {
        this.editor.armed = false
        this.refreshEditorStatus()
      }
      return
    }
    if (this.pickerBox.visible) {
      if (key.name === "escape" || (key.ctrl && key.name === "p")) {
        key.preventDefault()
        this.closePicker()
      }
      return
    }
    if ((key.name === "tab" && key.shift) || key.name === "backtab") {
      key.preventDefault()
      this.setMode(nextMode(this.mode))
      return
    }
    if (this.menu) {
      const n = this.menu.items.length
      if (key.name === "up" || (key.ctrl && key.name === "p")) {
        key.preventDefault()
        this.menu.selected = (this.menu.selected + n - 1) % n
        this.drawMenu()
        return
      }
      if (key.name === "down" || (key.ctrl && key.name === "n")) {
        key.preventDefault()
        this.menu.selected = (this.menu.selected + 1) % n
        this.drawMenu()
        return
      }
      if (key.name === "tab") {
        key.preventDefault()
        this.acceptMenu(false)
        return
      }
      if (key.name === "return" || key.name === "enter") {
        // A command typed in full runs as typed; otherwise take the row.
        const exact = this.menu.kind === "slash" && this.input.value.slice(1).toLowerCase() === this.menu.items[this.menu.selected]?.value
        if (!exact) {
          key.preventDefault()
          this.acceptMenu(true)
        }
        return
      }
      if (key.name === "escape") {
        key.preventDefault()
        this.setMenu(null)
        return
      }
    }
    if (key.ctrl && key.name === "p") {
      key.preventDefault()
      this.openPicker()
      return
    }
    if (key.ctrl && key.name === "n") {
      key.preventDefault()
      this.newSession()
      return
    }
    if (key.ctrl && key.name === "o") {
      key.preventDefault()
      void this.command("thinking", [], "")
      return
    }
    if (key.name === "escape") {
      key.preventDefault()
      if (this.shortcuts.visible) this.shortcuts.visible = false
      else if (this.busy) void this.stop()
      else if (this.input.value) {
        if (now < this.escArmedUntil) {
          this.input.value = ""
          this.onInput()
        } else {
          this.escArmedUntil = now + ARM_MS
          this.refreshFooter()
          setTimeout(() => this.refreshFooter(), ARM_MS + 50)
        }
      }
      return
    }
    if ((key.sequence === "?" || key.name === "?") && !this.input.value && !key.ctrl && !key.meta) {
      key.preventDefault()
      this.shortcuts.visible = !this.shortcuts.visible
      return
    }
    if (key.name === "up" && !key.ctrl) {
      const older = this.history.up(this.input.value)
      if (older !== null) {
        key.preventDefault()
        this.setInput(older)
      }
      return
    }
    if (key.name === "down" && !key.ctrl) {
      const newer = this.history.down()
      if (newer !== null) {
        key.preventDefault()
        this.setInput(newer)
      }
      return
    }
    if (key.name === "pageup") this.transcript.scrollBy(-10)
    if (key.name === "pagedown") this.transcript.scrollBy(10)
  }

  private setInput(text: string): void {
    this.input.value = text
    this.input.cursorOffset = text.length
    this.refreshPromptMark()
    this.refreshFooter()
    this.setMenu(null)
  }

  private setMode(mode: Mode): void {
    this.mode = mode
    this.refreshFooter()
  }

  private openPicker(): void {
    if (!this.catalog) return
    this.pickerMode = "models"
    this.pickerBox.title = " models "
    const models = this.catalog.models
    this.picker.options = models.map((m) => ({
      name: `${displayName(m.short)}${m.badge ? `  ${m.badge}` : ""}`,
      description: `${this.catalog?.providers[m.vendor]?.label ?? m.vendor} · ${m.repo}`,
      value: m,
    }))
    const current = models.findIndex((m) => m.short === this.model?.short)
    if (current >= 0) this.picker.setSelectedIndex(current)
    this.pickerBox.visible = true
    this.setMenu(null)
    this.picker.focus()
  }

  private closePicker(): void {
    this.pickerBox.visible = false
    this.input.focus()
  }

  // -- actions ----------------------------------------------------------------

  private async loadCatalog(): Promise<void> {
    try {
      this.catalog = await this.bridge.call<Catalog>("catalog")
    } catch (e) {
      const err = e as BridgeError
      this.error(`could not reach the Python side of hyped-pro: ${err.message}`, err.code)
      return
    }
    const wanted = this.options.model ?? process.env.HYPED_PRO_MODEL ?? this.prefs.model
    let found = wanted ? findModel(this.catalog.models, wanted).model : undefined
    if (wanted && !found) found = await this.resolveModel(wanted, false)
    if (wanted && !found) this.note(`No model called "${wanted}" — using ${this.catalog.models[0]?.short}.`)
    this.model = found ?? this.catalog.models[0]
    this.refreshFooter()
    if (!this.session.entries.length) this.redrawTranscript()
  }

  private async loadMemory(): Promise<void> {
    try {
      const file = await this.bridge.call<{ content: string; exists: boolean }>("file_read", { path: MEMORY_FILE })
      this.memory = file.exists ? file.content : null
    } catch {
      this.memory = null
    }
  }

  // A model the catalog does not list: a path to a .gguf or a model
  // folder, a name in ~/.hypernix/models, or a Hugging Face repo id
  // (org/name, or org/name:file.gguf). The Python side decides; this
  // only remembers what it said, so the picker shows it from then on.
  private async resolveModel(name: string, report: boolean): Promise<ModelInfo | undefined> {
    if (!this.catalog) return undefined
    try {
      const model = await this.bridge.call<ModelInfo>("resolve", { model: name })
      if (!this.catalog.models.some((m) => m.short === model.short)) this.catalog.models.push(model)
      return model
    } catch (e) {
      if (report) {
        const err = e as BridgeError
        this.error(err.message, err.code)
      }
      return undefined
    }
  }

  private selectModel(model: ModelInfo): void {
    this.model = model
    this.prefs.model = model.short
    savePrefs(this.prefs)
    this.refreshFooter()
    this.note(`Model: ${modelLabel(model)}`)
  }

  private newSession(): void {
    if (this.busy) return
    this.session.clear()
    this.pendingShell = []
    this.redrawTranscript()
  }

  private submit(): void {
    if (this.busy) return // esc stops the running reply first
    const raw = this.input.value
    this.input.value = ""
    this.setMenu(null)
    this.shortcuts.visible = false
    this.refreshPromptMark()
    this.refreshFooter()
    if (raw.trim()) this.history.push(raw)
    const text = raw.trim()
    if (text.startsWith("!")) {
      void this.shell(text.slice(1).trim())
      return
    }
    if (text.startsWith("#") && !text.startsWith("##")) {
      void this.remember(text.slice(1))
      return
    }
    const parsed = parseInput(raw)
    switch (parsed.kind) {
      case "empty":
        return
      case "message":
        void this.send(parsed.text)
        return
      case "ambiguous":
        this.error(`/${parsed.name} could be ${parsed.matches.map((m) => "/" + m).join(", ")}`)
        return
      case "unknown":
        this.error(
          `No command /${parsed.name}.` +
            (parsed.suggestions.length ? ` Did you mean ${parsed.suggestions.map((s) => "/" + s).join(", ")}?` : ""),
        )
        return
      case "command":
        void this.command(parsed.name, parsed.args, parsed.rest)
    }
  }

  private async command(name: string, args: string[], rest: string): Promise<void> {
    switch (name) {
      case "help": {
        const width = Math.max(...COMMANDS.map((c) => c.usage.length))
        this.note(
          COMMANDS.map((c) => `${c.usage.padEnd(width)}  ${c.summary}`).join("\n") +
            "\n\n! runs a shell command · @path sends a file · # adds a note · // sends a message starting with /" +
            "\nshift+tab cycles modes · esc interrupts · ? shows shortcuts",
        )
        return
      }
      case "shortcuts":
        this.note(shortcutsText())
        return
      case "status":
        await this.status()
        return
      case "mode": {
        if (!rest) {
          this.note(`Mode: ${this.mode} — /mode default | accept | plan, or shift+tab`)
          return
        }
        const mode = modeFromWord(rest)
        if (!mode) this.error(`No mode "${rest}". Modes: default, accept, plan.`)
        else {
          this.setMode(mode)
          this.note(`Mode: ${mode}`)
        }
        return
      }
      case "permissions":
        if (args[0] === "reset") {
          this.allowances.clear()
          this.note("Every tool asks again.")
        } else {
          const list = this.allowances.list
          this.note(list.length ? `Not asking again this session: ${list.join(", ")}\n/permissions reset to ask again` : "Every tool that changes something asks first.")
        }
        return
      case "memory":
        if (rest) await this.remember(rest)
        else if (this.memory) this.show(this.session.add("tool", `Read(${MEMORY_FILE})`, { ok: true, output: this.memory }))
        else this.note(`No ${MEMORY_FILE} here yet. Start a prompt with # (or /memory <note>) to add a note.`)
        return
      case "models":
        this.openPicker()
        return
      case "model": {
        if (!this.catalog) return
        if (!rest) {
          this.note(`Model: ${modelLabel(this.model)} — /models to pick another`)
          return
        }
        const { model, matches } = findModel(this.catalog.models, rest)
        if (model) this.selectModel(model)
        else if (matches.length) this.error(`"${rest}" matches ${matches.map((m) => m.short).join(", ")}`)
        else
          // Not in the catalog is not "cannot run": a file, a folder or a
          // Hugging Face repo runs too. The error, if any, says which of
          // those it tried.
          void this.resolveModel(rest, true).then((resolved) => {
            if (resolved) {
              this.selectModel(resolved)
              this.note(`Model: ${modelLabel(resolved)} — ${resolved.notes ?? resolved.repo}`)
            }
          })
        return
      }
      case "new":
        this.newSession()
        return
      case "system":
        this.session.system = rest || null
        this.note(rest ? "System prompt set for this conversation." : "System prompt cleared.")
        return
      case "thinking":
        this.showThinking = !this.showThinking
        this.prefs.showThinking = this.showThinking
        savePrefs(this.prefs)
        this.redrawTranscript()
        this.note(this.showThinking ? "Thinking shown." : "Thinking hidden.")
        return
      case "tools":
        this.enableTools = !this.enableTools
        this.prefs.enableTools = this.enableTools
        savePrefs(this.prefs)
        this.refreshFooter()
        this.note(this.enableTools ? "Tool calling on." : "Tool calling off.")
        return
      case "key":
        await this.keyCommand(args)
        return
      case "t1":
        await this.t1Command(rest)
        return
      case "noodle":
        await this.noodle(rest)
        return
      case "retry": {
        const text = this.session.rewindToLastUser()
        if (text === null) {
          this.note("Nothing to retry yet.")
          return
        }
        this.redrawTranscript()
        await this.reply()
        return
      }
      case "git":
        await this.gitCommand(rest)
        return
      case "diff":
        await this.gitCommand(`diff ${rest}`)
        return
      case "files":
        await this.browse(rest || ".")
        return
      case "edit":
        if (!rest) {
          this.error("Usage: /edit <path> — /files to browse")
          return
        }
        await this.openEditor(rest)
        return
      case "quit":
        this.quit()
    }
  }

  private async status(): Promise<void> {
    const vendor = this.model ? this.catalog?.providers[this.model.vendor]?.label ?? this.model.vendor : ""
    const lines = [
      `hyped-pro ${VERSION}`,
      `  model      ${modelLabel(this.model)}${vendor ? `  (${vendor})` : ""}`,
      `  mode       ${this.mode}`,
      `  workspace  ${this.cwd}`,
      `  git        ${this.git ? branchBadge(this.git) : "not a repository"}`,
      `  tools      ${this.enableTools ? "on" : "off"}${this.allowances.list.length ? ` · not asking: ${this.allowances.list.join(", ")}` : ""}`,
      `  thinking   ${this.showThinking ? "shown" : "hidden"}`,
      `  memory     ${this.memory ? `${MEMORY_FILE} (${lineCount(this.memory)} lines)` : "none"}`,
      `  T1 API     ${this.catalog?.t1_api_url ?? "unknown"}`,
    ]
    this.note(lines.join("\n"))
  }

  private async remember(note: string): Promise<void> {
    if (!note.trim()) {
      this.note(`# <note> adds a line to ${MEMORY_FILE}`)
      return
    }
    try {
      const file = await this.bridge.call<{ content: string; hash: string; exists: boolean }>("file_read", { path: MEMORY_FILE })
      const content = addNote(file.exists ? file.content : "", note)
      await this.bridge.call("file_write", { path: MEMORY_FILE, content, expected_hash: file.exists ? file.hash : undefined })
      this.memory = content
      this.show(this.session.add("tool", `Update(${MEMORY_FILE})`, { ok: true, output: `+ ${note.trim()}` }))
    } catch (e) {
      const err = e as BridgeError
      this.error(`could not save the note: ${err.message}`, err.code)
    }
  }

  private async shell(command: string): Promise<void> {
    if (!command) {
      this.note("! <command> runs a shell command in the workspace, and its output goes with your next message.")
      return
    }
    const run = this.options.shell ?? ((cmd: string, cwd: string) => runShell(cmd, { cwd }))
    this.setBusy("Running", { interruptible: false })
    try {
      const result = await run(command, this.cwd)
      const output = (result.stdout + (result.stderr ? (result.stdout ? "\n" : "") + result.stderr : "")).trimEnd()
      const ok = !result.timedOut && result.code === 0
      const status = result.timedOut ? "timed out" : result.code === 0 ? "" : `exit code ${result.code}`
      this.show(this.session.add("shell", command, { ok, output: [output, status].filter(Boolean).join("\n") || "(no output)", ms: result.ms }))
      this.pendingShell.push(shellContext(result))
    } catch (e) {
      this.error(`could not run: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      this.setBusy(null)
      void this.refreshGit().then(() => this.refreshFooter())
    }
  }

  private async keyCommand(args: string[]): Promise<void> {
    const [vendor, value] = args
    if (!vendor) {
      this.note("Usage: /key <vendor> [key|clear] — vendors: " + Object.keys(this.catalog?.providers ?? {}).join(", "))
      return
    }
    try {
      if (!value) {
        const got = await this.bridge.call<{ set: boolean; masked: string | null }>("key_get", { vendor })
        this.note(got.set ? `${vendor}: ${got.masked}` : `${vendor}: no key set`)
      } else if (value === "clear") {
        await this.bridge.call("key_clear", { vendor })
        this.note(`${vendor}: key cleared`)
      } else {
        await this.bridge.call("key_set", { vendor, key: value })
        this.note(`${vendor}: key saved`)
      }
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    }
  }

  private async t1Command(url: string): Promise<void> {
    try {
      if (url) {
        await this.bridge.call("t1api_set_url", { url })
        if (this.catalog) this.catalog.t1_api_url = url
      }
      this.setBusy("Checking the T1 API", { interruptible: false })
      const status = await this.bridge.call<Record<string, any>>("t1api_status")
      const lines = Object.entries(status).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
      this.note(lines.join("\n"))
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    } finally {
      this.setBusy(null)
    }
  }

  // @path mentions: read each and send it with the message. A mention that
  // cannot be read is said so and left as text.
  private async attachments(text: string): Promise<Attached[]> {
    const files: Attached[] = []
    for (const path of extractMentions(text)) {
      try {
        const file = await this.bridge.call<{ path: string; content: string; exists: boolean }>("file_read", { path })
        if (!file.exists) continue
        files.push({ path: file.path, content: file.content })
        this.show(this.session.add("tool", `Read(${file.path})`, { ok: true, output: `${lineCount(file.content)} lines` }))
      } catch {
        // not a readable file (a folder, outside the workspace): the text stays as typed
      }
    }
    return files
  }

  private async send(text: string): Promise<void> {
    if (!this.model) {
      this.error("No model yet — the catalog has not loaded.")
      return
    }
    const user = this.session.add("user", text)
    this.show(user)
    const files = await this.attachments(text)
    const shell = this.pendingShell.splice(0)
    const sent = [...shell, withAttachments(text, files)].join("\n\n")
    if (sent !== text) user.sent = sent
    await this.reply()
  }

  private async ensureDownloaded(model: ModelInfo): Promise<void> {
    if (!needsDownload(model)) return
    const state = await this.bridge.call<{ downloaded: boolean }>("is_downloaded", { model: model.short })
    if (state.downloaded) return
    const request = this.bridge.request("download", { model: model.short })
    this.setBusy(`Downloading ${displayName(model.short)}`, { requestId: request.id })
    await request.done
    this.note(`${displayName(model.short)} downloaded.`)
  }

  private async reply(): Promise<void> {
    const model = this.model
    if (!model) return
    try {
      await this.ensureDownloaded(model)
      const messages = this.session.history()
      const system = systemFor(this.mode, systemWithMemory(this.session.system, this.memory))
      const request = this.bridge.request<{ reply: string; thinking: string | null; cancelled: boolean }>("chat", {
        model: model.short,
        messages,
        system,
        hide_thinking: !this.showThinking,
        enable_tools: this.enableTools,
        permission_mode: this.mode,
      })
      const tokens = estimateTokens(messages.map((m) => m.content).join("\n") + (system ?? ""))
      this.setBusy(pickVerb(), { requestId: request.id, tokens })
      const started = this.busy?.startedAt ?? Date.now()
      const result = await request.done
      this.show(
        this.session.add("assistant", result.reply ?? "", {
          thinking: result.thinking,
          model: model.short,
          cancelled: result.cancelled,
          ms: Date.now() - started,
          tokens: estimateTokens((result.reply ?? "") + (result.thinking ?? "")),
        }),
      )
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    } finally {
      this.setBusy(null)
      void this.refreshGit().then(() => this.refreshFooter())
    }
  }

  private async noodle(task: string): Promise<void> {
    if (!task) {
      try {
        const got = await this.bridge.call<Record<string, any>>("noodle_providers")
        this.note("Noodle providers:\n" + JSON.stringify(got, null, 2))
      } catch (e) {
        const err = e as BridgeError
        this.error(err.message, err.code)
      }
      return
    }
    this.show(this.session.add("user", `/noodle ${task}`))
    try {
      const started = await this.bridge.call<Record<string, any>>("noodle_start", {
        prompt: task,
        allow_execute: process.env.HYPED_NOODLE_EXEC === "1",
      })
      const session = String(started.session_id)
      this.setBusy("Noodling", { noodle: session })
      this.note(`Noodle ${session} · roster ${(started.roster ?? []).join(", ")} · root ${started.root}`)
      let running = true
      while (running) {
        const tick = await this.bridge.call<Record<string, any>>("noodle_poll", { session, timeout: 2.0 })
        const lines = (tick.events ?? []).map((ev: Record<string, any>) => {
          const { kind, detail } = describeNoodleEvent(ev)
          return `${kind.padEnd(18)} ${detail}`
        })
        if (lines.length) this.note(lines.join("\n"))
        running = Boolean(tick.running)
        if (!running) {
          if (tick.error) this.error(`Swarm failed: ${tick.error}`)
          else if (tick.report) {
            const failed = (tick.report.failed ?? []).length
            this.note(tick.report.ok ? `All tasks succeeded in ${tick.elapsed}s.` : `${failed} task(s) failed.`)
          }
        }
      }
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    } finally {
      this.setBusy(null)
    }
  }

  private async stop(): Promise<void> {
    const busy = this.busy
    if (!busy || !busy.interruptible) return
    try {
      if (busy.noodle) await this.bridge.call("noodle_stop", { session: busy.noodle })
      else if (busy.requestId !== undefined) await this.bridge.cancel(busy.requestId)
      this.lastLog = "interrupting…"
      this.refreshWorking()
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    }
  }

  // -- events from the bridge ---------------------------------------------------

  private onBridgeEvent(event: Record<string, any>): void {
    if (event.event === "tool") {
      const detail = String(event.detail ?? "")
      const rest = detail.split("\n").slice(1).join("\n")
      const output = event.ok ? rest || "Done" : String(event.error ?? "failed")
      this.show(this.session.add("tool", toolTitle(String(event.tool), detail), { ok: Boolean(event.ok), tool: String(event.tool), output }))
      if (this.busy) this.busy.tokens += estimateTokens(detail)
      return
    }
    if (event.event === "consent") {
      const tool = String(event.tool)
      const reply = (allow: boolean) => void this.bridge.call("consent_reply", { consent_id: event.consent_id, allow }).catch(() => {})
      if (this.allowances.allows(tool)) {
        reply(true)
        return
      }
      this.ask({
        title: toolTitle(tool, String(event.detail ?? "")),
        detail: String(event.detail ?? "").split("\n").slice(1).join("\n"),
        prompt: "Do you want to proceed?",
        options: CHOICES.map((c) => ({ label: c.label(tool), choice: c.choice })),
        resolve: (choice) => {
          if (choice === "always") this.allowances.allow(tool)
          reply(choice !== "no")
          if (choice === "no") this.note(`Refused ${tool}. Tell the model what to do instead.`)
        },
      })
    }
  }

  // A permission prompt above the input. Questions queue, so a model
  // asking twice in a row gets two answers, in order.
  private ask(q: Omit<Question, "selected">): void {
    this.questions.push({ ...q, selected: 0 })
    if (this.questions.length === 1) this.showQuestion()
  }

  private confirm(title: string, detail = ""): Promise<boolean> {
    return new Promise((resolve) =>
      this.ask({
        title,
        detail,
        prompt: "Are you sure?",
        options: [
          { label: "Yes", choice: "yes" },
          { label: "No (esc)", choice: "no" },
        ],
        resolve: (choice) => resolve(choice === "yes"),
      }),
    )
  }

  private showQuestion(): void {
    const q = this.questions[0]
    if (!q) {
      this.consentBox.visible = false
      if (this.editor) this.editor.area.focus()
      else this.input.focus()
      return
    }
    const detail = q.detail.length > 1200 ? q.detail.slice(0, 1200) + "…" : q.detail
    const options = q.options.map((o, i) => `${i === q.selected ? "❯" : " "} ${i + 1}. ${o.label}`).join("\n")
    this.consentBox.title = " Tool use "
    this.consentBox.titleColor = theme.accentText
    this.consentText.content = [q.title, detail ? detail.split("\n").map((l) => `  ${l}`).join("\n") : "", "", q.prompt, options]
      .filter((part, i) => i !== 1 || part)
      .join("\n")
    this.consentBox.visible = true
    this.setMenu(null)
    // Nothing else takes keys while a question is open: a "y" typed into
    // the prompt must not be read as consent, or the other way round.
    this.input.blur()
    this.editor?.area.blur()
  }

  private answerKey(key: KeyEvent): void {
    const q = this.questions[0]
    if (!q) return
    const name = key.sequence && /^[0-9yn]$/.test(key.sequence) ? key.sequence : key.name
    const n = q.options.length
    let choice: Choice | undefined
    if (/^[1-9]$/.test(name) && Number(name) <= n) choice = q.options[Number(name) - 1].choice
    else if (name === "y") choice = q.options[0].choice
    else if (name === "n" || name === "escape") choice = "no"
    else if (name === "return" || name === "enter") choice = q.options[q.selected].choice
    else if (name === "up" || name === "k") q.selected = (q.selected + n - 1) % n
    else if (name === "down" || name === "j" || name === "tab") q.selected = (q.selected + 1) % n
    if (choice) {
      this.questions.shift()
      q.resolve(choice)
    }
    this.showQuestion()
  }

  // -- git --------------------------------------------------------------------

  private async refreshGit(): Promise<void> {
    try {
      const got = await this.bridge.call<{ repository: boolean } & RepoStatus>("git", { op: "status" })
      this.git = got.repository ? got : null
    } catch {
      this.git = null
    }
  }

  private async gitCommand(rest: string): Promise<void> {
    const command = parseGit(rest)
    try {
      switch (command.kind) {
        case "help":
          this.note(GIT_USAGE.join("\n"))
          return
        case "error":
          this.error(command.message)
          return
        case "status": {
          const got = await this.bridge.call<{ repository: boolean } & RepoStatus>("git", { op: "status" })
          if (!got.repository) this.note("Not inside a git repository.")
          else this.note(statusLines(got).join("\n"))
          break
        }
        case "diff": {
          const got = await this.bridge.call<{ diff: string }>("git", { op: "diff", path: command.path, staged: command.staged })
          this.showDiff(got.diff, command.staged)
          break
        }
        case "log": {
          const got = await this.bridge.call<{ commits: any[] }>("git", { op: "log", count: command.count, path: command.path })
          this.note(logLines(got.commits).join("\n"))
          break
        }
        case "branches": {
          const got = await this.bridge.call<{ branches: { name: string; current: boolean; upstream: string }[] }>("git", { op: "branches" })
          this.note(got.branches.map((b) => `${b.current ? "*" : " "} ${b.name}${b.upstream ? `  → ${b.upstream}` : ""}`).join("\n") || "No branches yet.")
          break
        }
        case "restore": {
          const sure = await this.confirm("Discard unstaged changes? This cannot be undone.", command.paths.join("\n"))
          if (!sure) {
            this.note("Kept the changes.")
            return
          }
          const got = await this.bridge.call<{ message: string }>("git", { op: "restore", paths: command.paths })
          this.note(got.message)
          break
        }
        case "push":
        case "pull": {
          const request = this.bridge.request<{ message: string }>("git", {
            op: command.kind,
            set_upstream: command.kind === "push" ? command.setUpstream : undefined,
            rebase: command.kind === "pull" ? command.rebase : undefined,
          })
          this.setBusy(`Git ${command.kind}`, { requestId: request.id })
          try {
            this.note((await request.done).message)
          } finally {
            this.setBusy(null)
          }
          break
        }
        default: {
          const fields: Record<string, unknown> = { op: command.kind }
          if (command.kind === "add" || command.kind === "unstage") fields.paths = command.paths
          if (command.kind === "commit") Object.assign(fields, { message: command.message, all: command.all })
          if (command.kind === "switch") Object.assign(fields, { branch: command.branch, create: command.create })
          const got = await this.bridge.call<{ message: string }>("git", fields)
          this.note(got.message)
        }
      }
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    }
    await this.refreshGit()
    this.refreshFooter()
  }

  private showDiff(diff: string, staged: boolean): void {
    if (!diff.trim()) {
      this.note(staged ? "Nothing staged." : "No unstaged changes.")
      return
    }
    const stats = diffStats(diff)
    this.note(`${stats.files} file(s), +${stats.added} −${stats.removed}${staged ? " (staged)" : ""}`)
    const r = this.renderer
    for (const file of splitDiff(diff)) {
      const id = this.nextId("diff")
      const box = new BoxRenderable(r, {
        id,
        border: true,
        borderStyle: "rounded",
        borderColor: theme.border,
        title: ` ${file.path} `,
        titleColor: theme.textDim,
        flexDirection: "column",
      })
      try {
        box.add(new DiffRenderable(r, {
          id: `${id}-body`,
          diff: file.diff,
          view: "unified",
          showLineNumbers: true,
          fg: theme.text,
          lineNumberFg: theme.hint,
          addedBg: "#12261a",
          removedBg: "#2a1215",
          addedSignColor: theme.ok,
          removedSignColor: theme.accentText,
          wrapMode: "none",
        }))
      } catch {
        box.add(new TextRenderable(r, { id: `${id}-text`, content: file.diff, fg: theme.textDim }))
      }
      this.transcript.add(box)
    }
  }

  // -- files ------------------------------------------------------------------

  private async browse(path: string): Promise<void> {
    try {
      const listing = await this.bridge.call<Listing>("files_list", { path })
      this.pickerMode = "files"
      this.pickerBox.title = ` ${listing.path === "." ? "workspace" : listing.path} `
      this.picker.options = listingOptions(listing)
      this.picker.setSelectedIndex(0)
      this.pickerBox.visible = true
      this.setMenu(null)
      this.picker.focus()
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
    }
  }

  private async openEditor(path: string): Promise<void> {
    if (this.editor) this.closeEditor(true)
    let file: { path: string; content: string; hash: string; exists: boolean }
    try {
      file = await this.bridge.call("file_read", { path })
    } catch (e) {
      const err = e as BridgeError
      this.error(err.message, err.code)
      return
    }
    const r = this.renderer
    const state = new EditorState(file.path, file.content, file.hash, file.exists)
    state.current = file.content
    const box = new BoxRenderable(r, {
      id: this.nextId("editor"),
      border: true,
      borderStyle: "rounded",
      borderColor: theme.accent,
      title: ` ${state.title} `,
      titleColor: theme.accentText,
      backgroundColor: theme.panel,
      flexGrow: 1,
      flexDirection: "column",
      paddingLeft: 1,
      paddingRight: 1,
    })
    const area = new TextareaRenderable(r, {
      id: `${box.id}-area`,
      flexGrow: 1,
      initialValue: file.content,
      backgroundColor: theme.panel,
      focusedBackgroundColor: theme.panel,
      textColor: theme.text,
      focusedTextColor: theme.text,
      wrapMode: "none",
      onContentChange: () => {
        if (this.editor) {
          this.editor.state.current = this.editor.area.plainText
          this.refreshEditorStatus()
        }
      },
    })
    const status = new TextRenderable(r, { id: `${box.id}-status`, content: "", fg: theme.hint, height: 1 })
    box.add(area)
    box.add(status)
    this.transcript.visible = false
    this.pickerBox.visible = false
    this.root.add(box, this.root.getChildren().indexOf(this.transcript) + 1)
    this.editor = { state, box, area, status, armed: false }
    this.refreshEditorStatus()
    area.focus()
  }

  private refreshEditorStatus(): void {
    const editor = this.editor
    if (!editor) return
    const text = editor.state.current
    const dirty = editor.state.isDirty(text)
    editor.box.title = ` ${editor.state.title}${dirty ? " ●" : ""} `
    editor.status.content = editor.armed
      ? "unsaved changes — esc again to discard, ctrl+s to save"
      : `${lineCount(text)} lines · ctrl+s save · esc close`
    editor.status.fg = editor.armed ? theme.accentText : theme.hint
  }

  private async saveEditor(): Promise<void> {
    const editor = this.editor
    if (!editor) return
    const text = editor.area.plainText
    try {
      const got = await this.bridge.call<{ message: string; hash: string }>("file_write", {
        path: editor.state.path,
        content: text,
        expected_hash: editor.state.hash,
      })
      editor.state.saved(text, got.hash)
      editor.armed = false
      this.refreshEditorStatus()
      editor.status.content = `saved · ${got.message}`
      if (editor.state.path === MEMORY_FILE) this.memory = text
      void this.refreshGit().then(() => this.refreshFooter())
    } catch (e) {
      const err = e as BridgeError
      editor.status.content = `not saved: ${err.message}`
      editor.status.fg = theme.error
    }
  }

  private closeEditor(force = false): void {
    const editor = this.editor
    if (!editor) return
    editor.state.current = editor.area.plainText
    if (!force && editor.state.isDirty() && !editor.armed) {
      // First esc on unsaved work only warns.
      editor.armed = true
      this.refreshEditorStatus()
      return
    }
    editor.box.parent?.remove(editor.box)
    editor.box.destroyRecursively()
    this.editor = null
    this.transcript.visible = true
    this.input.focus()
  }

  // Stop every timer and redraw; the screen is about to go away.
  dispose(): void {
    this.quitting = true
    if (this.ticker) clearInterval(this.ticker)
    this.ticker = null
  }

  quit(): void {
    if (this.quitting) return
    this.dispose()
    this.bridge.close()
    this.renderer.destroy()
    ;(this.options.exit ?? ((code: number) => process.exit(code)))(0)
  }
}
