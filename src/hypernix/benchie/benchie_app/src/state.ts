// What Benchie shows, worked out apart from the screen so it can be tested:
// the benchmark list and its filter, a run's progress from the bridge's
// events, the model form, and the small text pieces the screen is built of.

export type Kind = "runnable" | "harness" | "leaderboard"

export interface Benchmark {
  id: string
  name: string
  icon: string
  summary: string
  author: string
  kind: Kind
  dataset: string | null
  config: string | null
  split: string | null
  gated: boolean
  rows: number | null
  license: string
  homepage: string
  leaderboard: { url: string; format: string; page?: string } | null
  note: string
  tags: string[]
}

export const BADGE: Record<Kind, string> = {
  runnable: "Runnable",
  harness: "Harness",
  leaderboard: "Leaderboard",
}

// What each kind lets you do, in one line, for the details pane.
export const KIND_HINT: Record<Kind, string> = {
  runnable: "Benchie runs and scores it: press enter to choose a model",
  harness: "needs its own execution harness: Benchie lists it, it does not score it",
  leaderboard: "held out by its owner: press l for the published leaderboard",
}

export function filterBenchmarks(list: Benchmark[], query: string): Benchmark[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return list
  return list.filter((b) => {
    const hay = [b.id, b.name, b.summary, b.author, b.kind, ...b.tags].join(" ").toLowerCase()
    return words.every((w) => hay.includes(w))
  })
}

export function pad(text: string, width: number): string {
  const chars = [...text]
  if (chars.length > width) return chars.slice(0, Math.max(0, width - 1)).join("") + "…"
  return text + " ".repeat(width - chars.length)
}

// One row of the list, laid out like the Hub's: status, icon, name, what it
// is, and who made it.
export function listRow(b: Benchmark, width: number): string {
  const badge = pad(BADGE[b.kind], 12)
  const author = pad(b.author, Math.min(18, Math.max(6, Math.floor(width / 6))))
  const name = pad(`${b.icon} ${b.name}`, Math.min(28, Math.max(12, Math.floor(width / 4))))
  const room = Math.max(0, width - [...badge].length - [...name].length - [...author].length - 3)
  return `${badge}${name} ${pad(b.summary, room)} ${author}`
}

export function percent(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined || Number.isNaN(value) ? "—" : `${(100 * value).toFixed(digits)}%`
}

export function progressBar(done: number, total: number | null, width: number): { filled: string; rest: string } {
  const w = Math.max(4, width)
  if (!total || total <= 0) return { filled: "", rest: "·".repeat(w) }
  const n = Math.max(0, Math.min(w, Math.round((done / total) * w)))
  return { filled: "█".repeat(n), rest: "░".repeat(w - n) }
}

export const SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

export function spinner(frame: number): string {
  return SPINNER[((frame % SPINNER.length) + SPINNER.length) % SPINNER.length]
}

// -- a run, from the bridge's events -----------------------------------------

export interface RunState {
  run: string | null
  benchmark: string
  model: string
  status: "starting" | "running" | "done" | "cancelled" | "failed"
  seen: number
  scored: number
  correct: number
  skipped: number
  total: number | null
  accuracy: number | null
  last: { id: string; correct: boolean | null; skipped: boolean } | null
  summary: Record<string, any> | null
  error: string
}

export function newRun(benchmark: string, model: string, total: number | null): RunState {
  return {
    run: null, benchmark, model, status: "starting", seen: 0, scored: 0, correct: 0, skipped: 0, total,
    accuracy: null, last: null, summary: null, error: "",
  }
}

export function applyEvent(state: RunState, event: Record<string, any>): RunState {
  const next = { ...state }
  switch (event.event) {
    case "start":
      next.run = String(event.run)
      next.status = "running"
      break
    case "item":
      next.seen = Number(event.index ?? next.seen + 1)
      next.scored = Number(event.scored ?? next.scored)
      if (event.skipped) next.skipped += 1
      else if (event.correct) next.correct += 1
      next.accuracy = event.accuracy ?? next.accuracy
      if (event.total) next.total = Number(event.total)
      next.last = { id: String(event.id), correct: event.correct ?? null, skipped: Boolean(event.skipped) }
      break
    case "done":
      next.status = event.status === "cancelled" ? "cancelled" : "done"
      next.summary = event.summary ?? null
      if (event.summary) {
        next.accuracy = event.summary.accuracy ?? next.accuracy
        next.scored = event.summary.scored ?? next.scored
        next.correct = event.summary.correct ?? next.correct
        next.skipped = event.summary.skipped ?? next.skipped
      }
      break
    case "error":
      next.status = "failed"
      next.error = String(event.message ?? "the run failed")
      break
  }
  return next
}

export function runLines(state: RunState): string[] {
  const s = state.summary
  const lines = [
    `${state.benchmark} on ${state.model}`,
    `status    ${state.status}${state.run ? `   run ${state.run}` : ""}`,
    `items     ${state.seen}${state.total ? ` of ${state.total}` : ""}   scored ${state.scored}   skipped ${state.skipped}`,
    `accuracy  ${percent(state.accuracy)}   (${state.correct}/${state.scored})`,
  ]
  if (s?.ci95) lines.push(`95% CI    ${percent(s.ci95[0])} – ${percent(s.ci95[1])}`)
  if (s?.traps) lines.push(`traps     ${s.traps} replies gave a trap answer`)
  if (s?.errors) lines.push(`errors    ${s.errors} model errors, counted wrong`)
  for (const [reason, n] of Object.entries(s?.skipped_reasons ?? {})) lines.push(`skipped   ${n}: ${reason}`)
  if (state.error) lines.push(`error     ${state.error}`)
  return lines
}

// -- the model form -----------------------------------------------------------

export interface ModelForm {
  backend: "openai" | "strife" | "hypernix"
  url: string
  model: string
  keyEnv: string
  gguf: string
  // hypernix: a folder, a brewed model's name, or owner/name on the Hub (downloaded when needed)
  hnx: string
  // hypernix: "torch" runs it in the Python process, "server" has HyperLink serve it with llama.cpp
  runtime: string
  limit: string
}

export const BACKENDS: ModelForm["backend"][] = ["openai", "strife", "hypernix"]

export function nextBackend(backend: ModelForm["backend"]): ModelForm["backend"] {
  return BACKENDS[(BACKENDS.indexOf(backend) + 1) % BACKENDS.length]
}

export const EMPTY_FORM: ModelForm = {
  backend: "openai", url: "http://localhost:8000", model: "", keyEnv: "BENCHIE_API_KEY", gguf: "", hnx: "",
  runtime: "torch", limit: "",
}

export function formFields(form: ModelForm): (keyof ModelForm)[] {
  if (form.backend === "hypernix") return ["hnx", "runtime", "limit"]
  return form.backend === "openai" ? ["url", "model", "keyEnv", "limit"] : ["gguf", "limit"]
}

export const FIELD_LABEL: Record<keyof ModelForm, string> = {
  backend: "backend", url: "endpoint URL", model: "model name", keyEnv: "key from env var",
  gguf: "GGUF file", hnx: "HyperNix model or owner/name", runtime: "runtime (torch or server)",
  limit: "first N items (empty: all)",
}

// The bridge's model spec, or what is missing.
export function modelSpec(form: ModelForm): { spec?: Record<string, unknown>; limit?: number; error?: string } {
  let limit: number | undefined
  if (form.limit.trim()) {
    const n = Number(form.limit.trim())
    if (!Number.isInteger(n) || n < 1) return { error: "first N items must be a whole number above 0" }
    limit = n
  }
  if (form.backend === "hypernix") {
    if (!form.hnx.trim()) return { error: "name the model: a folder, a brewed model, or owner/name on the Hub" }
    const runtime = form.runtime.trim() || "torch"
    if (runtime !== "torch" && runtime !== "server") return { error: "the runtime is torch or server" }
    return { spec: { backend: "hypernix", source: form.hnx.trim(), runtime }, limit }
  }
  if (form.backend === "strife") {
    if (!form.gguf.trim()) return { error: "name the .gguf file to run" }
    return { spec: { backend: "strife", path: form.gguf.trim() }, limit }
  }
  if (!/^https?:\/\//.test(form.url.trim())) return { error: "the endpoint URL starts with http:// or https://" }
  if (!form.model.trim()) return { error: "name the model the endpoint serves" }
  return {
    spec: { backend: "openai", url: form.url.trim(), model: form.model.trim(), key_env: form.keyEnv.trim() || undefined },
    limit,
  }
}

// -- leaderboards and history -------------------------------------------------

export interface BoardRow {
  model: string
  score: number
  unit?: string
}

export function boardLines(title: string, rows: BoardRow[], width: number, scale100 = false): string[] {
  if (!rows.length) return [`${title}: nothing yet`]
  const out = [title]
  rows.forEach((row, i) => {
    const score = scale100 ? percent(row.score) : row.score.toFixed(4)
    out.push(`${String(i + 1).padStart(3)}. ${pad(score, 9)} ${pad(row.model, Math.max(10, width - 16))}`)
  })
  return out
}
