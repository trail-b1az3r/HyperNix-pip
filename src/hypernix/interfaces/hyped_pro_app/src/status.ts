// The working line above the prompt: "✻ Brewing… (12s · ↓ 1.2k tokens · esc to interrupt)".

export const GLYPHS = ["·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"]

export const VERBS = [
  "Brewing", "Pondering", "Hypering", "Noodling", "Tinkering", "Computing", "Mulling", "Cooking",
  "Distilling", "Percolating", "Reticulating", "Synthesizing", "Simmering", "Wrangling",
]

export function pickVerb(seed: number = Math.random()): string {
  return VERBS[Math.floor(Math.abs(seed) * VERBS.length) % VERBS.length]
}

export function formatElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m}m ${s % 60}s`
  return `${Math.floor(m / 60)}h ${m % 60}m`
}

export function formatTokens(n: number): string {
  if (n < 1000) return String(n)
  if (n < 10_000) return `${(n / 1000).toFixed(1)}k`
  return `${Math.round(n / 1000)}k`
}

// The bridge does not count tokens, so the counts on screen are estimates:
// about four characters to a token for English and code.
export function estimateTokens(text: string): number {
  return text ? Math.max(1, Math.round(text.length / 4)) : 0
}

export function workingLine(opts: {
  frame: number
  verb: string
  startedAt: number
  now: number
  tokens?: number
  detail?: string
  interruptible?: boolean
}): string {
  const glyph = GLYPHS[opts.frame % GLYPHS.length]
  const parts = [formatElapsed(opts.now - opts.startedAt)]
  if (opts.tokens) parts.push(`↑ ${formatTokens(opts.tokens)} tokens`)
  if (opts.interruptible !== false) parts.push("esc to interrupt")
  const detail = opts.detail ? `  ${opts.detail}` : ""
  return `${glyph} ${opts.verb}… (${parts.join(" · ")})${detail}`
}

// After a reply: "⎿ 14s · ↓ 312 tokens", shown dim under it.
export function doneLine(ms: number, tokens: number): string {
  return `${formatElapsed(ms)} · ↓ ${formatTokens(tokens)} tokens`
}

export const SHORTCUTS: readonly [string, string][] = [
  ["! for shell mode", "/ for commands"],
  ["@ for file paths", "# to add a note to HYPERNIX.md"],
  ["esc to interrupt", "esc esc to clear the prompt"],
  ["shift+tab to cycle modes", "ctrl+p to pick a model"],
  ["↑ ↓ for prompt history", "ctrl+n for a new conversation"],
  ["ctrl+o to show or hide thinking", "ctrl+c twice to quit"],
]

export function shortcutsText(width = 34): string {
  return SHORTCUTS.map(([a, b]) => a.padEnd(width) + b).join("\n")
}
