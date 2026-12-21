// @-mentions: "explain @src/app.ts" sends the file with the message, as in
// Claude Code. Pure: finding the mention being typed, ranking completions,
// and building the message. The bridge reads the files (workspace-scoped).

export interface Mention {
  start: number // index of the "@"
  query: string // what follows it, up to the cursor
}

// The mention the cursor is in, if any: an "@" at the start or after
// whitespace, followed by no whitespace up to the cursor. "me@x.org" is
// not a mention.
export function mentionAt(text: string, cursor: number = text.length): Mention | null {
  const before = text.slice(0, cursor)
  const at = before.lastIndexOf("@")
  if (at < 0) return null
  if (at > 0 && !/\s/.test(before[at - 1])) return null
  const query = before.slice(at + 1)
  if (/\s/.test(query)) return null
  return { start: at, query }
}

// Split "src/ap" into the folder to list and the name to match in it.
export function splitQuery(query: string): { dir: string; name: string } {
  const slash = query.lastIndexOf("/")
  if (slash < 0) return { dir: ".", name: query }
  return { dir: query.slice(0, slash) || ".", name: query.slice(slash + 1) }
}

// Names in a folder that match what was typed: prefix matches first, then
// ones that contain it, then ones with its letters in order.
export function rankNames(names: string[], typed: string, limit = 8): string[] {
  const q = typed.toLowerCase()
  if (!q) return names.filter((n) => !n.startsWith(".")).slice(0, limit)
  const scored: { name: string; score: number }[] = []
  for (const name of names) {
    const lower = name.toLowerCase()
    let score = -1
    if (lower.startsWith(q)) score = 0
    else if (lower.includes(q)) score = 1
    else if (isSubsequence(q, lower)) score = 2
    if (score >= 0) scored.push({ name, score })
  }
  return scored
    .sort((a, b) => a.score - b.score || a.name.length - b.name.length || a.name.localeCompare(b.name))
    .slice(0, limit)
    .map((s) => s.name)
}

export function isSubsequence(needle: string, haystack: string): boolean {
  let i = 0
  for (const ch of haystack) if (ch === needle[i]) i++
  return i === needle.length
}

// The text with the mention being typed replaced by a chosen path. A
// folder keeps the mention open ("@src/") so the next level completes.
export function applyCompletion(text: string, mention: Mention, path: string, dir: boolean): { text: string; cursor: number } {
  const end = mention.start + 1 + mention.query.length
  const inserted = `@${path}${dir ? "/" : " "}`
  const out = text.slice(0, mention.start) + inserted + text.slice(end)
  return { text: out, cursor: mention.start + inserted.length }
}

// Every @path in a message, in order and without repeats. Trailing
// punctuation ("look at @a.ts.") is not part of the path.
export function extractMentions(text: string): string[] {
  const out: string[] = []
  for (const match of text.matchAll(/(^|\s)@([^\s]+)/g)) {
    const path = match[2].replace(/[.,;:!?)\]]+$/, "")
    if (path && !out.includes(path)) out.push(path)
  }
  return out
}

export interface Attached {
  path: string
  content: string
}

// Most a mention can add to one message, so a mention of a large file
// cannot fill a small model's context by accident.
export const MAX_ATTACH_CHARS = 60_000

// What the model sees: the message, then each file in a tag it can tell
// apart from the message. What the person sees stays the message alone.
export function withAttachments(text: string, files: Attached[]): string {
  if (!files.length) return text
  let budget = MAX_ATTACH_CHARS
  const blocks: string[] = []
  for (const f of files) {
    const body = f.content.length > budget ? f.content.slice(0, Math.max(0, budget)) + "\n… (cut short)" : f.content
    budget -= body.length
    blocks.push(`<file path="${f.path}">\n${body}\n</file>`)
    if (budget <= 0) break
  }
  return `${text}\n\n${blocks.join("\n\n")}`
}
