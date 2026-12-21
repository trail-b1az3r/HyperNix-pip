// Prompt history: ↑ and ↓ walk back through what was sent, as in a shell.
// Kept beside the prefs in ~/.hypernix, newest last.

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs"
import { dirname, join } from "node:path"

import { prefsPath } from "./prefs.ts"

export const HISTORY_LIMIT = 200

export function historyPath(env: Record<string, string | undefined> = process.env): string {
  return join(dirname(prefsPath(env)), "hyped-pro-history.json")
}

export class PromptHistory {
  private items: string[]
  private index: number // items.length means "the draft", past the newest
  private draft = ""

  constructor(items: string[] = [], private path: string | null = null) {
    this.items = items.slice(-HISTORY_LIMIT)
    this.index = this.items.length
  }

  static load(path: string = historyPath()): PromptHistory {
    try {
      if (existsSync(path)) {
        const parsed = JSON.parse(readFileSync(path, "utf8"))
        if (Array.isArray(parsed)) return new PromptHistory(parsed.filter((x) => typeof x === "string"), path)
      }
    } catch {
      // a damaged history is not worth refusing to start over
    }
    return new PromptHistory([], path)
  }

  get entries(): readonly string[] {
    return this.items
  }

  push(text: string): void {
    const t = text.trim()
    if (t && this.items[this.items.length - 1] !== t) {
      this.items.push(t)
      if (this.items.length > HISTORY_LIMIT) this.items.shift()
      this.save()
    }
    this.index = this.items.length
    this.draft = ""
  }

  // The older entry, or null at the oldest. *current* is kept as the draft
  // when leaving it, so ↓ past the newest gives it back.
  up(current: string): string | null {
    if (this.index === 0) return null
    if (this.index === this.items.length) this.draft = current
    this.index--
    return this.items[this.index]
  }

  down(): string | null {
    if (this.index >= this.items.length) return null
    this.index++
    return this.index === this.items.length ? this.draft : this.items[this.index]
  }

  private save(): void {
    if (!this.path) return
    try {
      mkdirSync(dirname(this.path), { recursive: true })
      const temporary = `${this.path}.tmp`
      writeFileSync(temporary, JSON.stringify(this.items))
      renameSync(temporary, this.path)
    } catch {
      // not being able to remember a prompt should never interrupt a chat
    }
  }
}
