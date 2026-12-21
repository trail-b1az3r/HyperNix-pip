// Permission modes, cycled with shift+tab as in Claude Code. The bridge
// enforces them (hyped_pro_tools.PERMISSION_MODES); this only names them
// and remembers which tools the person said to stop asking about.

export type Mode = "default" | "acceptEdits" | "plan"

export const MODES: readonly Mode[] = ["default", "acceptEdits", "plan"]

export function nextMode(mode: Mode): Mode {
  return MODES[(MODES.indexOf(mode) + 1) % MODES.length]
}

export function isMode(value: unknown): value is Mode {
  return typeof value === "string" && (MODES as readonly string[]).includes(value)
}

// The line under the prompt. Default mode says nothing, as Claude Code's does.
export function modeLabel(mode: Mode): string {
  if (mode === "acceptEdits") return "⏵⏵ accept edits on (shift+tab to cycle)"
  if (mode === "plan") return "⏸ plan mode on (shift+tab to cycle)"
  return ""
}

// Added to the system prompt in plan mode, so the model knows why its
// edits are refused before it tries one.
export const PLAN_PROMPT =
  "You are in plan mode. Read and search as much as you need, but do not change any file or run anything " +
  "that changes the repository: those tools are refused. Finish with a numbered plan of the changes you would make."

export function systemFor(mode: Mode, system: string | null): string | null {
  if (mode !== "plan") return system
  return system ? `${system}\n\n${PLAN_PROMPT}` : PLAN_PROMPT
}

// Tools the person answered "yes, and don't ask again" for, this session.
export class Allowances {
  private tools = new Set<string>()

  allow(tool: string): void {
    this.tools.add(tool)
  }

  allows(tool: string): boolean {
    return this.tools.has(tool)
  }

  clear(): void {
    this.tools.clear()
  }

  get list(): string[] {
    return [...this.tools].sort()
  }
}

// The three answers of a permission prompt, in order.
export type Choice = "yes" | "always" | "no"

export const CHOICES: readonly { choice: Choice; label: (tool: string) => string }[] = [
  { choice: "yes", label: () => "Yes" },
  { choice: "always", label: (tool) => `Yes, and don't ask again for ${tool} this session` },
  { choice: "no", label: () => "No, and tell the model what to do differently (esc)" },
]

// A key pressed in the permission prompt: the choice it makes, a move of
// the highlight, or nothing.
export function choiceForKey(name: string, selected: number): { choose?: Choice; select?: number } {
  if (name === "1" || name === "y") return { choose: "yes" }
  if (name === "2") return { choose: "always" }
  if (name === "3" || name === "n" || name === "escape") return { choose: "no" }
  if (name === "return" || name === "enter") return { choose: CHOICES[selected]?.choice ?? "no" }
  if (name === "up" || name === "k") return { select: (selected + CHOICES.length - 1) % CHOICES.length }
  if (name === "down" || name === "j" || name === "tab") return { select: (selected + 1) % CHOICES.length }
  return {}
}
