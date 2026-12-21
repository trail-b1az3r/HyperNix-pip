// HYPERNIX.md: notes about the project that go to the model with every
// conversation, as CLAUDE.md does for Claude Code. "# always run ruff"
// adds a line to it; /memory shows it.

export const MEMORY_FILE = "HYPERNIX.md"

export const MEMORY_HEADER = "# HYPERNIX.md\n\nNotes hyped-pro sends to the model with every conversation in this folder.\n"

// The file with one more note at the end, as a list item.
export function addNote(content: string, note: string): string {
  const text = note.trim().replace(/\s*\n\s*/g, " ")
  if (!text) return content
  const base = content.trim() ? content.replace(/\s*$/, "\n") : MEMORY_HEADER + "\n"
  return `${base}- ${text}\n`
}

// Most of the file the model is sent, so a long file cannot crowd out a
// small model's context.
export const MAX_MEMORY_CHARS = 8000

export function systemWithMemory(system: string | null, memory: string | null): string | null {
  const notes = memory?.trim()
  if (!notes) return system
  const body = notes.length > MAX_MEMORY_CHARS ? notes.slice(0, MAX_MEMORY_CHARS) + "\n… (cut short)" : notes
  const block = `Project notes from ${MEMORY_FILE} (written by the person you are helping):\n\n${body}`
  return system ? `${system}\n\n${block}` : block
}
