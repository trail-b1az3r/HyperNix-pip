// How things read in the transcript, Claude Code style:
//
//   > what the person typed
//
//   ⏺ The model's reply, in markdown.
//
//   ⏺ Update(src/app.ts)
//     ⎿  Done
//
// Pure, so it is testable without a terminal.

export const BULLET = "⏺"
export const ELBOW = "⎿"

const TOOL_NAMES: Record<string, string> = {
  create_file: "Write",
  write_file: "Write",
  edit_file: "Update",
  read_file: "Read",
  list_directory: "List",
  search_files: "Search",
  move_file: "Move",
  delete_file: "Delete",
  git_status: "Git status",
  git_diff: "Git diff",
  git_log: "Git log",
  git_show: "Git show",
  git_branches: "Git branches",
  git_add: "Git add",
  git_commit: "Git commit",
  git_switch: "Git switch",
  git_restore: "Git restore",
}

export function toolName(tool: string): string {
  if (TOOL_NAMES[tool]) return TOOL_NAMES[tool]
  return tool
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w, i) => (i === 0 ? w[0].toUpperCase() + w.slice(1) : w))
    .join(" ")
}

// "Update(src/app.ts)": the tool, and the first line of what it was given,
// shortened to fit.
export function toolTitle(tool: string, detail: string, max = 80): string {
  const first = detail.split("\n")[0].trim()
  const arg = first.length > max ? first.slice(0, max - 1) + "…" : first
  return arg ? `${toolName(tool)}(${arg})` : toolName(tool)
}

// The lines under a tool or a shell command, hanging off an elbow:
//   ⎿  first line
//      second line
//      … +12 lines
export function hanging(lines: string[], hidden = 0): string {
  const shown = hidden ? [...lines, `… +${hidden} lines`] : lines
  if (!shown.length) return `  ${ELBOW}  (no output)`
  return shown.map((line, i) => (i === 0 ? `  ${ELBOW}  ${line}` : `     ${line}`)).join("\n")
}

// The welcome box's lines.
export function welcomeLines(opts: { version: string; cwd: string; model?: string }): string[] {
  const lines = [`✻ Welcome to hyped-pro ${opts.version}`, "", "  /help for help, /status for your setup", ""]
  lines.push(`  cwd: ${opts.cwd}`)
  if (opts.model) lines.push(`  model: ${opts.model}`)
  return lines
}

// Tips under the welcome box, shown until the first message.
export const TIPS = [
  "Tips for getting started:",
  "",
  " 1. Ask hyped-pro to explain, edit or create files in this folder",
  " 2. Mention a file with @ to send it with your message",
  " 3. Start a line with ! to run a shell command",
  " 4. shift+tab switches between asking, accepting edits and plan mode",
]

// "~/code/x" for a cwd under home, so the welcome box stays narrow.
export function tildify(path: string, home: string | undefined = process.env.HOME): string {
  if (home && (path === home || path.startsWith(home + "/"))) return "~" + path.slice(home.length)
  return path
}
