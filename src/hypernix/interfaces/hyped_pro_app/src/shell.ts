// Shell mode: a prompt that starts with "!" runs in the workspace, as in
// Claude Code. The person typed it, so it is not a model tool and asks
// nobody; its output is shown and sent with the next message.

export interface ShellResult {
  command: string
  code: number | null
  stdout: string
  stderr: string
  timedOut: boolean
  ms: number
}

export function shellArgv(command: string, platform: string = process.platform, env = process.env): string[] {
  if (platform === "win32") return [env.ComSpec || "cmd.exe", "/d", "/s", "/c", command]
  return [env.SHELL || "/bin/bash", "-c", command]
}

export async function runShell(command: string, opts: { cwd?: string; timeoutMs?: number } = {}): Promise<ShellResult> {
  const started = Date.now()
  const child = Bun.spawn(shellArgv(command), {
    cwd: opts.cwd ?? process.cwd(),
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
    env: process.env,
  })
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    child.kill()
  }, opts.timeoutMs ?? 120_000)
  const [stdout, stderr] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text()])
  const code = await child.exited
  clearTimeout(timer)
  return { command, code: timedOut ? null : code, stdout, stderr, timedOut, ms: Date.now() - started }
}

// At most *max* lines, with how many were left out.
export function clip(text: string, max = 12): { lines: string[]; hidden: number } {
  const lines = text.replace(/\s+$/, "").split("\n")
  if (lines.length === 1 && lines[0] === "") return { lines: [], hidden: 0 }
  return lines.length > max ? { lines: lines.slice(0, max), hidden: lines.length - max } : { lines, hidden: 0 }
}

// What the model gets told about the command, before the next message.
export function shellContext(result: ShellResult, maxChars = 8000): string {
  const out = (result.stdout + (result.stderr ? `\n${result.stderr}` : "")).trim()
  const body = out.length > maxChars ? out.slice(0, maxChars) + "\n… (cut short)" : out
  const status = result.timedOut ? "timed out" : `exit code ${result.code}`
  return `<shell command="${result.command.replace(/"/g, "'")}" status="${status}">\n${body}\n</shell>`
}
