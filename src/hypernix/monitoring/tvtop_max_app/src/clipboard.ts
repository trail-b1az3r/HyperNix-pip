// Copying a pid to the clipboard. OSC 52 (the terminal does it, which also
// works over SSH from a phone) and, where there is a desktop, the
// desktop's own tool, so it lands even in terminals without OSC 52.

export type Which = (command: string) => string | null

// The desktop clipboard command to use, or null: wl-copy on Wayland,
// xclip or xsel on X11, pbcopy on a Mac, clip.exe on Windows.
export function clipboardCommand(env: Record<string, string | undefined>, which: Which, platform: string = process.platform): string[] | null {
  if (platform === "darwin" && which("pbcopy")) return ["pbcopy"]
  if (platform === "win32" && which("clip")) return ["clip"]
  if (env.WAYLAND_DISPLAY && which("wl-copy")) return ["wl-copy"]
  if (env.DISPLAY) {
    if (which("xclip")) return ["xclip", "-selection", "clipboard"]
    if (which("xsel")) return ["xsel", "--clipboard", "--input"]
  }
  return null
}

export interface Copier {
  osc52?: (text: string) => boolean
  spawn?: (command: string[], text: string) => boolean
}

// Copies `text`; says how, or that it could not.
export function copyText(text: string, env: Record<string, string | undefined>, which: Which, copier: Copier): { ok: boolean; how: string } {
  const ways: string[] = []
  const command = clipboardCommand(env, which)
  if (command && copier.spawn?.(command, text)) ways.push(command[0])
  if (copier.osc52?.(text)) ways.push("terminal")
  return ways.length ? { ok: true, how: ways.join(" + ") } : { ok: false, how: "no clipboard (no wl-copy/xclip, and the terminal has no OSC 52)" }
}

export function spawnCopy(command: string[], text: string): boolean {
  try {
    const child = Bun.spawn(command, { stdin: "pipe", stdout: "ignore", stderr: "ignore" })
    child.stdin.write(text)
    child.stdin.end()
    return true
  } catch {
    return false
  }
}
