#!/usr/bin/env bun
// tvtop-max: tvtop-pro on OpenTUI, with the run's script, model, optimizer,
// logs and warnings. tvtop-pro (the Rich version) is still installed.

import { createCliRenderer } from "@opentui/core"

import { App, VERSION } from "./app.ts"
import { pythonCommand, spawnBridge } from "./bridge.ts"
import type { Mode } from "./layout.ts"
import { PANELS, type PanelId } from "./panels.ts"

export interface Args {
  help: boolean
  version: boolean
  mode: Mode | "auto"
  log?: string
  script?: string
  pid?: number
  tty?: number
  refreshMs: number
  mouse: boolean
  hidden: PanelId[]
  shown: PanelId[]
  error?: string
  price?: number
  currency?: string
  region?: string
}

export const USAGE = `tvtop-max ${VERSION}
Usage: tvtop-max [options]

  -s, --small           phone layout: one column, 40-56 columns wide
  -w, --wide            desktop layout even on a narrow terminal
  -l, --log FILE        the training log to follow (found automatically)
  -S, --script FILE     the training script to read (found from the run)
  -P, --pid PID         the process to watch (the busiest Python by default)
      --tty N           follow Linux console N's screen (a run on tty0-tty3 that
                        writes no log is found by itself)
  -r, --refresh SECS    seconds between samples (default 1)
      --price N         electricity price per kWh (default: from the time zone)
      --currency CODE   its currency, e.g. USD, EUR, GBP (with --price)
      --region CODE     use this place's average price, e.g. US-CA, DE, GB
      --hide a,b        start with panels hidden: ${PANELS.filter((p) => !p.hidden).map((p) => p.id).join(", ")}
      --show a,b        start with hidden panels shown: ${PANELS.filter((p) => p.hidden).map((p) => p.id).join(", ")}
      --no-mouse        leave the mouse to the terminal (for selecting text)
  -V, --version
  -h, --help

Keys: 0-9 toggle panels, Shift+1-5 the five hidden ones, ← select a panel,
↑↓ / PgUp PgDn / Home End scroll it, → / Shift+→ scroll it sideways,
o change its sort, d deselect, s switch layout, p pause, r rescan, q quit.
With nothing selected ↑↓ scroll the log (wide) or the column (phone).

Mouse: click a panel to select it, the wheel scrolls it, ⊟ (bottom right)
hides it and a click in the dock brings it back. Processes: ⎘ copies the
pid, ✖ twice ends the process.

Sound: TVTOP_MAX_LOUD_DB sets the output gain called loud (default -6 dB).
tvtop-pro, the Rich version, is still available.`

export function parseArgs(argv: string[]): Args {
  const out: Args = { help: false, version: false, mode: "auto", refreshMs: 1000, mouse: true, hidden: [], shown: [] }
  const value = (i: number, flag: string): string | undefined => {
    const next = argv[i + 1]
    if (next === undefined || next.startsWith("-")) out.error = `${flag} needs a value`
    return next
  }
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    const [flag, inline] = arg.includes("=") && arg.startsWith("--") ? [arg.slice(0, arg.indexOf("=")), arg.slice(arg.indexOf("=") + 1)] : [arg, undefined]
    const take = () => inline ?? (value(i, flag) !== undefined ? argv[++i] : undefined)
    switch (flag) {
      case "-h": case "--help": out.help = true; break
      case "-V": case "--version": out.version = true; break
      case "-s": case "--small": case "--phone": out.mode = "phone"; break
      case "-w": case "--wide": out.mode = "wide"; break
      case "--no-mouse": out.mouse = false; break
      case "-l": case "--log": out.log = take(); break
      case "-S": case "--script": out.script = take(); break
      case "-P": case "--pid": {
        const pid = Number(take())
        if (Number.isInteger(pid) && pid > 0) out.pid = pid
        else out.error = "--pid needs a process id"
        break
      }
      case "--tty": {
        const n = Number(take())
        if (Number.isInteger(n) && n >= 0 && n <= 63) out.tty = n
        else out.error = "--tty needs a console number, like 2 for tty2"
        break
      }
      case "-r": case "--refresh": {
        const secs = Number(take())
        if (Number.isFinite(secs) && secs >= 0.2) out.refreshMs = Math.round(secs * 1000)
        else out.error = "--refresh needs a number of seconds, 0.2 or more"
        break
      }
      case "--price": {
        const price = Number(take())
        if (Number.isFinite(price) && price >= 0) out.price = price
        else out.error = "--price needs a price per kWh, like 0.30"
        break
      }
      case "--currency": out.currency = (take() ?? "").toUpperCase(); break
      case "--region": out.region = (take() ?? "").toUpperCase(); break
      case "--hide": case "--show": {
        const ids = (take() ?? "").split(",").map((s) => s.trim()).filter(Boolean)
        const unknown = ids.filter((id) => !PANELS.some((p) => p.id === id))
        if (unknown.length) out.error = `no panel called ${unknown.join(", ")}`
        const known = ids.filter((id) => PANELS.some((p) => p.id === id)) as PanelId[]
        ;(flag === "--hide" ? out.hidden : out.shown).push(...known)
        break
      }
      default:
        out.error = `unknown option ${arg}`
    }
  }
  return out
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  if (args.help) {
    console.log(USAGE)
    return
  }
  if (args.version) {
    console.log(`tvtop-max ${VERSION}`)
    return
  }
  if (args.error) {
    console.error(`tvtop-max: ${args.error}\n\n${USAGE}`)
    process.exit(2)
  }
  const bridge = spawnBridge(pythonCommand({ log: args.log, script: args.script, pid: args.pid, tty: args.tty,
    price: args.price, currency: args.currency, region: args.region }))
  const renderer = await createCliRenderer({ exitOnCtrlC: false, targetFps: 15, useMouse: args.mouse })
  const app = new App(renderer, bridge, { mode: args.mode, refreshMs: args.refreshMs, hidden: args.hidden, shown: args.shown })
  process.on("SIGTERM", () => app.quit())
  process.on("SIGINT", () => app.quit())
  await app.start()
}

if (import.meta.main) {
  main().catch((error) => {
    console.error(`tvtop-max: ${error instanceof Error ? error.message : String(error)}`)
    process.exit(1)
  })
}
