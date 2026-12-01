#!/usr/bin/env bun
// Benchie: bench a model on any benchmark. Every command also works without
// this screen: `benchie list`, `benchie run`, `benchie leaderboard`.

import { createCliRenderer } from "@opentui/core"

import { App, VERSION } from "./app.ts"
import { pythonCommand, spawnBridge } from "./bridge.ts"

export const USAGE = `benchie ${VERSION}
Usage: benchie            the benchmark screen
       benchie list | info | run | runs | show | leaderboard   (no screen; see benchie run --help)

Keys: ↑↓ select · enter run · / filter · l leaderboard · h history · q quit`

export function parseArgs(argv: string[]): { help: boolean; version: boolean; error?: string } {
  const out: { help: boolean; version: boolean; error?: string } = { help: false, version: false }
  for (const arg of argv) {
    if (arg === "-h" || arg === "--help") out.help = true
    else if (arg === "-V" || arg === "--version") out.version = true
    else out.error = `unknown option ${arg}`
  }
  return out
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  if (args.help) return void console.log(USAGE)
  if (args.version) return void console.log(`benchie ${VERSION}`)
  if (args.error) {
    console.error(`benchie: ${args.error}\n\n${USAGE}`)
    process.exit(2)
  }
  const bridge = spawnBridge(pythonCommand())
  const renderer = await createCliRenderer({ exitOnCtrlC: false, targetFps: 20 })
  const app = new App(renderer, bridge)
  process.on("SIGTERM", () => app.quit())
  await app.start()
}

if (import.meta.main) {
  main().catch((error) => {
    console.error(`benchie: ${error instanceof Error ? error.message : String(error)}`)
    process.exit(1)
  })
}
