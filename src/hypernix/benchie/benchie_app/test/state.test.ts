import { describe, expect, test } from "bun:test"
import { readFileSync } from "node:fs"

import { Bridge, pythonCommand, type Transport } from "../src/bridge.ts"
import { parseArgs, USAGE } from "../src/index.ts"
import {
  applyEvent, boardLines, EMPTY_FORM, filterBenchmarks, formFields, listRow, modelSpec, newRun, nextBackend, pad, percent,
  progressBar, runLines, spinner, SPINNER, type Benchmark,
} from "../src/state.ts"
import { palette, TEXT_COLOURS, theme } from "../src/theme.ts"

const bench = (over: Partial<Benchmark>): Benchmark => ({
  id: "x", name: "X", icon: "🛰", summary: "a benchmark", author: "someone", kind: "runnable", dataset: "o/x",
  config: null, split: "test", gated: false, rows: 10, license: "mit", homepage: "", leaderboard: null, note: "",
  tags: [], ...over,
})

describe("the list", () => {
  const list = [bench({ id: "a", name: "Alpha", tags: ["math"] }), bench({ id: "b", name: "Beta", kind: "leaderboard", author: "ray" })]

  test("filtering matches every word anywhere", () => {
    expect(filterBenchmarks(list, "").length).toBe(2)
    expect(filterBenchmarks(list, "math").map((b) => b.id)).toEqual(["a"])
    expect(filterBenchmarks(list, "leaderboard ray").map((b) => b.id)).toEqual(["b"])
    expect(filterBenchmarks(list, "nothing").length).toBe(0)
  })

  test("a row shows the status, name, summary and author in its width", () => {
    const row = listRow(list[1], 80)
    expect(row.startsWith("Leaderboard")).toBe(true)
    expect(row).toContain("Beta")
    expect(row).toContain("ray")
    expect([...row].length).toBeLessThanOrEqual(80)
  })

  test("pad cuts with an ellipsis", () => {
    expect(pad("abcdef", 4)).toBe("abc…")
    expect(pad("ab", 4)).toBe("ab  ")
  })
})

describe("a run", () => {
  test("events add up", () => {
    let s = newRun("GSM8K", "m", 4)
    s = applyEvent(s, { event: "start", run: "r1" })
    s = applyEvent(s, { event: "item", index: 1, id: "1", skipped: false, correct: true, scored: 1, accuracy: 1 })
    s = applyEvent(s, { event: "item", index: 2, id: "2", skipped: true, correct: null, scored: 1, accuracy: 1 })
    s = applyEvent(s, { event: "item", index: 3, id: "3", skipped: false, correct: false, scored: 2, accuracy: 0.5 })
    expect(s).toMatchObject({ status: "running", run: "r1", seen: 3, scored: 2, correct: 1, skipped: 1, accuracy: 0.5 })
    s = applyEvent(s, { event: "done", status: "done", summary: { accuracy: 0.5, scored: 2, correct: 1, skipped: 1, ci95: [0.1, 0.9], skipped_reasons: { "needs an image": 1 } } })
    expect(s.status).toBe("done")
    const lines = runLines(s).join("\n")
    expect(lines).toContain("50.0%")
    expect(lines).toContain("needs an image")
    expect(applyEvent(s, { event: "error", message: "boom" })).toMatchObject({ status: "failed", error: "boom" })
  })

  test("progress and spinner", () => {
    expect(progressBar(5, 10, 10)).toEqual({ filled: "█████", rest: "░░░░░" })
    expect(progressBar(3, null, 6).filled).toBe("")
    expect(spinner(0)).toBe(SPINNER[0])
    expect(spinner(SPINNER.length + 2)).toBe(SPINNER[2])
    expect(percent(null)).toBe("—")
    expect(percent(0.1234)).toBe("12.3%")
  })
})

describe("the model form", () => {
  test("openai needs a URL and a model name", () => {
    expect(modelSpec({ ...EMPTY_FORM, model: "" }).error).toContain("model")
    expect(modelSpec({ ...EMPTY_FORM, url: "localhost", model: "m" }).error).toContain("http")
    expect(modelSpec({ ...EMPTY_FORM, model: "m", limit: "5" })).toEqual({
      spec: { backend: "openai", url: "http://localhost:8000", model: "m", key_env: "BENCHIE_API_KEY" }, limit: 5,
    })
    expect(modelSpec({ ...EMPTY_FORM, model: "m", limit: "0" }).error).toContain("whole number")
  })

  test("strife needs a GGUF file, and shows only its fields", () => {
    const form = { ...EMPTY_FORM, backend: "strife" as const }
    expect(formFields(form)).toEqual(["gguf", "limit"])
    expect(modelSpec(form).error).toContain("gguf")
    expect(modelSpec({ ...form, gguf: "m.gguf" }).spec).toEqual({ backend: "strife", path: "m.gguf" })
  })

  test("hypernix names a model and a runtime; ctrl+b cycles through all three backends", () => {
    const form = { ...EMPTY_FORM, backend: "hypernix" as const }
    expect(formFields(form)).toEqual(["hnx", "runtime", "limit"])
    expect(modelSpec(form).error).toContain("owner/name")
    expect(modelSpec({ ...form, hnx: "owner/my-v33" }).spec).toEqual({
      backend: "hypernix", source: "owner/my-v33", runtime: "torch",
    })
    expect(modelSpec({ ...form, hnx: "./m", runtime: "server" }).spec?.runtime).toBe("server")
    expect(modelSpec({ ...form, hnx: "./m", runtime: "gpu" }).error).toContain("torch or server")
    expect(nextBackend("openai")).toBe("strife")
    expect(nextBackend("strife")).toBe("hypernix")
    expect(nextBackend("hypernix")).toBe("openai")
  })
})

describe("leaderboards", () => {
  test("rank, score and name", () => {
    const lines = boardLines("published", [{ model: "a", score: 0.75 }, { model: "b", score: 0.5 }], 40, true)
    expect(lines[0]).toBe("published")
    expect(lines[1]).toContain("1.")
    expect(lines[1]).toContain("75.0%")
    expect(boardLines("t", [], 40)[0]).toContain("nothing yet")
  })
})

describe("colours", () => {
  test("black, white and greys for everything; red only for animation", () => {
    for (const c of TEXT_COLOURS) expect(c).not.toBe(palette.red)
    for (const [name, value] of Object.entries(theme)) {
      if (name === "pulse" || name === "pulseDim") continue
      expect([palette.red, palette.redDim]).not.toContain(value)
    }
    const app = readFileSync(new URL("../src/app.ts", import.meta.url), "utf8")
    for (const line of app.split("\n").filter((l) => l.includes("theme.pulse"))) {
      expect(/spinner|bar\.filled/.test(line)).toBe(true)
    }
  })
})

describe("bridge and arguments", () => {
  test("requests and replies by id, events to onEvent", async () => {
    const sent: string[] = []
    const transport: Transport = { write: (line) => sent.push(line), close: () => {} }
    const bridge = new Bridge(transport)
    const events: any[] = []
    bridge.onEvent = (e) => events.push(e)
    const reply = bridge.call("list")
    expect(JSON.parse(sent[0])).toEqual({ id: 1, cmd: "list" })
    bridge.feed('{"event": "item", "scored": 1}\n{"id": 1, "ok": true, "data": [1, 2')
    bridge.feed("]}\n")
    expect(await reply).toEqual([1, 2])
    expect(events).toEqual([{ event: "item", scored: 1 }])
    const failing = bridge.call("run")
    bridge.feed('{"id": 2, "ok": false, "code": "BENCHIE", "error": "no model"}\n')
    await expect(failing).rejects.toThrow("no model")
  })

  test("the python command is the launcher's interpreter", () => {
    expect(pythonCommand({ BENCHIE_PYTHON: "/v/bin/python" })).toEqual(["/v/bin/python", "-m", "hypernix.benchie.bridge"])
    expect(pythonCommand({})[0]).toBe("python3")
  })

  test("arguments", () => {
    expect(parseArgs(["--help"]).help).toBe(true)
    expect(parseArgs(["-V"]).version).toBe(true)
    expect(parseArgs(["--nope"]).error).toContain("unknown option")
    expect(USAGE).toContain("benchie run")
  })
})
