// The pure parts of the Claude Code-style screen: modes, the working line,
// @-mentions, shell mode, prompt history, transcript formatting, memory.

import { describe, expect, test } from "bun:test"
import { mkdtempSync, readFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { completions, modeFromWord, parseInput } from "../src/commands.ts"
import { PromptHistory } from "../src/history.ts"
import { addNote, MEMORY_HEADER, systemWithMemory } from "../src/memory.ts"
import { applyCompletion, extractMentions, mentionAt, rankNames, splitQuery, withAttachments, MAX_ATTACH_CHARS } from "../src/mentions.ts"
import { Allowances, choiceForKey, modeLabel, nextMode, PLAN_PROMPT, systemFor } from "../src/modes.ts"
import { clip, shellArgv, shellContext } from "../src/shell.ts"
import { estimateTokens, formatElapsed, formatTokens, workingLine } from "../src/status.ts"
import { hanging, tildify, toolName, toolTitle, welcomeLines } from "../src/transcript.ts"

describe("modes", () => {
  test("shift+tab cycles default → accept edits → plan → default", () => {
    expect(nextMode("default")).toBe("acceptEdits")
    expect(nextMode("acceptEdits")).toBe("plan")
    expect(nextMode("plan")).toBe("default")
  })

  test("only the non-default modes show a label", () => {
    expect(modeLabel("default")).toBe("")
    expect(modeLabel("acceptEdits")).toContain("accept edits on")
    expect(modeLabel("plan")).toContain("plan mode on")
  })

  test("plan mode adds its instructions to the system prompt", () => {
    expect(systemFor("default", "be brief")).toBe("be brief")
    expect(systemFor("plan", null)).toBe(PLAN_PROMPT)
    expect(systemFor("plan", "be brief")).toBe(`be brief\n\n${PLAN_PROMPT}`)
  })

  test("permission prompt keys", () => {
    expect(choiceForKey("1", 0).choose).toBe("yes")
    expect(choiceForKey("2", 0).choose).toBe("always")
    expect(choiceForKey("escape", 0).choose).toBe("no")
    expect(choiceForKey("return", 1).choose).toBe("always")
    expect(choiceForKey("down", 2).select).toBe(0)
    expect(choiceForKey("up", 0).select).toBe(2)
    expect(choiceForKey("x", 0)).toEqual({})
  })

  test("allowances", () => {
    const a = new Allowances()
    a.allow("git_commit")
    expect(a.allows("git_commit")).toBe(true)
    expect(a.allows("delete_file")).toBe(false)
    a.clear()
    expect(a.list).toEqual([])
  })

  test("/mode words", () => {
    expect(modeFromWord("accept")).toBe("acceptEdits")
    expect(modeFromWord("PLAN")).toBe("plan")
    expect(modeFromWord("ask")).toBe("default")
    expect(modeFromWord("yolo")).toBeNull()
  })
})

describe("the working line", () => {
  test("elapsed time, tokens and the interrupt hint", () => {
    const line = workingLine({ frame: 4, verb: "Brewing", startedAt: 0, now: 12_500, tokens: 1234 })
    expect(line).toBe("✻ Brewing… (12s · ↑ 1.2k tokens · esc to interrupt)")
    expect(workingLine({ frame: 0, verb: "Running", startedAt: 0, now: 0, interruptible: false })).toBe("· Running… (0s)")
  })

  test("formats", () => {
    expect(formatElapsed(61_000)).toBe("1m 1s")
    expect(formatElapsed(3_720_000)).toBe("1h 2m")
    expect(formatTokens(999)).toBe("999")
    expect(formatTokens(45_600)).toBe("46k")
    expect(estimateTokens("")).toBe(0)
    expect(estimateTokens("abcdefgh")).toBe(2)
  })
})

describe("@-mentions", () => {
  test("the mention at the cursor", () => {
    expect(mentionAt("explain @src/ap")).toEqual({ start: 8, query: "src/ap" })
    expect(mentionAt("@")).toEqual({ start: 0, query: "" })
    expect(mentionAt("mail me@x.org")).toBeNull()
    expect(mentionAt("@a.ts and more")).toBeNull()
    expect(mentionAt("@a.ts and more", 5)).toEqual({ start: 0, query: "a.ts" })
  })

  test("queries split into a folder and a name", () => {
    expect(splitQuery("app")).toEqual({ dir: ".", name: "app" })
    expect(splitQuery("src/ap")).toEqual({ dir: "src", name: "ap" })
    expect(splitQuery("src/")).toEqual({ dir: "src", name: "" })
  })

  test("ranking: prefix, then contains, then letters in order; dotfiles only when asked", () => {
    const names = ["bridge.ts", "app.ts", "apply.ts", "snapshot.ts", "a_p_x.ts", ".env"]
    expect(rankNames(names, "ap")).toEqual(["app.ts", "apply.ts", "snapshot.ts", "a_p_x.ts"])
    expect(rankNames(names, "")).not.toContain(".env")
    expect(rankNames(names, ".e")).toEqual([".env"])
  })

  test("completing a file closes the mention, a folder keeps it open", () => {
    const m = mentionAt("see @sr")!
    expect(applyCompletion("see @sr", m, "src", true)).toEqual({ text: "see @src/", cursor: 9 })
    const f = mentionAt("see @src/a")!
    expect(applyCompletion("see @src/a now", f, "src/app.ts", false).text).toBe("see @src/app.ts  now")
  })

  test("extracting and attaching", () => {
    expect(extractMentions("compare @a.ts, @b/c.py and @a.ts. mail x@y.z")).toEqual(["a.ts", "b/c.py"])
    const out = withAttachments("why?", [{ path: "a.ts", content: "let x = 1" }])
    expect(out).toBe('why?\n\n<file path="a.ts">\nlet x = 1\n</file>')
    expect(withAttachments("hi", [])).toBe("hi")
    const big = withAttachments("x", [{ path: "big", content: "y".repeat(MAX_ATTACH_CHARS * 2) }])
    expect(big.length).toBeLessThan(MAX_ATTACH_CHARS + 200)
    expect(big).toContain("(cut short)")
  })
})

describe("shell mode", () => {
  test("argv per platform", () => {
    expect(shellArgv("ls", "linux", { SHELL: "/bin/zsh" })).toEqual(["/bin/zsh", "-c", "ls"])
    expect(shellArgv("dir", "win32", {})[0]).toBe("cmd.exe")
  })

  test("clipping and what the model is told", () => {
    expect(clip("a\nb\nc", 2)).toEqual({ lines: ["a", "b"], hidden: 1 })
    expect(clip("")).toEqual({ lines: [], hidden: 0 })
    const ctx = shellContext({ command: 'echo "hi"', code: 0, stdout: "hi\n", stderr: "", timedOut: false, ms: 3 })
    expect(ctx).toBe(`<shell command="echo 'hi'" status="exit code 0">\nhi\n</shell>`)
  })

  test("runShell runs in the given folder", async () => {
    const { runShell } = await import("../src/shell.ts")
    const dir = mkdtempSync(join(tmpdir(), "hyped-shell-"))
    const got = await runShell("pwd && echo oops >&2 && exit 3", { cwd: dir })
    expect(got.stdout.trim().endsWith(dir.split("/").pop()!)).toBe(true)
    expect(got.stderr.trim()).toBe("oops")
    expect(got.code).toBe(3)
  })
})

describe("prompt history", () => {
  test("up and down walk it and give the draft back", () => {
    const h = new PromptHistory(["one", "two"])
    expect(h.up("draft")).toBe("two")
    expect(h.up("two")).toBe("one")
    expect(h.up("one")).toBeNull()
    expect(h.down()).toBe("two")
    expect(h.down()).toBe("draft")
    expect(h.down()).toBeNull()
  })

  test("repeats are not kept twice and it is saved", () => {
    const path = join(mkdtempSync(join(tmpdir(), "hyped-hist-")), "h.json")
    const h = PromptHistory.load(path)
    h.push("a")
    h.push("a")
    h.push("  ")
    h.push("b")
    expect(JSON.parse(readFileSync(path, "utf8"))).toEqual(["a", "b"])
    expect(PromptHistory.load(path).entries).toEqual(["a", "b"])
  })
})

describe("transcript formatting", () => {
  test("tool titles", () => {
    expect(toolName("edit_file")).toBe("Update")
    expect(toolName("run_tests")).toBe("Run tests")
    expect(toolTitle("edit_file", "src/a.py\n- x\n+ y")).toBe("Update(src/a.py)")
    expect(toolTitle("git_status", "")).toBe("Git status")
    expect(toolTitle("read_file", "x".repeat(100), 10)).toBe("Read(xxxxxxxxx…)")
  })

  test("hanging output", () => {
    expect(hanging(["Done"])).toBe("  ⎿  Done")
    expect(hanging(["a", "b"], 3)).toBe("  ⎿  a\n     b\n     … +3 lines")
    expect(hanging([])).toBe("  ⎿  (no output)")
  })

  test("welcome box and tildify", () => {
    const lines = welcomeLines({ version: "1.0", cwd: "~/x", model: "tiny" })
    expect(lines[0]).toBe("✻ Welcome to hyped-pro 1.0")
    expect(lines).toContain("  cwd: ~/x")
    expect(lines).toContain("  model: tiny")
    expect(tildify("/home/a/code", "/home/a")).toBe("~/code")
    expect(tildify("/homer", "/home")).toBe("/homer")
  })
})

describe("memory", () => {
  test("notes are list items under a header", () => {
    const first = addNote("", "run ruff\nbefore commits")
    expect(first).toBe(`${MEMORY_HEADER}\n- run ruff before commits\n`)
    expect(addNote(first, "use uv")).toBe(`${first}- use uv\n`)
    expect(addNote("# Mine\n\n- a", "b")).toBe("# Mine\n\n- a\n- b\n")
    expect(addNote("x", "  ")).toBe("x")
  })

  test("the system prompt carries the notes", () => {
    expect(systemWithMemory(null, null)).toBeNull()
    expect(systemWithMemory("sys", "  ")).toBe("sys")
    expect(systemWithMemory(null, "- a")).toContain("HYPERNIX.md")
    expect(systemWithMemory("sys", "- a")!.startsWith("sys\n\n")).toBe(true)
  })
})

describe("the command menu", () => {
  test("prefix matches first, then names containing what was typed", () => {
    expect(completions("/st").map((c) => c.name)).toEqual(["status", "system"])
    expect(completions("/t").map((c) => c.name)).toEqual(["thinking", "tools", "t1"])
    expect(completions("/mo").map((c) => c.name)).toEqual(["models", "model", "mode", "memory"])
    expect(completions("/ss").map((c) => c.name)).toContain("permissions")
    expect(completions("/status now")).toEqual([])
    expect(completions("//x")).toEqual([])
  })

  test("the new commands and aliases parse", () => {
    expect(parseInput("/plan")).toMatchObject({ kind: "command", name: "mode" })
    expect(parseInput("/permissions reset")).toMatchObject({ kind: "command", name: "permissions", args: ["reset"] })
    expect(parseInput("/memory use uv")).toMatchObject({ kind: "command", name: "memory", rest: "use uv" })
  })
})
