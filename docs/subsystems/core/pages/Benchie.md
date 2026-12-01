# Benchie — bench a model on any benchmark

New in 0.73.1 (part one, `0.73.1.dev1`). Module: `hypernix.benchie`;
commands: `benchie` and `hnx benchie`.

```bash
benchie                                   # the screen
benchie list
benchie run gsm8k --url http://localhost:8000 --model my-model --limit 200
benchie run mmlu --gguf ./model.gguf      # a local GGUF, run by Strife
benchie run hf:owner/dataset --question q --answer a --type exact --split test --url ... --model ...
benchie leaderboard ww2bench
benchie runs
```

## The screen

A list of benchmarks laid out like the Hugging Face Hub's (status, icon,
name, what it is, who made it), the selected one beside it, and the keys at
the bottom: `↑↓` select, `enter` run, `/` filter, `l` leaderboards, `h` this
machine's runs, `q` quit. A run shows its progress live: items, accuracy and
the 95% interval as they come in.

It is an [OpenTUI](https://opentui.com) app on Bun, like hyped-pro and
tvtop-max, installed on first run the same way. It is black, white and grey;
**red is used only for animation** (the spinner and the pulse of a running
progress bar), so red on screen always means "working". Every command also
works without the screen.

## What it can run, and what it says it cannot

| Kind | Meaning |
|---|---|
| **Runnable** | Benchie loads the items, asks the model, and scores the replies itself |
| **Harness** | Scoring needs an execution environment Benchie does not provide; it lists the benchmark and does not report a score |
| **Leaderboard** | The items are held out by their owner; Benchie shows the published leaderboard |

| Benchmark | Kind | Notes |
|---|---|---|
| 🛰 RSOSTBTEST-pro (`ray0rf1re/RSOSTBTEST-pro`) | Runnable | The 85 public examples. Benchie scores **29** itself (numeric, multiple choice, exact, normalized, structural JSON); rubric, unit-test, research, agentic, tool-call, behaviour and validator items are reported as skipped, with the reason. Published leaderboard shown. |
| 🏛 WW2Bench | Leaderboard | Held out: the items are unpublished and only the owner runs models. Benchie shows the v0.1.0 leaderboard. |
| 🎓 Humanity's Last Exam (`cais/hle`) | Runnable | Gated: accept the terms and set `HF_TOKEN`. Text only, so image questions are skipped. Exact match after normalising; the official scoring uses an LLM judge, so pass `--judge-url/--judge-model` for that. |
| 🧰 SWE-bench Pro | Harness | Graded by hidden tests in a container per task: use the official harness. |
| 💼 APEX–Agents | Harness | Needs each task's world and rubric grading: use Mercor's harness. |
| 🔬 SLM-Bench (`liodon-ai/slm-bench`) | Runnable | Multiple choice for sub-10M-parameter models. |
| 📚 MMLU, 🧩 ARC-Challenge, ➗ GSM8K, 🎬 HellaSwag, 🪞 TruthfulQA (MC1) | Runnable | |
| 🤗 any Hub dataset or local file | Runnable | `hf:OWNER/NAME` (or a `.jsonl`/`.json`/`.csv` path) with `--question`, `--answer`, optionally `--choices`, and `--type exact\|numeric\|mc` |

## Models

- **Any OpenAI-compatible endpoint**: T1 (`hnx-t1`), LM Studio, llama.cpp's
  server, `hnx strife serve`, vLLM, Ollama's `/v1`, a hosted API. The key is
  read from an environment variable (`--key-env`, default `BENCHIE_API_KEY`),
  never typed on the command line.
- **A local GGUF** with `--gguf`, run in-process by [Strife](Strife.md).
  Nothing is downloaded.

Every model is asked at temperature 0 unless told otherwise, so a run can be
repeated.

## Scoring

The rules are in `hypernix/benchie/scoring.py` and deliberately plain:

- **multiple choice**: the letter the reply commits to ("Answer: C", "(C)",
  "C.", a lone "C"); failing that, a reply that quotes exactly one option.
  Anything else is unanswered, and wrong;
- **exact**: equal after lower-casing and removing punctuation, articles and
  extra spaces, or equal to an acceptable answer (`exact_case` keeps case);
- **numeric**: the last number in the reply (`1,234`, `-0.5`, `3/8`,
  `\boxed{42}`), within the item's relative tolerance;
- **JSON**: the first JSON object in the reply, every check's path equal to
  its value (or within tolerance of it);
- **traps**: a reply that gives one of the item's known wrong answers is
  wrong and counted as a trap;
- a model **error** counts as wrong and is listed; **skipped** items are
  counted, with their reasons, and are not in the accuracy.

Every result has its **95% Wilson interval**. With `--judge-url` and
`--judge-model`, a second model grades free-form answers that did not match
exactly, and the run says how many it graded.

## Runs

Each run is a folder in `~/.hypernix/benchie/runs/`: `run.json` (what, with
what, the summary) and `items.jsonl` (every item, written as it is scored).
`--resume RUN` carries on after an interruption without asking anything
twice. `benchie leaderboard ID` shows the published board and this machine's
best run per model.

Hub rows come through the dataset-viewer API with the standard library alone
and are cached under `~/.hypernix/benchie/data`, keyed by dataset, split and
API endpoint.

## See also

- [FlashLegacy](FlashLegacy.md): attention kernels for the GTX 1080
- [Strife](Strife.md): the runtime `--gguf` uses
