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
| 🛰 OSCBench, formerly RSOSTBTEST-pro (`ray0rf1re/OSCBench`) | Runnable | The 85 public examples. Benchie scores **29** itself (numeric, multiple choice, exact, normalized, structural JSON); rubric, unit-test, research, agentic, tool-call, behaviour and validator items are reported as skipped, with the reason. Published leaderboard shown. |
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
- **One of HyperNix's own models** with `--hnx` (0.73.2): HyperNix0xV2, V3,
  V3-2 or V3-3. No GGUF to make and no server to start:
  - `--hnx ./my-v3`: a folder `hnx brew` saved (`config.json`,
    `model.safetensors` and a `tokenizer.json` or `char_vocab.json`);
  - `--hnx my-v3`: a model `hnx brew` made, found in `./brewer_models` or
    `$HNX_BREWER_MODELS`;
  - `--hnx owner/name` (also `hf:owner/name`, `owner/name@revision` or the
    `https://huggingface.co/...` link): downloaded once, the weights, config
    and tokenizer only, into `~/.hypernix/benchie/data/models`;
  - `--hnx hyperNix.4-nano`: a name from the
    [HyperNix collection](https://huggingface.co/collections/ray0rf1re/hyper-nix-v0x).
    `benchie models` lists it, says which models Benchie runs, and marks the
    ones already downloaded. `benchie pull NAME` only downloads.

  `--runtime torch` (the default) runs the model in Benchie's own process
  (`--device`, `--dtype`, `--loops` for a V3-2 or V3-3 core). A V3-3 model
  decodes through its compact cache. `--runtime server` has HyperLink's
  managed runner convert the model to GGUF (cached) and serve it with the
  llama.cpp fork, or with its PyTorch server when there is no fork build,
  for the length of the run, then stops it. The TUI has the same choice
  (ctrl+b: openai → strife → hypernix).

  A repo uploaded straight from a training run, with no `config.json`, has
  its config read from the run's `model.pt`, tensors only. A `model.pt`
  that holds Python objects is refused, with how to allow it.

Every model is asked at temperature 0 unless told otherwise, so a run can be
repeated.

## lm-eval

`benchie lm-eval MODEL --tasks hellaswag,arc_easy` runs any task of
EleutherAI's [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
(`pip install hypernix[lmeval]`). *MODEL* is anything `--hnx` takes:

```bash
benchie models                                   # the HyperNix collection
benchie lm-eval hyperNix.4-nano --tasks arc_easy,lambada_openai --limit 200
benchie lm-eval ./my-v33 --tasks gsm8k --num-fewshot 5 --loops 4
benchie lm-eval hyper-Nix.2 --tasks hellaswag    # a transformers model in the collection
```

A HyperNix model runs in this process. Its log-likelihoods, rolling
perplexities and generations are what lm-eval's own `hf` model computes on
the same model converted to transformers: on `hyperNix.4-nano`, `arc_easy`,
`lambada_openai`, `wikitext` and `gsm8k` gave identical numbers, request by
request. A model in the collection that is not HyperNix's own format (a
Qwen2, say) is found out from its `config.json` before any weights are
fetched, and run with lm-eval's `hf` model instead.

Each task becomes a Benchie run (`lm-eval:<task>`), ranked by its main metric
(`acc_norm`, else `acc`, `exact_match`, ...), with a 95% interval from
lm-eval's standard error. So `benchie runs`, `benchie show` and
`benchie leaderboard lm-eval:arc_easy` list them beside Benchie's own, and
the full lm-eval result is kept in the run's `lm_eval.json` (with every
sample, given `--log-samples`).

The model is also registered with lm-eval as `hypernix`, so lm-eval's own
calls take it once `hypernix.benchie.lmeval` is imported:

```python
import lm_eval
import hypernix.benchie.lmeval  # noqa: F401
lm_eval.simple_evaluate(model="hypernix", model_args="pretrained=hyperNix.4-nano", tasks=["hellaswag"])
```

Requests run one at a time, on the whole sequence: V3 and V3-2 keep no KV
cache, and a padded batch would pool padding into their chunk summaries.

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
