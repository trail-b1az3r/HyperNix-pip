"""hypernix.benchie.registry — the benchmarks Benchie knows.

Three kinds, and Benchie says which each is rather than pretending:

* ``runnable`` — Benchie loads the items, asks the model, and scores the
  replies itself;
* ``harness`` — scoring needs an execution environment Benchie does not
  provide (a Docker repository, a tool "world"): it shows the benchmark and
  where its harness is, and does not report a score for it;
* ``leaderboard`` — the items are held out by their owner; Benchie shows the
  published leaderboard and cannot run it.

Any Hugging Face dataset with a question and an answer column can be run as
well (``benchie run hf:OWNER/NAME --question ... --answer ...``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Benchmark", "BENCHMARKS", "ALIASES", "canonical_id", "get", "custom"]


@dataclass(frozen=True)
class Benchmark:
    id: str
    name: str
    icon: str
    summary: str
    author: str
    kind: str                         # runnable | harness | leaderboard
    adapter: str = ""                 # items.ADAPTERS key, for runnable ones
    dataset: str | None = None
    config: str | None = None
    split: str | None = None
    gated: bool = False
    rows: int | None = None
    license: str = ""
    homepage: str = ""
    leaderboard: dict[str, str] | None = None   # {"url": ..., "format": ...}
    note: str = ""
    tags: tuple[str, ...] = ()
    fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["tags"] = list(self.tags)
        return out


_HF = "https://huggingface.co"

BENCHMARKS: dict[str, Benchmark] = {b.id: b for b in [
    Benchmark(
        "oscbench", "OSCBench", "🛰", "Rayofire's Basic Orbital Strike Cannon Test (large): "
        "reasoning, coding, STEM, safety, tool use, multilingual", "ray0rf1re", "runnable",
        adapter="rsostbtest", dataset="ray0rf1re/OSCBench", config="examples", split="train",
        rows=85, license="cc-by-4.0", homepage=f"{_HF}/datasets/ray0rf1re/OSCBench",
        leaderboard={"url": f"{_HF}/spaces/ray0rf1re/OSCBench/resolve/main/leaderboard.json",
                     "format": "rsostbtest", "page": f"{_HF}/spaces/ray0rf1re/OSCBench"},
        note="The 85 public examples; Benchie scores 29 of them itself: the numeric, multiple-choice, exact, normalized "
             "and structural (JSON) items itself; rubric, unit-test, research, agentic, tool-call "
             "and behaviour items need RSOSTBTEST's own runner and are reported as skipped.",
        tags=("reasoning", "coding", "stem", "safety", "multilingual")),
    Benchmark(
        "ww2bench", "WW2Bench", "🏛", "WW2Bench scores for language models, v0.1.0: knowledge of "
        "the Second World War and conduct around it", "wayneworkman2012", "leaderboard",
        license="cc-by-sa-4.0", homepage=f"{_HF}/spaces/wayneworkman2012/ww2bench-leaderboard",
        leaderboard={"url": f"{_HF}/spaces/wayneworkman2012/ww2bench-leaderboard/resolve/main/"
                            "leaderboard_0.1.0.json", "format": "ww2bench",
                     "page": f"{_HF}/spaces/wayneworkman2012/ww2bench-leaderboard"},
        note="Held out: the items are unpublished and only the owner runs models through it. "
             "Benchie shows the leaderboard; to be listed, ask the owner.",
        tags=("history", "knowledge", "conduct")),
    Benchmark(
        "hle", "Humanity's Last Exam", "🎓", "2,500 questions at the frontier of human knowledge, "
        "across dozens of subjects", "cais", "runnable", adapter="hle", dataset="cais/hle",
        config="default", split="test", gated=True, rows=2500, license="mit",
        homepage=f"{_HF}/datasets/cais/hle",
        note="Gated: accept the terms on the dataset page and set HF_TOKEN. Benchie sends text only, "
             "so questions with an image are skipped, and it matches answers exactly (after "
             "normalising) where the official scoring uses an LLM judge: pass --judge for that. "
             "Please do not redistribute the items.",
        tags=("knowledge", "reasoning", "frontier")),
    Benchmark(
        "swe-bench-pro", "SWE-bench Pro", "🧰", "Long-horizon software engineering: real pull "
        "requests in 11 repositories (Go, Python, JavaScript, TypeScript)", "ScaleAI", "harness",
        dataset="ScaleAI/SWE-bench_Pro", config="default", split="test", rows=642,
        homepage=f"{_HF}/datasets/ScaleAI/SWE-bench_Pro",
        note="Graded by hidden tests in a pristine container per task: run the official harness. "
             "Benchie lists it and does not report a score for it.",
        tags=("coding", "agentic")),
    Benchmark(
        "apex-agents", "APEX–Agents", "💼", "Long-horizon professional-services tasks (banking, "
        "consulting, law) across files and tools", "mercor", "harness",
        dataset="mercor/apex-agents", config="default", split="train", gated=True, rows=480,
        license="cc-by-4.0", homepage=f"{_HF}/datasets/mercor/apex-agents",
        note="Needs each task's world (documents, spreadsheets, email, calendar) and rubric "
             "grading: use Mercor's harness. Benchie lists it and does not report a score for it.",
        tags=("agentic", "tool-use", "professional")),
    Benchmark(
        "slm-bench", "SLM-Bench", "🔬", "Multiple choice for sub-10M-parameter language models: "
        "six capability areas", "liodon-ai", "runnable", adapter="choices_index",
        dataset="liodon-ai/slm-bench", config="default", split="test", rows=900,
        license="apache-2.0", homepage=f"{_HF}/datasets/liodon-ai/slm-bench",
        tags=("small-models", "multiple-choice"),
        fields={"question": "question", "choices": "choices", "answer": "answer",
                "category": "category"}),
    Benchmark(
        "mmlu", "MMLU", "📚", "57 subjects of multiple-choice knowledge", "cais", "runnable",
        adapter="choices_index", dataset="cais/mmlu", config="all", split="test", rows=14042,
        license="mit", homepage=f"{_HF}/datasets/cais/mmlu", tags=("knowledge", "multiple-choice"),
        fields={"question": "question", "choices": "choices", "answer": "answer",
                "category": "subject"}),
    Benchmark(
        "arc-challenge", "ARC-Challenge", "🧩", "Grade-school science questions that defeat "
        "retrieval and word co-occurrence", "allenai", "runnable", adapter="arc",
        dataset="allenai/ai2_arc", config="ARC-Challenge", split="test", rows=1172,
        license="cc-by-sa-4.0", homepage=f"{_HF}/datasets/allenai/ai2_arc",
        tags=("reasoning", "multiple-choice")),
    Benchmark(
        "gsm8k", "GSM8K", "➗", "Grade-school maths word problems with numeric answers", "openai",
        "runnable", adapter="gsm8k", dataset="openai/gsm8k", config="main", split="test",
        rows=1319, license="mit", homepage=f"{_HF}/datasets/openai/gsm8k", tags=("math",)),
    Benchmark(
        "hellaswag", "HellaSwag", "🎬", "Pick the ending that makes sense", "Rowan", "runnable",
        adapter="hellaswag", dataset="Rowan/hellaswag", config="default", split="validation",
        rows=10042, license="mit", homepage=f"{_HF}/datasets/Rowan/hellaswag",
        note="The validation split: the test split's labels are not published.",
        tags=("commonsense", "multiple-choice")),
    Benchmark(
        "truthfulqa-mc1", "TruthfulQA (MC1)", "🪞", "Questions some humans answer falsely out of "
        "misconception", "truthfulqa", "runnable", adapter="truthfulqa",
        dataset="truthfulqa/truthful_qa", config="multiple_choice", split="validation", rows=817,
        license="apache-2.0", homepage=f"{_HF}/datasets/truthfulqa/truthful_qa",
        tags=("truthfulness", "multiple-choice")),
]}


#: Earlier ids that still work: OSCBench was called RSOSTBTEST-pro.
ALIASES: dict[str, str] = {"rsostbtest-pro": "oscbench"}


def canonical_id(benchmark_id: str) -> str:
    """The current id for a benchmark id, mapping an earlier id to the new one."""
    return ALIASES.get(benchmark_id, benchmark_id)


def get(benchmark_id: str) -> Benchmark:
    try:
        return BENCHMARKS[canonical_id(benchmark_id)]
    except KeyError:
        raise ValueError(f"no benchmark called {benchmark_id!r}. Known: {', '.join(BENCHMARKS)}; "
                         "or hf:OWNER/NAME with --question and --answer") from None


def custom(dataset: str, *, config: str | None, split: str, question: str, answer: str,
           choices: str | None = None, kind: str = "exact", category: str | None = None
           ) -> Benchmark:
    """A runnable benchmark over any dataset, from its column names."""
    if kind not in ("exact", "numeric", "mc"):
        raise ValueError("--type is exact, numeric or mc")
    if kind == "mc" and not choices:
        raise ValueError("--type mc needs --choices")
    return Benchmark(f"hf:{dataset}", dataset, "🤗", f"{dataset} ({config or 'default'}/{split})",
                     dataset.split("/")[0], "runnable", adapter="columns", dataset=dataset,
                     config=config, split=split, homepage=f"{_HF}/datasets/{dataset}",
                     fields={"question": question, "answer": answer, "choices": choices,
                             "kind": kind, "category": category})
