"""hypernix.flashlegacy.train — pretrain the paper's decoder on packed documents.

    hnx flash train --preset gtx1080 --data corpus.jsonl --tokenizer ./my-tokenizer \\
        --context 2048 --micro-batch auto --tokens-per-step 524288 --steps 2000 --out run/

Documents are laid end to end into rows of ``--context`` tokens, as the
paper does; a document that reaches a row's end continues as a new segment
in the next row, and attention never crosses a segment. A step accumulates
micro-batches until it has seen ``--tokens-per-step`` tokens, then clips
gradients and steps the optimizer once.

``--micro-batch auto`` measures: it tries 1, 2, 4, ... rows of ``--context``
tokens on a real forward and backward, and keeps the largest that fit in
GPU memory with ``--headroom`` to spare. It never guesses from a formula.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from .model import PRESETS, DecoderConfig, PaperDecoder

__all__ = ["ByteTokenizer", "read_documents", "load_tokenizer", "pack", "find_micro_batch",
           "train", "main"]


class ByteTokenizer:
    """UTF-8 bytes plus three specials: 256 = begin, 257 = end, 258 = pad."""

    vocab_size = 259
    bos, eos, pad = 256, 257, 258

    def encode(self, text: str) -> list[int]:
        return [self.bos, *text.encode("utf-8"), self.eos]

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class _HFTokenizer:
    def __init__(self, spec: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(spec, local_files_only=True)
        self.vocab_size = len(self.tok)

    def encode(self, text: str) -> list[int]:
        ids = self.tok.encode(text)
        if self.tok.eos_token_id is not None:
            ids.append(self.tok.eos_token_id)
        return ids


def load_tokenizer(spec: str) -> Any:
    """``bytes``, or a tokenizer folder / Hugging Face id already on this
    machine (nothing is downloaded)."""
    if spec == "bytes":
        return ByteTokenizer()
    try:
        return _HFTokenizer(spec)
    except Exception as exc:
        raise ValueError(f"could not load the tokenizer {spec!r} from this machine: {exc}. "
                         "Pass a local folder, or download it first.") from exc


def read_documents(path: str | Path) -> Iterator[str]:
    """``.jsonl`` (its ``text`` field), or plain text split at blank lines."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    text = json.loads(line).get("text", "")
                    if text:
                        yield text
        return
    block: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                block.append(line)
            elif block:
                yield "".join(block)
                block = []
    if block:
        yield "".join(block)


def pack(docs: Iterator[list[int]], context: int, rows: int
         ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Micro-batches of ``rows`` rows of ``context`` tokens as one packed batch:
    ``(tokens [rows * context], cu_seqlens)``. Segments never cross a row."""
    if context < 2 or rows < 1:
        raise ValueError("context must be at least 2 and rows at least 1")
    tokens: list[int] = []
    bounds: list[int] = [0]
    row_used = 0
    for doc in docs:
        pos = 0
        while pos < len(doc):
            take = min(len(doc) - pos, context - row_used)
            tokens.extend(doc[pos:pos + take])
            pos += take
            row_used += take
            bounds.append(len(tokens))
            if row_used == context:
                row_used = 0
                if len(tokens) == rows * context:
                    yield (torch.tensor(tokens, dtype=torch.long),
                           torch.tensor(bounds, dtype=torch.int32))
                    tokens, bounds = [], [0]


def _cycle(path: str, tokenizer: Any) -> Iterator[list[int]]:
    seen = False
    while True:
        for text in read_documents(path):
            seen = True
            yield tokenizer.encode(text)
        if not seen:
            raise ValueError(f"{path} has no documents")


def find_micro_batch(model: PaperDecoder, optimizer: torch.optim.Optimizer, context: int,
                     device: torch.device, *, headroom: float = 0.1, max_rows: int = 64,
                     budget: int | None = None) -> tuple[int, list[dict[str, Any]]]:
    """The largest power-of-two rows per micro-batch that ran a forward and
    backward within ``(1 - headroom)`` of the GPU's memory, and what each try
    measured. On a CPU: 1."""
    if device.type != "cuda":
        return 1, [{"rows": 1, "note": "CPU: no measurement"}]
    total = torch.cuda.get_device_properties(device).total_memory
    if budget is not None:
        total = min(total, budget)       # --vram-limit: measure within the cap
    trials: list[dict[str, Any]] = []
    best = 0
    rows = 1
    while rows <= max_rows:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            tokens = torch.randint(0, model.cfg.vocab, (rows * context,), device=device)
            cu = torch.arange(0, rows * context + 1, context, dtype=torch.int32, device=device)
            model.loss(tokens, cu).backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            fits = peak <= (1.0 - headroom) * total
            trials.append({"rows": rows, "peak_bytes": int(peak), "fits": fits})
        except torch.cuda.OutOfMemoryError:
            trials.append({"rows": rows, "peak_bytes": None, "fits": False, "note": "out of memory"})
            fits = False
        finally:
            optimizer.zero_grad(set_to_none=True)
        if not fits:
            break
        best = rows
        rows *= 2
    torch.cuda.empty_cache()
    if best == 0:
        raise RuntimeError(f"one row of {context} tokens does not fit: lower --context")
    return best, trials


def train(cfg: DecoderConfig, data: str, *, tokenizer: str = "bytes", steps: int = 100,
          context: int = 2048, micro_batch: int | str = "auto", tokens_per_step: int | None = None,
          lr: float = 3e-4, optimizer: str = "adamw", device: str | None = None,
          grad_clip: float = 1.0, seed: int = 0, log_every: int = 10, out: str | None = None,
          headroom: float = 0.1, log: Any = print, gpu_use: str | float | None = None,
          vram_limit: str | float | None = None) -> dict[str, Any]:
    """Train and return a summary of what was measured."""
    from hypernix.optimizers.optimizer_framework_v2 import OptimizerFrameworkV2

    from . import kernels

    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = load_tokenizer(tokenizer)
    if tok.vocab_size > cfg.vocab:
        raise ValueError(f"the tokenizer has {tok.vocab_size} tokens; the model's vocab is "
                         f"{cfg.vocab}")
    from hypernix.training import simmer as _simmer

    pot = _simmer.from_env(gpu_use, vram_limit, dev)
    model = PaperDecoder(cfg).to(dev)
    opt = OptimizerFrameworkV2.create(optimizer, model.parameters(), lr=lr)
    if micro_batch == "auto":
        rows, trials = find_micro_batch(model, opt, context, dev, headroom=headroom,
                                        budget=pot.config.vram_limit if pot else None)
    else:
        rows, trials = int(micro_batch), []
    per_micro = rows * context
    tokens_per_step = tokens_per_step or per_micro
    accum = max(1, math.ceil(tokens_per_step / per_micro))
    status = kernels.status()
    log(f"model: {model.num_parameters():,} parameters ({cfg.layers} layers, width {cfg.width}); "
        f"device {dev}; kernels: "
        + ("on, " + str(len(status.get("verified", []))) + " verified" if status.get("active")
           else "off (" + str(status.get("reason")) + ")"))
    log(f"micro-batch: {rows} x {context} tokens; {accum} per step "
        f"= {accum * per_micro:,} tokens per step")
    batches = pack(_cycle(data, tok), context, rows)
    history: list[dict[str, Any]] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        total = 0.0
        for _ in range(accum):
            tokens, cu = next(batches)
            loss = model.loss(tokens.to(dev), cu.to(dev)) / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        record = {"step": step, "loss": round(total, 5), "seconds": round(dt, 4),
                  "tokens_per_second": round(accum * per_micro / dt, 1)}
        history.append(record)
        if step == 1 or step % log_every == 0 or step == steps:
            log(f"step {step:>6}  loss {total:.4f}  {record['tokens_per_second']:,.0f} tok/s")
        if not math.isfinite(total):
            log("the loss is not finite: stopping")
            break
        if pot is not None:
            pot.pace(started=t0)
    elapsed = time.perf_counter() - started
    measured = history[1:] or history                    # step 1 includes warm-up
    summary = {
        "config": cfg.as_dict(), "parameters": model.num_parameters(), "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "kernels_active": bool(status.get("active")), "context": context,
        "micro_batch_rows": rows, "micro_batch_trials": trials, "accumulation": accum,
        "optimizer": optimizer, "lr": lr, "steps": len(history), "seconds": round(elapsed, 2),
        "tokens_per_second_median": round(sorted(r["tokens_per_second"] for r in measured)
                                          [len(measured) // 2], 1),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
        "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"], "history": history,
        "simmer": pot.summary() if pot is not None else None,
    }
    if out:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.as_dict(), "model": model.state_dict()}, folder / "model.pt")
        (folder / "train-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        log(f"saved {folder / 'model.pt'} and train-summary.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hnx flash train",
                                     description="Pretrain the paper's decoder on packed documents.")
    parser.add_argument("--preset", default="gtx1080", choices=sorted(PRESETS))
    parser.add_argument("--data", required=True, help=".jsonl with a text field, or plain text")
    parser.add_argument("--tokenizer", default="bytes",
                        help="'bytes', or a tokenizer folder / id already on this machine")
    parser.add_argument("--vocab", type=int, default=None, help="override the preset's vocab")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--micro-batch", default="auto",
                        help="rows per micro-batch, or 'auto' to measure the largest that fits")
    parser.add_argument("--tokens-per-step", type=int, default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--optimizer", default="adamw",
                        help="any `hnx optimizer list` key (adamw, v7, v7s, ...)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--headroom", type=float, default=0.1)
    parser.add_argument("--gpu-use", default=None,
                        help="keep the GPU busy only this share of the time, e.g. 50%%")
    parser.add_argument("--vram-limit", default=None,
                        help="hold training to this much GPU memory (6GiB, 60%%); "
                             "--micro-batch auto measures within it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cfg = PRESETS[args.preset]
    if args.vocab or args.tokenizer == "bytes":
        from dataclasses import replace

        cfg = replace(cfg, vocab=args.vocab or ByteTokenizer.vocab_size)
    micro: int | str = args.micro_batch if args.micro_batch == "auto" else int(args.micro_batch)
    try:
        train(cfg, args.data, tokenizer=args.tokenizer, steps=args.steps, context=args.context,
              micro_batch=micro, tokens_per_step=args.tokens_per_step, lr=args.lr,
              optimizer=args.optimizer, device=args.device, seed=args.seed,
              log_every=args.log_every, out=args.out, headroom=args.headroom,
              gpu_use=args.gpu_use, vram_limit=args.vram_limit)
    except (ValueError, RuntimeError) as exc:
        print(f"hnx flash train: {exc}", file=sys.stderr)
        return 2
    return 0
