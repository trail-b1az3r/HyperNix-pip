"""Full small-language-model trainer.

Streams text/JSONL/CSV corpora and provides gradient accumulation, AMP,
validation, cosine/linear/constant scheduling, early stopping, metrics,
retained checkpoints, and optimizer-state resume. Single process, one
device (CPU or accelerator); distributed training is intentionally not
claimed by this implementation.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from hypernix.training.train import load_snapshot, save_snapshot


@dataclass
class FullTrainConfig:
    model_dir: str | Path
    dataset_path: str | Path
    out_dir: str | Path
    validation_path: str | Path | None = None
    text_column: str = "text"
    steps: int = 10_000
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    context_length: int = 1024
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    #: wsd only: the share of the steps after warmup spent decaying (1 - sqrt), after a flat phase.
    decay_fraction: float = 0.2
    dtype: str = "float32"
    device: str | None = None
    seed: int = 42
    shuffle_buffer: int = 2048
    log_every: int = 10
    save_every: int = 500
    eval_every: int = 500
    eval_steps: int = 50
    early_stopping_patience: int = 0
    min_delta: float = 0.0
    max_checkpoints: int = 3
    resume_from: str | Path | None = None
    gradient_checkpointing: bool = False

    def validate(self) -> None:
        for name in ("steps", "batch_size", "gradient_accumulation_steps",
                     "context_length", "log_every", "eval_steps", "max_checkpoints"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        for name in ("save_every", "eval_every", "warmup_steps",
                     "early_stopping_patience", "shuffle_buffer"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        numeric = (self.learning_rate, self.min_learning_rate, self.weight_decay,
                   self.grad_clip, self.min_delta)
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("learning-rate, decay, clipping, and delta values must be finite")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("learning_rate must be > 0 and min_learning_rate >= 0")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if self.warmup_steps > self.steps:
            raise ValueError("warmup_steps cannot exceed total steps")
        if self.early_stopping_patience and (
            self.validation_path is None or self.eval_every == 0
        ):
            raise ValueError("early_stopping_patience requires validation_path and eval_every > 0")
        if min(self.weight_decay, self.grad_clip, self.min_delta) < 0:
            raise ValueError("weight_decay, grad_clip, and min_delta must be >= 0")
        if not self.text_column:
            raise ValueError("text_column must be non-empty")
        if self.optimizer != "adamw":
            raise ValueError("optimizer currently supports only adamw")
        if self.scheduler not in {"cosine", "linear", "constant", "wsd"}:
            raise ValueError("scheduler must be cosine, linear, constant, or wsd")
        if not 0 < self.decay_fraction <= 1:
            raise ValueError("decay_fraction must be in (0, 1]")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("dtype must be float32, float16, or bfloat16")


@dataclass(frozen=True)
class FullTrainResult:
    output_dir: Path
    steps_completed: int
    best_validation_loss: float | None
    stopped_early: bool
    elapsed_seconds: float


def _iter_text_files(path: Path, text_column: str) -> Iterator[str]:
    """Read supported corpora one record at a time.

    A JSONL or CSV file whose records all lack a usable *text_column* stops the run with an
    error naming the file and the columns it has, instead of quietly adding nothing (a dataset
    keeping its text under another name, ``quote`` say, once fed a run 0 of its tokens)."""
    paths = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    paths = [p for p in paths if p.suffix.lower() in {".txt", ".text", ".md", ".jsonl", ".csv"}]
    if not paths:
        raise FileNotFoundError(f"no supported text corpus files found at {path}")
    for file in paths:
        suffix = file.suffix.lower()
        if suffix in {".txt", ".text", ".md"}:
            with file.open("r", encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    value = line.strip()
                    if value:
                        yield value
            continue
        records = used = 0
        columns: list[str] = []
        if suffix == ".jsonl":
            with file.open("r", encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{file}:{number}: invalid JSONL: {exc}") from exc
                    records += 1
                    if not columns and isinstance(record, dict):
                        columns = list(record)
                    value = record.get(text_column) if isinstance(record, dict) else None
                    if isinstance(value, str) and value.strip():
                        used += 1
                        yield value.strip()
        else:
            with file.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                columns = list(reader.fieldnames or [])
                for row in reader:
                    records += 1
                    value = row.get(text_column)
                    if value and value.strip():
                        used += 1
                        yield value.strip()
        if records and not used:
            raise ValueError(
                f"{file}: none of its {records:,} records has text in column {text_column!r}; "
                f"its columns are {columns}. Set text_column, or convert the file.")


def _iter_token_blocks(path: Path, tokenizer: Any, context_length: int,
                       text_column: str = "text") -> Iterator[torch.Tensor]:
    """Tokenize incrementally; documents are separated by EOS where available."""
    pending: list[int] = []
    eos = tokenizer.eos_token_id
    width = context_length + 1
    for text in _iter_text_files(path, text_column):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        pending.extend(ids)
        if eos is not None:
            pending.append(int(eos))
        while len(pending) >= width:
            current, pending = pending[:width], pending[width:]
            yield torch.tensor(current, dtype=torch.long)


def _shuffle_stream(source: Iterator[torch.Tensor], size: int,
                    seed: int) -> Iterator[torch.Tensor]:
    """Bounded-memory shuffle; larger buffers improve mixing."""
    if size <= 1:
        yield from source
        return
    import random
    rng = random.Random(seed)
    buffer: list[torch.Tensor] = []
    for item in source:
        if len(buffer) < size:
            buffer.append(item)
        else:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = item
    rng.shuffle(buffer)
    yield from buffer


class _BatchStream:
    def __init__(self, path: Path, tokenizer: Any, cfg: FullTrainConfig,
                 shuffle: bool, seed: int) -> None:
        self.path, self.tokenizer, self.cfg = path, tokenizer, cfg
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.iterator: Iterator[torch.Tensor] = iter(())
        self.blocks_seen = 0
        self._restart()

    def _restart(self) -> None:
        source = _iter_token_blocks(self.path, self.tokenizer,
                                    self.cfg.context_length, self.cfg.text_column)
        if self.shuffle:
            source = _shuffle_stream(source, self.cfg.shuffle_buffer,
                                     self.seed + self.epoch)
        self.iterator = iter(source)
        self.epoch += 1

    def _next_block(self) -> torch.Tensor:
        try:
            block = next(self.iterator)
        except StopIteration:
            self._restart()
            try:
                block = next(self.iterator)
            except StopIteration as exc:
                raise RuntimeError(
                    f"{self.path} has no complete {self.cfg.context_length + 1}-token blocks"
                ) from exc
        self.blocks_seen += 1
        return block

    def seek(self, blocks: int) -> None:
        """Recreate the deterministic stream position after a checkpoint."""
        if blocks < 0:
            raise ValueError("blocks must be >= 0")
        for _ in range(blocks):
            self._next_block()

    def next_batch(self, device: torch.device) -> torch.Tensor:
        rows = [self._next_block() for _ in range(self.cfg.batch_size)]
        return torch.stack(rows).to(device, non_blocking=True)


def _gradients_finite(model: torch.nn.Module) -> bool:
    return all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item())
        for parameter in model.parameters()
    )


def _loss(model: torch.nn.Module, inputs: torch.Tensor,
          labels: torch.Tensor) -> torch.Tensor:
    result = model(input_ids=inputs, labels=labels)
    value = result.get("loss") if isinstance(result, dict) else getattr(result, "loss", None)
    if value is None:
        raise RuntimeError("model did not return a loss for labelled inputs")
    if value.ndim:
        value = value.mean()
    if not torch.isfinite(value):
        raise FloatingPointError(f"non-finite loss: {value.detach().item()}")
    return value


def _make_scheduler(optimizer: torch.optim.Optimizer, cfg: FullTrainConfig):
    def multiplier(step: int) -> float:
        if cfg.warmup_steps and step < cfg.warmup_steps:
            return max(1, step + 1) / cfg.warmup_steps
        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) /
                                max(1, cfg.steps - cfg.warmup_steps)))
        if cfg.scheduler == "linear":
            factor = 1.0 - progress
        elif cfg.scheduler == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif cfg.scheduler == "wsd":
            # Warmup-stable-decay with IMU-1's 1 - sqrt(t) decay over the last decay_fraction
            # (arXiv:2602.02522: 20% matched cosine at 70M; the MVA paper's 8M models decay 20%).
            start = 1.0 - cfg.decay_fraction
            factor = 1.0 if progress < start else 1.0 - math.sqrt((progress - start) / cfg.decay_fraction)
        else:
            factor = 1.0
        return cfg.min_learning_rate / cfg.learning_rate + (
            1.0 - cfg.min_learning_rate / cfg.learning_rate
        ) * factor
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _autocast(device: torch.device, dtype: torch.dtype, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _evaluate(model: torch.nn.Module, stream: _BatchStream, device: torch.device,
              dtype: torch.dtype, amp: bool, count: int) -> float:
    model.eval()
    values: list[float] = []
    try:
        with torch.no_grad():
            for _ in range(count):
                batch = stream.next_batch(device)
                with _autocast(device, dtype, amp):
                    values.append(float(_loss(model, batch[:, :-1], batch[:, 1:]).item()))
    finally:
        model.train()
    return sum(values) / len(values)


def _append_metric(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def _save_checkpoint(model: torch.nn.Module, optimizer: Any, scheduler: Any,
                     scaler: Any, cfg: FullTrainConfig, tokenizer_source: Path,
                     output: Path, step: int, best_loss: float | None,
                     bad_evals: int) -> Path:
    root = output / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step-{step:08d}"
    temporary = root / f".step-{step:08d}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    save_snapshot(model, temporary, tokenizer_source=tokenizer_source)
    torch.save({
        "step": step, "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "best_validation_loss": best_loss, "bad_evals": bad_evals,
        "train_blocks_seen": step * cfg.gradient_accumulation_steps * cfg.batch_size,
        "config": {key: str(value) if isinstance(value, Path) else value
                    for key, value in asdict(cfg).items()},
    }, temporary / "trainer_state.pt")
    if final.exists():
        shutil.rmtree(final)
    temporary.replace(final)
    pointer_tmp = output / ".latest.json.tmp"
    pointer_tmp.write_text(json.dumps({"checkpoint": str(final.relative_to(output))}),
                           encoding="utf-8")
    pointer_tmp.replace(output / "latest.json")
    saved = sorted(root.glob("step-*"))
    for stale in saved[:-cfg.max_checkpoints]:
        shutil.rmtree(stale, ignore_errors=True)
    return final


def train(config: FullTrainConfig | None = None, **kwargs: Any) -> FullTrainResult:
    """Train an SLM. Steps count optimizer updates, not micro-batches.

    Supports plain text, JSONL records, and CSV rows. JSONL/CSV use
    FullTrainConfig.text_column. Training data is streamed and shuffled
    with a bounded buffer; the entire corpus is never materialized.
    """
    if config is not None and kwargs:
        raise TypeError("pass FullTrainConfig or keyword arguments, not both")
    cfg = config or FullTrainConfig(**kwargs)
    cfg.validate()
    started = time.monotonic()
    output = Path(cfg.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    if cfg.device:
        device = torch.device(cfg.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    dtype_map = {"float32": torch.float32, "float16": torch.float16,
                 "bfloat16": torch.bfloat16}
    dtype = dtype_map[cfg.dtype]
    if cfg.dtype == "float16" and device.type != "cuda":
        raise ValueError("float16 AMP requires CUDA; use float32 or bfloat16 on CPU")
    if cfg.dtype == "bfloat16" and device.type not in {"cpu", "cuda"}:
        raise ValueError("bfloat16 autocast is supported here only on CPU or CUDA")
    if cfg.dtype == "bfloat16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA device does not support bfloat16; use float16 or float32")
    amp = cfg.dtype != "float32"

    source_model = Path(cfg.model_dir)
    resume = Path(cfg.resume_from) if cfg.resume_from else None
    if resume is not None and (resume / "latest.json").is_file():
        pointer = json.loads((resume / "latest.json").read_text(encoding="utf-8"))
        relative = pointer.get("checkpoint") if isinstance(pointer, dict) else None
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"invalid latest checkpoint pointer in {resume}")
        root = resume.resolve()
        candidate = (root / relative).resolve()
        if root not in candidate.parents:
            raise ValueError("latest checkpoint pointer escapes the output directory")
        resume = candidate
    tokenizer_source = source_model if source_model.exists() else resume
    if tokenizer_source is None:
        raise FileNotFoundError(f"model/tokenizer snapshot not found: {source_model}")
    model, _ = load_snapshot(resume or source_model)
    model.to(device)
    if cfg.gradient_checkpointing:
        from hypernix.system.vram import checkpoint_blocks
        checkpoint_blocks(model, every=1)
    model.train()

    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Full SLM training requires transformers: pip install 'hypernix[train]'"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source), use_fast=True)
    train_stream = _BatchStream(Path(cfg.dataset_path), tokenizer, cfg, True, cfg.seed)
    valid_stream = (_BatchStream(Path(cfg.validation_path), tokenizer, cfg, False, cfg.seed)
                    if cfg.validation_path else None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    scheduler = _make_scheduler(optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.dtype == "float16" and device.type == "cuda"))
    step, best_loss, bad_evals = 0, None, 0
    if resume is not None:
        state_file = resume / "trainer_state.pt"
        if not state_file.is_file():
            raise FileNotFoundError(f"checkpoint missing trainer_state.pt: {resume}")
        try:
            state = torch.load(state_file, map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch 1.13 compatibility; this is our own local checkpoint.
            state = torch.load(state_file, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state.get("scaler", {}))
        saved_config = state.get("config", {})
        for key in ("model_dir", "dataset_path", "text_column", "context_length",
                    "batch_size", "gradient_accumulation_steps", "shuffle_buffer",
                    "seed", "learning_rate", "min_learning_rate", "warmup_steps",
                    "weight_decay", "grad_clip", "optimizer", "scheduler", "dtype"):
            saved_value = saved_config.get(key)
            current_value = getattr(cfg, key)
            if isinstance(current_value, Path):
                current_value = str(current_value)
            if saved_value is not None and saved_value != current_value:
                raise ValueError(
                    f"resume configuration mismatch for {key}: checkpoint={saved_value!r}, "
                    f"current={current_value!r}"
                )
        step = int(state["step"])
        if step > cfg.steps:
            raise ValueError(
                f"checkpoint is already at step {step}, beyond requested total steps {cfg.steps}"
            )
        best_loss = state.get("best_validation_loss")
        bad_evals = int(state.get("bad_evals", 0))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        train_stream.seek(int(state.get(
            "train_blocks_seen", step * cfg.gradient_accumulation_steps * cfg.batch_size
        )))

    metrics_path = output / "metrics.jsonl"
    if step == 0:
        metrics_path.write_text("", encoding="utf-8")
    optimizer.zero_grad(set_to_none=True)
    stopped_early = False
    consecutive_overflows = 0
    while step < cfg.steps:
        micro_losses: list[float] = []
        for _ in range(cfg.gradient_accumulation_steps):
            batch = train_stream.next_batch(device)
            with _autocast(device, dtype, amp):
                loss = _loss(model, batch[:, :-1], batch[:, 1:])
                scaled_loss = loss / cfg.gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()
            micro_losses.append(float(loss.detach().item()))
        scaler.unscale_(optimizer)
        if not _gradients_finite(model):
            optimizer.zero_grad(set_to_none=True)
            if cfg.dtype == "float16" and device.type == "cuda":
                scaler.update()
                consecutive_overflows += 1
                if consecutive_overflows >= 10:
                    raise FloatingPointError(
                        "10 consecutive FP16 gradient overflows; lower the learning rate "
                        "or use bfloat16/float32"
                    )
                continue
            raise FloatingPointError("non-finite gradients detected; optimizer step was not applied")
        consecutive_overflows = 0
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        record: dict[str, Any] = {
            "step": step, "train_loss": sum(micro_losses) / len(micro_losses),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch": train_stream.epoch,
            "elapsed_seconds": time.monotonic() - started,
        }
        if valid_stream is not None and cfg.eval_every and step % cfg.eval_every == 0:
            val_loss = _evaluate(model, valid_stream, device, dtype, amp, cfg.eval_steps)
            record["validation_loss"] = val_loss
            if best_loss is None or val_loss < best_loss - cfg.min_delta:
                best_loss, bad_evals = val_loss, 0
                save_snapshot(model, output / "best", tokenizer_source=tokenizer_source)
            else:
                bad_evals += 1
            if cfg.early_stopping_patience and bad_evals >= cfg.early_stopping_patience:
                stopped_early = True
        if (step % cfg.log_every == 0 or step == 1 or step == cfg.steps
                or stopped_early or "validation_loss" in record):
            _append_metric(metrics_path, record)
        if step % cfg.log_every == 0 or step == 1 or step == cfg.steps or stopped_early:
            print(f"[hypernix.full.train] step {step}/{cfg.steps} "
                  f"loss={record['train_loss']:.5f} lr={record['learning_rate']:.3e}",
                  flush=True)
        if cfg.save_every and step % cfg.save_every == 0:
            _save_checkpoint(model, optimizer, scheduler, scaler, cfg,
                             tokenizer_source, output, step, best_loss, bad_evals)
        if stopped_early:
            break

    save_snapshot(model, output, tokenizer_source=tokenizer_source)
    _save_checkpoint(model, optimizer, scheduler, scaler, cfg,
                     tokenizer_source, output, step, best_loss, bad_evals)
    return FullTrainResult(output, step, best_loss, stopped_early,
                           time.monotonic() - started)
