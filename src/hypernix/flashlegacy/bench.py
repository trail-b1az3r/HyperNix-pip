"""hypernix.flashlegacy.bench — time the attention kernel against PyTorch.

    hnx flash bench                           # packed 2048-token rows, d=64
    hnx flash bench --context 8192 --one-doc --dtype float32 --json out.json

The method is the paper's (appendix A): 5 rounds of 50 back-to-back calls,
the median round reported; the forward is timed with autograd on, so each
path saves what its backward needs; the backward is the forward+backward time
minus the forward time. The baseline is PyTorch's scaled_dot_product_attention
on the same rows with a block-diagonal causal mask, which is what keeps
packed documents apart without varlen support.

It needs a CUDA GPU with the kernels built and verified; on a CPU the ops
run the PyTorch reference, which this does not pretend to measure.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from . import abi, kernels, ops

__all__ = ["document_lengths", "run", "main"]


def document_lengths(context: int, rows: int, *, one_doc: bool, seed: int = 0) -> list[list[int]]:
    """Per row, the lengths of the documents packed into it (summing to
    ``context``): exponential with mean 400 tokens, at least 16, seeded."""
    if one_doc:
        return [[context] for _ in range(rows)]
    rng = random.Random(seed)
    out = []
    for _ in range(rows):
        left, row = context, []
        while left > 0:
            n = min(left, max(16, int(rng.expovariate(1 / 400.0))))
            row.append(n)
            left -= n
        out.append(row)
    return out


def _timed(fn: Callable[[], Any], rounds: int, calls: int) -> float:
    times = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(calls):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / calls)
    return statistics.median(times)


def run(*, context: int = 2048, rows: int = 16, heads: int = 8, dim: int = 64,
        dtype: torch.dtype = torch.float16, one_doc: bool = False, rounds: int = 5,
        calls: int = 50, seed: int = 0) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("hnx flash bench needs a CUDA GPU")
    dev = torch.device("cuda")
    fwd_name, bwd_name = abi.fwd_kernel(dim, dtype), abi.bwd_kernel(dim, dtype)
    if kernels.available(fwd_name, dev) is None or kernels.available(bwd_name, dev) is None:
        raise RuntimeError(f"{fwd_name} / {bwd_name} are not built and verified here: "
                           "run `hnx flash build`")
    lengths = document_lengths(context, rows, one_doc=one_doc, seed=seed)
    flat = [n for row in lengths for n in row]
    cu = torch.tensor([0, *torch.tensor(flat).cumsum(0).tolist()], dtype=torch.int32, device=dev)
    total = rows * context
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(total, heads, dim, device=dev, dtype=dtype, generator=g).requires_grad_()
    k = torch.randn(total, heads, dim, device=dev, dtype=dtype, generator=g).requires_grad_()
    v = torch.randn(total, heads, dim, device=dev, dtype=dtype, generator=g).requires_grad_()
    dout = torch.randn(total, heads, dim, device=dev, dtype=dtype, generator=g)

    mask = torch.zeros(rows, 1, context, context, dtype=torch.bool, device=dev)
    for r, row in enumerate(lengths):
        s = 0
        for n in row:
            mask[r, 0, s:s + n, s:s + n] = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
            s += n

    def as_rows(t: torch.Tensor) -> torch.Tensor:
        return t.view(rows, context, heads, dim).transpose(1, 2)

    def ours_fwd() -> torch.Tensor:
        return ops.attention(q, k, v, cu, backend="kernels")

    def stock_fwd() -> torch.Tensor:
        return F.scaled_dot_product_attention(as_rows(q), as_rows(k), as_rows(v), attn_mask=mask)

    def fwd_bwd(fn: Callable[[], torch.Tensor], shape_rows: bool) -> Callable[[], None]:
        def step() -> None:
            out = fn()
            out.backward(as_rows(dout) if shape_rows else dout)
            q.grad = k.grad = v.grad = None
        return step

    result: dict[str, Any] = {"gpu": torch.cuda.get_device_name(dev), "context": context,
                              "rows": rows, "heads": heads, "head_dim": dim,
                              "dtype": str(dtype).replace("torch.", ""),
                              "documents": len(flat), "one_doc": one_doc,
                              "method": f"median of {rounds} rounds of {calls} calls"}
    for name, fwd, rows_shape in (("ours", ours_fwd, False), ("sdpa", stock_fwd, True)):
        for fn in (fwd, fwd_bwd(fwd, rows_shape)):   # warm up both
            fn()
        torch.cuda.synchronize()
        f = _timed(fwd, rounds, calls)
        fb = _timed(fwd_bwd(fwd, rows_shape), rounds, calls)
        result[name] = {"forward_ms": round(f, 4), "backward_ms": round(fb - f, 4),
                        "forward_backward_ms": round(fb, 4)}
    with torch.no_grad():
        ours = ops.attention(q, k, v, cu, backend="kernels").float()
        stock = stock_fwd().transpose(1, 2).reshape(total, heads, dim).float()
    result["max_abs_difference"] = float((ours - stock).abs().max())
    result["speedup_forward"] = round(result["sdpa"]["forward_ms"] / result["ours"]["forward_ms"], 3)
    result["speedup_backward"] = round(result["sdpa"]["backward_ms"] / result["ours"]["backward_ms"], 3)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hnx flash bench")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64, choices=abi.HEAD_DIMS)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--one-doc", action="store_true", help="one document per row")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument("--json", metavar="OUT", default=None)
    args = parser.parse_args(argv)
    try:
        result = run(context=args.context, rows=args.rows, heads=args.heads, dim=args.head_dim,
                     dtype=getattr(torch, args.dtype), one_doc=args.one_doc, rounds=args.rounds,
                     calls=args.calls)
    except RuntimeError as exc:
        print(f"hnx flash bench: {exc}", file=sys.stderr)
        return 2
    print(f"{result['gpu']}: {result['rows']} x {result['context']} tokens, "
          f"{result['documents']} documents, d={result['head_dim']}, {result['dtype']}")
    for name in ("ours", "sdpa"):
        r = result[name]
        print(f"  {name:5s} forward {r['forward_ms']:8.3f} ms   backward {r['backward_ms']:8.3f} ms")
    print(f"  speedup: forward {result['speedup_forward']}x, backward {result['speedup_backward']}x;"
          f" largest difference {result['max_abs_difference']:.2e}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return 0
