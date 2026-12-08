"""hnx-wrap — HyperNix0xV3-family models through Transformers and lm-eval.

    hnx-wrap export ray0rf1re/hyperNix.4-nano ./nano-hf [--push owner/name] [--private]
    hnx-wrap generate ray0rf1re/hyperNix.4-nano "The tide pool" [--max-new-tokens 40] [--loops 3]
    hnx-wrap lm-eval ray0rf1re/hyperNix.4-nano --tasks arc_easy,hellaswag [--limit 100] [--batch-size 8]

SOURCE is a folder, a brewed model's name or a Hub repo (downloaded once).
``lm-eval`` here is ``benchie lm-eval --engine hf``: lm-eval's own
Transformers model, saved as Benchie runs.
"""
from __future__ import annotations

import argparse
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hnx-wrap", description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export", help="write a Transformers folder (and optionally upload it)")
    p.add_argument("source")
    p.add_argument("out_dir")
    p.add_argument("--push", metavar="REPO", help="upload to this Hub repo (needs HF_TOKEN)")
    p.add_argument("--private", action="store_true", help="make a new --push repo private")
    p = sub.add_parser("generate", help="continue a prompt with Transformers' generate()")
    p.add_argument("source")
    p.add_argument("prompt")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.0, help="0 decodes greedily")
    p.add_argument("--loops", type=int, default=None, help="core passes (V3-2 and V3-3)")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p = sub.add_parser("lm-eval", help="lm-eval tasks through Transformers (benchie lm-eval --engine hf)")
    p.add_argument("source")
    p.add_argument("--tasks", required=True)
    p.add_argument("--limit", type=float, default=None)
    p.add_argument("--num-fewshot", type=int, default=None)
    p.add_argument("--batch-size", default="1")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "export":
            from .hf import export

            out = export(args.source, args.out_dir, push_to=args.push, private=args.private)
            print(f"✓ {out}  (AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True))"
                  + (f"\n✓ uploaded to https://huggingface.co/{args.push}" if args.push else ""))
            return 0
        if args.cmd == "generate":
            from .hf import from_pretrained

            model, tokenizer = from_pretrained(args.source, device=args.device, dtype=args.dtype)
            enc = tokenizer(args.prompt, return_tensors="pt").to(model.device)
            sample = args.temperature > 0
            extra = {"temperature": args.temperature} if sample else {}
            if args.loops:
                extra["loops"] = args.loops
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=sample, **extra)
            print(tokenizer.decode(out[0], skip_special_tokens=True))
            return 0
        from ..benchie.cli import main as benchie

        forwarded = ["lm-eval", args.source, "--tasks", args.tasks, "--engine", "hf", "--batch-size",
                     str(args.batch_size), "--dtype", args.dtype]
        for flag, value in (("--limit", args.limit), ("--num-fewshot", args.num_fewshot), ("--device", args.device)):
            if value is not None:
                forwarded += [flag, str(value)]
        return benchie(forwarded)
    except (ValueError, OSError) as exc:
        print(f"hnx-wrap: {exc}", file=sys.stderr)
        return 2


def cli_main() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli_main()
