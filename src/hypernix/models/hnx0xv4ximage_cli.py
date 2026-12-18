"""``hnx image4`` — hyperNix0xv4ximage: images into HyperNix0xV4 / V4.1 models.

::

    hnx image4 encoders                                  the three encoders and their repos
    hnx image4 get-encoder qwen4 -o ./qwen4-eye          download just the encoder (under 1 GB)
    hnx image4 get-encoder lfm3 -o ./lfm3-eye --from ./LFM3-VL-2B   extract from a model on disk
    hnx image4 fuse ./qwen4-eye ./my-v4.1 -o ./v41-eye   put it on a V4.x model, with a new adapter
    hnx image4 train ./v41-eye --data captions.jsonl --stage adapter --steps 2000
    hnx image4 caption ./v41-eye photo.jpg -p "What is in this picture?"
    hnx image4 info ./v41-eye

Encoders: qwen3.8 (Qwen/Qwen3.8-27B), qwen4 (Qwen/Qwen4-35B-A3B) and lfm3
(LiquidAI/LFM3-VL-2B). ``--repo`` takes another repo of the same family.
The text model is any ``hnx brew new -E v4 | v4-moe | v4.1 | v4.1-moe``
folder. Training ``--stage adapter`` leaves the encoder and the V4.x model
exactly as they were.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["cli_main"]


def _device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _info(path: Path) -> dict:
    from . import hnx0xv4ximage_encoders as enc

    if (path / enc.ENCODER_FILE).is_file():
        meta = enc.read_meta(path)
        return {"kind": "encoder", "encoder": meta["encoder"], "source_repo": meta["source_repo"],
                "revision": meta.get("revision"), "out_size": meta["out_size"], "tensors": meta.get("tensors")}
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return {"kind": "fused", **config}


def cli_main(argv: list[str] | None = None) -> int:
    from . import hnx0xv4ximage as v4x
    from . import hnx0xv4ximage_encoders as enc

    parser = argparse.ArgumentParser(prog="hnx image4", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("encoders", help="list the encoders and where they come from")

    p = sub.add_parser("get-encoder", help="download and extract an encoder")
    p.add_argument("name", choices=sorted(enc.ENCODERS))
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--repo", default=None, help="another Hugging Face repo of the same family")
    p.add_argument("--revision", default=None, help="a branch, tag or commit")
    p.add_argument("--from", dest="source", default=None, help="extract from a model folder on disk instead")

    p = sub.add_parser("fuse", help="put an encoder on a V4.x model")
    p.add_argument("encoder", help="an extracted encoder folder")
    p.add_argument("text", help="a HyperNix0xV4 or V4.1 folder")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--max-image-tokens", type=int, default=256)
    p.add_argument("--link", action="store_true", help="refer to the encoder and V4.x folders instead of copying")

    p = sub.add_parser("train", help="train one part, the rest frozen")
    p.add_argument("model")
    p.add_argument("--data", required=True, help="JSONL: {image, text} or {image, prompt, response}")
    p.add_argument("--stage", default="adapter", choices=list(v4x.STAGES))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=None, help="default 1e-3 for the adapter, else 2e-5")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("-o", "--output", default=None, help="default: overwrite MODEL")

    p = sub.add_parser("caption", help="answer a prompt about an image")
    p.add_argument("model")
    p.add_argument("image", nargs="+")
    p.add_argument("-p", "--prompt", default="Describe the image.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)

    p = sub.add_parser("info", help="what an encoder or fused folder holds")
    p.add_argument("path")

    for name, sp in sub.choices.items():
        if name not in ("encoders", "info", "get-encoder"):
            sp.add_argument("--device", default="auto")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "encoders":
            for row in enc.describe():
                print(f"{row['name']:<8} {row['repo']:<24} {row['about']}")
            return 0
        if args.cmd == "info":
            print(json.dumps(_info(Path(args.path)), indent=2))
            return 0
        if args.cmd == "get-encoder":
            def say(msg: str) -> None:
                print(f"[image4] {msg}", file=sys.stderr)

            if args.source:
                out = enc.extract(args.source, args.name, args.output, progress=say)
            else:
                out = enc.download(args.name, args.output, repo=args.repo, revision=args.revision, progress=say)
            print(out)
            return 0
        device = _device(args.device)
        if args.cmd == "fuse":
            model = v4x.fuse(args.encoder, args.text, device=device, max_image_tokens=args.max_image_tokens)
            model.save(args.output, text=not args.link, encoder=not args.link)
            print(f"[image4] {model.encoder.name} encoder on {model.text.arch}: adapter "
                  f"{model.encoder.out_size} -> {model.text.d_model}, saved to {args.output}")
            return 0
        if args.cmd == "train":
            model = v4x.load(args.model, device=device)
            report = v4x.train(model, args.data, stage=args.stage, steps=args.steps, lr=args.lr,
                               batch_size=args.batch_size, log_every=max(1, args.steps // 20))
            out = Path(args.output or args.model)
            model.save(out, text=args.stage in ("text", "all") or out != Path(args.model),
                       encoder=args.stage in ("encoder", "all") or out != Path(args.model))
            print(json.dumps(report.to_dict()))
            return 0
        if args.cmd == "caption":
            model = v4x.load(args.model, device=device)
            images = args.image if len(args.image) > 1 else args.image[0]
            print(model.generate(images, args.prompt, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature))
            return 0
    except (enc.EncoderError, FileNotFoundError) as exc:
        print(f"hnx image4: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(cli_main())
