"""``hypernix-t1 built-in-runner`` — load, unload and inspect the served model.

Also spelled ``hypernix-t1 runner``, and reachable as
``python -m hypernix.t1api.runner_cli``.

"Built-in" is the distinction that matters to somebody at the keyboard:
this server can answer out of its own llama.cpp, rather than forwarding
to an LM Studio that a human started by hand. ``start`` is the verb for
turning that on, and unlike ``load`` it does not make you name a model
when the machine only has one — the commonest case by a distance is one
GGUF on disk and nothing serving it.

Why this talks HTTP to a server on the same machine
---------------------------------------------------
Loading the model here instead would start a *second* llama.cpp, which
takes the VRAM the server's own copy is using, and the failure lands on
the one that was working rather than on the one being started. The
runner is a process the server owns; this is a client to it, exactly as
HyperLink is.

That also means one answer to "what is loaded" for everybody: the
phone, this command, and the server all read the same registry, so they
cannot disagree about which model is answering.

The key
-------
Changing what a shared server runs is gated server-side, so a request
needs a credential. It is read, in order, from ``--key``, then
``T1_ADMIN_KEY``, then the admin key in the server's own ``.env`` —
which is the common case: somebody at the keyboard of the machine that
is running the thing. A server in trusted-network mode with partial
admin on may accept the request with no key at all, and that works here
too; no key is not an error until the server says it is.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from hypernix.security.safeurl import urlopen as safe_urlopen

__all__ = ["main", "cli_main"]

DEFAULT_URL = "http://127.0.0.1:8000"


class Unreachable(SystemExit):
    """Nothing answered at *url*. A SystemExit, so a caller that does not
    handle it still exits with the message rather than a traceback."""

    def __init__(self, url: str, reason: object) -> None:
        self.url = url
        self.reason = reason
        super().__init__(
            f"Could not reach the T1 API at {url}: {reason}\n"
            f"Is it running? `hypernix-t1 status` says."
        )

_EPILOG = """\
Examples:

  hypernix-t1 built-in-runner start            # choose from a list (↑↓, type to filter, Enter)
  hypernix-t1 built-in-runner start qwen3-8b --gpu-layers 24
  hypernix-t1 built-in-runner start q38        # part of a name is enough
  hypernix-t1 built-in-runner backend          # move what is serving to another backend
  hypernix-t1 built-in-runner backend vulkan
  hypernix-t1 built-in-runner status
  hypernix-t1 built-in-runner plan qwen3-8b
  hypernix-t1 built-in-runner auto             # what this server usually runs
  hypernix-t1 built-in-runner stream "Hello"   # the reply, token by token, with its timing
  hypernix-t1 built-in-runner stop

`start` with no model named, on a terminal, lists the models this server
can load -- the list refreshes while it is open -- and loads the one you
pick. Without a terminal (or with --no-pick) it starts the default model,
or the one model there is. A name that is not exact is matched against
the list: one match is loaded, several are offered to choose from.

`auto` loads the model loaded last (--most-used: loaded most often) that
is still here, on the backend used most, with that model's last settings.
With no history it starts the default model, as `start` does.

`stream` sends one prompt to the model that is serving and prints the
reply as it arrives, then the time to the first token and the rate. It
is the model alone: no chat history, no HyperLink system prompt, no
tools (`hypernix-t1 chat` is the conversation). Ctrl-C stops the reply,
and the server stops generating it.

`plan` says where a model's layers would go and changes nothing.
Loading evicts whatever people are currently talking to, so seeing the
consequence first is not a nicety.
"""


def _config_dir() -> Path:
    configured = os.environ.get("T1_CONFIG_DIR", "")
    return Path(configured) if configured else Path.home() / ".hypernix" / "t1api"


def _key_from_env_file() -> str:
    """The admin key out of the server's own ``.env``, or ``""``.

    Read rather than required: the caller is usually sitting at the
    machine running the server, and making them paste a key they already
    have on disk is the kind of friction that gets worked around with a
    shell alias that stores it somewhere worse.
    """
    path = _config_dir() / ".env"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() in ("T1_ADMIN_KEY", "T1_BOOTSTRAP_ADMIN_KEY"):
            return value.strip().strip('"').strip("'")
    return ""


def _resolve_key(explicit: str) -> str:
    return explicit or os.environ.get("T1_ADMIN_KEY", "") or _key_from_env_file()


def _base_url(explicit: str) -> str:
    """Where the server is: --url, T1_URL, T1_HOST/T1_PORT, the .env, 8000.

    It used to be --url, T1_URL, 8000, so a server started on 8001 by
    `hypernix-t1 start` was unreachable to `hypernix-t1 runner`.
    """
    from .localserver import configured_url

    return configured_url(explicit)[0]


def _request(
    method: str, url: str, key: str, payload: dict[str, Any] | None = None
) -> tuple[int, Any]:
    """``(status, parsed_body)``. Never raises for an HTTP error status.

    A 403 from this endpoint is *information* — it names what would be
    needed — so it is returned to be printed rather than turned into a
    traceback.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Accept", "application/json")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with safe_urlopen(request, timeout=900) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        body = error.read() or b"{}"
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, {"error": {"message": body.decode(errors="replace")}}
    except urllib.error.URLError as error:
        raise Unreachable(url, error.reason) from error


def _fail(status: int, body: Any) -> int:
    """Print a refusal the way the server phrased it."""
    error = (body or {}).get("error") if isinstance(body, dict) else None
    message = (error or {}).get("message") if isinstance(error, dict) else None
    print(f"Refused ({status}): {message or body}", file=sys.stderr)
    details = (error or {}).get("details") if isinstance(error, dict) else None
    if isinstance(details, dict):
        remedy = details.get("remedy")
        if remedy:
            print(f"\n{remedy}", file=sys.stderr)
        loadable = details.get("loadable")
        if loadable:
            print("\nModels this server can load:", file=sys.stderr)
            for name in loadable:
                print(f"  {name}", file=sys.stderr)
    return 1


def _describe_placement(placement: dict[str, Any]) -> str:
    total = int(placement.get("total_layers") or 0)
    gpu = int(placement.get("gpu_layers") or 0)
    if total <= 0:
        return str(placement.get("reason") or "")
    if placement.get("fully_offloaded"):
        where = f"all {total} layers on the GPU"
    elif gpu <= 0:
        where = f"all {total} layers on the CPU"
    else:
        where = f"{gpu} of {total} on the GPU, {total - gpu} on the CPU"
    reason = placement.get("reason") or ""
    return f"{where}\n  {reason}" if reason else where


def _print_status(body: dict[str, Any]) -> None:
    if not body.get("loaded"):
        print("Nothing loaded.")
        backends = body.get("backends") or []
        if backends:
            print(f"Backends available: {', '.join(backends)}")
        return
    model = body.get("model") or {}
    print(f"Loaded: {model.get('model_id', '?')}")
    if model.get("base_url"):
        print(f"Serving: {model['base_url']}")
    placement = model.get("placement") or {}
    if placement:
        print(f"Layers: {_describe_placement(placement)}")
    if model.get("context_length"):
        print(f"Context: {model['context_length']}")
    if model.get("uptime_seconds"):
        print(f"Up: {model['uptime_seconds']}s")


def _catalogue(url: str, key: str) -> tuple[dict[str, Any], tuple[int, Any] | None]:
    """The model catalogue, or the refusal that came back instead.

    Asked of the catalogue rather than of the models directory, because
    the catalogue is what the phone lists: a model somebody can see in
    HyperLink is a model ``start`` can name, and the two disagreeing
    about what exists is the bug this whole command is downstream of.
    """
    status, body = _request("GET", f"{url}/hyperlink/models", key)
    if status >= 400:
        return {}, (status, body)
    return body or {}, None


def _loadable(catalogue: dict[str, Any]) -> list[dict[str, Any]]:
    """Only models with a file on this machine.

    An LM Studio entry, or a registry row for something never
    downloaded, has no path — and the runner cannot open what is not
    there. They must not make the choice ambiguous either.
    """
    return [m for m in catalogue.get("models") or [] if m.get("path")]


def _why_nothing(catalogue: dict[str, Any]) -> str:
    """What to do about an empty list, from what the sources said.

    "No models" and "LM Studio is not running" produce the same empty
    list and want completely different things doing about them, which is
    why the catalogue reports its sources at all.
    """
    lines = ["No model on this server has a file on disk to load."]
    for source in catalogue.get("sources") or []:
        detail = source.get("detail") or ""
        state = f"{source.get('count', 0)}" if source.get("available") else "unavailable"
        lines.append(f"  {source.get('name', '?')}: {state}{' — ' + detail if detail else ''}")
    lines.append(
        "\nPut a .gguf under ~/.hypernix/models and run `hypernix-t1 index`, "
        "or download one from HyperLink."
    )
    return "\n".join(lines)


def _pick(url: str, key: str) -> tuple[str, int]:
    """``(model_id, exit_code)`` for a ``start`` that named no model.

    The default model when there is one (LFM2.5-2.6B unless
    ``T1_DEFAULT_MODEL`` says otherwise), fetched by the server the first
    time. With the default turned off (``T1_DEFAULT_MODEL=``): one model
    is not a guess, so it starts. More than one is, and guessing wrong
    costs the VRAM and the minutes of a load somebody then has to undo,
    so it lists them and stops.
    """
    from ..hyperlink import defaultmodel
    from ..hyperlink.brewed import DEFAULT_MODEL_ID, DEFAULT_MODEL_REPO, default_model_id

    default = default_model_id()
    if default:
        fetched = ""
        if defaultmodel.matches(default):
            fetched = (f", from {defaultmodel.DEFAULT_GGUF_REPO} (the server downloads "
                       f"{defaultmodel.DEFAULT_GGUF_FILE} the first time, about "
                       f"{defaultmodel.DEFAULT_GGUF_BYTES / 1e9:.1f} GB)")
        elif default == DEFAULT_MODEL_ID:
            fetched = (f", from {DEFAULT_MODEL_REPO} (the server downloads it the first "
                       f"time, about 195 MB)")
        print(f"Starting the default model, {default}{fetched}. Name a model to "
              f"start a different one; T1_DEFAULT_MODEL= turns the default off.",
              file=sys.stderr)
        return default, 0
    catalogue, refusal = _catalogue(url, key)
    if refusal is not None:
        return "", _fail(*refusal)
    models = _loadable(catalogue)
    if len(models) == 1:
        return str(models[0].get("model_id") or ""), 0
    if not models:
        print(_why_nothing(catalogue), file=sys.stderr)
        return "", 1
    print(
        f"{len(models)} models here, so name the one you mean:\n",
        file=sys.stderr,
    )
    for model in models[:40]:
        size = model.get("size_bytes") or 0
        gb = f"  {size / 1e9:.1f} GB" if size else ""
        print(f"  {model.get('model_id', '?')}{gb}", file=sys.stderr)
    return "", 1


def _load_payload(args: argparse.Namespace, model_id: str) -> dict[str, Any]:
    payload = {
        "model_id": model_id,
        "gpu_layers": args.gpu_layers,
        "backend": args.backend,
        "context_length": args.context_length,
        "total_layers": args.total_layers,
    }
    # CPU offloading, only when asked for: a request without it is the
    # request every server version understands.
    if getattr(args, "cpu_moe", 0):
        payload["cpu_moe"] = args.cpu_moe
    if getattr(args, "kv_on_cpu", False):
        payload["kv_on_cpu"] = True
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        # However it was invoked — the wrapper passes this — so the help
        # does not tell somebody who typed `built-in-runner` to type
        # something else.
        prog=os.environ.get("HNX_RUNNER_PROG") or "hypernix-t1 built-in-runner",
        description="Load, unload and inspect the model this server serves.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default="",
                        help="server base URL (default: T1_URL, else T1_HOST/T1_PORT from the "
                             f"environment or the server's .env, else {DEFAULT_URL})")
    parser.add_argument("--key", default="", help="admin key (default: T1_ADMIN_KEY, then the server's .env)")
    parser.add_argument("--json", action="store_true", help="print the raw response")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="what is loaded, and where its layers are")

    def _load_options(action: argparse.ArgumentParser) -> None:
        action.add_argument("--gpu-layers", type=int, default=None,
                            help="layers on the GPU (default: work it out)")
        action.add_argument("--total-layers", type=int, default=None,
                            help="the model's layer count, if you know it")
        action.add_argument("--context-length", type=int, default=None,
                            help="context window (default: the model's own)")
        action.add_argument("--backend", default="auto",
                            help="auto, cuda, vulkan, cpu, hnx-cuda, hnx-cpu, multilama, multilama-ik, …")
        # CPU offloading (0.72.8rc1). For a native HyperNix model, --gpu-layers
        # is the split: those blocks on the GPU, the rest in RAM.
        action.add_argument("--cpu-moe", type=int, nargs="?", const=-1, default=0, metavar="N",
                            help="keep a mixture-of-experts model's experts in RAM: all of "
                                 "them, or the first N layers' (llama.cpp --cpu-moe/--n-cpu-moe)")
        action.add_argument("--kv-on-cpu", action="store_true",
                            help="keep the KV cache in RAM (llama.cpp --no-kv-offload)")

    # `start` takes the model as an optional argument and `load` requires
    # it. Same request underneath; the difference is that `start` is what
    # you type when the machine has one model and nothing serving it,
    # which is the state every fresh install is in.
    start = sub.add_parser(
        "start", help="start serving — the default model (LFM2.5-2.6B) unless you name one"
    )
    start.add_argument("model_id", nargs="?", default="",
                       help="the model to serve (default: T1_DEFAULT_MODEL, else lfm2.5-2.6b)")
    start.add_argument("--restart", action="store_true",
                       help="load again even if that model is already serving")
    start.add_argument("--no-pick", action="store_true",
                       help="never show the list; start the default model instead")
    _load_options(start)

    backend = sub.add_parser(
        "backend", help="load what is serving again on another backend — choose from a list, or name one")
    backend.add_argument("name", nargs="?", default="",
                         help="auto, cuda, vulkan, cpu, hnx-cuda, hnx-cpu, multilama, … (the server lists them)")

    for name, help_text in (
        ("plan", "where a model's layers would go — changes nothing"),
        ("load", "load a model, replacing whatever is running"),
    ):
        action = sub.add_parser(name, help=help_text)
        action.add_argument("model_id", help="the model to act on")
        _load_options(action)

    auto = sub.add_parser(
        "auto", help="load what this server usually runs: the last model loaded, "
                     "on the backend used most, with its last settings")
    auto.add_argument("--most-used", action="store_true",
                      help="the model loaded most often, rather than the last one")
    auto.add_argument("--dry-run", action="store_true",
                      help="say what would be loaded, and load nothing")

    stream = sub.add_parser(
        "stream", help="send a prompt to the model that is serving and print the reply "
                       "as it arrives, with the time to the first token")
    stream.add_argument("prompt", nargs="*", help="the prompt (default: read standard input)")
    stream.add_argument("-s", "--system", default="", help="a system prompt (default: none)")
    stream.add_argument("-m", "--model", default="",
                        help="the model to ask (default: the one the runner is serving)")
    stream.add_argument("-n", "--max-tokens", type=int, default=None,
                        help="stop after this many tokens (default: the server's)")
    stream.add_argument("-t", "--temperature", type=float, default=None,
                        help="sampling temperature (default: the server's)")
    stream.add_argument("--top-p", type=float, default=None, help="nucleus sampling (default: the server's)")
    stream.add_argument("--stop", action="append", default=None, metavar="TEXT",
                        help="stop when the reply would contain TEXT; may be given more than once")
    stream.add_argument("--timeout", type=float, default=300.0, metavar="SECONDS",
                        help="give up when nothing arrives for this long (default: 300)")
    stream.add_argument("--events", action="store_true",
                        help="print each streamed chunk as one JSON line instead of the text")
    stream.add_argument("-q", "--quiet", action="store_true",
                        help="print only the reply, without the model and timing lines")

    sub.add_parser("unload", help="stop serving; unloading nothing is a success")
    sub.add_parser("stop", help="the same as unload")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    url = _base_url(args.url)
    key = _resolve_key(args.key)
    try:
        return _run(parser, args, url, key)
    except Unreachable as missing:
        # Somebody named the address, so do not go looking elsewhere.
        if args.url or os.environ.get("T1_URL"):
            raise
        from .localserver import configured_url, discover

        found = discover(exclude=url)
        if not found:
            _, source = configured_url()
            raise SystemExit(
                f"Could not reach the T1 API at {url} (from {source}): {missing.reason}\n"
                f"Nothing else on this machine answered as one either. Start it with "
                f"`hypernix-t1 start`, or point this at it with --url."
            ) from None
        print(
            f"Nothing answered at {url}; using the T1 API found at {found}.\n"
            f"Set T1_PORT in {_config_dir() / '.env'} to its port, or pass --url {found}.\n",
            file=sys.stderr,
        )
        return _run(parser, args, found, key)


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace, url: str, key: str) -> int:
    command = args.command or "status"

    if command == "start":
        return _start(url, key, args)

    if command == "auto":
        return _auto(url, key, args)

    if command == "backend":
        return _backend(url, key, args)

    if command == "stream":
        return _stream(url, key, args)

    if command == "status":
        status, body = _request("GET", f"{url}/runner/status", key)
    elif command in ("unload", "stop"):
        status, body = _request("POST", f"{url}/runner/unload", key, {})
    elif command in ("plan", "load"):
        status, body = _request(
            "POST", f"{url}/runner/{command}", key, _load_payload(args, args.model_id)
        )
    else:  # pragma: no cover - argparse rejects anything else
        parser.error(f"unknown command {command}")

    if status >= 400:
        return _fail(status, body)

    if args.json:
        print(json.dumps(body, indent=2))
        return 0

    if command == "plan":
        print(f"{body.get('model_id', args.model_id)}")
        print(f"  file: {body.get('path', '?')}")
        placement = body.get("placement") or {}
        if placement:
            print(f"  {_describe_placement(placement)}")
        print("\nNothing has changed — this was a plan.")
    elif command in ("unload", "stop"):
        print("Unloaded." if body.get("was_running") else "Nothing was running.")
    else:
        _print_status(body)
    return 0


def _auto(url: str, key: str, args: argparse.Namespace) -> int:
    """``auto`` -- the server picks, from what it has loaded before."""
    body_in = {"prefer": "most" if args.most_used else "last", "dry_run": args.dry_run}
    status, body = _request("POST", f"{url}/runner/auto", key, body_in)
    if status >= 400:
        return _fail(status, body)
    if args.json:
        print(json.dumps(body, indent=2))
        return 0
    choice = ((body or {}).get("model") or {}).get("auto") or {}
    if choice.get("why"):
        print(f"Auto: {choice['why']}.", file=sys.stderr)
    if args.dry_run:
        settings = ", ".join(f"{k}={choice[k]}" for k in
                             ("backend", "gpu_layers", "context_length", "total_layers")
                             if choice.get(k) not in (None, ""))
        print(f"Would load {choice.get('model_id', '?')}" + (f" ({settings})" if settings else ""))
        print("Nothing has changed -- this was a dry run.")
        return 0
    _print_status(body)
    return 0


def _start(url: str, key: str, args: argparse.Namespace) -> int:
    """``start`` — bring the built-in runner up, idempotently.

    Running it twice is a thing people do, usually because they are not
    sure the first one took. So a model that is already serving is
    reported and left alone rather than reloaded: a reload is a minute
    of downtime and an evicted conversation, which is a lot to charge
    for a command that was supposed to be a no-op.
    """
    wanted = args.model_id
    status, body = _request("GET", f"{url}/runner/status", key)
    if status >= 400:
        return _fail(status, body)

    running = ((body or {}).get("model") or {}).get("model_id") if body.get("loaded") else None
    if running and not args.restart and wanted in ("", running):
        if args.json:
            print(json.dumps(body, indent=2))
            return 0
        _print_status(body)
        print("\nAlready running — nothing to do.")
        return 0

    # `--restart` with nothing named means the one that is running.
    # Going to the catalogue here would restart a *different* model on a
    # machine with several, which is not what the word says.
    if not wanted and running and args.restart:
        wanted = running
    if not wanted and not getattr(args, "no_pick", False) and _can_ask():
        wanted = _choose_model(url, key, running=running or "")
        if wanted is None:
            return 1
    if not wanted and running:
        wanted = running
    if not wanted:
        wanted, code = _pick(url, key)
        if not wanted:
            return code

    if running and running != wanted:
        print(f"Replacing {running}.", file=sys.stderr)

    status, body = _request("POST", f"{url}/runner/load", key, _load_payload(args, wanted))
    if status == 404 and wanted:
        # Not an exact name. Match it against what can be loaded, as
        # `lms load` does, rather than making people type ids exactly.
        matched = _match_model(url, key, wanted, body, interactive=not getattr(args, "no_pick", False))
        if matched is None:
            return 1
        if running and running != matched:
            print(f"Replacing {running}.", file=sys.stderr)
        status, body = _request("POST", f"{url}/runner/load", key, _load_payload(args, matched))
    if status >= 400:
        return _fail(status, body)
    if args.json:
        print(json.dumps(body, indent=2))
        return 0
    _print_status(body)
    return 0


def _can_ask() -> bool:
    from .picker import interactive

    return interactive()


def _model_choices(url: str, key: str, running: str = "") -> list:
    from ..hyperlink.brewed import default_model_id
    from .picker import Choice

    catalogue, refusal = _catalogue(url, key)
    if refusal is not None:
        raise RuntimeError(f"the server refused the model list ({refusal[0]})")
    choices = []
    seen = set()
    for m in _loadable(catalogue):
        model_id = str(m.get("model_id") or "")
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        size = m.get("size_bytes") or 0
        detail = " · ".join(x for x in (f"{size / 1e9:.1f} GB" if size else "", str(m.get("source") or "")) if x)
        choices.append(Choice(model_id, detail=detail, current=model_id == running))
    default = default_model_id()
    if default and default not in seen:
        choices.append(Choice(default, detail="the default model · downloaded the first time"))
    return choices


def _choose_model(url: str, key: str, *, running: str = "", query: str = "") -> str | None:
    from .picker import choose

    try:
        picked = choose("Load which model", lambda: _model_choices(url, key, running), initial_query=query)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return None
    return picked.value if picked else None


def _match_model(url: str, key: str, wanted: str, refusal: Any, *, interactive: bool) -> str | None:
    """What a name that is not an exact id means: one match, a choice, or a
    clear "nothing like that"."""
    from .picker import fuzzy_score

    try:
        choices = _model_choices(url, key)
    except RuntimeError:
        _fail(404, refusal)
        return None
    scored = [(fuzzy_score(wanted, c.value), c.value) for c in choices]
    matches = [value for score, value in sorted((r for r in scored if r[0] is not None), reverse=True)]
    if len(matches) == 1:
        print(f"{wanted} → {matches[0]}", file=sys.stderr)
        return matches[0]
    if matches and interactive and _can_ask():
        return _choose_model(url, key, query=wanted)
    if not matches:
        print(f"No model on this server matches {wanted!r}.", file=sys.stderr)
        if choices:
            print("These can be loaded:\n  " + "\n  ".join(c.value for c in choices[:40]), file=sys.stderr)
        return None
    print(f"{len(matches)} models match {wanted!r}; name one:\n  " + "\n  ".join(matches[:40]), file=sys.stderr)
    return None


def _backend(url: str, key: str, args: argparse.Namespace) -> int:
    """``backend`` — the model that is serving, loaded again on another backend."""
    from .picker import Choice, choose

    status, body = _request("GET", f"{url}/runner/status", key)
    if status >= 400:
        return _fail(status, body)
    model = (body or {}).get("model") or {}
    running = model.get("model_id") if body.get("loaded") else None
    available = list((body or {}).get("backends") or ["auto", "cuda", "vulkan", "cpu", "hnx-cuda", "hnx-cpu"])
    current = str(model.get("backend") or "")
    wanted = args.name
    if not wanted:
        if not _can_ask():
            print(f"Name a backend: {', '.join(available)}" + (f" (now {current})" if current else ""), file=sys.stderr)
            return 1

        def fetch():
            _s, fresh = _request("GET", f"{url}/runner/status", key)
            names = list((fresh or {}).get("backends") or available)
            return [Choice(n, current=n == current) for n in names]

        picked = choose("Backend", fetch)
        if picked is None:
            return 1
        wanted = picked.value
    if wanted not in available:
        print(f"{wanted!r} is not a backend this server has: {', '.join(available)}", file=sys.stderr)
        return 1
    if not running:
        print(f"Nothing is serving, so there is nothing to move to {wanted}. "
              f"`start --backend {wanted}` loads a model on it.", file=sys.stderr)
        return 1
    if wanted == current:
        print(f"{running} is already on {current}.")
        return 0
    payload = {"model_id": running, "backend": wanted, "gpu_layers": None,
               "context_length": model.get("context_length") or None, "total_layers": None}
    print(f"Loading {running} again on {wanted}.", file=sys.stderr)
    status, body = _request("POST", f"{url}/runner/load", key, payload)
    if status >= 400:
        return _fail(status, body)
    if args.json:
        print(json.dumps(body, indent=2))
        return 0
    _print_status(body)
    return 0


class _StreamRefused(Exception):
    """The server answered the stream request with an HTTP error."""

    def __init__(self, status: int, body: Any) -> None:
        super().__init__(status)
        self.status = status
        self.body = body


def _open_stream(url: str, key: str, payload: dict[str, Any], timeout: float):
    """The open response of a ``text/event-stream`` POST.

    *timeout* bounds every read, not the whole reply: a model that keeps
    producing is never cut off, and one that goes quiet is reported.
    """
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "text/event-stream")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    try:
        return safe_urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        body = error.read() or b"{}"
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = {"error": {"message": body.decode(errors="replace")}}
        raise _StreamRefused(error.code, parsed) from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise TimeoutError(str(error.reason)) from error
        raise Unreachable(url, error.reason) from error


def _stream_events(response):
    """``(kind, value)`` for each server-sent event line, in order.

    ``("open", dict)`` for the server's opening comment (which model and
    backend answered), ``("chunk", dict)`` for each data frame, and
    ``("done", None)`` at ``[DONE]``. Anything else is skipped: a
    keep-alive comment is not part of the reply.
    """
    for raw in response:
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith(": hypernix inference open "):
            try:
                yield "open", json.loads(line[len(": hypernix inference open "):])
            except ValueError:
                pass
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            yield "done", None
            return
        try:
            frame = json.loads(data)
        except ValueError:
            continue
        if isinstance(frame, dict):
            yield "chunk", frame


def _stream_prompt(args: argparse.Namespace) -> str:
    prompt = " ".join(args.prompt).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    return prompt


def _stream(url: str, key: str, args: argparse.Namespace) -> int:
    """``stream`` — one prompt to the served model, the reply as it arrives.

    Through ``/inference/chat/stream``, the governed path: the same key
    checks, quota and metering as any other client, and the server stops
    the backend when this goes away, so Ctrl-C does not leave a reply
    generating for nobody.
    """
    prompt = _stream_prompt(args)
    if not prompt:
        print("Nothing to send. Give a prompt, or pipe one in.", file=sys.stderr)
        return 2

    model = args.model
    if not model:
        status, body = _request("GET", f"{url}/runner/status", key)
        if status >= 400:
            return _fail(status, body)
        if not (body or {}).get("loaded"):
            print("Nothing is loaded, so there is nothing to stream from. "
                  "`hypernix-t1 runner start` loads a model.", file=sys.stderr)
            return 1
        model = str(((body or {}).get("model") or {}).get("model_id") or "")
        if not model:
            print("The runner says a model is loaded but not which one; name it with --model.",
                  file=sys.stderr)
            return 1

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {"model": model, "messages": messages}
    for field, value in (("max_tokens", args.max_tokens), ("temperature", args.temperature),
                         ("top_p", args.top_p), ("stop", args.stop)):
        if value is not None:
            payload[field] = value

    events = bool(args.events or args.json)
    started = time.monotonic()
    first: float | None = None
    pieces = 0
    usage_tokens: int | None = None
    finish = ""
    answered_by = model
    wrote = False
    trailing_newline = True
    response = None
    try:
        response = _open_stream(f"{url}/inference/chat/stream", key, payload, args.timeout)
        for kind, value in _stream_events(response):
            if kind == "open":
                answered_by = str(value.get("model") or model)
                if not args.quiet and not events:
                    backend = value.get("backend_name") or ""
                    where = f" on {backend}" if backend else ""
                    note = " (substituted)" if value.get("substituted") else ""
                    print(f"→ {answered_by}{where}{note}", file=sys.stderr)
                continue
            if kind == "done":
                break
            if events:
                print(json.dumps(value), flush=True)
            error = value.get("error")
            if error:
                message = error.get("message") if isinstance(error, dict) else error
                if wrote and not trailing_newline:
                    sys.stdout.write("\n")
                print(f"The stream failed: {message}", file=sys.stderr)
                return 1
            usage = value.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                usage_tokens = int(usage["completion_tokens"])
            for choice in value.get("choices") or []:
                choice = choice or {}
                text = (choice.get("delta") or {}).get("content") or ""
                if text:
                    if first is None:
                        first = time.monotonic()
                    pieces += 1
                    if not events:
                        sys.stdout.write(text)
                        sys.stdout.flush()
                        wrote = True
                        trailing_newline = text.endswith("\n")
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
    except _StreamRefused as refused:
        return _fail(refused.status, refused.body)
    except TimeoutError:
        if wrote and not trailing_newline:
            sys.stdout.write("\n")
        waited = "the first token" if first is None else "the next token"
        print(f"Nothing arrived from {answered_by} for {args.timeout:g}s while waiting for "
              f"{waited}. The runner may be stuck; `hypernix-t1 logs` shows what it is doing, "
              f"and --timeout waits longer.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if wrote and not trailing_newline:
            sys.stdout.write("\n")
        print("Stopped.", file=sys.stderr)
        return 130
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:  # noqa: BLE001 -- closing is best effort
                pass

    ended = time.monotonic()
    if wrote and not trailing_newline:
        sys.stdout.write("\n")
        sys.stdout.flush()
    if not args.quiet and not events:
        print(_stream_summary(answered_by, started, first, ended, pieces, usage_tokens, finish),
              file=sys.stderr)
    return 0


def _stream_summary(model: str, started: float, first: float | None, ended: float,
                    pieces: int, usage_tokens: int | None, finish: str) -> str:
    """``— model · first token 0.42s · 128 tokens in 3.10s (41.3 tok/s)``.

    The count is the server's own when it sent one; otherwise it is the
    number of pieces that arrived, which llama.cpp sends one token at a
    time, so it is marked as approximate.
    """
    parts = [f"— {model}"]
    if first is None:
        parts.append("no tokens")
    else:
        parts.append(f"first token {first - started:.2f}s")
        count = usage_tokens if usage_tokens is not None else pieces
        approx = "" if usage_tokens is not None else "~"
        span = ended - first
        rate = f" ({(count - 1) / span:.1f} tok/s)" if span > 0 and count > 1 else ""
        parts.append(f"{approx}{count} tokens in {ended - started:.2f}s{rate}")
    if finish and finish != "stop":
        parts.append(finish)
    return " · ".join(parts)


def cli_main(argv: list[str] | None = None) -> int:
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
