"""``/runner/*`` — loading, unloading and switching the served model.

Before this, "switch model" meant walking over to the PC and using LM
Studio. The server could hold forty GGUFs in ``~/.hypernix/models`` and
serve none of them, and nothing in HyperLink could change that.

These endpoints own a llama.cpp process instead — see
:mod:`hypernix.hyperlink.managed` — so load, unload and switch are
operations rather than instructions.

Who may
-------
Changing what a shared server is running affects everybody using it, so
it is gated harder than reading is. Three ways in, and the operator
decides how far the third goes:

* an **admin** key,
* **partial admin** — a key with write, or a trusted-network caller on a
  server whose operator turned that on, and
* ``--switch-perm``: an explicit grant an operator hands to somebody
  paired over ``waiter`` or Tailscale, for exactly this. Off unless
  ``T1_RUNNER_SWITCH_PERM`` names an access level, which is the "access
  6+ if servers enable it" the request asked for.

Planning is separate from doing
-------------------------------
``POST /runner/plan`` says where a model's layers would go and changes
nothing. Loading a model evicts the one people are currently talking to,
so being able to see the consequence first is not a nicety.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from fastapi import APIRouter, Depends, Request

from ...hyperlink.catalogue import collect
from ...hyperlink.managed import BACKENDS, ManagedError, plan_placement
from ...hyperlink.offload import Offload
from ..config import T1APIConfig
from ..deps import (
    HyperLinkPrincipal,
    get_config,
    get_hyperlink_principal,
    get_registry,
    get_request_id,
    get_runner,
)
from ..errors import T1APIError, T1ErrorCode
from ..schemas import (
    RunnerAutoRequest,
    RunnerLoadRequest,
    RunnerPlanResponse,
    RunnerStatusResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/runner", tags=["runner"])


def _access_level(principal: HyperLinkPrincipal) -> int:
    """The caller's numeric access level, or 0.

    Carried in the key's tags rather than invented here — the level is
    the operator's grant, and a router that computed its own would be a
    second opinion about somebody's authority.
    """
    ctx = principal.auth_context
    tags = getattr(getattr(ctx, "key_meta", None), "tags", None) or {}
    try:
        return int(tags.get("access_level") or tags.get("access") or 0)
    except (TypeError, ValueError):
        return 0


def require_switch(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
) -> HyperLinkPrincipal:
    """Admin, partial admin, or an explicit switch grant.

    The refusal names every route in, because a 403 that does not say how
    to stop being a 403 sends somebody to the wrong place — usually to
    widening a key's scopes, which is not what this checks.
    """
    if principal.is_admin:
        return principal
    if "write" in principal.scopes or "admin" in principal.scopes:
        return principal

    required = int(getattr(config, "runner_switch_perm_level", 0) or 0)
    if required and _access_level(principal) >= required:
        return principal

    raise T1APIError(
        T1ErrorCode.AUTH_INSUFFICIENT_SCOPE,
        "Changing the loaded model affects everybody using this server.",
        details={
            "needs": "an admin key, partial administrative access, or a switch grant",
            "switch_perm_enabled": bool(required),
            "switch_perm_level": required,
            "your_access_level": _access_level(principal),
            "remedy": (
                "Use an admin key; or enable T1_TRUSTED_NETWORK_PARTIAL_ADMIN "
                "for trusted origins; or set T1_RUNNER_SWITCH_PERM to the "
                "access level you want to allow, and grant it to the key "
                "paired with waiter or over Tailscale."
            ),
        },
        http_status=403,
    )


def _resolve(model_id: str, config: T1APIConfig, registry) -> tuple[str, dict]:
    """``(path, facts)`` for *model_id*, or a 404 naming what does exist.

    Resolved through the catalogue rather than by joining the id onto the
    models directory: the catalogue is what the app listed, so a model
    the user can see is a model they can load, and a path built by string
    concatenation is a path traversal waiting to be found.
    """
    from ..modelsync import serving_dir

    catalogue = collect(registry=registry, bridge=None, local_dir=serving_dir(config))
    for model in catalogue.models:
        if model.model_id == model_id:
            if not model.path:
                raise T1APIError(
                    T1ErrorCode.VALIDATION_ERROR,
                    f"{model_id} is known to this server but has no file on "
                    f"disk — it came from {model.source}. Only a local GGUF or "
                    f"HyperNix model folder can be loaded by the runner.",
                )
            if not Path(model.path).exists():
                # A symlink whose target has gone. The catalogue lists it
                # so the app can say why; loading it would fail later
                # with a far less useful error.
                raise T1APIError(
                    T1ErrorCode.VALIDATION_ERROR,
                    f"{model_id} cannot be loaded: {model.detail or 'its file is missing'}.",
                    details={"model_id": model_id, "path": model.path},
                )
            return model.path, model.to_dict()
    from ...hyperlink import defaultmodel
    from ...hyperlink.brewed import BrewedError, describe, download, matches_default

    if defaultmodel.matches(model_id):
        # The default GGUF, fetched the first time it is asked for.
        try:
            path = defaultmodel.download(models_dir=config.hf_download_dir or None)
        except defaultmodel.DefaultModelError as exc:
            raise T1APIError(
                T1ErrorCode.VALIDATION_ERROR, str(exc), details={"model_id": model_id},
            ) from exc
        return str(path), defaultmodel.describe(path)
    from ...hyperlink.latest import find as find_release

    release = find_release(model_id)
    if matches_default(model_id) or release is not None:
        # A HyperNix release (HyperNix.3-mini, HyperNix.3.1-mini, or
        # "latest") is fetched the first time it is asked for, into the
        # same folder the catalogue reads.
        try:
            if matches_default(model_id):
                folder = download(models_dir=config.hf_download_dir or None)
            else:
                from ...hyperlink.catalogue import DEFAULT_LOCAL_DIR

                base = Path(config.hf_download_dir) if config.hf_download_dir else DEFAULT_LOCAL_DIR
                folder = download(release.repo, base / release.folder)
        except BrewedError as exc:
            raise T1APIError(
                T1ErrorCode.VALIDATION_ERROR, str(exc), details={"model_id": model_id},
            ) from exc
        return str(folder), describe(folder)
    known = [m.model_id for m in catalogue.models if m.path][:20]
    raise T1APIError(
        T1ErrorCode.NOT_FOUND,
        f"No model {model_id!r} on this server.",
        details={"loadable": known},
        http_status=404,
    )


@router.get("/status", response_model=RunnerStatusResponse)
def runner_status(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerStatusResponse:
    """What is loaded, where its layers are, and how long it has been up.

    Readable by any HyperLink caller: knowing which model is answering is
    not an administrative secret, and a client that cannot tell is a
    client that shows the wrong model name.
    """
    current = runner.current
    return RunnerStatusResponse(
        loaded=current is not None,
        model=current.to_dict() if current else {},
        base_url=runner.base_url,
        backends=list(BACKENDS),
        strife_builds=_strife_builds(),
        request_id=request_id,
    )


def _strife_builds() -> list[dict]:
    """The user's registered Strife builds, plus the built-in one.

    A registry that cannot be trusted or read is reported as such rather
    than failing the status call.
    """
    from ...strife import builds
    from ...strife.errors import StrifeError

    out = [{"name": builds.BUILTIN, "version": "", "default": False, "selftest_ok": True}]
    try:
        found = builds.list_builds()
        chosen = builds.default_build()
    except StrifeError as exc:
        return [*out, {"name": "", "error": str(exc), "code": exc.code}]
    out[0]["default"] = chosen is None
    return out + [{**b.public(), "default": chosen is not None and b.name == chosen.name}
                  for b in found]


@router.post("/plan", response_model=RunnerPlanResponse)
def runner_plan(
    payload: RunnerLoadRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry=Depends(get_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerPlanResponse:
    """Where this model's layers would go. Changes nothing.

    Loading evicts whatever people are currently talking to, so seeing
    the consequence first is not a nicety.
    """
    path, facts = _resolve(payload.model_id, config, registry)
    target = Path(path)
    size = (sum(f.stat().st_size for f in target.iterdir() if f.is_file())
            if target.is_dir() else target.stat().st_size)
    try:
        placement = plan_placement(
            file_bytes=size,
            total_layers=payload.total_layers or 0,
            gpu_layers=payload.gpu_layers,
            backend=payload.backend,
            context_length=payload.context_length or 0,
        )
    except ManagedError as exc:
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, str(exc)) from exc
    return RunnerPlanResponse(
        model_id=payload.model_id,
        path=path,
        placement=placement.to_dict(),
        model=facts,
        request_id=request_id,
    )


@router.post("/load", response_model=RunnerStatusResponse)
def runner_load(
    payload: RunnerLoadRequest,
    principal: HyperLinkPrincipal = Depends(require_switch),
    runner=Depends(get_runner),
    registry=Depends(get_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerStatusResponse:
    """Load a model, replacing whatever was running.

    Switching *is* loading — there is no separate verb, because two
    llama.cpp servers on one machine each try to take the VRAM the other
    has and the failure lands on the one that was working.
    """
    if payload.strife_build and payload.backend != "strife":
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR,
                         "strife_build applies to backend \"strife\" only.",
                         details={"backend": payload.backend})
    path, facts = _resolve(payload.model_id, config, registry)
    try:
        current = runner.load(
            path,
            model_id=payload.model_id,
            gpu_layers=payload.gpu_layers,
            backend=payload.backend,
            context_length=payload.context_length or 0,
            total_layers=payload.total_layers or 0,
            mmproj=payload.mmproj,
            offload=Offload(cpu_moe=payload.cpu_moe, kv_on_cpu=payload.kv_on_cpu),
            # Only when asked: runners other than the managed one need not know it.
            **({"strife_build": payload.strife_build} if payload.strife_build else {}),
        )
    except ManagedError as exc:
        # 400 rather than 500: "there is no built llama.cpp" and "this
        # model does not fit" are both things the operator can act on,
        # and reporting them as a server fault hides the remedy.
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR, str(exc),
            details={"model_id": payload.model_id},
        ) from exc

    logger.info(
        "runner: %s loaded %s (%s)",
        principal.label, payload.model_id, current.placement.reason,
    )
    _ensure_registered(registry, payload.model_id, current, facts)
    _remember(payload.model_id, payload.backend, current, gpu_layers=payload.gpu_layers,
              context_length=payload.context_length, total_layers=payload.total_layers,
              cpu_moe=payload.cpu_moe, kv_on_cpu=payload.kv_on_cpu)
    return RunnerStatusResponse(
        loaded=True, model=current.to_dict(), base_url=runner.base_url,
        backends=list(BACKENDS), strife_builds=_strife_builds(), request_id=request_id,
    )


#: The daily token allowance a model the runner registers starts with. The
#: entry is written to the registry file, where an operator can change it.
RUNNER_DAILY_INPUT_TOKENS = 1_000_000
RUNNER_DAILY_OUTPUT_TOKENS = 250_000


def _ensure_registered(registry, model_id: str, current, facts: dict) -> None:
    """Register what the runner now serves, when the registry has no entry.

    /inference/chat and /inference/relay only answer for registered
    models, and loading one -- a downloaded HyperNix.3.1-mini, say -- did
    not register it, so the runner served a model nothing could ask
    (MODEL_NOT_SUPPORTED). The entry is local, free and sized from the
    loaded model's own context. An existing entry is left alone: a price,
    a plan or a fallback in it is an operator's decision.
    """
    if registry is None or registry.get(model_id) is not None:
        return
    from ..registry import ModelAvailabilityFlag, ModelEntry, ModelPricing, ModelStatus

    context = int(getattr(current, "context_length", 0) or facts.get("context_limit") or 4096)
    try:
        entry = ModelEntry(
            model_id=model_id,
            display_name=str(facts.get("name") or model_id),
            version="1.0",
            total_parameters=float(facts.get("parameters_b") or 0.0),
            active_parameters=None,
            architecture=str(facts.get("architecture") or "unknown"),
            supported_tasks=["chat", "completion"],
            availability=ModelAvailabilityFlag("public"),
            minimum_plan="free",
            free_tier_available=True,
            api_available=True,
            local_available=True,
            remote_available=False,
            context_limit=context,
            # A daily allowance, not a per-request size: one context's
            # worth exhausted a local model after a chat or two.
            input_token_limit=max(RUNNER_DAILY_INPUT_TOKENS, context * 64),
            output_token_limit=max(RUNNER_DAILY_OUTPUT_TOKENS, context * 16),
            tool_call_limit=8,
            pricing=ModelPricing(),
            routing_priority=10,
            fallback_model=None,
            license="unspecified",
            status=ModelStatus.AVAILABLE,
            notes="registered by the runner when it loaded this model",
        )
        registry.register(entry)
    except (ValueError, TypeError) as exc:
        logger.warning("runner: could not register %s: %s", model_id, exc)
        return
    _write_to_registry_file(registry, entry)


def _write_to_registry_file(registry, entry) -> None:
    """Put the runner's entry in the registry file the server follows.

    An entry that lived only in memory could not be edited: an operator
    looking for the model's quota in their registry file did not find
    it, and adding it by hand was the only way to change a limit. Written
    to the file, it is theirs to tune, and the registry re-reads the
    edit. An existing entry in the file is never touched.
    """
    source = getattr(registry, "source", None)
    if source is None or not Path(source).exists():
        return
    from ..modelindex import IndexError_, write_registry

    try:
        write_registry([entry], source)
    except (IndexError_, OSError) as exc:
        logger.warning("runner: could not add %s to %s: %s", entry.model_id, source, exc)


def _remember(model_id: str, backend: str, current, **settings) -> None:
    """Add a successful load to the history `runner auto` reads."""
    from ...hyperlink.runner_history import LoadRecord, record

    try:
        record(LoadRecord(model_id=model_id, backend=backend or "auto",
                          resolved_backend=getattr(current.placement, "backend", ""),
                          **settings))
    except OSError:
        # A history that cannot be written loses `auto` a data point; it
        # must not turn a load that worked into a reported failure.
        logger.warning("runner: could not record the load of %s", model_id, exc_info=True)


@router.post("/auto", response_model=RunnerStatusResponse)
def runner_auto(
    payload: RunnerAutoRequest | None = None,
    principal: HyperLinkPrincipal = Depends(require_switch),
    runner=Depends(get_runner),
    registry=Depends(get_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerStatusResponse:
    """Load what this server usually runs, the way it was last run.

    The last model loaded (``{"prefer": "most"}``: the one loaded most
    often), on the backend used most often, with that model's last
    settings -- see :mod:`hypernix.hyperlink.runner_history`. With no
    history, the default model, as ``runner start`` does. ``{"dry_run":
    true}`` says what it would load and loads nothing.
    """
    from ...hyperlink.brewed import default_model_id
    from ...hyperlink.runner_history import AutoChoice, choose, read

    payload = payload or RunnerAutoRequest()
    prefer = payload.prefer
    if prefer not in ("last", "most"):
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, "prefer is 'last' or 'most'")

    from ..modelsync import serving_dir

    catalogue = collect(registry=registry, bridge=None, local_dir=serving_dir(config))
    loadable = {m.model_id for m in catalogue.models if m.path and m.runnable}
    choice = choose(read(), loadable=loadable, prefer=prefer)
    if choice is None:
        default = default_model_id()
        if not default:
            raise T1APIError(
                T1ErrorCode.NOT_FOUND,
                "Nothing has been loaded on this server yet (or nothing it loaded is "
                "still here), and the default model is turned off. Load one by name: "
                "hnx-t1 runner start <model>.",
                details={"loadable": sorted(loadable)[:20]},
                http_status=404,
            )
        choice = AutoChoice(model_id=default, backend="auto", gpu_layers=None,
                            context_length=None, total_layers=None,
                            why=f"{default}: no load history yet, so the default model")
    if payload.dry_run:
        return RunnerStatusResponse(
            loaded=False, model={"auto": choice.to_dict()}, base_url=runner.base_url,
            backends=list(BACKENDS), request_id=request_id,
        )
    status = runner_load(RunnerLoadRequest(**choice.payload()), principal, runner,
                         registry, config, request_id)
    status.model = {**status.model, "auto": choice.to_dict()}
    return status


@router.post("/unload", response_model=RunnerStatusResponse)
def runner_unload(
    principal: HyperLinkPrincipal = Depends(require_switch),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerStatusResponse:
    """Stop serving. Unloading nothing is a success, not an error."""
    stopped = runner.unload()
    logger.info("runner: %s unloaded (was running: %s)", principal.label, stopped)
    return RunnerStatusResponse(
        loaded=False, model={}, base_url=runner.base_url,
        backends=list(BACKENDS), was_running=stopped, request_id=request_id,
    )


@router.get("/hyperchat")
def runner_hyperchat(
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict:
    """Whether prompts run side by side or wait in line, and how deep.

    Readable by any HyperLink caller for the same reason the status is:
    a client that cannot tell shows a spinner that does not move, when
    what it could be showing is "third in line". The queue depth is the
    single most useful number on a shared server and there is nothing
    secret about it.
    """
    from ...hyperlink.hyperchat import plan_cores

    if config.hyperchat_multi:
        budget = plan_cores(wanted=config.hyperchat_instances)
    else:
        # Not `plan_cores(wanted=1)`: that would report a one-instance
        # *pool*, and "off" needs to say so, because an operator who set
        # the flag and sees `instances: 1` should be able to tell
        # "disabled" from "this machine only has the cores for one".
        budget = replace(
            plan_cores(wanted=1), instances=1,
            note="multiple instances are off (T1_HYPERCHAT_MULTI). Prompts "
                 "are answered one at a time, in the order they arrive.",
        )

    chat = getattr(request.app.state, "t1_hyperchat", None)
    return {
        "enabled": config.hyperchat_multi,
        "max_queued": config.hyperchat_max_queued,
        "cores": budget.to_dict(),
        "live": chat.stats() if chat is not None else None,
        "request_id": request_id,
    }


# ---------------------------------------------------------------------------
# Moving LM Studio's model onto the runner (0.72.6.post1)
# ---------------------------------------------------------------------------


def _may_adopt(principal: HyperLinkPrincipal, request: Request) -> tuple[bool, str]:
    """Admins, and anyone on this machine or its tailnet.

    Narrower than loading a model: this also reaches into LM Studio,
    another application on the machine, and ejects what it is serving.
    A key with write scope from the internet is not enough; being the
    admin, or being on the owner's own tailnet (or at the keyboard), is.
    """
    from ...system.nettrust import Trust
    from ..deps import get_origin

    if principal.is_admin:
        return True, "admin"
    origin = get_origin(request)
    if origin.trust in (Trust.TAILNET, Trust.LOOPBACK):
        return True, origin.trust.value
    return False, (
        "Only an admin, or a device on this server's tailnet, can move a model "
        f"out of LM Studio. This request came from a {origin.trust.value} address."
    )


def _lmstudio(config: T1APIConfig):
    from ...bridge.lmstudio import LMStudioBridge

    if not config.lmstudio_enabled:
        return None
    return LMStudioBridge(config.lmstudio_url or None, api_key=config.lmstudio_api_key,
                          timeout=config.lmstudio_timeout_seconds)


def _lmstudio_loaded(bridge) -> list[str]:
    if bridge is None:
        return []
    try:
        return [m.model_id for m in bridge.loaded_models()]
    except Exception:  # noqa: BLE001 - LM Studio off is an answer, not an error
        return []


@router.get("/adopt")
def runner_adopt_preview(
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict:
    """Whether "Move to the HyperNix runner" applies here, and to what.

    The app asks this to decide whether to show the button: it is shown
    when this caller may use it and LM Studio has a model loaded.
    """
    allowed, why = _may_adopt(principal, request)
    loaded = _lmstudio_loaded(_lmstudio(config)) if allowed else []
    current = runner.current
    return {
        "allowed": allowed,
        "why": why,
        "available": allowed and bool(loaded),
        "lmstudio_loaded": loaded,
        "runner_model": current.model_id if current else "",
        "request_id": request_id,
    }


@router.post("/adopt", response_model=RunnerStatusResponse)
def runner_adopt(
    request: Request,
    payload: dict | None = None,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> RunnerStatusResponse:
    """Unload LM Studio's model and load the same file on the runner.

    ``{"model_id": ...}`` picks one when LM Studio has several loaded;
    ``backend``, ``gpu_layers`` and ``context_length`` are as for
    ``/runner/load``. If the runner cannot load it, it is put back in LM
    Studio, and the refusal says whether that worked.
    """
    from ...hyperlink.handover import (
        HandoverError,
        find_lmstudio_file,
        load_in_lmstudio,
        unload_from_lmstudio,
    )

    allowed, why = _may_adopt(principal, request)
    if not allowed:
        raise T1APIError(T1ErrorCode.AUTH_INSUFFICIENT_SCOPE, why, http_status=403)
    body = payload or {}
    bridge = _lmstudio(config)
    if bridge is None:
        raise T1APIError(T1ErrorCode.NOT_SUPPORTED,
                         "The LM Studio bridge is off on this server, so there is nothing to move.",
                         http_status=409)
    loaded = _lmstudio_loaded(bridge)
    wanted = str(body.get("model_id") or "")
    if wanted and wanted not in loaded:
        raise T1APIError(T1ErrorCode.NOT_FOUND, f"LM Studio does not have {wanted!r} loaded.",
                         details={"lmstudio_loaded": loaded}, http_status=404)
    if not wanted:
        if len(loaded) != 1:
            raise T1APIError(
                T1ErrorCode.VALIDATION_ERROR,
                "LM Studio has no model loaded." if not loaded else
                f"LM Studio has {len(loaded)} models loaded; say which to move.",
                details={"lmstudio_loaded": loaded}, http_status=409,
            )
        wanted = loaded[0]

    try:
        found = find_lmstudio_file(wanted)
        how = unload_from_lmstudio(bridge, wanted)
    except HandoverError as exc:
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, str(exc),
                         details={"step": exc.step, "remedy": exc.remedy}) from exc
    try:
        current = runner.load(
            found.path, model_id=wanted,
            gpu_layers=body.get("gpu_layers"),
            backend=str(body.get("backend") or "auto"),
            context_length=int(body.get("context_length") or 0),
        )
    except ManagedError as exc:
        restored = load_in_lmstudio(bridge, wanted)
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            f"The runner could not load {wanted}: {exc}",
            details={"step": "load", "restored_in_lmstudio": restored,
                     "remedy": "It is back in LM Studio." if restored else
                               "Load it in LM Studio again; putting it back failed."},
        ) from exc

    logger.info("runner: %s moved %s from LM Studio (%s, file via %s)",
                principal.label, wanted, how, found.found_by)
    _remember(wanted, str(body.get("backend") or "auto"), current,
              gpu_layers=body.get("gpu_layers"),
              context_length=int(body.get("context_length") or 0) or None)
    return RunnerStatusResponse(
        loaded=True, model=current.to_dict(), base_url=runner.base_url,
        backends=list(BACKENDS), request_id=request_id,
    )
