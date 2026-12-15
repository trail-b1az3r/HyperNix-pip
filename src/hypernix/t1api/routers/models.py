from __future__ import annotations

import dataclasses
import json
import time

from fastapi import APIRouter, Depends, Request

from ..audit import AuditCategory, AuditOutcome
from ..auth import AuthContext
from ..deps import (
    get_audit_log,
    get_auth_context,
    get_client_ip,
    get_key_directory,
    get_registry,
    get_request_id,
    get_routing_engine,
    get_usage_meter,
    require_admin,
)
from ..registry import ModelRegistry
from ..schemas import (
    ModelAvailabilityResponse,
    ModelDetail,
    ModelDetailResponse,
    ModelLimitsUpdateRequest,
    ModelLimitsUpdateResponse,
    ModelListResponse,
    ModelSummary,
    ModelUsageResetRequest,
    ModelUsageResetResponse,
    ModelUsageResponse,
    RouteRequest,
    RouteResponse,
)
from ..usage import UsageMeter

router = APIRouter(prefix="/models", tags=["models"])


def _to_summary(entry) -> ModelSummary:
    return ModelSummary(
        model_id=entry.model_id,
        display_name=entry.display_name,
        version=entry.version,
        architecture=entry.architecture,
        status=entry.status.value,
        availability=entry.availability.value,
        minimum_plan=entry.minimum_plan,
        free_tier_available=entry.free_tier_available,
        routing_priority=entry.routing_priority,
        context_limit=entry.context_limit,
        input_token_limit=entry.input_token_limit,
        output_token_limit=entry.output_token_limit,
        tool_call_limit=entry.tool_call_limit,
    )


def _to_detail(entry) -> ModelDetail:
    return ModelDetail(
        **_to_summary(entry).model_dump(),
        total_parameters=entry.total_parameters,
        active_parameters=entry.active_parameters,
        supported_tasks=entry.supported_tasks,
        api_available=entry.api_available,
        local_available=entry.local_available,
        remote_available=entry.remote_available,
        pricing=entry.pricing.to_dict(),
        fallback_model=entry.fallback_model,
        license=entry.license,
        is_example_entry=entry.is_example_entry,
        notes=entry.notes,
    )


@router.get("", response_model=ModelListResponse)
def list_models(
    registry: ModelRegistry = Depends(get_registry),
    request_id: str = Depends(get_request_id),
) -> ModelListResponse:
    """Public, unauthenticated model listing — matches the spec's
    endpoint contract (no auth requirement listed for GET /models)."""
    entries = registry.list()
    return ModelListResponse(
        models=[_to_summary(e) for e in entries], count=len(entries), request_id=request_id
    )


@router.get("/{model_id}", response_model=ModelDetailResponse)
def get_model(
    model_id: str,
    registry: ModelRegistry = Depends(get_registry),
    request_id: str = Depends(get_request_id),
) -> ModelDetailResponse:
    entry = registry.require(model_id)
    return ModelDetailResponse(model=_to_detail(entry), request_id=request_id)


@router.get("/{model_id}/availability", response_model=ModelAvailabilityResponse)
def model_availability(
    model_id: str,
    registry: ModelRegistry = Depends(get_registry),
    request_id: str = Depends(get_request_id),
) -> ModelAvailabilityResponse:
    """Registry-level availability: is this model routable at all?

    Deliberately unauthenticated and therefore *not* caller-aware — it
    answers "does this server offer this model", not "may you use it
    right now". The caller-specific answer needs a key, and lives in
    ``GET /models/{id}/usage`` (quota) and ``POST /models/route``
    (plan + quota + cascade). Splitting them keeps this endpoint usable
    as a public capability listing without it becoming a way to probe
    another account's quota state.
    """
    entry = registry.require(model_id)
    available = entry.is_routable and entry.api_available
    reason = None if available else "Model is not currently routable (status/api_available)."
    return ModelAvailabilityResponse(
        model_id=model_id,
        available=available,
        reason=reason,
        minimum_plan=entry.minimum_plan,
        request_id=request_id,
    )


@router.get("/{model_id}/usage", response_model=ModelUsageResponse)
def model_usage(
    model_id: str,
    ctx: AuthContext = Depends(get_auth_context),
    meter: UsageMeter = Depends(get_usage_meter),
    request_id: str = Depends(get_request_id),
) -> ModelUsageResponse:
    snap = meter.snapshot_for_model(ctx.key_id, model_id)
    return ModelUsageResponse(**snap.to_dict(), request_id=request_id)


@router.post("/{model_id}/usage/reset", response_model=ModelUsageResetResponse)
def reset_model_usage(
    model_id: str,
    request: Request,
    body: ModelUsageResetRequest | None = None,
    ctx: AuthContext = Depends(get_auth_context),
    meter: UsageMeter = Depends(get_usage_meter),
    keys=Depends(get_key_directory),
    audit=Depends(get_audit_log),
    request_id: str = Depends(get_request_id),
) -> ModelUsageResetResponse:
    """Restart one key's quota window for one registered model.

    **Admin-only, including for the caller's own key.** A quota a key
    could reset for itself would not be a quota. With no ``key_id`` the
    calling admin key is reset; otherwise ``key_id`` may be the masked
    form ``GET /keys`` returns. Usage history is kept — only the window
    restarts — and the action is audited either way.
    """
    ref = body.key_id if body else None
    try:
        require_admin(ctx)
    except Exception:
        audit.record(
            "models.usage_reset",
            category=AuditCategory.ADMIN,
            outcome=AuditOutcome.DENIED,
            actor_key_id=ctx.key_id,
            actor_is_admin=ctx.is_admin,
            resource_type="model",
            resource_id=model_id,
            client_ip=get_client_ip(request),
            request_id=request_id,
        )
        raise
    target = keys.resolve_key_id(ref) if ref else ctx.key_id
    snap = meter.reset_quota(target, model_id, reset_by=ctx.key_id)
    audit.record(
        "models.usage_reset",
        category=AuditCategory.ADMIN,
        outcome=AuditOutcome.SUCCESS,
        actor_key_id=ctx.key_id,
        actor_is_admin=True,
        resource_type="model",
        resource_id=model_id,
        client_ip=get_client_ip(request),
        request_id=request_id,
        details={"target_key_id": target[:12], "self": target == ctx.key_id},
    )
    return ModelUsageResetResponse(
        model_id=model_id,
        key_id=target[:12] + ("…" if len(target) > 12 else ""),
        reset_at=time.time(),
        usage=ModelUsageResponse(**snap.to_dict(), request_id=request_id),
        request_id=request_id,
    )


@router.patch("/{model_id}/limits", response_model=ModelLimitsUpdateResponse)
def update_model_limits(
    model_id: str,
    body: ModelLimitsUpdateRequest,
    request: Request,
    ctx: AuthContext = Depends(get_auth_context),
    registry: ModelRegistry = Depends(get_registry),
    audit=Depends(get_audit_log),
    request_id: str = Depends(get_request_id),
) -> ModelLimitsUpdateResponse:
    """Change one model's token limits. Admin-only.

    Takes effect on the next request -- the usage endpoint and inference
    read the same registry entry -- and is written to the registry file
    the server follows, so it survives a restart and shows up where an
    operator would look for it.
    """
    require_admin(ctx)
    entry = registry.require(model_id)
    changes = {k: v for k, v in body.model_dump().items() if v is not None}
    updated = dataclasses.replace(entry, **changes) if changes else entry
    if changes:
        registry.register(updated)
    persisted = _persist_entry(registry, updated) if changes else None
    audit.record(
        "models.limits_update",
        category=AuditCategory.ADMIN,
        outcome=AuditOutcome.SUCCESS,
        actor_key_id=ctx.key_id,
        actor_is_admin=True,
        resource_type="model",
        resource_id=model_id,
        client_ip=get_client_ip(request),
        request_id=request_id,
        details=changes,
    )
    return ModelLimitsUpdateResponse(
        model=_to_summary(updated),
        persisted_to=str(persisted) if persisted else None,
        request_id=request_id,
    )


def _persist_entry(registry: ModelRegistry, entry):
    """Replace *entry* in the registry's file, keeping every other entry
    byte-for-byte. Returns the path written, or None without a file."""
    source = registry.source
    if source is None or not source.exists():
        return None
    try:
        items = json.loads(source.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    fresh = entry.to_dict()
    for i, item in enumerate(items):
        if isinstance(item, dict) and item.get("model_id") == entry.model_id:
            items[i] = {**item, **{k: fresh[k] for k in (
                "input_token_limit", "output_token_limit", "context_limit", "tool_call_limit",
            ) if k in fresh}}
            break
    else:
        items.append(fresh)
    tmp = source.with_name(source.name + ".tmp")
    try:
        tmp.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
        tmp.replace(source)
    except OSError:
        # A registry file read-only to the service (the security checklist
        # recommends it): the change applies until a restart, and the
        # response says it was not saved.
        tmp.unlink(missing_ok=True)
        return None
    return source


@router.post("/route", response_model=RouteResponse)
def route_model(
    body: RouteRequest,
    ctx: AuthContext = Depends(get_auth_context),
    engine=Depends(get_routing_engine),
    keys=Depends(get_key_directory),
    request_id: str = Depends(get_request_id),
) -> RouteResponse:
    """Not in the original endpoint list — added to give the routing/
    quota-cascade engine (``t1api.routing``) an HTTP surface, since the
    spec describes the engine's behavior in detail but doesn't enumerate
    an endpoint for it. See wiki/T1-API.md#routing.

    Automatic routing (no ``model_id``) walks the caller's plan cascade.
    Manual routing (``model_id`` set) enforces the exhausted-model rule
    exactly as the spec describes: ``MODEL_QUOTA_EXHAUSTED`` unless
    ``automatic_fallback=True``.

    **Beta 3 change, deliberately breaking Beta 2's shape:** the plan is
    no longer read from the request body. It is resolved from the key's
    server-side assignment (:meth:`t1api.keys.KeyDirectory.resolve_plan`),
    and a ``plan`` in the body is treated as an assertion — matching is
    fine, mismatching is refused. Beta 2 let a client name its own plan,
    which is the exact thing the design principle forbids: "the server
    determines... which models the user can access, which limits apply,
    which fallback models are allowed."

    A key narrowed to a model subset (``allowed_models`` on its
    assignment) is also checked here, so manual selection can't reach a
    model the assignment excludes even when the registry and quota would
    both allow it.
    """
    plan = keys.resolve_plan(ctx.key_id, requested_plan=body.plan)
    if body.model_id is None:
        decision = engine.route_automatic(
            key_id=ctx.key_id, plan=plan, input_tokens=body.input_tokens
        )
    else:
        keys.assert_model_allowed(ctx.key_id, body.model_id)
        decision = engine.route_manual(
            key_id=ctx.key_id,
            plan=plan,
            model_id=body.model_id,
            input_tokens=body.input_tokens,
            automatic_fallback=body.automatic_fallback,
        )
    # An automatic decision can still land on a model the key's
    # assignment excludes, since the cascade is plan-shaped and the
    # narrowing is key-shaped. Check the outcome too, rather than
    # assuming the two always agree.
    keys.assert_model_allowed(ctx.key_id, decision.model_id)
    return RouteResponse(**decision.to_dict(), resolved_plan=plan, request_id=request_id)


__all__ = ["router"]
