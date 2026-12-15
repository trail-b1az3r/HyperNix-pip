"""``/maintenance/*`` and ``/util/*`` (T1 v1.2.26.12.0.1).

* ``GET /maintenance/ping`` -- any HyperLink caller. Up, and this
  credential works, with the server's clock and any pending timer.
* ``GET|POST|DELETE /maintenance/reboot-timer`` and
  ``/maintenance/update-timer`` -- read by any caller, so every phone can
  show "restarting in 2 minutes"; scheduling and cancelling need an admin
  credential and ``?confirm=true``. "Reboot" restarts the T1 server
  process, never the machine (see :mod:`hypernix.t1api.maintenance`).
* ``GET /util/get-connections`` -- operators (admin, or partial admin):
  who is connected, by address and by paired device.
* ``GET /util/debug/log`` -- admin only: the server log can name files,
  models and addresses.

All of them follow ``T1_HYPERLINK_ENABLED``: they exist for the app.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Query, Request

from ..config import T1APIConfig
from ..deps import (
    HyperLinkPrincipal,
    get_config,
    get_hyperlink_principal,
    get_request_id,
    require_confirmation,
    require_hyperlink_operator,
)
from ..errors import T1APIError, T1ErrorCode
from ..maintenance import (
    ConnectionTracker,
    MaintenanceError,
    MaintenanceScheduler,
    log_ring,
    update_refusal,
)
from ..schemas import (
    ConnectionsResponse,
    DebugLogResponse,
    MaintenancePingResponse,
    MaintenanceTimer,
    MaintenanceTimerRequest,
    MaintenanceTimerResponse,
)
from ..version import T1_VERSION

router = APIRouter(tags=["maintenance"])

_ACTIONS = {
    "reboot": (
        "Restarts the HyperNix T1 server process on the same port. The "
        "computer itself is not rebooted. Chats in progress are cut off."
    ),
    "update": (
        "Runs pip install --upgrade hypernix in this server's Python, then "
        "restarts the server process if that succeeded."
    ),
}


def _require_enabled(config: T1APIConfig) -> None:
    if not config.hyperlink_enabled:
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            "HyperLink is disabled on this server (T1_HYPERLINK_ENABLED=0).",
            http_status=501,
        )


def _require_admin(principal: HyperLinkPrincipal) -> HyperLinkPrincipal:
    """Restarting or updating the server is the operator's call.

    A paired device token is accepted only if it was paired with admin
    rights; an ordinary key or a keyless trusted-network caller is not.
    """
    if principal.is_admin:
        return principal
    raise T1APIError(
        T1ErrorCode.AUTH_ADMIN_REQUIRED,
        "Scheduling a restart or an update needs an admin credential.",
        details={"remedy": "Sign in to HyperLink with an admin key."},
        http_status=403,
    )


def get_scheduler(request: Request) -> MaintenanceScheduler:
    return request.app.state.t1_maintenance


def get_tracker(request: Request) -> ConnectionTracker:
    return request.app.state.t1_connections


def _timer_response(
    kind: str, scheduler: MaintenanceScheduler, request_id: str
) -> MaintenanceTimerResponse:
    action = scheduler.get(kind)
    refusal = update_refusal() if kind == "update" else ""
    return MaintenanceTimerResponse(
        kind=kind,
        timer=MaintenanceTimer(**action.to_dict()) if action else None,
        action=_ACTIONS[kind],
        available=not refusal,
        unavailable_reason=refusal,
        last_result=scheduler.last_result.get(kind, ""),
        request_id=request_id,
    )


def _package_version() -> str:
    import hypernix

    return str(getattr(hypernix, "__version__", "unknown"))


def _uptime() -> float:
    from .health import _STARTED_AT

    return max(0.0, time.time() - _STARTED_AT)


@router.get("/maintenance/ping", response_model=MaintenancePingResponse)
def maintenance_ping(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    scheduler: MaintenanceScheduler = Depends(get_scheduler),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> MaintenancePingResponse:
    _require_enabled(config)
    now = time.time()
    return MaintenancePingResponse(
        server_time=now,
        t1_version=T1_VERSION.short,
        version=_package_version(),
        uptime_seconds=round(_uptime(), 1),
        pending=[MaintenanceTimer(**a.to_dict(now)) for a in scheduler.pending()],
        request_id=request_id,
    )


def _register_timer_routes(kind: str) -> None:
    path = f"/maintenance/{kind}-timer"

    @router.get(path, response_model=MaintenanceTimerResponse, name=f"get_{kind}_timer")
    def read_timer(
        principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
        scheduler: MaintenanceScheduler = Depends(get_scheduler),
        config: T1APIConfig = Depends(get_config),
        request_id: str = Depends(get_request_id),
    ) -> MaintenanceTimerResponse:
        _require_enabled(config)
        return _timer_response(kind, scheduler, request_id)

    @router.post(path, response_model=MaintenanceTimerResponse, name=f"set_{kind}_timer")
    def set_timer(
        body: MaintenanceTimerRequest,
        request: Request,
        principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
        scheduler: MaintenanceScheduler = Depends(get_scheduler),
        config: T1APIConfig = Depends(get_config),
        request_id: str = Depends(get_request_id),
    ) -> MaintenanceTimerResponse:
        _require_enabled(config)
        _require_admin(principal)
        require_confirmation(request, action=f"Scheduling a server {kind}")
        try:
            scheduler.schedule(
                kind, body.delay_seconds, by=principal.label, reason=body.reason
            )
        except MaintenanceError as exc:
            raise T1APIError(T1ErrorCode.CONFLICT, str(exc), http_status=409) from exc
        return _timer_response(kind, scheduler, request_id)

    @router.delete(path, response_model=MaintenanceTimerResponse, name=f"cancel_{kind}_timer")
    def cancel_timer(
        request: Request,
        principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
        scheduler: MaintenanceScheduler = Depends(get_scheduler),
        config: T1APIConfig = Depends(get_config),
        request_id: str = Depends(get_request_id),
    ) -> MaintenanceTimerResponse:
        _require_enabled(config)
        _require_admin(principal)
        require_confirmation(request, action=f"Cancelling a server {kind}")
        if scheduler.cancel(kind, by=principal.label) is None:
            raise T1APIError(
                T1ErrorCode.NOT_FOUND, f"No {kind} is scheduled.", http_status=404
            )
        return _timer_response(kind, scheduler, request_id)


for _kind in ("reboot", "update"):
    _register_timer_routes(_kind)


@router.get("/util/get-connections", response_model=ConnectionsResponse)
def get_connections(
    request: Request,
    principal: HyperLinkPrincipal = Depends(require_hyperlink_operator),
    tracker: ConnectionTracker = Depends(get_tracker),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> ConnectionsResponse:
    _require_enabled(config)
    clients = tracker.snapshot()
    state = request.app.state
    devices = []
    registry = getattr(state, "t1_device_registry", None)
    if registry is not None:
        for record in registry.list_devices():
            devices.append({
                "device_id": record.device_id,
                "name": record.name,
                "platform": record.platform,
                "app_version": record.app_version,
                "last_seen": record.last_seen,
                "last_address": record.last_address,
            })
        devices.sort(key=lambda d: d["last_seen"] or 0, reverse=True)
    generations = []
    registry_g = getattr(state, "t1_generations", None)
    if registry_g is not None:
        generations = [g.to_dict() for g in registry_g.all_active()]
    return ConnectionsResponse(
        clients=clients,
        devices=devices,
        generations=generations,
        in_flight=sum(c["in_flight"] for c in clients),
        window_seconds=tracker.window_seconds,
        request_id=request_id,
    )


@router.get("/util/debug/log", response_model=DebugLogResponse)
def debug_log(
    limit: int = Query(default=100, ge=1, le=500),
    level: str | None = Query(default=None, max_length=10),
    after: int = Query(default=0, ge=0),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DebugLogResponse:
    _require_enabled(config)
    _require_admin(principal)
    ring = log_ring()
    try:
        entries = ring.entries(limit=limit, level=level, after=after)
    except ValueError as exc:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            "level must be one of debug, info, warning, error, critical.",
            http_status=422,
        ) from exc
    every = ring.entries(limit=1)
    return DebugLogResponse(
        entries=[e.to_dict() for e in entries],
        capacity=ring.capacity,
        last_seq=every[-1].seq if every else 0,
        request_id=request_id,
    )
