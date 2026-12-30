"""``/hyperlink`` — the surface the iOS app talks to.

New in **T1 v1.0.26.8.0.1**. Six groups of endpoints, one per thing the
app has to do:

======================  ==============================================
``/hyperlink/endpoints``  which addresses this PC answers on
``/hyperlink/pair``       mint / redeem / revoke pairing codes
``/hyperlink/devices``    list, rename and unpair phones
``/hyperlink/sessions``   conversations, and the chat turn itself
``/hyperlink/files``      images, documents and code
``/hyperlink/models``     resolve a Hugging Face link into a download
======================  ==============================================

Exactly one endpoint here is unauthenticated: ``POST
/hyperlink/pair/redeem``. It has to be — the phone has no credential yet,
that is what it is asking for — and the pairing code is the credential
for that one call: single-use, ten-minute life, five attempts, minted
only by an admin on the PC. Everything else requires either a device
token or a T1 key (see ``deps.get_hyperlink_principal``).

Ownership runs through ``principal.owner``, which for a device is the
key that paired it. So sessions and files are shared between an
operator's desktop client and their phone, and are invisible to another
operator's — the property that makes "carry on from the phone" work
without making "read the other user's chats" work too.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import weakref
from pathlib import Path
from queue import Queue
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from ...bridge.lmstudio import LMStudioBridge, LMStudioError
from ...hyperlink.catalogue import collect
from ...hyperlink.default_prompt import default_prompt_for
from ...hyperlink.discovery import advertise
from ...hyperlink.files import AttachmentStore
from ...hyperlink.generation import GenerationRegistry
from ...hyperlink.hfmerge import HFResolveError
from ...hyperlink.hfmerge import resolve as hf_resolve
from ...hyperlink.identity import fingerprint as server_fingerprint
from ...hyperlink.memory import MemoryStore
from ...hyperlink.notify import EventKind, NotificationStore
from ...hyperlink.pairing import DeviceRegistry, pairing_payload
from ...hyperlink.search import SearchIndex
from ...hyperlink.sessions import ChatMessage, ChatSessionStore
from ...hyperlink.sync import SyncStore
from ...hyperlink.toolloop import stream_tool_loop
from ..audit import AuditCategory, AuditOutcome
from ..config import T1APIConfig
from ..deps import (
    HyperLinkPrincipal,
    get_attachment_store,
    get_audit_log,
    get_client_ip,
    get_config,
    get_device_registry,
    get_generation_registry,
    get_hyperlink_principal,
    get_job_queue,
    get_memory_store,
    get_notification_store,
    get_origin,
    get_preference_store,
    get_registry,
    get_request_id,
    get_runner,
    get_search_index,
    get_session_store,
    get_sync_store,
    get_trust_policy,
    get_usage_meter,
    require_hyperlink_admin,
    require_hyperlink_operator,
)
from ..errors import T1APIError, T1ErrorCode
from ..registry import ModelRegistry
from ..schemas import (
    AttachmentListResponse,
    AttachmentResponse,
    AttachmentSummary,
    BackendsResponse,
    ChatRingResponse,
    DatasetPick,
    DeviceListResponse,
    DeviceResponse,
    DeviceSummary,
    DocumentCreateRequest,
    DocumentResponse,
    DownloadedModelsResponse,
    GenerationListResponse,
    GenerationStopResponse,
    GenericOkResponse,
    HardwareResponse,
    HFDownloadRequest,
    HFDownloadResponse,
    HFFile,
    HFResolveRequest,
    HFResolveResponse,
    HyperLinkChatRequest,
    HyperLinkChatResponse,
    HyperLinkEndpoint,
    HyperLinkEndpointsResponse,
    HyperLinkPeer,
    HyperLinkPeersResponse,
    HyperLinkPingRequest,
    HyperLinkPingResponse,
    LoadedModelsResponse,
    MessageEditRequest,
    MessageEditResponse,
    MessageListResponse,
    MessageSummary,
    ModelCatalogueResponse,
    ModelLinkRequest,
    ModelLinkResponse,
    PairingCodeResponse,
    PairingCreateRequest,
    PairingRedeemRequest,
    PairingRedeemResponse,
    PreferencesRequest,
    PreferencesResponse,
    PushEventsRequest,
    PushRegisterRequest,
    PushRegistrationListResponse,
    PushRegistrationResponse,
    PushRegistrationSummary,
    SearchHit,
    SearchResponse,
    SessionCreateRequest,
    SessionListResponse,
    SessionResponse,
    SessionSummary,
    SessionUpdateRequest,
    SyncChange,
    SyncClaimRequest,
    SyncClaimResponse,
    SyncPageResponse,
    UpgradeResponse,
    UptimeResponse,
)
from ..version import T1_VERSION

logger = logging.getLogger(__name__)

#: The largest integer SQLite holds; a larger one is a 422, not an overflow.
_MAX_ROW = 2**63 - 1

router = APIRouter(prefix="/hyperlink", tags=["hyperlink"])


def _require_enabled(config: T1APIConfig) -> None:
    if not config.hyperlink_enabled:
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            "HyperLink is disabled on this server (T1_HYPERLINK_ENABLED=0).",
            http_status=501,
        )


def _advertised_port(config: T1APIConfig, request: Request | None) -> int:
    """The port to hand a phone, which is not the one in the config.

    uvicorn owns the bind address; nothing passes it to the app. So the
    config's port was a default — 8000 — and a server started on any
    other port advertised endpoints pointing at 8000. The phone dutifully
    connected there and timed out, and the server log stayed empty
    because nothing ever arrived.

    The request knows. Whatever address a client just successfully
    reached this server on is, by construction, an address that works, so
    that is what gets advertised. An explicit T1_HYPERLINK_PORT still
    wins: a deployment behind a proxy that forwards to a different port
    is telling us something the request cannot.
    """
    if config.hyperlink_port_is_explicit:
        return config.hyperlink_advertised_port
    if request is not None:
        port = request.url.port
        if port:
            return int(port)
        # No port in the Host header means the scheme's default.
        return 443 if request.url.scheme == "https" else 80
    return config.hyperlink_advertised_port


def _endpoints(config: T1APIConfig, request: Request | None = None) -> dict[str, Any]:
    return advertise(
        port=_advertised_port(config, request),
        configured=config.hyperlink_public_url,
        t1_version=T1_VERSION.short,
    )


# ---------------------------------------------------------------------------
# Endpoints advertisement
# ---------------------------------------------------------------------------


@router.get("/endpoints", response_model=HyperLinkEndpointsResponse)
def list_endpoints(
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> HyperLinkEndpointsResponse:
    """Every address this machine can be reached on, best first.

    Authenticated, despite looking innocuous: the answer is a list of a
    machine's internal addresses and whether it is on a tailnet, which
    is reconnaissance if handed to anyone who asks.
    """
    _require_enabled(config)
    payload = _endpoints(config, request)
    policy = get_trust_policy(request)
    origin = get_origin(request)
    return HyperLinkEndpointsResponse(
        server_name=payload["server_name"],
        t1_version=payload["t1_version"],
        endpoints=[HyperLinkEndpoint(**e) for e in payload["endpoints"]],
        tailscale=payload["tailscale"],
        reachable_off_lan=payload["reachable_off_lan"],
        # The identity a client pins. Returned here rather than from an
        # open endpoint because this call is already authenticated, and
        # publishing a stable machine identifier to anyone who can reach
        # the port is reconnaissance for no gain.
        server_fingerprint=server_fingerprint(),
        trusted_network=policy.enabled,
        keyless_available_here=policy.enabled and policy.allows_keyless(origin),
        origin_trust=origin.trust.value,
        request_id=request_id,
    )


@router.get("/peers", response_model=HyperLinkPeersResponse)
def list_peers(
    request: Request,
    include_offline: bool = Query(False, description="Also list peers that are down."),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> HyperLinkPeersResponse:
    """Other HyperNix machines on this tailnet, as *candidates*.

    Someone with a desktop and a laptop should not have to go and look
    up the laptop's tailnet name to add it to their phone. This machine
    is on the same tailnet and already knows.

    Admin-only, and worth being explicit about why: the answer is a map
    of somebody's private network. A device token is a phone's
    credential for *this* server; it is not authority to enumerate every
    other machine its owner runs.

    Every result is ``verified: false``. Nothing here authenticates
    anything — the probe is a GET to ``/health`` and the only use made of
    the reply is to display two strings from it. A client that acts on
    one of these still authenticates against it, and compares the
    fingerprint that comes back with the one it pinned. The peer's
    advertised name is for a human choosing from a list, never for the
    decision to trust.
    """
    _require_enabled(config)
    require_hyperlink_admin(principal)

    from ...hyperlink import peers as _peers

    found = _peers.discover(
        port=_advertised_port(config, request),
        include_offline=include_offline,
    )
    if not found:
        from ...hyperlink.discovery import tailscale_diagnosis

        return HyperLinkPeersResponse(
            tailscale=False,
            detail=tailscale_diagnosis() or "no other machines on this tailnet.",
            request_id=request_id,
        )
    return HyperLinkPeersResponse(
        peers=[HyperLinkPeer(**p.to_dict()) for p in found],
        count=len(found),
        reachable=sum(1 for p in found if p.reachable),
        tailscale=True,
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


@router.post("/pair", response_model=PairingCodeResponse)
def create_pairing_code(
    payload: PairingCreateRequest,
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    audit=Depends(get_audit_log),
) -> PairingCodeResponse:
    """Mint a code for a phone to redeem. Admin only, on the PC."""
    _require_enabled(config)
    require_hyperlink_admin(principal)
    ttl = payload.ttl_seconds or config.hyperlink_pairing_ttl_seconds
    code = registry.create_code(
        created_by=principal.owner,
        scopes=payload.scopes,
        label=payload.label,
        ttl_seconds=ttl,
    )
    endpoints = _endpoints(config, request)
    audit.record(
        "hyperlink.pair.create",
        category=AuditCategory.ADMIN,
        actor_key_id=principal.owner,
        actor_is_admin=True,
        outcome=AuditOutcome.SUCCESS,
        client_ip=get_client_ip(request),
        request_id=request_id,
        details={"label": payload.label, "ttl_seconds": ttl},
    )
    return PairingCodeResponse(
        code=code.code,
        expires_at=code.expires_at,
        seconds_remaining=code.seconds_remaining,
        scopes=list(code.scopes),
        label=code.label,
        qr_payload=pairing_payload(
            code,
            endpoints=[e["url"] for e in endpoints["endpoints"]],
            server_name=endpoints["server_name"],
            t1_version=T1_VERSION.short,
        ),
        endpoints=[HyperLinkEndpoint(**e) for e in endpoints["endpoints"]],
        request_id=request_id,
    )


@router.post("/pair/redeem", response_model=PairingRedeemResponse)
def redeem_pairing_code(
    payload: PairingRedeemRequest,
    request: Request,
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    audit=Depends(get_audit_log),
) -> PairingRedeemResponse:
    """Exchange a pairing code for this device's permanent token.

    The only unauthenticated endpoint in HyperLink. Every failure is
    recorded in the audit log with the client address, because a run of
    failures against this endpoint is exactly what an attempt to guess a
    code looks like.
    """
    _require_enabled(config)
    client_ip = get_client_ip(request)
    if not payload.device_name.strip():
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, "device_name is required")
    try:
        record, token = registry.redeem(
            payload.code,
            device_name=payload.device_name,
            platform=payload.platform,
            app_version=payload.app_version,
            address=client_ip,
        )
    except T1APIError as exc:
        # Count a wrong code against the code that was tried, when it is
        # one that exists. An expired or already-used code is a user
        # mistake, not a guess, and consuming an attempt for it would
        # let a legitimate retry exhaust the budget.
        if exc.code is T1ErrorCode.NOT_FOUND:
            registry.note_failed_attempt(payload.code)
        audit.record(
            "hyperlink.pair.redeem",
            category=AuditCategory.SECURITY,
            actor_key_id=f"device:{payload.device_name}",
            outcome=AuditOutcome.DENIED,
            client_ip=client_ip,
            request_id=request_id,
            details={"reason": str(exc)},
        )
        raise

    endpoints = _endpoints(config, request)
    audit.record(
        "hyperlink.pair.redeem",
        category=AuditCategory.ADMIN,
        actor_key_id=record.paired_by,
        outcome=AuditOutcome.SUCCESS,
        resource_type="hyperlink_device",
        resource_id=record.device_id,
        client_ip=client_ip,
        request_id=request_id,
        details={"device_id": record.device_id, "device_name": record.name},
    )
    return PairingRedeemResponse(
        device_id=record.device_id,
        device_token=token,
        name=record.name,
        scopes=list(record.scopes),
        server_name=endpoints["server_name"],
        t1_version=T1_VERSION.short,
        request_id=request_id,
    )


@router.delete("/pair/{code}", response_model=GenericOkResponse)
def revoke_pairing_code(
    code: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenericOkResponse:
    """Cancel a code that has not been redeemed yet."""
    _require_enabled(config)
    require_hyperlink_admin(principal)
    removed = registry.revoke_code(code)
    return GenericOkResponse(
        ok=removed,
        detail="Pairing code cancelled" if removed else "No such unredeemed pairing code",
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


@router.get("/devices", response_model=DeviceListResponse)
def list_devices(
    include_revoked: bool = Query(default=False),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DeviceListResponse:
    _require_enabled(config)
    require_hyperlink_admin(principal)
    devices = registry.list_devices(include_revoked=include_revoked)
    return DeviceListResponse(
        devices=[DeviceSummary(**d.to_dict()) for d in devices],
        count=len(devices),
        request_id=request_id,
    )


@router.get("/devices/me", response_model=DeviceResponse)
def whoami(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DeviceResponse:
    """What the caller's own device token resolves to.

    The app calls this on launch to decide between "signed in" and "show
    the pairing screen", so it must be cheap and must fail with a clear
    401 rather than an empty success when the token has been revoked.
    """
    _require_enabled(config)
    if not principal.is_device:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            "This endpoint describes a paired device; you authenticated with a T1 key. "
            "Use GET /auth/whoami instead.",
        )
    return DeviceResponse(
        device=DeviceSummary(**registry.get_device(principal.device_id).to_dict()),
        request_id=request_id,
    )


@router.patch("/devices/{device_id}", response_model=DeviceResponse)
def rename_device(
    device_id: str,
    payload: dict[str, Any],
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DeviceResponse:
    """Rename a device. A device may rename itself; only an admin may
    rename another one — otherwise a phone could relabel itself as
    somebody else's before doing something regrettable."""
    _require_enabled(config)
    if not (principal.is_admin or principal.device_id == device_id):
        require_hyperlink_admin(principal)
    name = str(payload.get("name") or "")
    record = registry.rename_device(device_id, name)
    return DeviceResponse(device=DeviceSummary(**record.to_dict()), request_id=request_id)


@router.delete("/devices/{device_id}", response_model=DeviceResponse)
def revoke_device(
    device_id: str,
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: DeviceRegistry = Depends(get_device_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    audit=Depends(get_audit_log),
) -> DeviceResponse:
    """Unpair a device.

    A device may unpair *itself* — that is the app's "sign out", and
    requiring an admin for it would leave a wiped phone's token valid
    until somebody noticed. Unpairing anything else is an admin action.
    """
    _require_enabled(config)
    if not (principal.is_admin or principal.device_id == device_id):
        require_hyperlink_admin(principal)
    record = registry.revoke_device(device_id)
    audit.record(
        "hyperlink.device.revoke",
        category=AuditCategory.ADMIN,
        actor_key_id=principal.label,
        actor_is_admin=principal.is_admin,
        outcome=AuditOutcome.SUCCESS,
        resource_type="hyperlink_device",
        resource_id=device_id,
        client_ip=get_client_ip(request),
        request_id=request_id,
        details={"device_id": device_id, "device_name": record.name},
    )
    return DeviceResponse(device=DeviceSummary(**record.to_dict()), request_id=request_id)


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@router.get("/sessions", response_model=SessionListResponse)
def list_sessions(
    include_archived: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=_MAX_ROW),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SessionListResponse:
    _require_enabled(config)
    sessions = store.list_sessions(
        owner=principal.owner, include_archived=include_archived, limit=limit, offset=offset
    )
    return SessionListResponse(
        sessions=[SessionSummary(**s.to_dict()) for s in sessions],
        count=len(sessions),
        request_id=request_id,
    )


@router.post("/sessions", response_model=SessionResponse)
def create_session(
    payload: SessionCreateRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SessionResponse:
    _require_enabled(config)
    session = store.create(
        owner=principal.owner,
        title=payload.title,
        model_id=payload.model_id,
        backend=payload.backend,
        system_prompt=payload.system_prompt,
        device_id=principal.device_id,
    )
    return SessionResponse(
        session=SessionSummary(**store.get(session.session_id).to_dict()), request_id=request_id
    )


@router.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(
    session_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SessionResponse:
    _require_enabled(config)
    session = store.get(session_id, owner=principal.owner)
    return SessionResponse(session=SessionSummary(**session.to_dict()), request_id=request_id)


@router.patch("/sessions/{session_id}", response_model=SessionResponse)
def update_session(
    session_id: str,
    payload: SessionUpdateRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SessionResponse:
    _require_enabled(config)
    session = store.update(
        session_id,
        owner=principal.owner,
        title=payload.title,
        model_id=payload.model_id,
        backend=payload.backend,
        system_prompt=payload.system_prompt,
        archived=payload.archived,
    )
    return SessionResponse(session=SessionSummary(**session.to_dict()), request_id=request_id)


@router.post("/sessions/{session_id}/title", response_model=SessionResponse)
def retitle_session(
    session_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SessionResponse:
    """Ask the model to name this chat again, from its first exchange.

    For a title that came out wrong, or one from before titles were the
    model's. Falls back to the first line when no model answers.
    """
    _require_enabled(config)
    store.get(session_id, owner=principal.owner)
    store.update(session_id, owner=principal.owner, title="New chat")
    settings = preferences.get(owner=principal.owner)
    backend = _chat_backend(config, runner)
    session = store.get(session_id, owner=principal.owner)
    try:
        _title_session(store, session_id, principal.owner, settings, backend.client,
                       session.model_id or None)
    except Exception:  # noqa: BLE001
        store.autotitle(session_id, owner=principal.owner)
    session = store.get(session_id, owner=principal.owner)
    return SessionResponse(session=SessionSummary(**session.to_dict()), request_id=request_id)


@router.delete("/sessions/{session_id}", response_model=GenericOkResponse)
def delete_session(
    session_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenericOkResponse:
    _require_enabled(config)
    store.delete(session_id, owner=principal.owner)
    return GenericOkResponse(ok=True, detail="Session deleted", request_id=request_id)


@router.patch(
    "/sessions/{session_id}/messages/{message_id}",
    response_model=MessageEditResponse,
)
def edit_message(
    session_id: str,
    message_id: str,
    payload: MessageEditRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    request: Request = None,
) -> MessageEditResponse:
    """Rewrite one of your own messages, and drop what came after it.

    The truncation is the feature rather than a side effect. Everything
    below an edited message was written *in reply to the old text*:
    leaving it makes the conversation read as the model answering a
    question nobody asked, and that same transcript is what gets sent as
    context on the next turn — so the model would be told it had said
    things it never said.

    Only ``user`` messages. Editing the assistant's would turn the
    transcript into a record of something that did not happen, which is
    a different feature and not one anybody asked for.
    """
    _require_enabled(config)
    store.get(session_id, owner=principal.owner)
    _check_signature(request, principal, config, payload.signature, action="edit",
                     chat_session_id=session_id, content=payload.content)
    removed = store.edit_message(
        session_id, message_id,
        content=payload.content, owner=principal.owner, truncate=payload.truncate,
    )
    updated = next(
        (m for m in store.messages(session_id, owner=principal.owner)
         if m.message_id == message_id),
        None,
    )
    if updated is None:  # pragma: no cover - edit_message raises first
        raise T1APIError(
            T1ErrorCode.NOT_FOUND, f"No message {message_id!r}.", http_status=404
        )
    return MessageEditResponse(
        message=MessageSummary(**updated.to_dict()),
        removed=[MessageSummary(**m.to_dict()) for m in removed],
        removed_count=len(removed),
        request_id=request_id,
    )


@router.delete(
    "/sessions/{session_id}/messages/{message_id}",
    response_model=GenericOkResponse,
)
def delete_message(
    session_id: str,
    message_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenericOkResponse:
    """Remove one message, leaving the rest of the conversation.

    Deliberately not a truncation, unlike an edit: deleting is usually
    about removing something that should not be stored — a pasted key, a
    name — and taking the thread with it would make people keep the
    secret rather than lose the conversation.
    """
    _require_enabled(config)
    removed = store.delete_message(session_id, message_id, owner=principal.owner)
    if not removed:
        raise T1APIError(
            T1ErrorCode.NOT_FOUND,
            f"No message {message_id!r} in this conversation.",
            http_status=404,
        )
    return GenericOkResponse(ok=True, request_id=request_id)


@router.get("/sessions/{session_id}/messages", response_model=MessageListResponse)
def list_messages(
    session_id: str,
    after_seq: int = Query(default=0, ge=0, le=_MAX_ROW, description="Incremental sync: only newer messages"),
    limit: int = Query(default=0, ge=0, le=1000),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> MessageListResponse:
    _require_enabled(config)
    messages = store.messages(
        session_id, owner=principal.owner, limit=limit, after_seq=after_seq
    )
    return MessageListResponse(
        session_id=session_id,
        messages=[MessageSummary(**_msg_dict(m)) for m in messages],
        count=len(messages),
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# The chat turn
# ---------------------------------------------------------------------------


def _msg_dict(message: ChatMessage) -> dict[str, Any]:
    return message.to_dict()


def _with_memories(
    wire: list[dict[str, Any]], block: str
) -> list[dict[str, Any]]:
    """Put what the assistant remembers in front of the conversation.

    Merged into the existing system message rather than added as a second
    one. Two system messages is not an error and is not reliably handled:
    some backends concatenate them, some keep only the first, and one
    that keeps only the first would silently drop either the session's
    own instructions or everything the assistant knows about the person,
    depending on the order. One message has one meaning.

    Memories go *after* the session's instructions, because the
    instructions are what the conversation is for and the memories are
    context for carrying them out.
    """
    if not block:
        return wire
    for index, message in enumerate(wire):
        if message.get("role") == "system" and isinstance(message.get("content"), str):
            merged = dict(message)
            merged["content"] = f"{message['content']}\n\n{block}".strip()
            return [*wire[:index], merged, *wire[index + 1:]]
    return [{"role": "system", "content": block}, *wire]


def _last_user_message(store, session_id: str, owner: str):
    """The message a regenerate answers: the thread's last, and it must be yours.

    Refused when the thread ends in a reply. Answering that again would
    silently stack a second reply under the first; a resend of a message
    that already has an answer is an edit with the same text, which
    removes the old reply first.
    """
    tail = store.messages(session_id, owner=owner, limit=1)
    if not tail or tail[-1].role != "user":
        raise T1APIError(
            T1ErrorCode.CONFLICT,
            "Nothing to answer: the conversation does not end with your "
            "message. To ask something again, edit it (with the same text "
            "to resend) — that removes the old reply first.",
            http_status=409,
        )
    return tail[-1]


def _mcp_hub(request: Request):
    """The server's remote MCP servers, or None (a request with no app has none)."""
    try:
        return getattr(request.app.state, "t1_mcp_hub", None)
    except (KeyError, AttributeError):
        return None


def _t1_access(request: Request | None, principal):
    """How the model reaches this server's own API, or None for no T1 tools.

    With a credential, the model uses it, and can do what the person
    could by hand.

    A keyless caller (a phone or the web site on a trusted network) gets
    the read-only tools only (0.72.6.post1; before, none at all, so the
    model said it had no tools). The server calling itself comes from
    loopback, which trusted-network mode may trust *more* than the
    caller's own network: what differs between origins is partial
    admin, which is write access. A caller is keyless only if its own
    origin already allows reading, so the read tools give it nothing it
    could not ask for itself, and nothing that writes is offered.
    """
    if request is None:
        return None
    header = request.headers.get("authorization") or ""
    from ...hyperlink.toolloop import T1Access

    if not header.lower().startswith("bearer "):
        host, port = (request.scope.get("server") or ("127.0.0.1", 8000))[:2]
        if host in ("0.0.0.0", "::", "", None):  # nosec B104 - compares against or binds 0.0.0.0 only where the caller chose LAN access
            host = "127.0.0.1"
        if ":" in str(host):
            host = f"[{host}]"
        base = f"{request.url.scheme}://{host}:{port}{request.scope.get('root_path', '')}"
        return T1Access(base, "", allow_mutating=False, mcp=_mcp_hub(request))

    host, port = (request.scope.get("server") or ("127.0.0.1", 8000))[:2]
    if host in ("0.0.0.0", "::", "", None):  # nosec B104 - compares against or binds 0.0.0.0 only where the caller chose LAN access
        host = "127.0.0.1"          # bound everywhere: loopback is one of them
    if ":" in str(host):
        host = f"[{host}]"
    base = f"{request.url.scheme}://{host}:{port}{request.scope.get('root_path', '')}"
    scopes = set(getattr(principal, "scopes", ()) or ())
    return T1Access(
        base, header.split(" ", 1)[1].strip(),
        # Only for somebody who could do these by hand. The endpoints
        # refuse anyway; hiding them saves the model rounds spent finding
        # that out.
        allow_mutating=bool(getattr(principal, "is_admin", False)) or "write" in scopes,
        mcp=_mcp_hub(request),
        mcp_admin=bool(getattr(principal, "is_admin", False)),
    )


def _tool_summary(record) -> str:
    """One line for the app about a tool the model ran: the tool, what it
    was asked, and whether it worked. Never the whole result."""
    arguments = ", ".join(f"{k}={v!r}"[:60] for k, v in list((record.arguments or {}).items())[:3])
    head = f"{record.tool}({arguments})"
    if record.ok:
        return head
    first = (record.content or "").strip().splitlines()[:1]
    return f"{head} failed: {first[0][:120]}" if first else f"{head} failed"


class _ToolSetup:
    """What a turn may use: the context, the T1 access, the workspace."""

    def __init__(self, context, t1, workspace: bool) -> None:
        self.context = context
        self.t1 = t1
        self.workspace = workspace


def _teach_tools(backend) -> bool:
    """Whether the tool format goes into the system prompt, as text.

    It used to be taught only on the built-in runner, on the theory that
    LM Studio passes ``tools`` to a model whose template knows what to do
    with it. Many templates do not (Gemma's among them), and a model
    whose template drops the field never learns the tools exist: it says
    it has none, which is what HyperLink kept being told. Taught
    everywhere now; the parser reads the native form and the taught one
    alike. ``T1_HYPERLINK_TEACH_TOOLS=0`` turns it off, ``=runner`` keeps
    the old behaviour.
    """
    import os

    setting = os.environ.get("T1_HYPERLINK_TEACH_TOOLS", "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    if setting == "runner":
        return bool(getattr(backend, "is_hypernix", False))
    return True


def _memory_head(store: MemoryStore | None, owner: str) -> int:
    """The person's memory cursor, or 0 when there is no store or it fails.

    Only ever compared before and after a turn, so a failure reads as
    "nothing changed" and never costs the chat its reply.
    """
    if store is None:
        return 0
    try:
        return store.head(owner=owner)
    except Exception:  # noqa: BLE001 - a memory hint never fails a chat
        logger.debug("hyperlink: memory head for %s failed", owner, exc_info=True)
        return 0


def _code_tools(config, principal, request, box_id: str | None):
    """The sandbox tools for a code session, or None (no sandbox, or sandboxes off)."""
    if not box_id or request is None or not getattr(config, "code_sandbox", False):
        return None
    from ...hyperlink.codetools import CodeTools
    from . import code as code_routes

    try:
        store, box = code_routes._box(request, config, principal, box_id)
    except T1APIError:
        return None
    return CodeTools(store, box, code_routes._perms(request), may_write=code_routes._may_run(principal))


def _tool_setup(config, principal, settings, request, memory_store, session_id, code_sandbox_id=None):
    """The tools this turn gets, or None for none at all.

    Three kinds, each with its own switch, because they are three
    different decisions:

    * **the T1 API as tools** -- what is loaded, how busy the GPU is,
      web search -- called with the person's own credential, so they can
      never do more than the person could by hand. Always offered to a
      caller with a credential. These used to be offered only when the
      two switches below were both on, so a model on a default server
      had no tools at all and told the person so.
    * **their memories**, when their auto-memory setting is on.
    * **noodle's workspace** -- create and edit files, run commands --
      only when the person turned on "Let the model use tools" *and* the
      operator turned noodle on (``T1_NOODLE_ENABLED``).
    """
    from .noodle import _context as noodle_context

    t1 = _t1_access(request, principal)
    code_tools = _code_tools(config, principal, request, code_sandbox_id)
    if t1 is not None and code_tools is not None:
        t1.code = code_tools
    workspace = bool(getattr(settings, "tools_enabled", False)) and bool(
        getattr(config, "noodle_enabled", False))
    auto_memory = bool(getattr(settings, "auto_memory", False)) and memory_store is not None
    if t1 is None and not workspace and not auto_memory:
        return None
    context = noodle_context(config, principal)
    if memory_store is not None:
        from ...hyperlink.memory import ToolMemoryBackend

        # The model's memory tools write where the Memories screen reads.
        # Switched by the person's own auto-memory setting rather than
        # the server-wide noodle flag: whether an assistant keeps notes
        # about you is yours to decide.
        context.memory_backend = ToolMemoryBackend(memory_store, principal.owner, session_id)
    context.memory_enabled = auto_memory
    return _ToolSetup(context, t1, workspace)


def _chat_with_tools(bridge, wire, model, sampling, setup: _ToolSetup, teach_format=False,
                     ask_completion=None):
    """One turn, with the model allowed to call the tools in *setup*.

    Returns ``(envelope, rounds)``. The rounds are what it did, for the
    message metadata — a thread that shows "wrote three files" is very
    different to read tomorrow than one that shows only the summary.

    The workspace is the same per-owner directory ``/noodle/*`` uses, so
    a file the model writes here is one the person can list and download
    through that endpoint. Two workspaces would mean the model writing
    somewhere nobody could reach.
    """
    from ...hyperlink.toolloop import run_tool_loop

    def ask(messages, tools):
        if ask_completion is not None:
            return ask_completion(messages, tools)
        return bridge.chat(
            messages,
            model=model,
            temperature=sampling["temperature"],
            max_tokens=sampling["max_tokens"],
            tools=tools or None,
        )

    _messages, envelope, rounds = run_tool_loop(
        wire, setup.context, ask=ask, extract=_extract_reply, t1=setup.t1,
        teach_format=teach_format, workspace=setup.workspace,
    )
    return envelope, [r.to_dict() for r in rounds]


_HYPERCHAT_INIT_LOCK = threading.Lock()


def _hyperchat_for_request(request: Request, config: T1APIConfig):
    """One bounded Hyperchat queue per API app, created on first chat.

    The workers are deliberately lazy: importing or constructing a test
    app does not start threads or load model copies. In multi mode the
    CPU budget is enforced by Hyperchat itself; otherwise one worker
    provides a FIFO queue.
    """
    from ...hyperlink.hyperchat import Hyperchat, plan_cores

    state = request.app.state
    chat = getattr(state, "t1_hyperchat", None)
    if chat is not None:
        return chat
    with _HYPERCHAT_INIT_LOCK:
        chat = getattr(state, "t1_hyperchat", None)
        if chat is None:
            wanted = int(config.hyperchat_instances or 0) if config.hyperchat_multi else 1
            budget = plan_cores(wanted=wanted)
            chat = Hyperchat(
                lambda: (lambda _prompt, operation, **_kwargs: operation()),
                budget=budget,
                max_queued=int(config.hyperchat_max_queued or 256),
            )
            state.t1_hyperchat = chat
            # Test clients and short-lived embedded apps do not always
            # enter FastAPI's lifespan context. Finalize the worker pool
            # when its owning app is collected as a second cleanup path.
            weakref.finalize(request.app, chat.close)
    return chat


def _relay_chat_completion(
    *,
    backend,
    runner,
    config: T1APIConfig,
    principal: HyperLinkPrincipal,
    meter,
    messages: list[dict[str, Any]],
    model: str | None,
    sampling: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    cancelled=lambda: False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one OpenAI-shaped completion through the shared context relay.

    The relay sees the structured chat unchanged when it fits. If it does
    not, older messages are condensed in role-preserving hops while the
    system prompt and newest user message are retained. Tools are offered
    only to the direct/final answer call, never to the internal reading
    hops.
    """
    from ...runtime.relay import (
        CHAIN,
        DIGEST_PROMPT,
        READ_PROMPT,
        ContextTooSmall,
        Relay,
        Reply,
        estimate_tokens,
    )

    context_tokens = _model_context(config, runner, backend)
    if context_tokens <= 0:
        context_tokens = max(256, int(config.relay_default_context_tokens or 4096))
    default_answer = max(32, int(context_tokens * 0.225))
    answer_tokens = min(
        int(sampling.get("max_tokens") or default_answer),
        default_answer,
    )

    pool_urls: list[str] = []
    if backend.is_hypernix and runner is not None:
        try:
            pool_urls = [str(url) for url in (getattr(runner, "base_urls", None) or [])]
        except Exception:  # noqa: BLE001 - a broken pool degrades to its main endpoint
            pool_urls = []
    max_instances = max(1, int(config.relay_max_instances or 1))
    if pool_urls:
        clients = [
            LMStudioBridge(base_url=url, timeout=config.lmstudio_timeout_seconds)
            for url in pool_urls[:max_instances]
        ]
    else:
        clients = [backend.client]

    def make_instance(client):
        def complete(hop_messages: list[dict[str, Any]], max_tokens: int) -> Reply:
            instruction = ""
            if hop_messages and hop_messages[0].get("role") == "system":
                instruction = str(hop_messages[0].get("content") or "")
            internal_read = instruction.endswith(READ_PROMPT) or instruction.endswith(DIGEST_PROMPT)
            offered = None if internal_read else (tools or None)
            envelope = client.chat(
                hop_messages,
                model=model,
                temperature=sampling.get("temperature", 0.2),
                max_tokens=max_tokens,
                tools=offered,
            )
            content, _finish = _extract_reply(envelope)
            usage = envelope.get("usage") or {}
            used_in = int(usage.get("prompt_tokens") or 0)
            used_out = int(usage.get("completion_tokens") or 0)
            if not used_in:
                used_in = estimate_tokens(
                    "\n".join(str(message.get("content") or "") for message in hop_messages)
                )
            if not used_out:
                used_out = estimate_tokens(content)
            return Reply(content, used_in, used_out, envelope)
        return complete

    key_id = getattr(principal.auth_context, "key_id", "") or principal.owner

    def after_hop(hop) -> None:
        meter.record_quietly(
            key_id=key_id,
            model_id=model or backend.model_id,
            input_tokens=hop.input_tokens,
            output_tokens=hop.output_tokens,
            endpoint="/hyperlink/sessions/chat",
            feature="relay",
        )
        if cancelled():
            raise InterruptedError("The chat generation was stopped between relay hops.")

    try:
        relay = Relay(
            [make_instance(client) for client in clients],
            context_tokens=context_tokens,
            mode=CHAIN,
            answer_tokens=answer_tokens,
            on_hop=after_hop,
            continuations=max(0, int(getattr(config, "relay_continuations", 0) or 0)),
        )
        result = relay.run_messages(messages)
    except ContextTooSmall as exc:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            str(exc),
            details={"context_tokens": context_tokens, "model": model or backend.model_id},
        ) from exc

    envelope = result.envelope or {
        "choices": [{
            "message": {"role": "assistant", "content": result.answer},
            "finish_reason": "stop",
        }],
    }
    envelope["model"] = str(envelope.get("model") or model or backend.model_id or "")
    envelope["usage"] = {
        "prompt_tokens": result.input_tokens,
        "completion_tokens": result.output_tokens,
        "total_tokens": result.input_tokens + result.output_tokens,
    }
    relay_info = {
        "plan": result.plan.to_dict(),
        "hops": [hop.to_dict() for hop in result.hops],
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "requests": result.requests,
        "continued": result.continued,
    }
    return envelope, relay_info


def _queued_relay_chat(
    *,
    request: Request,
    config: T1APIConfig,
    backend,
    runner,
    principal: HyperLinkPrincipal,
    meter,
    messages: list[dict[str, Any]],
    model: str | None,
    sampling: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    cancelled=lambda: False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Queue a Relay completion through Hyperchat and return its envelope."""
    from ...hyperlink.hyperchat import QueueFull

    def operation():
        return _relay_chat_completion(
            backend=backend,
            runner=runner,
            config=config,
            principal=principal,
            meter=meter,
            messages=messages,
            model=model,
            sampling=sampling,
            tools=tools,
            cancelled=cancelled,
        )
    chat = _hyperchat_for_request(request, config)
    try:
        return chat.submit("relay chat completion", operation=operation).wait()
    except QueueFull as exc:
        raise T1APIError(
            T1ErrorCode.RATE_LIMITED,
            str(exc),
            details={"queue": chat.stats()},
            http_status=429,
        ) from exc


def _relay_stream_completion(
    *,
    backend,
    runner,
    config: T1APIConfig,
    principal: HyperLinkPrincipal,
    meter,
    messages: list[dict[str, Any]],
    model: str | None,
    sampling: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    on_chunk,
    cancelled=lambda: False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Relay a conversation while forwarding answer chunks as the backend emits them."""
    from ...runtime.relay import (
        CHAIN,
        DIGEST_PROMPT,
        READ_PROMPT,
        ContextTooSmall,
        Relay,
        Reply,
        estimate_tokens,
    )

    context_tokens = _model_context(config, runner, backend)
    if context_tokens <= 0:
        context_tokens = max(256, int(config.relay_default_context_tokens or 4096))
    answer_limit = max(32, int(context_tokens * 0.225))
    answer_tokens = min(int(sampling.get("max_tokens") or answer_limit), answer_limit)

    pool_urls: list[str] = []
    if backend.is_hypernix and runner is not None:
        try:
            pool_urls = [str(url) for url in (getattr(runner, "base_urls", None) or [])]
        except Exception:  # noqa: BLE001
            pool_urls = []
    max_instances = max(1, int(config.relay_max_instances or 1))
    clients = (
        [LMStudioBridge(base_url=url, timeout=config.lmstudio_timeout_seconds)
         for url in pool_urls[:max_instances]]
        if pool_urls else [backend.client]
    )

    def make_instance(client):
        def complete(hop_messages: list[dict[str, Any]], max_tokens: int) -> Reply:
            instruction = ""
            if hop_messages and hop_messages[0].get("role") == "system":
                instruction = str(hop_messages[0].get("content") or "")
            internal = instruction.endswith(READ_PROMPT) or instruction.endswith(DIGEST_PROMPT)
            envelope = client.chat(
                hop_messages,
                model=model,
                temperature=sampling.get("temperature", 0.2),
                max_tokens=max_tokens,
                tools=None if internal else (tools or None),
            )
            content, _finish = _extract_reply(envelope)
            usage = envelope.get("usage") or {}
            used_in = int(usage.get("prompt_tokens") or 0)
            used_out = int(usage.get("completion_tokens") or 0)
            if not used_in:
                used_in = estimate_tokens("\n".join(
                    Relay._content_text(message.get("content")) for message in hop_messages
                ))
            if not used_out:
                used_out = estimate_tokens(content)
            return Reply(content, used_in, used_out, envelope)
        return complete

    key_id = getattr(principal.auth_context, "key_id", "") or principal.owner

    def after_hop(hop) -> None:
        meter.record_quietly(
            key_id=key_id,
            model_id=model or backend.model_id,
            input_tokens=hop.input_tokens,
            output_tokens=hop.output_tokens,
            endpoint="/hyperlink/sessions/chat/stream",
            feature="relay",
        )
    def stream_call(hop_messages, max_tokens, slot):
        client = clients[slot]
        return client.chat_stream(
            hop_messages,
            model=model,
            temperature=sampling.get("temperature", 0.2),
            max_tokens=max_tokens,
            tools=tools or None,
        )

    try:
        relay = Relay(
            [make_instance(client) for client in clients],
            context_tokens=context_tokens,
            mode=CHAIN,
            answer_tokens=answer_tokens,
            on_hop=after_hop,
            continuations=max(0, int(getattr(config, "relay_continuations", 0) or 0)),
        )
        result = relay.stream_messages(
            messages,
            stream_call=stream_call,
            on_chunk=on_chunk,
            cancelled=cancelled,
        )
    except ContextTooSmall as exc:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            str(exc),
            details={"context_tokens": context_tokens, "model": model or backend.model_id},
        ) from exc

    envelope = result.envelope or {
        "choices": [{"message": {"role": "assistant", "content": result.answer},
                     "finish_reason": "stop"}],
    }
    envelope["model"] = str(envelope.get("model") or model or backend.model_id or "")
    envelope["usage"] = {
        "prompt_tokens": result.input_tokens,
        "completion_tokens": result.output_tokens,
        "total_tokens": result.input_tokens + result.output_tokens,
    }
    info = {
        "plan": result.plan.to_dict(),
        "hops": [hop.to_dict() for hop in result.hops],
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "requests": result.requests,
        "continued": result.continued,
        "cancelled": result.cancelled,
    }
    return envelope, info


def _queued_relay_chat_stream(
    *,
    request: Request,
    config: T1APIConfig,
    backend,
    runner,
    principal: HyperLinkPrincipal,
    meter,
    messages: list[dict[str, Any]],
    model: str | None,
    sampling: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    cancelled=lambda: False,
    on_result=None,
):
    """Stream Relay chunks from a Hyperchat worker to the HTTP event thread."""
    from ...hyperlink.hyperchat import QueueFull

    events: Queue = Queue()

    def operation():
        try:
            envelope, info = _relay_stream_completion(
                backend=backend,
                runner=runner,
                config=config,
                principal=principal,
                meter=meter,
                messages=messages,
                model=model,
                sampling=sampling,
                tools=tools,
                on_chunk=lambda chunk: events.put(("chunk", chunk)),
                cancelled=cancelled,
            )
            if on_result is not None:
                on_result(info)
            events.put(("complete", info))
            return envelope
        except Exception as exc:  # noqa: BLE001 - communicate worker errors to the reader
            events.put(("error", exc))
            raise

    chat = _hyperchat_for_request(request, config)
    try:
        ticket = chat.submit("relay streaming completion", operation=operation)
    except QueueFull as exc:
        raise T1APIError(
            T1ErrorCode.RATE_LIMITED,
            str(exc),
            details={"queue": chat.stats()},
            http_status=429,
        ) from exc

    while True:
        kind, value = events.get()
        if kind == "chunk":
            yield value
        elif kind == "complete":
            ticket.wait()
            break
        elif kind == "error":
            try:
                ticket.wait()
            except Exception as exc:  # preserve the backend/Relay exception
                raise exc
            raise value


def _relay_usage_totals(relay_runs: list[dict[str, Any]]) -> dict[str, int]:
    """Sum every relay-backed completion, including separate tool rounds."""
    input_tokens = sum(max(0, int(run.get("input_tokens", 0) or 0)) for run in relay_runs)
    output_tokens = sum(max(0, int(run.get("output_tokens", 0) or 0)) for run in relay_runs)
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _relay_stream_chunks(envelope: dict[str, Any]):
    """Adapt a completed relay response to the existing OpenAI stream shape."""
    choices = envelope.get("choices") or []
    choice = choices[0] if choices else {}
    message = (choice or {}).get("message") or {}
    delta: dict[str, Any] = {}
    if message.get("content"):
        delta["content"] = message["content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [
            {"index": index, **call}
            for index, call in enumerate(message["tool_calls"])
        ]
    yield {
        "model": envelope.get("model", ""),
        "usage": envelope.get("usage") or {},
        "choices": [{
            "delta": delta,
            "finish_reason": (choice or {}).get("finish_reason") or "stop",
        }],
    }


def _apply_preferences(
    wire: list[dict[str, Any]], preferences, session_prompt: str, memory_block: str,
    default_prompt: str = "", history: list[ChatMessage] | None = None,
) -> list[dict[str, Any]]:
    """Put the person's own settings in front of the conversation.

    Replaces the system message rather than adding one, for the same
    reason :func:`_with_memories` merges: two system messages is not an
    error and is not reliably handled — some backends concatenate them,
    some keep only the first — so one message has one meaning.

    The composed prompt is built by
    :func:`hypernix.hyperlink.preferences.system_prompt_for`, which owns
    the ordering: who the person is, how they want to be answered
    generally, what this conversation is for, then what is known about
    them.

    Compaction summaries in *history* are system messages too, and they
    stand for turns the model is no longer sent, so their text goes in
    after the composed prompt instead of being replaced with it.
    """
    from ...hyperlink.compaction import is_summary
    from ...hyperlink.preferences import system_prompt_for

    composed = system_prompt_for(
        preferences, session_prompt=session_prompt, memory_block=memory_block,
        default=default_prompt,
    )
    if not composed:
        return wire
    summaries = [m.content for m in history or [] if m.role == "system" and m.content and is_summary(m)]
    body = [m for m in wire if m.get("role") != "system"]
    return [{"role": "system", "content": "\n\n".join([composed, *summaries])}, *body]


def _documents(tool_rounds: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Files the model wrote this turn with ``create_document``, for the
    app to offer as downloads under the reply."""
    found: list[dict[str, Any]] = []
    for round_ in tool_rounds or []:
        if round_.get("tool") != "create_document" or not round_.get("ok"):
            continue
        try:
            body = json.loads(round_.get("content") or "")
            file = body["file"]
            found.append({"file_id": file["file_id"], "filename": file["filename"],
                          "size_bytes": file.get("size_bytes", 0),
                          "content_type": file.get("content_type", ""),
                          "download_path": body.get("download_path") or f"/hyperlink/files/{file['file_id']}"})
        except (ValueError, KeyError, TypeError):
            continue
    return found


_CONTEXT_CACHE: dict[str, tuple[float, int]] = {}


def _model_context(config, runner, backend) -> int:
    """The loaded model's context window, or 0 when nobody says.

    The runner knows what it loaded the model with. LM Studio is asked
    for its loaded list, at most every 30 seconds, so a chat does not
    wait on it every turn.
    """
    if backend.is_hypernix and runner is not None:
        try:
            return int(getattr(runner.current, "context_length", 0) or 0)
        except Exception:  # noqa: BLE001 - an unknown context is not an error
            return 0
    key = f"{backend.base_url}|{backend.model_id}"
    cached = _CONTEXT_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < 30:
        return cached[1]
    from ...hyperlink.inference import loaded_models

    try:
        rows = loaded_models(config, None, lmstudio_timeout=2.0)
    except Exception:  # noqa: BLE001
        rows = []
    found = next((r for r in rows if not backend.model_id or r["model_id"] == backend.model_id), None)
    context = int((found or {}).get("context_length") or 0)
    _CONTEXT_CACHE[key] = (time.monotonic(), context)
    return context


def _hypercompress(wire: list[dict[str, Any]], settings, context_length: int) -> dict[str, Any] | None:
    """Shrink the system message in place when the prompt cannot fit.

    See :mod:`hypernix.hyperlink.hypercompress`. Returns what was done,
    for the reply's metadata, or None when nothing needed doing.
    """
    from ...hyperlink.hypercompress import METADATA_KEY, estimate_tokens, maybe_compress

    if not context_length or not wire or wire[0].get("role") != "system":
        return None
    system = wire[0].get("content")
    if not isinstance(system, str):
        return None
    others = sum(
        estimate_tokens(m["content"]) if isinstance(m.get("content"), str) else 256
        for m in wire[1:]
    )
    size = (getattr(settings, "metadata", None) or {}).get(METADATA_KEY, 1)
    result = maybe_compress(system, context_length=context_length, other_tokens=others,
                            size=size if size in (1, 2) else 1)
    if not result.applied:
        return None
    wire[0] = {**wire[0], "content": result.text}
    return {**result.to_dict(), "context_length": context_length}


def _effort_settings(preferences, payload) -> dict[str, Any]:
    """Sampling for this turn: the request's numbers, then the person's.

    An explicit temperature or max_tokens on the request wins. Somebody
    who sent a number meant it, and silently replacing it with an effort
    level's would make the API's own parameters decorative.
    """
    from ...hyperlink.preferences import sampling_for

    settings = sampling_for(getattr(preferences, "effort", "") or "medium")
    if getattr(payload, "temperature", None) is not None:
        settings["temperature"] = payload.temperature
    if getattr(payload, "max_tokens", None) is not None:
        settings["max_tokens"] = payload.max_tokens
    return settings


def _token_budget(preferences, payload) -> int:
    """How much history to send, inside the person's context bounds.

    The minimum is a floor on the *budget*, not a guarantee about the
    model: asking for at least 8k of history from a model with a 4k
    window does not give it one, it just means the history is not
    trimmed before the model gets its say. The maximum is the useful
    half — it is how somebody stops a long thread from costing a full
    context window on every turn.
    """
    budget = int(getattr(payload, "token_budget", 0) or 8000)
    minimum = int(getattr(preferences, "context_minimum", 0) or 0)
    maximum = int(getattr(preferences, "context_maximum", 0) or 0)
    if minimum:
        budget = max(budget, minimum)
    if maximum:
        budget = min(budget, maximum)
    return budget


#: Compact when what the model would be sent reaches this share of the
#: budget. Not 1.0: the reply needs room too, and summarising takes a turn.
AUTO_COMPACT_AT = 0.85


def _maybe_compact(store, config, session_id: str, owner: str, settings, budget: int) -> dict | None:
    """Summarise the oldest part of a thread that no longer fits.

    ``context_for`` already fits a long thread to the budget — by dropping
    its oldest messages, silently, so a decision made at the start is the
    first thing the model forgets. With ``auto_compact`` on (the default)
    those messages are summarised instead, once, before they would fall
    off. The transcript keeps them; only the model sees the summary.
    """
    if not getattr(settings, "auto_compact", True):
        return None
    from hypernix.hyperlink.sessions import estimate_tokens

    live = [
        m for m in store.messages(session_id, owner=owner)
        if not (isinstance(m.metadata, dict) and m.metadata.get("compacted_by"))
    ]
    used = sum(estimate_tokens(m.content) for m in live)
    if used < AUTO_COMPACT_AT * budget:
        return None
    try:
        from .compact import compact_session

        result = compact_session(store, config, session_id=session_id, owner=owner, scope="dynamic")
    except Exception:  # noqa: BLE001 - never fail a chat because a summary failed
        logger.warning("hyperlink: auto-compaction of %s failed", session_id, exc_info=True)
        return None
    return result if result.get("applied") else None


def _notify_reply(request: Request | None, owner: str, session_id: str, title: str | None,
                  message: Any, model_id: str, *, error: str = "") -> None:
    """A finished reply, into HyperLink's notifications (hyperlink.inbox).

    Clients decide whether to show it: the web app does not pop up a
    notification for the chat that is open in front of the person.
    """
    if request is None or message is None:
        return
    from hypernix.hyperlink.inbox import chat_reply

    state = request.app.state
    if title is None:
        try:
            title = state.t1_session_store.get(session_id, owner=owner).title
        except Exception:  # noqa: BLE001
            title = ""
    chat_reply(state, owner=owner, session_id=session_id, session_title=title or "",
               message_id=str(getattr(message, "message_id", "")),
               content=str(getattr(message, "content", "")), model_id=model_id, error=error)


def _title_session(store, session_id: str, owner: str, settings, bridge, model: str | None) -> str:
    """Name an untitled session, by the model when allowed. Returns the title."""
    from hypernix.hyperlink.titles import make_title

    session = store.get(session_id, owner=owner)
    if session.title not in ("", "New chat"):
        return session.title
    history = store.messages(session_id, owner=owner)
    first_user = next((m.content for m in history if m.role == "user" and m.content.strip()), "")
    first_reply = next((m.content for m in history if m.role == "assistant" and m.content.strip()), "")
    if not first_user:
        return session.title

    complete = None
    if getattr(settings, "model_titles", True) and bridge is not None and first_reply:
        def complete(messages: list[dict[str, str]]) -> str:
            envelope = bridge.chat(messages, model=model, temperature=0.3, max_tokens=32)
            content, _finish = _extract_reply(envelope)
            return content

    title, how = make_title(first_user, first_reply, complete)
    if not title:
        return session.title
    store.update(session_id, owner=owner, title=title)
    logger.debug("hyperlink: titled %s by %s", session_id, how)
    return title


def _code_sandbox(payload, user_message) -> str | None:
    """The sandbox this turn works in: the request's, else the one the message was sent with."""
    return payload.code_sandbox_id or (getattr(user_message, "metadata", None) or {}).get("code_sandbox_id")


def _user_metadata(principal, payload) -> dict[str, Any]:
    """What is kept with the person's message: their device, and the dataset
    parts and sandbox they chose, so a regenerate or a later turn builds
    the same context."""
    metadata: dict[str, Any] = {"device_id": principal.device_id} if principal.device_id else {}
    if payload.datasets:
        metadata["datasets"] = [pick.model_dump() for pick in payload.datasets]
    if payload.code_sandbox_id:
        metadata["code_sandbox_id"] = payload.code_sandbox_id
    return metadata


def _dataset_text(store: AttachmentStore, owner: str, file_id: str, pick: dict[str, Any] | None) -> str:
    """An excerpt of one dataset attachment, or a line saying why there is none."""
    from ...hyperlink import datasets as ds

    try:
        record = store.get(file_id, owner=owner)
        path = store.path_for(file_id, owner=owner)
        selection = dict(pick or {})
        selection.pop("file_id", None)
        if not pick and record.size_bytes <= ds.MAX_CHARS:
            selection["rows"] = "0-"          # a small file goes whole
        return ds.excerpt(path, selection, name=record.filename).text
    except T1APIError:
        return f"[dataset {file_id} is no longer available]"
    except (ds.DatasetError, OSError, ValueError) as exc:
        return f"[could not read the dataset {file_id}: {exc}]"


def _wire_messages(
    history: list[ChatMessage],
    store: AttachmentStore,
    owner: str,
) -> list[dict[str, Any]]:
    """Turn stored messages into the shape a model server accepts.

    Attachments are expanded here, at the last moment, and differently by
    type:

    * **Images** become ``image_url`` parts with an inline data URL —
      what every OpenAI-compatible vision model takes.
    * **Text and code** become a fenced block in the message text, with
      the filename in the fence info. A model reads that correctly, and
      unlike a base64 blob it costs the tokens it looks like it costs.
    * **Anything else** becomes a one-line note naming the file and its
      type, so the model can say "I can't read a 40 MB zip" instead of
      hallucinating its contents.

    A missing attachment is skipped with a note rather than failing the
    turn: the alternative is a conversation that can never be continued
    because one old screenshot was deleted.
    """
    from ...hyperlink.datasets import is_dataset

    wire: list[dict[str, Any]] = []
    for message in history:
        picks = {p.get("file_id"): p for p in (getattr(message, "metadata", None) or {}).get("datasets") or []
                 if isinstance(p, dict)}
        if not message.attachment_ids and not picks:
            wire.append({"role": message.role, "content": message.content})
            continue

        parts: list[dict[str, Any]] = []
        text = message.content
        for file_id in message.attachment_ids:
            try:
                record = store.get(file_id, owner=owner)
                if file_id in picks or is_dataset(record.filename):
                    # A dataset (0.72.8a3): the part the person chose, or
                    # its first rows -- never the whole of a large file,
                    # and never "binary, not included" for a Parquet.
                    text += "\n\n" + _dataset_text(store, owner, file_id, picks.pop(file_id, None))
                elif record.is_image:
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": store.data_url(file_id, owner=owner)},
                        }
                    )
                elif record.is_text:
                    body = store.text_of(file_id, owner=owner)
                    lang = _fence_language(record.filename)
                    text += f"\n\n--- {record.filename} ---\n```{lang}\n{body}\n```"
                else:
                    text += (
                        f"\n\n[attached: {record.filename} "
                        f"({record.content_type}, {record.size_bytes} bytes) — "
                        "binary, contents not included]"
                    )
            except T1APIError:
                text += f"\n\n[attachment {file_id} is no longer available]"
        for file_id, pick in picks.items():      # chosen without being attached to this message
            text += "\n\n" + _dataset_text(store, owner, str(file_id), pick)

        if parts:
            wire.append({"role": message.role, "content": [{"type": "text", "text": text}, *parts]})
        else:
            wire.append({"role": message.role, "content": text})
    return wire


def _fence_language(filename: str) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return {
        "py": "python", "swift": "swift", "js": "javascript", "ts": "typescript",
        "rs": "rust", "go": "go", "c": "c", "h": "c", "cpp": "cpp", "java": "java",
        "sh": "bash", "yml": "yaml", "yaml": "yaml", "toml": "toml", "json": "json",
        "md": "markdown", "html": "html", "css": "css", "sql": "sql",
    }.get(suffix, "")


def _vision(wire: list[dict[str, Any]], backend, runner) -> list[dict[str, Any]]:
    """Images in a form the answering backend reads -- or a note instead.

    Uploads are stored as WebP, which llama.cpp cannot decode, so every
    image is re-encoded to PNG or JPEG on the way out. On the built-in
    runner a model loaded without a vision projector (and every
    PyTorch-served hyperNix0x-v2 model) cannot take images at all: the
    picture becomes a line in the message saying so, rather than a 500
    from llama-server that loses the whole turn.
    """
    from ...hyperlink.imagecodec import vision_messages

    images_ok = True
    if backend.is_hypernix:
        try:
            current = runner.current if runner is not None else None
        except Exception:  # noqa: BLE001 -- a wedged runner fails later, by its own route
            current = None
        images_ok = bool(getattr(current, "supports_images", False))
    return vision_messages(wire, images_ok=images_ok,
                           who=backend.model_id or "the loaded model")


def _chat_backend(config: T1APIConfig, runner=None, model_id: str | None = None):
    """What answers this turn: this server's own runner, or LM Studio.

    The runner comes first, and deliberately. If somebody loaded a model
    through ``/runner/load`` then that is the model they meant, it is
    the thing holding the VRAM, and quietly answering from LM Studio
    instead would answer as a different model than the one the status
    screen is showing.

    This used to be `_chat_bridge`, which went straight to LM Studio and
    refused when it was off — so a server with no LM Studio installed
    could load a 70B through its own runner and then reject every
    message with "this server has no chat backend configured". The
    runner was starting models nothing could talk to.
    """
    from ...hyperlink.inference import BackendUnavailable, resolve_backend

    try:
        return resolve_backend(config, runner, model_id)
    except BackendUnavailable as exc:
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            str(exc),
            details={"remedies": exc.remedies},
            http_status=501,
        ) from exc


def _chat_bridge(config: T1APIConfig) -> LMStudioBridge:
    """The LM Studio bridge specifically, for the ``/bridge/*`` routes.

    Kept separate from :func:`_chat_backend` on purpose: those routes
    are *about* LM Studio, so falling back to the HyperNix runner there
    would answer a question nobody asked.
    """
    if not config.lmstudio_enabled:
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            "This server has no chat backend configured: the LM Studio bridge is disabled.",
            http_status=501,
        )
    return LMStudioBridge(
        config.lmstudio_url or None,
        api_key=config.lmstudio_api_key,
        timeout=config.lmstudio_timeout_seconds,
    )


def _bridge_error(exc: LMStudioError) -> T1APIError:
    status = {
        "unreachable": 503,
        "timeout": 504,
        "no_model_loaded": 503,
        "model_not_found": 404,
    }.get(exc.code, 502)
    code = (
        T1ErrorCode.MODEL_NOT_SUPPORTED
        if exc.code == "model_not_found"
        else T1ErrorCode.MODEL_UNAVAILABLE
    )
    return T1APIError(code, str(exc), details=exc.to_dict(), http_status=status)


# ---------------------------------------------------------------------------
# Signed prompts and the ping before them (0.72.8)
# ---------------------------------------------------------------------------


def _server_session(request: Request) -> str:
    """This server process's id: what prompts are signed for."""
    from ...hyperlink.signing import NonceCache, new_server_session_id

    state = request.app.state
    if not getattr(state, "t1_server_session", None):
        state.t1_server_session = new_server_session_id()
        state.t1_signature_nonces = NonceCache()
    return state.t1_server_session


def _signer(principal: HyperLinkPrincipal) -> str:
    """account:<id> when the owner is an account, else key:<key id>."""
    from ...hyperlink.ownership import ACCOUNT_PREFIX

    return principal.owner if principal.owner.startswith(ACCOUNT_PREFIX) else f"key:{principal.owner}"


def _credential(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


def _check_signature(
    request: Request, principal: HyperLinkPrincipal, config: T1APIConfig,
    signature: dict | None, *, action: str, chat_session_id: str, content: str | None,
    allow_no_server_session: bool = False,
):
    """Refuse a send, resend or edit whose signature does not check out.

    Unsigned is allowed for apps from before 0.72.8 unless the server
    requires signatures. A signature from before a restart is a 409 with
    the new server session id, so the app pings again and re-signs.
    """
    from ...hyperlink.signing import SignatureError, verify

    current = _server_session(request)
    if signature is None:
        if config.hyperlink_require_signed:
            raise T1APIError(
                T1ErrorCode.AUTH_INVALID_TOKEN,
                "This server requires signed prompts. Update HyperLink, which signs "
                "every message when Send is pressed.",
                details={"server_session_id": current}, http_status=401,
            )
        return None
    credential = _credential(request)
    if not credential:
        raise T1APIError(
            T1ErrorCode.AUTH_MISSING_CREDENTIALS,
            "A signed prompt needs the key or device token it was signed with.",
            http_status=401,
        )
    try:
        return verify(
            signature, credential=credential, signer=_signer(principal),
            server_session_id=current, action=action, chat_session_id=chat_session_id,
            content=content, nonces=request.app.state.t1_signature_nonces,
            allow_no_server_session=allow_no_server_session,
        )
    except SignatureError as exc:
        raise T1APIError(
            T1ErrorCode.AUTH_INVALID_TOKEN, f"The message's signature was refused: {exc}",
            details={"reason": exc.code, "server_session_id": current},
            http_status=409 if exc.code == "server_session" else 401,
        ) from exc


@router.get("/whoami")
def signing_identity(
    request: Request,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict[str, Any]:
    """Who this credential is to HyperLink: what its prompts are signed as,
    and whether its chats are its key's or its account's (0.72.8)."""
    _require_enabled(config)
    from ...hyperlink.ownership import ACCOUNT_PREFIX

    signer = _signer(principal)
    return {
        "signer": signer,
        "owner_kind": "account" if principal.owner.startswith(ACCOUNT_PREFIX) else "key",
        "device_id": principal.device_id,
        "server_session_id": _server_session(request),
        "request_id": request_id,
    }


@router.post("/login")
async def hyperlink_login(request: Request, config: T1APIConfig = Depends(get_config),
                          request_id: str = Depends(get_request_id)) -> dict[str, Any]:
    """Sign the app in to an account, once (0.72.8).

    However the app first reached this server -- a key, the local
    network, a pairing code -- signing in mints a key that belongs to the
    account and hands it back once; the app keeps it as its credential.
    From then on its chats, memories and settings are the account's, on
    every device that signs in, and survive a reinstall.

    No cookie and no CSRF token: the credentials are in the body and the
    result is a bearer key, which is how the app already talks.
    """
    _require_enabled(config)
    from hypernix.security.keymaster import KeyScope, KeyType

    from ..accounts import AccountError

    settings = getattr(request.app.state, "t1_webauth", None)
    store = getattr(request.app.state, "t1_accounts", None)
    keymaster = getattr(request.app.state, "t1_keymaster", None)
    if settings is None or not settings.enabled or store is None or keymaster is None:
        raise T1APIError(
            T1ErrorCode.NOT_FOUND,
            "This server has no accounts. Ask its owner to turn web accounts on, or "
            "keep using your key or pairing.",
            http_status=404,
        )
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = None
    if not isinstance(body, dict) or not body.get("username") or not body.get("password"):
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, "Send a username and a password.")
    try:
        account = store.authenticate(str(body["username"]), str(body["password"]))
    except AccountError as exc:
        raise T1APIError(T1ErrorCode.AUTH_INVALID_KEY, exc.message, http_status=401) from exc
    device = str(body.get("device_name") or "HyperLink")[:80]
    meta = keymaster.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE},
                            note=f"HyperLink sign-in: {device}")
    store.remember_key(account.account_id, meta.key_id)
    from ...hyperlink.ownership import ACCOUNT_PREFIX

    return {
        "account": {"account_id": account.account_id, "username": account.username,
                    "display_name": getattr(account, "display_name", "")},
        "key": meta.key,
        "key_id": meta.key_id,
        "owner": ACCOUNT_PREFIX + account.account_id,
        "note": "Keep this key; it is shown once. Your chats now belong to the account.",
        "request_id": request_id,
    }


@router.post("/ping", response_model=HyperLinkPingResponse)
def ping(
    request: Request,
    payload: HyperLinkPingRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> HyperLinkPingResponse:
    """Answered when Send is pressed, before the prompt goes -- and never by
    a model: a busy GPU must not make a reachable server look unreachable.

    The app waits at most ``ping_timeout_seconds`` (4) for this. If it is
    answered, the prompt follows with no timeout of its own. The ping is
    signed (action ``ping``) with the time Send was pressed; the first one
    may leave the server session id empty, which is how the app learns it.
    """
    _require_enabled(config)
    received = time.time()
    _check_signature(
        request, principal, config, payload.signature, action="ping",
        chat_session_id=payload.chat_session_id, content=None, allow_no_server_session=True,
    )
    signed_at = float(payload.signature.get("signed_at") or payload.sent_at)
    if abs(payload.sent_at - signed_at) > 5:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            "sent_at and the signature's time disagree; both are when Send was pressed",
        )
    return HyperLinkPingResponse(
        server_session_id=_server_session(request), signer=_signer(principal),
        received_at=received, transit_seconds=round(max(0.0, received - payload.sent_at), 3),
        request_id=request_id,
    )


@router.get("/sessions/{session_id}/ring", response_model=ChatRingResponse)
def chat_ring(
    session_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    memories: MemoryStore = Depends(get_memory_store),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    meter=Depends(get_usage_meter),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> ChatRingResponse:
    """The two rings beside the chat box: context, then usage or load.

    The inner ring is how much of the model's context the next turn
    uses (the system prompt and the history it would send). The outer
    one is the person's token allowance when their key and this server
    have one, otherwise the GPU's load, or the CPU's when the model runs
    on the CPU. See :mod:`hypernix.hyperlink.ring`.
    """
    _require_enabled(config)
    from ...hyperlink.inference import BackendUnavailable
    from ...hyperlink.ring import context_layer, hardware_layer, usage_layer
    from ...hyperlink.sessions import estimate_tokens

    session = store.get(session_id, owner=principal.owner)
    settings = preferences.get(owner=principal.owner)
    try:
        backend = _chat_backend(config, runner, session.model_id or None)
    except (BackendUnavailable, T1APIError):
        backend = None
    context = _model_context(config, runner, backend) if backend is not None else 0
    budget = _token_budget(settings, None)
    history = store.context_for(session_id, owner=principal.owner, token_budget=budget)
    system = _apply_preferences(
        [], settings, session.system_prompt,
        memories.prompt_block(owner=principal.owner) if settings.auto_memory else "",
        default_prompt_for(config, backend) if backend is not None else "",
    )
    used = sum(estimate_tokens(m.content) for m in history) + sum(
        estimate_tokens(m["content"]) for m in system)
    inner = context_layer(used, context or budget, from_model=bool(context))

    outer = None
    ctx = principal.auth_context
    key_id = getattr(ctx, "key_id", "") if ctx is not None else ""
    model_id = (backend.model_id if backend is not None else "") or session.model_id
    if key_id and model_id and meter is not None:
        try:
            outer = usage_layer(meter.snapshot_for_model(key_id, model_id))
        except Exception:  # noqa: BLE001 - an unregistered model has no allowance
            outer = None
    if outer is None:
        on_gpu = None
        if backend is not None and backend.is_hypernix and runner is not None:
            placement = getattr(getattr(runner, "current", None), "placement", None)
            if placement is not None:
                on_gpu = bool(getattr(placement, "gpu_layers", 0))
        outer = hardware_layer(on_gpu=on_gpu)
    return ChatRingResponse(session_id=session_id, inner=inner.to_dict(), outer=outer.to_dict(),
                            request_id=request_id)


@router.post("/sessions/{session_id}/chat", response_model=HyperLinkChatResponse)
def chat_turn(
    session_id: str,
    payload: HyperLinkChatRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    files: AttachmentStore = Depends(get_attachment_store),
    memories: MemoryStore = Depends(get_memory_store),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    meter=Depends(get_usage_meter),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    request: Request = None,
) -> HyperLinkChatResponse:
    """Append the user's message, run the model, append the reply.

    Both messages are persisted, in that order, and the user's message
    is persisted **before** inference runs. If the model call then fails
    — the desktop went to sleep, nothing is loaded — the question is
    still in the thread, and the app can retry it instead of the user
    retyping it.
    """
    _require_enabled(config)
    session = store.get(session_id, owner=principal.owner)
    _check_signature(
        request, principal, config, payload.signature,
        action="resend" if payload.regenerate else "send", chat_session_id=session_id,
        content=None if payload.regenerate else payload.content,
    )

    if payload.regenerate:
        user_message = _last_user_message(store, session_id, principal.owner)
    else:
        if not payload.content.strip() and not payload.attachment_ids and not payload.datasets:
            raise T1APIError(
                T1ErrorCode.VALIDATION_ERROR, "Send some text, an attachment, or both"
            )
        user_message = store.append(
            session_id,
            role="user",
            content=payload.content,
            owner=principal.owner,
            attachment_ids=payload.attachment_ids,
            metadata=_user_metadata(principal, payload),
        )

    # The model the person picked from what is loaded, if any: it decides
    # which backend answers, not only which model name is sent.
    backend = _chat_backend(config, runner, payload.model_id or session.model_id or None)
    bridge = backend.client
    settings = preferences.get(owner=principal.owner)
    compacted = _maybe_compact(
        store, config, session_id, principal.owner, settings, _token_budget(settings, payload)
    )
    history = store.context_for(
        session_id,
        owner=principal.owner,
        token_budget=_token_budget(settings, payload),
    )
    wire = _apply_preferences(
        _wire_messages(history, files, principal.owner),
        settings,
        session.system_prompt,
        memories.prompt_block(owner=principal.owner) if settings.auto_memory else "",
        default_prompt_for(config, backend),
        history,
    )
    hypercompressed = _hypercompress(wire, settings, _model_context(config, runner, backend))
    wire = _vision(wire, backend, runner)
    sampling = _effort_settings(settings, payload)

    started = time.monotonic()
    # The runner serves exactly one model, and naming a different one at
    # it gets a 404 from llama.cpp rather than the model that is
    # actually loaded. So on that backend the loaded model wins: it is
    # the only truthful answer available.
    wanted = (
        backend.model_id if backend.is_hypernix and backend.model_id
        else (payload.model_id or session.model_id or None)
    )
    used_backup = False
    tool_rounds: list[dict[str, Any]] = []
    relay_runs: list[dict[str, Any]] = []
    setup = _tool_setup(config, principal, settings, request, memories, session_id,
                        _code_sandbox(payload, user_message))

    def relay_completion(messages, offered_tools, selected_model=wanted):
        envelope, info = _queued_relay_chat(
            request=request, config=config, backend=backend, runner=runner,
            principal=principal, meter=meter,
            messages=messages, model=selected_model, sampling=sampling,
            tools=offered_tools,
        )
        relay_runs.append(info)
        return envelope

    try:
        if setup is not None:
            envelope, tool_rounds = _chat_with_tools(
                bridge, wire, wanted, sampling, setup,
                # The built-in runner serves any GGUF, most of which were
                # trained on a text tool format rather than structured
                # calls. Teaching the format costs one system message and
                # is what makes those models call tools at all.
                teach_format=_teach_tools(backend),
                ask_completion=relay_completion,
            )
        else:
            envelope, info = _queued_relay_chat(
                request=request, config=config, backend=backend, runner=runner,
                principal=principal, meter=meter,
                messages=wire, model=wanted, sampling=sampling,
            )
            relay_runs.append(info)
    except LMStudioError as exc:
        # The backup model, if there is one and it is not the one that
        # just failed. Trying the same model again would be a retry
        # wearing a different name, and a retry of "nothing is loaded"
        # fails identically.
        fallback = (settings.backup_model or "").strip()
        if not fallback or fallback == wanted:
            raise _bridge_error(exc) from exc
        logger.info(
            "hyperlink: %s failed for %s, trying the backup model %s",
            wanted or "the default model", principal.label, fallback,
        )
        try:
            envelope, info = _queued_relay_chat(
                request=request, config=config, backend=backend, runner=runner,
                principal=principal, meter=meter,
                messages=wire, model=fallback, sampling=sampling,
            )
            relay_runs.append(info)
        except LMStudioError as second:
            # Reported as the *original* failure. The backup failing is
            # a detail; what the person needs to know is that the model
            # they chose did not answer.
            logger.info("hyperlink: the backup model failed too: %s", second)
            raise _bridge_error(exc) from exc
        used_backup = True
    elapsed = time.monotonic() - started

    content, finish = _extract_reply(envelope)
    usage = _relay_usage_totals(relay_runs) if relay_runs else (envelope.get("usage") or {})
    model_id = str(envelope.get("model") or payload.model_id or session.model_id or "")
    assistant_message = store.append(
        session_id,
        role="assistant",
        content=content,
        owner=principal.owner,
        model_id=model_id,
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        metadata={
            "finish_reason": finish,
            "backend": backend.name,
            "base_url": backend.base_url or bridge.base_url,
            "elapsed_seconds": round(elapsed, 3),
            "effort": settings.effort,
            # What the model did on the way to this answer. On the
            # message rather than only in the response, so re-opening
            # the thread tomorrow still shows that it ran three commands
            # rather than just knowing something.
            **({"tool_rounds": tool_rounds} if tool_rounds else {}),
            **({"documents": _documents(tool_rounds)} if _documents(tool_rounds) else {}),
            "relay": relay_runs,
            # Recorded rather than hidden: an answer from a different
            # model than the one asked for is the single most confusing
            # thing that can happen in a thread, and the fix is to say
            # so rather than to stop doing it.
            **({"used_backup_model": True} if used_backup else {}),
            **({"compacted_before": compacted.get("messages_compacted", 0)} if compacted else {}),
            **({"hypercompressed": hypercompressed} if hypercompressed else {}),
        },
    )
    title = _title_session(store, session_id, principal.owner, settings, bridge, model_id or None)
    _notify_reply(request, principal.owner, session_id, title, assistant_message, model_id)
    if model_id and not session.model_id:
        store.update(
            session_id, owner=principal.owner, model_id=model_id,
            backend=backend.name,
        )

    return HyperLinkChatResponse(
        session_id=session_id,
        user_message=MessageSummary(**_msg_dict(user_message)),
        assistant_message=MessageSummary(**_msg_dict(assistant_message)),
        model_id=model_id,
        backend=backend.name,
        request_id=request_id,
    )


@router.post("/sessions/{session_id}/chat/stream")
def chat_turn_stream(
    session_id: str,
    payload: HyperLinkChatRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: ChatSessionStore = Depends(get_session_store),
    files: AttachmentStore = Depends(get_attachment_store),
    generations: GenerationRegistry = Depends(get_generation_registry),
    memories: MemoryStore = Depends(get_memory_store),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    meter=Depends(get_usage_meter),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    request: Request = None,
) -> StreamingResponse:
    """The same turn, streamed token by token.

    Frames are HyperLink's own small shape rather than raw OpenAI
    chunks, because the app needs three things the OpenAI stream does
    not carry: the persisted ``message_id`` of the user's message (sent
    first, so an optimistic bubble can be reconciled), a terminal frame
    with the assistant ``message_id`` and token counts (so the thread
    matches what a later ``GET /messages`` will return), and errors
    delivered in-band.

    The assistant's reply is persisted from the accumulated text when the
    stream finishes — including when the client disconnects half way,
    which is the common case on a phone. A partial answer saved and
    marked ``truncated`` is worth more than a lost one.
    """
    _require_enabled(config)
    session = store.get(session_id, owner=principal.owner)
    _check_signature(
        request, principal, config, payload.signature,
        action="resend" if payload.regenerate else "send", chat_session_id=session_id,
        content=None if payload.regenerate else payload.content,
    )

    if payload.regenerate:
        user_message = _last_user_message(store, session_id, principal.owner)
    else:
        if not payload.content.strip() and not payload.attachment_ids and not payload.datasets:
            raise T1APIError(T1ErrorCode.VALIDATION_ERROR,
                             "Send some text, an attachment, or both")
        user_message = store.append(
            session_id,
            role="user",
            content=payload.content,
            owner=principal.owner,
            attachment_ids=payload.attachment_ids,
            metadata=_user_metadata(principal, payload),
        )
    # The model the person picked from what is loaded, if any: it decides
    # which backend answers, not only which model name is sent.
    backend = _chat_backend(config, runner, payload.model_id or session.model_id or None)
    bridge = backend.client
    settings = preferences.get(owner=principal.owner)
    compacted = _maybe_compact(
        store, config, session_id, principal.owner, settings, _token_budget(settings, payload)
    )
    history = store.context_for(
        session_id,
        owner=principal.owner,
        token_budget=_token_budget(settings, payload),
    )
    wire = _apply_preferences(
        _wire_messages(history, files, principal.owner),
        settings,
        session.system_prompt,
        memories.prompt_block(owner=principal.owner) if settings.auto_memory else "",
        default_prompt_for(config, backend),
        history,
    )
    hypercompressed = _hypercompress(wire, settings, _model_context(config, runner, backend))
    wire = _vision(wire, backend, runner)
    sampling = _effort_settings(settings, payload)
    setup = _tool_setup(config, principal, settings, request, memories, session_id,
                        _code_sandbox(payload, user_message))
    requested_model = (
        backend.model_id if backend.is_hypernix and backend.model_id
        else (payload.model_id or session.model_id or None)
    )

    def _frame(kind: str, **fields: Any) -> bytes:
        return f"data: {json.dumps({'type': kind, **fields})}\n\n".encode()

    # Registered before the first chunk so a Stop that arrives while the
    # model is still thinking has something to find. The id goes out in
    # the start frame: the app can then stop *this* generation rather
    # than "whatever is running in this session", which is the same thing
    # right up until somebody has two devices open.
    active = generations.begin(session_id, principal.owner)
    # Where the person's memories stood before this turn. A model that
    # remembers or forgets something during it moves this, and the
    # `memory` frame after `done` tells the app to sync now rather than
    # whenever somebody next opens the Memories screen.
    memory_before = _memory_head(memories, principal.owner)
    def _events():
        yield _frame(
            "start",
            session_id=session_id,
            user_message_id=user_message.message_id,
            seq=user_message.seq,
            generation_id=active.generation_id,
        )
        collected: list[str] = []
        model_id = requested_model or ""
        finish = ""
        usage: dict[str, Any] = {}
        error: dict[str, Any] | None = None
        cancelled = False
        tool_rounds: list[dict[str, Any]] = []
        # Keep all completed relay calls for this turn. _persist receives
        # this explicitly so persistence cannot depend on an outer closure.
        relay_runs: list[dict[str, Any]] = []
        try:
            if setup is not None:
                # The same tools the non-streamed route offers. Ordinary
                # answers still stream as they arrive; a written tool call
                # is held back rather than shown (toolloop.CallGuard),
                # and each tool the model runs is announced as it ends.
                def ask_stream(messages, tools):
                    return _queued_relay_chat_stream(
                        request=request, config=config, backend=backend, runner=runner,
                        principal=principal, meter=meter,
                        messages=messages, model=requested_model, sampling=sampling,
                        tools=tools, cancelled=lambda: active.cancelled,
                        on_result=relay_runs.append,
                    )

                for kind, value in stream_tool_loop(
                    wire, setup.context, ask_stream=ask_stream, t1=setup.t1,
                    teach_format=_teach_tools(backend), workspace=setup.workspace,
                    cancelled=lambda: active.cancelled,
                ):
                    if kind == "delta":
                        collected.append(value)
                        yield _frame("delta", text=value)
                    elif kind == "tool":
                        yield _frame("tool", tool=value.tool, ok=value.ok,
                                     summary=_tool_summary(value))
                    else:
                        model_id = value["model"] or model_id
                        finish = value["finish_reason"]
                        usage = value["usage"] or {}
                        cancelled = value["cancelled"]
                        tool_rounds = value["rounds"]
                stream = iter(())
            else:
                stream = _queued_relay_chat_stream(
                    request=request, config=config, backend=backend, runner=runner,
                    principal=principal, meter=meter,
                    messages=wire, model=requested_model, sampling=sampling,
                    cancelled=lambda: active.cancelled,
                    on_result=relay_runs.append,
                )
            for chunk in stream:
                # The cooperative half of Stop. Breaking here closes
                # `stream`, which closes the upstream response, which is
                # what actually makes LM Studio stop generating —
                # disconnecting the phone never did, because this
                # generator runs in a threadpool and a thread blocked on
                # a socket read cannot be cancelled.
                if active.cancelled:
                    cancelled = True
                    continue
                model_id = str(chunk.get("model") or model_id)
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") if isinstance(delta, dict) else None
                    if isinstance(piece, str) and piece:
                        collected.append(piece)
                        yield _frame("delta", text=piece)
                    if choice.get("finish_reason"):
                        finish = str(choice["finish_reason"])
        except InterruptedError:
            cancelled = True
            finish = "cancelled"
        except LMStudioError as exc:
            error = exc.to_dict()
            yield _frame("error", error=error)
        except T1APIError as exc:
            error = {"code": exc.code.value, "message": exc.message, "details": exc.details}
            yield _frame("error", error=error)
        except GeneratorExit:
            # The phone closed the connection (backgrounded, tunnel
            # dropped). Signal the worker too: it owns the upstream
            # chat_stream generator and will close it between chunks.
            active.cancel_event.set()
            generations.finish(active.generation_id)
            gone = _persist(
                collected, model_id, finish or "disconnected", usage,
                truncated=True, relay_runs=relay_runs,
            )
            # Nobody is listening for a model-written title any more; the
            # first-line one costs nothing.
            store.autotitle(session_id, owner=principal.owner)
            # The case a notification exists for: the app went away mid-reply.
            _notify_reply(request, principal.owner, session_id, None, gone, model_id,
                          error="the app disconnected before the reply finished")
            raise
        finally:
            generations.finish(active.generation_id)

        if active.cancelled:
            cancelled = True
        if cancelled:
            finish = "cancelled"
        message = _persist(
            collected, model_id, finish, usage, truncated=bool(error) or cancelled,
            relay_runs=relay_runs, tool_rounds=tool_rounds, error=error,
        )
        yield _frame(
            "done",
            message_id=message.message_id,
            seq=message.seq,
            model_id=model_id,
            finish_reason=finish,
            # So the app can say "stopped" rather than showing a reply
            # that simply ends, which reads as the model failing.
            cancelled=cancelled,
            input_tokens=message.input_tokens,
            output_tokens=message.output_tokens,
        )
        memory_after = _memory_head(memories, principal.owner)
        if memory_after > memory_before:
            yield _frame("memory", cursor=memory_after)
        # After `done`, so the reply is never held up by naming the chat.
        # An app that stops reading at `done` still gets the title on its
        # next session list; one that reads on gets it now.
        if hypercompressed:
            yield _frame("hypercompressed", **hypercompressed)
        if compacted:
            yield _frame("compacted", messages=compacted.get("messages_compacted", 0),
                         summary_message_id=compacted.get("summary_message_id", ""))
        title = None
        try:
            title = _title_session(store, session_id, principal.owner, settings, bridge,
                                   model_id or requested_model)
            yield _frame("title", title=title)
        except Exception:  # noqa: BLE001 - a title never fails a chat
            logger.debug("hyperlink: titling %s failed", session_id, exc_info=True)
            store.autotitle(session_id, owner=principal.owner)
        if not cancelled:
            # Stopped by the person: they were looking, so no notification.
            _notify_reply(request, principal.owner, session_id, title, message, model_id,
                          error=str((error or {}).get("message", "")))
        yield b"data: [DONE]\n\n"

    def _persist(
        pieces: list[str], model_id: str, finish: str, usage: dict[str, Any], *, truncated: bool,
        relay_runs: list[dict[str, Any]],
        tool_rounds: list[dict[str, Any]] | None = None, error: dict[str, Any] | None = None,
    ) -> ChatMessage:
        if relay_runs:
            usage = _relay_usage_totals(relay_runs)
        message = store.append(
            session_id,
            role="assistant",
            content="".join(pieces),
            owner=principal.owner,
            model_id=model_id,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            metadata={
                "finish_reason": finish,
                "backend": backend.name,
                "base_url": bridge.base_url,
                "truncated": truncated,
                "streamed": True,
                "relay": relay_runs,
                **({"tool_rounds": tool_rounds} if tool_rounds else {}),
                **({"documents": _documents(tool_rounds)} if _documents(tool_rounds) else {}),
                **({"compacted_before": compacted.get("messages_compacted", 0)} if compacted else {}),
                **({"hypercompressed": hypercompressed} if hypercompressed else {}),
                # Why the reply stopped, so a client that redraws from the
                # server's copy, or opens the chat later, can say so rather
                # than show an empty reply (0.72.6.post2).
                **({"error": {"code": str(error.get("code", "")),
                              "message": str(error.get("message", ""))}} if error else {}),
            },
        )
        return message

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Request-Id": request_id,
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/sessions/{session_id}/chat/stop", response_model=GenerationStopResponse)
def stop_generation(
    session_id: str,
    generation_id: str | None = Query(default=None),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    generations: GenerationRegistry = Depends(get_generation_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenerationStopResponse:
    """Stop a streamed reply that is still being generated.

    Before this, Stop cancelled the client's read and nothing else: LM
    Studio kept generating into a socket nobody was reading, for the full
    length of the answer, on the GPU the person had just asked to stop
    using.

    Stopping nothing is a success, not an error. The model finishing a
    quarter-second before the Stop arrives is the common race, and the
    person got what they asked for either way — turning that into a 404
    would put an error on screen for a button that worked.

    Owner-scoped: a caller can only stop their own generations, so a
    guessed session id reaches nothing.
    """
    _require_enabled(config)
    stopped = generations.cancel(
        owner=principal.owner,
        session_id=session_id,
        generation_id=generation_id,
        by=principal.label,
    )
    return GenerationStopResponse(
        stopped=stopped, count=len(stopped), request_id=request_id
    )


# ---------------------------------------------------------------------------
# Shell (0.72.5.post16) — off unless the server's operator turns it on
# ---------------------------------------------------------------------------


@router.get("/shell")
def shell_status(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
) -> dict[str, Any]:
    """Whether this server accepts shell commands, so the app can say why not."""
    _require_enabled(config)
    from ...hyperlink.shell import shell_root

    enabled = bool(getattr(config, "hyperlink_shell", False))
    return {
        "enabled": enabled,
        "timeout_seconds": float(getattr(config, "hyperlink_shell_timeout", 60.0)),
        # Where commands may start. Only said when the shell is on: a
        # server that refuses commands has no reason to name a path.
        "root": shell_root() if enabled else "",
        "how_to_enable": "set T1_HYPERLINK_SHELL=1 in the server's .env and restart it",
    }


@router.post("/shell")
def run_shell(
    request_body: dict[str, Any],
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    audit=Depends(get_audit_log),
    request_id: str = Depends(get_request_id),
) -> dict[str, Any]:
    """Run one command on this machine and return its output."""
    _require_enabled(config)
    if not getattr(config, "hyperlink_shell", False):
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            "The shell is off on this server. Its operator can turn it on with "
            "T1_HYPERLINK_SHELL=1.",
            http_status=403,
        )
    from ...hyperlink.shell import run_command

    command = str(request_body.get("command") or "")
    cwd = request_body.get("cwd") or None
    actor = principal.device_id or principal.owner or "keyless"
    # Recorded before it runs, so a command that takes the server down is
    # still in the log.
    try:
        audit.record(
            "hyperlink.shell", category=AuditCategory.ADMIN, outcome=AuditOutcome.SUCCESS,
            actor_key_id=actor, request_id=request_id, resource_type="shell",
            details={"command": command[:500], "cwd": str(cwd or "")},
        )
    except Exception:  # noqa: BLE001 - the log line in run_command still records it
        logger.debug("hyperlink: audit record for shell failed", exc_info=True)
    try:
        result = run_command(
            command, cwd=str(cwd) if cwd else None,
            timeout=float(getattr(config, "hyperlink_shell_timeout", 60.0)), actor=actor,
        )
    except ValueError as exc:
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, str(exc)) from exc
    return {**result.to_dict(), "request_id": request_id}


@router.get("/hardware", response_model=HardwareResponse)
def server_hardware(
    principal: HyperLinkPrincipal = Depends(require_hyperlink_operator),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> HardwareResponse:
    """What this machine is doing: CPU, memory, swap, disks, GPUs.

    The question it answers is "is the server busy, or is my model just
    slow?", which from six hundred miles away cannot be answered any
    other way. The dashboards have sampled all of this for releases; this
    is the same sampling with no terminal attached.

    Admin or partial admin — it is a description of somebody's hardware,
    so an ordinary read-only token is not enough.
    """
    _require_enabled(config)
    from ...system.hardware import snapshot

    paths = ["/"]
    models_dir = config.hf_download_dir
    if models_dir:
        paths.append(str(models_dir))
    data = snapshot(disk_paths=[p for p in paths if Path(p).exists()]).to_dict()
    return HardwareResponse(**data, request_id=request_id)


def _preferences_reply(settings, notes: list[str], request_id: str) -> PreferencesResponse:
    from ...hyperlink.preferences import (
        CONTEXT_CEILING,
        CONTEXT_FLOOR,
        EFFORT_LEVELS,
        MAX_SYSTEM_PROMPT,
    )

    return PreferencesResponse(
        preferences=settings.to_dict(),
        effort_levels=list(EFFORT_LEVELS),
        context_floor=CONTEXT_FLOOR,
        context_ceiling=CONTEXT_CEILING,
        max_system_prompt=MAX_SYSTEM_PROMPT,
        notes=notes,
        request_id=request_id,
    )


@router.get("/models/loaded", response_model=LoadedModelsResponse)
def list_loaded_models(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> LoadedModelsResponse:
    """Every model loaded right now, on the runner and in LM Studio.

    With more than one, the app shows them in the Models tab and in the
    chat's model menu, and a message goes to the one picked (its
    ``model_id`` on the chat request, or the session's). ``default`` is
    the one that answers when nobody picks.
    """
    _require_enabled(config)
    from ...hyperlink.inference import loaded_models

    rows = loaded_models(config, runner)
    default = next((r["model_id"] for r in rows if r.get("default")), "")
    return LoadedModelsResponse(models=rows, default=default, request_id=request_id)


@router.get("/backends", response_model=BackendsResponse)
def list_backends(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> BackendsResponse:
    """What could answer a message, and what would answer one now.

    Worth its own endpoint because the two failures look the same from
    the app and need opposite fixes: "this server has no models" is
    solved by downloading one, and "a model is loaded but nothing is
    serving it" is solved by turning something on. A single empty list
    could not tell them apart.
    """
    _require_enabled(config)
    from ...hyperlink.inference import BackendUnavailable, describe_backends, resolve_backend

    rows = describe_backends(config, runner)
    try:
        active = resolve_backend(config, runner).name
    except BackendUnavailable:
        active = ""
    return BackendsResponse(backends=rows, active=active, request_id=request_id)


@router.get("/preferences", response_model=PreferencesResponse)
def read_preferences(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PreferencesResponse:
    """This person's settings, and the bounds the server will accept.

    The limits come back with the values so the app does not carry its
    own copy of a list the server owns — an effort level the phone
    offers and the server rejects is a settings screen that cannot save,
    and the phone has no way to know which levels this build has.
    """
    _require_enabled(config)
    return _preferences_reply(
        preferences.get(owner=principal.owner), [], request_id
    )


@router.patch("/preferences", response_model=PreferencesResponse)
def write_preferences(
    payload: PreferencesRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PreferencesResponse:
    """Change some settings. Unsent fields are left alone.

    ``notes`` names every clamp that was applied — a context maximum of
    four million is not a preference, it is a number that makes every
    reply fail two minutes later and somewhere unrelated, so it is
    lowered and *said*.
    """
    _require_enabled(config)
    changes = {
        name: value
        for name, value in payload.model_dump().items()
        if value is not None
    }
    settings, notes = preferences.save(owner=principal.owner, **changes)
    return _preferences_reply(settings, notes, request_id)


@router.post("/preferences/reset", response_model=PreferencesResponse)
def reset_preferences(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    preferences=Depends(get_preference_store),
    runner=Depends(get_runner),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PreferencesResponse:
    """Back to the defaults."""
    _require_enabled(config)
    preferences.reset(owner=principal.owner)
    return _preferences_reply(
        preferences.get(owner=principal.owner), ["Settings reset."], request_id
    )


@router.get("/upgrade", response_model=UpgradeResponse)
def server_upgrade(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> UpgradeResponse:
    """What is installed here, and the exact commands to update it.

    Readable by any HyperLink caller, and deliberately so: "which
    version is this server running, and how do I move it" is the
    question behind most of the confusing behaviour people report, and
    making it an admin secret means the person who needs the answer
    cannot get it.

    Nothing here runs anything. The commands are text to copy — which is
    the right shape for this: updating the package under a running
    server is a decision with a restart attached, and a phone button
    that did it silently would be a phone button that takes a machine
    down mid-conversation.

    Every command names the interpreter this server is running under.
    On a machine with a system Python, a pyenv and the service's own
    venv, a bare ``pip install -U hypernix`` upgrades whichever comes
    first on the path, prints success, and leaves the server on the
    version it started with.
    """
    _require_enabled(config)
    from ..upgrade import plan

    prepared = plan()
    return UpgradeResponse(
        installation=prepared.installation.to_dict(),
        commands=[command.to_dict() for command in prepared.commands],
        warnings=list(prepared.warnings),
        request_id=request_id,
    )


@router.get("/uptime", response_model=UptimeResponse)
def server_uptime(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> UptimeResponse:
    """How long the server, and the machine under it, have been up.

    Any HyperLink caller: this is not a description of the hardware, it
    is the answer to "why did my session vanish". A process uptime of
    four minutes explains that better than anything else the app could
    show.
    """
    _require_enabled(config)
    from ...system.hardware import process_uptime_seconds, uptime_seconds

    process = process_uptime_seconds()
    return UptimeResponse(
        process_uptime_seconds=round(process, 2),
        machine_uptime_seconds=uptime_seconds(),
        started_at=time.time() - process,
        server_name=config.server_name or "",
        t1_version=T1_VERSION.short,
        request_id=request_id,
    )


@router.get("/generations", response_model=GenerationListResponse)
def list_generations(
    session_id: str | None = Query(default=None),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    generations: GenerationRegistry = Depends(get_generation_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenerationListResponse:
    """What is generating right now, for this caller.

    What lets a phone coming back from the background tell "still
    running, reattach" from "finished while you were away, reload" —
    which it currently cannot, and guesses.
    """
    _require_enabled(config)
    active = generations.active(owner=principal.owner, session_id=session_id)
    return GenerationListResponse(
        generations=[record.to_dict() for record in active],
        count=len(active),
        request_id=request_id,
    )


def _extract_reply(envelope: dict[str, Any]) -> tuple[str, str]:
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return "", ""
    first = choices[0]
    message = first.get("message") or {}
    raw = message.get("content") if isinstance(message, dict) else ""
    if isinstance(raw, list):
        raw = "".join(
            str(p.get("text", "")) for p in raw if isinstance(p, dict) and p.get("type") == "text"
        )
    return (raw if isinstance(raw, str) else ""), str(first.get("finish_reason") or "")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


@router.post("/files", response_model=AttachmentResponse)
async def upload_file(
    file: UploadFile = File(...),
    session_id: str = Form(default=""),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> AttachmentResponse:
    """Upload one image, document or source file.

    The size limit is checked against the bytes actually read, not
    against ``Content-Length``: the header is client-supplied, and a
    limit enforced on a number the client chose is not a limit. Reading
    is capped at one byte over the limit so an oversized upload is
    rejected without buffering all of it.
    """
    limit = config.hyperlink_max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            f"{file.filename or 'file'} exceeds the {limit}-byte upload limit for this server",
            http_status=413,
        )
    filename = file.filename or "upload"
    declared = file.content_type or ""
    metadata: dict[str, Any] | None = None
    if getattr(config, "hyperlink_image_compress", True):
        # Images become WebP (SVG stays SVG, sanitized) before they are
        # stored: smaller over cellular, no GPS in the EXIF, and a size a
        # vision model takes. Off the event loop -- a 48-megapixel photo
        # is a second of CPU.
        from starlette.concurrency import run_in_threadpool

        from ...hyperlink.imagecodec import compress

        converted = await run_in_threadpool(compress, data, filename, declared=declared)
        if converted is not None:
            data, filename, declared = converted.data, converted.filename, converted.content_type
            metadata = {"image": converted.metadata()}
    record = store.put(
        data,
        filename=filename,
        owner=principal.owner,
        device_id=principal.device_id,
        session_id=session_id,
        declared_type=declared,
        metadata=metadata,
    )
    return AttachmentResponse(file=AttachmentSummary(**record.to_dict()), request_id=request_id)


@router.post("/files/document", response_model=DocumentResponse)
def create_document(
    payload: DocumentCreateRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DocumentResponse:
    """Keep a document a model wrote as a file the person can download.

    What the ``create_document`` tool calls when somebody asks for "a
    Markdown file I can download". It lands in the same per-owner store
    as uploads, so it is listed under Files and downloaded the same way.
    """
    _require_enabled(config)
    import re as _re

    markdown = payload.format == "markdown"
    stem = payload.filename or payload.title or "document"
    stem = _re.sub(r"[^A-Za-z0-9._ -]+", "", stem).strip(" .")[:120] or "document"
    if "." not in stem.rsplit("/", 1)[-1]:
        stem += ".md" if markdown else ".txt"
    content = payload.content
    if markdown and payload.title and not content.lstrip().startswith("#"):
        content = f"# {payload.title.strip()}\n\n{content}"
    record = store.put(
        content.encode("utf-8"), filename=stem, owner=principal.owner,
        device_id=principal.device_id, session_id=payload.session_id,
        declared_type="text/markdown" if markdown else "text/plain",
        metadata={"document": {"title": payload.title, "format": payload.format, "written_by": "model"}},
    )
    return DocumentResponse(
        file=AttachmentSummary(**record.to_dict()),
        download_path=f"/hyperlink/files/{record.file_id}", request_id=request_id,
    )


@router.post("/datasets/preview")
def preview_dataset(
    pick: DatasetPick,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict[str, Any]:
    """Exactly what the model would be given for this part of a dataset
    (0.72.8a3): the text, the rows shown and in the file, the columns.
    Send the same object in a message's ``datasets`` to give it to the model."""
    from ...hyperlink import datasets as ds

    _require_enabled(config)
    record = store.get(pick.file_id, owner=principal.owner)
    try:
        selection = pick.model_dump(exclude={"file_id"})
        part = ds.excerpt(store.path_for(pick.file_id, owner=principal.owner), selection, name=record.filename)
    except (ds.DatasetError, OSError, ValueError) as exc:
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, str(exc), http_status=400) from exc
    return {**part.to_dict(), "file_id": pick.file_id, "request_id": request_id}


@router.get("/files", response_model=AttachmentListResponse)
def list_attachments(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> AttachmentListResponse:
    _require_enabled(config)
    records = store.list_files(owner=principal.owner, session_id=session_id, limit=limit)
    return AttachmentListResponse(
        files=[AttachmentSummary(**r.to_dict()) for r in records],
        count=len(records),
        total_bytes=store.usage_bytes(owner=principal.owner),
        request_id=request_id,
    )


def _attachment_header(filename: str) -> str:
    """``Content-Disposition`` for any name: headers are Latin-1, so a name
    outside ASCII goes in RFC 5987's ``filename*`` beside a plain fallback."""
    plain = "".join(c if " " <= c <= "~" and c not in '"\\' else "_" for c in filename)
    header = f'attachment; filename="{plain}"'
    if plain != filename:
        header += f"; filename*=UTF-8''{quote(filename, safe='', errors='replace')}"
    return header


@router.get("/files/{file_id}")
def download_file(
    file_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
) -> Response:
    """The raw bytes.

    ``Content-Disposition: attachment`` and ``X-Content-Type-Options:
    nosniff`` on every response, including images: this server may be
    reached from a WKWebView, and a stored file that renders inline as
    HTML in the app's own origin would be stored XSS.
    """
    _require_enabled(config)
    record = store.get(file_id, owner=principal.owner)
    return Response(
        content=store.read(file_id, owner=principal.owner),
        media_type=record.content_type,
        headers={
            "Content-Disposition": _attachment_header(record.filename),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=31536000, immutable",
        },
    )


@router.delete("/files/{file_id}", response_model=GenericOkResponse)
def delete_file(
    file_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: AttachmentStore = Depends(get_attachment_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenericOkResponse:
    _require_enabled(config)
    store.delete(file_id, owner=principal.owner)
    return GenericOkResponse(ok=True, detail="Attachment deleted", request_id=request_id)


# ---------------------------------------------------------------------------
# Hugging Face resolution
# ---------------------------------------------------------------------------


@router.post("/models/resolve", response_model=HFResolveResponse)
def resolve_model_link(
    payload: HFResolveRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> HFResolveResponse:
    """Turn a model page and/or a direct file link into a download plan.

    Resolution happens on the *server* rather than in the app for two
    reasons: the server may hold an ``HF_TOKEN`` for gated repositories,
    and the plan is what the server will act on when the download is
    started, so having the app compute one and send it over would mean
    trusting a client-supplied URL list.
    """
    _require_enabled(config)
    if payload.prefer not in ("strict", "file", "page"):
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR, "prefer must be one of: strict, file, page"
        )
    try:
        resolved = hf_resolve(
            payload.page_url,
            payload.file_url,
            prefer=payload.prefer,
            token=config.hf_token,
            include_vision=payload.include_vision,
            offline=payload.offline,
        )
    except HFResolveError as exc:
        status = {
            "repo_conflict": 409,
            "no_repo": 404,
            "file_not_found": 404,
            "no_gguf": 404,
            "offline": 503,
        }.get(exc.code, 400)
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR if status == 400 else T1ErrorCode.NOT_FOUND,
            str(exc),
            details=exc.to_dict(),
            http_status=status,
        ) from exc

    data = resolved.to_dict()
    return HFResolveResponse(
        **{k: v for k, v in data.items() if k != "files"},
        files=[HFFile(**f) for f in data["files"]],
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Hugging Face downloads
# ---------------------------------------------------------------------------


@router.post("/models/download", response_model=HFDownloadResponse)
def download_model(
    payload: HFDownloadRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
    jobs=Depends(get_job_queue),
) -> HFDownloadResponse:
    """Start downloading a model onto the **server**, not the phone.

    Queued as a job rather than run inline for the obvious reason: a
    70B download is not going to finish inside an HTTP request, and a
    phone that backgrounds mid-transfer must not cancel it. The response
    carries a job id; progress arrives over the live-stream channel and
    through ``GET /jobs/{id}``.

    The model lands on the machine with the GPU because that is the
    machine that will run it. Pulling gigabytes onto a phone to send them
    back would be the wrong direction on every axis.
    """
    _require_enabled(config)
    if not config.hf_downloads_enabled:
        raise T1APIError(
            T1ErrorCode.NOT_SUPPORTED,
            "Model downloads are disabled on this server (T1_HF_DOWNLOADS_ENABLED=0).",
            http_status=501,
        )
    if "write" not in principal.scopes:
        raise T1APIError(
            T1ErrorCode.AUTH_INSUFFICIENT_SCOPE,
            "Downloading a model writes to this server's disk and needs a write scope.",
            http_status=403,
        )
    if not payload.repo_id and not (payload.page_url or payload.file_url):
        raise T1APIError(
            T1ErrorCode.VALIDATION_ERROR,
            "Give a repo_id, or a page_url/file_url to resolve first.",
        )

    # Resolve links to a concrete file list, so the job records exactly
    # what it is going to fetch rather than deciding later.
    repo_id, revision, filenames = payload.repo_id, payload.revision, list(payload.filenames)
    if not repo_id:
        try:
            resolved = hf_resolve(
                payload.page_url, payload.file_url,
                prefer=payload.prefer, token=config.hf_token,
            )
        except HFResolveError as exc:
            raise T1APIError(
                T1ErrorCode.VALIDATION_ERROR, str(exc), details=exc.to_dict(), http_status=400
            ) from exc
        repo_id, revision = resolved.repo_id, resolved.revision
        filenames = [f.filename for f in resolved.files]

    queued = jobs.submit(
        "hf_download",
        payload={
            "repo_id": repo_id,
            "revision": revision or "main",
            "filenames": filenames,
            "kind": payload.kind,
            "directory": str(config.hf_download_dir or ""),
        },
        created_by=principal.owner,
    )
    return HFDownloadResponse(
        job_id=queued.job_id,
        repo_id=repo_id,
        revision=revision or "main",
        filenames=filenames,
        kind=payload.kind,
        request_id=request_id,
    )


@router.get("/models/downloaded", response_model=DownloadedModelsResponse)
def list_downloaded(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> DownloadedModelsResponse:
    """What is already on this server's disk."""
    _require_enabled(config)
    from ...system.linkwalk import link_target, walk_files

    root = Path(config.hf_download_dir or (Path.home() / ".hypernix" / "models"))
    models: list[dict[str, Any]] = []
    if root.exists():
        for entry in sorted(root.iterdir()):
            if entry.name.startswith("."):
                continue
            linked_to = link_target(entry) if entry.is_symlink() else ""
            if linked_to and not entry.exists():
                models.append({
                    "name": entry.name, "path": str(entry), "linked_to": linked_to,
                    "broken": True, "file_count": 0, "total_bytes": 0,
                    "has_gguf": False, "incomplete_files": [],
                })
                continue
            if entry.is_dir():
                # Through symlinked folders: rglob does not follow them,
                # so a model linked in from another disk read as empty.
                every = list(walk_files(entry))
            elif entry.suffix.lower() == ".gguf":
                every = [entry]          # a GGUF (or a link to one) at the top
            else:
                continue
            files = [f for f in every if not f.name.endswith(".part")]
            partial = [f for f in every if f.name.endswith(".part")]
            models.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "linked_to": linked_to,
                    "broken": False,
                    "file_count": len(files),
                    "total_bytes": sum(f.stat().st_size for f in files),
                    "has_gguf": any(f.suffix.lower() == ".gguf" for f in files),
                    # An in-flight or abandoned download is worth showing:
                    # "why is this model not loading" is usually this.
                    "incomplete_files": [f.name for f in partial],
                }
            )
    return DownloadedModelsResponse(
        models=models, count=len(models), directory=str(root), request_id=request_id
    )


def _link_error(exc: Exception) -> T1APIError:
    conflict = bool(getattr(exc, "conflict", False))
    missing = bool(getattr(exc, "missing", False))
    return T1APIError(
        T1ErrorCode.CONFLICT if conflict else
        T1ErrorCode.NOT_FOUND if missing else T1ErrorCode.VALIDATION_ERROR,
        str(exc),
        http_status=409 if conflict else 404 if missing else 400,
    )


def _links_dir(config: T1APIConfig) -> Path:
    """The folder the model picker reads: where a link has to go."""
    from ...hyperlink.catalogue import DEFAULT_LOCAL_DIR
    from ..modelsync import serving_dir

    return serving_dir(config) or DEFAULT_LOCAL_DIR


@router.post("/models/link", response_model=ModelLinkResponse)
def link_model_route(
    payload: ModelLinkRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> ModelLinkResponse:
    """List a model that is already on the server, by symlinking it in.

    Admin only: the caller names a path on the server's disk, and while
    only a .gguf or a model folder is accepted, choosing what the server
    reads from where is the operator's call. The link goes in the folder
    the model picker reads, so the model is loadable at once.
    """
    _require_enabled(config)
    require_hyperlink_admin(principal)
    from ...hyperlink.modellinks import ModelLinkError, link_model, link_roots
    from ..modelsync import source_for

    # With T1_MODEL_SYNC on, everything in the sync source is linked in
    # already -- and a second link into it would be pruned by the next
    # sync as one the mirror did not make. link_model checks that, on the
    # path it has resolved and bounded; nothing here touches the raw path.
    mirrored = source_for(config) if getattr(config, "model_sync", False) else None
    try:
        made = link_model(payload.path, _links_dir(config), payload.name,
                          roots=link_roots(getattr(config, "model_link_roots", "") or ""),
                          mirrored=mirrored)
    except ModelLinkError as exc:
        raise _link_error(exc) from exc
    return ModelLinkResponse(**made, request_id=request_id)


@router.delete("/models/link/{name}", response_model=ModelLinkResponse)
def unlink_model_route(
    name: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> ModelLinkResponse:
    """Remove a model link. Only ever a link: never the model it points at."""
    _require_enabled(config)
    require_hyperlink_admin(principal)
    from ...hyperlink.modellinks import ModelLinkError, unlink_model

    try:
        removed = unlink_model(name, _links_dir(config))
    except ModelLinkError as exc:
        raise _link_error(exc) from exc
    return ModelLinkResponse(**removed, request_id=request_id)


@router.get("/models", response_model=ModelCatalogueResponse)
def model_catalogue(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    registry: ModelRegistry = Depends(get_registry),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> ModelCatalogueResponse:
    """Everything runnable here: the registry, LM Studio, and the disk.

    The app used to ask `/bridge/lmstudio/models` and nothing else, so a
    server without LM Studio had an empty model picker however many GGUFs
    were sitting in ~/.hypernix/models, and `hypernix-t1 index` wrote a
    registry the phone never saw.

    Reachable by a device token, a T2S key, or keylessly on a trusted
    network — the same principal every other HyperLink route takes. It is
    a read of what exists; loading one is a separate, gated decision.
    """
    _require_enabled(config)

    bridge = None
    if getattr(config, "lmstudio_enabled", False):
        from .bridge import _bridge_for

        bridge = _bridge_for(config)
        # T1_LMSTUDIO_TIMEOUT is for generating (300 s by default). A list
        # is answered at once or not at all, and the picker waits on it.
        bridge.timeout = min(bridge.timeout, 5.0)

    from ..modelsync import serving_dir

    catalogue = collect(
        registry=registry,
        bridge=bridge,
        local_dir=serving_dir(config),
    )
    data = catalogue.to_dict()
    return ModelCatalogueResponse(
        models=data["models"],
        count=data["count"],
        sources=data["sources"],
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# Catching up (0.72.4.post9)
# ---------------------------------------------------------------------------
#
# A phone loses the route mid-request, is suspended by the OS in the
# middle of a POST, and comes back hours later on a different network.
# Polling GET /sessions tells it the current state of everything, which
# costs a cellular download of conversations it already has and still
# does not reveal that a session was *deleted* -- an absence cannot be
# diffed against a list you no longer trust.


@router.get("/sync", response_model=SyncPageResponse)
def sync_changes(
    cursor: int = Query(default=0, ge=0, le=_MAX_ROW),
    limit: int = Query(default=100, ge=1, le=500),
    session_id: str | None = Query(default=None),
    entities: str | None = Query(
        default=None, description="Comma-separated: session,message,device,attachment"
    ),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: SyncStore = Depends(get_sync_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SyncPageResponse:
    _require_enabled(config)
    wanted = (
        [e.strip() for e in entities.split(",") if e.strip()] if entities else None
    )
    page = store.since(
        cursor, owner=principal.owner, limit=limit,
        session_id=session_id, entities=wanted,
    )
    return SyncPageResponse(
        changes=[SyncChange(**c.to_dict()) for c in page.changes],
        cursor=page.cursor,
        more=page.more,
        resync_required=page.resync_required,
        head=store.head(owner=principal.owner),
        request_id=request_id,
    )


@router.post("/sync/claim", response_model=SyncClaimResponse)
def claim_client_message(
    payload: SyncClaimRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: SyncStore = Depends(get_sync_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SyncClaimResponse:
    """Claim an idempotency key before sending a turn.

    The phone cannot tell "the server never saw it" from "the server saw
    it and the reply was lost", so it retries -- and produces two
    identical messages and two replies, one of which cost real tokens
    for nothing. A key minted before the first attempt and reused on
    every retry makes the second attempt return the first one's answer.

    Scoped to the calling device, so two phones cannot collide.
    """
    _require_enabled(config)
    claim = store.claim(
        device_id=principal.device_id or principal.owner,
        client_msg_id=payload.client_msg_id,
        owner=principal.owner,
    )
    return SyncClaimResponse(**claim.to_dict(), request_id=request_id)


# ---------------------------------------------------------------------------
# Push notifications (0.72.4.post9)
# ---------------------------------------------------------------------------


@router.post("/push", response_model=PushRegistrationResponse)
def register_push(
    payload: PushRegisterRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: NotificationStore = Depends(get_notification_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PushRegistrationResponse:
    """Register this device's APNs token.

    Re-registering the same token updates rather than duplicates: iOS
    hands the app a token on every launch, and a row per launch would
    send every notification once per day the app had been opened.

    The response carries a fingerprint, never the token.
    """
    _require_enabled(config)
    registration = store.register(
        device_id=principal.device_id or principal.owner,
        owner=principal.owner,
        token=payload.token,
        platform=payload.platform,
        bundle_id=payload.bundle_id,
        environment=payload.environment,
        events=payload.events,
    )
    return PushRegistrationResponse(
        registration=PushRegistrationSummary(**registration.to_dict()),
        request_id=request_id,
    )


@router.get("/push", response_model=PushRegistrationListResponse)
def list_push(
    include_disabled: bool = Query(default=False),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: NotificationStore = Depends(get_notification_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PushRegistrationListResponse:
    _require_enabled(config)
    registrations = store.list_registrations(
        owner=principal.owner, include_disabled=include_disabled
    )
    return PushRegistrationListResponse(
        registrations=[PushRegistrationSummary(**r.to_dict()) for r in registrations],
        count=len(registrations),
        pending=store.pending_count(owner=principal.owner),
        request_id=request_id,
    )


@router.patch("/push/{registration_id}", response_model=PushRegistrationResponse)
def set_push_events(
    registration_id: str,
    payload: PushEventsRequest,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: NotificationStore = Depends(get_notification_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> PushRegistrationResponse:
    _require_enabled(config)
    _require_own_registration(store, registration_id, principal)
    registration = store.set_events(registration_id, payload.events)
    return PushRegistrationResponse(
        registration=PushRegistrationSummary(**registration.to_dict()),
        request_id=request_id,
    )


@router.delete("/push/{registration_id}", response_model=GenericOkResponse)
def unregister_push(
    registration_id: str,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    store: NotificationStore = Depends(get_notification_store),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> GenericOkResponse:
    _require_enabled(config)
    _require_own_registration(store, registration_id, principal)
    store.unregister(registration_id)
    return GenericOkResponse(ok=True, request_id=request_id)


@router.get("/push/events", response_model=dict)
def list_push_events(
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict:
    """What a device may subscribe to.

    Served rather than hard-coded in the app, so a server that gains an
    event kind does not need the client updated to offer it.
    """
    _require_enabled(config)
    return {"events": sorted(EventKind.ALL), "request_id": request_id}


def _require_own_registration(
    store: NotificationStore, registration_id: str, principal: HyperLinkPrincipal
) -> None:
    """A registration belongs to its owner.

    Without this, knowing a registration id -- which is not a secret --
    would let any authenticated device silence or delete another
    device's notifications. Checked before every mutation rather than
    trusted from the path.
    """
    registration = store.get_registration(registration_id)
    if registration.owner != principal.owner:
        # Not found, not forbidden: confirming the id exists tells an
        # unauthorised caller something they should not learn.
        raise T1APIError(
            T1ErrorCode.NOT_FOUND, f"No push registration {registration_id!r}"
        )


# ---------------------------------------------------------------------------
# Notifications (0.73.3): the feed every client can read (hyperlink.inbox)
# ---------------------------------------------------------------------------


@router.get("/notifications", response_model=dict)
def list_notifications(
    request: Request,
    after: int = Query(default=0, ge=0, le=_MAX_ROW),
    limit: int = Query(default=50, ge=1, le=200),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict:
    """What happened since *after*: finished chat replies, new releases.

    ``latest`` is the newest ``seq``; pass it back as ``after`` to get
    only what is new. ``unread`` counts what has not been marked read.
    """
    _require_enabled(config)
    items, unread, latest = request.app.state.t1_inbox.list(principal.owner, after=after, limit=limit)
    return {"notifications": [i.to_dict() for i in items], "unread": unread, "latest": latest,
            "request_id": request_id}


@router.post("/notifications/read", response_model=dict)
def read_notifications(
    request: Request,
    body: dict | None = None,
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> dict:
    """Mark notifications read, up to ``upto`` (default: all of them)."""
    _require_enabled(config)
    upto = (body or {}).get("upto")
    if upto is not None and (not isinstance(upto, int) or isinstance(upto, bool) or not 0 <= upto <= _MAX_ROW):
        raise T1APIError(T1ErrorCode.VALIDATION_ERROR, "upto is a non-negative integer")
    marker = request.app.state.t1_inbox.mark_read(principal.owner, upto)
    return {"read_seq": marker, "request_id": request_id}


# ---------------------------------------------------------------------------
# Search (0.72.4.post9)
# ---------------------------------------------------------------------------


@router.get("/search", response_model=SearchResponse)
def search_history(
    q: str = Query(min_length=1, max_length=500),
    limit: int = Query(default=25, ge=1, le=200),
    session_id: str | None = Query(default=None),
    include_archived: bool = Query(default=False),
    roles: str | None = Query(default=None, description="Comma-separated"),
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
    index: SearchIndex = Depends(get_search_index),
    config: T1APIConfig = Depends(get_config),
    request_id: str = Depends(get_request_id),
) -> SearchResponse:
    """Search this owner's sessions and messages.

    Matching is done in Python over a bounded, SQL-narrowed candidate
    set rather than with FTS5, because the T1 API runs on SQLite *or*
    PostgreSQL. That also buys Unicode-correct case folding -- `LIKE` is
    case-insensitive for ASCII only, so it does not match "straße" for
    "STRASSE" -- and makes a query containing `%` a search for a percent
    sign rather than a request for every row.
    """
    _require_enabled(config)
    wanted = [r.strip() for r in roles.split(",") if r.strip()] if roles else None
    results = index.search(
        q, owner=principal.owner, limit=limit, session_id=session_id,
        include_archived=include_archived, roles=wanted,
    )
    return SearchResponse(
        hits=[SearchHit(**h.to_dict()) for h in results.hits],
        scanned=results.scanned,
        capped=results.capped,
        terms=results.terms,
        request_id=request_id,
    )


__all__ = ["router"]
