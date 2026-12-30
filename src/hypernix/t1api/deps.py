"""t1api.deps — FastAPI ``Depends()`` wiring.

Everything a route needs (auth service, registry, usage meter, config) is
attached to ``app.state`` in :func:`t1api.app.create_app` and pulled back
out here via ``Request.app.state``. This keeps the app embeddable — a
caller mounting the T1 router into an existing FastAPI app just needs to
set the same ``app.state`` attributes, no global singletons involved.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Header, Request

from ..security.t2keys import looks_like_t2
from .auth import AuthContext, T1AuthService
from .config import T1APIConfig
from .errors import T1APIError, T1ErrorCode
from .registry import ModelRegistry
from .usage import UsageMeter


def new_request_id() -> str:
    return uuid.uuid4().hex


def get_request_id(request: Request) -> str:
    """Every response includes a unique request ID — set once per request
    by the request-ID middleware and reused here so logs and the response
    body agree."""
    rid = getattr(request.state, "request_id", None)
    if rid is None:
        rid = new_request_id()
        request.state.request_id = rid
    return rid


def get_auth_service(request: Request) -> T1AuthService:
    return request.app.state.t1_auth_service


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.t1_registry


def get_usage_meter(request: Request) -> UsageMeter:
    return request.app.state.t1_usage_meter


def get_config(request: Request) -> T1APIConfig:
    return request.app.state.t1_config


def get_routing_engine(request: Request):
    return request.app.state.t1_routing_engine


def get_server_registry(request: Request):
    return request.app.state.t1_server_registry


def get_module_registry(request: Request):
    return request.app.state.t1_module_registry


def get_job_queue(request: Request):
    return request.app.state.t1_job_queue


def get_event_bus(request: Request):
    return request.app.state.t1_event_bus


def get_billing_ledger(request: Request):
    return request.app.state.t1_billing_ledger


# --- Beta 3 subsystems -------------------------------------------------


def get_audit_log(request: Request):
    return request.app.state.t1_audit_log


def get_network_policy(request: Request):
    return request.app.state.t1_network_policy


def get_rate_limiter(request: Request):
    return request.app.state.t1_rate_limiter


def get_key_directory(request: Request):
    return request.app.state.t1_key_directory


def get_cost_calculator(request: Request):
    return request.app.state.t1_cost_calculator


def get_deployment_coordinator(request: Request):
    return request.app.state.t1_deployment


def get_cert_verifier(request: Request):
    return request.app.state.t1_cert_verifier


def get_training_monitor(request: Request):
    """The training monitor, built once per app.

    Not created in ``create_app`` with the other subsystems because it
    holds no state worth sharing — it is a directory reader — and
    because building it lazily lets a test point one at a temporary
    directory by assigning ``app.state.t1_training_monitor`` without
    having to stand the whole app back up.
    """
    existing = getattr(request.app.state, "t1_training_monitor", None)
    if existing is not None:
        return existing
    from ..training.monitor import TrainingMonitor, default_root

    monitor = TrainingMonitor(default_root())
    request.app.state.t1_training_monitor = monitor
    return monitor


def get_client_ip(request: Request) -> str:
    """The caller's address, honouring X-Forwarded-For only from a
    trusted proxy.

    Set once by the network-policy middleware and cached on
    ``request.state`` — every later consumer (audit, rate limiting,
    handlers) must see the *same* address the access decision was made
    on. Recomputing it per call site would be a way for the two to drift
    apart, which is how an audit record ends up naming a different
    client than the one that was actually allowed in.
    """
    cached = getattr(request.state, "client_ip", None)
    if cached is not None:
        return cached
    return resolve_client_ip(request)


def resolve_client_ip(request: Request) -> str:
    """Compute the caller's address from the transport and, when the
    immediate peer is a trusted proxy, ``X-Forwarded-For``.

    ``X-Forwarded-For`` is client-settable, so it is read **only** when
    the direct peer is in ``T1_TRUSTED_PROXIES``. Without that check a
    client could put any address in the header and defeat both the IP
    blocklist and per-IP rate limiting in one line.
    """
    peer = request.client.host if request.client else ""
    config: T1APIConfig = request.app.state.t1_config
    trusted = getattr(config, "trusted_proxies", ())
    if not trusted or not peer:
        return peer
    verifier = getattr(request.app.state, "t1_cert_verifier", None)
    if verifier is None or not verifier.is_trusted_proxy(peer):
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    if not forwarded:
        return peer
    # Left-most entry is the original client; the rest are proxy hops.
    return forwarded.split(",")[0].strip() or peer


def require_confirmation(request: Request, *, action: str) -> None:
    """Enforce "Require explicit confirmation for destructive operations".

    A destructive endpoint calls this; it passes only when the request
    carries ``?confirm=true``. Deliberately a query parameter rather than
    a body field so it survives ``DELETE`` (which has no body by
    convention) and shows up in the request line an operator reads back
    afterwards.
    """
    config: T1APIConfig = request.app.state.t1_config
    if not config.require_destructive_confirmation:
        return
    value = request.query_params.get("confirm", "").strip().lower()
    if value in ("1", "true", "yes"):
        return
    raise T1APIError(
        T1ErrorCode.CONFIRMATION_REQUIRED,
        f"{action} is destructive and requires explicit confirmation. Re-send with ?confirm=true.",
        details={"action": action},
        http_status=409,
    )


def _keyless_refusal(request: Request) -> T1APIError:
    """The 401 for a request with no credential, saying *why* no key was
    not enough. "Missing Authorization header" alone sent people looking
    at the app when the answer was a server setting or tailscaled."""
    base = "Missing Authorization header. Use 'Authorization: Bearer <T1 key or scoped token>'."
    try:
        policy = get_trust_policy(request)
        if not policy.enabled:
            hint = ("Keyless access is off on this server: set T1_TRUSTED_NETWORK=1 "
                    "to allow it from your LAN and tailnet, or pair this device.")
            origin_text = ""
        else:
            origin = get_origin(request)
            origin_text = origin.address
            hint = f"Keyless access was refused for {origin.address}: {origin.reason}"
            if "tailscaled does not recognise" in origin.reason:
                hint += (" Check that the server can run `tailscale whois`, or set "
                         "T1_TRUSTED_NETWORK_TAILNET_VERIFY=0 to trust the tailnet range.")
    except Exception:  # pragma: no cover - the explanation must never mask the 401
        return T1APIError(T1ErrorCode.AUTH_MISSING_CREDENTIALS, base, http_status=401)
    return T1APIError(
        T1ErrorCode.AUTH_MISSING_CREDENTIALS,
        f"{base} {hint}",
        details={"keyless_enabled": policy.enabled, "origin": origin_text},
        http_status=401,
    )


def _extract_credential(authorization: str | None) -> str:
    if not authorization:
        raise T1APIError(
            T1ErrorCode.AUTH_MISSING_CREDENTIALS,
            "Missing Authorization header. Use 'Authorization: Bearer <T1 key or scoped token>'.",
            http_status=401,
        )
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def get_auth_context(
    request: Request,
    authorization: str | None = Header(default=None),
) -> AuthContext:
    """Resolve the caller's :class:`AuthContext` from either a raw T1 key
    or a scoped token — both are accepted on every authenticated route so
    a client can use whichever credential it currently holds."""
    svc: T1AuthService = get_auth_service(request)

    # Before _extract_credential, which *raises* on a missing header --
    # so a keyless check placed after it could never run. A presented
    # credential is still always evaluated on its own merits: this is a
    # path for requests that bring nothing, never an escape hatch around
    # a key that failed. Otherwise a revoked key would start working
    # again from the sofa, which is the opposite of what revoking meant.
    if not authorization:
        keyless = trusted_network_context(request)
        if keyless is not None:
            _enforce_forced_limit(request, keyless.key_id, is_admin=False)
            return keyless
        raise _keyless_refusal(request)

    credential = _extract_credential(authorization)
    if credential.startswith("T1S."):
        ctx = svc.verify_scoped_token(credential)
    else:
        ctx = svc.validate_key(credential)
    _enforce_local_only(request, ctx)
    _enforce_billing_policy(request, ctx)
    _enforce_forced_limit(request, ctx.key_id, is_admin=ctx.is_admin)
    return ctx


def forced_limit_subjects(state: Any, key_id: str) -> list[Any]:
    """What a request from *key_id* counts against: the key, this server
    (``T1_SERVER_ID``), and each server the key is assigned to."""
    from .ratelimit import Subject

    servers = [getattr(getattr(state, "t1_config", None), "server_id", "") or ""]
    directory = getattr(state, "t1_key_directory", None)
    assignment = directory.get_assignment(key_id) if directory is not None else None
    if assignment is not None:
        servers += assignment.server_ids
    return [Subject("key", key_id), *(Subject("server", s) for s in dict.fromkeys(servers) if s)]


def _enforce_forced_limit(request: Request, key_id: str, *, is_admin: bool) -> None:
    """Apply an operator's limits on this key and on servers
    (``POST /security/limits``).

    The rate-limit middleware runs before authentication and knows a
    caller only by a hash of their credential; these limits name a
    ``key_id`` or a ``server_id``. Once per request, however often it
    authenticates.
    """
    limiter = getattr(request.app.state, "t1_rate_limiter", None)
    if limiter is None or getattr(request.state, "t1_forced_limit_checked", False):
        return
    request.state.t1_forced_limit_checked = True
    config = getattr(request.app.state, "t1_config", None)
    if is_admin and (getattr(config, "admin_unlimited", False) or "/security/limits" in request.url.path):
        # An admin can always reach the limits, or one set too low on the
        # whole server could not be taken off again.
        return
    limiter.check_forced(*forced_limit_subjects(request.app.state, key_id))


def _enforce_billing_policy(request: Request, ctx: AuthContext) -> None:
    """Apply this server's stance on keys that bill somewhere else.

    At authentication, not at charge time: refusing after the work is
    done is a refund, not a policy, and the operator has already paid for
    the inference by then.

    A server that says nothing (the default, ``allow``) behaves exactly
    as before, so this is inert for every existing deployment.
    """
    from .billingkeys import BillingKeyPolicy

    if ctx.t2_family != "T2P":
        return
    config = getattr(request.app.state, "t1_config", None)
    policy = getattr(config, "billing_key_policy", "allow")

    if policy == BillingKeyPolicy.ALLOW:
        return

    if policy == BillingKeyPolicy.DENY:
        payment_url = getattr(config, "payment_url", "") or ""
        details = {
            "reason": "billing_keys_not_accepted",
            "policy": "deny",
        }
        message = (
            "This server does not accept keys that bill elsewhere; access is "
            "paid for here."
        )
        if payment_url:
            details["payment_url"] = payment_url
            message += f" Buy access at {payment_url}."
        else:
            # Saying "pay here" without saying where is a dead end, and
            # the operator, not the caller, is the one who can fix it.
            message += (
                " No payment URL is configured on this server (T1_PAYMENT_URL), "
                "so ask its operator how to buy access."
            )
        raise T1APIError(
            T1ErrorCode.BILLING_KEY_REFUSED, message, details=details, http_status=402
        )

    if policy == BillingKeyPolicy.SEPARATE:
        raise T1APIError(
            T1ErrorCode.BILLING_KEY_REFUSED,
            "This server bills on a separate key. Authenticate with an ordinary "
            "T2 key and send the payment key in X-Payment-Key.",
            details={
                "reason": "payment_key_must_be_separate",
                "policy": "separate",
                "payment_header": PAYMENT_KEY_HEADER,
            },
            http_status=402,
        )


#: Where a payment key travels under the ``separate`` policy. A header
#: rather than the Authorization slot, because the whole point is that it
#: is not the credential being authenticated.
PAYMENT_KEY_HEADER = "X-Payment-Key"


def get_payment_binding(request: Request) -> Any | None:
    """The billing binding that should pay for this request, if any.

    Resolves the two arrangements a server can be running:

    * ``allow`` — the authenticating key may itself be a T2P key, and its
      own binding pays.
    * ``separate`` — payment arrives as a distinct T2P key in
      ``X-Payment-Key``, which is authenticated in its own right. A key
      that cannot be validated cannot pay: an unchecked header would let
      a caller name someone else's binding.
    """
    store = getattr(request.app.state, "t1_billing_bindings", None)
    if store is None:
        return None

    presented = request.headers.get(PAYMENT_KEY_HEADER, "").strip()
    if presented:
        svc: T1AuthService = get_auth_service(request)
        payer = svc.validate_key(presented)
        if payer.t2_family != "T2P":
            raise T1APIError(
                T1ErrorCode.BILLING_KEY_REFUSED,
                f"{PAYMENT_KEY_HEADER} must carry a T2P key. An ordinary key has "
                "no billing binding to charge.",
                details={"reason": "payment_key_wrong_family"},
                http_status=402,
            )
        return store.get(payer.key_id)

    ctx = getattr(request.state, "auth_context", None)
    if ctx is not None and ctx.t2_family == "T2P":
        return store.get(ctx.key_id)
    return None


def get_origin(request: Request):
    """How this request arrived, classified once and cached.

    Cached on ``request.state`` for the same reason ``get_client_ip`` is:
    every consumer must see the origin the access decision was made on.
    A second classification could disagree with the first, and an audit
    record that names a different origin than the one that was allowed
    in is worse than no audit record.
    """
    from ..system import nettrust

    cached = getattr(request.state, "t1_origin", None)
    if cached is not None:
        return cached

    # An app without a T1 config (a bare Starlette app, a sub-app) classifies
    # with the defaults: no trusted proxies, tailnet verification on.
    config: T1APIConfig | None = getattr(request.app.state, "t1_config", None)
    peer = request.client.host if request.client else ""
    origin = nettrust.classify(
        peer,
        forwarded_for=request.headers.get("x-forwarded-for", ""),
        trusted_proxies=nettrust.trusted_proxies_from_env(
            ",".join(str(p) for p in getattr(config, "trusted_proxies", ()) or ())
        ),
        verify_tailnet=getattr(config, "trusted_network_tailnet_verify", True),
    )
    request.state.t1_origin = origin
    return origin


def get_trust_policy(request: Request):
    """This server's stance on keyless access from trusted origins."""
    from ..system.nettrust import TrustPolicy

    config: T1APIConfig = request.app.state.t1_config
    return TrustPolicy.from_config(
        trusted_network=getattr(config, "trusted_network", False),
        include_lan=getattr(config, "trusted_network_lan", True),
        include_tailnet=getattr(config, "trusted_network_tailnet", True),
        partial_admin=getattr(config, "trusted_network_partial_admin", False),
    )


def trusted_network_context(request: Request) -> AuthContext | None:
    """An :class:`AuthContext` for a keyless request, or None.

    None means "authenticate normally" — this returns a context only
    when the administrator turned trusted-network mode on *and* the
    origin qualifies. Every other case, including every public origin
    however the server is configured, falls through to the key path.

    The context it builds is deliberately not an admin one. Partial
    administrative access is a second opt-in, and even then it is
    partial: a keyless caller never gets ``KeyScope.ADMIN``, so nothing
    that checks for admin the ordinary way is reachable without a key.
    """
    from ..security.keymaster import KeyMeta, KeyScope, KeyType

    policy = get_trust_policy(request)
    if not policy.enabled:
        return None
    origin = get_origin(request)
    if not policy.allows_keyless(origin):
        return None

    scopes = {KeyScope.READ}
    if policy.allows_partial_admin(origin):
        # Write, but not ADMIN. "Partial administrative functionality"
        # is the phrase in the spec, and the partial part is load-bearing:
        # a connection that presented no credential at all must not be
        # able to do the things an admin key exists to gate.
        scopes.add(KeyScope.WRITE)

    import time

    meta = KeyMeta(
        key_id=f"trusted-{origin.trust.value}",
        # Never a real key value: there is no credential here, and
        # putting a plausible-looking one in the audit trail would
        # invent evidence of an authentication that did not happen.
        key="",
        key_type=KeyType.USER,
        scopes=set(scopes),
        created_at=time.time(),
        expires_at=None,
        usage_cap=None,
        request_limit=None,
        prefix="trusted",
        tags={
            "trust": origin.trust.value,
            "origin": origin.address,
            "tailnet_node": origin.tailnet_node,
        },
        server_id="",
        note=f"keyless {origin.trust.value} origin: {origin.reason}",
    )
    return AuthContext(key_meta=meta, scopes=scopes)


def _enforce_local_only(request: Request, ctx: AuthContext) -> None:
    """A bootstrap key works only from the machine that minted it.

    Checked here, on every request, rather than at mint time: minting
    decides what a key *is*, and only the request knows where it came
    from. The address is the one the network policy already resolved, so
    this cannot disagree with the access decision that let the request in.

    The restriction is what makes printing an admin key on a terminal
    reasonable. Without it the key is an unauthenticated-until-copied
    admin credential with a three-day life, which is worse than making
    the operator run `gkey`.
    """
    from .bootstrap import is_bootstrap_key, is_loopback

    if not is_bootstrap_key(ctx.key_meta):
        return
    address = get_client_ip(request)
    # Loopback by address is not enough: a tunnel or reverse proxy on
    # this machine (cloudflared, caddy) makes the whole internet arrive
    # from 127.0.0.1. nettrust already collapses such a request to public
    # when its forwarded header can't be vouched for (0.73.4).
    from ..system.nettrust import Trust

    if is_loopback(address) and get_origin(request).trust is Trust.LOOPBACK:
        return
    raise T1APIError(
        T1ErrorCode.AUTH_INVALID_KEY,
        "This is a bootstrap key. It works only from the machine that "
        "created it, and this request did not come from there.",
        details={
            "reason": "bootstrap_key_is_local_only",
            "client_ip": address,
            "remedy": (
                "Run waiter on the server itself, or mint an ordinary key: "
                "gkey create --type admin --scopes admin,read,write"
            ),
        },
        http_status=403,
    )


def require_admin(ctx: AuthContext) -> AuthContext:
    if not ctx.is_admin:
        raise T1APIError(
            T1ErrorCode.AUTH_ADMIN_REQUIRED,
            "This operation requires an admin-scoped T1 key.",
            http_status=403,
        )
    return ctx


__all__ = [
    "new_request_id",
    "get_request_id",
    "get_auth_service",
    "get_registry",
    "get_usage_meter",
    "get_config",
    "get_auth_context",
    "require_admin",
    "get_training_monitor",
    "get_routing_engine",
    "get_server_registry",
    "get_module_registry",
    "get_job_queue",
    "get_event_bus",
    "get_billing_ledger",
    "get_audit_log",
    "get_network_policy",
    "get_rate_limiter",
    "get_key_directory",
    "get_cost_calculator",
    "get_deployment_coordinator",
    "get_cert_verifier",
    "get_client_ip",
    "resolve_client_ip",
    "require_confirmation",
    "require_hyperlink_operator",
]


# --- T1 v1.0.26.8.0.1: HyperLink principals -----------------------------


def get_device_registry(request: Request):
    return request.app.state.t1_device_registry


def get_session_store(request: Request):
    return request.app.state.t1_session_store


def get_attachment_store(request: Request):
    return request.app.state.t1_attachment_store


def get_sync_store(request: Request):
    return request.app.state.t1_sync_store


def get_notification_store(request: Request):
    return request.app.state.t1_notification_store


def get_search_index(request: Request):
    return request.app.state.t1_search_index


def get_runner(request: Request):
    """The llama.cpp process this server owns, if any."""
    return request.app.state.t1_runner


def get_memory_store(request: Request):
    """Durable per-owner facts, outside any session."""
    return request.app.state.t1_memory_store


def get_preference_store(request: Request):
    """Per-person settings: profile, system prompt, effort, bounds.

    On the server rather than the phone because these are *inputs to
    generation* — the prompt, the effort level and the context bounds
    all have to be in the process that builds the request — and because
    a person with a phone and a tablet is one person.
    """
    return request.app.state.t1_preference_store


def get_generation_registry(request: Request):
    """In-flight streamed generations, so Stop has something to stop."""
    return request.app.state.t1_generations


@dataclass
class HyperLinkPrincipal:
    """Who is making a HyperLink request: a paired device, or a T1 key.

    Both are first-class. The phone holds a device token; ``waiter`` and
    ``hyped-pro`` hold a T1 key; both need to read the same chat
    sessions, because the whole point of server-side history is that the
    desktop and the phone see one conversation.

    ``owner`` is what makes that work, and it is deliberately *not* the
    device id. A device's owner is the key that paired it, so every
    device an operator enrols shares that operator's sessions and
    attachments, and unpairing a phone does not orphan the threads that
    were started on it.
    """

    owner: str
    scopes: tuple[str, ...]
    is_admin: bool = False
    device_id: str = ""
    device_name: str = ""
    auth_context: AuthContext | None = None

    @property
    def is_device(self) -> bool:
        return bool(self.device_id)

    @property
    def label(self) -> str:
        """What the audit log records. A device is named, not just hashed."""
        if self.is_device:
            return f"{self.device_name or 'device'} ({self.device_id[:8]}…)"
        return self.owner


def get_hyperlink_principal(
    request: Request,
    authorization: str | None = Header(default=None),
) -> HyperLinkPrincipal:
    """Accept a device token, a **T2S key**, or any normal T1 credential.

    Every branch is chosen by the credential's own shape rather than by a
    second header, so one ``Authorization: Bearer …`` works for every
    client and a client never has to know which kind of credential it is
    holding.

    The T2S branch (added in 0.72.1) is the fix for HyperLink refusing to
    connect. Pairing produces an ``HLNK_`` token, and a device that never
    completed pairing — or whose pairing code expired mid-setup — had no
    way in at all: the T1 keys it could have used are 48 characters of
    mixed symbols, which is not a thing anyone types into a phone twice.
    A T2S key is 26 body characters, deliberately limited to read and
    non-admin write outside HyperLink, and is now accepted here as a
    first-class way to reach a server.
    """
    # Before _extract_credential, which *raises* on a missing header.
    # get_auth_context carries a comment saying exactly this, and this
    # function -- written next to it -- did it the other way round, so
    # every /hyperlink route refused a keyless request while
    # /usage/current served one. Trusted-network mode had never worked
    # for the app it was largely built for.
    #
    # The delegation is deliberate: one keyless path, one set of rules
    # about what it grants, rather than a second implementation here
    # that could drift from it.
    if not authorization:
        keyless = trusted_network_context(request)
        if keyless is not None:
            _refuse_keyless_chats(request)
            _enforce_forced_limit(request, keyless.key_id, is_admin=False)
            return HyperLinkPrincipal(
                owner=keyless.key_id,
                scopes=tuple(scope.value for scope in keyless.scopes),
                # Never, whatever partial-admin says. A connection that
                # presented no credential must not be able to enrol a
                # device or manage the ones already paired.
                is_admin=False,
                auth_context=keyless,
            )
        raise _keyless_refusal(request)

    credential = _extract_credential(authorization)

    if looks_like_t2(credential):
        return _principal_from_t2(request, credential)

    if credential.startswith("HLNK_"):
        registry = get_device_registry(request)
        record = registry.authenticate(credential, address=get_client_ip(request))
        # A phone spends the budget of the key that paired it.
        _enforce_forced_limit(request, record.paired_by, is_admin=False)
        return HyperLinkPrincipal(
            owner=_owner(request, record.paired_by),
            scopes=tuple(record.scopes),
            is_admin=False,          # a phone is never an admin, whatever paired it
            device_id=record.device_id,
            device_name=record.name,
        )
    ctx = get_auth_context(request, authorization)
    return HyperLinkPrincipal(
        owner=_owner(request, ctx.key_id),
        scopes=tuple(scope.value for scope in ctx.scopes),
        is_admin=ctx.is_admin,
        auth_context=ctx,
    )


#: Paths whose data belongs to someone: a keyless request may not use them.
_OWNED_PREFIXES = (
    "/hyperlink/sessions", "/hyperlink/files", "/hyperlink/sync", "/hyperlink/push",
    "/hyperlink/preferences", "/hyperlink/search", "/hyperlink/generations",
    "/memory", "/chat/compact", "/chat/hypercompress",
)


def _owner(request: Request, key_id: str) -> str:
    """The key's account when accounts are on, else the key (0.72.8)."""
    from ..hyperlink.ownership import owner_for_key

    return owner_for_key(request.app.state, key_id)


def _refuse_keyless_chats(request: Request) -> None:
    """Refuse anonymous chat ownership except on a trusted tailnet
    when account support is disabled.

    With accounts enabled, a keyless caller still has no owner and must
    sign in or pair. With accounts disabled, there is no account
    requirement to satisfy: a trusted tailnet caller is assigned the
    stable trusted-tailnet owner by trusted_network_context. This
    restores the pre-account Tailscale chat experience without opening
    keyless chat to the LAN or public internet.
    """
    from ..hyperlink.ownership import keyless_chats_shared

    path = request.url.path
    if keyless_chats_shared() or not path.startswith(_OWNED_PREFIXES):
        return

    webauth = getattr(request.app.state, "t1_webauth", None)
    if not bool(getattr(webauth, "enabled", False)):
        from ..system.nettrust import Trust

        if get_origin(request).trust is Trust.TAILNET:
            return

    # 403, not 401. The connection is allowed (the trusted network let it
    # in); what it lacks is an owner for chats. HyperLink for iOS read a
    # 401 AUTH_* as "this device was revoked" and unpaired, so a keyless
    # phone signed itself out on its first refresh -- the "crash" on
    # connecting over Tailscale. A 403 keeps the builds already out there
    # connected, and they show this message.
    raise T1APIError(
        T1ErrorCode.AUTH_INSUFFICIENT_SCOPE,
        "Chats belong to an account or a key, and this connection has neither. "
        "Sign in, pair this device with a code, or use a T1/T2 key — then your "
        "chats follow you to every device that does the same.",
        details={"keyless": True},
        http_status=403,
    )


def _principal_from_t2(request: Request, credential: str) -> HyperLinkPrincipal:
    """Resolve a T2 (or T2S) key into a HyperLink principal.

    The key authenticates through the ordinary T1 path — a T2 key is a
    T1 key with extra fields, and :meth:`T1AuthService.validate_key`
    already knows how to do the conversion — so a T2S key gets exactly
    the permissions its underlying T1 key has, narrowed by the T2S rule.

    Inside HyperLink a T2S key is a full client credential: this *is*
    HyperLink, which is the context the restriction carves out. It still
    never becomes an admin, because ``is_admin`` is carried by the
    password component and a T2S key cannot have one.
    """
    from ..security.t2keys import T2KeyGenerator, T2Type

    try:
        parsed = T2KeyGenerator.parse(credential)
    except ValueError as exc:
        raise T1APIError(T1ErrorCode.AUTH_INVALID_KEY, str(exc), http_status=401) from exc

    svc: T1AuthService = get_auth_service(request)
    ctx = svc.validate_key(credential)
    # HyperLink resolves T2 keys here rather than through
    # get_auth_context, so the loopback binding has to be applied on this
    # path too. A restriction enforced on one of two routes into the same
    # key store is not a restriction.
    _enforce_local_only(request, ctx)
    _enforce_forced_limit(request, ctx.key_id, is_admin=ctx.is_admin)

    scopes = tuple(scope.value for scope in ctx.scopes)
    if parsed.family is T2Type.T2S:
        scopes = tuple(s for s in scopes if s in ("read", "write"))

    return HyperLinkPrincipal(
        owner=_owner(request, ctx.key_id),
        scopes=scopes,
        # A T2S key is never an admin — see t2keys.T2KeyGenerator.generate.
        is_admin=ctx.is_admin and parsed.family is not T2Type.T2S,
        auth_context=ctx,
    )


def require_hyperlink_operator(
    principal: HyperLinkPrincipal = Depends(get_hyperlink_principal),
) -> HyperLinkPrincipal:
    """Admin, or partial admin. For reading the server rather than steering it.

    Deliberately weaker than :func:`require_hyperlink_admin` and
    deliberately not open. Seeing that a machine is at 94% memory and
    78°C is what makes "why is my model slow" answerable from a phone,
    and it is also a description of somebody's hardware — so it needs a
    credential, and an ordinary read-only one is not enough.

    "Partial admin" is whatever the deployment already means by it:
    a key with WRITE, or a keyless trusted-network caller on a server
    whose operator turned ``T1_TRUSTED_NETWORK_PARTIAL_ADMIN`` on. That
    second case is the one this exists for — the phone on the sofa,
    paired to nothing, asking what the PC is doing.
    """
    if principal.is_admin:
        return principal
    if "write" in principal.scopes or "admin" in principal.scopes:
        return principal
    raise T1APIError(
        T1ErrorCode.AUTH_INSUFFICIENT_SCOPE,
        "Reading this server's hardware needs an admin key, or partial "
        "administrative access.",
        details={
            "remedy": (
                "Use an admin key, a key with the 'write' scope, or enable "
                "T1_TRUSTED_NETWORK_PARTIAL_ADMIN for trusted origins."
            ),
        },
        http_status=403,
    )


def require_hyperlink_admin(principal: HyperLinkPrincipal) -> HyperLinkPrincipal:
    """Pairing and device management are operator actions, not device ones.

    A stolen phone must not be able to enrol another phone, so this
    refuses device tokens outright rather than checking their scopes.
    """
    if principal.is_device:
        raise T1APIError(
            T1ErrorCode.AUTH_INSUFFICIENT_SCOPE,
            "Device tokens cannot manage pairing. Run this from the PC with `waiter`.",
            http_status=403,
        )
    if not principal.is_admin:
        # A T2S key is never an administrator, and never can be: admin is
        # carried by the password component in a T2 prefix, and the T2S
        # format has no room for one — it is short enough to type, which
        # is exactly why it must not carry administrative authority.
        #
        # Saying only "requires an admin key" sends that holder off to
        # widen their key's scopes, which cannot work however many times
        # they try. The property is in the format, not the grant.
        family = ""
        ctx = principal.auth_context
        if ctx is not None:
            family = ctx.t2_family
        if family == "T2S":
            raise T1APIError(
                T1ErrorCode.AUTH_ADMIN_REQUIRED,
                "A T2S key can never perform this operation. Pairing is admin-only, "
                "and a T2S key is never an administrator by design.",
                details={
                    "key_family": "T2S",
                    "reason": "t2s_is_never_admin",
                    "explanation": (
                        "Administrative authority rides on the password component of "
                        "a T2 prefix. A T2S key has no password component — it is "
                        "short enough to type by hand, which is why it must not carry "
                        "admin. Widening the underlying key's scopes will not change "
                        "this."
                    ),
                    "remedy": (
                        "Mint the pairing code on the PC with an admin key "
                        "(`waiter hyperlink pair`), then redeem the six-character "
                        "code on the phone. Use the T2S key for everything after "
                        "pairing."
                    ),
                },
                http_status=403,
            )
        raise T1APIError(
            T1ErrorCode.AUTH_ADMIN_REQUIRED,
            "This HyperLink operation requires an admin key.",
            details={
                "remedy": "gkey create --type admin --scopes admin,read,write",
            },
            http_status=403,
        )
    return principal
