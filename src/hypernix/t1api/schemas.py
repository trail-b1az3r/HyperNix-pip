"""t1api.schemas — Pydantic v2 request/response models for the T1 API.

Requires ``fastapi``/``pydantic`` (the ``hypernix[t1api]`` extra). Import
this module lazily from route handlers, not from ``t1api.registry`` /
``t1api.usage`` / ``t1api.storage``, which must stay importable without
these dependencies.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str


# ---------------------------------------------------------------------------
# Health / status
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = "ok"
    request_id: str


class VersionResponse(BaseModel):
    """What this process is running, and what is installed on its disk.

    Those are different questions and the difference is the whole point.
    ``hypernix.__version__`` is bound at import, so a server upgraded
    with pip and never restarted keeps reporting the version it started
    with -- which is what ``/status`` shows, and what had somebody
    reading "0.72.5.dev3" off a machine where pip said 0.72.5.post5.

    ``importlib.metadata`` reads the distribution metadata from disk at
    call time, so the two disagreeing is a positive signal rather than a
    mystery: the upgrade landed and the process has not picked it up.
    ``stale`` says so outright, and ``executable`` and ``module_path``
    say *which* install is running when a machine has more than one.
    """

    #: The version actually serving this request.
    hypernix: str
    #: What pip has on disk now. Empty when the distribution metadata
    #: cannot be read at all -- a source checkout on sys.path, typically.
    hypernix_installed: str = ""
    #: The two disagree: restart the server to pick up the upgrade.
    stale: bool = False
    t1_api_version: str = ""
    t1_api_version_long: str = ""
    python: str = ""
    #: The interpreter running the server. The answer to "I upgraded and
    #: nothing changed" when a machine has more than one environment.
    executable: str = ""
    #: Where the imported hypernix actually came from.
    module_path: str = ""
    #: Seconds this process has been up, so "restart it" can be weighed
    #: against what restarting would interrupt.
    uptime_seconds: float = 0.0
    request_id: str = ""


class StatusResponse(BaseModel):
    status: str = "ok"
    environment: str
    #: This deployment's own name. Discovery (``waiter -F <name>``) has
    #: nothing to match on without it, which made name lookup silently
    #: never succeed.
    server_name: str = ""
    host_id: str = ""
    server_id: str = ""
    #: The short spelling, ``1.0.26.8.0.1``. Kept as the field clients
    #: already read; the long spelling and the parsed components arrive
    #: alongside it rather than replacing it.
    t1_api_version: str
    t1_api_version_long: str = ""
    t1_version: dict[str, Any] = Field(default_factory=dict)
    hypernix_version: str
    #: Historically the beta number ("beta4"). Now the release line —
    #: "t1-1.0" — because the betas ended at T1 v1.0.26.8.0.1. Still
    #: present, and still a string, so a Beta 3 client does not break.
    beta: str
    lmstudio_bridge_enabled: bool = False
    lmstudio_configured: bool = False
    hyperlink_enabled: bool = False
    model_count: int
    #: How many of `model_count` are the installer's placeholders rather
    #: than real models. Reported separately instead of subtracted,
    #: because `model_count` is a field older clients already read and
    #: quietly changing what it counts would be a silent behaviour change
    #: for them. Non-zero means T1_ENABLE_EXAMPLE_MODELS=1 and a registry
    #: that will not serve anything.
    example_model_count: int = 0
    storage_backend: str
    request_id: str
    # Beta 3: enough for an operator (or `waiter status`) to see which
    # protections are actually on, without exposing a single secret's
    # value — `secrets_configured` reports set/unset booleans only.
    tls_enabled: bool = False
    mtls_mode: str = "off"
    rate_limit_enabled: bool = True
    audit_enabled: bool = True
    network_policy_enabled: bool = True
    allow_unlisted_clients: bool = True
    remote_deployment_enabled: bool = False
    secrets_configured: dict[str, bool] = Field(default_factory=dict)
    production_ready: bool = True
    production_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


class ValidateKeyRequest(BaseModel):
    key: str = Field(..., min_length=4, description="Raw T1_ key string.")


class ValidateKeyResponse(BaseModel):
    key_id: str
    key_type: str
    scopes: list[str]
    active: bool
    is_admin: bool
    expires_at: float | None
    request_id: str
    # 0.72.6: the T2 facts a T1 key has no field for. Empty for a T1 key.
    # `waiter serv -T` needs the family and level to decide whether a key
    # may open the control screen.
    key_family: str = "T1"
    access_level: int | None = None


class TokenRequest(BaseModel):
    key: str = Field(..., min_length=4, description="Raw T1_ key string to exchange.")
    ttl_seconds: int | None = Field(default=None, ge=1, le=86400)
    scopes: list[str] | None = Field(
        default=None, description="Subset of the key's scopes to grant. Omit for all scopes."
    )


class TokenResponse(BaseModel):
    token: str
    key_id: str
    scopes: list[str]
    expires_at: float
    request_id: str


class RotateResponse(BaseModel):
    key_id: str
    key: str
    key_type: str
    scopes: list[str]
    rotated_from: str | None
    request_id: str


class AdminRotateRequest(BaseModel):
    target_key_id: str
    promote_to_admin: bool = False


class AccessLevelRequest(BaseModel):
    """Grant a key an access level (0.72.9): ``waiter serv -Pro KEY -L N``."""

    #: The key to promote (or demote), as its holder has it: T1, T2, T2S or T2P.
    key: str = Field(min_length=8)
    access_level: int = Field(ge=1, le=9)


class AccessLevelResponse(BaseModel):
    key_id: str
    access_level: int
    previous_level: int | None
    #: The key spelled at its new level. A T2 key carries its level in its
    #: last character, so the holder needs this spelling to use the grant.
    key: str
    request_id: str


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ModelSummary(BaseModel):
    model_id: str
    display_name: str
    version: str
    architecture: str
    status: str
    availability: str
    minimum_plan: str
    free_tier_available: bool
    routing_priority: int
    # Beta 3: the limits belong in the summary, not just the detail.
    # "display model limits" is a waiter TUI requirement, and a client
    # rendering a model list should not have to make one extra request
    # per model to fill in three columns. Additive, so existing clients
    # are unaffected.
    context_limit: int = 0
    input_token_limit: int = 0
    output_token_limit: int = 0
    tool_call_limit: int | None = None


class ModelDetail(ModelSummary):
    total_parameters: float
    active_parameters: float | None
    supported_tasks: list[str]
    api_available: bool
    local_available: bool
    remote_available: bool
    pricing: dict[str, Any]
    fallback_model: str | None
    license: str
    is_example_entry: bool
    notes: str


class ModelListResponse(BaseModel):
    models: list[ModelSummary]
    count: int
    request_id: str


class ModelDetailResponse(BaseModel):
    model: ModelDetail
    request_id: str


class ModelAvailabilityResponse(BaseModel):
    model_id: str
    available: bool
    reason: str | None
    minimum_plan: str
    request_id: str


class ModelUsageResponse(BaseModel):
    model_id: str
    input_tokens_used: int
    output_tokens_used: int
    requests: int
    input_token_limit: int
    output_token_limit: int
    input_remaining: int
    output_remaining: int
    is_exhausted: bool
    unlimited: bool = False
    request_id: str


class ModelUsageResetRequest(BaseModel):
    key_id: str | None = Field(
        default=None,
        description="Masked or full key id to reset. Omit to reset the calling key.",
    )


class ModelLimitsUpdateRequest(BaseModel):
    """New limits for one model. Fields left out keep their value."""

    input_token_limit: int | None = Field(default=None, ge=0)
    output_token_limit: int | None = Field(default=None, ge=0)
    context_limit: int | None = Field(default=None, ge=1)
    tool_call_limit: int | None = Field(default=None, ge=0)


class ModelLimitsUpdateResponse(BaseModel):
    model: ModelSummary
    persisted_to: str | None = Field(
        default=None,
        description="The registry file the change was written to, or null when the "
        "registry has no file (the change then lasts until a restart).",
    )
    request_id: str


class ModelUsageResetResponse(BaseModel):
    model_id: str
    key_id: str
    reset_at: float
    usage: ModelUsageResponse
    request_id: str


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


class UsageCurrentResponse(BaseModel):
    key_id: str
    window_seconds: float
    current_window: dict[str, int]
    all_time: dict[str, int]
    by_model: list[dict[str, Any]]
    request_id: str


class UsageRemainingResponse(BaseModel):
    model_id: str
    input_remaining: int
    output_remaining: int
    is_exhausted: bool
    request_id: str


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class ConfigResponse(BaseModel):
    config: dict[str, Any]
    request_id: str


# ---------------------------------------------------------------------------
# Beta 2: routing
# ---------------------------------------------------------------------------


class RouteRequest(BaseModel):
    # Beta 3: no longer required, and no longer trusted when supplied.
    # The plan is a property of the key's server-side assignment
    # (POST /keys/assign); passing one here is only an assertion, and a
    # mismatch against the assigned plan is refused with
    # AUTH_INSUFFICIENT_SCOPE rather than honoured. See t1api.keys —
    # "the client must NEVER be trusted to decide what it can access".
    plan: str | None = Field(
        default=None,
        description="Optional assertion of the caller's plan. The server resolves the real "
        "plan from the key's assignment; a mismatch is rejected, never silently accepted.",
    )
    model_id: str | None = Field(
        default=None, description="Manual model selection. Omit for automatic routing."
    )
    input_tokens: int = Field(default=0, ge=0)
    automatic_fallback: bool = Field(
        default=False,
        description="Only meaningful with model_id set: fall through the cascade if the "
        "requested model is exhausted, instead of raising MODEL_QUOTA_EXHAUSTED.",
    )


class RouteResponse(BaseModel):
    model_id: str
    reason: str
    cascade_position: int
    policy_name: str
    considered: list[dict[str, Any]]
    request_id: str
    resolved_plan: str = Field(
        default="", description="The plan the server actually applied, from the key's assignment."
    )


# ---------------------------------------------------------------------------
# Beta 2: servers
# ---------------------------------------------------------------------------


class ServerRegisterRequest(BaseModel):
    name: str
    address: str
    capabilities: list[str] = Field(default_factory=list)
    tags: dict[str, str] = Field(default_factory=dict)
    allow_private_address: bool = Field(
        default=False, description="Set True for local/Tailscale addresses."
    )


class ServerUpdateRequest(BaseModel):
    name: str | None = None
    status: str | None = None
    trust_level: str | None = None
    capabilities: list[str] | None = None
    tags: dict[str, str] | None = None


class ServerItem(BaseModel):
    server_id: str
    name: str
    address: str
    trust_level: str
    status: str
    capabilities: list[str]
    tags: dict[str, str]
    registered_by: str
    created_at: float
    updated_at: float
    last_seen: float | None


class ServerListResponse(BaseModel):
    servers: list[ServerItem]
    count: int
    request_id: str


class ServerDetailResponse(BaseModel):
    server: ServerItem
    request_id: str


# ---------------------------------------------------------------------------
# Beta 2: modules
# ---------------------------------------------------------------------------


class ModuleCreateRequest(BaseModel):
    name: str
    version: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModuleUpdateRequest(BaseModel):
    metadata: dict[str, Any] | None = None
    status: str | None = None


class ModuleUploadRemoteRequest(BaseModel):
    source_url: str
    allow_private: bool = False


class ModuleSyncRequest(BaseModel):
    server_id: str


class ModuleItem(BaseModel):
    module_id: str
    name: str
    version: str
    owner_key_id: str
    status: str
    source_type: str
    source_url: str | None
    checksum: str | None
    size_bytes: int | None
    deployed_servers: list[str]
    metadata: dict[str, Any]
    created_at: float
    updated_at: float


class ModuleListResponse(BaseModel):
    modules: list[ModuleItem]
    count: int
    request_id: str


class ModuleDetailResponse(BaseModel):
    module: ModuleItem
    request_id: str


class ModuleSyncResponse(BaseModel):
    job_id: str
    status: str
    request_id: str


# ---------------------------------------------------------------------------
# Beta 2: jobs
# ---------------------------------------------------------------------------


class JobCreateRequest(BaseModel):
    kind: str
    payload: dict[str, Any] = Field(default_factory=dict)


class JobItem(BaseModel):
    job_id: str
    kind: str
    payload: dict[str, Any]
    status: str
    result: dict[str, Any] | None
    error: str | None
    created_by: str
    created_at: float
    started_at: float | None
    finished_at: float | None


class JobListResponse(BaseModel):
    jobs: list[JobItem]
    count: int
    request_id: str


class JobDetailResponse(BaseModel):
    job: JobItem
    request_id: str


# ---------------------------------------------------------------------------
# Beta 2: events
# ---------------------------------------------------------------------------


class EventItem(BaseModel):
    event_id: str
    type: str
    data: dict[str, Any]
    source: str
    ts: float


class EventListResponse(BaseModel):
    events: list[EventItem]
    count: int
    request_id: str


# ---------------------------------------------------------------------------
# Beta 2: billing
# ---------------------------------------------------------------------------


class BillingBalanceResponse(BaseModel):
    account_type: str
    account_id: str
    balance: float
    request_id: str


class TransactionItem(BaseModel):
    transaction_id: str
    account_type: str
    account_id: str
    amount: float
    kind: str
    balance_after: float
    note: str
    created_by: str
    created_at: float


class TransactionListResponse(BaseModel):
    transactions: list[TransactionItem]
    count: int
    request_id: str


class PaymentTokenMintRequest(BaseModel):
    amount: float = Field(..., gt=0)
    currency: str = "USD"
    ttl_seconds: int | None = Field(default=None, ge=1)


class PaymentTokenMintResponse(BaseModel):
    token: str = Field(..., description="Raw token — shown exactly once, never retrievable again.")
    payment_token_id: str
    amount: float
    currency: str
    request_id: str


class RedeemRequest(BaseModel):
    token: str
    account_type: str = "user"
    account_id: str | None = Field(
        default=None, description="Defaults to the authenticated caller's key_id if omitted."
    )


class AddBalanceRequest(BaseModel):
    account_type: str
    account_id: str
    amount: float = Field(..., gt=0, allow_inf_nan=False)
    note: str = ""


__all__ = [
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "StatusResponse",
    "ValidateKeyRequest",
    "ValidateKeyResponse",
    "TokenRequest",
    "TokenResponse",
    "RotateResponse",
    "AdminRotateRequest",
    "ModelSummary",
    "ModelDetail",
    "ModelListResponse",
    "ModelDetailResponse",
    "ModelAvailabilityResponse",
    "ModelUsageResponse",
    "UsageCurrentResponse",
    "UsageRemainingResponse",
    "ConfigResponse",
    "RouteRequest",
    "RouteResponse",
    "ServerRegisterRequest",
    "ServerUpdateRequest",
    "ServerItem",
    "ServerListResponse",
    "ServerDetailResponse",
    "ModuleCreateRequest",
    "ModuleUpdateRequest",
    "ModuleUploadRemoteRequest",
    "ModuleSyncRequest",
    "ModuleItem",
    "ModuleListResponse",
    "ModuleDetailResponse",
    "ModuleSyncResponse",
    "JobCreateRequest",
    "JobItem",
    "JobListResponse",
    "JobDetailResponse",
    "EventItem",
    "EventListResponse",
    "BillingBalanceResponse",
    "TransactionItem",
    "TransactionListResponse",
    "PaymentTokenMintRequest",
    "PaymentTokenMintResponse",
    "RedeemRequest",
    "AddBalanceRequest",
    # Beta 3
    "UsageHistoryItem",
    "UsageHistoryResponse",
    "UsageAggregateRow",
    "UsageAggregateResponse",
    "CostLineItem",
    "ForecastItem",
    "UsageCostResponse",
    "UsageEstimateRequest",
    "UsageEstimateResponse",
    "KeyAssignmentItem",
    "KeyItem",
    "KeyListResponse",
    "KeyImportRequest",
    "KeyImportResponse",
    "KeyAssignRequest",
    "KeyAssignResponse",
    "AuditItem",
    "AuditListResponse",
    "NetworkPolicyEntryItem",
    "NetworkPolicyResponse",
    "NetworkPolicyEntryRequest",
    "ForcedLimitItem",
    "ForcedLimitRequest",
    "ForcedLimitListResponse",
    "ForcedLimitResponse",
    "RateLimitStatusResponse",
    "ModuleDeployRequest",
    "ModuleDeployResponse",
    "ModuleFetchResponse",
    "ModuleReceiveResponse",
    "GenericOkResponse",
]


# ---------------------------------------------------------------------------
# Beta 3 — usage history / cost / estimate
# ---------------------------------------------------------------------------


class UsageHistoryItem(BaseModel):
    key_id: str
    model_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    requests: int
    endpoint: str
    server_id: str
    module_id: str
    user_id: str
    account_id: str
    #: 0.72.8: what the event was for, and any use that is not tokens.
    #: Empty/0 on events recorded before.
    feature: str = ""
    units: float = 0.0
    unit: str = ""
    ts: float


class UsageHistoryResponse(BaseModel):
    events: list[UsageHistoryItem]
    count: int
    since: float | None = None
    until: float | None = None
    limit: int
    offset: int
    request_id: str


class UsageStatementResponse(BaseModel):
    """``GET /usage/statement``: the itemised bill, ``t1.statement/2``."""

    format: str
    currency: str
    since: float | None = None
    until: float | None = None
    generated_at: float
    #: One entry per feature, each with its line items per model and unit.
    features: list[dict[str, Any]]
    total: float
    requests: int
    #: Lines counted at 0 because nothing prices them.
    unpriced: list[dict[str, str]]
    #: What each non-token unit is.
    units: dict[str, str]
    request_id: str


class UsageAggregateRow(BaseModel):
    group_by: str
    value: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int


class UsageAggregateResponse(BaseModel):
    group_by: str
    rows: list[UsageAggregateRow]
    count: int
    since: float | None = None
    until: float | None = None
    request_id: str


class CostLineItem(BaseModel):
    dimension: str
    value: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_cost: float
    output_cost: float
    total_cost: float
    currency: str


class ForecastItem(BaseModel):
    projected_cost: float
    horizon_seconds: float
    observed_seconds: float
    observed_cost: float
    rate_per_day: float
    confidence: str
    currency: str
    basis: str


class UsageCostResponse(BaseModel):
    total_cost: float
    currency: str
    since: float | None = None
    until: float | None = None
    lines: list[CostLineItem]
    unpriced_models: list[str] = Field(
        default_factory=list,
        description="Models with recorded usage but no current registry entry. Their usage is "
        "reported and priced at zero rather than dropped, so the gap is visible.",
    )
    forecast: ForecastItem | None = None
    request_id: str


# A single report is one model call, so these ceilings are far above any
# honest value. They exist so a typo (or a malicious client) can't record
# 10**18 tokens and permanently exhaust a key's window in one request.
MAX_REPORTED_TOKENS = 10_000_000
MAX_REPORTED_REQUESTS = 1_000


class UsageEstimateRequest(BaseModel):
    model_id: str = Field(..., description="Must be a registered model_id.")
    input_tokens: int = Field(..., ge=0, le=10**15)
    output_tokens: int | None = Field(
        default=None,
        le=10**15,
        description="Omit for an upper-bound estimate using the model's output_token_limit.",
    )
    requests: int = Field(default=1, ge=1)


class UsageReportRequest(BaseModel):
    """Tokens a client actually consumed running a model the server routed it to.

    There is deliberately no ``key_id`` field. Usage is always recorded
    against the caller's own key: a body-supplied key_id would let any
    holder of a valid key burn somebody else's quota, which is the same
    class of mistake as Beta 2's client-supplied ``plan``.
    """

    model_id: str = Field(..., description="Must be a registered model_id.")
    input_tokens: int = Field(default=0, ge=0, le=MAX_REPORTED_TOKENS)
    output_tokens: int = Field(default=0, ge=0, le=MAX_REPORTED_TOKENS)
    requests: int = Field(default=1, ge=1, le=MAX_REPORTED_REQUESTS)
    endpoint: str = Field(default="", max_length=128)
    server_id: str = Field(default="", max_length=128)
    module_id: str = Field(default="", max_length=128)


class UsageReportResponse(BaseModel):
    recorded: bool
    model_id: str
    input_tokens: int
    output_tokens: int
    requests: int
    # The post-write quota state, so a client never has to make a second
    # call to find out whether that report exhausted the model.
    input_remaining: int
    output_remaining: int
    exhausted: bool
    request_id: str


class UsageEstimateResponse(BaseModel):
    model_id: str
    requests: int
    input_tokens: int
    output_tokens: int
    output_tokens_assumed: bool
    input_cost: float
    output_cost: float
    estimated_cost: float
    currency: str
    exceeds_input_token_limit: bool
    exceeds_context_limit: bool
    input_token_limit: int
    context_limit: int
    note: str
    request_id: str


# ---------------------------------------------------------------------------
# Beta 3 — keys
# ---------------------------------------------------------------------------


class KeyAssignmentItem(BaseModel):
    key_id: str
    plan: str
    account_id: str
    user_id: str
    server_ids: list[str]
    allowed_models: list[str]
    note: str
    assigned_at: float


class KeyItem(BaseModel):
    """Credential-free view of a key. No endpoint ever returns the raw
    key string for an existing key — only key rotation, which mints a
    new one, hands a secret back."""

    key_id: str
    key_type: str
    scopes: list[str]
    active: bool
    created_at: float
    expires_at: float | None
    prefix: str
    server_id: str
    usage_count: int
    request_count: int
    usage_cap: int | None
    request_limit: int | None
    rotated_from: str | None
    assignment: KeyAssignmentItem | None = None


class KeyListResponse(BaseModel):
    keys: list[KeyItem]
    count: int
    scope: str = Field(
        default="own",
        description="'all' for an admin caller, 'own' otherwise — a non-admin sees only their key.",
    )
    request_id: str


class KeyImportRequest(BaseModel):
    payload: dict[str, Any] = Field(
        ...,
        description="A Keymaster export object: {\"keys\": [ ... ]}. Contains raw key material, "
        "so it is never logged and never echoed back — the response carries masked ids only.",
    )


class KeyImportResponse(BaseModel):
    imported: int
    skipped: int
    imported_key_ids: list[str]
    skipped_key_ids: list[str]
    request_id: str


class KeyAssignRequest(BaseModel):
    key_id: str
    plan: str | None = None
    account_id: str | None = None
    user_id: str | None = None
    server_ids: list[str] | None = None
    allowed_models: list[str] | None = Field(
        default=None,
        description="Narrows this key to a subset of registered models. Every entry is validated "
        "against the model registry; an unregistered id is rejected with MODEL_NOT_SUPPORTED.",
    )
    note: str | None = None


class KeyAssignResponse(BaseModel):
    assignment: KeyAssignmentItem
    request_id: str


# ---------------------------------------------------------------------------
# Beta 3 — audit
# ---------------------------------------------------------------------------


class AuditItem(BaseModel):
    audit_id: str
    ts: float
    category: str
    action: str
    outcome: str
    actor_key_id: str
    actor_is_admin: bool
    resource_type: str
    resource_id: str
    client_ip: str
    request_id: str
    details: dict[str, Any]


class AuditListResponse(BaseModel):
    events: list[AuditItem]
    count: int
    total: int
    limit: int
    offset: int
    request_id: str


# ---------------------------------------------------------------------------
# Beta 3 — network policy / forced limits (waiter -B/-W/-a/-r)
# ---------------------------------------------------------------------------


class NetworkPolicyEntryItem(BaseModel):
    entry_id: str
    cidr: str
    kind: str
    reason: str
    created_by: str
    created_at: float
    expires_at: float | None = None
    expired: bool = False


class NetworkPolicyResponse(BaseModel):
    entries: list[NetworkPolicyEntryItem]
    count: int
    allow_unlisted_clients: bool
    enabled: bool
    request_id: str


class NetworkPolicyEntryRequest(BaseModel):
    cidr: str = Field(..., description="A single IP or a CIDR range, e.g. 10.0.0.0/8.")
    reason: str = ""
    ttl_seconds: float | None = Field(
        default=None, description="Optional expiry, for a temporary block or a time-boxed grant."
    )


class ForcedLimitItem(BaseModel):
    subject_type: str
    subject_id: str
    requests_per_window: int | None
    tokens_per_window: int | None
    window_seconds: float
    reason: str
    created_at: float


class ForcedLimitRequest(BaseModel):
    subject_type: str = Field(..., description="'key' or 'server'.")
    subject_id: str
    requests_per_window: int | None = Field(default=None, ge=1, le=2**63 - 1)
    tokens_per_window: int | None = Field(default=None, ge=1, le=2**63 - 1)
    window_seconds: float = Field(default=60.0, gt=0)
    reason: str = ""


class ForcedLimitListResponse(BaseModel):
    limits: list[ForcedLimitItem]
    count: int
    request_id: str


class ForcedLimitResponse(BaseModel):
    limit: ForcedLimitItem
    request_id: str


class RateLimitStatusResponse(BaseModel):
    rules: list[dict[str, Any]]
    enabled: bool
    request_id: str


# ---------------------------------------------------------------------------
# Beta 3 — remote deployment
# ---------------------------------------------------------------------------


class ModuleDeployRequest(BaseModel):
    server_ids: list[str] = Field(
        ..., min_length=1, description="Registered, trusted server_ids to push this module to."
    )


class ModuleDeployResponse(BaseModel):
    job_id: str
    status: str
    server_ids: list[str]
    request_id: str


class ModuleFetchResponse(BaseModel):
    job_id: str
    status: str
    request_id: str


class ModuleReceiveResponse(BaseModel):
    """Response to an inbound server-to-server push. The pusher compares
    ``checksum`` against what it sent — a mismatch means the bytes changed
    in flight, and it fails the deployment rather than trusting the 200."""

    module_id: str
    checksum: str
    size_bytes: int
    status: str
    request_id: str


class GenericOkResponse(BaseModel):
    ok: bool = True
    detail: str = ""
    request_id: str


# ---------------------------------------------------------------------------
# T1 v1.0.26.8.0.1 — LM Studio bridge
# ---------------------------------------------------------------------------


class BridgeModel(BaseModel):
    model_id: str
    kind: str = "unknown"
    loaded: bool = False
    architecture: str = ""
    quantization: str = ""
    context_length: int = 0
    max_context_length: int = 0
    publisher: str = ""
    supports_vision: bool = False
    supports_tools: bool = False


class BridgeProbe(BaseModel):
    base_url: str
    reachable: bool
    usable: bool = False
    latency_ms: float = 0.0
    model_count: int = 0
    loaded_count: int = 0
    native_api: bool = False
    cors_enabled: bool | None = None
    cors_allow_origin: str = ""
    error: str = ""
    error_code: str = ""


class BridgeStatusResponse(BaseModel):
    enabled: bool
    configured_url: str
    probe: BridgeProbe | None = None
    discovered: list[BridgeProbe] = Field(default_factory=list)
    request_id: str


class BridgeModelsResponse(BaseModel):
    base_url: str
    models: list[BridgeModel]
    count: int
    loaded_count: int
    request_id: str


class BridgeChatMessage(BaseModel):
    role: str
    # ``content`` is str for a plain message and a list of parts for a
    # multimodal one (OpenAI's own shape). Typed as Any because
    # constraining it here would reject a valid vision request that LM
    # Studio itself accepts, and the far side is the real validator.
    content: Any


class BridgeChatRequest(BaseModel):
    messages: list[BridgeChatMessage]
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    stream: bool = False
    base_url: str | None = None


class BridgeChatResponse(BaseModel):
    model: str
    content: str
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    base_url: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)
    request_id: str


# ---------------------------------------------------------------------------
# T1 v1.0.26.8.0.1 — HyperLink
# ---------------------------------------------------------------------------


class HyperLinkEndpoint(BaseModel):
    url: str
    kind: str
    priority: int
    note: str = ""


class HyperLinkEndpointsResponse(BaseModel):
    server_name: str
    t1_version: str
    endpoints: list[HyperLinkEndpoint]
    tailscale: bool
    reachable_off_lan: bool
    #: This installation's stable identifier (0.72.4). A client pins it
    #: at pairing time and re-checks it on every reconnection: a name can
    #: be claimed by any machine on the network, this cannot. See
    #: ``hypernix.hyperlink.identity``.
    server_fingerprint: str = ""
    #: Whether this server accepts keyless connections from trusted
    #: networks at all, and whether the *caller's own* origin qualifies.
    #: The second is what lets an app say "this network can connect
    #: without a key" instead of making the user find out by failing.
    trusted_network: bool = False
    keyless_available_here: bool = False
    #: How this caller was classified: loopback | tailnet | lan | public.
    origin_trust: str = ""
    request_id: str


class HyperLinkPeer(BaseModel):
    """One machine on the tailnet. A candidate, never a trusted server.

    ``verified`` is always ``false`` and is present to say so in the
    payload rather than only in the documentation: nothing in peer
    discovery authenticates anything, and ``name``/``server_name`` are
    what a peer calls itself, which any machine can claim.
    """

    name: str
    address: str
    url: str
    online: bool = False
    reachable: bool = False
    t1_version: str = ""
    server_name: str = ""
    detail: str = ""
    os: str = ""
    verified: bool = False


class HyperLinkPeersResponse(BaseModel):
    peers: list[HyperLinkPeer] = Field(default_factory=list)
    count: int = 0
    reachable: int = 0
    tailscale: bool = False
    detail: str = ""
    request_id: str


class PairingCreateRequest(BaseModel):
    label: str = ""
    scopes: list[str] | None = None
    ttl_seconds: float | None = None


class PairingCodeResponse(BaseModel):
    code: str
    expires_at: float
    seconds_remaining: float
    scopes: list[str]
    label: str = ""
    qr_payload: dict[str, Any] = Field(default_factory=dict)
    endpoints: list[HyperLinkEndpoint] = Field(default_factory=list)
    request_id: str


class PairingRedeemRequest(BaseModel):
    code: str
    device_name: str
    platform: str = "ios"
    app_version: str = ""


class PairingRedeemResponse(BaseModel):
    """The one and only time the device token is transmitted."""

    device_id: str
    device_token: str
    name: str
    scopes: list[str]
    server_name: str = ""
    t1_version: str = ""
    request_id: str


class DeviceSummary(BaseModel):
    device_id: str
    name: str
    platform: str
    app_version: str
    scopes: list[str]
    paired_by: str
    created_at: float
    last_seen: float | None = None
    last_address: str = ""
    revoked: bool = False
    revoked_at: float | None = None


class DeviceListResponse(BaseModel):
    devices: list[DeviceSummary]
    count: int
    request_id: str


class DeviceResponse(BaseModel):
    device: DeviceSummary
    request_id: str


class SessionCreateRequest(BaseModel):
    title: str = ""
    model_id: str = ""
    backend: str = ""
    system_prompt: str = ""


class SessionUpdateRequest(BaseModel):
    title: str | None = None
    model_id: str | None = None
    backend: str | None = None
    system_prompt: str | None = None
    archived: bool | None = None


class SessionSummary(BaseModel):
    session_id: str
    title: str
    owner: str
    device_id: str = ""
    model_id: str = ""
    backend: str = ""
    system_prompt: str = ""
    created_at: float
    #: When the conversation last said anything — a prompt or a reply.
    updated_at: float
    #: When anything about it last changed, a rename included. Defaulted
    #: rather than required so a server reading rows written before the
    #: column existed still validates.
    touched_at: float = 0.0
    archived: bool = False
    message_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionListResponse(BaseModel):
    sessions: list[SessionSummary]
    count: int
    request_id: str


class SessionResponse(BaseModel):
    session: SessionSummary
    request_id: str


class MessageSummary(BaseModel):
    message_id: str
    session_id: str
    seq: int
    role: str
    content: str
    model_id: str = ""
    attachment_ids: list[str] = Field(default_factory=list)
    created_at: float
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class MessageListResponse(BaseModel):
    session_id: str
    messages: list[MessageSummary]
    count: int
    request_id: str


class MessageEditRequest(BaseModel):
    content: str
    #: Drop everything after the edited message. On by default, because
    #: what came after was written in reply to the *old* text: leaving
    #: it makes the transcript a record of the model answering a
    #: question nobody asked, and that transcript is what gets sent as
    #: context on the next turn.
    truncate: bool = True
    #: The edit, signed (see hypernix.hyperlink.signing), action "edit".
    signature: dict[str, Any] | None = None


class MessageEditResponse(BaseModel):
    message: MessageSummary
    #: What the edit cost, so a client can say "this will remove 11
    #: messages" rather than silently removing them.
    removed: list[MessageSummary] = Field(default_factory=list)
    removed_count: int = 0
    request_id: str


class DatasetPick(BaseModel):
    """Part of an attached dataset to give the model (0.72.8a3).

    JSONL, JSON, Parquet, CSV/TSV, Arrow, text and Markdown. See
    :mod:`hypernix.hyperlink.datasets`.
    """

    file_id: str
    #: "0-20", "100-", "5", "-10" (the last 10). Empty: the first 20 rows,
    #: or the whole file when it is small.
    rows: str = ""
    columns: list[str] = Field(default_factory=list)
    #: Only rows (or lines) containing this; "re:<pattern>" for a regex. In a
    #: Markdown file with no rows given, the section under the heading that matches.
    query: str = ""
    #: A random sample of this many rows instead of a range.
    sample: int = Field(0, ge=0, le=2000)
    seed: int = 0
    #: How rows are written: auto, jsonl, table or text.
    style: str = Field("auto", pattern="^(auto|jsonl|table|text)$")
    max_chars: int = Field(12_000, ge=500, le=100_000)


class HyperLinkChatRequest(BaseModel):
    content: str = ""
    attachment_ids: list[str] = Field(default_factory=list)
    #: Parts of dataset files to put in front of the model with this message.
    datasets: list[DatasetPick] = Field(default_factory=list)
    #: A /code sandbox this conversation works in: the model gets tools to
    #: read, write, search and run its files and use git there (0.72.8a3).
    code_sandbox_id: str | None = None
    model_id: str | None = None
    backend: str | None = None          # "lmstudio" (default) | "registry"
    temperature: float | None = None
    max_tokens: int | None = None
    token_budget: int = 8000
    stream: bool = False
    #: Answer the conversation's last message instead of adding one.
    #: What an edit or a resend needs: the edited message is already the
    #: last one (everything after it was removed), and sending its text
    #: again would put the same question in the thread twice.
    regenerate: bool = False
    #: The prompt, signed when Send was pressed (hypernix.hyperlink.signing):
    #: action "send", or "resend" for a regenerate. Required when the
    #: server sets T1_HYPERLINK_REQUIRE_SIGNED=1.
    signature: dict[str, Any] | None = None


class HyperLinkPingRequest(BaseModel):
    """``POST /hyperlink/ping``: sent when Send is pressed, answered
    without a model. An empty body is not a ping."""

    #: Unix time (seconds, fractions allowed) when Send was pressed.
    sent_at: float
    #: The chat (or code) session the prompt is for, if there is one yet.
    chat_session_id: str = ""
    #: Signed with action "ping"; the server session id may be empty on
    #: the first ping, which is how the app learns it.
    signature: dict[str, Any]


class HyperLinkPingResponse(BaseModel):
    pong: bool = True
    #: This server process. Prompts are signed with it; it changes when
    #: the server restarts, and then the app pings again.
    server_session_id: str
    #: Who the server takes the sender to be: what prompts are signed as.
    signer: str
    received_at: float
    #: Seconds between Send being pressed and the ping arriving.
    transit_seconds: float
    #: How long the app should wait for a ping before saying the server
    #: is not answering.
    ping_timeout_seconds: float = 4.0
    request_id: str = ""


class HyperLinkChatResponse(BaseModel):
    session_id: str
    user_message: MessageSummary
    assistant_message: MessageSummary
    model_id: str
    backend: str
    request_id: str


class AttachmentSummary(BaseModel):
    file_id: str
    sha256: str
    filename: str
    content_type: str
    size_bytes: int
    owner: str
    device_id: str = ""
    session_id: str = ""
    created_at: float
    is_image: bool = False
    is_text: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class AttachmentResponse(BaseModel):
    file: AttachmentSummary
    request_id: str


class AttachmentListResponse(BaseModel):
    files: list[AttachmentSummary]
    count: int
    total_bytes: int
    request_id: str


class HFResolveRequest(BaseModel):
    """Either link, or both. That is the whole point of the endpoint."""

    page_url: str = ""
    file_url: str = ""
    prefer: str = "strict"              # strict | file | page
    include_vision: bool = True
    offline: bool = False


class HFFile(BaseModel):
    filename: str
    url: str
    size_bytes: int = 0
    role: str = "weights"
    part_index: int = 0
    part_total: int = 0
    sha256: str = ""


class HFResolveResponse(BaseModel):
    repo_id: str
    revision: str
    host: str
    quantization: str = ""
    gated: bool = False
    private: bool = False
    license: str = ""
    total_bytes: int = 0
    total_size_human: str = ""
    file_count: int = 0
    is_split: bool = False
    has_vision: bool = False
    primary_file: str = ""
    files: list[HFFile] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    metadata_from_api: bool = False
    request_id: str


# ---------------------------------------------------------------------------
# T1 v1.0.26.8.1.0 — auth undo/redo and backups
# ---------------------------------------------------------------------------


class AuthUndoResponse(BaseModel):
    direction: str
    entry: dict[str, Any]
    can_undo: bool
    can_redo: bool
    request_id: str


class AuthHistoryResponse(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    can_undo: bool = False
    can_redo: bool = False
    next_undo: dict[str, Any] | None = None
    next_redo: dict[str, Any] | None = None
    request_id: str


class BackupSummary(BaseModel):
    backup_id: str
    created_at: float
    format_version: int
    t1_version: str = ""
    hypernix_version: str = ""
    sections: dict[str, int] = Field(default_factory=dict)
    checksums: dict[str, str] = Field(default_factory=dict)
    attachment_count: int = 0
    label: str = ""
    created_by: str = ""
    excluded: dict[str, str] = Field(default_factory=dict)
    size_bytes: int = 0
    filename: str = ""


class BackupListResponse(BaseModel):
    backups: list[BackupSummary]
    count: int
    sections_captured: list[str] = Field(default_factory=list)
    request_id: str


class BackupCreateRequest(BaseModel):
    label: str = ""


class BackupRestoreRequest(BaseModel):
    backup_id: str
    #: ``None`` means "decide from ?confirm" — a restore without an
    #: explicit confirmation is a dry run.
    dry_run: bool | None = None
    sections: list[str] = Field(default_factory=list)


class BackupRestoreResponse(BaseModel):
    backup_id: str
    dry_run: bool
    created_at: float
    label: str = ""
    sections: list[dict[str, Any]] = Field(default_factory=list)
    excluded: dict[str, str] = Field(default_factory=dict)
    note: str = ""
    request_id: str


# ---------------------------------------------------------------------------
# 0.72.1 — HyperLink model downloads
# ---------------------------------------------------------------------------


class HFDownloadRequest(BaseModel):
    """Either a ``repo_id``, or links to resolve into one."""

    repo_id: str = ""
    revision: str = "main"
    filenames: list[str] = Field(default_factory=list)
    kind: str = "auto"                  # auto | gguf | pytorch
    page_url: str = ""
    file_url: str = ""
    prefer: str = "strict"


class HFDownloadResponse(BaseModel):
    job_id: str
    repo_id: str
    revision: str
    filenames: list[str] = Field(default_factory=list)
    kind: str = "auto"
    request_id: str


class DownloadedModelsResponse(BaseModel):
    models: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    directory: str = ""
    request_id: str


class ModelLinkRequest(BaseModel):
    """A model already on the server, to list in HyperLink by symlink."""

    #: Absolute path on the server: a .gguf, a folder with one in it, or a
    #: hyperNix0x-v2 model folder.
    path: str
    #: What to call it in the models folder. Defaults to the path's name.
    name: str = ""


class ModelLinkResponse(BaseModel):
    name: str
    #: The link, inside the models folder.
    path: str
    #: What it points at.
    linked_to: str
    #: "gguf" | "folder" | "hypernix" when made; "removed" when unlinked.
    kind: str
    request_id: str


class RunnerLoadRequest(BaseModel):
    model_id: str
    #: Layers to put on the GPU. None means work it out from what is
    #: free; somebody who has tuned their own machine should not have
    #: their number second-guessed.
    gpu_layers: int | None = None
    backend: str = "auto"
    context_length: int | None = None
    #: The model's layer count, when the caller knows it. Without one, a
    #: partial offload has no denominator and the plan is all-or-nothing.
    total_layers: int | None = None
    #: The vision projector: None finds the mmproj-*.gguf beside the
    #: model, "" loads none, a path loads that one.
    mmproj: str | None = None
    #: CPU offloading (0.72.8rc1): a mixture-of-experts model's experts in
    #: system RAM -- 0 none, -1 every layer's, N the first N layers' --
    #: so the rest fits on the GPU.
    cpu_moe: int = 0
    #: The KV cache in system RAM rather than VRAM.
    kv_on_cpu: bool = False
    #: Backend "strife": a Strife build registered on this machine with
    #: ``hnx strife build`` (or "builtin"). A name only, never a path.
    strife_build: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9._-]{0,47}$")


class RunnerAutoRequest(BaseModel):
    #: "last": the model loaded last that is still here. "most": the one
    #: loaded most often.
    prefer: str = "last"
    #: Say what would be loaded, and load nothing.
    dry_run: bool = False


class RunnerStatusResponse(BaseModel):
    loaded: bool = False
    model: dict[str, Any] = Field(default_factory=dict)
    base_url: str = ""
    backends: list[str] = Field(default_factory=list)
    #: Strife builds this machine's owner registered (``hnx strife build``),
    #: each usable as ``strife_build`` with backend "strife".
    strife_builds: list[dict[str, Any]] = Field(default_factory=list)
    #: Whether an unload actually stopped something. Unloading nothing is
    #: a success, and the caller may still want to know.
    was_running: bool = False
    request_id: str


class RunnerPlanResponse(BaseModel):
    model_id: str = ""
    path: str = ""
    placement: dict[str, Any] = Field(default_factory=dict)
    model: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class NoodleRunRequest(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class NoodleToolsResponse(BaseModel):
    tools: list[dict[str, Any]] = Field(default_factory=list)
    names: list[str] = Field(default_factory=list)
    #: The flags matter as much as the list. A client that shows "run a
    #: command" on a server with execution off produces a button that
    #: always fails; the honest version greys it out.
    execute_enabled: bool = False
    web_search_enabled: bool = True
    memory_enabled: bool = False
    workspace: str = ""
    request_id: str


class NoodleWorkspaceResponse(BaseModel):
    workspace: str = ""
    files: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    total_bytes: int = 0
    request_id: str


class CompactRequest(BaseModel):
    session_id: str
    #: Report what would happen and change nothing. The default is False
    #: because the endpoint's name is a verb, but every caller should try
    #: this first — compaction is not reversible from the model's side.
    dry_run: bool = False
    #: Turns at the end of the conversation never compacted, whatever the
    #: scope says. The recent exchange is what the next reply answers.
    keep_recent: int = 4


class CompactResponse(BaseModel):
    session_id: str
    scope: str = ""
    #: What was (or would be) replaced, and what it costs.
    plan: dict[str, Any] = Field(default_factory=dict)
    applied: bool = False
    #: The summary that replaced them, when one was written.
    summary_message_id: str = ""
    summary: str = ""
    #: "model" or "extractive". Worth reporting: an extractive summary is
    #: quotes rather than prose, and a caller may want to try again once
    #: a model is reachable.
    summarised_by: str = ""
    messages_compacted: int = 0
    request_id: str


class MemoryCreateRequest(BaseModel):
    content: str
    category: str = ""
    #: "manual" when a person wrote it, "auto" when the model did. Kept
    #: because somebody deleting "you dislike Python" needs to be able to
    #: see where that idea came from.
    source: str = "manual"
    #: Which conversation an auto memory was learned in.
    session_id: str = ""
    pinned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryUpdateRequest(BaseModel):
    memory_id: str
    content: str | None = None
    category: str | None = None
    pinned: bool | None = None
    metadata: dict[str, Any] | None = None


class MemoryResponse(BaseModel):
    memory: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class MemoryListResponse(BaseModel):
    memories: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    #: How many of these the model wrote by itself. Shown on a settings
    #: screen next to the budget, because "the assistant has decided 64
    #: things about me" is worth knowing without counting.
    auto_count: int = 0
    request_id: str


class HardwareResponse(BaseModel):
    """One sample of what the machine is doing.

    Every measurement is optional and `unavailable` says what could not
    be read. A snapshot that invented a zero would be a dashboard
    confidently reporting an overloaded machine as idle.
    """

    sampled_at: float = 0.0
    hostname: str = ""
    platform: str = ""
    uptime_seconds: float | None = None
    process_uptime_seconds: float = 0.0
    cpu: dict[str, Any] = Field(default_factory=dict)
    memory: dict[str, Any] = Field(default_factory=dict)
    swap: dict[str, Any] = Field(default_factory=dict)
    disks: list[dict[str, Any]] = Field(default_factory=list)
    gpus: list[dict[str, Any]] = Field(default_factory=list)
    unavailable: list[str] = Field(default_factory=list)
    request_id: str


class UptimeResponse(BaseModel):
    """How long the server and the machine have been up.

    Separate from the hardware snapshot because it needs no credential
    beyond an ordinary one: "when did this restart" explains a dropped
    session, and is not a description of somebody's hardware.
    """

    process_uptime_seconds: float = 0.0
    machine_uptime_seconds: float | None = None
    started_at: float = 0.0
    server_name: str = ""
    t1_version: str = ""
    request_id: str


class GenerationStopResponse(BaseModel):
    """What Stop actually stopped. An empty list is a success."""

    stopped: list[str] = Field(default_factory=list)
    count: int = 0
    request_id: str


class GenerationListResponse(BaseModel):
    generations: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    request_id: str


class LoadedModelsResponse(BaseModel):
    """``GET /hyperlink/models/loaded``: every model loaded now, on any
    backend, and which one answers when nobody picks (0.72.8)."""

    models: list[dict[str, Any]] = Field(default_factory=list)
    default: str = ""
    request_id: str = ""


class BackendsResponse(BaseModel):
    """Every thing that could answer a message, and whether it can now.

    "No models" and "a model is loaded but the thing that serves it is
    switched off" look identical from outside and need completely
    different actions.
    """

    backends: list[dict[str, Any]] = Field(default_factory=list)
    #: The one a message would go to right now, or "" when none would.
    active: str = ""
    request_id: str


class PreferencesRequest(BaseModel):
    """A partial update. Every field optional, and that is the point.

    ``None`` means "leave it alone", so a client that knows about six
    settings cannot blank the four it has never heard of by sending them
    as defaults — which is what a whole-object PUT does the first time
    the app and the server disagree about the field list.
    """

    display_name: str | None = None
    bio: str | None = None
    system_prompt: str | None = None
    effort: str | None = None
    context_minimum: int | None = None
    context_maximum: int | None = None
    backup_model: str | None = None
    backend: str | None = None
    tools_enabled: bool | None = None
    auto_memory: bool | None = None
    auto_compact: bool | None = None
    model_titles: bool | None = None


class PreferencesResponse(BaseModel):
    preferences: dict[str, Any] = Field(default_factory=dict)
    #: The effort levels and bounds this server accepts, so the app does
    #: not carry its own copy of a list the server owns.
    effort_levels: list[str] = Field(default_factory=list)
    context_floor: int = 0
    context_ceiling: int = 0
    max_system_prompt: int = 0
    #: Every clamp and correction applied, in words. Silently storing
    #: something other than what somebody typed is how a settings screen
    #: becomes untrustworthy.
    notes: list[str] = Field(default_factory=list)
    request_id: str


class UpgradeResponse(BaseModel):
    """What this server is running, and the commands to change it.

    The commands are not generic advice. They name `sys.executable`,
    because "run pip install -U hypernix" on a machine with a system
    Python, a pyenv and the venv the service actually uses is advice
    that succeeds loudly and upgrades the wrong installation.
    """

    installation: dict[str, Any] = Field(default_factory=dict)
    commands: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    request_id: str


class ModelCatalogueResponse(BaseModel):
    """Every model this server can offer, from every source it has.

    `sources` is not decoration. An empty `models` means two completely
    different things — this server has no models, or LM Studio is not
    running — and the app showed the same blank picker for both because
    the only thing it had was the list.
    """

    models: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0
    sources: list[dict[str, Any]] = Field(default_factory=list)
    request_id: str


# ---------------------------------------------------------------------------
# Inference (T1 v1.0.26.9.2.1)
#
# The governed inference surface. /bridge/lmstudio/* is a pass-through: it
# hands the caller's model string straight to LM Studio, so the registry,
# the routing cascade and the quota never see the request. These do the
# opposite — the server resolves the model, applies the plan's cascade,
# refuses an exhausted key before any work happens, and meters what was
# actually spent — which is the design principle the rest of the API is
# built on, applied to the one path that had escaped it.
# ---------------------------------------------------------------------------


class InferenceMessage(BaseModel):
    role: str
    #: Text, or OpenAI's list of parts -- ``{"type": "text", "text": ...}``
    #: and ``{"type": "image_url", "image_url": {"url": "data:..."}}``.
    content: str | list[dict[str, Any]]


class InferenceChatRequest(BaseModel):
    model: str
    messages: list[InferenceMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    #: Let the routing engine substitute when the named model is
    #: exhausted or unavailable. Off by default: a silent substitution is
    #: the thing the spec forbids, so asking for it has to be explicit.
    allow_fallback: bool = False


class InferenceCompletionRequest(BaseModel):
    model: str
    prompt: str
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    allow_fallback: bool = False


class InferenceResponse(BaseModel):
    #: What actually ran. Differs from the requested model when the
    #: cascade substituted, which is why it is reported rather than
    #: echoed back.
    model: str
    requested_model: str
    content: str
    finish_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    currency: str = "USD"
    #: Where the answer came from, as an address. Kept for clients that
    #: predate ``backend_name``.
    backend: str = ""
    #: Which backend answered: ``hypernix`` (this server's own runner) or
    #: ``lmstudio``.
    backend_name: str = ""
    substituted: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class InferenceRelayRequest(BaseModel):
    """``POST /inference/relay``: a document longer than the model's
    context, read in hops by small-context instances (0.72.8)."""

    model: str
    question: str = Field(min_length=1)
    document: str = ""
    #: ``chain`` (hops in series, notes carried) or ``map`` (parts
    #: digested in parallel, then folded and answered).
    mode: str = "chain"
    #: Instances to rotate through. 0: every instance of the runner's
    #: pool, or 1. Capped by ``T1_RELAY_MAX_INSTANCES``.
    instances: int = Field(default=0, ge=0)
    #: The context of one instance. Default: the registry's
    #: ``context_limit`` for the model.
    context_tokens: int | None = Field(default=None, ge=256)
    #: How long the carried notes may grow. Default: a sixth of the context.
    notes_tokens: int | None = Field(default=None, ge=32)
    #: The answer's length. Default: a quarter of the usable context, at most
    #: 512 -- so a 512-token model (HyperNix.3.1-mini) can relay at all.
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = 0.2
    allow_fallback: bool = False
    #: Plan and price it, run nothing, record nothing.
    estimate_only: bool = False


class InferenceRelayResponse(BaseModel):
    model: str
    requested_model: str
    #: Empty when ``estimate_only``.
    content: str = ""
    mode: str
    instances: int
    #: What the relay planned: parts, calls, worst-case tokens, and
    #: ``overhead_factor`` -- relay tokens over one big read's.
    plan: dict[str, Any]
    #: Every call made, in the order it finished.
    hops: list[dict[str, Any]] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    #: What the hops actually cost (0 when ``estimate_only``).
    cost: float = 0.0
    #: The worst case before it ran, and what one big read would cost.
    estimated_cost: float = 0.0
    direct_cost: float = 0.0
    currency: str = "USD"
    backend: str = ""
    backend_name: str = ""
    substituted: bool = False
    estimate_only: bool = False
    request_id: str = ""


class InferenceEmbeddingsRequest(BaseModel):
    model: str
    input: list[str]


class InferenceEmbeddingsResponse(BaseModel):
    model: str
    embeddings: list[list[float]] = Field(default_factory=list)
    dimensions: int = 0
    input_tokens: int = 0
    backend: str = ""
    backend_name: str = ""
    request_id: str


class InferenceTokenCountRequest(BaseModel):
    model: str
    #: Exactly one of these. Counting what you are about to send is the
    #: point, so both shapes a caller might send are accepted.
    text: str | None = None
    messages: list[InferenceMessage] | None = None


class InferenceTokenCountResponse(BaseModel):
    model: str
    tokens: int
    #: What this many input tokens would cost on this model, before the
    #: reply. A caller sizing a prompt against a spend cap needs this
    #: before it commits, not after.
    estimated_input_cost: float = 0.0
    currency: str = "USD"
    remaining_input_tokens: int | None = None
    method: str = ""
    request_id: str


class InferenceBackend(BaseModel):
    name: str
    kind: str
    reachable: bool
    detail: str = ""
    address: str = ""
    #: The one model this backend serves, when it serves exactly one (the
    #: HyperNix runner). Empty for LM Studio, which decides for itself.
    model_id: str = ""


class InferenceBackendsResponse(BaseModel):
    backends: list[InferenceBackend] = Field(default_factory=list)
    default: str = ""
    request_id: str


# ---------------------------------------------------------------------------
# 0.72.4 — training administration
# ---------------------------------------------------------------------------


class TrainingRunItem(BaseModel):
    """One run, as ``training.monitor`` reconciled it.

    ``percent`` and ``eta_seconds`` are ``None`` rather than ``0`` when
    the trainer never declared a schedule — a dashboard that renders 0%
    for a job two hours in states something false with confidence.
    """

    run_id: str
    name: str = ""
    state: str = ""
    epoch: int = 0
    total_epochs: int = 0
    step: int = 0
    total_steps: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    loss_history: list[float] = Field(default_factory=list)
    checkpoints: list[str] = Field(default_factory=list)
    model: str = ""
    started_at: float = 0.0
    updated_at: float = 0.0
    finished_at: float | None = None
    error: str = ""
    job_id: str = ""
    pid: int = 0
    log_path: str = ""
    percent: float | None = None
    eta_seconds: float | None = None
    is_active: bool = False


class TrainingRunListResponse(BaseModel):
    runs: list[TrainingRunItem] = Field(default_factory=list)
    count: int = 0
    active: int = 0
    root: str = ""
    request_id: str


class TrainingRunResponse(BaseModel):
    run: TrainingRunItem
    request_id: str


class TrainingLogResponse(BaseModel):
    run_id: str
    #: Empty with a populated ``detail`` when the run has no log — a
    #: run started outside the launcher has nowhere to read from, and
    #: that is not an error worth a 404 for the whole run.
    log: str = ""
    lines: int = 0
    path: str = ""
    detail: str = ""
    request_id: str


class TrainingCheckpointItem(BaseModel):
    path: str
    exists: bool = False
    size_bytes: int = 0
    modified_at: float | None = None


class TrainingCheckpointListResponse(BaseModel):
    run_id: str
    checkpoints: list[TrainingCheckpointItem] = Field(default_factory=list)
    count: int = 0
    request_id: str


class TrainingResourcesResponse(BaseModel):
    gpus: list[dict[str, Any]] = Field(default_factory=list)
    cpu_percent: float | None = None
    ram_total_mb: int | None = None
    ram_used_mb: int | None = None
    ram_percent: float | None = None
    request_id: str


class TrainingControlResponse(BaseModel):
    run: TrainingRunItem
    action: str
    note: str = ""
    request_id: str


# ---------------------------------------------------------------------------
# HyperLink sync, notifications and search (0.72.4.post9)
# ---------------------------------------------------------------------------


class SyncChange(BaseModel):
    seq: int
    kind: str
    entity: str
    entity_id: str
    created_at: float
    session_id: str | None = None
    device_id: str | None = None
    payload: dict[str, Any] | None = None


class SyncPageResponse(BaseModel):
    changes: list[SyncChange]
    cursor: int
    more: bool
    # True when the client's cursor predates the oldest surviving row,
    # so replaying the log can no longer bring it up to date. It must
    # refetch state and restart the feed at `head`.
    resync_required: bool
    head: int
    request_id: str


class SyncClaimRequest(BaseModel):
    client_msg_id: str = Field(min_length=1, max_length=128)


class SyncClaimResponse(BaseModel):
    # False means an earlier attempt already did this work; `result`
    # carries what it produced, and `settled` says whether it finished.
    fresh: bool
    client_msg_id: str
    settled: bool
    result: dict[str, Any]
    request_id: str


class PushRegisterRequest(BaseModel):
    # Hex, 64-200 characters. Never echoed back -- responses carry the
    # fingerprint instead.
    token: str = Field(min_length=64, max_length=200)
    platform: str = "ios"
    bundle_id: str = ""
    environment: str = "production"
    events: list[str] | None = None


class PushRegistrationSummary(BaseModel):
    registration_id: str
    device_id: str
    fingerprint: str
    platform: str
    bundle_id: str
    environment: str
    events: list[str]
    enabled: bool
    created_at: float
    updated_at: float
    last_delivery_at: float
    failure_count: int


class PushRegistrationResponse(BaseModel):
    registration: PushRegistrationSummary
    request_id: str


class PushRegistrationListResponse(BaseModel):
    registrations: list[PushRegistrationSummary]
    count: int
    pending: int
    request_id: str


class PushEventsRequest(BaseModel):
    events: list[str]


class SearchSnippet(BaseModel):
    # Offsets, not markup: the client decides how a match is drawn.
    text: str
    ranges: list[list[int]]
    truncated_start: bool
    truncated_end: bool


class SearchHit(BaseModel):
    session_id: str
    title: str
    score: float
    updated_at: float
    matched_terms: list[str]
    message_id: str | None = None
    role: str | None = None
    created_at: float | None = None
    snippet: SearchSnippet | None = None


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    # How many rows were looked at, and whether that was all of them.
    # A silent partial answer reads as "the conversation is gone".
    scanned: int
    capped: bool
    terms: list[str]
    request_id: str


class HypercompressSizeResponse(BaseModel):
    """``/chat/hypercompress/size``: how far a too-big system prompt is
    squeezed for this owner. 1 is a third of the context, 2 a fifth."""

    size: int = 1
    share: str = "1/3"
    changed: bool = False
    request_id: str = ""


class HypercompressRequest(BaseModel):
    """Compress a system prompt by hand, to see what a turn would send."""

    text: str = Field(..., min_length=1, max_length=200_000)
    context_length: int = Field(..., ge=256, le=4_194_304)
    #: 1 or 2; the owner's setting when left out.
    size: int | None = None
    #: The rest of the prompt (the conversation), in tokens. 0 compresses
    #: whenever the text is over its share.
    other_tokens: int = Field(0, ge=0)
    #: Compress to the share even if the whole prompt would fit.
    force: bool = False


class HypercompressResponse(BaseModel):
    text: str
    applied: bool = False
    size: int = 1
    share: str = "1/3"
    before_tokens: int = 0
    after_tokens: int = 0
    target_tokens: int = 0
    request_id: str = ""


class DocumentCreateRequest(BaseModel):
    """``POST /hyperlink/files/document``: a document a model wrote, kept
    as a file the person can download from the app (0.72.8)."""

    title: str = Field("", max_length=200)
    #: The file name; ``.md`` is added for Markdown when it has none.
    filename: str = Field("", max_length=200)
    content: str = Field(..., min_length=1, max_length=2_000_000)
    format: str = Field("markdown", pattern="^(markdown|text)$")
    session_id: str = ""


class DocumentResponse(BaseModel):
    file: AttachmentSummary
    #: Where the app downloads it, with the person's own credential.
    download_path: str
    request_id: str


class ChatRingResponse(BaseModel):
    """``GET /hyperlink/sessions/{id}/ring``: the two rings beside the
    chat box (0.72.8). ``inner`` is the context; ``outer`` the person's
    usage allowance, or GPU or CPU load when there is no allowance."""

    session_id: str
    inner: dict[str, Any]
    outer: dict[str, Any]
    request_id: str = ""


# ---------------------------------------------------------------------------
# /maintenance and /util (T1 v1.2.26.12.0.1)
# ---------------------------------------------------------------------------


class MaintenanceTimer(BaseModel):
    """A pending reboot or update. ``seconds_left`` is from when the
    response was built; ``due_at`` is the Unix time it fires."""

    kind: str
    due_at: float
    scheduled_at: float
    seconds_left: float
    scheduled_by: str
    reason: str = ""


class MaintenancePingResponse(BaseModel):
    """``GET /maintenance/ping``: the server is up and this credential
    works. ``server_time`` lets the app show clock drift; the round trip
    is measured by the app, not reported."""

    pong: bool = True
    server_time: float
    t1_version: str
    version: str
    uptime_seconds: float
    pending: list[MaintenanceTimer] = Field(default_factory=list)
    request_id: str


class MaintenanceTimerRequest(BaseModel):
    """``POST /maintenance/reboot-timer`` and ``/maintenance/update-timer``.
    Scheduling again replaces the pending timer of that kind."""

    delay_seconds: int = Field(..., ge=10, le=86_400)
    reason: str = Field("", max_length=200)


class MaintenanceTimerResponse(BaseModel):
    """The timer of one kind, or ``timer: null`` when none is pending.

    ``action`` says what "reboot" or "update" does on this server, so the
    app can show it before anyone taps confirm. ``available`` is false
    (with ``unavailable_reason``) when this install cannot do it at all,
    such as an update on an editable install. ``last_result`` is the
    outcome of the last timer of this kind that fired in this process.
    """

    kind: str
    timer: MaintenanceTimer | None = None
    action: str
    available: bool = True
    unavailable_reason: str = ""
    last_result: str = ""
    request_id: str


class ConnectionEntry(BaseModel):
    address: str
    first_seen: float
    last_seen: float
    idle_seconds: float
    requests: int
    in_flight: int
    last_path: str = ""
    user_agent: str = ""


class PairedDeviceActivity(BaseModel):
    device_id: str
    name: str
    platform: str = ""
    app_version: str = ""
    last_seen: float | None = None
    last_address: str = ""


class ConnectionsResponse(BaseModel):
    """``GET /util/get-connections``: who is talking to this server.

    ``clients`` is by address, from the last 15 minutes of requests
    (paths only, never query strings). ``devices`` is every paired
    device and when it was last seen. ``generations`` is what is
    generating right now, for every caller.
    """

    clients: list[ConnectionEntry]
    devices: list[PairedDeviceActivity]
    generations: list[dict[str, Any]]
    in_flight: int
    window_seconds: float
    request_id: str


class DebugLogEntry(BaseModel):
    seq: int
    time: float
    level: str
    logger: str
    message: str


class DebugLogResponse(BaseModel):
    """``GET /util/debug/log``: the newest log records this process kept.

    Pass ``after=<last seq>`` to read only what is new since the last
    call. ``capacity`` is how many records the ring holds.
    """

    entries: list[DebugLogEntry]
    capacity: int
    last_seq: int
    request_id: str
