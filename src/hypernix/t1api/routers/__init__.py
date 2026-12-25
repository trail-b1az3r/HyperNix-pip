"""t1api.routers — one module per resource group, matching the spec's
'PRIMARY ENDPOINT SET'.

Beta 1 wired: health, auth, models, usage, config.
Beta 2 added: servers, modules, jobs, events, billing.
Beta 3 adds: keys (the spec's 28–30, previously unimplemented), audit,
and security (network policy + forced limits).
T1 v1.2.26.12.0.1 adds: maintenance -- ``/maintenance/ping``, the
``/maintenance/reboot-timer`` and ``/maintenance/update-timer`` timers,
``/util/get-connections`` and ``/util/debug/log``.
T1 v1.0.26.8.0.1 adds: bridge (the LM Studio bridge) and hyperlink (the
phone-facing surface — pairing, sessions, files, Hugging Face
resolution). Both are documented in ``wiki/T1-API.md``; neither is in
the original spec's endpoint list because neither existed when it was
written.
T1 v1.0.26.8.1.0 adds: authundo (``/t1/auth/undo`` and ``/t1/auth/redo``,
aliased under ``/auth/t1/``) and backup (``/backup/list``,
``/backup/restore``).
T1 v1.0.26.9.2.3 adds: accounts — a web sign-up flow, so a person can
obtain their first T1 key without somebody who already has one minting it
for them. Off by default (``T1_ACCOUNTS_ENABLED``), and its routes 404
rather than 403 when off: a deployment without accounts should not
advertise that it could have them.
T1 v1.0.26.9.2.1 adds: inference — the governed generation surface.
``/bridge/lmstudio/*`` is a pass-through that never consults the
registry, the cascade or the quota; ``/inference/*`` is the same
capability with every one of those applied.
0.72.6 adds: t2c — ``/auth/t2c/*``, the public key and device
registration behind v2.1 (T2C) keys — and privacy: ``/privacy/conceal``
(conceal mode, 36-hour retention) and the public ``/server/info``.
0.72.6.post3 adds: code -- ``/code``, sandboxes that run code, with
permissions in the ``/web/v2/config`` grammar. Off unless the operator
sets ``T1_CODE_SANDBOX=1``.
0.73.0 adds: atc -- ``/atc/handshake`` (end-to-end encryption),
``/atc/status``, ``/atc/jail`` and ``/atc/release``; the ATC layer
itself is middleware (``hypernix.atc``).
0.72.4 adds: training — progress, logs, checkpoints, machine
resources and the stop/pause/resume controls, admin-gated unless the
server is explicitly in trusted-network mode.

Three routers expose endpoints beyond the spec's literal list, each for
a stated reason rather than by accident:

* ``POST /models/route`` — the spec describes the routing engine in
  detail but names no endpoint for it (routers/models.py).
* ``GET /events/stream`` — "event streaming" reads as a live tail, and
  ``GET /events`` alone can only poll (routers/events.py).
* ``GET /audit`` and ``/security/*`` — "complete audit logging" and the
  IP allowlist/blocklist requirements need a read and a write surface
  respectively (routers/audit.py, routers/security.py).
"""
from __future__ import annotations

from . import (
    accounts,
    anthropic,
    atc,
    audit,
    auth,
    authme,
    authundo,
    backup,
    billing,
    bridge,
    code,
    compact,
    config,
    counter,
    events,
    health,
    hypercompress,
    hyperlink,
    inference,
    jobs,
    keys,
    maintenance,
    mcp,
    memory,
    models,
    modules,
    net,
    noodle,
    openai_compat,
    privacy,
    runner,
    security,
    servers,
    t2c,
    training,
    usage,
    web,
)

ALL_ROUTERS = (
    health.router,
    auth.router,
    t2c.router,
    privacy.router,
    models.router,
    usage.router,
    config.router,
    servers.router,
    modules.router,
    jobs.router,
    events.router,
    billing.router,
    keys.router,
    audit.router,
    security.router,
    # T1 v1.0.26.8.0.1
    bridge.router,
    hyperlink.router,
    # T1 v1.0.26.8.1.0
    authundo.router,
    authundo.alias_router,
    backup.router,
    # T1 v1.0.26.9.2.1
    inference.router,
    # 0.72.4
    training.router,
    # T1 v1.0.26.9.2.3 -- sign up for a key without already having one.
    # Off unless T1_ACCOUNTS_ENABLED; every route 404s when it is off.
    accounts.router,
    # 0.72.5 pt2 -- what the assistant remembers between conversations.
    memory.router,
    compact.router,
    hypercompress.router,
    # Off unless T1_NOODLE_ENABLED; every route 404s when it is off.
    noodle.router,
    # Loading, unloading and switching the served model.
    runner.router,
    # This server described so an assistant can read it for
    # itself. Off unless T1_MCP_ENABLED.
    mcp.router,
    # Keyless web search for HyperLink and hyperchat: /web/v2 (T1
    # v1.1.26.10.1.0). /web/v1 was removed in 0.73.0 and answers 410
    # with the route that replaced it.
    web.router,
    web.router_v1_gone,
    # Code sandboxes. Off unless T1_CODE_SANDBOX; the reads say how to
    # turn it on, the rest refuse.
    code.router,
    # T1 v1.1.26.10.2.0 -- the Anthropic Messages API, so Claude Code
    # runs on this server's models (`hnx claude`).
    anthropic.router,
    # 0.73.4 -- the OpenAI API at /ai/v1, and /authme to check a key.
    openai_compat.router,
    authme.router,
    # 0.72.8a3 -- what `hnx net` did, as the API. Admin only.
    net.router,
    # 0.72.8a3 -- the public-server counter. Off unless T1_COUNTER_HOST.
    counter.router,
    # 0.73.0 -- ATC: the e2e handshake, the jail and traffic statistics.
    atc.router,
    # T1 v1.2.26.12.0.1 -- /maintenance (ping, reboot and update timers)
    # and /util (connections, debug log), for HyperLink.
    maintenance.router,
)

__all__ = [
    "ALL_ROUTERS",
    "accounts",
    "audit",
    "auth",
    "authundo",
    "backup",
    "billing",
    "bridge",
    "compact",
    "config",
    "counter",
    "events",
    "health",
    "hyperlink",
    "hypercompress",
    "inference",
    "jobs",
    "keys",
    "maintenance",
    "mcp",
    "memory",
    "models",
    "modules",
    "net",
    "noodle",
    "runner",
    "security",
    "servers",
    "training",
    "usage",
]
