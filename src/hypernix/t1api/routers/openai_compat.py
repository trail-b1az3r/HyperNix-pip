"""``/ai/v1`` — the OpenAI API, answered by this server's models.

New in **0.73.4** so any OpenAI client (the ``openai`` SDK, Open WebUI,
Continue, LangChain…) can talk to a T1 server by pointing its base URL
at ``https://<server>/ai/v1`` and using a T1 key as the API key::

    from openai import OpenAI
    client = OpenAI(base_url="https://t1.example/ai/v1", api_key="<T1 key>")

Routes
------
``GET  /ai/v1/models``             the models a request may name
``POST /ai/v1/chat/completions``   chat, with ``"stream": true`` as SSE
``POST /ai/v1/completions``        legacy text completion (sent as one user turn)
``POST /ai/v1/embeddings``         embeddings, registry models only

Which model answers is decided exactly as ``/v1/messages`` decides it
(:func:`hypernix.t1api.routers.anthropic._choose`): a registry model
under its key's plan and quota, else the runner's loaded model when it
is named or the request names a default (``""``, ``default``,
``hypernix``, ``local``, or any ``gpt-*`` name a client sends without
asking). The response's ``model`` is the model that actually ran.

Authentication is the server's own ``Authorization: Bearer <key>``.
Keyless trusted-network access applies here as on every other route;
an origin that is public (anything arriving through a tunnel or a
reverse proxy that is not in ``T1_TRUSTED_PROXIES``) is never keyless,
so a server exposed this way needs a key for every call. Errors use
OpenAI's envelope so a client reports them as it reports OpenAI's.

Off with ``T1_OPENAI_ENABLED=0``.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ...bridge.lmstudio import LMStudioError
from ..deps import get_config, get_key_directory, get_registry, get_request_id, get_usage_meter
from ..disconnect import while_listened_to
from ..errors import T1APIError
from . import anthropic as _anth
from .inference import _estimate_tokens, _select_backend, _vision

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ai/v1", tags=["openai"])

_TYPES = {400: "invalid_request_error", 401: "invalid_request_error", 402: "insufficient_quota",
          403: "permission_error", 404: "invalid_request_error", 409: "invalid_request_error",
          413: "invalid_request_error", 422: "invalid_request_error", 429: "rate_limit_exceeded",
          501: "server_error", 503: "server_error", 529: "server_error"}
_CODES = {401: "invalid_api_key", 404: "model_not_found", 429: "rate_limit_exceeded"}

#: Arguments passed straight through to the backend when a client sends them.
_PASSTHROUGH = ("frequency_penalty", "presence_penalty", "seed", "response_format", "tool_choice",
                "logit_bias", "n", "logprobs", "top_logprobs", "parallel_tool_calls", "top_k",
                "min_p", "repeat_penalty", "reasoning_effort")


class _Refusal(Exception):
    def __init__(self, status: int, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.param = status, message, param


def _error(status: int, message: str, request_id: str = "", param: str | None = None) -> JSONResponse:
    body = {"error": {"message": message, "type": _TYPES.get(status, "server_error"),
                      "param": param, "code": _CODES.get(status)}}
    headers = {"x-request-id": request_id} if request_id else {}
    return JSONResponse(body, status_code=status, headers=headers)


def _from(exc: Exception) -> _Refusal:
    if isinstance(exc, _anth._Refusal):
        return _Refusal(exc.status, exc.message)
    if isinstance(exc, T1APIError):
        refusal = _anth._from_t1(exc)
        return _Refusal(refusal.status, refusal.message)
    raise exc


def _enabled(request: Request) -> None:
    if not getattr(get_config(request), "openai_enabled", True):
        raise _Refusal(404, "The OpenAI API is off on this server (T1_OPENAI_ENABLED=0).")


def _principal(request: Request) -> Any:
    try:
        return _anth._principal(request)
    except T1APIError as exc:
        raise _from(exc) from exc


def _body(raw: bytes) -> dict[str, Any]:
    try:
        body = json.loads(raw or b"{}")
    except (ValueError, RecursionError) as exc:  # bad JSON, bad UTF-8, or nested too deep
        raise _Refusal(400, f"The body is not JSON: {getattr(exc, 'msg', None) or type(exc).__name__}") from exc
    if not isinstance(body, dict):
        raise _Refusal(400, "The body must be a JSON object.")
    return body


def _requested(request: Request, body: dict[str, Any]) -> str:
    """The model name to resolve. ``gpt-*`` and ``o1``-style names a client
    sends by default mean "your default model", as Claude names do on /v1,
    unless this server has a model of that name (``gpt-oss-20b``)."""
    name = str(body.get("model") or "")
    if get_registry(request).get(name) is not None or name == _anth._loaded_model(_anth._runner(request)):
        return name
    low = name.lower()
    if low.startswith(("gpt-", "o1", "o3", "o4", "text-davinci", "chatgpt")):
        return "default"
    return name


def _choose(request: Request, body: dict[str, Any], ctx: Any, estimate: int):
    try:
        return _anth._choose(request, _requested(request, body), ctx, estimate)
    except (_anth._Refusal, T1APIError) as exc:
        raise _from(exc) from exc


def _meter(request: Request, ctx: Any, model: str, governed: bool, prompt: int, completion: int,
           endpoint: str) -> None:
    meter = get_usage_meter(request)
    try:
        if governed:
            meter.record(key_id=ctx.key_id, model_id=model, input_tokens=prompt, output_tokens=completion,
                         endpoint=endpoint, feature="openai")
        else:
            meter.record_quietly(key_id=ctx.key_id, feature="openai", endpoint=endpoint, model_id=model,
                                 input_tokens=prompt, output_tokens=completion)
    except Exception:  # noqa: BLE001 - the answer was given; accounting must not take it back
        logger.exception("t1api.openai: could not record usage")


def _text_of(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return "\n".join(parts)


def _delta_text(choice: Any) -> str:
    """Everything the model wrote in one streamed choice: the answer, its
    reasoning and its tool calls. Sizes a reply whose usage never came."""
    delta = (choice or {}).get("delta") or {}
    parts = [delta.get("content"), delta.get("reasoning_content") or delta.get("reasoning")]
    for call in delta.get("tool_calls") or []:
        function = (call or {}).get("function") or {}
        parts += [function.get("name"), function.get("arguments")]
    return "".join(str(p) for p in parts if p)


def _arguments(body: dict[str, Any], model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise _Refusal(400, "max_tokens must be an integer of at least 1.", "max_tokens")
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    arguments = {"model": model, "temperature": body.get("temperature"), "max_tokens": max_tokens,
                 "top_p": body.get("top_p"), "stop": stop, "tools": body.get("tools") or None}
    extra = {k: body[k] for k in _PASSTHROUGH if k in body}
    return arguments, extra


def _usage(envelope: dict[str, Any], estimate: int, text: str) -> tuple[int, int]:
    usage = envelope.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0) or estimate
    completion = int(usage.get("completion_tokens") or 0) or _estimate_tokens(text)
    return prompt, completion


def _reply_text(envelope: dict[str, Any]) -> str:
    choices = envelope.get("choices") or []
    if not choices:
        return ""
    first = choices[0] or {}
    message = first.get("message") or {}
    return str(message.get("content") or first.get("text") or "")


async def _chat(request: Request, *, legacy: bool):
    endpoint = "/ai/v1/completions" if legacy else "/ai/v1/chat/completions"
    request_id = get_request_id(request)
    try:
        _enabled(request)
        ctx = _principal(request)
        body = _body(await request.body())
        if legacy:
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                # Several prompts want several completions, and token ids
                # belong to a tokenizer this server doesn't have: neither
                # is one prompt to run together.
                if len(prompt) != 1 or not isinstance(prompt[0], str):
                    raise _Refusal(400, "prompt must be one string; send several prompts as separate "
                                        "requests, and text rather than token ids.", "prompt")
                prompt = prompt[0]
            if not isinstance(prompt, str) or not prompt:
                raise _Refusal(400, "prompt is required.", "prompt")
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise _Refusal(400, "messages must be a non-empty array.", "messages")
            if not all(isinstance(m, dict) for m in messages):
                raise _Refusal(400, "Each message must be an object with a role and content.", "messages")
        stream_options = body.get("stream_options") or {}
        if not isinstance(stream_options, dict):
            raise _Refusal(400, "stream_options must be an object.", "stream_options")
        estimate = _estimate_tokens(_text_of(messages))
        model, governed, dispatch = _choose(request, body, ctx, estimate)
        try:
            messages = _vision(dispatch, _anth._runner(request), messages)
        except T1APIError as exc:
            raise _from(exc) from exc
        arguments, extra = _arguments(body, model)
    except _Refusal as refusal:
        return _error(refusal.status, refusal.message, request_id, refusal.param)

    bridge = dispatch.client
    headers = {"x-request-id": request_id, "x-hypernix-backend": dispatch.name, "x-hypernix-model": model}
    created = int(time.time())
    reply_id = ("cmpl-" if legacy else "chatcmpl-") + uuid.uuid4().hex[:24]

    if not body.get("stream"):
        try:
            import anyio

            envelope = await anyio.to_thread.run_sync(
                lambda: bridge.chat(messages, extra=extra or None, **arguments))
        except LMStudioError:
            logger.exception("Chat completion backend failure for %s", dispatch.name)
            return _error(503, f"{dispatch.name} could not answer.", request_id)
        text = _reply_text(envelope)
        prompt_tokens, completion_tokens = _usage(envelope, estimate, text)
        _meter(request, ctx, model, governed, prompt_tokens, completion_tokens, endpoint)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                 "total_tokens": prompt_tokens + completion_tokens}
        if legacy:
            first = (envelope.get("choices") or [{}])[0] or {}
            reply = {"id": reply_id, "object": "text_completion", "created": created, "model": model,
                     "choices": [{"index": 0, "text": text, "logprobs": None,
                                  "finish_reason": first.get("finish_reason") or "stop"}],
                     "usage": usage}
        else:
            reply = {**envelope, "id": envelope.get("id") or reply_id, "object": "chat.completion",
                     "created": envelope.get("created") or created, "model": model, "usage": usage}
        return JSONResponse(reply, headers=headers)

    include_usage = bool(stream_options.get("include_usage"))
    stream_extra = {**extra, "stream_options": {"include_usage": True}}

    def _sse(obj: dict[str, Any]) -> str:
        return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n"

    def _events():
        produced: list[str] = []
        final_usage: dict[str, Any] = {}
        try:
            for chunk in bridge.chat_stream(messages, extra=stream_extra, **arguments):
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("usage"):
                    final_usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                produced.extend(_delta_text(c) for c in choices)
                if legacy:
                    piece = str(((choices[0] or {}).get("delta") or {}).get("content") or "")
                    out = {"id": reply_id, "object": "text_completion", "created": created, "model": model,
                           "choices": [{"index": 0, "text": piece, "logprobs": None,
                                        "finish_reason": choices[0].get("finish_reason")}]}
                else:
                    out = {**chunk, "id": reply_id, "object": "chat.completion.chunk", "created": created,
                           "model": model}
                    out.pop("usage", None)
                yield _sse(out)
        except LMStudioError as exc:
            logger.warning("t1api.openai: stream failed against %s: %s", bridge.base_url, exc)
            yield _sse({"error": {"message": f"{dispatch.name} stopped answering. The server log has the reason.",
                                  "type": "server_error", "param": None, "code": None}})
        finally:
            text = "".join(produced)
            prompt_tokens, completion_tokens = _usage({"usage": final_usage}, estimate, text)
            _meter(request, ctx, model, governed, prompt_tokens, completion_tokens, endpoint)
        if include_usage:
            yield _sse({"id": reply_id, "object": "text_completion" if legacy else "chat.completion.chunk",
                        "created": created, "model": model, "choices": [],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                  "total_tokens": prompt_tokens + completion_tokens}})
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        while_listened_to(request, _events(), what=f"{dispatch.name} at {bridge.base_url}"),
        media_type="text/event-stream",
        headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/completions")
async def chat_completions(request: Request):
    """Create a chat completion; with ``"stream": true``, as server-sent events."""
    return await _chat(request, legacy=False)


@router.post("/completions")
async def completions(request: Request):
    """Legacy text completion. The prompt is sent to the model as one user turn."""
    return await _chat(request, legacy=True)


@router.post("/embeddings")
async def embeddings(request: Request):
    """Embeddings from a registry model, metered like ``/inference/embeddings``."""
    request_id = get_request_id(request)
    try:
        _enabled(request)
        ctx = _principal(request)
        body = _body(await request.body())
        inputs = body.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs or not all(isinstance(i, str) for i in inputs):
            raise _Refusal(400, "input must be a string or a non-empty array of strings.", "input")
        model = str(body.get("model") or "")
        try:
            registry = get_registry(request)
            registry.require(model)
            get_key_directory(request).assert_model_allowed(ctx.key_id, model)
            get_usage_meter(request).assert_not_exhausted(ctx.key_id, model)
            dispatch = _select_backend(get_config(request), _anth._runner(request), model)
        except T1APIError as exc:
            raise _from(exc) from exc
        if not hasattr(dispatch.client, "embeddings"):
            raise _Refusal(501, "This server's inference backend does not expose embeddings.")
    except _Refusal as refusal:
        return _error(refusal.status, refusal.message, request_id, refusal.param)
    try:
        import anyio

        envelope = await anyio.to_thread.run_sync(lambda: dispatch.client.embeddings(inputs, model=model))
    except LMStudioError:
        logger.exception("Embeddings backend failure for %s", dispatch.name)
        return _error(503, f"{dispatch.name} could not answer.", request_id)
    data = [{"object": "embedding", "index": i, "embedding": [float(x) for x in (item or {}).get("embedding") or []]}
            for i, item in enumerate(envelope.get("data") or [])]
    prompt = int((envelope.get("usage") or {}).get("prompt_tokens") or 0) or _estimate_tokens("\n".join(inputs))
    _meter(request, ctx, model, True, prompt, 0, "/ai/v1/embeddings")
    return JSONResponse({"object": "list", "data": data, "model": model,
                         "usage": {"prompt_tokens": prompt, "total_tokens": prompt}},
                        headers={"x-request-id": request_id})


def _row(model_id: str) -> dict[str, Any]:
    return {"id": model_id, "object": "model", "created": 1760918400, "owned_by": "hypernix"}


@router.get("/models")
async def list_models(request: Request):
    """The models a request may name, in OpenAI's list shape."""
    request_id = get_request_id(request)
    try:
        _enabled(request)
        ctx = _principal(request)
    except _Refusal as refusal:
        return _error(refusal.status, refusal.message, request_id)
    # Only what the key may call: a key narrowed to some models is refused
    # the others by every route that runs one.
    assignment = get_key_directory(request).get_assignment(ctx.key_id)
    allowed = set(assignment.allowed_models) if assignment is not None else set()
    rows = [_row(e.model_id) for e in get_registry(request).list() if not allowed or e.model_id in allowed]
    loaded = _anth._loaded_model(_anth._runner(request))
    if loaded and get_registry(request).get(loaded) is None:
        rows.insert(0, _row(loaded))
    return {"object": "list", "data": rows}


@router.get("/models/{model_id:path}")
async def get_model(model_id: str, request: Request):
    request_id = get_request_id(request)
    listed = await list_models(request)
    if isinstance(listed, JSONResponse):
        return listed
    for row in listed["data"]:
        if row["id"] == model_id:
            return row
    return _error(404, f"The model {model_id} does not exist on this server.", request_id, "model")


__all__ = ["router"]
