"""The only module that talks to an LLM provider (plan 16.12).

The provider comes from LLM_PROVIDER (settings.llm_provider), and the model names from LLM_MODEL_HEAVY and
LLM_MODEL_LIGHT, so switching provider is a .env change:
  - "groq" (default): OpenAI-compatible chat completions with the Groq API key. The free tier is tight
    (about 8,000 tokens a minute per model), so 429 responses wait longer before retrying.
  - "bedrock": Amazon Bedrock Converse API with the Bedrock API key, in BEDROCK_REGION.

Structured output: one tool whose parameters are the caller's JSON schema, and the model is forced to call it.
Every call is cached by a hash of (provider, model, system, user, schema), so reruns cost no tokens.

Every call writes one "llm_call" telemetry line: the agent and case from the telemetry context, token counts from the
provider's usage block, cache hit, retries, throttling, truncation and estimated cost. Never the prompt or the answer.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import botocore.session
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import LlmCache
from app.services.telemetry import context_fields, timed

TIMEOUT_SECONDS = 60.0
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


class LlmError(RuntimeError):
    """Raised when a call fails after retries. Callers mark the node failed."""


def error_kind(exc: LlmError) -> str:
    """rate_limited, rejected, bad_reply (no forced tool call) or failed: safe to log and to show, unlike the message
    (which may quote the provider)."""
    text = str(exc)
    if "rate limited" in text or "HTTP 429" in text:
        return "rate_limited"
    if "rejected" in text:
        return "rejected"
    if "no tool call" in text or "no toolUse" in text or "tool_use_failed" in text:
        return "bad_reply"
    return "failed"


@dataclass(frozen=True)
class Request:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]
    # The exact bytes sent. Set when the request is signed (SigV4), so the signature matches what goes on the wire.
    payload: bytes | None = None


def _cache_key(provider: str, model: str, system: str, user: str, schema: dict[str, Any]) -> str:
    raw = json.dumps([provider, model, system, user, schema], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


# ---- Groq: OpenAI-compatible chat completions ------------------------------------------------------------------

def _groq_request(model: str, system: str, user: str, schema_name: str, schema: dict[str, Any],
                  max_tokens: int) -> Request:
    settings = get_settings()
    if not settings.groq_api_key:
        raise LlmError("GROQ_API_KEY not set")
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_completion_tokens": max_tokens,
    }
    if settings.groq_json_mode == "schema":
        # Structured Outputs. Strict (constrained decoding) only when the schema meets its rules, else best effort.
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema_name, "schema": schema, "strict": strict_ok(schema)}}
    else:
        body["tools"] = [{
            "type": "function",
            "function": {
                "name": schema_name,
                "description": "Return the answer in this structure.",
                "parameters": schema,
            },
        }]
        body["tool_choice"] = {"type": "function", "function": {"name": schema_name}}
    headers = {"Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"}
    return Request(GROQ_ENDPOINT, headers, body)


def strict_ok(schema: dict[str, Any]) -> bool:
    """True when every object in the schema lists all its properties as required and allows no others, which strict
    Structured Outputs need."""
    if schema.get("type") == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is not False or set(schema.get("required") or []) != set(props):
            return False
        return all(strict_ok(p) for p in props.values())
    if "items" in schema:
        return strict_ok(schema["items"])
    return True


def _groq_parse(payload: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """The forced tool call's arguments or, failing that (schema mode, or gpt-oss answering in text), a JSON object in
    the message content."""
    seen: list[str] = []
    for choice in payload.get("choices", []):
        message = choice.get("message", {})
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            seen.append(str(fn.get("name")))
            if fn.get("name") == tool_name:
                args = json.loads(fn.get("arguments") or "{}")
                if isinstance(args, dict):
                    return args
        try:
            content = json.loads(message.get("content") or "")
        except json.JSONDecodeError:
            continue
        if isinstance(content, dict) and not seen:
            return content
    # Tool names only: never the content, which may echo the prompt.
    raise LlmError(f"no tool call for {tool_name} in response (got {seen or 'text only'})")


def _groq_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Token counts as Groq reports them. prompt_tokens includes any cached tokens."""
    usage = payload.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "cache_read_tokens": int(cached),
        "cache_write_tokens": 0,
        "truncated": any(c.get("finish_reason") == "length" for c in payload.get("choices", [])),
    }


# ---- Amazon Bedrock: Converse API -----------------------------------------------------------------------------

def _sigv4_headers(url: str, payload: bytes, region: str) -> dict[str, str]:
    """Signs a POST to Bedrock with AWS credentials from the instance role or the AWS_* environment (service "bedrock")."""
    creds = botocore.session.get_session().get_credentials()
    if creds is None:
        raise LlmError("no AWS credentials for Bedrock (instance role or AWS_* variables) and no BEDROCK_API_KEY")
    aws_req = AWSRequest(method="POST", url=url, data=payload, headers={"Content-Type": "application/json"})
    SigV4Auth(creds.get_frozen_credentials(), "bedrock", region).add_auth(aws_req)
    return dict(aws_req.headers.items())


def _bedrock_request(model: str, system: str, user: str, schema_name: str, schema: dict[str, Any],
                     max_tokens: int) -> Request:
    settings = get_settings()
    # The model ID contains ":" (e.g. ...-v1:0), so it must be percent-encoded in the path.
    url = f"https://bedrock-runtime.{settings.bedrock_region}.amazonaws.com/model/{quote(model, safe='')}/converse"
    body = {
        "system": [{"text": system}],
        "messages": [{"role": "user", "content": [{"text": user}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0},
        "toolConfig": {
            "tools": [{"toolSpec": {
                "name": schema_name,
                "description": "Return the answer in this structure.",
                "inputSchema": {"json": schema},
            }}],
            "toolChoice": {"tool": {"name": schema_name}},
        },
    }
    if settings.bedrock_api_key:
        headers = {"Authorization": f"Bearer {settings.bedrock_api_key}", "Content-Type": "application/json"}
        return Request(url, headers, body)
    # No bearer key: IAM (SigV4). Preferred on the box, where the instance role provides credentials.
    payload = json.dumps(body).encode()
    return Request(url, _sigv4_headers(url, payload, settings.bedrock_region), body, payload)


def _bedrock_parse(payload: dict[str, Any], tool_name: str) -> dict[str, Any]:
    for block in payload.get("output", {}).get("message", {}).get("content", []):
        tool_use = block.get("toolUse")
        if tool_use and tool_use.get("name") == tool_name and isinstance(tool_use.get("input"), dict):
            return tool_use["input"]
    raise LlmError(f"no toolUse block for {tool_name} in response")


def _bedrock_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """Token counts from the Converse usage block. inputTokens excludes prompt-cache reads and writes."""
    usage = payload.get("usage") or {}
    return {
        "input_tokens": int(usage.get("inputTokens") or 0),
        "output_tokens": int(usage.get("outputTokens") or 0),
        "cache_read_tokens": int(usage.get("cacheReadInputTokens") or 0),
        "cache_write_tokens": int(usage.get("cacheWriteInputTokens") or 0),
        "truncated": payload.get("stopReason") == "max_tokens",
    }


# Provider name -> (build the request, read the answer). Add a provider here and in config.
PROVIDERS: dict[str, tuple[Callable[..., Request], Callable[[dict[str, Any], str], dict[str, Any]]]] = {
    "groq": (_groq_request, _groq_parse),
    "bedrock": (_bedrock_request, _bedrock_parse),
}
# Provider name -> read the token counts from a successful response.
USAGE: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "groq": _groq_usage,
    "bedrock": _bedrock_usage,
}


def _cost_usd(settings: Any, model: str, usage: dict[str, Any]) -> float:
    """Estimate from the per-role prices in settings (USD per 1M tokens). Prompt-cache tokens are not priced."""
    if model == settings.llm_model_heavy:
        price_in, price_out = settings.llm_price_heavy_in, settings.llm_price_heavy_out
    elif model == settings.llm_model_light:
        price_in, price_out = settings.llm_price_light_in, settings.llm_price_light_out
    else:
        return 0.0
    return round((usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1_000_000, 6)


def _post(req: Request) -> httpx.Response:
    """Single place that sends HTTP. Tests replace this function. Signed requests send their exact bytes."""
    content = req.payload if req.payload is not None else json.dumps(req.body).encode()
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        return client.post(req.url, headers=req.headers, content=content)


MAX_WAIT_SECONDS = 60.0
ATTEMPTS = 3


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return max(1.0, float(resp.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


def _wait_seconds(resp: httpx.Response, attempt: int) -> float:
    """Throttling (429) clears within about a minute on the free tier, so wait longer for it. A numeric retry-after
    header (Groq sends one) is used instead, plus one second, capped at a minute."""
    if resp.status_code == 429:
        after = _retry_after(resp)
        return 15.0 * (attempt + 1) if after is None else min(MAX_WAIT_SECONDS, after + 1.0)
    return 2.0 * (attempt + 1)


def _limit_kind(resp: httpx.Response) -> str:
    """Which Groq limit a 429 hit (tokens or requests, per minute or per day), without copying the body."""
    return next((k for k in ("TPD", "RPD", "TPM", "RPM") if f"({k})" in resp.text), "unknown")


def _pause(attempt: int, seconds: float) -> None:
    """Waits before the next attempt. There is none after the last one, so no wait then."""
    if attempt < ATTEMPTS - 1:
        time.sleep(seconds)


def complete_json(
    db: Session,
    *,
    model: str,
    system: str,
    user: str,
    schema_name: str,
    schema: dict[str, Any],
    max_completion_tokens: int,
) -> dict[str, Any]:
    settings = get_settings()
    provider = settings.llm_provider
    if provider not in PROVIDERS:
        raise LlmError(f"unknown LLM_PROVIDER {provider!r}; use one of {sorted(PROVIDERS)}")
    if not model:
        raise LlmError("model not set (LLM_MODEL_HEAVY / LLM_MODEL_LIGHT)")
    mode = {"json_mode": settings.groq_json_mode} if provider == "groq" else {}
    with timed("llm_call", **context_fields(), provider=provider, model=model, **mode) as line:
        line.update(llm_cache_hit=False, input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0,
                    truncated=False, retries=0, throttled=0, cost_usd=0.0)
        return _complete(db, settings, provider, model, system, user, schema_name, schema, max_completion_tokens,
                         line)


def _complete(db: Session, settings: Any, provider: str, model: str, system: str, user: str, schema_name: str,
              schema: dict[str, Any], max_completion_tokens: int, line: dict[str, Any]) -> dict[str, Any]:
    """The cache lookup and provider calls behind complete_json. Fills the telemetry line as it goes."""
    key = _cache_key(provider, model, system, user, schema)
    hit = db.get(LlmCache, key)
    if hit is not None and settings.llm_cache_read:
        line["llm_cache_hit"] = True
        return hit.response

    build, parse = PROVIDERS[provider]
    req = build(model, system, user, schema_name, schema, max_completion_tokens)

    last_err: Exception | None = None
    # At most 3 provider calls per request (test_no_loops checks this bound).
    for attempt in range(ATTEMPTS):
        line["retries"] = attempt
        try:
            resp = _post(req)
            if resp.is_success:
                body = resp.json()
                # Tokens are counted before parsing, and summed over attempts: every response was paid for.
                usage = USAGE[provider](body)
                for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
                    line[k] += usage[k]
                line["truncated"] = usage["truncated"]
                line["cost_usd"] = round(line["cost_usd"] + _cost_usd(settings, model, usage), 6)
                try:
                    parsed = parse(body, schema_name)
                except LlmError as exc:
                    # 200 without the forced tool call: gpt-oss sometimes answers in text, or calls a tool the
                    # prompt names instead of the schema. Usually fine on the next attempt.
                    line["no_tool_call"] = line.get("no_tool_call", 0) + 1
                    line["last_error"] = "no_tool_call"
                    last_err = exc
                    _pause(attempt, 2.0 * (attempt + 1))
                    continue
                if hit is None:
                    db.add(LlmCache(key=key, response=parsed))
                else:  # the cache was skipped (LLM_CACHE_READ=false); refresh the stored answer
                    hit.response = parsed
                db.commit()
                return parsed
            if resp.status_code == 429:
                line["throttled"] += 1
                line["limit"] = _limit_kind(resp)
                after = _retry_after(resp)
                if after is not None and after > MAX_WAIT_SECONDS:
                    # Usually a daily limit: waiting a minute will not clear it, so fail now.
                    raise LlmError(f"{provider} {model} rate limited ({_limit_kind(resp)}): retry after {after:.0f}s")
            if resp.status_code in (429, 500, 502, 503):
                line["last_error"] = f"http_{resp.status_code}"
                last_err = LlmError(f"HTTP {resp.status_code}" + (
                    f" ({_limit_kind(resp)})" if resp.status_code == 429 else ""))
                _pause(attempt, _wait_seconds(resp, attempt))
                continue
            if resp.status_code == 400 and "tool_use_failed" in resp.text:
                # Groq could not use the forced tool call: its arguments did not match the schema, or the answer was
                # cut off at the token limit, so the retry gets a larger budget. The cause is logged, never the body.
                line["last_error"] = ("tool_use_failed:schema" if "did not match schema" in resp.text
                                      else "tool_use_failed")
                last_err = LlmError("tool_use_failed")
                max_completion_tokens = int(max_completion_tokens * 1.5)
                req = build(model, system, user, schema_name, schema, max_completion_tokens)
                _pause(attempt, 2.0 * (attempt + 1))
                continue
            # Not retryable: bad request, bad key, or model not available to this account.
            raise LlmError(f"{provider} {model} rejected: HTTP {resp.status_code}: {resp.text[:300]}")
        except LlmError:
            raise
        except (httpx.TransportError, json.JSONDecodeError) as exc:
            line["last_error"] = type(exc).__name__
            last_err = exc
            _pause(attempt, 2.0 * (attempt + 1))
    raise LlmError(f"{provider} {model} failed after {ATTEMPTS} attempts: {type(last_err).__name__}: {last_err}")
