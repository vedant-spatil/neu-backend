"""Structured log lines for the case workflow (plan Part 1B). One JSON line per graph node, per case run and per LLM
call, on stdout.

Events: "node" and "case_run" (status, duration), and "llm_call" from app.services.llm (agent, case_id, attempt,
provider, model, token counts, llm_cache_hit, retries, throttled, truncated, cost_usd; plan.md section 25, phase 0).
Fields are ids, names, counts, statuses and durations, plus the exception class name for a failure. Payloads, prompts,
responses, party names and error messages are never logged, so nothing sensitive reaches CloudWatch. The admin
observability page reads these lines through CloudWatch Logs Insights (app.services.observability).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

log = logging.getLogger("neu.telemetry")
log.setLevel(logging.INFO)
if not log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.propagate = False


# Which agent and case the current code runs for. _node() in app/orchestration/graph.py sets it, so app.services.llm can
# label its llm_call lines without every agent passing these through.
_context: ContextVar[dict[str, Any] | None] = ContextVar("telemetry_context", default=None)


@contextmanager
def context(**fields: Any) -> Iterator[None]:
    """Adds fields (agent, case_id, attempt) to the telemetry context for the block."""
    token = _context.set({**context_fields(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def context_fields() -> dict[str, Any]:
    return dict(_context.get() or {})


def emit(event: str, **fields: Any) -> None:
    """Writes one JSON line: the event name followed by the given fields."""
    log.info(json.dumps({"event": event, **fields}, separators=(",", ":"), default=str))


@contextmanager
def timed(event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Times the block and emits one line when it ends. The block may add fields to the yielded dict. A failure records
    status=error and the exception class name only, then re-raises."""
    started = time.perf_counter()
    status, error_type = "ok", None
    line: dict[str, Any] = {}
    try:
        yield line
    except Exception as exc:
        status, error_type = "error", type(exc).__name__
        raise
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000)
        extra = {"error_type": error_type} if error_type else {}
        emit(event, status=status, duration_ms=duration_ms, **{**fields, **line}, **extra)
