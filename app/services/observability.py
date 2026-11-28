"""Case-workflow telemetry for the admin observability page (plan Part 1B; LLM usage: plan.md section 25, phase 2).

Reads the JSON lines that app.services.telemetry writes, through CloudWatch Logs Insights. Needs
observability_log_group; without it the summary reports that observability is not configured. The setting takes
several groups, comma-separated (the API's and the AgentCore runtime's), and every query reads all of them. Results are
cached for 60 seconds per process (a single API worker, as in services/cache.py).

LLM panels come from the llm_call lines (tokens, cost, cache hits, retries, throttling, truncation, by agent and model),
MCP panels from mcp_call lines, and the Ask panel from ask_question lines. Boolean fields are counted with a group-by,
since Logs Insights does not sum them.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from app.config import get_settings

log = logging.getLogger(__name__)

CACHE_TTL_S = 60.0
POLL_TIMEOUT_S = 10.0
WINDOWS_H = (24, 168)
_cache: dict[int, tuple[float, dict[str, Any]]] = {}

RECENT_MAX = 100  # recent case runs returned; the page shows them 10 at a time

# Logs Insights queries, one per panel. Each returns a small result set.
QUERIES = {
    "runs": 'filter event = "case_run" | stats count(*) as runs, pct(duration_ms, 95) as p95',
    "case_errors": 'filter event = "case_run" and status = "error" | stats count(*) as errors',
    "nodes": 'filter event = "node" | stats count(*) as count, pct(duration_ms, 95) as p95 by node '
             '| sort count desc | limit 50',
    "node_errors": 'filter event = "node" and status = "error" | stats count(*) as errors by node | limit 50',
    "error_types": 'filter status = "error" | stats count(*) as count by error_type | sort count desc | limit 20',
    "recent": f'filter event = "case_run" | sort @timestamp desc | limit {RECENT_MAX} '
              '| fields @timestamp, case_id, attempt, status, duration_ms',
    # Aliases avoid "input", "output" and "cost": Logs Insights rejected the queries that used them as malformed.
    "llm_agents": 'filter event = "llm_call" | stats count(*) as calls, sum(input_tokens) as tok_in, '
                  'sum(output_tokens) as tok_out, sum(cost_usd) as usd, pct(duration_ms, 95) as p95, '
                  'sum(throttled) as throttled, sum(retries) as retries by agent | sort tok_in desc | limit 50',
    "llm_agent_errors": 'filter event = "llm_call" and status = "error" | stats count(*) as errors by agent | limit 50',
    "llm_flags": 'filter event = "llm_call" | stats count(*) as calls by agent, llm_cache_hit, truncated | limit 200',
    "llm_models": 'filter event = "llm_call" | stats count(*) as calls, sum(input_tokens) as tok_in, '
                  'sum(output_tokens) as tok_out, sum(cost_usd) as usd by model | sort usd desc | limit 20',
    "llm_cases": 'filter event = "llm_call" and ispresent(case_id) | stats sum(input_tokens) as tok_in, '
                 'sum(output_tokens) as tok_out, sum(cost_usd) as usd, count(*) as calls by case_id '
                 '| sort usd desc | limit 1000',
    "mcp_tools": 'filter event = "mcp_call" | stats count(*) as calls, pct(duration_ms, 95) as p95 by tool '
                 '| sort calls desc | limit 20',
    "mcp_errors": 'filter event = "mcp_call" and status = "error" | stats count(*) as errors by tool | limit 20',
    "ask": 'filter event = "ask_question" | stats count(*) as questions, avg(tool_calls) as tools, '
           'pct(duration_ms, 95) as p95',
}
TOP_CASES = 10


def queries(hours: int) -> dict[str, str]:
    """QUERIES plus the token trend, binned by hour for a day and by 6 hours for a week. The bin is not aliased (Logs
    Insights names the field "bin(1h)"); build_llm reads it and sorts the rows by time."""
    step = "1h" if hours <= 24 else "6h"
    return {**QUERIES, "llm_trend": f'filter event = "llm_call" | stats sum(input_tokens) as tok_in, '
                                    f'sum(output_tokens) as tok_out, sum(cost_usd) as usd by bin({step})'}


def _bin_time(row: dict[str, str]) -> str:
    return next((v for k, v in row.items() if k.startswith("bin(")), "")


def log_groups(setting: str | None) -> list[str]:
    return [g.strip() for g in (setting or "").split(",") if g.strip()]


class ObservabilityError(Exception):
    """The logs could not be read. The message is generic; the cause is logged without its text."""


def rows_to_dicts(results: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    """Logs Insights returns each row as a list of {field, value} cells. This gives one dict per row."""
    return [{cell["field"]: cell["value"] for cell in row} for row in results]


def to_number(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _count(value: str | None) -> int:
    number = to_number(value)
    return int(number) if number is not None else 0


def _num(value: str | None) -> float:
    return to_number(value) or 0.0


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "1.0")


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def build_llm(results: dict[str, list[dict[str, str]]], hours: int, daily_budget: int = 0) -> dict[str, Any]:
    """The LLM, MCP and Ask panels (plan.md section 25, phase 2). Pure, like build_summary."""
    errors = {r.get("agent", ""): _count(r.get("errors")) for r in results.get("llm_agent_errors", [])}
    cache_hits: dict[str, int] = {}
    truncated: dict[str, int] = {}
    for r in results.get("llm_flags", []):
        agent, n = r.get("agent", ""), _count(r.get("calls"))
        if _truthy(r.get("llm_cache_hit")):
            cache_hits[agent] = cache_hits.get(agent, 0) + n
        if _truthy(r.get("truncated")):
            truncated[agent] = truncated.get(agent, 0) + n
    agents: list[dict[str, Any]] = [
        {"agent": r.get("agent") or "unknown", "calls": _count(r.get("calls")), "input_tokens": _count(r.get("tok_in")),
         "output_tokens": _count(r.get("tok_out")), "cost_usd": round(_num(r.get("usd")), 6),
         "p95_ms": to_number(r.get("p95")), "throttled": _count(r.get("throttled")), "retries": _count(r.get("retries")),
         "errors": errors.get(r.get("agent", ""), 0), "cache_hits": cache_hits.get(r.get("agent", ""), 0),
         "truncated": truncated.get(r.get("agent", ""), 0)}
        for r in results.get("llm_agents", [])
    ]
    total_in = sum(a["input_tokens"] for a in agents)
    total_out = sum(a["output_tokens"] for a in agents)
    calls = sum(a["calls"] for a in agents)
    total_tokens = total_in + total_out
    for a in agents:
        a["share"] = round((a["input_tokens"] + a["output_tokens"]) / total_tokens, 4) if total_tokens else 0.0
    cases = [{"case_id": _count(r.get("case_id")), "tokens": _count(r.get("tok_in")) + _count(r.get("tok_out")),
              "cost_usd": round(_num(r.get("usd")), 6), "calls": _count(r.get("calls"))}
             for r in results.get("llm_cases", []) if r.get("case_id")]
    per_case = [float(c["tokens"]) for c in cases]
    cost = round(sum(a["cost_usd"] for a in agents), 6)
    hits = sum(a["cache_hits"] for a in agents)
    mcp_errors = {r.get("tool", ""): _count(r.get("errors")) for r in results.get("mcp_errors", [])}
    ask = results.get("ask", [{}])[0] if results.get("ask") else {}
    llm: dict[str, Any] = {
        "calls": calls,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": cost,
        "cache_hits": hits,
        "cache_hit_rate": round(hits / calls, 4) if calls else None,
        "errors": sum(a["errors"] for a in agents),
        "throttled": sum(a["throttled"] for a in agents),
        "truncated": sum(a["truncated"] for a in agents),
        "cases": len(cases),
        "tokens_per_case_avg": round(sum(per_case) / len(per_case), 1) if per_case else None,
        "tokens_per_case_p95": _p95(per_case),
        "cost_per_case_avg": round(sum(c["cost_usd"] for c in cases) / len(cases), 6) if cases else None,
        "daily_budget": daily_budget or None,
        "budget_used_pct": round(100 * total_tokens / daily_budget, 1) if daily_budget and hours == 24 else None,
    }
    return {
        "llm": llm,
        "llm_agents": agents,
        "llm_models": [{"model": r.get("model") or "unknown", "calls": _count(r.get("calls")),
                        "input_tokens": _count(r.get("tok_in")), "output_tokens": _count(r.get("tok_out")),
                        "cost_usd": round(_num(r.get("usd")), 6)} for r in results.get("llm_models", [])],
        "llm_trend": [{"time": _bin_time(r), "input_tokens": _count(r.get("tok_in")),
                       "output_tokens": _count(r.get("tok_out")), "cost_usd": round(_num(r.get("usd")), 6)}
                      for r in sorted(results.get("llm_trend", []), key=_bin_time)],
        "top_cases": sorted(cases, key=lambda c: (-c["tokens"], c["case_id"]))[:TOP_CASES],
        "mcp_tools": [{"tool": r.get("tool") or "unknown", "calls": _count(r.get("calls")),
                       "p95_ms": to_number(r.get("p95")), "errors": mcp_errors.get(r.get("tool", ""), 0)}
                      for r in results.get("mcp_tools", [])],
        "ask": {"questions": _count(ask.get("questions")), "avg_tool_calls": to_number(ask.get("tools")),
                "p95_ms": to_number(ask.get("p95"))},
    }


def add_approved(summary_: dict[str, Any], approved: int) -> dict[str, Any]:
    """Cost per approved SAR: the window's LLM cost over the cases approved in it (from the database)."""
    llm = summary_.get("llm")
    if not summary_.get("enabled") or llm is None:
        return summary_
    per = round(llm["cost_usd"] / approved, 6) if approved else None
    return {**summary_, "llm": {**llm, "approved_cases": approved, "cost_per_approved_sar": per}}


def build_summary(results: dict[str, list[dict[str, str]]], hours: int, daily_budget: int = 0) -> dict[str, Any]:
    """Shapes the query rows into the page's response. Pure, so it is tested without AWS."""
    runs = results.get("runs", [{}])[0] if results.get("runs") else {}
    errors = results.get("case_errors", [{}])[0] if results.get("case_errors") else {}
    node_errors = {r.get("node", ""): _count(r.get("errors")) for r in results.get("node_errors", [])}
    return {
        **build_llm(results, hours, daily_budget),
        "skipped_panels": [r["name"] for r in results.get("_skipped", [])],
        "enabled": True,
        "window_hours": hours,
        "case_runs": _count(runs.get("runs")),
        "errors": _count(errors.get("errors")),
        "p95_ms": to_number(runs.get("p95")),
        "nodes": [
            {
                "node": r.get("node", ""),
                "count": _count(r.get("count")),
                "p95_ms": to_number(r.get("p95")),
                "errors": node_errors.get(r.get("node", ""), 0),
            }
            for r in results.get("nodes", [])
        ],
        "error_types": [
            {"error_type": r.get("error_type") or "unknown", "count": _count(r.get("count"))}
            for r in results.get("error_types", [])
        ],
        "recent": [
            {
                "time": r.get("@timestamp", ""),
                "case_id": _count(r.get("case_id")) if r.get("case_id") else None,
                "attempt": _count(r.get("attempt")),
                "status": r.get("status", ""),
                "duration_ms": to_number(r.get("duration_ms")),
            }
            for r in results.get("recent", [])[:RECENT_MAX]
        ],
    }


def _run_queries(client: Any, groups: str | list[str], start: int, end: int,
                 panels: dict[str, str] | None = None) -> dict[str, list[dict[str, str]]]:
    """Starts every panel's query over all log groups, then polls until each completes or the timeout passes. A query
    that Logs Insights rejects (MalformedQueryException) skips only its own panel; its name is logged and returned in
    done["_skipped"], so one bad query does not take the whole page down."""
    names = [groups] if isinstance(groups, str) else groups
    pending: dict[str, str] = {}
    skipped: list[str] = []
    for name, q in (panels or QUERIES).items():
        try:
            pending[name] = client.start_query(logGroupNames=names, startTime=start, endTime=end, queryString=q,
                                               limit=1000)["queryId"]
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "MalformedQueryException":
                raise
            log.warning("observability query %s rejected as malformed; its panel is skipped", name)
            skipped.append(name)
    done: dict[str, list[dict[str, str]]] = {"_skipped": [{"name": n} for n in skipped]}
    deadline = time.monotonic() + POLL_TIMEOUT_S
    while pending:
        for name, query_id in list(pending.items()):
            res = client.get_query_results(queryId=query_id)
            if res["status"] == "Complete":
                done[name] = rows_to_dicts(res.get("results", []))
                del pending[name]
            elif res["status"] in ("Failed", "Cancelled", "Timeout", "Unknown"):
                raise ObservabilityError(f"query {name} ended with {res['status']}")
        if pending:
            if time.monotonic() > deadline:
                raise ObservabilityError("log queries did not finish in time")
            time.sleep(0.5)
    return done


def summary(hours: int) -> dict[str, Any]:
    settings = get_settings()
    groups = log_groups(settings.observability_log_group)
    if not groups:
        return {"enabled": False}
    hours = hours if hours in WINDOWS_H else WINDOWS_H[0]
    now = time.time()
    cached = _cache.get(hours)
    if cached is not None and now - cached[0] < CACHE_TTL_S:
        return cached[1]
    region = settings.observability_region or settings.bedrock_region
    client = boto3.client("logs", region_name=region)
    try:
        raw = _run_queries(client, groups, int(now - hours * 3600), int(now), queries(hours))
    except (BotoCoreError, ClientError, ObservabilityError) as exc:
        # Log the class only: the message can carry provider detail that does not belong in app logs.
        log.warning("observability query failed: %s", type(exc).__name__)
        raise ObservabilityError("could not read the logs") from exc
    result = build_summary(raw, hours, settings.llm_daily_token_budget)
    _cache[hours] = (now, result)
    return result


def check(hours: int = 24) -> dict[str, str]:
    """Runs each panel's query alone and reports ok, malformed or the failure class. For `python -m
    app.services.observability`, on the box, to find a query that Logs Insights rejects."""
    settings = get_settings()
    groups = log_groups(settings.observability_log_group)
    if not groups:
        return {"config": "OBSERVABILITY_LOG_GROUP is not set"}
    client = boto3.client("logs", region_name=settings.observability_region or settings.bedrock_region)
    now = int(time.time())
    out: dict[str, str] = {}
    for name, q in queries(hours).items():
        try:
            done = _run_queries(client, groups, now - hours * 3600, now, {name: q})
            out[name] = "malformed" if done["_skipped"] else f"ok, {len(done.get(name, []))} rows"
        except (BotoCoreError, ClientError, ObservabilityError) as exc:
            out[name] = type(exc).__name__
    return out


if __name__ == "__main__":
    for panel, status in check().items():
        print(f"{panel:18} {status}")
