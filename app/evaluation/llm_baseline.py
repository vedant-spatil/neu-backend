"""LLM cost baseline on a fixed set of cases (plan.md section 25, phase 0).

  python -m app.evaluation.llm_baseline select --n 20              # picks the fixed set once, writes cases.txt
  python -m app.evaluation.llm_baseline run --label before --fresh  # reruns each case here, writes before.json

`select` takes cases that can be rerun (awaiting_review or failed), half on laundering alerts and half on the others,
lowest case id first, so the same database gives the same set. It refuses to replace an existing set without --force.

`run` reruns each case in this process on a new LangGraph thread, as POST /api/cases/{id}/rerun does, even when
CASE_RUNNER=agentcore. It collects the llm_call telemetry lines and reads the typologies from the run's final state.
--fresh skips reading llm_cache (LLM_CACHE_READ=false), so every call is paid for and counted. Without it, calls whose
prompt has not changed are cache hits with zero tokens. --pause N waits N seconds between cases (Groq free tier: 20).
The JSON is saved after every case. A daily LLM limit (TPD or RPD) stops the run; after the reset,
`run --label <same> --fresh --retry-failed` reruns only the cases with an LLM error or not reached, and merges them.

Outputs go to EVAL_DIR/llm_baseline/. Only ids, counts, costs and typology names are written.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from app.config import get_settings

RERUNNABLE = ("awaiting_review", "failed")
DAILY_LIMITS = ("TPD", "RPD")  # the "limit" field of an llm_call line after a 429


def pick_cases(candidates: list[tuple[int, bool]], n: int) -> list[int]:
    """Half laundering, half not (the rest from the larger group when one side is short), lowest id first."""
    ordered = sorted(candidates)
    pos = [cid for cid, laundering in ordered if laundering]
    neg = [cid for cid, laundering in ordered if not laundering]
    take_pos = min(len(pos), n // 2)
    take_neg = min(len(neg), n - take_pos)
    take_pos = min(len(pos), n - take_neg)
    return sorted(pos[:take_pos] + neg[:take_neg])


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def _rate(rows: list[dict[str, Any]]) -> float | None:
    return round(sum(1 for r in rows if r["typologies"]) / len(rows), 4) if rows else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals and per-case figures for one run. typology_rate_* is the share of cases with at least one typology."""
    n = len(rows)
    tokens = [r["input_tokens"] + r["output_tokens"] for r in rows]
    costs = [r["cost_usd"] for r in rows]
    return {
        "cases": n,
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "cache_hits": sum(r["cache_hits"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "cost_usd": round(sum(costs), 6),
        "avg_tokens_per_case": round(sum(tokens) / n, 1) if n else 0.0,
        "p95_tokens_per_case": _p95(tokens),
        "avg_cost_per_case": round(sum(costs) / n, 6) if n else 0.0,
        "truncated": sum(r["truncated"] for r in rows),
        "llm_errors": sum(r["llm_errors"] for r in rows),
        "sar_drafted": sum(1 for r in rows if r["sar_drafted"]),
        "typology_rate_laundering": _rate([r for r in rows if r["is_laundering"]]),
        "typology_rate_other": _rate([r for r in rows if not r["is_laundering"]]),
    }


def case_row(case_id: int, attempt: int, is_laundering: bool, status: str, final: dict[str, Any],
             lines: list[dict[str, Any]]) -> dict[str, Any]:
    """One case's figures from its llm_call lines and the run's final graph state."""
    by_agent: dict[str, int] = {}
    for line in lines:
        agent = str(line.get("agent"))
        by_agent[agent] = by_agent.get(agent, 0) + line["input_tokens"] + line["output_tokens"]
    return {
        "case_id": case_id,
        "attempt": attempt,
        "is_laundering": is_laundering,
        "status": status,
        "llm_calls": len(lines),
        "cache_hits": sum(1 for line in lines if line.get("llm_cache_hit")),
        "input_tokens": sum(line["input_tokens"] for line in lines),
        "output_tokens": sum(line["output_tokens"] for line in lines),
        "cost_usd": round(sum(line["cost_usd"] for line in lines), 6),
        "truncated": sum(1 for line in lines if line.get("truncated")),
        "llm_errors": sum(1 for line in lines if line.get("status") == "error"),
        "tokens_by_agent": by_agent,
        "typologies": sorted(t.get("name", "") for t in final.get("typologies") or []),
        "sar_drafted": bool(final.get("sar_draft")),
    }


class _LlmLines(logging.Handler):
    """Keeps the llm_call lines written while it is attached to the telemetry logger."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = json.loads(record.getMessage())
        except ValueError:
            return
        if line.get("event") == "llm_call":
            self.lines.append(line)


def _out_dir() -> Path:
    out = get_settings().eval_dir / "llm_baseline"
    out.mkdir(parents=True, exist_ok=True)
    return out


def select(n: int, force: bool) -> None:
    from sqlalchemy import select as sql_select

    from app.db.models import Alert, Case
    from app.db.session import SessionLocal

    path = _out_dir() / "cases.txt"
    if path.exists() and not force:
        raise SystemExit(f"{path} exists; the fixed set must stay fixed. Pass --force to replace it.")
    with SessionLocal() as db:
        rows = db.execute(
            sql_select(Case.id, Alert.is_laundering).join(Alert, Alert.id == Case.alert_id)
            .where(Case.status.in_(RERUNNABLE))
        ).all()
    ids = pick_cases([(int(cid), bool(laundering)) for cid, laundering in rows], n)
    path.write_text("".join(f"{cid}\n" for cid in ids))
    print(f"wrote {len(ids)} case ids to {path}")


def hit_daily_limit(lines: list[dict[str, Any]]) -> bool:
    """A failed call that hit a per-day limit: later cases would fail too, so the run stops."""
    return any(line.get("status") == "error" and line.get("limit") in DAILY_LIMITS for line in lines)


def to_rerun(previous: dict[str, Any], ids: list[int]) -> list[int]:
    """--retry-failed: cases with an LLM error, and cases the earlier run never reached."""
    done = {r["case_id"]: r for r in previous.get("cases", [])}
    return [cid for cid in ids if cid not in done or done[cid]["llm_errors"] > 0]


def _write(path: Path, label: str, ids: list[int], rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    settings = get_settings()
    ordered = [rows[cid] for cid in ids if cid in rows]
    result = {
        "label": label,
        "provider": settings.llm_provider,
        "model_heavy": settings.llm_model_heavy,
        "model_light": settings.llm_model_light,
        "cache_read": settings.llm_cache_read,
        "summary": summarize(ordered),
        "cases": ordered,
    }
    path.write_text(json.dumps(result, indent=2))
    return result


def run(label: str, pause: float = 0.0, retry_failed: bool = False) -> None:
    from app.db.models import Alert, Case
    from app.db.session import SessionLocal
    from app.orchestration.graph import get_graph
    from app.services.audit import write_event
    from app.services.cases import run_case_local, thread_id

    out = _out_dir()
    path = out / f"{label}.json"
    ids = [int(x) for x in (out / "cases.txt").read_text().split()]
    rows: dict[int, dict[str, Any]] = {}
    todo = ids
    if retry_failed:
        if not path.exists():
            raise SystemExit(f"{path} not found; --retry-failed adds to an earlier run with the same label")
        previous = json.loads(path.read_text())
        rows = {r["case_id"]: r for r in previous.get("cases", [])}
        todo = to_rerun(previous, ids)
        print(f"retrying {len(todo)} case(s): {todo}")
    collector = _LlmLines()
    logging.getLogger("neu.telemetry").addHandler(collector)
    try:
        for n, case_id in enumerate(todo):
            if n and pause:
                time.sleep(pause)  # stays under a tokens-per-minute limit such as Groq's free tier
            with SessionLocal() as db:
                case = db.get(Case, case_id)
                alert = db.get(Alert, case.alert_id) if case is not None else None
                if case is None or alert is None or case.status not in RERUNNABLE:
                    print(f"case {case_id}: skipped (missing or status {getattr(case, 'status', None)})")
                    continue
                attempt = int((case.state or {}).get("attempt", 0)) + 1
                case.state = {**(case.state or {}), "attempt": attempt}
                case.status = "open"
                db.commit()
                write_event(db, case_id, "workflow", "rerun", {"attempt": attempt, "source": "llm_baseline"})
                args = (alert.id, alert.account_id, alert.ts.isoformat(), list(alert.rules or []), alert.risk_score,
                        [int(i) for i in (alert.raw_json or {}).get("txn_ids", [])])
                laundering = bool(alert.is_laundering)
            start = len(collector.lines)
            run_case_local(case_id, *args, attempt)
            lines = [line for line in collector.lines[start:] if line.get("case_id") == case_id]
            final = get_graph().get_state({"configurable": {"thread_id": thread_id(case_id, attempt)}}).values
            with SessionLocal() as db:
                after = db.get(Case, case_id)
                status = after.status if after is not None else "missing"
            row = case_row(case_id, attempt, laundering, status, final, lines)
            rows[case_id] = row
            _write(path, label, ids, rows)  # saved after every case, so a stop keeps what ran
            print(f"case {case_id}: {status}, {row['llm_calls']} llm calls, "
                  f"{row['input_tokens'] + row['output_tokens']} tokens, ${row['cost_usd']}", flush=True)
            if hit_daily_limit(lines):
                print("stopped: a daily LLM limit was hit. After it resets, run again with --retry-failed.")
                break
    finally:
        logging.getLogger("neu.telemetry").removeHandler(collector)
    result = _write(path, label, ids, rows)
    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_select = sub.add_parser("select", help="pick the fixed case set")
    p_select.add_argument("--n", type=int, default=20)
    p_select.add_argument("--force", action="store_true", help="replace an existing set")
    p_run = sub.add_parser("run", help="rerun the fixed set and record tokens and cost")
    p_run.add_argument("--label", required=True, help="output name, for example before or after_1_0")
    p_run.add_argument("--fresh", action="store_true", help="skip reading llm_cache (LLM_CACHE_READ=false)")
    p_run.add_argument("--pause", type=float, default=0.0, help="seconds to wait between cases")
    p_run.add_argument("--retry-failed", action="store_true",
                       help="rerun only the cases of <label>.json that had an LLM error or were not reached")
    args = parser.parse_args()
    if args.cmd == "run" and args.fresh:
        # Set before the first get_settings() of the modules imported below.
        os.environ["LLM_CACHE_READ"] = "false"
        get_settings.cache_clear()
    if args.cmd == "select":
        select(args.n, args.force)
    else:
        run(args.label, args.pause, args.retry_failed)


if __name__ == "__main__":
    main()
