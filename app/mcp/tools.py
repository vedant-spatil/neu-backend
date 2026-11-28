"""AML tools behind the MCP server (plan.md section 25, phase 1.1). Read-only wrappers over existing services.

- Graph access is a named template only (graph_store.TEMPLATES). No Cypher comes from the caller.
- Screening takes a case token (PARTY_001), never a name, and returns no names.
- Case queries go through a validated QuerySpec.
- Counterparties (who sent or received money) read Postgres through services/flows.py.
A call made for a case writes a case_events row (node "mcp", kind = tool name, a hash of the arguments). Every call
writes one mcp_call telemetry line; a refused call has status=error and error_type=Refused.
"""

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Alert, Case, CaseEvent, Party, TriageScore
from app.db.session import SessionLocal
from app.schemas.query import QuerySpec
from app.services import case_query, flows, graph_store, sanctions
from app.services.audit import write_event
from app.services.telemetry import timed

TOKEN_RE = re.compile(r"^PARTY_\d{3}$")
ACCOUNT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_WINDOW = timedelta(days=7)
# Same thresholds as the Flow Tracer (app/agents/agents.py).
TEMPLATE_PARAMS: dict[str, dict[str, int]] = {"fan_out": {"min_targets": 10}, "fan_in": {"min_sources": 10}, "cycle": {}}
# No "caption": it is the matched name, which would put a customer-like name in front of the model.
HIT_FIELDS = ("dataset", "id", "score", "program_id")
MAX_EVENTS = 500


class Refused(ValueError):
    """A call the tools will not run. The message is safe to return to the caller."""


def _case(db: Session, case_id: int) -> Case:
    case = db.get(Case, case_id)
    if case is None:
        raise Refused(f"case {case_id} not found")
    return case


def _audit(db: Session, case_id: int, tool: str, args: dict[str, Any]) -> None:
    digest = hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()
    write_event(db, case_id, "mcp", tool, {"args_sha256": digest})


# Dashes models write in place of "-" (gpt-oss often writes U+2011, the non-breaking hyphen).
DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"})


def _timestamp(value: str, field: str) -> datetime:
    """ISO 8601, read leniently: odd dashes, "2022-09-01 T00:00" and a trailing Z are accepted. A zoned time is
    turned into naive UTC, as Neo4j reads a naive one, so a zoned and a naive bound can be compared."""
    text = str(value).translate(DASHES).strip().replace(" T", "T")
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        raise Refused(f"{field} must be an ISO 8601 timestamp such as 2022-09-01T00:00:00") from None
    return ts if ts.tzinfo is None else ts.astimezone(UTC).replace(tzinfo=None)


def graph_template(name: str, account_id: str, start: str, end: str, case_id: int | None = None) -> list[dict[str, Any]]:
    with timed("mcp_call", tool="graph_template", case_id=case_id) as line:
        # "refused" names the check that failed (a fixed word, never the caller's value).
        if name not in graph_store.TEMPLATES:
            line["refused"] = "name"
            raise Refused(f"unknown template {name!r}; use one of {sorted(graph_store.TEMPLATES)}")
        if not ACCOUNT_RE.match(account_id):
            line["refused"] = "account_id"
            raise Refused("account_id must be 1 to 64 letters, digits, '_' or '-'")
        line["refused"] = "time"
        s, e = _timestamp(start, "start"), _timestamp(end, "end")
        if not timedelta(0) < e - s <= MAX_WINDOW:
            line["refused"] = "window"
            raise Refused("the window must be positive and at most 7 days")
        del line["refused"]
        params = {"acct": account_id, "start": s.isoformat(), "end": e.isoformat(), **TEMPLATE_PARAMS[name]}
        if case_id is not None:
            with SessionLocal() as db:
                _case(db, case_id)
                _audit(db, case_id, "graph_template", {"name": name, **params})
        return graph_store.run_template(name, **params)


def counterparties(account_id: str, start: str, end: str, case_id: int | None = None) -> dict[str, Any]:
    """Who sent money to the account and who received money from it in a window of at most 7 days (Postgres)."""
    with timed("mcp_call", tool="counterparties", case_id=case_id) as line:
        if not ACCOUNT_RE.match(account_id):
            line["refused"] = "account_id"
            raise Refused("account_id must be 1 to 64 letters, digits, '_' or '-'")
        line["refused"] = "time"
        s, e = _timestamp(start, "start"), _timestamp(end, "end")
        if not timedelta(0) < e - s <= MAX_WINDOW:
            line["refused"] = "window"
            raise Refused("the window must be positive and at most 7 days")
        del line["refused"]
        with SessionLocal() as db:
            if case_id is not None:
                _case(db, case_id)
                _audit(db, case_id, "counterparties", {"acct": account_id, "start": s.isoformat(), "end": e.isoformat()})
            return flows.counterparties(db, account_id, s, e)


def screen_party(case_id: int, party_token: str) -> dict[str, Any]:
    with timed("mcp_call", tool="screen_party", case_id=case_id):
        if not TOKEN_RE.match(party_token):
            raise Refused("party_token must be a case token such as PARTY_001; names are refused")
        with SessionLocal() as db:
            case = _case(db, case_id)
            account = ((case.state or {}).get("token_accounts") or {}).get(party_token)
            if account is None:
                raise Refused(f"{party_token} is not on case {case_id}; a case drafted before this tool needs a rerun")
            party = db.execute(select(Party).where(Party.account_id == account)).scalar_one_or_none()
            _audit(db, case_id, "screen_party", {"party_token": party_token})
        if party is None:
            return {"party_token": party_token, "screened": False, "hits": []}
        hits = sanctions.match_party(party.name, party.dob, party.country)
        return {"party_token": party_token, "screened": True, "hits": [{k: h.get(k) for k in HIT_FIELDS} for h in hits]}


def score_account(account_id: str) -> dict[str, Any]:
    with timed("mcp_call", tool="score_account"):
        if not ACCOUNT_RE.match(account_id):
            raise Refused("account_id must be 1 to 64 letters, digits, '_' or '-'")
        with SessionLocal() as db:
            scores = db.execute(
                select(TriageScore.score_date, TriageScore.score, TriageScore.model_version, TriageScore.reason_codes)
                .where(TriageScore.account_id == account_id)
                .order_by(TriageScore.score_date.desc())
                .limit(10)
            ).all()
            model_alerts = db.execute(
                select(func.count(), func.max(Alert.risk_score))
                .where(Alert.account_id == account_id, Alert.source == "model")
            ).one()
        return {
            "account_id": account_id,
            "triage_scores": [{"date": r.score_date.isoformat(), "score": r.score, "model_version": r.model_version,
                               "reason_codes": list(r.reason_codes or [])} for r in scores],
            "model_alerts": {"count": int(model_alerts[0]), "max_score": model_alerts[1]},
        }


def query_cases(spec: QuerySpec) -> list[dict[str, Any]]:
    with timed("mcp_call", tool="query_cases"), SessionLocal() as db:
        return case_query.query_cases(db, spec)


def case_events(case_id: int, limit: int = 200) -> list[dict[str, Any]]:
    with timed("mcp_call", tool="case_events", case_id=case_id):
        if not 1 <= limit <= MAX_EVENTS:
            raise Refused(f"limit must be 1 to {MAX_EVENTS}")
        with SessionLocal() as db:
            _case(db, case_id)
            rows = db.execute(
                select(CaseEvent.node, CaseEvent.kind, CaseEvent.created_at, CaseEvent.payload_json)
                .where(CaseEvent.case_id == case_id)
                .order_by(CaseEvent.id)
                .limit(limit)
            ).all()
            _audit(db, case_id, "case_events", {"limit": limit})
        return [{"node": r.node, "kind": r.kind, "at": r.created_at.isoformat() if r.created_at else None,
                 "payload": r.payload_json} for r in rows]
