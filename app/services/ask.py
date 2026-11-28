"""Ask the case: a tool-using agent for the investigator (plan.md section 25, phase 1.4).

Outside the case graph: the investigator drives it, one question at a time, so a tool loop is acceptable here. It is
bounded: at most ASK_MAX_TOOL_CALLS tool calls, then the model must answer. Each step is one complete_json call (one
forced schema: call a tool, or answer), so llm.py's cache, retries and telemetry apply. The tools are the MCP tools
(app/mcp/tools.py), called in process and scoped to this case: accounts must be case parties and the case id is fixed.

Only pseudonymized data reaches the model: party tokens and synthetic account ids. The question is scrubbed of the
case's party names first, and the answer again on the way out. Every question writes an "ask" audit event; the tools
write their own "mcp" events.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Alert, Case, CaseEvent, Party, SarDraft
from app.mcp import tools
from app.orchestration.prompts import ASK_SCHEMA, ASK_SYSTEM, ASK_TOOLS
from app.services import llm, pii
from app.services.audit import write_event
from app.services.telemetry import context as telemetry_context
from app.services.telemetry import timed

MAX_QUESTION_CHARS = 1000
MAX_RESULT_ITEMS = 20  # flows.MAX_ROWS_PER_SIDE rows fit
MAX_RESULT_CHARS = 8000
ASK_MAX_TOKENS = 1200
# Grounding checks on the answer, in code (no extra LLM call). A failed check adds a note in front of the answer.
NOT_CHECKED = "Note: not checked against the transaction data (no tool call succeeded); this rests on the case summary."
UNKNOWN_ACCOUNTS = "Note: these account ids are not in the case data or tool results:"
# A question about money moving needs a successful tool call before its answer counts as checked.
FLOW_WORDS = re.compile(r"\b(sen[dt]|receiv|paid|pay|transfer|counterpart|flow|fund|money|deposit|withdr|incoming|"
                        r"outgoing|inflow|outflow)", re.IGNORECASE)
# Account-id-like words in an answer: 8 or more letters and digits, with at least one of each (812F0D2B0).
ACCOUNT_LIKE = re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{8,64}\b")
SAR_NOTE = "draft narrative; cites at most 10 transactions, so it is not a full list of the case's transactions"


@dataclass
class AskResult:
    answer: str
    cited_txn_ids: list[int]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _trim(value: Any) -> Any:
    """Keeps tool results small: lists cut to MAX_RESULT_ITEMS, nested the same way."""
    if isinstance(value, list):
        return [_trim(v) for v in value[:MAX_RESULT_ITEMS]]
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    return value


def _txn_ids(value: Any) -> set[int]:
    """Every integer under a "txn_id", "txn_ids" or "cited_txn_ids" key, anywhere in a tool result or summary."""
    found: set[int] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("txn_ids", "cited_txn_ids", "evidence_txn_ids") and isinstance(v, list):
                found |= {i for i in v if isinstance(i, int)}
            elif k == "txn_id" and isinstance(v, int):
                found.add(v)
            else:
                found |= _txn_ids(v)
    elif isinstance(value, list):
        for v in value:
            found |= _txn_ids(v)
    return found


def _strings(value: Any) -> set[str]:
    """Every string value (and the words in it) anywhere in a summary or tool result."""
    if isinstance(value, str):
        return {value, *ACCOUNT_LIKE.findall(value)}
    if isinstance(value, dict):
        return set().union(*(_strings(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_strings(v) for v in value)) if value else set()
    return set()


def grounding(answer: str, question: str, summary: dict[str, Any], transcript: list[dict[str, Any]]) -> list[str]:
    """Checks the answer against what the model was given (no LLM). Returns the failed checks: "not_checked" when no
    tool call succeeded and tools were tried or the question is about money moving; "unknown_accounts:<ids>" when the
    answer names account ids found in neither the summary nor a successful tool result."""
    ok = [t["output"] for t in transcript if "error" not in t["output"]]
    failed: list[str] = []
    if not ok and (transcript or FLOW_WORDS.search(question)):
        failed.append("not_checked")
    unknown = sorted(set(ACCOUNT_LIKE.findall(answer)) - _strings([summary, ok, question]))
    if unknown:
        failed.append("unknown_accounts:" + ", ".join(unknown[:10]))
    return failed


def case_summary(db: Session, case: Case) -> dict[str, Any]:
    """What the model knows before any tool call: the alert, the party tokens, the typologies and the latest SAR."""
    alert = db.get(Alert, case.alert_id)
    token_accounts = (case.state or {}).get("token_accounts") or {"PARTY_001": case.account_id}
    typology = db.execute(
        select(CaseEvent.payload_json).where(CaseEvent.case_id == case.id, CaseEvent.node == "typology",
                                             CaseEvent.kind == "done").order_by(CaseEvent.id.desc()).limit(1)
    ).scalar_one_or_none()
    sar = db.execute(
        select(SarDraft.body_redacted).where(SarDraft.case_id == case.id).order_by(SarDraft.version.desc()).limit(1)
    ).scalar_one_or_none()
    return {
        "case_id": case.id,
        "status": case.status,
        "subject": "PARTY_001",
        "parties": token_accounts,  # token -> synthetic account id, never a name
        "alert": None if alert is None else {
            "ts": alert.ts.isoformat(), "rules": list(alert.rules or []), "risk_score": alert.risk_score,
            "txn_ids": [int(i) for i in (alert.raw_json or {}).get("txn_ids", [])][:20]},
        "typologies": (typology or {}).get("names", []),
        "sar": None if sar is None else {"note": SAR_NOTE, "activity": sar.get("activity"),
                                         "narrative": sar.get("narrative"), "cited_txn_ids": sar.get("cited_txn_ids", [])},
    }


def call_tool(case_id: int, accounts: set[str], tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Runs one MCP tool for this case. A refusal or failure comes back as {"error": ...} for the model to read."""
    try:
        if tool == "counterparties":
            if args.get("account_id") not in accounts:
                return {"error": "account_id must be one of this case's parties"}
            result: Any = tools.counterparties(str(args["account_id"]), str(args.get("start")), str(args.get("end")),
                                               case_id)
        elif tool == "graph_template":
            if args.get("account_id") not in accounts:
                return {"error": "account_id must be one of this case's parties"}
            result = tools.graph_template(str(args.get("name")), str(args["account_id"]), str(args.get("start")),
                                               str(args.get("end")), case_id)
        elif tool == "screen_party":
            result = tools.screen_party(case_id, str(args.get("party_token")))
        elif tool == "score_account":
            if args.get("account_id") not in accounts:
                return {"error": "account_id must be one of this case's parties"}
            result = tools.score_account(str(args["account_id"]))
        elif tool == "case_events":
            result = tools.case_events(case_id, min(int(args.get("limit") or 50), 50))
        else:
            return {"error": f"unknown tool {tool!r}; use one of {ASK_TOOLS}"}
    except tools.Refused as exc:
        return {"error": str(exc)}
    except (KeyError, TypeError, ValueError):
        return {"error": "missing or malformed arguments"}
    except Exception as exc:  # noqa: BLE001  (class name only: the message may carry provider detail)
        return {"error": f"tool failed: {type(exc).__name__}"}
    return {"result": _trim(result)}


Complete = Callable[..., dict[str, Any]]


def ask(db: Session, case: Case, question: str, complete: Complete | None = None) -> AskResult:
    settings = get_settings()
    complete = complete or llm.complete_json
    summary = case_summary(db, case)
    accounts = set(summary["parties"].values())
    names = [p.name for p in db.execute(select(Party).where(Party.account_id.in_(accounts))).scalars()]
    scrubbed = pii.scrub_text(question[:MAX_QUESTION_CHARS], names)
    transcript: list[dict[str, Any]] = []
    max_calls = settings.ask_max_tool_calls
    out: dict[str, Any] = {}
    with telemetry_context(agent="ask", case_id=case.id), timed("ask_question", case_id=case.id) as line:
        # Bounded: max_calls tool calls, then one more step that must answer (test_no_loops checks the bound).
        for step in range(max_calls + 1):
            must_answer = step == max_calls
            user = json.dumps({"case": summary, "question": scrubbed, "tool_results": transcript,
                               "must_answer_now": must_answer}, separators=(",", ":"), default=str)[:20_000]
            out = complete(db, model=settings.llm_model_light, system=ASK_SYSTEM, user=user, schema_name="ask_step",
                           schema=ASK_SCHEMA, max_completion_tokens=ASK_MAX_TOKENS)
            if out.get("action") != "call_tool" or must_answer:
                break
            raw_args = out.get("args")
            args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            tool = str(out.get("tool"))
            result = call_tool(case.id, accounts, tool, args)
            text = json.dumps(result, separators=(",", ":"), default=str)
            transcript.append({"tool": tool, "args": args, "output": result if len(text) <= MAX_RESULT_CHARS
                               else {"note": "result cut to fit", "text": text[:MAX_RESULT_CHARS]}})
        line["tool_calls"] = len(transcript)
        known = _txn_ids(summary) | _txn_ids([t["output"] for t in transcript])
        cited = [i for i in out.get("cited_txn_ids") or [] if isinstance(i, int) and i in known]
        answer = pii.scrub_text(str(out.get("answer") or "").strip(), names) or "No answer was produced; try rewording."
        failed = grounding(answer, scrubbed, summary, transcript)
        # Names of the failed checks only; the account ids stay out of telemetry.
        line["grounding"] = [f.split(":")[0] for f in failed] or ["ok"]
    notes = [NOT_CHECKED if f == "not_checked" else f"{UNKNOWN_ACCOUNTS} {f.split(':', 1)[1]}." for f in failed]
    answer = " ".join([*notes, answer])
    calls = [{"tool": t["tool"], "args": t["args"], "ok": "error" not in t["output"]} for t in transcript]
    write_event(db, case.id, "ask", "answered", {
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(), "tool_calls": len(calls), "cited": len(cited),
        "grounding": line["grounding"]})
    return AskResult(answer=answer, cited_txn_ids=cited, tool_calls=calls)
