"""LangGraph workflow per case (plan section 4).

triage -> (low risk: close) | load_counterparties
       -> [flow_tracer | adverse_media | screen_one x N (Send, one per party)]
       -> join -> typology -> policy -> report_writer -> sar_critic -> report_revise -> await_human (interrupt)
       -> finalize
       (policy -> sar_skipped -> await_human when there is no typology and no screening hit: no SAR, phase 2.5)

Typology runs after the join, so it sees the flow paths and screening hits (plan.md section 25, phase 1.0). Screening
fans out per party (1.3); policy grounds the SAR (1.6); the critic checks it and report_revise fixes it once (1.5);
adverse media is a no-op unless enabled (1.7). Every edge goes forward, so the graph has no cycles.
"""

from collections.abc import Callable
from typing import Any

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from psycopg.rows import dict_row
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.agents import agents
from app.config import get_settings
from app.db.models import Case, Decision
from app.db.session import SessionLocal
from app.orchestration.state import CaseState
from app.services.audit import write_event
from app.services.telemetry import context as telemetry_context
from app.services.telemetry import timed


def _node(fn: Callable[[Session, dict[str, Any]], dict[str, Any]]) -> Callable[[CaseState], dict[str, Any]]:
    """Each node gets its own DB session, so parallel branches never share one. The telemetry context names the agent
    and case, so LLM calls made inside the node are labelled with them."""

    def run(state: CaseState) -> dict[str, Any]:
        case_id = state.get("case_id")
        with timed("node", node=fn.__name__, case_id=case_id), \
                telemetry_context(agent=fn.__name__, case_id=case_id, attempt=state.get("attempt")), \
                SessionLocal() as db:
            return fn(db, dict(state))

    run.__name__ = fn.__name__
    return run


def _await_human(state: CaseState) -> dict[str, Any]:
    review = {
        "case_id": state["case_id"],
        "sar_draft": state.get("sar_draft"),
        "typologies": state.get("typologies", []),
        "screening_hits": state.get("screening_hits", []),
        "sar_review": state.get("sar_review"),
        "media_hits": state.get("media_hits", []),
        "failures": state.get("failures", []),
    }
    with SessionLocal() as db:
        case = db.get(Case, state["case_id"])
        if case is not None:
            case.status = "awaiting_review"
            db.commit()
        if review["failures"]:
            # A branch failed, so the case is waiting for review without its screening, typology or flow results. Say so in
            # the audit trail; the investigator decides whether to restart it.
            write_event(db, state["case_id"], "review", "incomplete", {"failures": review["failures"]})
    decision = interrupt(review)  # resumed with Command(resume=decision_dict)
    return {"decision": decision, "status": "awaiting_review"}


def _finalize(state: CaseState) -> dict[str, Any]:
    decision = state.get("decision") or {}
    action = decision.get("action", "close")
    status = "approved" if action == "approve" else "closed"
    with SessionLocal() as db:
        case = db.get(Case, state["case_id"])
        if case is not None:
            case.status = status
            case.closed_at = func.now()
            db.add(
                Decision(
                    case_id=state["case_id"],
                    action=action,
                    reason=decision.get("reason", ""),
                    typologies=decision.get("typologies", []),
                    actor_user_id=int(decision["actor_user_id"]),
                )
            )
            db.commit()
        write_event(db, state["case_id"], "finalize", "decision", {"action": action})
    return {"status": status}


def _close_low(state: CaseState) -> dict[str, Any]:
    with SessionLocal() as db:
        case = db.get(Case, state["case_id"])
        if case is not None:
            case.status = "closed"
            db.commit()
    return {"status": "closed_low_risk"}


def _after_triage(state: CaseState) -> str:
    return "close_low" if state.get("status") == "closed_low_risk" else "load_counterparties"


def _after_policy(state: CaseState) -> str:
    """No typology and no screening hit: skip the SAR draft and its critic (plan.md section 25, phase 2.5)."""
    return "report_writer" if agents.needs_sar(dict(state)) else "sar_skipped"


def _fan_out(state: CaseState) -> list[Any]:
    """The parallel step: the flow tracer, adverse media, and one screen_one per party (subject first)."""
    base = {"case_id": state["case_id"], "attempt": state.get("attempt")}
    parties = [state["account_id"], *state.get("counterparties", [])]
    return ["flow_tracer", "adverse_media", *(Send("screen_one", {**base, "party_account": a}) for a in parties)]


def build_graph(checkpointer: Any):
    g = StateGraph(CaseState)
    g.add_node("triage", _node(agents.triage))
    g.add_node("close_low", _close_low)
    g.add_node("load_counterparties", _node(agents.load_counterparties))
    g.add_node("flow_tracer", _node(agents.flow_tracer))
    g.add_node("screen_one", _node(agents.screen_one))
    g.add_node("adverse_media", _node(agents.adverse_media))
    g.add_node("join", _node(agents.join_branches))
    g.add_node("typology", _node(agents.typology))
    g.add_node("policy", _node(agents.policy_grounding))
    g.add_node("sar_skipped", _node(agents.sar_skipped))
    g.add_node("report_writer", _node(agents.report_writer))
    g.add_node("sar_critic", _node(agents.sar_critic))
    g.add_node("report_revise", _node(agents.report_revise))
    g.add_node("await_human", _await_human)
    g.add_node("finalize", _finalize)

    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", _after_triage, {"close_low": "close_low", "load_counterparties": "load_counterparties"})
    g.add_edge("close_low", END)
    branches = ["flow_tracer", "adverse_media", "screen_one"]
    g.add_conditional_edges("load_counterparties", _fan_out, branches)
    for branch in branches:
        g.add_edge(branch, "join")
    g.add_edge("join", "typology")
    g.add_edge("typology", "policy")
    g.add_conditional_edges("policy", _after_policy, {"report_writer": "report_writer", "sar_skipped": "sar_skipped"})
    g.add_edge("sar_skipped", "await_human")
    g.add_edge("report_writer", "sar_critic")
    g.add_edge("sar_critic", "report_revise")
    g.add_edge("report_revise", "await_human")
    g.add_edge("await_human", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


_compiled: Any = None


def get_graph() -> Any:
    """Compiled graph with a long-lived Postgres checkpointer (pending cases survive restarts)."""
    global _compiled
    if _compiled is None:
        conn_str = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
        conn = psycopg.connect(conn_str, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
        saver.setup()
        _compiled = build_graph(saver)
    return _compiled


__all__ = ["build_graph", "get_graph", "Command"]
