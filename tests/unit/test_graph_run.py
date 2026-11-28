"""Runs the compiled case graph end to end with stub agents and an in-memory checkpointer (plan.md section 25, phase 1).
Checks the per-party fan-out, the reducers, a single join, the stage order and the pause for the investigator."""

from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.agents import agents
from app.orchestration import graph


class _Db:
    def get(self, *_a: Any) -> None:
        return None

    def commit(self) -> None:
        pass


def test_case_graph_fans_out_joins_once_and_pauses(monkeypatch):
    order: list[str] = []

    def stub(name: str, out: Any):
        def fn(_db, state):
            order.append(name)
            return out(state) if callable(out) else out
        fn.__name__ = name
        return fn

    def typology(state):
        # Runs after the join, so every party has been screened and the flow paths are there.
        assert sorted(state["screened"]) == ["A", "B", "S"] and "paths" in state
        return {"typologies": []}

    monkeypatch.setattr(agents, "triage", stub("triage", {"status": "open"}))
    monkeypatch.setattr(agents, "load_counterparties", stub("load_counterparties", {"counterparties": ["A", "B"]}))
    monkeypatch.setattr(agents, "flow_tracer", stub("flow_tracer", {"paths": {"cycle": []}}))
    monkeypatch.setattr(agents, "adverse_media", stub("adverse_media", {"media_hits": []}))
    monkeypatch.setattr(agents, "screen_one", stub("screen_one", lambda s: {
        "screening_hits": [{"party_token_account": s["party_account"]}], "screened": [s["party_account"]]}))
    monkeypatch.setattr(agents, "join_branches", stub("join", {}))
    monkeypatch.setattr(agents, "typology", stub("typology", typology))
    monkeypatch.setattr(agents, "policy_grounding", stub("policy", {"policy_passages": []}))
    monkeypatch.setattr(agents, "report_writer", stub("report_writer", {"sar_draft": {"narrative": "n"}}))
    monkeypatch.setattr(agents, "sar_critic", stub("sar_critic", {"sar_review": {"ran": True, "findings": []}}))
    monkeypatch.setattr(agents, "report_revise", stub("report_revise", {}))

    @contextmanager
    def session():
        yield _Db()

    monkeypatch.setattr(graph, "SessionLocal", session)
    g = graph.build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t1"}, "recursion_limit": 20, "max_concurrency": 2}
    g.invoke({"case_id": 1, "attempt": 0, "account_id": "S", "alert_ts": "2022-09-01T12:00:00", "failures": []}, config)

    assert order.count("screen_one") == 3 and order.count("join") == 1
    tail = order[order.index("join"):]
    assert tail == ["join", "typology", "policy", "report_writer", "sar_critic", "report_revise"]
    snapshot = g.get_state(config)
    assert snapshot.next == ("await_human",)  # paused for the investigator
    assert len(snapshot.values["screening_hits"]) == 3
