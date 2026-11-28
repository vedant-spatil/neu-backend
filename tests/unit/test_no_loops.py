"""Guards against runaway agent loops that burn tokens (see RECURSION_LIMIT in services/cases.py)."""

import itertools

from app.orchestration.graph import build_graph
from app.services.cases import RECURSION_LIMIT


def _has_cycle(edges: set[tuple[str, str]]) -> bool:
    adj: dict[str, list[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
    state: dict[str, int] = {}  # 0 unseen, 1 on stack, 2 done

    def visit(n: str) -> bool:
        state[n] = 1
        for m in adj.get(n, []):
            if state.get(m) == 1:
                return True
            if state.get(m) is None and visit(m):
                return True
        state[n] = 2
        return False

    return any(state.get(n) is None and visit(n) for n in list(adj))


def test_workflow_graph_is_acyclic():
    g = build_graph(checkpointer=None).get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    assert not _has_cycle(edges)


def test_typology_runs_after_flow_and_screening():
    """Typology reads the flow paths and screening hits, so it must run after both (plan.md section 25, phase 1.0)."""
    g = build_graph(checkpointer=None).get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    assert {("flow_tracer", "join"), ("screen_one", "join"), ("adverse_media", "join"), ("join", "typology")} <= edges
    assert ("load_counterparties", "typology") not in edges


def test_phase_one_stages_run_in_order():
    """typology -> policy -> report_writer -> sar_critic -> report_revise -> await_human, all forward (1.5, 1.6)."""
    g = build_graph(checkpointer=None).get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    chain = ["typology", "policy", "report_writer", "sar_critic", "report_revise", "await_human"]
    assert set(itertools.pairwise(chain)) <= edges
    assert ("report_revise", "report_writer") not in edges  # the revise is a stage, not a loop


def test_fan_out_is_one_send_per_party_and_bounded():
    from langgraph.types import Send

    from app.config import get_settings
    from app.orchestration.graph import _fan_out

    out = _fan_out({"case_id": 1, "attempt": 0, "account_id": "S", "counterparties": ["A", "B"]})
    sends = [s for s in out if isinstance(s, Send)]
    assert {"flow_tracer", "adverse_media"} <= {s for s in out if isinstance(s, str)}
    assert [s.arg["party_account"] for s in sends] == ["S", "A", "B"]
    assert 1 <= get_settings().fanout_max <= 50 and 1 <= get_settings().fanout_concurrency <= 16


def test_ask_loop_is_bounded():
    """The Ask agent may loop on tools, but never more than ASK_MAX_TOOL_CALLS, plus one forced answer."""
    import inspect

    from app.config import get_settings
    from app.services import ask

    assert "range(max_calls + 1)" in inspect.getsource(ask.ask)
    assert 1 <= get_settings().ask_max_tool_calls <= 8


def test_recursion_limit_is_bounded():
    assert 0 < RECURSION_LIMIT <= 25


def test_llm_retries_are_bounded():
    import inspect

    from app.services import llm

    src = inspect.getsource(llm._complete)  # complete_json's provider calls
    assert "range(ATTEMPTS)" in src and llm.ATTEMPTS == 3  # at most 3 provider calls per request
