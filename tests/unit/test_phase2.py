"""Phase 2 (plan.md section 25): LLM panels on the observability page, and the cost cuts. No AWS, LLM or database."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.agents import agents
from app.orchestration import graph
from app.services import observability as obs

RESULTS = {
    "llm_agents": [
        {"agent": "report_writer", "calls": "20", "tok_in":"32000", "tok_out":"25000", "usd":"0.0198", "p95": "4000",
         "throttled": "3", "retries": "4"},
        {"agent": "typology", "calls": "20", "tok_in":"28000", "tok_out":"15000", "usd":"0.0066", "p95": "1500",
         "throttled": "0", "retries": "5"},
    ],
    "llm_agent_errors": [{"agent": "report_writer", "errors": "2"}],
    "llm_flags": [
        {"agent": "typology", "llm_cache_hit": "1", "truncated": "0", "calls": "4"},
        {"agent": "typology", "llm_cache_hit": "0", "truncated": "1", "calls": "1"},
        {"agent": "report_writer", "llm_cache_hit": "false", "truncated": "false", "calls": "20"},
    ],
    "llm_models": [{"model": "openai/gpt-oss-120b", "calls": "20", "tok_in":"32000", "tok_out":"25000", "usd":"0.0198"}],
    "llm_cases": [{"case_id": "3", "tok_in":"3000", "tok_out":"2000", "usd":"0.0013", "calls": "2"},
                  {"case_id": "4", "tok_in":"2000", "tok_out":"1000", "usd":"0.0009", "calls": "2"}],
    "llm_trend": [{"bin(1h)": "2026-11-28 10:00:00.000", "tok_in":"100", "tok_out":"50", "usd":"0.0001"}],
    "mcp_tools": [{"tool": "graph_template", "calls": "6", "p95": "900"}],
    "mcp_errors": [{"tool": "graph_template", "errors": "1"}],
    "ask": [{"questions": "3", "tools": "2.0", "p95": "8000"}],
}


def test_llm_panels_are_shaped_from_the_query_rows():
    out = obs.build_summary(RESULTS, 24, daily_budget=200_000)
    llm = out["llm"]
    assert (llm["calls"], llm["input_tokens"], llm["output_tokens"]) == (40, 60_000, 40_000)
    assert llm["cost_usd"] == 0.0264 and llm["errors"] == 2 and llm["throttled"] == 3
    assert llm["cache_hits"] == 4 and llm["cache_hit_rate"] == 0.1 and llm["truncated"] == 1
    assert llm["tokens_per_case_avg"] == 4000.0 and llm["tokens_per_case_p95"] == 5000.0
    assert llm["budget_used_pct"] == 50.0
    writer = out["llm_agents"][0]
    assert writer["agent"] == "report_writer" and writer["share"] == 0.57 and writer["errors"] == 2
    assert out["top_cases"][0] == {"case_id": 3, "tokens": 5000, "cost_usd": 0.0013, "calls": 2}
    assert out["mcp_tools"] == [{"tool": "graph_template", "calls": 6, "p95_ms": 900.0, "errors": 1}]
    assert out["ask"] == {"questions": 3, "avg_tool_calls": 2.0, "p95_ms": 8000.0}
    assert out["llm_trend"][0]["input_tokens"] == 100


def test_empty_llm_panels_and_budget_only_for_a_day():
    out = obs.build_summary({}, 168, daily_budget=1000)
    assert out["llm"]["calls"] == 0 and out["llm"]["cache_hit_rate"] is None
    assert out["llm"]["budget_used_pct"] is None and out["llm_agents"] == [] and out["top_cases"] == []


def test_cost_per_approved_sar():
    out = obs.add_approved(obs.build_summary(RESULTS, 24), 4)
    assert out["llm"]["approved_cases"] == 4 and out["llm"]["cost_per_approved_sar"] == 0.0066
    assert obs.add_approved(obs.build_summary(RESULTS, 24), 0)["llm"]["cost_per_approved_sar"] is None
    assert obs.add_approved({"enabled": False}, 3) == {"enabled": False}


def test_several_log_groups_and_trend_bins():
    assert obs.log_groups("/aml/prod, /aws/bedrock-agentcore/runtimes/x ,") == [
        "/aml/prod", "/aws/bedrock-agentcore/runtimes/x"]
    assert obs.log_groups(None) == []
    assert "bin(1h)" in obs.queries(24)["llm_trend"] and "bin(6h)" in obs.queries(168)["llm_trend"]
    seen: dict[str, Any] = {}

    class Logs:
        def start_query(self, **kw):
            seen["groups"] = kw["logGroupNames"]
            return {"queryId": "q"}

        def get_query_results(self, queryId):
            return {"status": "Complete", "results": []}

    obs._run_queries(Logs(), ["/a", "/b"], 0, 10, {"x": "filter 1"})
    assert seen["groups"] == ["/a", "/b"]


def test_llm_queries_avoid_the_aliases_logs_insights_rejected():
    import re

    for name, q in obs.queries(24).items():
        assert not re.search(r"\bas (input|output|cost)\b", q), name


def test_a_malformed_query_skips_only_its_panel():
    from botocore.exceptions import ClientError

    class Logs:
        def start_query(self, **kw):
            if "bad" in kw["queryString"]:
                raise ClientError({"Error": {"Code": "MalformedQueryException", "Message": "x"}}, "StartQuery")
            return {"queryId": kw["queryString"]}

        def get_query_results(self, queryId):
            return {"status": "Complete", "results": [[{"field": "runs", "value": "2"}]]}

    done = obs._run_queries(Logs(), ["/a"], 0, 10, {"runs": "good", "llm_trend": "bad"})
    assert done["_skipped"] == [{"name": "llm_trend"}] and done["runs"] == [{"runs": "2"}]
    out = obs.build_summary(done, 24)
    assert out["skipped_panels"] == ["llm_trend"] and out["case_runs"] == 2


def test_trend_reads_the_unaliased_bin_and_sorts_by_time():
    rows = [{"bin(1h)": "2026-11-28 11:00:00.000", "tok_in":"5", "tok_out":"1", "usd":"0"},
            {"bin(1h)": "2026-11-28 10:00:00.000", "tok_in":"9", "tok_out":"2", "usd":"0"}]
    trend = obs.build_summary({"llm_trend": rows}, 24)["llm_trend"]
    assert [t["input_tokens"] for t in trend] == [9, 5] and trend[0]["time"].startswith("2026-11-28 10")
    assert " as " not in obs.queries(24)["llm_trend"].split("by bin")[1]


# ---- Cost cuts ----------------------------------------------------------------------------------------------------

def _settings(monkeypatch, **overrides: Any) -> None:
    from app.config import get_settings

    fake = SimpleNamespace(**{**get_settings().model_dump(), **overrides})
    monkeypatch.setattr(agents, "get_settings", lambda: fake)


def test_sar_needed_only_with_a_typology_or_a_hit(monkeypatch):
    _settings(monkeypatch, sar_skip_when_empty=True)
    assert not agents.needs_sar({"typologies": [], "screening_hits": []})
    assert agents.needs_sar({"typologies": [{"name": "funnel"}]})
    assert agents.needs_sar({"screening_hits": [{"dataset": "sanctions"}]})
    _settings(monkeypatch, sar_skip_when_empty=False)
    assert agents.needs_sar({})


def test_sar_prompt_is_compact(monkeypatch):
    rows = [{"txn_id": 7, "ts": "2022-09-01T12:34:56", "from": "S", "to": "A", "amount": 9500.0, "currency": "USD",
             "format": "Cash"}]
    monkeypatch.setattr(agents, "_txn_rows", lambda _db, _ids: rows)
    ev = agents._sar_evidence(None, {"account_id": "S", "alert_ts": "2022-09-01T12:00:00", "txn_ids": [7]},
                              {"S": "PARTY_001"})  # type: ignore[arg-type]
    assert "txn_ids" not in ev  # the full ID list is no longer sent
    assert ev["transactions"]["rows"] == [[7, "2022-09-01T12:34", "S", "A", 9500.0, "USD", "Cash"]]
    text = agents._prompt(ev)
    assert ", " not in text and ": " not in text and len(text) < len(str(ev))


def test_graph_skips_the_sar_when_there_is_nothing_to_report(monkeypatch):
    order: list[str] = []

    def stub(name: str, out: Any):
        def fn(_db, _state):
            order.append(name)
            return out
        fn.__name__ = name
        return fn

    for name, out in [("triage", {"status": "open"}), ("load_counterparties", {"counterparties": []}),
                      ("flow_tracer", {"paths": {}}), ("adverse_media", {"media_hits": []}),
                      ("screen_one", {"screened": ["S"]}), ("join_branches", {}), ("typology", {"typologies": []}),
                      ("policy_grounding", {"policy_passages": []}), ("sar_skipped", {"sar_review": {"skipped": True}}),
                      ("report_writer", {}), ("sar_critic", {}), ("report_revise", {})]:
        monkeypatch.setattr(agents, name, stub(name, out))
    _settings(monkeypatch, sar_skip_when_empty=True)

    class Db:
        def get(self, *_a):
            return None

        def commit(self):
            pass

    @contextmanager
    def session():
        yield Db()

    monkeypatch.setattr(graph, "SessionLocal", session)
    g = graph.build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "t2"}, "recursion_limit": 20}
    g.invoke({"case_id": 2, "attempt": 0, "account_id": "S", "alert_ts": "2022-09-01T12:00:00", "failures": []}, config)
    assert "sar_skipped" in order and "report_writer" not in order and "sar_critic" not in order
    assert g.get_state(config).next == ("await_human",)
