"""Per-check report of the typology judge (plan.md section 25, phase 1.2). No database."""

from app.evaluation.typology_checks import blocking, check_rates, value_spread

ROWS = [
    {"case_id": 14, "is_laundering": True,
     "checks": {"scatter_gather": {"rule_r6": "met", "forwarded_to_one_sink": "not_met"}}},
    {"case_id": 3, "is_laundering": False,
     "checks": {"scatter_gather": {"rule_r6": "met", "forwarded_to_one_sink": "not_met"}}},
    {"case_id": 4, "is_laundering": False,
     "checks": {"scatter_gather": {"rule_r6": "not_met", "forwarded_to_one_sink": "unknown"}}},
]


def test_rates_split_laundering_from_other():
    cell = check_rates(ROWS)["scatter_gather"]["rule_r6"]
    assert cell["laundering"] == {"met": 1, "cases": 1, "rate": 1.0}
    assert cell["other"] == {"met": 1, "cases": 2, "rate": 0.5}


def test_value_spread_shows_laundering_values_next_to_the_others():
    rows = [{"case_id": 14, "is_laundering": True, "checks": {}, "values": {"layering": {"ratio": 0.95}}},
            {"case_id": 3, "is_laundering": False, "checks": {}, "values": {"layering": {"ratio": 0.3}}},
            {"case_id": 4, "is_laundering": False, "checks": {}, "values": {"layering": {"ratio": 1.6}}},
            {"case_id": 5, "is_laundering": False, "checks": {}}]  # an older event without values
    cell = value_spread(rows)["layering"]["ratio"]
    assert cell["laundering"] == [0.95]
    assert cell["other"] == {"min": 0.3, "median": 1.6, "max": 1.6, "cases": 2}


def test_recompute_runs_the_judge_without_the_llm(monkeypatch):
    from contextlib import contextmanager
    from datetime import datetime
    from types import SimpleNamespace

    from app.db import session as db_session
    from app.evaluation import typology_checks
    from app.services import graph_store, typology_judge

    alert = SimpleNamespace(account_id="S", ts=datetime(2022, 9, 1, 12), rules=["R3_fan_in"], raw_json={"txn_ids": [1]},
                            is_laundering=True)
    case = SimpleNamespace(alert_id=9)

    class Db:
        def get(self, model, _id):
            return case if model.__name__ == "Case" else alert

    @contextmanager
    def session():
        yield Db()

    seen: dict = {}

    def fake_run(_db, state, ask_llm):
        seen.update(state=state, answer=ask_llm(None, None))
        return SimpleNamespace(event={"names": ["funnel"], "checks": {"funnel": {"many_sources": "met"}},
                                      "values": {"funnel": {"many_sources": 12.0}}})

    monkeypatch.setattr(db_session, "SessionLocal", session)
    monkeypatch.setattr(graph_store, "run_template", lambda name, **_k: [{"txn_ids": [5]}])
    monkeypatch.setattr(typology_judge, "run", fake_run)
    rows = typology_checks.recompute([199])
    assert rows == [{"case_id": 199, "is_laundering": True, "names": ["funnel"],
                     "checks": {"funnel": {"many_sources": "met"}}, "values": {"funnel": {"many_sources": 12.0}}}]
    assert seen["answer"] == ("unknown", []) and seen["state"]["paths"] == {"cycle": [{"txn_ids": [5]}]}
    assert seen["state"]["alert_rules"] == ["R3_fan_in"]


def test_blocking_lists_unmet_checks_on_laundering_cases_only():
    assert blocking(ROWS) == {14: {"scatter_gather": ["forwarded_to_one_sink"]}}
