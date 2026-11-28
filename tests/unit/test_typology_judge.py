"""Typology judge: YAML checks evaluated in code, llm checks gated (plan.md section 25, phase 1.2). No database."""

from datetime import datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from app.orchestration.prompts import TYPOLOGY_NAMES
from app.services import typology_judge as tj

T0 = datetime(2022, 9, 1, 12, 0)
SUBJECT = "S"


def _t(i: int, src: str, dst: str, amount: float, fmt: str = "ACH", hours: int = 0) -> tj.Txn:
    return tj.Txn(i, T0 + timedelta(hours=hours), src, dst, amount, fmt)


def _ev(txns=(), second_hop=(), rules=(), cycles: Any = (), alert_ids=(1,)) -> tj.Evidence:
    return tj.Evidence(SUBJECT, set(rules), list(alert_ids), list(txns), list(second_hop),
                       None if cycles is None else list(cycles))


def _spec(name: str) -> tj.TypologySpec:
    return {s.name: s for s in tj.library()[0]}[name]


def _never(*_a):
    pytest.fail("the llm must not be asked")


def test_library_covers_every_typology_name():
    specs, version = tj.library()
    assert sorted(s.name for s in specs) == sorted(TYPOLOGY_NAMES)
    assert len(version) == 12


@pytest.mark.parametrize("check", [
    {"id": "a", "metric": "in_count", "op": "between", "value": 3},
    {"id": "a", "metric": "in_count", "op": ">=", "value": [1, 2]},
    {"id": "a", "metric": "rule_fired", "params": {"rule": "R9_made_up"}, "op": "==", "value": 1},
    {"id": "a", "metric": "llm"},
    {"id": "a", "metric": "cypher", "op": ">=", "value": 1},
])
def test_bad_checks_are_refused(check):
    with pytest.raises(ValidationError):
        tj.TypologySpec(name="funnel", description="d", source="s", checks=[check])


def test_unknown_typology_name_is_refused():
    with pytest.raises(ValidationError):
        tj.TypologySpec(name="invented", description="d", source="s",
                        checks=[{"id": "a", "metric": "in_count", "op": ">=", "value": 1}])


def test_structuring_needs_near_threshold_cash():
    cash = [_t(10 + i, SUBJECT, f"B{i}", 9_500, "Cash", i) for i in range(3)]
    out = tj.evaluate(_spec("structuring"), _ev(cash, rules=["R1_structuring"]), _never)
    assert out["proposed"] and out["evidence_txn_ids"] == [1, 10, 11, 12]
    small = [_t(10 + i, SUBJECT, f"B{i}", 500, "Cash", i) for i in range(3)]
    assert not tj.evaluate(_spec("structuring"), _ev(small, rules=["R1_structuring"]), _never)["proposed"]


def test_scatter_gather_needs_money_to_reach_one_sink():
    scatter = [_t(10 + i, SUBJECT, f"B{i}", 1_000, hours=i) for i in range(3)]
    kept = [_t(20 + i, f"B{i}", "C", 100, hours=5) for i in range(3)]  # intermediaries keep 90%
    assert not tj.evaluate(_spec("scatter_gather"), _ev(scatter, kept, rules=["R6_scatter_gather"]), _never)["proposed"]
    forwarded = [_t(20 + i, f"B{i}", "C", 950, hours=5) for i in range(3)]
    out = tj.evaluate(_spec("scatter_gather"), _ev(scatter, forwarded, rules=["R6_scatter_gather"]), _never)
    assert out["proposed"] and {10, 11, 12, 20, 21, 22} <= set(out["evidence_txn_ids"])


def test_round_trip_is_unknown_without_flow_tracer_output():
    out = tj.evaluate(_spec("round_trip"), _ev(cycles=None), _never)
    assert not out["proposed"] and out["checks"][0]["result"] == "unknown"
    out = tj.evaluate(_spec("round_trip"), _ev(cycles=[{"path": ["S", "B", "C"], "txn_ids": [7, 8, 9]}]), _never)
    assert out["proposed"] and out["evidence_txn_ids"] == [7, 8, 9]


def test_pass_through_ratio_bounds():
    inn = [_t(10, "A", SUBJECT, 1_000)]
    assert tj.evaluate(_spec("pass_through"), _ev(inn + [_t(11, SUBJECT, "B", 950, hours=2)]), _never)["proposed"]
    assert not tj.evaluate(_spec("pass_through"), _ev(inn + [_t(11, SUBJECT, "B", 300, hours=2)]), _never)["proposed"]


def test_llm_check_only_asked_when_code_checks_pass_and_cites_known_ids():
    asked: list[str] = []

    def ask(check, _ev):
        asked.append(check.id)
        return "met", [10, 999]  # 999 is not in the case

    quiet = _ev([_t(10, "A", SUBJECT, 1_000)])
    assert not tj.evaluate(_spec("money_mule"), quiet, ask)["proposed"] and asked == []
    mule = _ev([_t(10 + i, f"A{i}", SUBJECT, 1_000) for i in range(3)]
               + [_t(20 + i, SUBJECT, f"B{i}", 950, hours=3) for i in range(3)])
    out = tj.evaluate(_spec("money_mule"), mule, ask)
    assert asked == ["mule_pattern"] and out["proposed"]
    assert 999 not in out["evidence_txn_ids"] and 10 in out["evidence_txn_ids"]


def test_layering_band_fits_the_baseline_hubs():
    """Laundering hub case 14 moved out 1.99x what came in; the clean R7 hubs 0.16x, or 3.6x and more."""
    def hub(out_amount: float) -> tj.Evidence:
        inn = [_t(10 + i, f"A{i}", SUBJECT, 1_000) for i in range(4)]
        out = [_t(20 + i, SUBJECT, f"B{i}", out_amount / 4, hours=2) for i in range(4)]
        return _ev(inn + out, rules=["R7_gather_scatter"])

    assert tj.evaluate(_spec("layering"), hub(4_000 * 1.99), _never)["proposed"]
    for ratio in (0.16, 3.64, 13.2):
        assert not tj.evaluate(_spec("layering"), hub(4_000 * ratio), _never)["proposed"], ratio


def test_funnel_needs_many_senders_but_not_onward_movement():
    many_in = [_t(10 + i, f"A{i}", SUBJECT, 1_000) for i in range(10)]
    out = tj.evaluate(_spec("funnel"), _ev(many_in, rules=["R3_fan_in"]), _never)
    assert out["proposed"]  # a fan-in sink that keeps the money (laundering case 199) is still a funnel
    assert "moved_on" not in out["met_checks"]
    assert not tj.evaluate(_spec("funnel"), _ev(many_in[:3], rules=["R3_fan_in"]), _never)["proposed"]


def test_run_proposes_in_confidence_order_and_records_every_check(monkeypatch):
    ev = _ev([_t(10, "A", SUBJECT, 1_000), _t(11, SUBJECT, "B", 1_000, hours=2)],
             rules=["R4_pass_through"], cycles=[{"txn_ids": [10, 11]}])
    monkeypatch.setattr(tj, "load_evidence", lambda _db, _state: ev)
    j = tj.run(None, {}, ask_llm=_never)  # type: ignore[arg-type]
    assert j.event["names"] == [t["name"] for t in j.proposed]
    assert j.proposed[0]["confidence"] >= j.proposed[-1]["confidence"]
    assert {"pass_through", "round_trip"} <= set(j.event["names"])
    assert set(j.event["checks"]) == set(TYPOLOGY_NAMES)
    assert j.event["values"]["pass_through"]["same_amount_out"] == 1.0  # measured values are recorded too
    assert set(j.proposed[0]) == {"name", "confidence", "evidence_txn_ids", "met_checks"}
