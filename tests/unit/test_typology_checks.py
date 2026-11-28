"""Per-check report of the typology judge (plan.md section 25, phase 1.2). No database."""

from app.evaluation.typology_checks import blocking, check_rates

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


def test_blocking_lists_unmet_checks_on_laundering_cases_only():
    assert blocking(ROWS) == {14: {"scatter_gather": ["forwarded_to_one_sink"]}}
