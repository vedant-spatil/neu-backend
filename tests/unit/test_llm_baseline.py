"""The LLM baseline script's case pick and summary (plan.md section 25, phase 0). No database."""

from app.evaluation.llm_baseline import case_row, pick_cases, summarize


def _line(agent: str, inp: int, out: int, cost: float, **extra) -> dict:
    return {"event": "llm_call", "agent": agent, "input_tokens": inp, "output_tokens": out, "cost_usd": cost,
            "status": "ok", **extra}


def test_pick_is_balanced_and_stable():
    candidates = [(i, i % 3 == 0) for i in range(30, 0, -1)]
    picked = pick_cases(candidates, 6)
    assert picked == pick_cases(list(reversed(candidates)), 6)
    assert len(picked) == 6
    assert sum(1 for cid in picked if cid % 3 == 0) == 3


def test_pick_fills_from_the_larger_side():
    candidates = [(1, True)] + [(i, False) for i in range(2, 20)]
    picked = pick_cases(candidates, 6)
    assert picked == [1, 2, 3, 4, 5, 6]


def test_case_row_and_summary():
    final = {"typologies": [{"name": "structuring"}], "sar_draft": {"narrative": "x"}}
    lines = [_line("typology", 1000, 100, 0.0015), _line("report_writer", 2000, 500, 0.0135, truncated=True)]
    a = case_row(1, 1, True, "awaiting_review", final, lines)
    assert a["tokens_by_agent"] == {"typology": 1100, "report_writer": 2500}
    assert a["llm_calls"] == 2 and a["truncated"] == 1 and a["typologies"] == ["structuring"] and a["sar_drafted"]
    b = case_row(2, 1, False, "awaiting_review", {"typologies": []},
                 [_line("typology", 0, 0, 0.0, llm_cache_hit=True)])
    s = summarize([a, b])
    assert s["cases"] == 2 and s["llm_calls"] == 3 and s["cache_hits"] == 1
    assert s["input_tokens"] == 3000 and s["output_tokens"] == 600
    assert s["avg_tokens_per_case"] == 1800.0 and s["p95_tokens_per_case"] == 3600
    assert s["cost_usd"] == 0.015 and s["sar_drafted"] == 1
    assert s["typology_rate_laundering"] == 1.0 and s["typology_rate_other"] == 0.0


def test_summary_of_nothing():
    s = summarize([])
    assert s["cases"] == 0 and s["avg_tokens_per_case"] == 0.0 and s["typology_rate_laundering"] is None
