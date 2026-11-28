"""Phase 1.3 to 1.7 agents (plan.md section 25): fan-out screening, Ask the case, SAR critic and revise, policy
grounding, adverse media. No database, LLM, yente or GDELT: those are replaced."""

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.agents import agents
from app.services import ask, llm, media, policy

STATE = {"case_id": 5, "attempt": 0, "account_id": "S", "alert_ts": "2022-09-01T12:00:00", "alert_rules": [],
         "txn_ids": [1, 2]}


class Rows:
    def __init__(self, rows: list[Any] | None = None, one: Any = None) -> None:
        self.rows, self.one = rows or [], one

    def all(self) -> list[Any]:
        return self.rows

    def scalars(self) -> "Rows":
        return self

    def __iter__(self):
        return iter(self.rows)

    def scalar_one_or_none(self) -> Any:
        return self.one


class FakeDb:
    def __init__(self, result: Rows | None = None) -> None:
        self.result = result or Rows()

    def execute(self, _q: Any) -> Rows:
        return self.result


@pytest.fixture
def events(monkeypatch) -> list[tuple]:
    rows: list[tuple] = []
    monkeypatch.setattr(agents, "write_event", lambda _db, *row: rows.append(row))
    return rows


def _settings(monkeypatch, **overrides: Any) -> None:
    from app.config import get_settings

    real = get_settings()
    fake = SimpleNamespace(**{**real.model_dump(), **overrides})
    monkeypatch.setattr(agents, "get_settings", lambda: fake)
    monkeypatch.setattr(ask, "get_settings", lambda: fake)


# ---- 1.3 fan-out --------------------------------------------------------------------------------------------------

def test_counterparties_ranked_by_volume_and_capped(monkeypatch):
    _settings(monkeypatch, fanout_max=3)
    rows = [("S", "A"), ("S", "B"), ("B", "S"), ("C", "S"), ("S", "B"), ("D", "S"), ("S", "C")]
    out = agents.load_counterparties(FakeDb(Rows(rows)), STATE)
    assert out["counterparties"] == ["B", "C", "A"]  # B 3, C 2, then A and D tie on 1: account id order


def test_screen_one_screens_one_party(monkeypatch, events):
    party = SimpleNamespace(name="Jane Doe", dob="1980-01-01", country="US")
    monkeypatch.setattr(agents.sanctions, "match_party", lambda *_a: [{"dataset": "sanctions", "score": 0.9}])
    out = agents.screen_one(FakeDb(Rows(one=party)), {**STATE, "party_account": "A"})
    assert out == {"screening_hits": [{"party_token_account": "A", "dataset": "sanctions", "score": 0.9}],
                   "screened": ["A"]}


def test_screen_one_failure_is_recorded_not_raised(monkeypatch, events):
    party = SimpleNamespace(name="Jane Doe", dob=None, country=None)

    def boom(*_a):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(agents.sanctions, "match_party", boom)
    out = agents.screen_one(FakeDb(Rows(one=party)), {**STATE, "party_account": "A"})
    assert out["failures"] == ["screening: ReadTimeout"] and out["screened"] == ["A"]
    assert events[0][:3] == (5, "screening", "error")


def test_join_writes_one_screening_summary(events):
    agents.join_branches(None, {**STATE, "screening_hits": [{}, {}], "screened": ["S", "A", "A"]})  # type: ignore[arg-type]
    assert events == [(5, "screening", "done", {"hits": 2, "parties": 2})]


# ---- 1.7 adverse media --------------------------------------------------------------------------------------------

def test_adverse_media_is_off_by_default(monkeypatch, events):
    _settings(monkeypatch, adverse_media_enabled=False)
    monkeypatch.setattr(media, "search", lambda *_a: pytest.fail("must not search"))
    assert agents.adverse_media(FakeDb(), STATE) == {"media_hits": []} and events == []


def test_adverse_media_searches_business_names_only(monkeypatch, events):
    _settings(monkeypatch, adverse_media_enabled=True)
    parties = [SimpleNamespace(account_id="S", name="Jane Doe"), SimpleNamespace(account_id="A", name="Acme Trading LLC")]
    searched: list[str] = []

    def fake_search(name, _n):
        searched.append(name)
        return [{"title": "Acme fined", "url": "https://news.example/a", "date": "20220901", "domain": "news.example"}]

    monkeypatch.setattr(media, "search", fake_search)
    out = agents.adverse_media(FakeDb(Rows(parties)), {**STATE, "counterparties": ["A"]})
    assert searched == ["Acme Trading LLC"]
    assert out["media_hits"][0]["party_token_account"] == "A"
    assert events[0][3] == {"searched": 1, "hits": 1, "errors": 0}


def test_media_search_refuses_personal_names_and_reads_gdelt(monkeypatch):
    with pytest.raises(ValueError):
        media.search("Jane Doe", 5)
    body = {"articles": [{"title": "T", "url": "https://x", "seendate": "20220901T000000Z", "domain": "x"}]}
    monkeypatch.setattr(media, "_get", lambda params: httpx.Response(200, json=body,
                                                                     request=httpx.Request("GET", media.GDELT_URL)))
    assert media.search("Acme Holdings", 5) == [{"title": "T", "url": "https://x", "date": "20220901T000000Z",
                                                 "domain": "x"}]


# ---- 1.6 policy ---------------------------------------------------------------------------------------------------

def test_policy_passages_specific_first_and_capped():
    out = policy.passages_for(["structuring"], 2)
    assert [p["id"] for p in out] == ["fincen-structuring", "fincen-sar-narrative"]
    assert policy.passages_for([], 3) == [] and len(policy.passages_for(["layering", "funnel"], 3)) == 3


def test_policy_node_records_passage_ids(monkeypatch, events):
    _settings(monkeypatch, policy_max_passages=1)
    out = agents.policy_grounding(None, {**STATE, "typologies": [{"name": "round_trip"}]})  # type: ignore[arg-type]
    assert [p["id"] for p in out["policy_passages"]] == ["fatf-round-trip"]
    assert events[0][:3] == (5, "policy", "done")


# ---- 1.5 SAR critic and revise ------------------------------------------------------------------------------------

DRAFT = {"subject": {"party_token": "PARTY_001"}, "activity": {}, "narrative": "PARTY_001 sent $9,000.",
         "cited_txn_ids": [1]}


@pytest.fixture
def sar_stubs(monkeypatch):
    monkeypatch.setattr(agents, "_parties", lambda _db, _s: ({}, {"S": "PARTY_001"}))
    monkeypatch.setattr(agents, "_txn_rows", lambda _db, _ids: [])
    saved: list[dict] = []

    def save(_db, _state, out, _names):
        saved.append(out)
        return out, 2, 0

    monkeypatch.setattr(agents, "_save_draft", save)
    return saved


def test_critic_off_or_without_draft(monkeypatch, events):
    _settings(monkeypatch, sar_critic_enabled=False)
    assert agents.sar_critic(None, {**STATE, "sar_draft": DRAFT})["sar_review"]["ran"] is False  # type: ignore[arg-type]
    _settings(monkeypatch, sar_critic_enabled=True)
    assert agents.sar_critic(None, STATE)["sar_review"]["ran"] is False  # type: ignore[arg-type]


def test_critic_lists_unsupported_claims_and_dropped_ids(monkeypatch, events, sar_stubs):
    _settings(monkeypatch, sar_critic_enabled=True)
    monkeypatch.setattr(agents.llm, "complete_json", lambda *_a, **_k: {
        "unsupported_claims": [{"claim": "sent $9,000", "reason": "amount not in evidence"}]})
    out = agents.sar_critic(None, {**STATE, "sar_draft": DRAFT, "sar_dropped_ids": 2})  # type: ignore[arg-type]
    kinds = [f["kind"] for f in out["sar_review"]["findings"]]
    assert kinds == ["dropped_citation", "unsupported_claim"]
    assert events[0][3] == {"findings": 2, "unsupported": 1, "llm_error": False, "llm_skipped": False}


def test_gated_critic_skips_the_llm_on_a_clean_draft(monkeypatch, events, sar_stubs):
    _settings(monkeypatch, sar_critic_enabled=True, sar_critic_gated=True)
    monkeypatch.setattr(agents.llm, "complete_json", lambda *_a, **_k: pytest.fail("clean draft: no LLM call"))
    out = agents.sar_critic(None, {**STATE, "sar_draft": DRAFT})  # type: ignore[arg-type]
    assert out["sar_review"]["llm_skipped"] is True and events[0][3]["llm_skipped"] is True


def test_gated_critic_runs_the_llm_when_a_code_check_fails(monkeypatch, events, sar_stubs):
    _settings(monkeypatch, sar_critic_enabled=True, sar_critic_gated=True)
    calls: list[int] = []
    monkeypatch.setattr(agents.llm, "complete_json", lambda *_a, **_k: calls.append(1) or {"unsupported_claims": []})
    draft = {**DRAFT, "narrative": "PARTY_001 and PARTY_007 show round-trip layering."}
    out = agents.sar_critic(None, {**STATE, "sar_draft": draft, "typologies": [{"name": "layering"}]})  # type: ignore[arg-type]
    kinds = {f["kind"]: f["detail"] for f in out["sar_review"]["findings"]}
    assert kinds == {"typology_not_proposed": "round_trip", "unknown_party": "PARTY_007"} and calls == [1]


def test_code_findings_word_limit():
    long = {**DRAFT, "narrative": "word " * 251}
    assert [f["kind"] for f in agents._sar_code_findings(STATE, long, {"S": "PARTY_001"})] == ["too_long"]


def test_critic_llm_failure_keeps_code_findings(monkeypatch, events, sar_stubs):
    _settings(monkeypatch, sar_critic_enabled=True)

    def fail(*_a, **_k):
        raise llm.LlmError("down")

    monkeypatch.setattr(agents.llm, "complete_json", fail)
    out = agents.sar_critic(None, {**STATE, "sar_draft": DRAFT})  # type: ignore[arg-type]
    assert out["sar_review"]["llm_error"] is True and out["sar_review"]["findings"] == []


def test_revise_passes_through_without_claims(monkeypatch, sar_stubs):
    monkeypatch.setattr(agents.llm, "complete_json", lambda *_a, **_k: pytest.fail("no revise needed"))
    review = {"ran": True, "findings": [{"kind": "dropped_citation", "detail": "x"}]}
    assert agents.report_revise(None, {**STATE, "sar_draft": DRAFT, "sar_review": review}) == {}  # type: ignore[arg-type]


def test_revise_runs_once_on_claims(monkeypatch, events, sar_stubs):
    calls: list[str] = []

    def heavy(*_a, **k):
        calls.append(k["system"])
        return {**DRAFT, "narrative": "PARTY_001 sent funds."}

    monkeypatch.setattr(agents.llm, "complete_json", heavy)
    review = {"ran": True, "findings": [{"kind": "unsupported_claim", "claim": "c", "reason": "r"}]}
    out = agents.report_revise(None, {**STATE, "sar_draft": DRAFT, "sar_review": review})  # type: ignore[arg-type]
    assert len(calls) == 1 and out["sar_review"]["revised"] is True
    assert out["sar_draft"]["narrative"] == "PARTY_001 sent funds." and sar_stubs
    assert events[0][:3] == (5, "report_revise", "done")


# ---- 1.4 Ask the case ---------------------------------------------------------------------------------------------

@pytest.fixture
def ask_case(monkeypatch):
    case = SimpleNamespace(id=5, account_id="S", status="awaiting_review", alert_id=1,
                           state={"token_accounts": {"PARTY_001": "S", "PARTY_002": "A"}})
    monkeypatch.setattr(ask, "case_summary", lambda _db, c: {
        "case_id": 5, "parties": c.state["token_accounts"], "alert": {"txn_ids": [1, 2]}})
    monkeypatch.setattr(ask.pii, "scrub_text", lambda text, names: text.replace("Jane Doe", "<PERSON>"))
    audit: list[tuple] = []
    monkeypatch.setattr(ask, "write_event", lambda _db, *row: audit.append(row))
    db = FakeDb(Rows([SimpleNamespace(name="Jane Doe")]))
    return case, db, audit


def test_ask_calls_a_tool_then_answers_with_known_ids(monkeypatch, ask_case):
    case, db, audit = ask_case
    _settings(monkeypatch, ask_max_tool_calls=3)
    monkeypatch.setattr(ask.tools, "graph_template", lambda *a: [{"source": "S", "txn_ids": [7, 8]}])
    steps = iter([
        {"action": "call_tool", "tool": "graph_template", "args": {"name": "fan_out", "account_id": "S",
                                                                   "start": "2022-09-01", "end": "2022-09-02"},
         "answer": "", "cited_txn_ids": []},
        {"action": "answer", "tool": "none", "args": {}, "answer": "PARTY_001 fanned out.", "cited_txn_ids": [7, 99]},
    ])
    prompts: list[str] = []

    def complete(_db, **k):
        prompts.append(k["user"])
        return next(steps)

    out = ask.ask(db, case, "Did Jane Doe fan out?", complete=complete)  # type: ignore[arg-type]
    assert out.answer == "PARTY_001 fanned out." and out.cited_txn_ids == [7]  # 99 is not in the case
    assert [(c["tool"], c["ok"]) for c in out.tool_calls] == [("graph_template", True)]
    assert "Jane Doe" not in prompts[0] and "<PERSON>" in prompts[0]
    assert audit[0][:3] == (5, "ask", "answered") and audit[0][3]["tool_calls"] == 1


def test_ask_refuses_accounts_outside_the_case(monkeypatch):
    monkeypatch.setattr(ask.tools, "graph_template", lambda *a: pytest.fail("must not run"))
    out = ask.call_tool(5, {"S", "A"}, "graph_template", {"name": "fan_out", "account_id": "Z", "start": "x", "end": "y"})
    assert "error" in out


def test_ask_flags_an_answer_when_every_tool_failed(monkeypatch, ask_case):
    case, db, _audit = ask_case
    _settings(monkeypatch, ask_max_tool_calls=3)
    steps = iter([
        {"action": "call_tool", "tool": "graph_template", "args": {"name": "nope", "account_id": "S"},
         "answer": "", "cited_txn_ids": []},
        {"action": "answer", "tool": "none", "args": {}, "answer": "PARTY_002 received funds.", "cited_txn_ids": []},
    ])
    out = ask.ask(db, case, "who received funds?", complete=lambda _db, **_k: next(steps))  # type: ignore[arg-type]
    assert out.tool_calls[0]["ok"] is False
    assert out.answer == f"{ask.NOT_CHECKED} PARTY_002 received funds."


def test_grounding_flags_flow_answers_without_tools_and_unknown_accounts():
    summary = {"parties": {"PARTY_001": "812F0D2B0"}, "sar": {"narrative": "812F03F30 sent funds"}}
    ok = [{"tool": "counterparties", "output": {"result": {"in": {"largest": [{"account": "812F042A0"}]}}}}]
    # A flow question answered from the summary only.
    assert ask.grounding("812F03F30 sent funds.", "who received funds?", summary, []) == ["not_checked"]
    # Not a flow question, no tools: fine.
    assert ask.grounding("Summary of PARTY_001.", "summarize the report", summary, []) == []
    # An account in neither the summary nor a tool result.
    assert ask.grounding("812F042A0 and 812F0AAAA sent funds.", "who sent funds?", summary, ok) == [
        "unknown_accounts:812F0AAAA"]


def test_ask_counterparties_tool_is_scoped_to_case_accounts(monkeypatch):
    seen: list[tuple] = []
    monkeypatch.setattr(ask.tools, "counterparties", lambda *a: seen.append(a) or {"in": {"largest": [{"txn_id": 7}]}})
    out = ask.call_tool(5, {"S"}, "counterparties", {"account_id": "S", "start": "s", "end": "e"})
    assert seen == [("S", "s", "e", 5)] and ask._txn_ids(out) == {7}
    assert "error" in ask.call_tool(5, {"S"}, "counterparties", {"account_id": "Z", "start": "s", "end": "e"})


def test_ask_stops_after_the_tool_budget(monkeypatch, ask_case):
    case, db, _audit = ask_case
    _settings(monkeypatch, ask_max_tool_calls=2)
    monkeypatch.setattr(ask.tools, "case_events", lambda *_a: [])
    calls = {"n": 0}

    def always_tools(_db, **_k):
        calls["n"] += 1
        return {"action": "call_tool", "tool": "case_events", "args": {"limit": 5}, "answer": "", "cited_txn_ids": []}

    out = ask.ask(db, case, "loop forever", complete=always_tools)  # type: ignore[arg-type]
    assert calls["n"] == 3 and len(out.tool_calls) == 2  # 2 tool calls, then one forced answer step
    assert out.answer.startswith("No answer")
