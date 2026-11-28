"""One llm_call telemetry line per complete_json call (plan.md section 25, phase 0). No network: _post is replaced."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.db.models import LlmCache
from app.services import llm
from app.services.telemetry import context, context_fields

HEAVY = "anthropic.claude-sonnet-test-v1:0"
LIGHT = "anthropic.claude-haiku-test-v1:0"
SCHEMA = {"type": "object", "properties": {"typologies": {"type": "array"}}}
ANSWER = {"typologies": []}


class FakeSession:
    def __init__(self) -> None:
        self.rows: dict[str, Any] = {}

    def get(self, _model: type, key: str) -> Any:
        return self.rows.get(key)

    def add(self, row: Any) -> None:
        self.rows[row.key] = row

    def commit(self) -> None:
        pass


def _settings(provider: str = "bedrock", **overrides: Any) -> SimpleNamespace:
    base = {"llm_provider": provider, "groq_api_key": "groq-test", "groq_json_mode": "tool",
            "bedrock_api_key": "bedrock-test",
            "bedrock_region": "ap-south-1", "llm_cache_read": True, "llm_model_heavy": HEAVY,
            "llm_model_light": LIGHT, "llm_price_heavy_in": 3.0, "llm_price_heavy_out": 15.0,
            "llm_price_light_in": 1.0, "llm_price_light_out": 5.0}
    base.update(overrides)
    return SimpleNamespace(**base)


def _bedrock_ok(stop: str = "tool_use") -> httpx.Response:
    return httpx.Response(200, json={
        "output": {"message": {"content": [{"toolUse": {"name": "typology_out", "input": ANSWER}}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 1000, "outputTokens": 200, "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0},
    })


def _groq_ok(finish: str = "tool_calls") -> httpx.Response:
    return httpx.Response(200, json={
        "choices": [{"finish_reason": finish, "message": {"tool_calls": [
            {"function": {"name": "typology_out", "arguments": json.dumps(ANSWER)}}]}}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50}},
    })


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)


def _use(monkeypatch, **overrides: Any) -> None:
    settings = _settings(**overrides)
    monkeypatch.setattr(llm, "get_settings", lambda: settings)


def _call(db: FakeSession, model: str = HEAVY, user: str = "usr") -> dict[str, Any]:
    return llm.complete_json(db, model=model, system="sys", user=user, schema_name="typology_out", schema=SCHEMA,
                             max_completion_tokens=500)


def _llm_lines(caplog) -> list[dict[str, Any]]:
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "neu.telemetry"]
    return [line for line in lines if line["event"] == "llm_call"]


def test_bedrock_usage_cost_and_context(monkeypatch, caplog):
    _use(monkeypatch)
    monkeypatch.setattr(llm, "_post", lambda _req: _bedrock_ok())
    with caplog.at_level(logging.INFO, logger="neu.telemetry"), \
            context(agent="report_writer", case_id=7, attempt=1):
        assert _call(FakeSession()) == ANSWER
    [line] = _llm_lines(caplog)
    assert line["agent"] == "report_writer" and line["case_id"] == 7 and line["attempt"] == 1
    assert line["provider"] == "bedrock" and line["model"] == HEAVY
    assert (line["input_tokens"], line["output_tokens"]) == (1000, 200)
    assert line["cost_usd"] == pytest.approx((1000 * 3.0 + 200 * 15.0) / 1_000_000)
    assert line["status"] == "ok" and line["llm_cache_hit"] is False
    assert line["retries"] == 0 and line["throttled"] == 0 and line["truncated"] is False


def test_groq_usage_and_truncation(monkeypatch, caplog):
    _use(monkeypatch, provider="groq")
    monkeypatch.setattr(llm, "_post", lambda _req: _groq_ok(finish="length"))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        _call(FakeSession(), model=LIGHT)
    [line] = _llm_lines(caplog)
    assert (line["input_tokens"], line["output_tokens"], line["cache_read_tokens"]) == (800, 100, 50)
    assert line["truncated"] is True
    assert line["cost_usd"] == pytest.approx((800 * 1.0 + 100 * 5.0) / 1_000_000)
    assert "agent" not in line  # no telemetry context outside a node


def test_cache_hit_has_zero_tokens_and_no_provider_call(monkeypatch, caplog):
    _use(monkeypatch)
    db = FakeSession()
    monkeypatch.setattr(llm, "_post", lambda _req: _bedrock_ok())
    _call(db)
    monkeypatch.setattr(llm, "_post", lambda _req: pytest.fail("cache hit must not call the provider"))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        assert _call(db) == ANSWER
    [line] = _llm_lines(caplog)
    assert line["llm_cache_hit"] is True
    assert line["input_tokens"] == 0 and line["output_tokens"] == 0 and line["cost_usd"] == 0.0


def test_cache_read_off_calls_provider_and_refreshes_row(monkeypatch, caplog):
    _use(monkeypatch, llm_cache_read=False)
    db = FakeSession()
    key = llm._cache_key("bedrock", HEAVY, "sys", "usr", SCHEMA)
    db.add(LlmCache(key=key, response={"typologies": ["old"]}))
    monkeypatch.setattr(llm, "_post", lambda _req: _bedrock_ok())
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        assert _call(db) == ANSWER
    [line] = _llm_lines(caplog)
    assert line["llm_cache_hit"] is False and line["input_tokens"] == 1000
    assert db.rows[key].response == ANSWER


def test_throttle_then_success_counts_retries(monkeypatch, caplog):
    _use(monkeypatch)
    answers = iter([httpx.Response(429, text="slow down"), _bedrock_ok()])
    monkeypatch.setattr(llm, "_post", lambda _req: next(answers))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        _call(FakeSession())
    [line] = _llm_lines(caplog)
    assert line["throttled"] == 1 and line["retries"] == 1 and line["status"] == "ok"


def test_long_retry_after_fails_at_once(monkeypatch, caplog):
    _use(monkeypatch, provider="groq")
    calls: list[int] = []
    body = "Rate limit reached for model on tokens per day (TPD): Limit 200000"

    def post(_req):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "431"}, text=body)

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: pytest.fail("must not wait for a daily limit"))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"), pytest.raises(llm.LlmError, match=r"\(TPD\).*431s"):
        _call(FakeSession(), model=LIGHT)
    assert len(calls) == 1
    [line] = _llm_lines(caplog)
    assert line["throttled"] == 1 and line["status"] == "error"


def test_error_kind_is_safe_to_show():
    assert llm.error_kind(llm.LlmError("groq m rate limited (TPD): retry after 431s")) == "rate_limited"
    assert llm.error_kind(llm.LlmError("groq m failed after 3 attempts: LlmError: HTTP 429 (TPM)")) == "rate_limited"
    assert llm.error_kind(llm.LlmError("groq m rejected: HTTP 400: bad schema")) == "rejected"
    assert llm.error_kind(llm.LlmError("groq m failed after 3 attempts: ReadTimeout")) == "failed"
    assert llm.error_kind(llm.LlmError(
        "groq m failed after 3 attempts: LlmError: no tool call for ask_step in response (got text only)")) == "bad_reply"


def test_missing_tool_call_is_retried_and_tokens_summed(monkeypatch, caplog):
    _use(monkeypatch, provider="groq")
    wrong = httpx.Response(200, json={
        "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"function": {"name": "graph_template", "arguments": "{}"}}]}}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 900}})
    answers = iter([wrong, _groq_ok()])
    monkeypatch.setattr(llm, "_post", lambda _req: next(answers))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        assert _call(FakeSession(), model=LIGHT) == ANSWER
    [line] = _llm_lines(caplog)
    assert line["status"] == "ok" and line["retries"] == 1 and line["no_tool_call"] == 1
    assert (line["input_tokens"], line["output_tokens"]) == (1600, 1000)
    assert line["cost_usd"] == pytest.approx((1600 * 1.0 + 1000 * 5.0) / 1_000_000)


def test_missing_tool_call_every_time_fails_with_names_only(monkeypatch):
    _use(monkeypatch, provider="groq")
    text = httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "PARTY_001 ..."}}]})
    monkeypatch.setattr(llm, "_post", lambda _req: text)
    with pytest.raises(llm.LlmError, match=r"got text only") as exc:
        _call(FakeSession(), model=LIGHT)
    assert "PARTY_001" not in str(exc.value) and llm.error_kind(exc.value) == "bad_reply"


def test_schema_mode_sends_response_format_and_reads_content(monkeypatch, caplog):
    from app.orchestration.prompts import ASK_SCHEMA

    _use(monkeypatch, provider="groq", groq_json_mode="schema")
    sent: list[dict[str, Any]] = []

    def post(req):
        sent.append(req.body)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(ANSWER)}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    monkeypatch.setattr(llm, "_post", post)
    with caplog.at_level(logging.INFO, logger="neu.telemetry"):
        assert _call(FakeSession(), model=LIGHT) == ANSWER
    fmt = sent[0]["response_format"]["json_schema"]
    assert "tools" not in sent[0] and fmt["name"] == "typology_out" and fmt["strict"] is False  # SCHEMA is open
    assert _llm_lines(caplog)[0]["json_mode"] == "schema"
    assert llm.strict_ok(ASK_SCHEMA) is False  # args are optional: Groq rejects tool calls that leave out required ones
    strict = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"],
              "additionalProperties": False}
    assert llm.strict_ok(strict) is True


def test_tool_use_failed_logs_the_cause_only(monkeypatch, caplog):
    _use(monkeypatch, provider="groq")
    body = {"error": {"code": "tool_use_failed", "message": "tool call validation failed: parameters for tool "
                      "ask_step did not match schema: missing properties: 'limit'", "failed_generation": "PARTY_001"}}
    monkeypatch.setattr(llm, "_post", lambda _req: httpx.Response(400, json=body))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"), pytest.raises(llm.LlmError) as exc:
        _call(FakeSession(), model=LIGHT)
    [line] = _llm_lines(caplog)
    assert line["last_error"] == "tool_use_failed:schema" and line["retries"] == 2
    assert "PARTY_001" not in json.dumps(line) and llm.error_kind(exc.value) == "bad_reply"


def test_text_json_without_a_tool_call_is_accepted():
    payload = {"choices": [{"message": {"content": json.dumps(ANSWER)}}]}
    assert llm._groq_parse(payload, "typology_out") == ANSWER
    wrong_tool = {"choices": [{"message": {"content": "{}", "tool_calls": [{"function": {"name": "x"}}]}}]}
    with pytest.raises(llm.LlmError, match=r"\['x'\]"):
        llm._groq_parse(wrong_tool, "typology_out")


def test_no_wait_after_the_last_attempt(monkeypatch):
    _use(monkeypatch)
    waits: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm, "_post", lambda _req: httpx.Response(429, headers={"retry-after": "5"}))
    with pytest.raises(llm.LlmError, match="after 3 attempts"):
        _call(FakeSession())
    assert waits == [6.0, 6.0]


def test_failure_records_class_only(monkeypatch, caplog):
    _use(monkeypatch)
    monkeypatch.setattr(llm, "_post", lambda _req: httpx.Response(503, text="down"))
    with caplog.at_level(logging.INFO, logger="neu.telemetry"), pytest.raises(llm.LlmError):
        _call(FakeSession(), user="PARTY_001 sent 9,500 to PARTY_002")
    [line] = _llm_lines(caplog)
    assert line["status"] == "error" and line["error_type"] == "LlmError" and line["retries"] == 2
    assert "PARTY_001" not in json.dumps(line) and "sys" not in line.values()


def test_node_sets_agent_case_and_attempt():
    from app.orchestration import graph

    def report_writer(_db, _state):
        return {"ctx": context_fields()}

    out = graph._node(report_writer)({"case_id": 5, "attempt": 2})
    assert out["ctx"] == {"agent": "report_writer", "case_id": 5, "attempt": 2}
    assert context_fields() == {}  # reset after the node
