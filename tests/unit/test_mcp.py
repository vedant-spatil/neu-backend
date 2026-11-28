"""MCP server and tools (plan.md section 25, phase 1.1). No database, Neo4j or yente: those are replaced."""

import asyncio
import json
import logging
from contextlib import contextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from app.mcp import server, tools
from app.schemas.query import QuerySpec
from app.services import case_query, graph_store

WINDOW = {"start": "2022-09-01T00:00:00", "end": "2022-09-03T00:00:00"}


class FakeDb:
    def __init__(self, case: Any = None, party: Any = None) -> None:
        self.case, self.party = case, party

    def get(self, _model: type, _id: int) -> Any:
        return self.case

    def execute(self, _q: Any) -> Any:
        return SimpleNamespace(scalar_one_or_none=lambda: self.party)


@pytest.fixture
def fake_db(monkeypatch):
    """Replaces the DB session and the audit write. Returns (set_db, audit_rows)."""
    audit: list[tuple] = []
    holder: dict[str, FakeDb] = {"db": FakeDb()}

    @contextmanager
    def session():
        yield holder["db"]

    monkeypatch.setattr(tools, "SessionLocal", session)
    monkeypatch.setattr(tools, "write_event", lambda _db, *row: audit.append(row))

    def set_db(db: FakeDb) -> None:
        holder["db"] = db

    return set_db, audit


def test_unknown_template_is_refused(monkeypatch):
    monkeypatch.setattr(graph_store, "run_template", lambda *_a, **_k: pytest.fail("must not reach Neo4j"))
    with pytest.raises(tools.Refused, match="unknown template"):
        tools.graph_template("MATCH (n) DETACH DELETE n", "acct1", **WINDOW)


def test_window_over_seven_days_is_refused():
    with pytest.raises(tools.Refused, match="7 days"):
        tools.graph_template("fan_out", "acct1", "2022-09-01T00:00:00", "2022-09-20T00:00:00")


def test_timestamps_are_read_leniently():
    # gpt-oss writes U+2011 hyphens and "date T time"; a zoned bound becomes naive UTC.
    assert tools._timestamp("2022‑09‑01 T00:00:00", "start") == datetime(2022, 9, 1)
    assert tools._timestamp("2022-09-01T05:30:00+05:30", "end") == datetime(2022, 9, 1)
    assert tools._timestamp("2022-09-01T00:00:00Z", "end") == datetime(2022, 9, 1)
    with pytest.raises(tools.Refused, match="ISO 8601"):
        tools._timestamp("yesterday", "start")


def test_refusal_names_the_check_in_telemetry(caplog):
    with caplog.at_level(logging.INFO, logger="neu.telemetry"), pytest.raises(tools.Refused):
        tools.graph_template("fan_out", "acct1", "soon", "later")
    [line] = [json.loads(r.getMessage()) for r in caplog.records if r.name == "neu.telemetry"]
    assert line["refused"] == "time" and line["error_type"] == "Refused" and "soon" not in json.dumps(line)


def test_template_gets_flow_tracer_thresholds_and_audit(monkeypatch, fake_db):
    set_db, audit = fake_db
    set_db(FakeDb(SimpleNamespace(state={})))
    seen: dict[str, Any] = {}

    def fake_run(name: str, **params: Any) -> list[dict[str, Any]]:
        seen.update(name=name, **params)
        return [{"source": "acct1", "txn_ids": [1, 2]}]

    monkeypatch.setattr(graph_store, "run_template", fake_run)
    rows = tools.graph_template("fan_out", "acct1", **WINDOW, case_id=9)
    assert rows == [{"source": "acct1", "txn_ids": [1, 2]}]
    assert seen["name"] == "fan_out" and seen["min_targets"] == 10 and seen["acct"] == "acct1"
    assert audit[0][:3] == (9, "mcp", "graph_template") and "args_sha256" in audit[0][3]


def test_screen_party_refuses_a_name(monkeypatch):
    monkeypatch.setattr(tools.sanctions, "match_party", lambda *_a: pytest.fail("must not screen"))
    with pytest.raises(tools.Refused, match="names are refused"):
        tools.screen_party(1, "Jane Doe")


def test_screen_party_resolves_token_and_returns_no_names(monkeypatch, fake_db):
    set_db, audit = fake_db
    case = SimpleNamespace(state={"token_accounts": {"PARTY_002": "acct2"}})
    party = SimpleNamespace(name="Jane Doe", dob="1980-01-01", country="US")
    set_db(FakeDb(case, party))
    seen: dict[str, Any] = {}

    def fake_match(name, dob, country):
        seen.update(name=name, dob=dob)
        return [{"dataset": "sanctions", "id": "Q1", "caption": "Jane Doe", "score": 0.91, "program_id": "OFAC"}]

    monkeypatch.setattr(tools.sanctions, "match_party", fake_match)
    out = tools.screen_party(4, "PARTY_002")
    assert seen == {"name": "Jane Doe", "dob": "1980-01-01"}  # resolved inside the server
    assert out["hits"] == [{"dataset": "sanctions", "id": "Q1", "score": 0.91, "program_id": "OFAC"}]
    assert "Jane Doe" not in str(out)
    assert audit[0][:3] == (4, "mcp", "screen_party")


def test_screen_party_token_not_on_case(fake_db):
    set_db, _audit = fake_db
    set_db(FakeDb(SimpleNamespace(state={})))
    with pytest.raises(tools.Refused, match="not on case"):
        tools.screen_party(4, "PARTY_001")


def test_query_spec_validation():
    with pytest.raises(ValidationError):
        QuerySpec(rule="DROP TABLE cases")
    with pytest.raises(ValidationError):
        QuerySpec(sql="select 1")  # extra fields are refused
    with pytest.raises(ValidationError):
        QuerySpec(min_risk=0.9, max_risk=0.1)
    with pytest.raises(ValidationError):
        QuerySpec(limit=1000)


def test_query_spec_compiles_to_bound_parameters():
    q = case_query.compile_spec(QuerySpec(status=["awaiting_review"], min_risk=0.6, rule="R3_fan_in", limit=5))
    sql = str(q.compile(dialect=postgresql.dialect()))
    assert "cases.status IN" in sql and "cases.risk_score >=" in sql and "@>" in sql and "LIMIT" in sql
    assert "R3_fan_in" not in sql  # values are bound, not pasted into the SQL


def test_run_template_uses_a_read_transaction(monkeypatch):
    seen: dict[str, Any] = {}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def execute_read(self, fn, query, params):
            seen.update(fn=fn, query=query, params=params)
            return []

    class Driver:
        def session(self, **kwargs):
            seen["mode"] = kwargs.get("default_access_mode")
            return Session()

    monkeypatch.setattr(graph_store, "_driver", Driver())
    assert graph_store.run_template("cycle", acct="a", **WINDOW) == []
    assert seen["mode"] == graph_store.READ_ACCESS and seen["query"] is graph_store.CYCLE
    with pytest.raises(KeyError):
        graph_store.run_template("not_a_template", acct="a")


def test_counterparties_checks_the_window_and_audits(monkeypatch, fake_db):
    set_db, audit = fake_db
    set_db(FakeDb(SimpleNamespace(state={})))
    with pytest.raises(tools.Refused, match="7 days"):
        tools.counterparties("acct1", "2022-09-01T00:00:00", "2022-09-20T00:00:00")
    seen: dict[str, Any] = {}

    def fake_flows(_db, acct, start, end):
        seen.update(acct=acct, start=start, end=end)
        return {"in": {}, "out": {}}

    monkeypatch.setattr(tools.flows, "counterparties", fake_flows)
    assert tools.counterparties("acct1", "2022‑09‑01T00:00:00", "2022-09-02T00:00:00Z", case_id=9) == \
        {"in": {}, "out": {}}
    assert seen == {"acct": "acct1", "start": datetime(2022, 9, 1), "end": datetime(2022, 9, 2)}
    assert audit[0][:3] == (9, "mcp", "counterparties")


def test_flows_query_is_bounded_and_per_currency(monkeypatch):
    from app.services import flows

    sql: list[str] = []

    class Result:
        def one(self):
            return (36, 36)

        def all(self):
            return []

        def scalar_one(self):
            return 2

    class Db:
        def execute(self, q):
            sql.append(str(q.compile(dialect=postgresql.dialect())))
            return Result()

    out = flows.counterparties(Db(), "A", datetime(2022, 9, 1), datetime(2022, 9, 2))  # type: ignore[arg-type]
    assert out["in"]["counterparties"] == 36 and out["self_transfers"] == 2
    assert all("UPDATE" not in s and "DELETE" not in s and "INSERT" not in s for s in sql)
    assert any("GROUP BY transactions.payment_currency" in s for s in sql)
    assert sum("LIMIT" in s for s in sql) == 2  # one capped row list per side


def test_server_lists_the_six_tools_and_maps_refusals():
    names = {t.name for t in asyncio.run(server.server.list_tools())}
    assert names == {"counterparties", "graph_template", "screen_party", "score_account", "query_cases", "case_events"}
    with pytest.raises(server.ToolError, match="unknown template"):
        asyncio.run(server.server.call_tool("graph_template", {"name": "x", "account_id": "a", **WINDOW}))


def test_bearer_key_guards_http():
    app = Starlette(routes=[Route("/mcp", lambda _r: PlainTextResponse("ok"))])
    client = TestClient(server.BearerKey(app, "k" * 32))
    assert client.get("/mcp").status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer " + "k" * 32}).status_code == 200


def test_http_needs_a_key():
    with pytest.raises(SystemExit, match="MCP_API_KEY"):
        server.http_app("", "127.0.0.1")
