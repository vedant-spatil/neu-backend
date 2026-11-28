"""Typology judge (plan.md section 25, phase 1.2).

Each typology in app/typologies/*.yaml is a list of checks. A check reads one metric from the case evidence and
compares it with a threshold, in code, giving met, not_met or unknown (the evidence is missing, for example when the
Flow Tracer failed). A check with metric "llm" is a question for the light model; it is asked only when every
code-evaluated required check of that typology is met. A typology is proposed only when all its required checks are
met. Its evidence transaction IDs come from the checks that were met, so every cited ID exists in the case.

Evidence: the alert's rules and transactions, every USD transaction touching the subject within 48 hours either side
of the alert (at most MAX_TXNS), the USD payments sent on by the subject's receivers in that window, and the Flow
Tracer's cycles. USD only, like the rules. Account IDs are synthetic; no party name is read here.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Transaction
from app.ingest.alerts import WEIGHTS
from app.orchestration.prompts import CHECK_SCHEMA, CHECK_SYSTEM, TYPOLOGY_NAMES
from app.services import llm

LIBRARY_DIR = Path(__file__).resolve().parents[1] / "typologies"
WINDOW = timedelta(hours=48)  # same window as the agents
MAX_TXNS = 500
MAX_TARGETS = 50
MAX_SECOND_HOP = 2000
MAX_CITATIONS = 10
LLM_TXN_ROWS = 15
USD = "US Dollar"  # the currency name in the IBM data, as the rules use it
CHECK_MAX_TOKENS = 1200  # gpt-oss counts its reasoning in the output, so short answers still need room

Metric = Literal["rule_fired", "distinct_sources", "distinct_targets", "in_count", "out_count", "pass_through_ratio",
                 "near_threshold_cash", "cycle_count", "forwarders_to_one_sink", "llm"]
Result = Literal["met", "not_met", "unknown"]


class CheckSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    metric: Metric
    description: str = ""
    params: dict[str, float | str] = Field(default_factory=dict)
    op: Literal[">=", "<=", "==", "between"] | None = None
    value: float | list[float] | None = None
    question: str | None = None
    required: bool = True

    @model_validator(mode="after")
    def _shape(self) -> CheckSpec:
        if self.metric == "llm":
            if not self.question:
                raise ValueError(f"{self.id}: an llm check needs a question")
            return self
        if self.op is None or self.value is None:
            raise ValueError(f"{self.id}: needs op and value")
        if (self.op == "between") != isinstance(self.value, list):
            raise ValueError(f"{self.id}: 'between' takes [low, high]; other ops take one number")
        if isinstance(self.value, list) and (len(self.value) != 2 or self.value[0] > self.value[1]):
            raise ValueError(f"{self.id}: 'between' takes [low, high] with low <= high")
        if self.metric == "rule_fired" and self.params.get("rule") not in WEIGHTS:
            raise ValueError(f"{self.id}: params.rule must be one of {sorted(WEIGHTS)}")
        return self


class TypologySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    source: str
    checks: list[CheckSpec] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in TYPOLOGY_NAMES:
            raise ValueError(f"name must be one of {TYPOLOGY_NAMES}")
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> TypologySpec:
        ids = [c.id for c in self.checks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.name}: check ids must be unique")
        return self


@lru_cache
def library(directory: Path = LIBRARY_DIR) -> tuple[tuple[TypologySpec, ...], str]:
    """The typology specs and a version (hash of the files), so an audit event says which checks were used."""
    files = sorted(directory.glob("*.yaml"))
    raw = [f.read_bytes() for f in files]
    specs = tuple(TypologySpec.model_validate(yaml.safe_load(b)) for b in raw)
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        raise ValueError("two typology files have the same name")
    return specs, hashlib.sha256(b"".join(raw)).hexdigest()[:12]


@dataclass(frozen=True)
class Txn:
    id: int
    ts: datetime
    src: str
    dst: str
    amount: float
    fmt: str


@dataclass
class Evidence:
    subject: str
    rules: set[str]
    alert_txn_ids: list[int]
    txns: list[Txn]  # touching the subject in the window
    second_hop: list[Txn]  # sent by the subject's receivers in the window
    cycles: list[dict[str, Any]] | None  # None when the Flow Tracer has no result


def _txn(t: Transaction) -> Txn:
    return Txn(t.id, t.ts, t.from_account, t.to_account, float(t.amount_paid), t.payment_format)


def _usd() -> Any:
    """USD to USD only, like the rules (app/ingest/alerts.py _usd): amounts in other currencies cannot be added up, so
    sums and out/in ratios over mixed currencies would be meaningless."""
    return (Transaction.payment_currency == USD) & (Transaction.receiving_currency == USD)


def load_evidence(db: Session, state: dict[str, Any]) -> Evidence:
    acct = state["account_id"]
    ts = datetime.fromisoformat(state["alert_ts"])
    start, end = ts - WINDOW, ts + WINDOW
    txns = [_txn(t) for t in db.execute(
        select(Transaction)
        .where(or_(Transaction.from_account == acct, Transaction.to_account == acct),
               Transaction.ts >= start, Transaction.ts <= end, _usd())
        .order_by(Transaction.ts)
        .limit(MAX_TXNS)
    ).scalars()]
    targets = sorted({t.dst for t in txns if t.src == acct and t.dst != acct})[:MAX_TARGETS]
    second_hop = [_txn(t) for t in db.execute(
        select(Transaction)
        .where(Transaction.from_account.in_(targets), Transaction.ts >= start, Transaction.ts <= end, _usd())
        .order_by(Transaction.ts)
        .limit(MAX_SECOND_HOP)
    ).scalars()] if targets else []
    paths = state.get("paths")
    return Evidence(
        subject=acct,
        rules=set(state.get("alert_rules") or []),
        alert_txn_ids=[int(i) for i in state.get("txn_ids") or []],
        txns=txns,
        second_hop=second_hop,
        cycles=None if paths is None else list(paths.get("cycle") or []),
    )


# ---- Metrics: (value, supporting transaction IDs), or None when the evidence is missing ----------------------------

MetricOut = tuple[float, list[int]] | None


def _inbound(ev: Evidence) -> list[Txn]:
    return [t for t in ev.txns if t.dst == ev.subject and t.src != ev.subject]


def _outbound(ev: Evidence) -> list[Txn]:
    return [t for t in ev.txns if t.src == ev.subject and t.dst != ev.subject]


def _rule_fired(ev: Evidence, p: dict[str, Any]) -> MetricOut:
    return (1.0, ev.alert_txn_ids) if p["rule"] in ev.rules else (0.0, [])


def _distinct_sources(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    rows = _inbound(ev)
    return float(len({t.src for t in rows})), [t.id for t in rows]


def _distinct_targets(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    rows = _outbound(ev)
    return float(len({t.dst for t in rows})), [t.id for t in rows]


def _in_count(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    rows = _inbound(ev)
    return float(len(rows)), [t.id for t in rows]


def _out_count(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    rows = _outbound(ev)
    return float(len(rows)), [t.id for t in rows]


def _pass_through_ratio(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    inb, out = _inbound(ev), _outbound(ev)
    received = sum(t.amount for t in inb)
    if received <= 0:
        return None
    return sum(t.amount for t in out) / received, [t.id for t in inb + out]


def _near_threshold_cash(ev: Evidence, p: dict[str, Any]) -> MetricOut:
    low, high = float(p.get("low", 8000)), float(p.get("high", 10000))
    rows = [t for t in _outbound(ev) if t.fmt == "Cash" and low <= t.amount < high]
    return float(len(rows)), [t.id for t in rows]


def _cycle_count(ev: Evidence, _p: dict[str, Any]) -> MetricOut:
    if ev.cycles is None:
        return None
    return float(len(ev.cycles)), [int(i) for c in ev.cycles for i in c.get("txn_ids") or []]


def _forwarders_to_one_sink(ev: Evidence, p: dict[str, Any]) -> MetricOut:
    """Most intermediaries that each forwarded at least min_share of what the subject sent them to one sink."""
    share = float(p.get("min_share", 0.8))
    sent: dict[str, float] = defaultdict(float)
    first_leg: dict[str, list[int]] = defaultdict(list)
    for t in _outbound(ev):
        sent[t.dst] += t.amount
        first_leg[t.dst].append(t.id)
    forwarded: dict[tuple[str, str], float] = defaultdict(float)
    second_leg: dict[tuple[str, str], list[int]] = defaultdict(list)
    for t in ev.second_hop:
        if t.src in sent and t.dst not in (ev.subject, t.src):
            forwarded[(t.src, t.dst)] += t.amount
            second_leg[(t.src, t.dst)].append(t.id)
    by_sink: dict[str, list[str]] = defaultdict(list)
    for (b, c), amount in forwarded.items():
        if amount >= share * sent[b]:
            by_sink[c].append(b)
    if not by_sink:
        return 0.0, []
    sink, middles = max(by_sink.items(), key=lambda kv: (len(kv[1]), kv[0]))
    ids = [i for b in middles for i in first_leg[b] + second_leg[(b, sink)]]
    return float(len(middles)), ids


METRICS: dict[str, Callable[[Evidence, dict[str, Any]], MetricOut]] = {
    "rule_fired": _rule_fired,
    "distinct_sources": _distinct_sources,
    "distinct_targets": _distinct_targets,
    "in_count": _in_count,
    "out_count": _out_count,
    "pass_through_ratio": _pass_through_ratio,
    "near_threshold_cash": _near_threshold_cash,
    "cycle_count": _cycle_count,
    "forwarders_to_one_sink": _forwarders_to_one_sink,
}


def _compare(op: str, threshold: float | list[float], x: float) -> bool:
    if op == "between":
        assert isinstance(threshold, list)
        return threshold[0] <= x <= threshold[1]
    assert not isinstance(threshold, list)
    return {">=": x >= threshold, "<=": x <= threshold, "==": x == threshold}[op]


# Asks the light model one llm check: returns (result, cited IDs). Replaced in tests.
AskLlm = Callable[[CheckSpec, Evidence], tuple[Result, list[int]]]


def evaluate(spec: TypologySpec, ev: Evidence, ask_llm: AskLlm) -> dict[str, Any]:
    """One typology: every check's result, whether it is proposed, its confidence and its evidence IDs."""
    known = {t.id for t in ev.txns} | {t.id for t in ev.second_hop} | set(ev.alert_txn_ids) | {
        int(i) for c in ev.cycles or [] for i in c.get("txn_ids") or []}
    rows: list[dict[str, Any]] = []
    for c in spec.checks:
        if c.metric == "llm":
            continue
        out = METRICS[c.metric](ev, c.params)
        assert c.op is not None and c.value is not None
        if out is None:
            rows.append({"id": c.id, "result": "unknown", "value": None, "required": c.required, "txn_ids": []})
            continue
        value, ids = out
        result: Result = "met" if _compare(c.op, c.value, value) else "not_met"
        rows.append({"id": c.id, "result": result, "value": round(value, 4), "required": c.required, "txn_ids": ids})
    code_ok = all(r["result"] == "met" for r in rows if r["required"])
    for c in spec.checks:
        if c.metric != "llm":
            continue
        result, ids = ask_llm(c, ev) if code_ok else ("unknown", [])
        rows.append({"id": c.id, "result": result, "value": None, "required": c.required, "asked": code_ok,
                     "txn_ids": [i for i in ids if i in known]})
    proposed = all(r["result"] == "met" for r in rows if r["required"])
    cited = sorted({i for r in rows if r["result"] == "met" for i in r["txn_ids"] if i in known})[:MAX_CITATIONS]
    return {
        "name": spec.name,
        "proposed": proposed,
        "confidence": round(sum(r["result"] == "met" for r in rows) / len(rows), 2),
        "evidence_txn_ids": cited if proposed else [],
        "met_checks": [r["id"] for r in rows if r["result"] == "met"],
        "checks": [{k: v for k, v in r.items() if k != "txn_ids"} for r in rows],
    }


def _llm_rows(ev: Evidence) -> dict[str, Any]:
    """The largest transactions as one header plus rows. The subject's own ID is replaced by SUBJECT."""
    rows = sorted(ev.txns, key=lambda t: t.amount, reverse=True)[:LLM_TXN_ROWS]

    def who(a: str) -> str:
        return "SUBJECT" if a == ev.subject else a

    return {"columns": ["txn_id", "ts", "from", "to", "amount", "format"],
            "rows": [[t.id, t.ts.strftime("%Y-%m-%dT%H:%M"), who(t.src), who(t.dst), round(t.amount, 2), t.fmt]
                     for t in sorted(rows, key=lambda t: t.ts)]}


def llm_asker(db: Session, errors: list[str]) -> AskLlm:
    """The light-model asker. A failed call leaves the check unknown and is counted in errors."""

    def ask(check: CheckSpec, ev: Evidence) -> tuple[Result, list[int]]:
        user = json.dumps({"question": check.question, "transactions": _llm_rows(ev)}, separators=(",", ":"))
        try:
            out = llm.complete_json(db, model=get_settings().llm_model_light, system=CHECK_SYSTEM, user=user,
                                    schema_name="check", schema=CHECK_SCHEMA, max_completion_tokens=CHECK_MAX_TOKENS)
        except llm.LlmError as exc:
            errors.append(type(exc).__name__)
            return "unknown", []
        result = out.get("result")
        return (result if result in ("met", "not_met", "unknown") else "unknown"), [
            int(i) for i in out.get("evidence_txn_ids") or [] if isinstance(i, int)]

    return ask


@dataclass
class Judgement:
    proposed: list[dict[str, Any]]  # for state["typologies"], highest confidence first
    event: dict[str, Any]  # for the audit trail: every check's result, no amounts or names


def run(db: Session, state: dict[str, Any], ask_llm: AskLlm | None = None) -> Judgement:
    specs, version = library()
    ev = load_evidence(db, state)
    errors: list[str] = []
    ask = ask_llm or llm_asker(db, errors)
    results = [evaluate(s, ev, ask) for s in specs]
    proposed = sorted((r for r in results if r["proposed"]), key=lambda r: (-r["confidence"], r["name"]))
    return Judgement(
        proposed=[{k: r[k] for k in ("name", "confidence", "evidence_txn_ids", "met_checks")} for r in proposed],
        event={
            "count": len(proposed),
            "names": [r["name"] for r in proposed],
            "library_version": version,
            "llm_checks_asked": sum(1 for r in results for c in r["checks"] if c.get("asked")),
            "llm_errors": errors,
            "checks": {r["name"]: {c["id"]: c["result"] for c in r["checks"]} for r in results},
            # The measured value of each code check (a count or a ratio, never an amount list or a name), so
            # thresholds can be set from data (app/evaluation/typology_checks.py).
            "values": {r["name"]: {c["id"]: c["value"] for c in r["checks"] if c["value"] is not None}
                       for r in results},
        },
    )
