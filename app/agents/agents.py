"""Agent nodes. Each takes (db, state) and returns a partial state update. Failures are recorded
in state["failures"] and the branch is marked failed; nothing is skipped silently (plan section 4)."""

import json
import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Case, Party, SarDraft, Transaction, TriageScore
from app.orchestration.prompts import (
    SAR_CRITIC_SCHEMA,
    SAR_CRITIC_SYSTEM,
    SAR_REVISE_SYSTEM,
    SAR_SCHEMA,
    SAR_SYSTEM,
    TYPOLOGY_NAMES,
)
from app.services import graph_store, llm, media, pii, policy, sanctions, typology_judge
from app.services.audit import write_event
from app.services.errors import describe_error
from app.services.pii import encrypt_map

WINDOW = timedelta(hours=48)
HEAVY_MAX_TOKENS = 2000
LIGHT_MAX_TOKENS = 1200  # gpt-oss counts its reasoning in the output


def _window(ts: datetime) -> dict[str, str]:
    return {"start": (ts - WINDOW).isoformat(), "end": (ts + WINDOW).isoformat()}


def _model_score(db: Session, state: dict[str, Any]) -> tuple[float, list[str]] | None:
    """XGBoost triage score for the alert's account on the alert day (plan.md section 24). None if no row."""
    settings = get_settings()
    day = datetime.fromisoformat(state["alert_ts"]).date()
    row = db.execute(
        select(TriageScore.score, TriageScore.reason_codes).where(
            TriageScore.account_id == state["account_id"],
            TriageScore.score_date == day,
            TriageScore.model_version == settings.triage_model_run,
        )
    ).first()
    if row is None:
        return None
    return float(row.score), list(row.reason_codes or [])


def triage(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    score = float(state["risk_score"])
    threshold = settings.triage_threshold
    detail: dict[str, Any] = {"rule_score": score}
    if settings.triage_model == "xgb":
        found = _model_score(db, state)
        if found is None:
            detail["model_missing"] = True  # rule score used instead; recorded in the audit event
        else:
            score, reasons = found
            threshold = settings.triage_score_threshold
            detail.update(model_score=score, model_version=settings.triage_model_run, reason_codes=reasons)
    if score < threshold:
        write_event(db, state["case_id"], "triage", "decision", {"score": score, "threshold": threshold, **detail})
        return {"status": "closed_low_risk"}
    write_event(db, state["case_id"], "triage", "opened",
                {"score": score, "rules": state["alert_rules"], **detail})
    return {"status": "open"}


def load_counterparties(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Counterparties of the alert account within the alert window (plan 16.3 party scope). At most FANOUT_MAX, the
    ones with the most transactions first (ties by account id), so the fan-out and the prompts stay bounded."""
    acct = state["account_id"]
    ts = datetime.fromisoformat(state["alert_ts"])
    w = _window(ts)
    rows = db.execute(
        select(Transaction.from_account, Transaction.to_account)
        .where(
            or_(Transaction.from_account == acct, Transaction.to_account == acct),
            Transaction.ts >= datetime.fromisoformat(w["start"]),
            Transaction.ts <= datetime.fromisoformat(w["end"]),
        )
        .limit(500)
    ).all()
    volume = Counter(a for f, t in rows for a in (f, t) if a != acct)
    ranked = sorted(volume, key=lambda a: (-volume[a], a))
    return {"counterparties": ranked[: get_settings().fanout_max]}


def flow_tracer(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    acct = state["account_id"]
    ts = datetime.fromisoformat(state["alert_ts"])
    w = _window(ts)
    try:
        paths = {
            "fan_out": graph_store.run_template("fan_out", acct=acct, min_targets=10, **w),
            "fan_in": graph_store.run_template("fan_in", acct=acct, min_sources=10, **w),
            "cycle": graph_store.run_template("cycle", acct=acct, **w),
        }
    except Exception as exc:  # noqa: BLE001
        write_event(db, state["case_id"], "flow_tracer", "error", {"error": describe_error(exc)})
        return {"failures": [f"flow_tracer: {type(exc).__name__}"]}
    write_event(db, state["case_id"], "flow_tracer", "done", {k: len(v) for k, v in paths.items()})
    return {"paths": paths}


def screen_one(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Screens one party (plan.md section 25, phase 1.3). One step per party runs in parallel through Send, so a failing
    party adds a failure without stopping the others. The summary event is written by join_branches."""
    acct = state["party_account"]
    party = db.execute(select(Party).where(Party.account_id == acct)).scalar_one_or_none()
    if party is None:
        return {"screened": [acct]}
    try:
        hits = sanctions.match_party(party.name, party.dob, party.country)
    except Exception as exc:  # noqa: BLE001
        write_event(db, state["case_id"], "screening", "error", {"error": describe_error(exc)})
        return {"failures": [f"screening: {type(exc).__name__}"], "screened": [acct]}
    return {"screening_hits": [{"party_token_account": acct, **h} for h in hits], "screened": [acct]}


def adverse_media(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """News search for business-name parties (phase 1.7). A no-op unless ADVERSE_MEDIA_ENABLED. Context for the
    investigator only: it never reaches the LLM or the risk score, and a failed search is not a case failure."""
    s = get_settings()
    if not s.adverse_media_enabled:
        return {"media_hits": []}
    accounts = [state["account_id"], *state.get("counterparties", [])]
    parties = db.execute(select(Party).where(Party.account_id.in_(accounts))).scalars().all()
    businesses = [p for p in parties if media.is_business_name(p.name)]
    hits: list[dict[str, Any]] = []
    errors = 0
    for p in businesses:
        try:
            hits += [{"party_token_account": p.account_id, **a} for a in media.search(p.name, s.adverse_media_max_results)]
        except Exception:  # noqa: BLE001  (the error text may carry the name; only the count is kept)
            errors += 1
    write_event(db, state["case_id"], "adverse_media", "done",
                {"searched": len(businesses), "hits": len(hits), "errors": errors})
    return {"media_hits": hits}


def join_branches(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Runs once after every parallel step: writes the screening summary for the audit trail."""
    write_event(db, state["case_id"], "screening", "done",
                {"hits": len(state.get("screening_hits") or []), "parties": len(set(state.get("screened") or []))})
    return {}


def _evidence_ids(state: dict[str, Any]) -> set[int]:
    ids = set(state.get("txn_ids", []))
    for rows in (state.get("paths") or {}).values():
        for r in rows:
            ids.update(r.get("txn_ids") or [])
    for t in state.get("typologies") or []:  # read from the database by the typology judge, so they exist
        ids.update(t.get("evidence_txn_ids") or [])
    return {int(i) for i in ids}


EVIDENCE_TXN_LIMIT = 15  # transactions shown to the LLM (largest first); keeps prompts small
MAX_CITATIONS = 10


def _txn_rows(db: Session, ids: list[int]) -> list[dict[str, Any]]:
    """Transactions the LLM may cite. Account ids are synthetic; names never reach this list."""
    if not ids:
        return []
    rows = db.execute(
        select(Transaction)
        .where(Transaction.id.in_(ids[:200]))
        .order_by(Transaction.amount_paid.desc())
        .limit(EVIDENCE_TXN_LIMIT)
    ).scalars()
    return [
        {"txn_id": t.id, "ts": t.ts.isoformat(), "from": t.from_account, "to": t.to_account,
         "amount": float(t.amount_paid), "currency": t.payment_currency, "format": t.payment_format}
        for t in rows
    ]


def typology(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Typology judge (plan.md section 25, phase 1.2): the checks in app/typologies/*.yaml are evaluated in code, and the
    light model answers only "llm" checks. A typology is proposed only when its required checks are met."""
    judgement = typology_judge.run(db, state)
    write_event(db, state["case_id"], "typology", "done", judgement.event)
    return {"typologies": judgement.proposed}


def _store_identities(db: Session, case_id: int, identities: dict[str, str], token_accounts: dict[str, str]) -> None:
    """Keeps the token -> name map encrypted on the case. Only the investigator's view decrypts it; the LLM never sees it.
    token_accounts (token -> synthetic account id, no names) lets the MCP screen_party tool resolve a token."""
    case = db.get(Case, case_id)
    if case is not None:
        case.state = {**(case.state or {}), "identity_map": encrypt_map(identities), "token_accounts": token_accounts}
        db.commit()


def policy_grounding(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Policy passages for the proposed typologies (phase 1.6), capped at POLICY_MAX_PASSAGES. No LLM."""
    names = [t["name"] for t in state.get("typologies") or []]
    passages = policy.passages_for(names, get_settings().policy_max_passages)
    write_event(db, state["case_id"], "policy", "done", {"passages": [p["id"] for p in passages]})
    return {"policy_passages": passages}


def _parties(db: Session, state: dict[str, Any]) -> tuple[dict[str, Party], dict[str, str]]:
    """The case's parties by account, and account -> token (PARTY_001 is the subject, then the counterparties)."""
    accounts = [state["account_id"], *state.get("counterparties", [])]
    parties = {p.account_id: p for p in db.execute(select(Party).where(Party.account_id.in_(accounts))).scalars()}
    return parties, {acct: f"PARTY_{i:03d}" for i, acct in enumerate(accounts, 1)}


TXN_COLUMNS = ["txn_id", "ts", "from", "to", "amount", "currency", "format"]


def _txn_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Transactions as one header plus rows, timestamps to the minute: the same facts in fewer tokens than one dict per
    row (plan.md section 25, phase 2 cost cuts)."""
    return {"columns": TXN_COLUMNS,
            "rows": [[r["txn_id"], r["ts"][:16], r["from"], r["to"], round(r["amount"], 2), r["currency"], r["format"]]
                     for r in rows]}


def _prompt(evidence: dict[str, Any]) -> str:
    """Compact JSON for a prompt: no spaces, so it costs fewer tokens than str() of a dict."""
    return json.dumps(evidence, separators=(",", ":"), default=str)


def _sar_evidence(db: Session, state: dict[str, Any], token_of: dict[str, str]) -> dict[str, Any]:
    """What the SAR writer, critic and reviser see. Tokens only, never names. The model may cite the shown transactions
    and the typologies' evidence IDs; the full ID list is not sent (citations are checked in _save_draft anyway)."""
    return {
        "subject_token": token_of.get(state["account_id"]),
        "alert_ts": state["alert_ts"],
        "rules": state.get("alert_rules", []),
        "typologies": [{k: t.get(k) for k in ("name", "confidence", "evidence_txn_ids", "met_checks")}
                       for t in state.get("typologies", [])],
        "screening_hits": [{"token": token_of.get(h["party_token_account"]), "dataset": h["dataset"],
                            "program_id": h.get("program_id"), "score": h["score"]}
                           for h in state.get("screening_hits", [])],
        "policy": [{"source": p["source"], "text": p["text"]} for p in state.get("policy_passages") or []],
        "transactions": _txn_table(_txn_rows(db, sorted(_evidence_ids(state)))),
        "max_citations": MAX_CITATIONS,
    }


def _save_draft(db: Session, state: dict[str, Any], out: dict[str, Any], names: list[str]) -> tuple[dict[str, Any], int, int]:
    """Keeps only cited IDs that are in the case, scrubs names, stores a new version. Returns (draft, version, dropped)."""
    allowed = _evidence_ids(state)
    raw = [i for i in out.get("cited_txn_ids", []) if isinstance(i, int)]
    valid = [i for i in raw if i in allowed]
    out["cited_txn_ids"] = valid[:MAX_CITATIONS]
    out["narrative"] = pii.scrub_text(out.get("narrative", ""), names)
    version = (db.execute(select(func.count()).select_from(SarDraft)
                          .where(SarDraft.case_id == state["case_id"])).scalar_one()) + 1
    db.add(SarDraft(case_id=state["case_id"], version=version, body_redacted=out))
    db.commit()
    return out, version, len(raw) - len(valid)


def needs_sar(state: dict[str, Any]) -> bool:
    """A SAR is drafted when the case has a typology or a screening hit, or when SAR_SKIP_WHEN_EMPTY is off. Skipping
    the rest saves the heavy-model call on cases with nothing to report (plan.md section 25, phase 2.5)."""
    return (not get_settings().sar_skip_when_empty or bool(state.get("typologies"))
            or bool(state.get("screening_hits")))


def sar_skipped(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    write_event(db, state["case_id"], "report_writer", "skipped", {"reason": "no typology and no screening hit"})
    return {"sar_review": {"ran": False, "findings": [], "skipped": True}}


def report_writer(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    s = get_settings()
    parties, token_of = _parties(db, state)
    _store_identities(db, state["case_id"], {token_of[acct]: p.name for acct, p in parties.items() if acct in token_of},
                      {token: acct for acct, token in token_of.items()})
    try:
        out = llm.complete_json(
            db,
            model=s.llm_model_heavy,
            system=SAR_SYSTEM,
            user=_prompt(_sar_evidence(db, state, token_of)),
            schema_name="sar_draft",
            schema=SAR_SCHEMA,
            max_completion_tokens=HEAVY_MAX_TOKENS,
        )
    except llm.LlmError as exc:
        write_event(db, state["case_id"], "report_writer", "error", {"error": describe_error(exc)})
        return {"failures": ["report_writer: llm failed"]}
    draft, version, dropped = _save_draft(db, state, out, [p.name for p in parties.values()])
    write_event(db, state["case_id"], "report_writer", "done",
                {"cited": len(draft["cited_txn_ids"]), "sar_version": version, "dropped_ids": dropped})
    return {"sar_draft": draft, "sar_dropped_ids": dropped}


SAR_MAX_WORDS = 250  # as SAR_SYSTEM asks
PARTY_TOKEN = re.compile(r"PARTY_\d{3}")


def _sar_code_findings(state: dict[str, Any], draft: dict[str, Any], token_of: dict[str, str]) -> list[dict[str, Any]]:
    """The critic's checks that need no LLM: cited IDs in the case, IDs the writer gave that were not, the word limit,
    typologies named but not proposed, and party tokens not on the case."""
    findings: list[dict[str, Any]] = []
    allowed = _evidence_ids(state)
    invalid = [i for i in draft.get("cited_txn_ids", []) if i not in allowed]
    if invalid:
        findings.append({"kind": "invalid_citation", "detail": f"{len(invalid)} cited ID(s) not in the case"})
    if state.get("sar_dropped_ids"):
        findings.append({"kind": "dropped_citation",
                         "detail": f"the writer cited {state['sar_dropped_ids']} ID(s) not in the case; removed"})
    narrative = str(draft.get("narrative") or "")
    words = len(narrative.split())
    if words > SAR_MAX_WORDS:
        findings.append({"kind": "too_long", "detail": f"{words} words; the limit is {SAR_MAX_WORDS}"})
    proposed = {t["name"] for t in state.get("typologies") or []}
    text = narrative.lower()
    named = [n for n in TYPOLOGY_NAMES if n not in proposed
             and any(form in text for form in {n, n.replace("_", " "), n.replace("_", "-")})]
    if named:
        findings.append({"kind": "typology_not_proposed", "detail": ", ".join(named)})
    unknown = sorted(set(PARTY_TOKEN.findall(narrative)) - set(token_of.values()))
    if unknown:
        findings.append({"kind": "unknown_party", "detail": ", ".join(unknown)})
    return findings


def sar_critic(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """Checks the SAR draft (phase 1.5). The checks in code run first (_sar_code_findings); the light model then lists
    narrative claims the evidence does not support. With SAR_CRITIC_GATED the model runs only when a code check failed,
    which saves its call on clean drafts. Off with SAR_CRITIC_ENABLED=false."""
    s = get_settings()
    draft = state.get("sar_draft")
    if not draft or not s.sar_critic_enabled:
        return {"sar_review": {"ran": False, "findings": []}}
    _parties_by_acct, token_of = _parties(db, state)
    findings = _sar_code_findings(state, draft, token_of)
    if s.sar_critic_gated and not findings:
        write_event(db, state["case_id"], "sar_critic", "done",
                    {"findings": 0, "unsupported": 0, "llm_error": False, "llm_skipped": True})
        return {"sar_review": {"ran": True, "findings": [], "llm_error": False, "revised": False, "llm_skipped": True}}
    user = _prompt({"narrative": draft.get("narrative", ""), "activity": draft.get("activity"),
                    "cited_transactions": _txn_table(_txn_rows(db, list(draft.get("cited_txn_ids", [])))),
                    "evidence": _sar_evidence(db, state, token_of)})
    llm_error = False
    try:
        out = llm.complete_json(db, model=s.llm_model_light, system=SAR_CRITIC_SYSTEM, user=user,
                                schema_name="sar_review", schema=SAR_CRITIC_SCHEMA,
                                max_completion_tokens=LIGHT_MAX_TOKENS)
        findings += [{"kind": "unsupported_claim", "claim": str(c.get("claim", ""))[:300],
                      "reason": str(c.get("reason", ""))[:300]} for c in out.get("unsupported_claims") or []]
    except llm.LlmError:
        llm_error = True
    review = {"ran": True, "findings": findings, "llm_error": llm_error, "revised": False}
    write_event(db, state["case_id"], "sar_critic", "done",
                {"findings": len(findings), "unsupported": sum(f["kind"] == "unsupported_claim" for f in findings),
                 "llm_error": llm_error, "llm_skipped": False})
    return {"sar_review": review}


def report_revise(db: Session, state: dict[str, Any]) -> dict[str, Any]:
    """One heavy-model revision when the critic found unsupported claims; otherwise it passes the draft through. It is a
    stage after the critic, not a loop back to the writer, so the graph stays acyclic."""
    review = state.get("sar_review") or {}
    claims = [f for f in review.get("findings", []) if f["kind"] == "unsupported_claim"]
    draft = state.get("sar_draft")
    if not claims or not draft:
        return {}
    parties, token_of = _parties(db, state)
    user = _prompt({"draft": {k: draft.get(k) for k in ("subject", "activity", "narrative", "cited_txn_ids")},
                    "findings": claims, "evidence": _sar_evidence(db, state, token_of)})
    try:
        out = llm.complete_json(db, model=get_settings().llm_model_heavy, system=SAR_REVISE_SYSTEM, user=user,
                                schema_name="sar_draft", schema=SAR_SCHEMA, max_completion_tokens=HEAVY_MAX_TOKENS)
    except llm.LlmError as exc:
        write_event(db, state["case_id"], "report_revise", "error", {"error": describe_error(exc)})
        return {"sar_review": {**review, "revise_failed": True}}
    revised, version, dropped = _save_draft(db, state, out, [p.name for p in parties.values()])
    write_event(db, state["case_id"], "report_revise", "done",
                {"sar_version": version, "claims": len(claims), "dropped_ids": dropped})
    return {"sar_draft": revised, "sar_review": {**review, "revised": True}}
