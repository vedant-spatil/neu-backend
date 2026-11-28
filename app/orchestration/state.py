import operator
from typing import Annotated, Any, TypedDict


class CaseState(TypedDict, total=False):
    case_id: int
    alert_id: int
    account_id: str
    alert_ts: str  # ISO 8601
    alert_rules: list[str]
    risk_score: float
    txn_ids: list[int]
    attempt: int  # run number of the case (0 first run, then one more per rerun); labels telemetry lines
    counterparties: list[str]
    status: str  # open | awaiting_review | approved | closed | failed | closed_low_risk
    paths: dict[str, Any]  # Flow Tracer output
    # Screening runs once per party in parallel (Send, plan.md section 25 phase 1.3), so both lists are reducers.
    party_account: str  # the one party a screen_one step screens (set by its Send payload only)
    screening_hits: Annotated[list[dict[str, Any]], operator.add]
    screened: Annotated[list[str], operator.add]
    media_hits: list[dict[str, Any]]  # adverse media headlines (phase 1.7); for the investigator, never the LLM
    typologies: list[dict[str, Any]]
    policy_passages: list[dict[str, Any]]  # grounding for the SAR writer (phase 1.6)
    sar_draft: dict[str, Any] | None
    sar_dropped_ids: int  # cited IDs the SAR writer gave that are not in the case (dropped)
    sar_review: dict[str, Any]  # the SAR critic's findings (phase 1.5)
    pseudonym_map: str  # Fernet token, never plain
    failures: Annotated[list[str], operator.add]  # parallel branches append
    decision: dict[str, Any] | None
