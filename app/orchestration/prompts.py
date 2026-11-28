"""LLM prompts and strict JSON schemas (plan 16.6). Model calls go through services/llm.py."""

from typing import Any

TYPOLOGY_NAMES = [
    "structuring",
    "money_mule",
    "funnel",
    "layering",
    "round_trip",
    "pass_through",
    "scatter_gather",
]

# One "llm" check of a typology (app/services/typology_judge.py, plan.md section 25 phase 1.2). Typologies are chosen
# in code from app/typologies/*.yaml; the model only answers a check the code cannot evaluate.
CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "result": {"type": "string", "enum": ["met", "not_met", "unknown"]},
        "evidence_txn_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["result", "evidence_txn_ids"],
    "additionalProperties": False,
}

CHECK_SYSTEM = (
    "You answer one question about anti-money-laundering evidence. Use only the transactions given. "
    "Answer met only when the transactions show it, not_met when they show otherwise, and unknown when they "
    "are not enough to tell. Cite only txn_id values from the transactions. Return JSON only."
)

SAR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subject": {
            "type": "object",
            "properties": {"party_token": {"type": "string"}},
            "required": ["party_token"],
            "additionalProperties": False,
        },
        "activity": {
            "type": "object",
            "properties": {
                "start": {"type": "string"},
                "end": {"type": "string"},
                "total_amount": {"type": "number"},
                "category": {"type": "string"},
            },
            "required": ["start", "end", "total_amount", "category"],
            "additionalProperties": False,
        },
        "narrative": {"type": "string"},
        "cited_txn_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["subject", "activity", "narrative", "cited_txn_ids"],
    "additionalProperties": False,
}

SAR_SYSTEM = (
    "You draft a US Suspicious Activity Report narrative for a human investigator. "
    "Use only the facts supplied. Refer to parties only by their tokens (PARTY_NNN). "
    "Cite at most 10 transaction ids, chosen from the evidence transactions, and only those "
    "that support the narrative. State facts, not conclusions of guilt. "
    "Return JSON only."
)
