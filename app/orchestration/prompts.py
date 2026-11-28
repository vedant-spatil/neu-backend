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

SAR_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "unsupported_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["claim", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["unsupported_claims"],
    "additionalProperties": False,
}

SAR_CRITIC_SYSTEM = (
    "You check a draft Suspicious Activity Report narrative against its evidence. List each factual claim in the "
    "narrative that the evidence does not support: an amount, date, count, party or pattern that is not in the "
    "evidence or the cited transactions. Do not list style issues or conclusions that are worded as facts in the "
    "evidence. Return an empty list when every claim is supported. Return JSON only."
)

SAR_REVISE_SYSTEM = (
    "You revise a US Suspicious Activity Report narrative for a human investigator. Fix only the problems listed in "
    "findings: remove or correct each unsupported claim, using only the facts in the evidence. Keep everything else. "
    "Refer to parties only by their tokens (PARTY_NNN). Cite at most 10 transaction ids from the evidence "
    "transactions. Return JSON only."
)

ASK_TOOLS = ["counterparties", "graph_template", "screen_party", "score_account", "case_events"]


def _nullable(kind: str) -> dict[str, Any]:
    return {"type": [kind, "null"]}


# Named argument fields instead of an open object, none required: Groq checks a tool call against this schema and
# rejects it (400 tool_use_failed, "missing properties") when the model leaves out fields a tool does not use. So the
# schema is not strict-ready; schema mode sends it best effort.
ASK_ARGS: dict[str, Any] = {
    "type": "object",
    "properties": {"name": _nullable("string"), "account_id": _nullable("string"), "start": _nullable("string"),
                   "end": _nullable("string"), "party_token": _nullable("string"), "limit": _nullable("integer")},
    "required": [],
    "additionalProperties": False,
}

ASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["call_tool", "answer"]},
        "tool": {"type": "string", "enum": [*ASK_TOOLS, "none"]},
        "args": ASK_ARGS,
        "answer": {"type": "string"},
        "cited_txn_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["action", "tool", "args", "answer", "cited_txn_ids"],
    "additionalProperties": False,
}

ASK_SYSTEM = (
    "You help an anti-money-laundering investigator with questions about one case. Always reply by calling the "
    "ask_step function, and never any other function: the tools below are not functions, you request them through "
    "ask_step. Per step you may request one read-only tool, or answer. Times are ISO 8601 in plain ASCII, such as "
    "2022-09-01T00:00:00, and a window is at most 7 days. Tools: "
    "counterparties(account_id, start, end) lists who sent money to the account (in) and who received money from it "
    "(out), with counts, totals per currency and the largest transactions; use it for any question about who paid "
    "or received what, and do not answer such a question from the SAR. "
    "graph_template(name: fan_out | fan_in | cycle, account_id, start, end) finds those patterns (10 or more "
    "parties, or a cycle) for one account. screen_party(party_token) screens a case party such as PARTY_001 against "
    "sanctions and PEP lists. score_account(account_id) gives stored model scores. case_events(limit) gives the "
    "case's audit trail. To call a tool set action=call_tool, tool, and the args it uses, and leave answer empty. "
    "If a tool result is an error, fix the arguments as it says; do not repeat the same call. "
    "To answer set action=answer, tool=none, args={}, and answer in a few sentences. Use only facts from the "
    "case summary and successful tool results. When a list is cut, give the full count from the result. If the tools "
    "failed or the facts are not enough, say so plainly. Refer to parties only by their tokens or account ids. Cite "
    "transaction ids from the case summary or tool results only. Return JSON only."
)

SAR_SYSTEM = (
    "You draft a US Suspicious Activity Report narrative for a human investigator. "
    "Use only the facts supplied. Refer to parties only by their tokens (PARTY_NNN). "
    "Cite at most 10 transaction ids, chosen from the evidence transactions, and only those "
    "that support the narrative. State facts, not conclusions of guilt. Keep the narrative under 250 words. "
    "Return JSON only."
)
