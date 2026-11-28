"""Adverse media search for business-name parties (plan.md section 25, phase 1.7).

Uses the free GDELT DOC 2.0 API. Only names that look like a business (a legal suffix such as LLC or Ltd) are searched:
personal names never leave the backend. Results are dated headlines with URLs, for the investigator only; they never
reach the LLM and never change the risk score. Off unless ADVERSE_MEDIA_ENABLED=true.
"""

import re
from typing import Any

import httpx

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
TIMEOUT_SECONDS = 10.0
# Words that terms must also match, so a search finds crime news rather than any mention of the business.
RISK_TERMS = '(fraud OR "money laundering" OR sanctions OR bribery OR indicted)'
BUSINESS_SUFFIX = re.compile(
    r"\b(inc|llc|ltd|limited|corp|corporation|co|company|plc|gmbh|ag|sa|bv|nv|pte|pty|bank|holdings|group|trust)\.?$",
    re.IGNORECASE,
)


def is_business_name(name: str) -> bool:
    return bool(BUSINESS_SUFFIX.search(name.strip()))


def _get(params: dict[str, str]) -> httpx.Response:
    """The one HTTP call. Tests replace it."""
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        return client.get(GDELT_URL, params=params)


def search(name: str, max_results: int) -> list[dict[str, Any]]:
    """Recent articles that mention the business with a risk term. Raises ValueError for a name that is not a business."""
    if not is_business_name(name):
        raise ValueError("adverse media search takes business names only")
    params = {"query": f'"{name.strip()}" {RISK_TERMS}', "mode": "artlist", "format": "json",
              "maxrecords": str(max_results), "sort": "datedesc", "timespan": "1y"}
    resp = _get(params)
    resp.raise_for_status()
    articles = ((resp.json() or {}).get("articles") or []) if resp.content else []
    return [{"title": a.get("title", ""), "url": a.get("url", ""), "date": a.get("seendate", ""),
             "domain": a.get("domain", "")} for a in articles[:max_results]]
