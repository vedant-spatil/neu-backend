"""Policy passages for the SAR writer (plan.md section 25, phase 1.6).

The passages are short summaries of public guidance (FinCEN, FATF) in app/policy/*.yaml, each tagged with the
typologies it supports. Retrieval is by typology name: no embedding store and no LLM, so the same typologies always
give the same passages. POLICY_MAX_PASSAGES caps how many reach the prompt.
"""

from functools import lru_cache
from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.orchestration.prompts import TYPOLOGY_NAMES

POLICY_DIR = Path(__file__).resolve().parents[1] / "policy"


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    typologies: list[str] = Field(min_length=1)
    source: str
    text: str = Field(max_length=600)

    @field_validator("typologies")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        unknown = sorted(set(v) - set(TYPOLOGY_NAMES))
        if unknown:
            raise ValueError(f"unknown typologies {unknown}")
        return v


@lru_cache
def library(directory: Path = POLICY_DIR) -> tuple[Passage, ...]:
    passages = [Passage.model_validate(p) for f in sorted(directory.glob("*.yaml"))
                for p in yaml.safe_load(f.read_text()) or []]
    ids = [p.id for p in passages]
    if len(ids) != len(set(ids)):
        raise ValueError("passage ids must be unique")
    return tuple(passages)


def passages_for(typologies: list[str], limit: int) -> list[dict[str, str]]:
    """Passages for the typologies, the most specific first (fewest tags), then file order. Empty without typologies."""
    if not typologies or limit <= 0:
        return []
    wanted = set(typologies)
    matches = [p for p in library() if wanted & set(p.typologies)]
    matches.sort(key=lambda p: len(p.typologies))
    return [{"id": p.id, "source": p.source, "text": p.text} for p in matches[:limit]]
