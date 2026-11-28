"""Validated case query (plan.md section 22). A model or a tool fills this spec; app.services.case_query compiles it to
SQLAlchemy Core. No raw SQL comes from outside."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingest.alerts import WEIGHTS

CaseStatus = Literal["pending", "open", "awaiting_review", "approved", "closed", "failed", "superseded"]


class QuerySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: list[CaseStatus] | None = Field(default=None, max_length=7)
    min_risk: float | None = Field(default=None, ge=0.0, le=1.0)
    max_risk: float | None = Field(default=None, ge=0.0, le=1.0)
    rule: str | None = Field(default=None, description="An alert rule name, for example R3_fan_in")
    created_from: date | None = None
    created_to: date | None = None
    limit: int = Field(default=20, ge=1, le=100)

    @field_validator("rule")
    @classmethod
    def _known_rule(cls, v: str | None) -> str | None:
        if v is not None and v not in WEIGHTS:
            raise ValueError(f"rule must be one of {sorted(WEIGHTS)}")
        return v

    @model_validator(mode="after")
    def _ranges(self) -> "QuerySpec":
        if self.min_risk is not None and self.max_risk is not None and self.min_risk > self.max_risk:
            raise ValueError("min_risk is above max_risk")
        if self.created_from and self.created_to and self.created_from > self.created_to:
            raise ValueError("created_from is after created_to")
        return self
