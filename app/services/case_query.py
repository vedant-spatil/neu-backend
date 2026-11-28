"""Compiles a validated QuerySpec to SQLAlchemy Core and runs it (plan.md section 22). Read-only."""

from datetime import datetime, time, timedelta
from typing import Any

from sqlalchemy import Select, cast, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from app.db.models import Alert, Case
from app.schemas.query import QuerySpec


def compile_spec(spec: QuerySpec) -> Select[Any]:
    q = (
        select(Case.id, Case.status, Case.risk_score, Case.account_id, Case.created_at, Alert.rules)
        .join(Alert, Alert.id == Case.alert_id)
    )
    if spec.status:
        q = q.where(Case.status.in_(spec.status))
    if spec.min_risk is not None:
        q = q.where(Case.risk_score >= spec.min_risk)
    if spec.max_risk is not None:
        q = q.where(Case.risk_score <= spec.max_risk)
    if spec.rule:
        q = q.where(cast(Alert.rules, JSONB).contains([spec.rule]))
    if spec.created_from:
        q = q.where(Case.created_at >= datetime.combine(spec.created_from, time.min))
    if spec.created_to:
        q = q.where(Case.created_at < datetime.combine(spec.created_to + timedelta(days=1), time.min))
    return q.order_by(Case.id.desc()).limit(spec.limit)


def query_cases(db: Session, spec: QuerySpec) -> list[dict[str, Any]]:
    return [
        {"case_id": r.id, "status": r.status, "risk_score": r.risk_score, "account_id": r.account_id,
         "created_at": r.created_at.isoformat() if r.created_at else None, "rules": list(r.rules or [])}
        for r in db.execute(compile_spec(spec))
    ]
