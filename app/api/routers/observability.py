"""Admin-only summary of case-workflow telemetry (plan Part 1B). Reads CloudWatch Logs; see app.services.observability."""

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import db_session, require_role
from app.db.models import Decision
from app.services.observability import ObservabilityError, add_approved, summary

router = APIRouter(prefix="/api/observability", tags=["observability"])

_admin = require_role("admin")


@router.get("/summary")
def observability_summary(
    hours: int = Query(24, ge=1, le=168),
    _: Any = Depends(_admin),
    db: Session = Depends(db_session),
) -> dict[str, Any]:
    try:
        result = summary(hours)
    except ObservabilityError:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail="could not read the logs") from None
    # Cost per approved SAR needs the approvals in the same window, from the database (plan.md section 25, phase 2).
    since = datetime.now(UTC) - timedelta(hours=hours)
    approved = db.execute(
        select(func.count()).select_from(Decision).where(Decision.action == "approve", Decision.created_at >= since)
    ).scalar_one()
    return add_approved(result, int(approved))
