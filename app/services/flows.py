"""Money into and out of one account in a time window (plan.md section 25, Ask grounding). Read-only and bounded.

Reads Postgres, which holds every transaction; Neo4j holds only flagged accounts, so it can miss counterparties.
Totals are per currency, never summed across currencies. Transfers from the account to itself (Reinvestment) are
counted apart, since they are not counterparties.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, distinct, func, select
from sqlalchemy.orm import Session

from app.db.models import Transaction

MAX_ROWS_PER_SIDE = 20


def _side(db: Session, account_id: str, start: datetime, end: datetime, direction: str) -> dict[str, Any]:
    mine, other = ((Transaction.to_account, Transaction.from_account) if direction == "in"
                   else (Transaction.from_account, Transaction.to_account))
    where: list[ColumnElement[bool]] = [mine == account_id, other != account_id,
                                        Transaction.ts >= start, Transaction.ts <= end]
    count, parties = db.execute(select(func.count(), func.count(distinct(other))).where(*where)).one()
    totals = db.execute(
        select(Transaction.payment_currency, func.sum(Transaction.amount_paid))
        .where(*where).group_by(Transaction.payment_currency)
    ).all()
    rows = db.execute(
        select(Transaction.id, Transaction.ts, other, Transaction.amount_paid, Transaction.payment_currency,
               Transaction.payment_format)
        .where(*where).order_by(Transaction.amount_paid.desc(), Transaction.id).limit(MAX_ROWS_PER_SIDE)
    ).all()
    return {
        "transactions": int(count),
        "counterparties": int(parties),
        "totals": [{"currency": c, "amount": float(a)} for c, a in totals],
        "largest": [{"txn_id": r[0], "ts": r[1].isoformat(), "account": r[2], "amount": float(r[3]),
                     "currency": r[4], "format": r[5]} for r in rows],
    }


def counterparties(db: Session, account_id: str, start: datetime, end: datetime) -> dict[str, Any]:
    """Who sent money to the account ("in") and who received money from it ("out"), largest transactions first, at
    most MAX_ROWS_PER_SIDE per side. The counts cover the whole window, so a cut list says so."""
    self_transfers = db.execute(
        select(func.count()).where(Transaction.from_account == account_id, Transaction.to_account == account_id,
                                   Transaction.ts >= start, Transaction.ts <= end)
    ).scalar_one()
    return {
        "account_id": account_id, "start": start.isoformat(), "end": end.isoformat(),
        "in": _side(db, account_id, start, end, "in"),
        "out": _side(db, account_id, start, end, "out"),
        "self_transfers": int(self_transfers),
        "max_rows_per_side": MAX_ROWS_PER_SIDE,
    }
