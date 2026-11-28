"""Per-check results of the typology judge against the labels (plan.md section 25, phase 1.2).

  python -m app.evaluation.typology_checks                 # the baseline case set (EVAL_DIR/llm_baseline/cases.txt)
  python -m app.evaluation.typology_checks --all           # every case with a typology event
  python -m app.evaluation.typology_checks --recompute     # run the judge now on the case set: no LLM, no tokens

--recompute runs the current judge and YAML checks on each case's alert, with the Flow Tracer's cycle template from
Neo4j (read-only), and without the LLM (llm checks stay unknown). It writes nothing to the cases or the audit trail,
so thresholds can be tried without a case run or an LLM limit.

Reads each case's latest typology audit event (every check's met / not_met / unknown) and the alert's laundering label.
Prints, per typology and check, how often it was met on laundering cases and on the others, and for each laundering
case which checks failed. That shows which threshold blocks a true case or lets a false one through. Writes the same as
JSON to EVAL_DIR/llm_baseline/typology_checks.json. Only ids, check names and counts.
"""

import argparse
import json
from collections import defaultdict
from typing import Any

from app.config import get_settings


def check_rates(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """rows: {"case_id", "is_laundering", "checks": {typology: {check: result}}}. Per typology and check: met counts
    and rates on laundering cases and on the others."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for side in ("laundering", "other"):
        group = [r for r in rows if r["is_laundering"] == (side == "laundering")]
        for r in group:
            for typology, checks in r["checks"].items():
                for check, result in checks.items():
                    cell = out[typology].setdefault(check, {"laundering": [0, 0], "other": [0, 0]})
                    cell[side][1] += 1
                    cell[side][0] += result == "met"
    for checks in out.values():
        for cell in checks.values():
            for side in ("laundering", "other"):
                met, total = cell[side]
                cell[side] = {"met": met, "cases": total, "rate": round(met / total, 3) if total else None}
    return dict(out)


def value_spread(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per typology and check: the measured values on laundering cases, and min / median / max on the others. Needs
    judge events that record values (written since the values field was added)."""
    seen: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {"laundering": [], "other": []})
    for r in rows:
        side = "laundering" if r["is_laundering"] else "other"
        for typology, values in (r.get("values") or {}).items():
            for check, v in values.items():
                if isinstance(v, int | float):
                    seen[(typology, check)][side].append(float(v))
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (typology, check), sides in seen.items():
        other = sorted(sides["other"])
        out[typology][check] = {
            "laundering": sorted(sides["laundering"]),
            "other": None if not other else {"min": other[0], "median": other[len(other) // 2], "max": other[-1],
                                             "cases": len(other)},
        }
    return dict(out)


def blocking(rows: list[dict[str, Any]]) -> dict[int, dict[str, list[str]]]:
    """For each laundering case: per typology, the checks that were not met."""
    return {r["case_id"]: {t: [c for c, res in checks.items() if res != "met"] for t, checks in r["checks"].items()}
            for r in rows if r["is_laundering"]}


def load(case_ids: list[int] | None) -> list[dict[str, Any]]:
    from sqlalchemy import select

    from app.db.models import Alert, Case, CaseEvent
    from app.db.session import SessionLocal

    rows: list[dict[str, Any]] = []
    with SessionLocal() as db:
        q = select(CaseEvent.case_id, CaseEvent.payload_json).where(CaseEvent.node == "typology",
                                                                    CaseEvent.kind == "done").order_by(CaseEvent.id)
        if case_ids is not None:
            q = q.where(CaseEvent.case_id.in_(case_ids))
        latest: dict[int, dict[str, Any]] = {}
        for case_id, payload in db.execute(q):
            if (payload or {}).get("checks"):  # judge events only, not the old LLM typology events
                latest[case_id] = payload
        for case_id, payload in latest.items():
            case = db.get(Case, case_id)
            alert = db.get(Alert, case.alert_id) if case is not None else None
            rows.append({"case_id": case_id, "is_laundering": bool(alert and alert.is_laundering),
                         "names": payload.get("names", []), "checks": payload["checks"],
                         "values": payload.get("values", {})})
    return rows


def recompute(case_ids: list[int]) -> list[dict[str, Any]]:
    """The judge's results for each case, computed now from the database and Neo4j. No LLM and no writes."""
    from datetime import timedelta

    from app.db.models import Alert, Case
    from app.db.session import SessionLocal
    from app.services import graph_store, typology_judge

    rows: list[dict[str, Any]] = []
    with SessionLocal() as db:
        for case_id in case_ids:
            case = db.get(Case, case_id)
            alert = db.get(Alert, case.alert_id) if case is not None else None
            if alert is None:
                continue
            ts = alert.ts
            window = {"start": (ts - timedelta(hours=48)).isoformat(), "end": (ts + timedelta(hours=48)).isoformat()}
            try:
                paths: dict[str, Any] | None = {"cycle": graph_store.run_template("cycle", acct=alert.account_id,
                                                                                  **window)}
            except Exception:  # noqa: BLE001  (Neo4j down: cycle checks are unknown, as in a case run)
                paths = None
            state = {"account_id": alert.account_id, "alert_ts": ts.isoformat(),
                     "alert_rules": list(alert.rules or []),
                     "txn_ids": [int(i) for i in (alert.raw_json or {}).get("txn_ids", [])], "paths": paths}
            j = typology_judge.run(db, state, ask_llm=lambda _c, _ev: ("unknown", []))
            rows.append({"case_id": case_id, "is_laundering": bool(alert.is_laundering), "names": j.event["names"],
                         "checks": j.event["checks"], "values": j.event["values"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="every case with a typology event")
    parser.add_argument("--recompute", action="store_true", help="run the judge now on the case set, without the LLM")
    args = parser.parse_args()
    out_dir = get_settings().eval_dir / "llm_baseline"
    ids = None if args.all else [int(x) for x in (out_dir / "cases.txt").read_text().split()]
    if args.recompute and ids is None:
        raise SystemExit("--recompute works on the case set; drop --all")
    rows = recompute(ids) if args.recompute and ids is not None else load(ids)
    print("typology names: " + ", ".join(f"{r['case_id']}{'*' if r['is_laundering'] else ''}="
                                         f"{'/'.join(r['names']) or '-'}" for r in rows) + "   (* laundering)")
    rates, blocked, spread = check_rates(rows), blocking(rows), value_spread(rows)
    print(f"{len(rows)} cases with judge results ({sum(r['is_laundering'] for r in rows)} laundering)\n")
    print(f"{'typology / check':40} {'laundering met':>16} {'other met':>12}")
    for typology, checks in sorted(rates.items()):
        for check, cell in checks.items():
            lm, om = cell["laundering"], cell["other"]
            print(f"{typology + ' / ' + check:40} {lm['met']:>7}/{lm['cases']:<8} {om['met']:>5}/{om['cases']:<6}")
    if spread:
        print(f"\n{'measured values':40} {'laundering':>20} {'other min / median / max':>28}")
        for typology, checks in sorted(spread.items()):
            for check, cell in checks.items():
                lv = ", ".join(f"{v:g}" for v in cell["laundering"]) or "-"
                o = cell["other"]
                ov = f"{o['min']:g} / {o['median']:g} / {o['max']:g}" if o else "-"
                print(f"{typology + ' / ' + check:40} {lv:>20} {ov:>28}")
    print("\nchecks not met on laundering cases:")
    for case_id, per in blocked.items():
        print(f"  case {case_id}:")
        for typology, failed in per.items():
            print(f"    {typology:16} {', '.join(failed) or '(all met)'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "typology_checks.json").write_text(json.dumps({"rates": rates, "values": spread,
                                                              "laundering_blocked": blocked, "cases": rows}, indent=2))
    print(f"\nwrote {out_dir / 'typology_checks.json'}")


if __name__ == "__main__":
    main()
