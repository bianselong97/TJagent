"""Validate a work_orders.json file against the schema and the agreed rules.

Checks:
  1. JSON Schema (requires the jsonschema package; skipped with a warning if missing)
  2. Unique order_id
  3. Review rule: need_review must be true when confidence < REVIEW_CONFIDENCE, when only one
     modality is present, or when the severity is below 0.5 although a visual or audio score
     is >= 0.5. Additional reviews are allowed: the fusion also reviews orders for reasons that
     are not visible from the output alone (defect types the detectors cannot confirm, a
     vibration change, an anomaly without measurable magnitude).
  4. Optional: facility_id exists in shared/facilities.json, when that file exists
  5. Every evidence "figure" path exists, relative to the folder of the work-order file

Usage (from the repository root):
    python -m perception.schema.validate [path/to/work_orders.json]
"""

import json
import sys
from pathlib import Path

from perception.paths import SCHEMA_DIR, SHARED_DIR

REVIEW_CONFIDENCE = 0.6
DECISION_SEVERITY = 0.5
CLAIM_SCORE = 0.5
SEVERITY_LEVELS = ((0.7, "high"), (0.4, "medium"), (0.0, "low"))


def severity_level(s: float) -> str:
    return next(name for threshold, name in SEVERITY_LEVELS if s >= threshold)


def check_schema(orders) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        print("WARNING: jsonschema not installed, schema check skipped")
        return []
    schema = json.loads((SCHEMA_DIR / "work_orders.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [f"schema: {'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            for e in validator.iter_errors(orders)]


def check_rules(orders, base: Path | None = None) -> list[str]:
    """base: folder of the work-order file, used to resolve evidence figure paths."""
    errors = []
    ids = [o.get("order_id") for o in orders]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"duplicate order_id {dup}")

    facilities_file = SHARED_DIR / "facilities.json"
    known = None
    if facilities_file.exists():
        known = {f["id"] for f in json.loads(facilities_file.read_text(encoding="utf-8"))}

    for o in orders:
        oid = o.get("order_id", "?")
        evidence = {k: v for k, v in o.get("evidence", {}).items() if v is not None}
        reasons = []
        if o.get("confidence", 1) < REVIEW_CONFIDENCE:
            reasons.append(f"confidence {o.get('confidence')} < {REVIEW_CONFIDENCE}")
        if len(evidence) == 1:
            reasons.append("single modality")
        claims = [m for m in ("visual", "audio") if m in evidence and evidence[m]["score"] >= CLAIM_SCORE]
        if claims and o.get("severity", 1) < DECISION_SEVERITY:
            reasons.append(f"{'+'.join(claims)} reports abnormal but severity {o.get('severity')} < {DECISION_SEVERITY}")
        if reasons and o.get("need_review") is not True:
            errors.append(f"{oid}: need_review must be true ({'; '.join(reasons)})")
        for m, item in evidence.items():
            figure = item.get("figure")
            if figure and base is not None and not (base / figure).is_file():
                errors.append(f"{oid}: {m} figure {figure} not found")
        if known is not None and o.get("facility_id") not in known:
            errors.append(f"{oid}: facility_id {o.get('facility_id')} not in facilities.json")
    return errors


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SHARED_DIR / "work_orders.json"
    orders = json.loads(path.read_text(encoding="utf-8"))
    errors = check_schema(orders) + check_rules(orders, path.parent)

    for o in orders:
        present = "+".join(k for k, v in o["evidence"].items() if v is not None)
        print(f"{o['order_id']} {o['facility_id']:<4} {severity_level(o['severity']):<6} "
              f"conf={o['confidence']:.2f} review={str(o['need_review']):<5} [{present}]")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"\nOK: {len(orders)} work orders valid ({path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
