"""Validate a work_orders.json file against the schema and the agreed rules.

Checks:
  1. JSON Schema (requires the jsonschema package; skipped with a warning if missing)
  2. Unique order_id
  3. Review rule: need_review == (confidence < REVIEW_CONFIDENCE or only one modality present)
  4. Optional: facility_id exists in shared/facilities.json, when that file exists

Usage (from the repository root):
    python -m perception.schema.validate [path/to/work_orders.json]
"""

import json
import sys
from pathlib import Path

from perception.paths import SCHEMA_DIR, SHARED_DIR

REVIEW_CONFIDENCE = 0.6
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


def check_rules(orders) -> list[str]:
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
        present = [k for k, v in o.get("evidence", {}).items() if v is not None]
        expected = o.get("confidence", 1) < REVIEW_CONFIDENCE or len(present) == 1
        if o.get("need_review") != expected:
            errors.append(f"{oid}: need_review should be {expected} "
                          f"(confidence={o.get('confidence')}, modalities={len(present)})")
        if known is not None and o.get("facility_id") not in known:
            errors.append(f"{oid}: facility_id {o.get('facility_id')} not in facilities.json")
    return errors


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SHARED_DIR / "work_orders.json"
    orders = json.loads(path.read_text(encoding="utf-8"))
    errors = check_schema(orders) + check_rules(orders)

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
