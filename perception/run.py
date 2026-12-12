"""Perception pipeline entry point: fuse evidence and write work_orders.json.

Usage (from the repository root):
    python -m perception.run                                # -> data/processed/fusion/work_orders.json
    python -m perception.run --out shared/work_orders.json  # publish for the other modules

Publishing to shared/ is refused while any modality still uses placeholder
evidence, unless --allow-placeholder is given.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from perception.fusion.fuse import MODALITIES, fuse_all, load_policy
from perception.paths import PROCESSED_DIR, REPO_ROOT, SHARED_DIR
from perception.schema.validate import check_rules, check_schema

FUSION_DIR = PROCESSED_DIR / "fusion"


def write_report(results, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (["order_id", "facility_id", "modalities"] + [f"score_{m}" for m in MODALITIES]
              + [f"source_{m}" for m in MODALITIES]
              + ["conflict_k", "ignorance", "belief", "plausibility", "pignistic", "severity_ds", "severity_weighted_avg",
                 "safety_net",
                 "confidence", "need_review"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {
                "order_id": r.order_id, "facility_id": r.facility_id, "modalities": "+".join(r.present()),
                "conflict_k": round(r.conflict, 4), "ignorance": round(r.ignorance, 4),
                "belief": round(r.belief, 4), "plausibility": round(r.plausibility, 4),
                "pignistic": round(r.pignistic, 4), "severity_ds": r.severity,
                "severity_weighted_avg": round(r.weighted_avg, 2), "safety_net": r.safety_net,
                "confidence": r.confidence, "need_review": r.need_review,
            }
            for m in MODALITIES:
                ev = r.evidence.get(m)
                row[f"score_{m}"] = "" if ev is None else ev["score"]
                row[f"source_{m}"] = r.sources[m]
            w.writerow(row)


def print_summary(results, kind) -> None:
    print("Evidence sources: " + ", ".join(f"{m}={kind[m]}" for m in MODALITIES))
    policy = load_policy()
    print(f"Policy ({policy.source}): r_abnormal " + ", ".join(f"{m}={policy.reliability_abnormal[m]}" for m in MODALITIES)
          + "; r_normal " + ", ".join(f"{m}={policy.reliability_normal[m]}" for m in MODALITIES))
    print(f"                  aligned={policy.aligned}, platt={policy.platt}, safety_net={policy.safety_net}")
    head = f"{'order':<6}{'fac':<5}{'vis':>6}{'aud':>6}{'vib':>6}{'K':>7}{'theta':>7}{'BetP':>6}{'sev':>6}{'conf':>6}  review"
    print("\n" + head)
    for r in results:
        s = {m: ("  -" if r.evidence[m] is None else f"{r.evidence[m]['score']:.2f}") for m in MODALITIES}
        print(f"{r.order_id:<6}{r.facility_id:<5}{s['visual']:>6}{s['audio']:>6}{s['vibration']:>6}"
              f"{r.conflict:>7.3f}{r.ignorance:>7.3f}{r.pignistic:>6.2f}{r.severity:>6.2f}{r.confidence:>6.2f}  {r.need_review}{' (safety net)' if r.safety_net else ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=FUSION_DIR / "work_orders.json")
    parser.add_argument("--allow-placeholder", action="store_true")
    args = parser.parse_args()

    results, kind = fuse_all()
    print_summary(results, kind)

    out = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    placeholders = [m for m in MODALITIES if kind[m] == "placeholder"]
    if out.resolve().parent == SHARED_DIR.resolve() and placeholders and not args.allow_placeholder:
        print(f"\nRefusing to publish to {out}: placeholder evidence still used for {placeholders}. "
              "Use --allow-placeholder to override.")
        return 2

    orders = [r.to_output() for r in results]
    errors = check_schema(orders) + check_rules(orders)
    if errors:
        print("\nValidation failed:")
        for e in errors:
            print(f"  - {e}")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(orders, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(results, FUSION_DIR / "fusion_report.csv")
    print(f"\nValidated and written: {out}")
    print(f"Fusion report: {FUSION_DIR / 'fusion_report.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
