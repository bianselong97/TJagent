"""Perception pipeline entry point: fuse evidence and write work_orders.json.

Usage (from the repository root):
    python -m perception.run                                # -> data/processed/fusion/work_orders.json
    python -m perception.run --out shared/work_orders.json  # publish for the other modules

Evidence figures rendered by python -m perception.evidence are attached to each
work order ("figure", relative to the work-order file) and copied, together with
an offline viewer (evidence/index.html), next to the output file.

facility_ranking.json, written next to the output file, ranks the orders of each facility
on the common severity scale (fusion/compare.py).

Publishing to shared/ is refused while any modality still uses placeholder
evidence (unless --allow-placeholder) or while evidence figures are missing
(unless --no-figures).
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from perception.evidence.viewer import render
from perception.fusion.compare import load_reference, rank_facilities
from perception.fusion.fuse import MODALITIES, fuse_all, load_orders, load_policy
from perception.paths import DATA_DIR, PROCESSED_DIR, REPO_ROOT, SHARED_DIR
from perception.schema.validate import check_rules, check_schema

FUSION_DIR = PROCESSED_DIR / "fusion"
EVIDENCE_DIR = FUSION_DIR / "evidence"  # written by python -m perception.evidence
ROBUSTNESS = FUSION_DIR / "robustness.csv"


def missing_figures(results) -> list[str]:
    return [f"{r.order_id}/{m}" for r in results for m in r.present()
            if not (EVIDENCE_DIR / r.order_id / f"{m}.png").is_file()]


def attach_figures(results, orders, target: Path) -> None:
    """Add figure paths to the exported orders and copy the figures into target/evidence."""
    for r, o in zip(results, orders):
        for m in r.present():
            src = EVIDENCE_DIR / r.order_id / f"{m}.png"
            rel = f"evidence/{r.order_id}/{m}.png"
            o["evidence"][m] = {**o["evidence"][m], "figure": rel}
            if target.resolve() != FUSION_DIR.resolve():
                dest = target / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                for f in (src, src.with_suffix(".wav")):
                    if f.is_file():
                        shutil.copyfile(f, dest.with_suffix(f.suffix))


def sample_refs() -> dict:
    refs = {}
    with open(DATA_DIR / "mapping.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs[row["order_id"], row["modality"]] = (f"{row['window_start']} / {row['window_end']}"
                                                      if row["modality"] == "vibration" else row["sample_ref"])
    return refs


def write_viewer(results, folder: Path) -> None:
    stress = []
    if ROBUSTNESS.exists():
        with open(ROBUSTNESS, encoding="utf-8") as f:
            stress = list(csv.DictReader(f))
    descriptions = {o["order_id"]: o["description"] for o in load_orders()}
    render(folder, results, descriptions, sample_refs(), load_policy(), stress)


def write_report(results, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (["order_id", "facility_id", "modalities"] + [f"score_{m}" for m in MODALITIES]
              + [f"source_{m}" for m in MODALITIES]
              + [f"degree_{m}" for m in MODALITIES]
              + ["conflict_k", "ignorance", "belief", "plausibility", "pignistic", "probability", "degree",
                 "severity", "severity_weighted_avg", "safety_net", "confidence", "need_review", "review_reasons"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {
                "order_id": r.order_id, "facility_id": r.facility_id, "modalities": "+".join(r.present()),
                "conflict_k": round(r.conflict, 4), "ignorance": round(r.ignorance, 4),
                "belief": round(r.belief, 4), "plausibility": round(r.plausibility, 4),
                "pignistic": round(r.pignistic, 4), "probability": round(r.probability, 4),
                "degree": "" if r.degree is None else round(r.degree, 4), "severity": r.severity,
                "severity_weighted_avg": round(r.weighted_avg, 2), "safety_net": r.safety_net,
                "confidence": r.confidence, "need_review": r.need_review,
                "review_reasons": "；".join(r.reasons),
            }
            for m in MODALITIES:
                ev = r.evidence.get(m)
                row[f"score_{m}"] = "" if ev is None else ev["score"]
                row[f"source_{m}"] = r.sources[m]
                d = r.degrees.get(m)
                row[f"degree_{m}"] = "" if d is None else round(d, 4)
            w.writerow(row)


def print_summary(results, kind) -> None:
    print("Evidence sources: " + ", ".join(f"{m}={kind[m]}" for m in MODALITIES))
    policy = load_policy()
    print(f"Policy ({policy.source}): r_abnormal " + ", ".join(f"{m}={policy.reliability_abnormal[m]}" for m in MODALITIES)
          + "; r_normal " + ", ".join(f"{m}={policy.reliability_normal[m]}" for m in MODALITIES))
    print(f"                  aligned={policy.aligned}, platt={policy.platt}, safety_net={policy.safety_net}")
    head = f"{'order':<6}{'fac':<5}{'vis':>6}{'aud':>6}{'vib':>6}{'K':>7}{'theta':>7}{'P':>6}{'D':>6}{'sev':>6}{'conf':>6}  review"
    print("\n" + head)
    for r in results:
        s = {m: ("  -" if r.evidence[m] is None else f"{r.evidence[m]['score']:.2f}") for m in MODALITIES}
        print(f"{r.order_id:<6}{r.facility_id:<5}{s['visual']:>6}{s['audio']:>6}{s['vibration']:>6}"
              f"{r.conflict:>7.3f}{r.ignorance:>7.3f}{r.probability:>6.2f}{'-' if r.degree is None else f'{r.degree:.2f}':>6}"
              f"{r.severity:>6.2f}{r.confidence:>6.2f}  {r.need_review}  {'；'.join(r.reasons)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=FUSION_DIR / "work_orders.json")
    parser.add_argument("--allow-placeholder", action="store_true")
    parser.add_argument("--no-figures", action="store_true", help="do not attach evidence figures")
    args = parser.parse_args()

    results, kind = fuse_all()
    print_summary(results, kind)

    out = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    placeholders = [m for m in MODALITIES if kind[m] == "placeholder"]
    to_shared = out.resolve().parent == SHARED_DIR.resolve()
    if to_shared and placeholders and not args.allow_placeholder:
        print(f"\nRefusing to publish to {out}: placeholder evidence still used for {placeholders}. "
              "Use --allow-placeholder to override.")
        return 2

    orders = [r.to_output() for r in results]
    figures = not args.no_figures
    if figures and (missing := missing_figures(results)):
        if to_shared:
            print(f"\nRefusing to publish to {out}: evidence figures missing for {missing}. "
                  "Run python -m perception.evidence first, or use --no-figures.")
            return 2
        print(f"\nEvidence figures not attached (missing {len(missing)}; run python -m perception.evidence).")
        figures = False
    if figures:
        attach_figures(results, orders, out.parent)
    errors = check_schema(orders) + check_rules(orders, out.parent)
    if errors:
        print("\nValidation failed:")
        for e in errors:
            print(f"  - {e}")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(orders, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(results, FUSION_DIR / "fusion_report.csv")
    ranking = rank_facilities(results, load_reference())
    (out.parent / "facility_ranking.json").write_text(
        json.dumps(ranking, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nMost severe order per facility")
    for f in ranking:
        top = f["ranking"][0]
        verdicts = [c["verdict"] for c in f["comparisons"] if c["more_severe"] == top["order_id"]]
        print(f"  {f['facility_id']}: {top['order_id']} severity={top['severity']:.2f}  {', '.join(verdicts)}")
    print(f"\nValidated and written: {out}")
    if figures:
        write_viewer(results, out.parent / "evidence")
        print(f"Evidence viewer: {out.parent / 'evidence' / 'index.html'}")
    print(f"Fusion report: {FUSION_DIR / 'fusion_report.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
