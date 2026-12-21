"""Compare the severity of different defects in the same facility.

Evidence about one object (an order) is fused with Dempster's rule in fuse.py. A
lining crack and a noisy fan are different objects: one cannot confirm or refute
the other, so they are not combined. They are put on a common severity scale and
ranked instead:

    severity            = P x D    D = magnitude / full-scale anchor (DEGREE_ANCHORS)
    severity_percentile = P x Q    Q = share of detected abnormal test samples of the
                                   same modality with a smaller magnitude

The first is the published severity and decides the order. The second does not
depend on the assumed anchors and only checks whether that order is robust. A pair
is "clear" when both scales agree, the severities differ by at least MIN_GAP and
both orders have sufficient confidence; otherwise it is "tentative", with reasons.
"ratio" is the factor by which the weaker defect would have to be weighted (e.g.
for its consequences) before the order reverses.

There are no labels that say which of two unlike defects is worse, so this is a
transparent rule with a robustness check, not a validated accuracy.

Usage (from the repository root):
    python -m perception.fusion.compare    # percentile reference, consistency test and tunnel cases

Outputs in data/processed/fusion/:
    degree_reference.json    magnitude quantiles per modality, used by python -m perception.run
    comparison_test.json     consistency of the ranking on pairs of real test samples
    comparison_cases.json    3 x 3 tunnel cases (crack size x fan deviation), with figures in comparison/
"""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from perception.fusion.fuse import (CLAIM_SCORE, DEGREE_ANCHORS, MODALITIES, REVIEW_CONFIDENCE,
                                    FusionPolicy, assess, load_policy, source_of)
from perception.paths import PROCESSED_DIR, SEED

FUSION_DIR = PROCESSED_DIR / "fusion"
REFERENCE_PATH = FUSION_DIR / "degree_reference.json"
MIN_GAP = 0.10
LOW_SEVERITY = 0.40


def load_reference() -> dict | None:
    if not REFERENCE_PATH.exists():
        return None
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))["quantiles"]


def magnitude_percentile(modality: str, item: dict, reference: dict) -> float:
    """Share of detected abnormal samples with a smaller magnitude, in [0, 1]."""
    source = source_of(modality, item)
    if source not in DEGREE_ANCHORS:
        return 0.0
    value = item.get(DEGREE_ANCHORS[source][0])
    if value is None or value <= 0 or (source == "visual" and item["score"] < CLAIM_SCORE):
        return 0.0
    q = np.asarray(reference[source])
    return float(np.interp(value, q, np.linspace(0, 1, len(q))))


def summarise(order_id: str, items: dict, probability: float, degrees: dict, severity: float,
              confidence: float, reference: dict | None) -> dict:
    known = {m: d for m, d in degrees.items() if d is not None}
    result = {"order_id": order_id, "probability": round(probability, 2),
              "degree": round(max(known.values()), 2) if known else None,
              "severity": round(severity, 2), "confidence": round(confidence, 2),
              "main_source": max(known, key=known.get) if known and max(known.values()) > 0 else None,
              "severity_percentile": None}
    if reference is not None:
        q = max(magnitude_percentile(m, it, reference) for m, it in items.items())
        result["severity_percentile"] = round(probability * q, 2)
    return result


def compare(a: dict, b: dict) -> dict:
    """Which of two summarised orders is more severe, and how firm the answer is."""
    if b["severity"] > a["severity"]:
        a, b = b, a
    reasons = []
    if a["severity"] - b["severity"] < MIN_GAP:
        reasons.append("严重度接近")
    if a["severity_percentile"] is None or b["severity_percentile"] is None:
        reasons.append("缺少同类分位数，无法核对")
    elif a["severity_percentile"] <= b["severity_percentile"]:
        reasons.append("按同类分位数比较，结论相反")
    if low := [x["order_id"] for x in (a, b) if x["confidence"] < REVIEW_CONFIDENCE]:
        reasons.append(f"{'、'.join(low)} 置信度低于 {REVIEW_CONFIDENCE:.2f}")
    if a["severity"] < LOW_SEVERITY:
        verdict = "both_low"
    else:
        verdict = "tentative" if reasons else "clear"
    return {"more_severe": a["order_id"], "less_severe": b["order_id"], "verdict": verdict,
            "gap": round(a["severity"] - b["severity"], 2),
            "ratio": round(a["severity"] / b["severity"], 2) if b["severity"] > 0 else None,
            "reasons": reasons}


def rank_facilities(results, reference: dict | None) -> list[dict]:
    """results: list of fuse.OrderFusion. One entry per facility, orders by severity."""
    facilities: dict[str, list] = {}
    for r in results:
        facilities.setdefault(r.facility_id, []).append(r)
    out = []
    for fid, orders in facilities.items():
        rows = []
        for r in orders:
            items = {m: r.item(m) for m in r.present()}
            rows.append(summarise(r.order_id, items, r.probability, r.degrees, r.severity, r.confidence, reference))
        rows.sort(key=lambda x: (-x["severity"], -(x["severity_percentile"] or 0), x["order_id"]))
        out.append({
            "facility_id": fid,
            "sources": {m: [r.order_id for r in orders if m in r.present()] for m in MODALITIES},
            "single_source_orders": [r.order_id for r in orders if len(r.present()) == 1],
            "ranking": rows,
            "comparisons": [compare(a, b) for a, b in combinations(rows, 2)],
        })
    return out


# ----------------------------------------------------------------- reference, test and cases
def magnitude_tables() -> dict[str, pd.DataFrame]:
    """Magnitudes of the detected abnormal test samples, or days for the bridge vibration."""
    from perception.vibration.score import MAX_FROST_SHARE, hourly_change, load_hourly, score_from_change
    from perception.visual.dark import dark_fraction

    v = pd.read_csv(PROCESSED_DIR / "visual" / "test_predictions.csv")
    v = v[(v.label == 1) & (v.prob >= CLAIM_SCORE)].rename(columns={"prob": "score"}).reset_index(drop=True)
    v["dark_fraction"] = [dark_fraction(p) for p in v.path]
    a = pd.read_csv(PROCESSED_DIR / "audio" / "test_scores.csv", dtype={"machine_id": str})
    a = a[(a.label == "anomaly") & (a.score >= CLAIM_SCORE)].reset_index(drop=True)
    hourly, modes = load_hourly()
    daily = hourly_change(hourly, modes).resample("1D").median()
    frost = hourly["frost"].resample("1D").mean()
    daily = daily[(frost.reindex(daily.index) <= MAX_FROST_SHARE) & (daily > 0)]
    b = pd.DataFrame({"change_pct": daily, "score": daily.map(score_from_change)})
    f = pd.read_csv(PROCESSED_DIR / "vibration" / "bearing_scores.csv")
    f = f[(f.label == 1) & (f.score >= CLAIM_SCORE)].reset_index(drop=True)
    return {"visual": v, "audio": a, "vibration": b, "bearing": f}


def write_reference(tables) -> dict:
    grid = np.linspace(0, 1, 101)
    quantiles = {m: [round(float(x), 6) for x in np.quantile(t[DEGREE_ANCHORS[m][0]], grid)] for m, t in tables.items()}
    REFERENCE_PATH.write_text(json.dumps({
        "description": "Magnitude quantiles (0-100 %) of detected abnormal test samples",
        "n": {m: len(t) for m, t in tables.items()}, "quantiles": quantiles}, indent=1), encoding="utf-8")
    return quantiles


def single(modality: str, name: str, row, policy: FusionPolicy, reference: dict) -> dict:
    key = DEGREE_ANCHORS[modality][0]
    items = {modality: {"score": float(row["score"]), key: float(row[key])}}
    r = assess(items, policy)
    return summarise(name, items, r["probability"], r["degrees"], r["severity"], r["confidence"], reference)


def consistency_test(tables, policy, reference, n: int = 2000) -> list[dict]:
    """Share of crack / fan pairs whose order follows the measured magnitudes.

    The expected order is set by the magnitude groups themselves. The test shows what
    the anomaly probability alone cannot separate; it is not an accuracy against
    inspected damage grades.
    """
    rng = np.random.default_rng(SEED)
    wall = tables["visual"][tables["visual"].surface == "wall"]
    crack = [single("visual", "crack", r, policy, reference) for _, r in wall.iterrows()]
    fan = [single("audio", "fan", r, policy, reference) for _, r in tables["audio"].iterrows()]
    out = []
    for name, winner, c_ok, f_ok in (
            ("tiny_crack_strong_fan", "fan", lambda d: d <= 0.2, lambda d: d >= 0.9),
            ("large_crack_slight_fan", "crack", lambda d: d >= 0.8, lambda d: d <= 0.65)):
        cs, fs = [c for c in crack if c_ok(c["degree"])], [f for f in fan if f_ok(f["degree"])]
        hits = {"probability": 0, "probability_tied": 0, "severity": 0, "clear": 0}
        for i, j in zip(rng.integers(len(cs), size=n), rng.integers(len(fs), size=n)):
            c, f = cs[i], fs[j]
            hit, other = (f, c) if winner == "fan" else (c, f)
            hits["probability"] += hit["probability"] > other["probability"]
            hits["probability_tied"] += hit["probability"] == other["probability"]
            hits["severity"] += hit["severity"] > other["severity"]
            v = compare(c, f)
            hits["clear"] += v["verdict"] == "clear" and v["more_severe"] == winner
        out.append({"group": name, "expected": winner, "pairs": n, "cracks": len(cs), "fans": len(fs),
                    **{k: round(v / n, 4) for k, v in hits.items()}})
    return out


# Targets for the tunnel cases: the test sample closest to each magnitude is used.
CRACK_LEVELS = (("tiny", 0.005), ("medium", 0.020), ("large", 0.045))
FAN_LEVELS = (("normal", 0.0), ("slight", 1.2), ("strong", 2.8))
FAN_MACHINE = "00"


def write_cases(tables, policy, reference) -> dict:
    from perception.evidence import figures
    from perception.evidence.sensors import Sensors

    folder = FUSION_DIR / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    sensors = Sensors()
    wall = tables["visual"]
    wall = wall[(wall.surface == "wall") & (wall.score >= 0.95)]
    clips = pd.read_csv(PROCESSED_DIR / "audio" / "test_scores.csv", dtype={"machine_id": str})
    clips = clips[clips.machine_id == FAN_MACHINE]
    samples = {"crack": {}, "fan": {}}
    for level, target in CRACK_LEVELS:
        row = wall.loc[(wall.dark_fraction - target).abs().idxmin()]
        entry, payload = sensors.visual(row.path, draw=True)
        figures.visual(payload, folder / f"crack_{level}.png")
        samples["crack"][level] = {**single("visual", "crack", entry, policy, reference),
                                   "score": entry["score"], "measure": round(entry["dark_fraction"], 4),
                                   "sample": row.path, "figure": f"comparison/crack_{level}.png"}
    for level, target in FAN_LEVELS:
        pool = clips[clips.label == ("normal" if level == "normal" else "anomaly")]
        row = pool.loc[(pool.u - target).abs().idxmin()]
        entry, payload = sensors.sound(row.file, FAN_MACHINE, draw=True)
        figures.audio(payload, folder / f"fan_{level}.png")
        samples["fan"][level] = {**single("audio", "fan", entry, policy, reference),
                                 "score": entry["score"], "measure": round(entry["u"], 2),
                                 "sample": row.file, "figure": f"comparison/fan_{level}.png"}
    cases = {f"{c}/{f}": compare(samples["crack"][c], samples["fan"][f])
             for c, _ in CRACK_LEVELS for f, _ in FAN_LEVELS}
    return {"samples": samples, "cases": cases}


def main() -> None:
    policy = load_policy()
    tables = magnitude_tables()
    reference = write_reference(tables)
    test = consistency_test(tables, policy, reference)
    (FUSION_DIR / "comparison_test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    print("Pairs of real test samples, share ranked as the measured magnitudes suggest")
    for t in test:
        print(f"  {t['group']:<24} P only {t['probability']:.1%} (tied {t['probability_tied']:.1%})  "
              f"P x D {t['severity']:.1%}  clear {t['clear']:.1%}  [{t['cracks']} cracks, {t['fans']} clips]")
    cases = write_cases(tables, policy, reference)
    (FUSION_DIR / "comparison_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nTunnel cases")
    for kind in cases["samples"].values():
        for level, s in kind.items():
            print(f"  {s['order_id']:<6}{level:<8} P={s['probability']:.2f} D={s['degree']:.2f} "
                  f"severity={s['severity']:.2f} percentile={s['severity_percentile']:.2f}  {s['sample']}")
    for name, c in cases["cases"].items():
        print(f"  {name:<16} {c['more_severe']:<6} {c['verdict']:<10} ratio={c['ratio']}  {'；'.join(c['reasons'])}")


if __name__ == "__main__":
    main()
