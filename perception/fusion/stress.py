"""Paired stress tests of the fusion policy: modality conflicts, missing sources, disturbed signals.

No fitting. Samples come only from the evaluation halves used by fusion/ablation.py, and
every decision uses the calibrated policy in reliability.json and the same rules as the
work orders: abnormal when the anomaly probability P >= 0.5, review and severity (P x D)
from fuse.assess. Defect-type review is not applied (the simulated cases have no
inspection description).

    python -m perception.fusion.stress   # -> data/processed/fusion/robustness.csv, stress_samples.csv

Images and audio are re-scored on the CPU, with Gaussian blur (radius 3 px) and white
noise (10 dB SNR) for the disturbed variants; vibration masks the first 12 hours of a day.
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from perception.evidence.sensors import Sensors
from perception.fusion.ablation import audio_pool, visual_pool
from perception.fusion.fuse import DECISION_SEVERITY, MODALITIES, assess, load_policy
from perception.paths import PROCESSED_DIR, SEED
from perception.schema.validate import severity_level

FUSION_DIR = PROCESSED_DIR / "fusion"


def samples():
    # Match the RNG stream of fusion.ablation, including the initial visual split.
    rng = np.random.default_rng(SEED)
    v, a = visual_pool(rng), audio_pool(rng)
    vi = pd.read_csv(PROCESSED_DIR / "visual/test_predictions.csv")
    ai = pd.read_csv(PROCESSED_DIR / "audio/test_scores.csv", dtype={"machine_id": str})
    if not (v.label.equals(vi.label) and np.array_equal(v.score, vi.prob)
            and np.array_equal(a.label, ai.label == "anomaly") and np.array_equal(a.score, ai.score)):
        raise ValueError("Unexpected row order in the evaluation pools")
    rng = np.random.default_rng(SEED)
    for name, frame, split in (("visual", vi, v), ("audio", ai, a)):
        for label in (0, 1):
            indices = split.index[(split.half == "eval") & (split.label == label)]
            for i in rng.choice(indices, size=64, replace=False):
                yield name, label, frame.loc[i]


def observations(sensors):
    pools = {(m, y): [] for m in MODALITIES for y in (0, 1)}
    rng = np.random.default_rng(SEED + 1)
    for name, label, row in samples():
        if name == "visual":
            normal = sensors.visual(row.path)
            changed = sensors.visual(row.path, blur=3)
            ref = row.path
        else:
            normal = sensors.sound(row.file, row.machine_id)
            changed = sensors.sound(row.file, row.machine_id, rng=rng)
            ref = row.file
        pools[name, label].append((ref, normal, changed))
    for day, group in sensors.hourly.groupby(sensors.hourly.index.normalize()):
        period = group.period.mode().iat[0]
        if day.toordinal() % 2 == 0 or period == "fit":
            continue
        normal = sensors.vibration(group)
        if normal:
            label = int(period in ("during", "after"))
            pools["vibration", label].append((str(day.date()), normal, sensors.vibration(group, remove=12)))
    return pools


def summarize(cases, policy):
    """Detection, review and severity counts; cases without any evidence are abstentions."""
    tp = fp = tn = fn = review = missed = high = unknown = 0
    for y, items in cases:
        if not items:
            unknown += 1
            review += 1
            continue
        r = assess(items, policy)
        review += int(r["need_review"])
        high += int(severity_level(round(r["severity"], 2)) == "high")
        pred = r["probability"] >= DECISION_SEVERITY
        tp += int(pred and y)
        tn += int(not pred and not y)
        fp += int(pred and not y)
        fn += int(not pred and y)
        missed += int(y and not pred and not r["need_review"])
    n = tp + fp + tn + fn + unknown
    return dict(n=n, tp=tp, tn=tn, fp=fp, fn=fn, abstain=unknown, review=review,
                missed_without_review=missed, high=high, review_rate=review / n,
                recall=tp / (tp + fn) if tp + fn else None, fpr=fp / (fp + tn) if fp + tn else None,
                accuracy=(tp + tn) / (n - unknown) if n > unknown else None)


def run(sensors, policy, out: Path):
    pools = observations(sensors)
    manifest = [dict(source=m, label=y, reference=ref, clean=x["score"],
                     disturbed=d["score"] if d else None)
                for (m, y), pool in pools.items() for ref, x, d in pool]
    pd.DataFrame(manifest).to_csv(out / "stress_samples.csv", index=False)
    rng = np.random.default_rng(SEED + 2)
    rows = []

    def draw(bits, count):
        groups = [pools[m, bit] for m, bit in zip(MODALITIES, bits)]
        indices = [rng.integers(len(group), size=count) for group in groups]
        return [(any(bits), {m: g[i] for m, g, i in zip(MODALITIES, groups, idx)})
                for idx in zip(*indices)]

    def report(family, name, records, *, drop=(), disturb=()):
        def cases():
            for y, group in records:
                items = {m: pair[2 if m in disturb else 1] for m, pair in group.items() if m not in drop}
                yield y, {m: item for m, item in items.items() if item is not None}
        rows.append(dict(family=family, scenario=name, **summarize(cases(), policy)))

    for bits in product((0, 1), repeat=3):
        report("conflict", "S" + "".join(map(str, bits)), draw(bits, 1000))
    paired = draw((0, 0, 0), 2000) + draw((1, 1, 1), 2000)
    for bits in product((1, 0), repeat=3):
        drop = [m for m, keep in zip(MODALITIES, bits) if not keep]
        report("coverage", "keep_" + "".join(map(str, bits)), paired, drop=drop)
    for m in MODALITIES:
        report("noise", m, paired, disturb=[m])
    report("noise", "joint", paired, disturb=MODALITIES)
    results = pd.DataFrame(rows)
    results.to_csv(out / "robustness.csv", index=False, float_format="%.6f")
    print(results.to_string(index=False))
    return rows


def main() -> None:
    policy = load_policy()
    if policy.source != "calibrated":
        raise RuntimeError("Run python -m perception.fusion.ablation first")
    run(Sensors(), policy, FUSION_DIR)


if __name__ == "__main__":
    main()
