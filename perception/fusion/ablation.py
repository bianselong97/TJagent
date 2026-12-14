"""Reliability calibration and fusion ablation on simulated multi-source cases.

The three datasets come from different structures, so multi-source cases are
simulated: each case gets a true state (abnormal / normal), and one sample with
that label is drawn from each available modality (conditional independence given
the state, which is also what Dempster's rule assumes).

To avoid evaluating on the data used for calibration, every modality's test data
is split in two halves. Everything that is fitted uses only the calib half:
    reliability            r = clip(2 * AUC - 1, R_MIN, R_MAX)
    class-dependent        r_A = clip(2 * PPV_bal - 1), r_N = clip(2 * NPV_bal - 1), where
    reliabilities          PPV_bal = TPR / (TPR + FPR) and NPV_bal = TNR / (TNR + FNR) are the
                           prior-free (balanced) predictive values of the modality's own
                           "abnormal" claim (score >= 0.5; vibration: significant change)
    severity calibration   Platt scaling of the fused pignistic probability, fitted on
                           simulated cases drawn from the calib half
The eval half is used only to simulate the cases reported in the ablation.
Splits: visual by parent photo (per surface), audio per machine and label,
vibration by alternating days.

Labels per modality:
    visual     SDNET2018 test images, crack / no crack
    audio      DCASE fan test clips, anomaly / normal
    vibration  KW51 daily windows: hold-out period (normal) vs during/after retrofit
               (changed); frost-dominated days excluded; fit period not used

Outputs in data/processed/fusion/:
    reliability.json     calibrated reliabilities and fusion policy (read by fusion/fuse.py)
    ablation.csv         metrics per availability pattern and method

Usage (from the repository root, after the visual, audio and vibration scoring):
    python -m perception.fusion.ablation
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from perception.fusion.fuse import DEFAULT_RELIABILITY as ASSUMED_RELIABILITY
from perception.fusion.fuse import DECISION_SEVERITY, FusionPolicy, claims_abnormal, fuse_evidence
from perception.paths import PROCESSED_DIR, SDNET_INDEX, SEED
from perception.vibration.score import hourly_change, load_hourly, window_evidence

R_MIN, R_MAX = 0.05, 0.95
N_CASES = 4000
FUSION_DIR = PROCESSED_DIR / "fusion"
PATTERNS = [
    ("visual", "audio", "vibration"),
    ("visual", "vibration"),
    ("visual", "audio"),
    ("audio", "vibration"),
]
# Patterns used to fit the severity calibration: work orders can also have one modality.
CALIB_PATTERNS = PATTERNS + [("visual",), ("audio",), ("vibration",)]


# ----------------------------------------------------------------------------- data
def visual_pool(rng: np.random.Generator) -> pd.DataFrame:
    pred = pd.read_csv(PROCESSED_DIR / "visual" / "test_predictions.csv")
    parents = pd.read_csv(SDNET_INDEX, usecols=["path", "parent_id"])
    df = pred.merge(parents, on="path")
    half = {}
    for _, grp in df.groupby("surface"):
        ids = np.array(sorted(grp["parent_id"].unique()))
        rng.shuffle(ids)
        for i, pid in enumerate(ids):
            half[pid] = "calib" if i % 2 == 0 else "eval"
    return pd.DataFrame({"label": df["label"].astype(int), "score": df["prob"],
                         "half": df["parent_id"].map(half), "supports_normal": True})


def audio_pool(rng: np.random.Generator) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "audio" / "test_scores.csv", dtype={"machine_id": str})
    df["half"] = ""
    for _, grp in df.groupby(["machine_id", "label"]):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        df.loc[idx[0::2], "half"] = "calib"
        df.loc[idx[1::2], "half"] = "eval"
    return pd.DataFrame({"label": (df["label"] == "anomaly").astype(int), "score": df["score"],
                         "half": df["half"], "supports_normal": True})


def vibration_pool() -> pd.DataFrame:
    hourly, modes = load_hourly()
    change = hourly_change(hourly, modes)
    rows = []
    for day, grp in hourly.groupby(hourly.index.normalize()):
        period = grp["period"].mode().iat[0]
        if period == "fit":
            continue
        ev = window_evidence(grp, modes, change.loc[grp.index])
        if ev is None:
            continue
        rows.append({"day": day, "label": int(period in ("during", "after")), "score": ev["score"],
                     "supports_normal": ev["change_pct"] == 0.0})
    df = pd.DataFrame(rows)
    df["half"] = np.where(df["day"].map(pd.Timestamp.toordinal) % 2 == 0, "calib", "eval")
    return df.drop(columns="day")


def calibrate(pools: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for m, df in pools.items():
        c = df[df["half"] == "calib"]
        y = c["label"].to_numpy()
        auc = roc_auc_score(y, c["score"])
        claim = np.array([claims_abnormal(m, r) for r in c.to_dict("records")])
        tpr, fpr = claim[y == 1].mean(), claim[y == 0].mean()
        ppv = tpr / (tpr + fpr) if tpr + fpr > 0 else 0.5
        npv = (1 - fpr) / ((1 - fpr) + (1 - tpr)) if (2 - tpr - fpr) > 0 else 0.5
        out[m] = {"auc_calib_half": round(float(auc), 4),
                  "reliability": round(float(np.clip(2 * auc - 1, R_MIN, R_MAX)), 3),
                  "claim_tpr": round(float(tpr), 4), "claim_fpr": round(float(fpr), 4),
                  "reliability_abnormal": round(float(np.clip(2 * ppv - 1, R_MIN, R_MAX)), 3),
                  "reliability_normal": round(float(np.clip(2 * npv - 1, R_MIN, R_MAX)), 3),
                  "n_calib": int(len(c)), "n_eval": int((df["half"] == "eval").sum())}
    return out


# ----------------------------------------------------------------------------- simulation
def weighted_average(sample: dict, weights: dict) -> float:
    w = np.array([weights[m] for m in sample])
    s = np.array([v["score"] for v in sample.values()])
    return float((w * s).sum() / w.sum())


def simulate(pattern, pools, rng, half: str = "eval") -> tuple[np.ndarray, list[dict]]:
    labels = np.array([0] * (N_CASES // 2) + [1] * (N_CASES // 2))
    rng.shuffle(labels)
    rows = {m: {y: pools[m][(pools[m]["half"] == half) & (pools[m]["label"] == y)].to_dict("records")
                for y in (0, 1)} for m in pattern}
    cases = []
    for y in labels:
        cases.append({m: rows[m][y][rng.integers(len(rows[m][y]))] for m in pattern})
    return labels, cases


def fit_platt(policy: FusionPolicy, pools, rng) -> tuple[float, float]:
    """Logistic regression of the label on logit(pignistic), calib-half cases only."""
    xs, ys = [], []
    for pattern in CALIB_PATTERNS:
        y, cases = simulate(pattern, pools, rng, half="calib")
        p = np.array([fuse_evidence(c, policy)["pignistic"] for c in cases]).clip(1e-6, 1 - 1e-6)
        xs.append(np.log(p / (1 - p)))
        ys.append(y)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.concatenate(xs)[:, None], np.concatenate(ys))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def evaluate(y: np.ndarray, score: np.ndarray, review: np.ndarray | None = None) -> dict:
    pred = score >= DECISION_SEVERITY
    fn, fp = (~pred) & (y == 1), pred & (y == 0)
    out = {"auc": roc_auc_score(y, score), "accuracy": (pred == y).mean(), "recall": pred[y == 1].mean(),
           "fn": int(fn.sum()), "fp": int(fp.sum()), "brier": ((score - y) ** 2).mean()}
    if review is not None:
        out["review_rate"] = review.mean()
        out["accuracy_auto"] = (pred[~review] == y[~review]).mean() if (~review).any() else np.nan
        out["fn_unreviewed"] = int((fn & ~review).sum())
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    pools = {"visual": visual_pool(rng), "audio": audio_pool(rng), "vibration": vibration_pool()}
    calib = calibrate(pools)
    rel = {m: v["reliability"] for m, v in calib.items()}
    r_a = {m: v["reliability_abnormal"] for m, v in calib.items()}
    r_n = {m: v["reliability_normal"] for m, v in calib.items()}

    print("Reliabilities from the calibration halves")
    for m, v in calib.items():
        print(f"  {m:<10} AUC {v['auc_calib_half']:.4f} -> r = {v['reliability']:.3f} | claim TPR {v['claim_tpr']:.3f} "
              f"FPR {v['claim_fpr']:.3f} -> r_A = {v['reliability_abnormal']:.3f}, r_N = {v['reliability_normal']:.3f}")

    # Severity calibration is fitted on its own random stream so the eval cases below
    # are the same as in earlier runs of this script.
    calib_rng = np.random.default_rng(SEED + 1)
    sym = FusionPolicy.symmetric(rel, aligned=True)
    cls = FusionPolicy(r_a, r_n, aligned=True)
    platt_sym = fit_platt(sym, pools, calib_rng)
    platt_cls = fit_platt(cls, pools, calib_rng)
    print(f"Platt (symmetric r): a={platt_sym[0]:.3f}, b={platt_sym[1]:.3f}; "
          f"(class-dependent r): a={platt_cls[0]:.3f}, b={platt_cls[1]:.3f}")

    variants = [
        ("ds:assumed", FusionPolicy.symmetric(ASSUMED_RELIABILITY, aligned=False)),
        ("ds:calibrated", FusionPolicy.symmetric(rel, aligned=False)),
        ("ds:calibrated+aligned", sym),
        ("ds:+threshold", FusionPolicy.symmetric(rel, aligned=True, platt=platt_sym)),
        ("ds:+class", cls),
        ("ds:+class+threshold", FusionPolicy(r_a, r_n, aligned=True, platt=platt_cls)),
        ("ds:+class+threshold+safety", FusionPolicy(r_a, r_n, aligned=True, platt=platt_cls, safety_net=True)),
    ]

    rows = []
    for pattern in PATTERNS:
        y, cases = simulate(pattern, pools, rng)
        name = "+".join(pattern)
        for m in pattern:
            s = np.array([c[m]["score"] for c in cases])
            rows.append({"pattern": name, "method": f"single:{m}", **evaluate(y, s)})
        for label, weights in [("wavg:assumed", ASSUMED_RELIABILITY), ("wavg:calibrated", rel)]:
            s = np.array([weighted_average(c, weights) for c in cases])
            rows.append({"pattern": name, "method": label, **evaluate(y, s)})
        for label, policy in variants:
            fused = [fuse_evidence(c, policy) for c in cases]
            sev = np.array([f["probability"] for f in fused])
            review = np.array([f["need_review"] for f in fused])
            rows.append({"pattern": name, "method": label, **evaluate(y, sev, review)})

    table = pd.DataFrame(rows)
    FUSION_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(FUSION_DIR / "ablation.csv", index=False)
    (FUSION_DIR / "reliability.json").write_text(json.dumps({
        "method": {
            "reliability": "r = clip(2*AUC - 1, 0.05, 0.95) on the calibration half",
            "class_dependent": "r_A = clip(2*PPV_bal - 1), r_N = clip(2*NPV_bal - 1) of each modality's own "
                               "abnormal claim, balanced (prior-free), calibration half",
            "platt": "severity = sigmoid(a*logit(pignistic) + b), fitted on simulated calibration-half cases",
        },
        "modalities": calib,
        "policy": {"class_dependent": True, "aligned": True, "platt": [round(platt_cls[0], 6), round(platt_cls[1], 6)],
                   "safety_net": True},
    }, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    for name, grp in table.groupby("pattern", sort=False):
        print(f"\n== {name}  ({N_CASES} simulated cases, half abnormal)")
        print(grp.drop(columns="pattern").set_index("method").round(3).to_string())
    print(f"\nWritten {FUSION_DIR / 'ablation.csv'} and {FUSION_DIR / 'reliability.json'}")


if __name__ == "__main__":
    main()
