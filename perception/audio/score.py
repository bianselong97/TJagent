"""Evaluate the active fan detector and write audio evidence for work orders.

V2 uses spectral distances, normalized per machine by the median and 97.5th
percentile of held-out healthy clips. The following describes v1 only.

Anomaly score of a clip = mean reconstruction MSE. It is turned into a score in
[0, 1] per machine, using held-out normal "calib" clips (never trained on):

    u = (log(error) - median_calib) / (p95_calib - median_calib)
    score = logistic((u - 1) / U_SCALE)     u = 0 -> 0.05, 1 -> 0.50, 2 -> 0.95

so a clip scores 0.5 when its error equals the 95th percentile of normal clips,
i.e. about 5 % of normal sounds reach 0.5. Quantiles are used instead of a
Gaussian z-score because reconstruction errors of normal clips have a long
right tail (with MAD-based z, ~12 % of held-out normal clips exceeded z = 3).
Nothing here is tuned on the test clips.

Outputs in data/processed/audio/:
    audio_metrics.json       AUC and pAUC (max FPR 0.1) per machine, score distribution
    test_scores.csv          per test clip: error, u (normalised deviation), score
    audio_evidence.json      {order_id: {"score", "u", "note"}} for fusion; u is the magnitude proxy

Usage (from the repository root):
    python -m perception.audio.score
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import math

import numpy as np
import pandas as pd

from perception.audio.features import AUDIO_DIR, FEATURES_PATH, INDEX_PATH
from perception.audio.versions import active_version
from perception.paths import DATA_DIR

CALIB_QUANTILE = 95
U_SCALE = 1.0 / math.log(19)  # puts u = 0 at 0.05 and u = 2 at 0.95
MAX_FPR = 0.1


def calibrate(errors: np.ndarray, machines: np.ndarray) -> dict:
    """Per machine: median and 95th percentile of log-error on held-out normal clips."""
    out = {}
    for m in sorted(set(machines)):
        log_e = np.log(errors[machines == m])
        out[m] = {"median_log_error": round(float(np.median(log_e)), 6),
                  "p95_log_error": round(float(np.percentile(log_e, CALIB_QUANTILE)), 6),
                  "n_clips": int(len(log_e))}
    return out


def to_u(errors: np.ndarray, machines: np.ndarray, calibration: dict) -> np.ndarray:
    med = np.array([calibration[m]["median_log_error"] for m in machines])
    p95 = np.array([calibration[m]["p95_log_error"] for m in machines])
    return (np.log(errors) - med) / (p95 - med)


def score_from_u(u: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(u - 1.0) / U_SCALE))


def describe(u: float, version: str) -> str:
    if u >= 1.0:
        if version == "v2":
            return "风机特征频率的能量分布明显偏离正常基线，疑似设备异常"
        return "运行声音明显偏离正常基线（重建误差高于 95% 的正常录音），疑似设备异常"
    if u >= 0.5:
        return "运行声音略偏离正常基线"
    return "运行声音在正常基线范围内"


def baseline_scores():
    import torch
    from perception.audio.model import clip_errors, load_checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(device)
    index = pd.read_csv(INDEX_PATH, dtype={"machine_id": str})
    features = np.load(FEATURES_PATH, mmap_mode="r")

    calib = index[index["role"] == "calib"]
    calib_errors = clip_errors(model, np.ascontiguousarray(features[calib.index.to_numpy()]), device)
    calibration = calibrate(calib_errors, calib["machine_id"].to_numpy())
    calib_scores = score_from_u(to_u(calib_errors, calib["machine_id"].to_numpy(), calibration))

    test = index[index["role"] == "test"].reset_index()
    errors = clip_errors(model, np.ascontiguousarray(features[test["index"].to_numpy()]), device)
    u = to_u(errors, test["machine_id"].to_numpy(), calibration)
    return test, errors, u, calib_scores, meta, calibration, CALIB_QUANTILE


def spectral_scores():
    from perception.audio.spectral import CHECKPOINT, extract, index_clips, predict

    model = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    index = index_clips()
    calib = index[index.role == "calib"]
    test = index[index.role == "test"]
    _, cu = predict(extract(calib.file), calib.machine_id, model)
    errors, u = predict(extract(test.file), test.machine_id, model)
    meta = {k: v for k, v in model.items() if k not in ("machines", "calibration")}
    return test, errors, u, score_from_u(cu), meta, model["calibration"], model["quantile"]


def main() -> None:
    from sklearn.metrics import roc_auc_score

    argparse.ArgumentParser(description=__doc__).parse_args()
    version = active_version()
    scorer = spectral_scores if version == "v2" else baseline_scores
    test, errors, u, calib_scores, meta, calibration, quantile = scorer()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    scores = score_from_u(u)
    y = (test["label"] == "anomaly").to_numpy().astype(int)

    per_machine = {}
    for m in sorted(test["machine_id"].unique()):
        sel = (test["machine_id"] == m).to_numpy()
        per_machine[m] = {
            "n_normal": int((y[sel] == 0).sum()), "n_anomaly": int(y[sel].sum()),
            "auc": round(float(roc_auc_score(y[sel], errors[sel])), 4),
            "pauc": round(float(roc_auc_score(y[sel], errors[sel], max_fpr=MAX_FPR)), 4),
        }
    dist = {"calib_normal": {"median": round(float(np.median(calib_scores)), 3),
                             "share_ge_0.5": round(float((calib_scores >= 0.5).mean()), 4),
                             "share_ge_0.7": round(float((calib_scores >= 0.7).mean()), 4)}}
    for name, mask in [("test_normal", y == 0), ("test_anomaly", y == 1)]:
        s = scores[mask]
        dist[name] = {"median": round(float(np.median(s)), 3), "share_ge_0.5": round(float((s >= 0.5).mean()), 4),
                      "share_ge_0.7": round(float((s >= 0.7).mean()), 4)}
    metrics = {
        "checkpoint": {k: v for k, v in meta.items() if k != "calibration"},
        "calibration": calibration,
        "per_machine": per_machine,
        "average": {"auc": round(float(np.mean([v["auc"] for v in per_machine.values()])), 4),
                    "pauc": round(float(np.mean([v["pauc"] for v in per_machine.values()])), 4)},
        "score_distribution": dist,
        "score_mapping": {"calib_quantile": quantile, "u_scale": round(U_SCALE, 4)},
    }
    (AUDIO_DIR / "audio_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(AUDIO_DIR / "test_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "machine_id", "label", "error", "u", "score"])
        for row, e, uu, s in zip(test.itertuples(), errors, u, scores):
            w.writerow([row.file, row.machine_id, row.label, round(float(e), 4), round(float(uu), 3), round(float(s), 4)])

    print("Test AUC / pAUC (max FPR 0.1) per machine")
    for m, v in per_machine.items():
        print(f"  id_{m}: AUC {v['auc']:.4f}  pAUC {v['pauc']:.4f}  ({v['n_normal']} normal, {v['n_anomaly']} anomaly)")
    print(f"  average: AUC {metrics['average']['auc']:.4f}  pAUC {metrics['average']['pauc']:.4f}")
    for name, d in dist.items():
        print(f"Score on {name:<12}: median {d['median']:.2f}, >=0.5 {d['share_ge_0.5']:.1%}, >=0.7 {d['share_ge_0.7']:.1%}")

    by_file = {f: (float(s), float(uu)) for f, s, uu in zip(test["file"], scores, u)}
    with open(DATA_DIR / "mapping.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["modality"] == "audio" and r["dataset"] == "DCASE2020-fan"]
    evidence = {}
    print("\nWork-order audio evidence")
    for r in rows:
        if r["sample_ref"] not in by_file:
            raise ValueError(f"{r['order_id']}: {r['sample_ref']} is not a test clip")
        s, uu = by_file[r["sample_ref"]]
        evidence[r["order_id"]] = {"score": round(s, 2), "u": round(uu, 4), "note": describe(uu, version)}
        print(f"  {r['order_id']}: score={s:.2f}  u={uu:.2f}  {r['sample_ref']}  {evidence[r['order_id']]['note']}")
    out = AUDIO_DIR / "audio_evidence.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
