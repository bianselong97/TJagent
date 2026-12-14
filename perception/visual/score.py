"""Evaluate the crack classifier on the test split and write visual evidence.

Score = temperature-calibrated crack probability of the image. The decision
threshold (chosen on validation for best F1) is only used for classification
metrics and the note text; fusion consumes the probability itself.

Outputs in data/processed/visual/:
    visual_metrics.json      test metrics (overall and per surface), calibration
    test_predictions.csv     per-image probability
    visual_evidence.json     {order_id: {"score", "dark_fraction", "note"}} for fusion;
                             dark_fraction (share of dark structures) is the magnitude proxy

Usage (from the repository root):
    python -m perception.visual.score
    python -m perception.visual.score --smoke   # evaluate the smoke-test checkpoint
"""

import os

# See train.py: limit BLAS threads so DataLoader worker processes do not exhaust memory.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from perception.paths import CHECKPOINT_DIR, DATA_DIR, PROCESSED_DIR
from perception.visual.dark import dark_fraction
from perception.visual.dataset import SURFACE_CN, SDNETDataset, eval_transform, load_index
from perception.visual.model import META_PATH, WEIGHTS_PATH, load_checkpoint, predict_logits

VIS_DIR = PROCESSED_DIR / "visual"
SURFACE_FROM_DIR = {"D": "deck", "W": "wall", "P": "pavement"}


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(probs, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(ece)


def classification_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)), "positives": int(labels.sum()),
        "accuracy": round(float((pred == labels).mean()), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, pred)), 4),
        "precision": round(float(precision_score(labels, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, pred)), 4),
        "f1": round(float(f1_score(labels, pred)), 4),
        "roc_auc": round(float(roc_auc_score(labels, probs)), 4),
        "pr_auc": round(float(average_precision_score(labels, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def describe(prob: float, threshold: float, surface: str) -> str:
    where = SURFACE_CN[surface]
    if prob >= threshold:
        level = "明显" if prob >= 0.8 else "疑似"
        return f"{where}图像检出{level}裂缝（裂缝概率 {prob:.2f}）"
    return f"{where}图像未检出裂缝（裂缝概率 {prob:.2f}）"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = CHECKPOINT_DIR / "smoke" if args.smoke else CHECKPOINT_DIR
    model, meta = load_checkpoint(device, ckpt_dir / WEIGHTS_PATH.name, ckpt_dir / META_PATH.name)
    temperature, threshold = meta["temperature"], meta["threshold"]
    suffix = "_smoke" if args.smoke else ""

    test_df = load_index("test")
    loader = DataLoader(SDNETDataset(test_df, eval_transform()), batch_size=256, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    logits, labels = predict_logits(model, loader, device)
    raw = torch.sigmoid(logits).numpy()
    probs = torch.sigmoid(logits / temperature).numpy()
    y = labels.numpy().astype(int)

    metrics = {
        "checkpoint": meta, "split": "test",
        "overall": classification_metrics(probs, y, threshold),
        "per_surface": {},
        "calibration": {"ece_raw": round(expected_calibration_error(raw, y), 4),
                        "ece_calibrated": round(expected_calibration_error(probs, y), 4)},
    }
    for surface in ["deck", "wall", "pavement"]:
        m = (test_df["surface"] == surface).to_numpy()
        metrics["per_surface"][surface] = classification_metrics(probs[m], y[m], threshold)

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    (VIS_DIR / f"visual_metrics{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(VIS_DIR / f"test_predictions{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "surface", "label", "prob"])
        for p, s, l, pr in zip(test_df["path"], test_df["surface"], y, probs):
            w.writerow([p, s, l, round(float(pr), 4)])

    o = metrics["overall"]
    print(f"Test ({o['n']} images, {o['positives']} cracked), threshold {threshold:.2f}, temperature {temperature:.3f}")
    print(f"  accuracy {o['accuracy']:.4f}  balanced {o['balanced_accuracy']:.4f}  precision {o['precision']:.4f}  "
          f"recall {o['recall']:.4f}  F1 {o['f1']:.4f}  ROC-AUC {o['roc_auc']:.4f}  PR-AUC {o['pr_auc']:.4f}")
    print(f"  confusion {o['confusion_matrix']}")
    print(f"  ECE raw {metrics['calibration']['ece_raw']:.4f} -> calibrated {metrics['calibration']['ece_calibrated']:.4f}")
    for s, m in metrics["per_surface"].items():
        print(f"  {s:<9} n={m['n']:>5}  F1 {m['f1']:.4f}  recall {m['recall']:.4f}  precision {m['precision']:.4f}  "
              f"ROC-AUC {m['roc_auc']:.4f}")

    # Evidence for work orders
    by_path = dict(zip(test_df["path"], probs))
    evidence = {}
    with open(DATA_DIR / "mapping.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["modality"] == "visual" and r["dataset"] == "SDNET2018"]
    print("\nWork-order visual evidence")
    for r in rows:
        ref = r["sample_ref"]
        if ref not in by_path:
            raise ValueError(f"{r['order_id']}: {ref} is not in the test split")
        prob = float(by_path[ref])
        surface = SURFACE_FROM_DIR[ref.split("/")[0]]
        evidence[r["order_id"]] = {"score": round(prob, 2), "dark_fraction": round(dark_fraction(ref), 6),
                                   "note": describe(prob, threshold, surface)}
        print(f"  {r['order_id']}: score={prob:.2f}  {ref}  {evidence[r['order_id']]['note']}")

    out = VIS_DIR / f"visual_evidence{suffix}.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
