"""Bearing vibration detector for the tunnel fans, trained on UORED-VAFCLS.

20 laboratory bearings at constant load and speed, each recorded healthy, with a
developing fault and with a full fault (inner race, outer race, ball or cage): 60
recordings of 10 s, accelerometer in column 1, 42 kHz.

Two features of the signal above 1 kHz: the level (log RMS) and the impulsiveness (log
kurtosis). Classifier: logistic regression. Every reported score is out of fold: all
recordings of a bearing are held out together. Uploaded recordings use a model trained on
all 20 bearings.

Magnitude: level_db, the high-frequency level above the median healthy bearing. It does
not measure the damage grade: see "faulty_louder_than_developing" in the metrics.

    python -m perception.vibration.bearing

Outputs: checkpoints/bearing.json, data/processed/vibration/bearing_scores.csv,
bearing_metrics.json and bearing_evidence.json (mapped work orders).
"""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sio
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis

from perception import linear
from perception.paths import CHECKPOINT_DIR, DATA_DIR, PROCESSED_DIR, UORED_RAW

CHECKPOINT = CHECKPOINT_DIR / "bearing.json"
VIB_DIR = PROCESSED_DIR / "vibration"
SCORES = VIB_DIR / "bearing_scores.csv"
SAMPLE_RATE = 42_000
N_SAMPLES = 420_000
HIGH_PASS_HZ = 1000
ALPHA = 10.0
FAULTS = {"H": "healthy", "I": "inner race", "O": "outer race", "B": "ball", "C": "cage"}


def parse(raw: bytes) -> np.ndarray:
    """Accelerometer column of one .mat recording. Raises ValueError for any other content."""
    try:
        tables = [n for n, shape, _ in sio.whosmat(io.BytesIO(raw)) if len(shape) == 2 and shape[0] == N_SAMPLES and shape[1] <= 8]
        if len(tables) != 1:
            raise ValueError(f"expected one table with {N_SAMPLES} rows")
        wave = sio.loadmat(io.BytesIO(raw), variable_names=tables)[tables[0]][:, 0].astype(float)
    except ValueError:
        raise
    except Exception as e:  # scipy raises many types on damaged files
        raise ValueError(f"unreadable MAT file: {e}") from None
    if not np.isfinite(wave).all() or wave.std() <= 0:
        raise ValueError("invalid samples")
    return wave


def high_pass(wave: np.ndarray) -> np.ndarray:
    return sosfiltfilt(butter(4, HIGH_PASS_HZ, "hp", fs=SAMPLE_RATE, output="sos"), wave - wave.mean())


def features(wave: np.ndarray) -> np.ndarray:
    h = high_pass(wave)
    return np.array([np.log10(np.sqrt(np.mean(h ** 2))), np.log1p(max(float(kurtosis(h)), 0.0))])


def predict(x: np.ndarray, checkpoint: dict, fold: str = "all") -> tuple[float, float]:
    """Score and level_db of one feature vector."""
    model = checkpoint["models"][fold]
    return float(linear.predict(model, x[None])[0]), 20 * float(x[0] - model["healthy_level"])


def describe(score: float, level_db: float) -> str:
    level = f"比健康轴承中位水平{'高' if level_db >= 0 else '低'} {abs(level_db):.0f} dB"
    if score >= 0.5:
        return f"风机轴承高频振动{level}，疑似轴承故障（故障概率 {score:.2f}）"
    return f"风机轴承高频振动{level}，未见明显故障（故障概率 {score:.2f}）"


def bearing_id(ref: str) -> str:
    return Path(ref).stem.split("_")[1]


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    return {**linear.fit(x, y, ALPHA), "healthy_level": float(np.median(x[y == 0, 0]))}


def main() -> None:
    from sklearn.metrics import roc_auc_score

    files = sorted(p.relative_to(UORED_RAW).as_posix() for p in UORED_RAW.glob("*/*.mat"))
    if len(files) != 60:
        raise FileNotFoundError(f"expected 60 recordings in {UORED_RAW}, found {len(files)}")
    with ThreadPoolExecutor(6) as pool:
        x = np.stack(list(pool.map(lambda r: features(parse((UORED_RAW / r).read_bytes())), files)))
    df = pd.DataFrame({"file": files})
    df["bearing"] = df["file"].map(bearing_id)
    df["fault"] = [FAULTS[Path(f).stem[0]] for f in files]
    df["grade"] = [int(Path(f).stem.split("_")[2]) for f in files]  # 0 healthy, 1 developing, 2 faulty
    df["label"] = (df["grade"] > 0).astype(int)
    y, group = df["label"].to_numpy(), df["bearing"].to_numpy()
    checkpoint = {"architecture": "bearing_high_frequency", "models": {"all": fit(x, y)}, "training": {
        "level": x[:, 0].round(4).tolist(), "impulsiveness": x[:, 1].round(4).tolist(), "label": y.tolist()}}
    for g in np.unique(group):
        checkpoint["models"][g] = fit(x[group != g], y[group != g])
    df[["score", "level_db"]] = [predict(v, checkpoint, g) for v, g in zip(x, group)]
    CHECKPOINT.write_text(json.dumps(checkpoint, indent=1), encoding="utf-8")
    df.round(4).to_csv(SCORES, index=False)

    claim, s = df["score"].to_numpy() >= 0.5, df["score"].to_numpy()
    grade = df.assign(level=x[:, 0]).pivot(index="bearing", columns="grade", values="level")
    metrics = {"auc": roc_auc_score(y, s), "tpr": claim[y == 1].mean(), "fpr": claim[y == 0].mean(),
               "tpr_per_grade": {n: claim[df["grade"] == g].mean() for n, g in (("developing", 1), ("faulty", 2))},
               "tpr_per_fault": {f: claim[df["fault"] == f].mean() for f in list(FAULTS.values())[1:]},
               "fault_louder_than_healthy": float(((grade[1] > grade[0]) & (grade[2] > grade[0])).mean()),
               "faulty_louder_than_developing": float((grade[2] > grade[1]).mean())}
    metrics = json.loads(json.dumps(metrics), parse_float=lambda v: round(float(v), 4))
    (VIB_DIR / "bearing_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Leave-one-bearing-out:", json.dumps(metrics))

    mapping = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str)
    known = df.set_index("file")
    evidence = {}
    for r in mapping[mapping["dataset"] == "UORED-VAFCLS"].itertuples():
        row = known.loc[r.sample_ref]
        score, level = round(float(row["score"]), 2), round(float(row["level_db"]), 2)
        evidence[r.order_id] = {"score": score, "note": describe(score, level), "level_db": level}
        print(f"  {r.order_id}: {score:.2f}  {level:+.1f} dB  {r.sample_ref}")
    (VIB_DIR / "bearing_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
