"""Impact-echo detector for hidden defects in concrete, trained on IE2020.

Eight laboratory bridge-deck specimens, 252 recordings each: 188 on sound concrete and
64 above artificial defects (shallow and deep delamination, honeycombing, voids). One
recording is a text table (time in s, amplitude), 200 kHz, 2000 samples. The impact is at
about 2.5 ms in most recordings but at the very start in 9 % of them, so the analysis
window is aligned to the detected impact.

Feature: log share of the energy in 1 kHz bands from 1 to 20 kHz after the impact, so the
strength of the hammer blow does not matter. Classifier: logistic regression.

Every reported score is out of fold: the specimen that a recording comes from is never
used to train the model that scores it. Uploaded recordings use a model trained on all
eight specimens. The dataset has no damage grades, so this source raises or lowers the
anomaly probability but gives no magnitude.

    python -m perception.audio.impact_echo

Outputs: checkpoints/impact_echo.json, data/processed/audio/impact_echo_scores.csv,
impact_echo_metrics.json and impact_echo_evidence.json (mapped work orders).
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from perception import linear
from perception.paths import CHECKPOINT_DIR, DATA_DIR, IE2020_RAW, PROCESSED_DIR

CHECKPOINT = CHECKPOINT_DIR / "impact_echo.json"
AUDIO_DIR = PROCESSED_DIR / "audio"
SCORES = AUDIO_DIR / "impact_echo_scores.csv"
SAMPLE_RATE = 200_000
N_SAMPLES = 2000
LENGTH = 1000  # 5 ms from just before the impact
N_FFT = 2000
BANDS = np.arange(1000, 20001, 1000)
ALPHA = 10.0


def parse(raw: bytes) -> np.ndarray:
    """Amplitude column of one recording. Raises ValueError for any other content."""
    table = np.array(raw.decode("ascii").split(), dtype=float)
    if table.size != 2 * N_SAMPLES or not np.isfinite(table).all():
        raise ValueError(f"expected {N_SAMPLES} rows of time and amplitude")
    time, wave = table.reshape(-1, 2).T
    if not np.allclose(np.diff(time), 1 / SAMPLE_RATE, rtol=0.01):
        raise ValueError("expected a sample rate of 200 kHz")
    if np.ptp(wave) <= 0:
        raise ValueError("constant signal")
    return wave


def window_start(wave: np.ndarray) -> int:
    """5 samples before the signal first reaches 30 % of its peak."""
    level = np.abs(wave - np.median(wave))
    return max(int(np.argmax(level >= 0.3 * level.max())) - 5, 0)


def spectrum(wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start = window_start(wave)
    segment = (wave - np.median(wave))[start:start + LENGTH]
    segment = np.pad(segment, (0, LENGTH - len(segment))) * np.hanning(2 * LENGTH)[LENGTH:]
    return np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE), np.abs(np.fft.rfft(segment, N_FFT)) ** 2


def features(wave: np.ndarray) -> np.ndarray:
    f, power = spectrum(wave)
    energy = np.array([power[(f >= lo) & (f < hi)].sum() for lo, hi in zip(BANDS[:-1], BANDS[1:])])
    return np.log10(energy / energy.sum() + 1e-9)


def specimen(ref: str) -> str:
    """Specimen number of S/S2 (1).txt or D/S1DD (1).txt; sound points of specimen 1 are named by grid position."""
    m = re.match(r"[SD]/S(\d)", ref)
    return m.group(1) if m else "1"


def index() -> pd.DataFrame:
    files = sorted(p.relative_to(IE2020_RAW).as_posix() for p in IE2020_RAW.glob("[SD]/*.txt"))
    if len(files) != 2016:
        raise FileNotFoundError(f"expected 2016 recordings in {IE2020_RAW}, found {len(files)}")
    df = pd.DataFrame({"file": files})
    df["specimen"] = df["file"].map(specimen)
    df["label"] = df["file"].str.startswith("D/").astype(int)
    df["defect"] = df["file"].str.extract(r"D/S\d([A-Z]+)", expand=False).fillna("")
    return df


def predict(wave: np.ndarray, checkpoint: dict, fold: str = "all") -> float:
    return float(linear.predict(checkpoint["models"][fold], features(wave)[None])[0])


def describe(score: float) -> str:
    if score >= 0.5:
        return f"敲击回波频谱接近内部有缺陷的混凝土，疑似脱空或不密实（缺陷概率 {score:.2f}）"
    return f"敲击回波频谱接近完好混凝土（缺陷概率 {score:.2f}）"


def main() -> None:
    from sklearn.metrics import roc_auc_score

    df = index()
    with ThreadPoolExecutor(8) as pool:
        x = np.stack(list(pool.map(lambda r: features(parse((IE2020_RAW / r).read_bytes())), df["file"])))
    y, group = df["label"].to_numpy(), df["specimen"].to_numpy()
    models = {"all": linear.fit(x, y, ALPHA)}
    score = np.zeros(len(df))
    for s in np.unique(group):
        models[s] = linear.fit(x[group != s], y[group != s], ALPHA)
        score[group == s] = linear.predict(models[s], x[group == s])
    df["score"] = score.round(4)
    CHECKPOINT.write_text(json.dumps({
        "architecture": "impact_echo_bands", "models": models,
        "reference": {k: np.median(x[y == v], axis=0).round(4).tolist() for k, v in (("sound", 0), ("defect", 1))},
    }, indent=1), encoding="utf-8")
    df.to_csv(SCORES, index=False)

    claim = score >= 0.5
    metrics = {"auc": roc_auc_score(y, score), "tpr": claim[y == 1].mean(), "fpr": claim[y == 0].mean(),
               "auc_per_specimen": {s: roc_auc_score(y[group == s], score[group == s]) for s in np.unique(group)},
               "tpr_per_defect": {d: claim[df["defect"] == d].mean() for d in ("SD", "DD", "HC", "V")}}
    metrics = json.loads(json.dumps(metrics), parse_float=lambda v: round(float(v), 4))
    (AUDIO_DIR / "impact_echo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Leave-one-specimen-out:", json.dumps(metrics))

    mapping = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str)
    known = df.set_index("file")["score"]
    evidence = {}
    for r in mapping[mapping["dataset"] == "IE2020"].itertuples():
        s = round(float(known[r.sample_ref]), 2)
        evidence[r.order_id] = {"score": s, "note": describe(s)}
        print(f"  {r.order_id}: {s:.2f}  {r.sample_ref}")
    (AUDIO_DIR / "impact_echo_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
