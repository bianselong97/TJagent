"""Log-mel features for the DCASE 2020 Task 2 fan development set.

Settings follow the official Task 2 baseline: 16 kHz audio, n_fft 1024,
hop 512, 128 mel bands, power 2, log-mel = 10 * log10(mel + eps).
Audio is read straight from the zip (no extraction).

Outputs in data/processed/audio/:
    fan_logmel.npy     float16 array (clips, 128, frames)
    fan_index.csv      one row per clip: file, split, label, machine_id, role

`role` splits the normal training clips into "fit" (90 %) and "calib" (10 %, per
machine, seeded). Calibration clips are never used for training; they give the
normal reconstruction-error distribution used to map errors to scores.

Usage (from the repository root):
    python -m perception.audio.features
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import io
import time
import zipfile
from multiprocessing import Pool

import numpy as np

from perception.paths import DCASE_FAN_RAW, PROCESSED_DIR, SEED

ZIP_PATH = DCASE_FAN_RAW / "dev_data_fan.zip"
AUDIO_DIR = PROCESSED_DIR / "audio"
FEATURES_PATH = AUDIO_DIR / "fan_logmel.npy"
INDEX_PATH = AUDIO_DIR / "fan_index.csv"

SAMPLE_RATE = 16000
N_FFT = 1024
HOP = 512
N_MELS = 128
CALIB_SHARE = 0.10

_zip = None


def _init_worker() -> None:
    global _zip
    _zip = zipfile.ZipFile(ZIP_PATH)


def log_mel(member: str) -> np.ndarray:
    import librosa
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(_zip.read(member)), dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{member}: sample rate {sr}, expected {SAMPLE_RATE}")
    if audio.ndim > 1:
        audio = audio[:, 0]
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    return (10.0 * np.log10(mel + np.finfo(np.float32).eps)).astype(np.float16)


def parse(member: str) -> dict:
    # fan/<split>/<label>_id_<machine>_<number>.wav
    _, split, name = member.split("/")
    label, _, machine, _ = name[:-4].split("_")
    return {"file": member, "split": split, "label": label, "machine_id": machine}


def assign_roles(rows: list[dict]) -> None:
    rng = np.random.default_rng(SEED)
    for row in rows:
        row["role"] = "test" if row["split"] == "test" else "fit"
    for machine in sorted({r["machine_id"] for r in rows}):
        train = [r for r in rows if r["split"] == "train" and r["machine_id"] == machine]
        n_calib = round(len(train) * CALIB_SHARE)
        for i in rng.choice(len(train), size=n_calib, replace=False):
            train[i]["role"] = "calib"


def main() -> None:
    with zipfile.ZipFile(ZIP_PATH) as z:
        members = sorted(n for n in z.namelist() if n.endswith(".wav"))
    rows = [parse(m) for m in members]
    assign_roles(rows)

    t0 = time.time()
    with Pool(processes=8, initializer=_init_worker) as pool:
        feats = pool.map(log_mel, members, chunksize=16)
    shapes = {f.shape for f in feats}
    if len(shapes) != 1:
        raise ValueError(f"Clips have different lengths: {sorted(shapes)}")
    array = np.stack(feats)

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_PATH, array)
    with open(INDEX_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "label", "machine_id", "role"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} clips -> {array.shape} float16 ({array.nbytes / 1e6:.0f} MB) in {time.time() - t0:.0f}s")
    counts = {}
    for r in rows:
        key = (r["machine_id"], r["role"], r["label"])
        counts[key] = counts.get(key, 0) + 1
    for key in sorted(counts):
        print(f"  id_{key[0]} {key[1]:<6} {key[2]:<8} {counts[key]}")


if __name__ == "__main__":
    main()
