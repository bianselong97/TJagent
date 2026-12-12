"""Machine-specific fan anomaly detector fitted on normal recordings only."""

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import rfft

from perception.audio.features import SAMPLE_RATE, ZIP_PATH, assign_roles, parse
from perception.paths import CHECKPOINT_DIR, SEED

CHECKPOINT = CHECKPOINT_DIR / "audio_spectral_v2.json"
FFT_SIZES = (4096, 16384)
N_BINS = 8
RIDGE = 0.1
QUANTILE = 97.5
WINDOWS = {n: np.hanning(n).astype(np.float32) for n in FFT_SIZES}


def index_clips():
    """Same sorted names and seeded per-machine split as the baseline."""
    with zipfile.ZipFile(ZIP_PATH) as archive:
        rows = [parse(f) for f in sorted(archive.namelist()) if f.endswith(".wav")]
    assign_roles(rows)
    return pd.DataFrame(rows)


def spectrum(waveform, sample_rate):
    if sample_rate != SAMPLE_RATE or waveform.ndim != 1 or len(waveform) != 10 * SAMPLE_RATE:
        raise ValueError("Expected a 10-second mono 16 kHz clip")
    if not np.isfinite(waveform).all():
        raise ValueError("Non-finite audio samples")
    parts = []
    for n, window in WINDOWS.items():
        frames = np.lib.stride_tricks.sliding_window_view(waveform, n)[::n // 2]
        mag = np.abs(rfft(frames * window, axis=1)[:, 1:])  # exclude DC
        parts.append(np.log(mag + 1e-6).mean(axis=0))
    return np.concatenate(parts)


def extract(files):
    with zipfile.ZipFile(ZIP_PATH) as archive:
        def one(name):
            return spectrum(*sf.read(io.BytesIO(archive.read(name)), dtype="float32"))

        with ThreadPoolExecutor(max_workers=6) as pool:
            return np.stack(list(pool.map(one, files)))


def fit_machine(target, others):
    """Identify stable tones that distinguish this fan from other healthy fans."""
    bands = []
    start = 0
    for n in FFT_SIZES:
        stop = start + n // 2
        x = target[:, start:stop].astype(np.float64)
        mu = x.mean(axis=0)
        sd = x.std(axis=0).clip(1e-3)
        contrast = (mu - others[:, start:stop].mean(axis=0, dtype=np.float64)) / sd
        bins = np.sort(np.argsort(-contrast)[:N_BINS])
        z = (x[:, bins] - mu[bins]) / sd[bins]
        precision = np.linalg.inv(z.T @ z / len(z) + RIDGE * np.eye(N_BINS))
        scale = ((z @ precision) * z).sum(axis=1).mean()
        if scale <= 1e-12:
            raise ValueError("Degenerate training spectra")
        bands.append({
            "n_fft": n, "bins": (bins + 1).tolist(),  # original FFT indices
            "mean": mu[bins].tolist(), "std": sd[bins].tolist(),
            "precision": precision.tolist(), "scale": float(scale),
        })
        start = stop
    return bands


def log_distance(x, bands):
    """Log geometric mean of the two normalized squared Mahalanobis distances."""
    values = []
    start = 0
    if tuple(b["n_fft"] for b in bands) != FFT_SIZES:
        raise ValueError("Incompatible spectral checkpoint")
    for band in bands:
        selected = x[:, start + np.asarray(band["bins"]) - 1].astype(np.float64)
        z = (selected - band["mean"]) / band["std"]
        d = ((z @ band["precision"]) * z).sum(axis=1) / band["scale"]
        values.append(np.log(d.clip(1e-12)))
        start += band["n_fft"] // 2
    return np.mean(values, axis=0)


def train():
    index = index_clips()
    train_rows = index[index.split == "train"]
    if not train_rows.label.eq("normal").all() or not train_rows.role.isin(["fit", "calib"]).all():
        raise ValueError("Expected normal fit and calibration clips only")
    x = extract(train_rows.file)
    fit = train_rows.role.eq("fit").to_numpy()
    model = {
        "architecture": "fan_spectral_v2", "seed": SEED, "sample_rate": SAMPLE_RATE,
        "fit_clips": int(fit.sum()), "calib_clips": int((~fit).sum()),
        "quantile": QUANTILE, "ridge": RIDGE, "bins_per_resolution": N_BINS,
        "machines": {}, "calibration": {},
    }
    for m in sorted(train_rows.machine_id.unique()):
        own = train_rows.machine_id.eq(m).to_numpy()
        bands = fit_machine(x[fit & own], x[fit & ~own])
        model["machines"][m] = bands
        distances = log_distance(x[~fit & own], bands)
        median, upper = np.percentile(distances, [50, QUANTILE])
        if not upper > median:
            raise ValueError(f"Invalid calibration for fan {m}")
        model["calibration"][m] = {"median": float(median), "upper": float(upper),
                                    "n_clips": len(distances)}
        print(f"fan {m}: fit {sum(fit & own)}, calibration {len(distances)}")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".tmp")
    tmp.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(CHECKPOINT)
    print(f"Saved {CHECKPOINT}")


def predict(x, machines, model):
    """No filenames or labels needed for inference. Return raw distances and normalized deviations."""
    machines = np.asarray(machines)
    if len(x) != len(machines) or x.shape[1] != sum(FFT_SIZES) // 2:
        raise ValueError("Feature dimensions do not match")
    logs = np.empty(len(x))
    u = np.empty(len(x))
    for m in np.unique(machines):
        if m not in model["machines"]:
            raise ValueError(f"Unknown fan ID {m}")
        mask = machines == m
        logs[mask] = log_distance(x[mask], model["machines"][m])
        cal = model["calibration"][m]
        u[mask] = (logs[mask] - cal["median"]) / (cal["upper"] - cal["median"])
    return np.exp(logs), u
