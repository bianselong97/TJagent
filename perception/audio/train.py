"""Train the active fan detector (v2 spectral by default, v1 autoencoder on rollback).

V1: one model for all four fan machines (as in the official baseline), trained only
on normal "fit" clips. Training vectors are random 5-frame windows drawn on the
GPU; one epoch = as many vectors as there are windows in the fit clips.
Baseline hyper-parameters: Adam, lr 1e-3, batch 512, 100 epochs, MSE loss.

After training, reconstruction errors of the held-out normal "calib" clips give,
per machine, the median and MAD of log-error for diagnostics.

Usage (from the repository root):
    python -m perception.audio.train
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time

import numpy as np
import pandas as pd

from perception.audio.features import FEATURES_PATH, INDEX_PATH
from perception.audio.versions import active_version
from perception.paths import SEED

MAD_TO_STD = 1.4826


def calibration_stats(errors: np.ndarray, machines: np.ndarray) -> dict:
    stats = {}
    for m in sorted(set(machines)):
        log_e = np.log(errors[machines == m])
        med = float(np.median(log_e))
        mad = float(np.median(np.abs(log_e - med))) * MAD_TO_STD
        stats[m] = {"median_log_error": round(med, 6), "robust_std_log_error": round(mad, 6),
                    "n_clips": int(len(log_e))}
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if active_version() == "v2":
        parser.parse_args()
        from perception.audio.spectral import train
        train()
        return
    import torch
    from torch import nn
    from perception.audio.model import CONTEXT, INPUT_DIM, AutoEncoder, clip_errors, save_checkpoint
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    index = pd.read_csv(INDEX_PATH, dtype={"machine_id": str})
    features = np.load(FEATURES_PATH, mmap_mode="r")
    fit_idx = np.flatnonzero(index["role"] == "fit")
    calib_idx = np.flatnonzero(index["role"] == "calib")

    fit = torch.from_numpy(np.ascontiguousarray(features[fit_idx])).to(device)  # float16 (N, 128, T)
    n_clips, _, n_frames = fit.shape
    n_windows = n_frames - CONTEXT + 1
    steps = (n_clips * n_windows) // args.batch_size
    offsets = torch.arange(CONTEXT, device=device)
    print(f"Device {device}; {n_clips} fit clips, {n_clips * n_windows} windows/epoch, {steps} steps/epoch")

    model = AutoEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator(device=device).manual_seed(SEED)

    calib = np.ascontiguousarray(features[calib_idx])
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for _ in range(steps):
            c = torch.randint(0, n_clips, (args.batch_size, 1), device=device, generator=gen)
            t = torch.randint(0, n_windows, (args.batch_size, 1), device=device, generator=gen) + offsets
            x = fit[c, :, t].reshape(args.batch_size, INPUT_DIM).float()  # (B, 5, 128) frame-major
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), x)
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch % 10 == 0 or epoch == 1:
            calib_loss = float(clip_errors(model, calib, device).mean())
            print(f"epoch {epoch:>3}  train_mse {total / steps:.3f}  calib_mse {calib_loss:.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)

    errors = clip_errors(model, calib, device)
    meta = {
        "architecture": "dcase2020_task2_baseline_autoencoder", "input_dim": INPUT_DIM,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "seed": SEED,
        "fit_clips": int(n_clips),
        "calibration": calibration_stats(errors, index["machine_id"].to_numpy()[calib_idx]),
    }
    save_checkpoint(model, meta)
    print("Calibration (held-out normal clips):")
    for m, s in meta["calibration"].items():
        print(f"  id_{m}: median log-error {s['median_log_error']:.3f}, robust std {s['robust_std_log_error']:.3f}, "
              f"n={s['n_clips']}")
    print(f"Saved checkpoint after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
