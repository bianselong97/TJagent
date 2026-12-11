"""Convert KW51 tracked modal frequencies into a tidy hourly table.

Source: KW51 railway bridge monitoring data (Maes & Lombaert, Zenodo 3745914),
file trackedmodes.zip -> trackedmodes.mat (MATLAB v5, struct "modes").

Fields used:
    modes.sdn   MATLAB datenum per hour (2018-10-01 .. 2020-01-15)
    modes.f     identified natural frequencies [Hz], hours x 14 modes (NaN = not identified)
    modes.env   environmental data, hours x 11; labels in modes.labels_env
                tBD31A = steel surface temperature on the bridge [deg C]
                tVL    = air temperature at a nearby weather station [deg C]

Retrofitting interval (from the authors' plot_trackedmodes.m): 2019-05-15 .. 2019-09-27.

Only modes identified in most hours are kept (NaN ratio below MAX_NAN_RATIO).

Usage (from the repository root):
    python -m perception.data.prepare_vibration
"""

import argparse
import csv
import io
import zipfile
from datetime import datetime, timedelta

import numpy as np
import scipy.io as sio

from perception.paths import KW51_MODES, KW51_RAW

MAT_ZIP = KW51_RAW / "trackedmodes.zip"
MAT_MEMBER = "trackedmodes/trackedmodes.mat"

RETROFIT_START = datetime(2019, 5, 15)
RETROFIT_END = datetime(2019, 9, 27)
MAX_NAN_RATIO = 0.20

# Mode types per index (1-based), as colour-coded in plot_trackedmodes.m
MODE_TYPES = {
    1: "arch", 2: "arch", 4: "arch", 7: "arch", 8: "arch", 14: "arch",
    3: "deck_lateral", 11: "deck_lateral",
    5: "global_vertical", 6: "global_vertical", 10: "global_vertical",
    12: "global_vertical", 13: "global_vertical",
    9: "torsional",
}


def datenum_to_datetime(d: float) -> datetime:
    """MATLAB datenum -> Python datetime, rounded to the nearest second."""
    dt = datetime.fromordinal(int(d)) + timedelta(days=d % 1) - timedelta(days=366)
    return dt.replace(microsecond=0) + timedelta(seconds=round(dt.microsecond / 1e6))


def phase_of(t: datetime) -> str:
    if t < RETROFIT_START:
        return "before"
    if t <= RETROFIT_END:
        return "during"
    return "after"


def load_modes():
    with zipfile.ZipFile(MAT_ZIP) as z:
        raw = z.read(MAT_MEMBER)
    return sio.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)["modes"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nan-ratio", type=float, default=MAX_NAN_RATIO)
    args = parser.parse_args()

    if not MAT_ZIP.exists():
        raise FileNotFoundError(f"Missing {MAT_ZIP}. Download KW51 trackedmodes.zip first (see data/README.md).")

    modes = load_modes()
    freqs = np.asarray(modes.f, dtype=float)
    env_labels = [str(s) for s in modes.labels_env]
    env = np.asarray(modes.env, dtype=float)
    t_steel = env[:, env_labels.index("tBD31A")]
    t_air = env[:, env_labels.index("tVL")]
    times = [datenum_to_datetime(d) for d in np.asarray(modes.sdn, dtype=float)]

    nan_ratio = np.isnan(freqs).mean(axis=0)
    keep = [i for i in range(freqs.shape[1]) if nan_ratio[i] < args.max_nan_ratio]
    print("Mode  type             mean_f[Hz]  nan_ratio  kept")
    for i in range(freqs.shape[1]):
        print(f"{i + 1:>4}  {MODE_TYPES[i + 1]:<16} {np.nanmean(freqs[:, i]):>10.3f}  {nan_ratio[i]:>9.2f}  {'yes' if i in keep else ''}")

    KW51_MODES.parent.mkdir(parents=True, exist_ok=True)
    header = ["timestamp", "phase", "t_steel_c", "t_air_c"] + [f"f{i + 1}_hz" for i in keep]
    fmt = lambda x: "" if np.isnan(x) else f"{x:.5f}"
    with open(KW51_MODES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k, t in enumerate(times):
            w.writerow([t.strftime("%Y-%m-%dT%H:%M"), phase_of(t), fmt(t_steel[k]), fmt(t_air[k])]
                       + [fmt(freqs[k, i]) for i in keep])

    phases = [phase_of(t) for t in times]
    print(f"\nHours: {len(times)}  ({times[0]:%Y-%m-%d %H:%M} .. {times[-1]:%Y-%m-%d %H:%M})")
    for p in ("before", "during", "after"):
        idx = [k for k, ph in enumerate(phases) if ph == p]
        means = "  ".join(f"f{i + 1}={np.nanmean(freqs[idx, i]):.3f}" for i in keep)
        print(f"{p:<7} hours={len(idx):>5}  {means}")
    print(f"\nTable written to {KW51_MODES}")


if __name__ == "__main__":
    main()
