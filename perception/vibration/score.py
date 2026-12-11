"""Vibration evidence: temperature-corrected frequency change -> score in [0, 1].

Two steps per hour:
  1. Significance gate: a mode counts as changed only if |z| >= Z_SIGNIFICANT
     (z from vibration/temperature.py); otherwise its change is set to 0.
  2. Magnitude: the largest |relative frequency change| (%) among changed modes.

A work-order window (24 h) takes the median of the hourly magnitudes, which is
mapped to a score with a logistic curve anchored at
    0 %  -> 0.05   (no significant change)
    2.5% -> 0.50
    5 %  -> 0.95   (f ~ sqrt(k): a 5 % frequency change ~ 10 % stiffness change)

Windows dominated by frost hours or with too few valid hours return None,
which the work-order output writes as a missing vibration modality (null).

Usage (from the repository root):
    python -m perception.vibration.score
"""

import json
import math

import numpy as np
import pandas as pd

from perception.data.prepare_vibration import MODE_TYPES
from perception.paths import DATA_DIR, PROCESSED_DIR

Z_SIGNIFICANT = 3.0
CENTER_PCT = 2.5
SCALE_PCT = 2.5 / math.log(19)  # puts 0 % at 0.05 and 5 % at 0.95
MIN_VALID_HOURS = 6
MAX_FROST_SHARE = 0.5

VIB_DIR = PROCESSED_DIR / "vibration"
MODE_NAMES_CN = {
    "arch": "拱", "deck_lateral": "桥面横向", "global_vertical": "整体竖向", "torsional": "扭转",
}


def load_hourly() -> tuple[pd.DataFrame, list[str]]:
    """Residual table with relative change (%) per mode added as pct_<mode>."""
    df = pd.read_csv(VIB_DIR / "kw51_residuals.csv", parse_dates=["timestamp"]).set_index("timestamp")
    model = json.loads((VIB_DIR / "temperature_model.json").read_text(encoding="utf-8"))["modes"]
    modes = list(model)
    for m in modes:
        predicted = model[m]["intercept_hz"] + model[m]["slope_hz_per_c"] * df["t_air_6h"]
        df[f"pct_{m}"] = df[f"r_{m}"] / predicted * 100
    return df, modes


def hourly_change(df: pd.DataFrame, modes: list[str]) -> pd.Series:
    """Largest significant |relative change| (%) per hour; NaN if no mode available."""
    pct = df[[f"pct_{m}" for m in modes]].to_numpy()
    z = df[[f"z_{m}" for m in modes]].to_numpy()
    gated = np.where(np.abs(z) >= Z_SIGNIFICANT, np.abs(pct), 0.0)
    gated[np.isnan(pct)] = np.nan
    out = pd.Series(np.nanmax(np.where(np.isnan(gated), -np.inf, gated), axis=1), index=df.index)
    return out.where(np.isfinite(out))


def score_from_change(change_pct: float) -> float:
    return 1.0 / (1.0 + math.exp(-(change_pct - CENTER_PCT) / SCALE_PCT))


def window_evidence(df: pd.DataFrame, modes: list[str], change: pd.Series) -> dict | None:
    """Evidence for one window of hourly rows, or None if it cannot be assessed."""
    valid = change.dropna()
    if df["frost"].mean() > MAX_FROST_SHARE or len(valid) < MIN_VALID_HOURS:
        return None
    magnitude = float(valid.median())
    score = score_from_change(magnitude)

    medians = {m: df[f"pct_{m}"].median() for m in modes}
    zmed = {m: df[f"z_{m}"].median() for m in modes}
    significant = [m for m in modes if abs(zmed[m]) >= Z_SIGNIFICANT]
    if significant:
        top = max(significant, key=lambda m: abs(medians[m]))
        label = f"{top.replace('_hz', '')}（{MODE_NAMES_CN[MODE_TYPES[int(top[1:-3])]]}）"
        note = f"{label}频率较温度修正基线 {medians[top]:+.1f}%（z={zmed[top]:+.0f}）"
        if len(significant) > 1:
            note += f"，共 {len(significant)} 阶模态显著变化"
    else:
        note = "各阶模态频率均在温度修正基线范围内"
    return {
        "score": round(score, 2),
        "note": note,
        "change_pct": round(magnitude, 3),
        "deviation_index": round(float(df["deviation_index"].median()), 2),
        "valid_hours": int(len(valid)),
    }


def evaluate_daily(df: pd.DataFrame, change: pd.Series) -> None:
    daily_change = change.resample("1D").median()
    daily_frost = df["frost"].resample("1D").mean()
    period = df["period"].resample("1D").agg(lambda s: s.mode().iat[0] if len(s) else None)
    scores = daily_change.where(daily_frost <= MAX_FROST_SHARE).dropna().map(score_from_change)
    print("Daily vibration score by period (frost-dominated days excluded)")
    print(f"{'period':<8}{'days':>6}{'median':>8}{'p95':>7}{'>=0.4':>8}{'>=0.7':>8}")
    for p in ["fit", "holdout", "during", "after"]:
        s = scores[period.reindex(scores.index) == p]
        print(f"{p:<8}{len(s):>6}{s.median():>8.2f}{s.quantile(0.95):>7.2f}"
              f"{(s >= 0.4).mean():>8.1%}{(s >= 0.7).mean():>8.1%}")


def main() -> None:
    df, modes = load_hourly()
    change = hourly_change(df, modes)
    evaluate_daily(df, change)

    mapping = pd.read_csv(DATA_DIR / "mapping.csv")
    rows = mapping[(mapping["modality"] == "vibration") & (mapping["dataset"] == "KW51")]
    evidence = {}
    print("\nWork-order vibration evidence")
    for _, r in rows.iterrows():
        sel = (df.index >= r["window_start"]) & (df.index <= r["window_end"])
        ev = window_evidence(df[sel], modes, change[sel])
        evidence[r["order_id"]] = ev
        if ev is None:
            print(f"  {r['order_id']}: not assessable (frost or missing data)")
        else:
            print(f"  {r['order_id']}: score={ev['score']:.2f}  change={ev['change_pct']:.2f}%  {ev['note']}")

    out = VIB_DIR / "vibration_evidence.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
