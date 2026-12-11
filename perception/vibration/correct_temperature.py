"""Fit the temperature model on KW51 baseline data and export corrected residuals.

Periods (all before retrofitting, which starts 2019-05-15):
    fit      2018-10-01 .. 2019-03-31   model fitting (non-frost hours only)
    holdout  2019-04-01 .. 2019-05-14   unseen normal data, used for validation

Outputs (perception/data/processed/vibration/):
    kw51_residuals.csv           hourly T6, frost flag, residuals, z-scores, deviation index
    temperature_model.json       fitted coefficients
    kw51_temperature_correction.png

Usage (from the repository root):
    python -m perception.vibration.correct_temperature
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from perception.data.prepare_vibration import RETROFIT_END, RETROFIT_START
from perception.paths import KW51_MODES, PROCESSED_DIR
from perception.vibration.temperature import (
    TemperatureModel,
    deviation_index,
    frost_flag,
    smoothed_temperature,
)

OUT_DIR = PROCESSED_DIR / "vibration"
FIT_END = pd.Timestamp("2019-04-01")
MODES = ["f3_hz", "f5_hz", "f6_hz", "f9_hz", "f13_hz"]

# Windows assigned to work orders in data/mapping.csv
ORDER_WINDOWS = {
    "W001": "2019-07-15", "W002": "2019-05-25", "W003": "2019-03-12", "W004": "2019-08-10",
    "W008": "2019-11-15", "W009": "2019-10-08", "W010": "2018-12-05",
}


def load() -> pd.DataFrame:
    df = pd.read_csv(KW51_MODES, parse_dates=["timestamp"]).set_index("timestamp")
    df["t_air_6h"] = smoothed_temperature(df["t_air_c"])
    df["frost"] = frost_flag(df["t_air_c"])
    df["period"] = np.where(df.index < FIT_END, "fit", df["phase"])
    df.loc[(df["phase"] == "before") & (df.index >= FIT_END), "period"] = "holdout"
    return df


def rms_mhz(r: pd.DataFrame) -> pd.Series:
    return np.sqrt((r ** 2).mean()) * 1000


def evaluate(df: pd.DataFrame, model: TemperatureModel, z: pd.DataFrame) -> None:
    ok = ~df["frost"]
    hold = (df["period"] == "holdout") & ok
    fit = (df["period"] == "fit") & ok

    raw_hold = df.loc[hold, MODES] - df.loc[fit, MODES].mean()
    cor_hold = model.residuals(df.loc[hold], df.loc[hold, "t_air_6h"])
    print("\nHoldout RMS error [mHz] (non-frost hours)")
    print(pd.DataFrame({"no correction": rms_mhz(raw_hold), "corrected": rms_mhz(cor_hold)}).round(2).T
          .assign(mean=lambda t: t.mean(axis=1).round(2)).to_string())

    zh = z.loc[hold]
    print("\nHoldout z-scores (should be close to mean 0, std 1)")
    print(pd.DataFrame({"mean": zh.mean(), "std": zh.std()}).round(2).T.to_string())

    idx = df["deviation_index"]
    print("\nDeviation index by period (non-frost hours)")
    rows = {}
    for p in ["fit", "holdout", "during", "after"]:
        s = idx[(df["period"] == p) & ok].dropna()
        rows[p] = {"hours": len(s), "median": s.median(), "p95": s.quantile(0.95), "share > 3": (s > 3).mean()}
    print(pd.DataFrame(rows).T.round(3).to_string())

    normal = idx[hold].dropna()
    for p in ["during", "after"]:
        changed = idx[(df["period"] == p) & ok].dropna()
        scores = np.r_[normal.to_numpy(), changed.to_numpy()]
        labels = np.r_[np.zeros(len(normal)), np.ones(len(changed))]
        print(f"AUC holdout vs {p:<6}: {roc_auc_score(labels, scores):.4f}")

    print("\nWork-order windows (24 h): median deviation index, frost hours")
    for order, day in ORDER_WINDOWS.items():
        w = df.loc[day]
        print(f"  {order} {day} {w['phase'].iloc[0]:<7} index={w['deviation_index'].median():6.2f}  "
              f"frost_hours={int(w['frost'].sum()):>2}/{len(w)}")


def plot(df: pd.DataFrame, out) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    shade = dict(color="0.9", zorder=0)
    for ax in axes:
        ax.axvspan(RETROFIT_START, RETROFIT_END, **shade)
        ax.axvline(FIT_END, color="0.4", lw=0.8, ls="--")

    frost = df["frost"]
    axes[0].plot(df.index, df["f13_hz"].where(~frost), ".", ms=1.5, color="tab:green", label="f13 (non-frost)")
    axes[0].plot(df.index, df["f13_hz"].where(frost), ".", ms=1.5, color="tab:cyan", label="f13 (frost)")
    axes[0].set_ylabel("Frequency [Hz]")
    axes[0].legend(loc="upper left", markerscale=6, fontsize=8)
    axes[0].set_title("KW51: raw f13, temperature-corrected z-scores, deviation index "
                      "(grey = retrofitting, dashed = end of fit period)", fontsize=10)

    for m, c in zip(MODES, ["tab:red", "tab:olive", "tab:green", "tab:purple", "tab:blue"]):
        axes[1].plot(df.index, df[f"z_{m}"], ".", ms=1, color=c, label=m.replace("_hz", ""))
    axes[1].set_ylim(-15, 15)
    axes[1].set_ylabel("z-score")
    axes[1].legend(loc="upper left", ncol=5, markerscale=8, fontsize=8)

    daily = df["deviation_index"].resample("1D").median()
    axes[2].plot(daily.index, daily, color="k", lw=1)
    axes[2].axhline(3, color="tab:red", lw=0.8, ls=":")
    axes[2].set_ylabel("Daily deviation index")
    axes[2].set_ylim(0, None)

    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    df = load()
    train = df[(df["period"] == "fit") & ~df["frost"]]
    model = TemperatureModel(MODES).fit(train[MODES], train["t_air_6h"])

    z = model.zscores(df, df["t_air_6h"]).where(~df["frost"])
    r = model.residuals(df, df["t_air_6h"]).where(~df["frost"])
    for m in MODES:
        df[f"r_{m}"] = r[m]
        df[f"z_{m}"] = z[m]
    df["deviation_index"] = deviation_index(z)

    print("Fitted model (fit period, non-frost hours)")
    for m in MODES:
        print(f"  {m:<7} f = {model.intercept[m]:.4f} {model.slope[m]:+.5f}*T6   "
              f"sigma={model.sigma[m] * 1000:5.2f} mHz  n={model.n_fit[m]}")
    print(f"Frost hours: {int(df['frost'].sum())} of {len(df)} "
          f"({df.groupby('phase')['frost'].mean().round(3).to_dict()})")

    evaluate(df, model, z)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["phase", "period", "t_air_6h", "frost"] + [f"r_{m}" for m in MODES] + [f"z_{m}" for m in MODES] + ["deviation_index"]
    df[cols].round(5).to_csv(OUT_DIR / "kw51_residuals.csv", date_format="%Y-%m-%dT%H:%M")
    (OUT_DIR / "temperature_model.json").write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    plot(df, OUT_DIR / "kw51_temperature_correction.png")
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
