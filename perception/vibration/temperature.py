"""Temperature compensation for tracked natural frequencies.

Model (per mode):  f = a + b * T6
    T6 = 6-hour rolling mean of air temperature (thermal lag of the structure).

Frost regime: when the minimum air temperature over the previous 24 hours is
below 0 deg C, frequencies jump far above the linear trend (frozen ballast /
supports). Those hours are flagged, excluded from fitting, and not scored.

Residuals are normalised by a robust standard deviation (1.4826 * MAD) of the
fitting residuals, giving z-scores that are ~N(0, 1) under normal conditions.

Model selection (KW51, holdout 2019-04-01..2019-05-14, non-frost hours):
    mean RMS error over 5 modes: no correction 11.1 mHz -> corrected 8.9 mHz.
    6 h mean air temperature beat instantaneous and 12-72 h means; a hinge
    at 0-2 deg C gave little gain, while frost hours showed residuals up to
    ~8x larger than other hours, so they are flagged instead of modelled.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TEMP_WINDOW = "6h"
FROST_WINDOW = "24h"
FROST_THRESHOLD_C = 0.0
MAD_TO_STD = 1.4826


def smoothed_temperature(air_temp: pd.Series) -> pd.Series:
    """Rolling mean of air temperature; index must be a DatetimeIndex."""
    return air_temp.rolling(TEMP_WINDOW, min_periods=3).mean()


def frost_flag(air_temp: pd.Series) -> pd.Series:
    """True where the air temperature dropped below zero in the last 24 hours."""
    return air_temp.rolling(FROST_WINDOW, min_periods=1).min() < FROST_THRESHOLD_C


@dataclass
class TemperatureModel:
    """Per-mode linear frequency-temperature model."""

    modes: list[str]
    intercept: dict[str, float] = field(default_factory=dict)
    slope: dict[str, float] = field(default_factory=dict)
    sigma: dict[str, float] = field(default_factory=dict)
    n_fit: dict[str, int] = field(default_factory=dict)

    def fit(self, freqs: pd.DataFrame, temp: pd.Series) -> "TemperatureModel":
        for mode in self.modes:
            d = pd.concat([temp.rename("T"), freqs[mode]], axis=1).dropna()
            X = np.column_stack([np.ones(len(d)), d["T"].to_numpy()])
            (a, b), *_ = np.linalg.lstsq(X, d[mode].to_numpy(), rcond=None)
            resid = d[mode].to_numpy() - (a + b * d["T"].to_numpy())
            mad = np.median(np.abs(resid - np.median(resid)))
            self.intercept[mode], self.slope[mode] = float(a), float(b)
            self.sigma[mode] = float(MAD_TO_STD * mad)
            self.n_fit[mode] = int(len(d))
        return self

    def predict(self, temp: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({m: self.intercept[m] + self.slope[m] * temp for m in self.modes})

    def residuals(self, freqs: pd.DataFrame, temp: pd.Series) -> pd.DataFrame:
        return freqs[self.modes] - self.predict(temp)

    def zscores(self, freqs: pd.DataFrame, temp: pd.Series) -> pd.DataFrame:
        r = self.residuals(freqs, temp)
        return pd.DataFrame({m: r[m] / self.sigma[m] for m in self.modes})

    def to_dict(self) -> dict:
        return {
            "temperature_input": f"air temperature, {TEMP_WINDOW} rolling mean",
            "frost_rule": f"min air temperature over {FROST_WINDOW} < {FROST_THRESHOLD_C} C",
            "modes": {
                m: {
                    "intercept_hz": self.intercept[m],
                    "slope_hz_per_c": self.slope[m],
                    "sigma_hz": self.sigma[m],
                    "n_fit_hours": self.n_fit[m],
                }
                for m in self.modes
            },
        }


def deviation_index(z: pd.DataFrame) -> pd.Series:
    """Hourly root-mean-square z-score over the modes available in that hour."""
    return np.sqrt((z ** 2).mean(axis=1, skipna=True)).where(z.notna().any(axis=1))
