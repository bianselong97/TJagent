"""Weather rainfall resolution and Open-Meteo 16-day forecast integration."""

from __future__ import annotations

import json
import urllib.request
from datetime import date, datetime, timedelta
from typing import Any

from decision.models import DEFAULT_HORIZON_NIGHTS, WeatherConfig

SHANGHAI_CITY = "上海"
SHANGHAI_LAT = 31.23
SHANGHAI_LON = 121.47
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}&hourly=precipitation"
    "&timezone=Asia%2FShanghai&forecast_days=16"
)
# In Open-Meteo hourly precipitation, timestamp HH:00 records accumulation of [HH-1, HH],
# so 00:00–05:00 corresponds to timestamps 01:00, 02:00, 03:00, 04:00, 05:00.
WORK_WINDOW_HOURS = (1, 2, 3, 4, 5)


def aggregate_window_precipitation(hourly: dict[str, list[Any]]) -> dict[str, float]:
    """Extract max hourly precipitation (mm/h) within 00:00–05:00 for each forecast day."""
    times = hourly.get("time", [])
    precips = hourly.get("precipitation", [])
    by_timestamp = dict(zip(times, precips))
    days = sorted({str(ts)[:10] for ts in times})
    result: dict[str, float] = {}
    for day_str in days:
        vals = [by_timestamp.get(f"{day_str}T{h:02d}:00") for h in WORK_WINDOW_HOURS]
        if all(v is not None for v in vals):
            result[day_str] = round(max(float(v) for v in vals), 1)
    return result


def resolve_night_rainfall(
    weather: WeatherConfig,
    start_date: date,
    horizon_nights: int = DEFAULT_HORIZON_NIGHTS,
    overrides: dict[int, float] | None = None,
) -> tuple[tuple[float, ...], str]:
    """Resolve max hourly rainfall (mm/h) for each night in the planning horizon.

    Uses live `forecast` if it covers every work morning in the horizon; otherwise
    falls back to `scenario_mm_h`. Optional `overrides` (night_index -> mm/h) are
    applied on top for what-if contingency analysis.
    """
    work_days = [
        (start_date + timedelta(days=n + 1)).isoformat() for n in range(horizon_nights)
    ]
    forecast_nights = (weather.forecast or {}).get("nights") or {}
    if forecast_nights and all(d in forecast_nights for d in work_days):
        base = [float(forecast_nights[d]) for d in work_days]
        source = "forecast"
    else:
        scenario = list(weather.scenario_mm_h)
        if len(scenario) < horizon_nights:
            scenario.extend([0.0] * (horizon_nights - len(scenario)))
        base = [float(x) for x in scenario[:horizon_nights]]
        source = "scenario"

    if overrides:
        for night_idx, mm_h in overrides.items():
            if 0 <= night_idx < horizon_nights:
                base[night_idx] = float(mm_h)
        source = f"{source}+override"

    return tuple(base), source


def fetch_open_meteo_forecast(
    latitude: float = SHANGHAI_LAT,
    longitude: float = SHANGHAI_LON,
    city: str = SHANGHAI_CITY,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Fetch 16-day hourly precipitation forecast from Open-Meteo (no API key needed)."""
    url = OPEN_METEO_URL.format(lat=latitude, lon=longitude)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    nights = aggregate_window_precipitation(payload["hourly"])
    return {
        "city": city,
        "source": "Open-Meteo",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nights": nights,
    }
