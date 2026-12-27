"""Rain forecast for the working hours, from Open-Meteo.

Usage (from the repository root):
    python -m scheduling.weather           # stores the forecast in shared/weather.json
    python -m scheduling.weather --clear   # back to the scenario

A night gets the wettest hour between 00:00 and 05:00. The forecast is used while it covers all
seven nights of a schedule. No key is needed. Only the coordinates of the city are sent.
"""

import argparse
import json
import sys
import urllib.request
from datetime import datetime

from scheduling import SHARED_DIR

CITY, LATITUDE, LONGITUDE = "上海", 31.23, 121.47
URL = ("https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&hourly=precipitation"
       "&timezone=Asia%2FShanghai&forecast_days=16")
HOURS = range(1, 6)                        # each value is the sum of the hour before


def nights(hourly: dict) -> dict[str, float]:
    rain = dict(zip(hourly["time"], hourly["precipitation"]))
    out = {}
    for day in sorted({t[:10] for t in rain}):
        values = [rain.get(f"{day}T{h:02d}:00") for h in HOURS]
        if None not in values:
            out[day] = round(max(values), 1)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()
    file = SHARED_DIR / "weather.json"
    weather = json.loads(file.read_text(encoding="utf-8"))
    weather["forecast"] = None
    if not args.clear:
        try:
            with urllib.request.urlopen(URL.format(LATITUDE, LONGITUDE), timeout=20) as r:
                found = nights(json.load(r)["hourly"])
        except (OSError, ValueError, KeyError) as e:
            print(f"没有取得天气预报：{e}")
            return 1
        weather["forecast"] = {"city": CITY, "source": "Open-Meteo", "time": f"{datetime.now():%Y-%m-%d %H:%M}", "nights": found}
        for day, x in found.items():
            print(f"{day}  {x:.1f} mm/h{'  不能作业' if x > weather['limit_mm_h'] else ''}")
    file.write_text(json.dumps(weather, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("已更新 shared/weather.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
