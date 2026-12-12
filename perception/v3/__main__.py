"""Generate an isolated V3 demo and paired stress report after the V2 pipeline."""
import argparse
from pathlib import Path
import json

from perception.fusion.fuse import load_policy
from perception.paths import PROCESSED_DIR, SHARED_DIR
from .demo import build
from .observe import Sensors
from .report import render
from .stress import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "v3")
    out = parser.parse_args().out.resolve()
    if any(p.resolve() == out for p in (PROCESSED_DIR / "fusion", PROCESSED_DIR, SHARED_DIR)):
        parser.error("Use a separate directory for V3.")
    out.mkdir(parents=True, exist_ok=True)
    policy = load_policy()
    if policy.source != "calibrated":
        raise RuntimeError("Run perception.fusion.ablation with V2 scores first")
    meta = json.loads((PROCESSED_DIR / "audio/audio_metrics.json").read_text(encoding="utf8"))
    if meta["checkpoint"]["architecture"] != "fan_spectral_v2":
        raise RuntimeError("V3 demo requires the spectral V2 detector")
    sensors = Sensors()
    if not (PROCESSED_DIR / "fusion/work_orders.json").exists():
        raise FileNotFoundError("Generate baseline tickets with python -m perception.run first")
    orders, traces = build(sensors, policy, out)
    results = run(sensors, policy, out)
    render(out, orders, traces, policy, results)
    print("Offline report:", out / "index.html")


if __name__ == "__main__":
    main()
