"""Render the evidence behind each work order and an offline viewer.

Run after python -m perception.run (optionally after python -m perception.fusion.stress,
whose results are added to the page):

    python -m perception.evidence            # -> data/processed/evidence/index.html

Every mapped sample is re-scored on the CPU and drawn next to the model input: Grad-CAM
for images, waveform / mel spectrogram / model frequency bins for fan audio, and
temperature-corrected modal frequency shifts for KW51. Work orders are not modified.
"""

import argparse
import csv
import warnings
from pathlib import Path

import pandas as pd

from perception.fusion.fuse import fuse_all, load_orders, load_policy
from perception.paths import DATA_DIR, PROCESSED_DIR
from . import figures
from .sensors import Sensors
from .viewer import render

OUT_DIR = PROCESSED_DIR / "evidence"
ROBUSTNESS = PROCESSED_DIR / "fusion" / "robustness.csv"


def observe(row, sensors: Sensors, folder: Path) -> tuple[dict, str]:
    """Draw one mapped sample; return the re-computed entry and a sample reference."""
    m, ref = row.modality, row.sample_ref
    if m == "visual":
        entry, payload = sensors.visual(ref, draw=True)
    elif m == "audio":
        machine = ref.split("_id_")[1].split("_")[0]
        entry, payload = sensors.sound(ref, machine, draw=True)
    elif m == "vibration":
        result = sensors.vibration(sensors.hourly.loc[row.window_start:row.window_end], draw=True)
        if result is None:
            raise ValueError(f"{row.order_id}: no valid vibration window")
        entry, payload = result
        ref = f"{row.window_start} / {row.window_end}"
    else:
        raise ValueError(m)
    getattr(figures, m)(payload, folder / f"{m}.png")
    return entry, ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    out = parser.parse_args().out.resolve()

    results, kind = fuse_all()
    if "placeholder" in kind.values():
        raise RuntimeError("Placeholder evidence in use; run the modality scoring steps first")
    policy = load_policy()
    by_id = {r.order_id: r for r in results}
    sensors = Sensors()

    samples = {}
    mapping = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str).fillna("")
    for row in mapping.itertuples():
        official = by_id[row.order_id].evidence.get(row.modality)
        if official is None:
            continue
        folder = out / row.order_id
        folder.mkdir(parents=True, exist_ok=True)
        entry, ref = observe(row, sensors, folder)
        if abs(entry["score"] - official["score"]) > 0.011:
            warnings.warn(f"{row.order_id} {row.modality}: re-computed score {entry['score']} "
                          f"differs from the evidence file ({official['score']})")
        samples[row.order_id, row.modality] = ref
        print(row.order_id, row.modality, entry["score"], ref)

    descriptions = {o["order_id"]: o["description"] for o in load_orders()}
    stress = []
    if ROBUSTNESS.exists():
        with open(ROBUSTNESS, encoding="utf-8") as f:
            stress = list(csv.DictReader(f))
    render(out, results, descriptions, samples, policy, stress)
    print("Offline viewer:", out / "index.html")


if __name__ == "__main__":
    main()
