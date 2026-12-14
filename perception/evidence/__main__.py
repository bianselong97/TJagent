"""Render the evidence figures of every mapped sample.

Run after the modality scoring steps and before python -m perception.run, which
attaches the figures to the work orders and writes the offline viewer:

    python -m perception.evidence            # -> data/processed/fusion/evidence/<order>/<modality>.png

Every mapped sample is re-scored on the CPU and drawn next to the model input: Grad-CAM
and dark-structure candidates for images; waveform, mel spectrogram and model frequency
bins for fan audio (with the original WAV); temperature-corrected modal frequency shifts
for KW51. Scores are checked against the evidence files used by the fusion.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd

from perception.fusion.fuse import load_evidence
from perception.paths import DATA_DIR, PROCESSED_DIR
from . import figures
from .sensors import Sensors

OUT_DIR = PROCESSED_DIR / "fusion" / "evidence"


def observe(row, sensors: Sensors, folder: Path) -> dict:
    """Draw one mapped sample and return the re-computed entry."""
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
    else:
        raise ValueError(m)
    getattr(figures, m)(payload, folder / f"{m}.png")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    out = parser.parse_args().out.resolve()

    evidence, kind = load_evidence()
    if "placeholder" in kind.values():
        raise RuntimeError("Placeholder evidence in use; run the modality scoring steps first")
    sensors = Sensors()
    mapping = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str).fillna("")
    for row in mapping.itertuples():
        official = evidence[row.modality].get(row.order_id)
        if official is None:
            continue
        folder = out / row.order_id
        folder.mkdir(parents=True, exist_ok=True)
        entry = observe(row, sensors, folder)
        if abs(entry["score"] - official["score"]) > 0.011:
            warnings.warn(f"{row.order_id} {row.modality}: re-computed score {entry['score']} "
                          f"differs from the evidence file ({official['score']})")
        print(row.order_id, row.modality, entry["score"])
    print("Evidence figures:", out)


if __name__ == "__main__":
    main()
