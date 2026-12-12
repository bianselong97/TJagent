"""Restore saved audio weights, scores and matching fusion outputs without retraining."""

import argparse
import hashlib
import json
import shutil

from perception.paths import CHECKPOINT_DIR, PERCEPTION_DIR

VERSIONS = CHECKPOINT_DIR / "audio_versions"
ACTIVE = VERSIONS / "active.txt"


def active_version():
    version = ACTIVE.read_text(encoding="utf-8").strip() if ACTIVE.exists() else "v2"
    if version not in ("v1", "v2"):
        raise ValueError(f"Invalid audio version: {version}")
    return version


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(version):
    if version not in ("v1", "v2"):
        raise ValueError(version)
    base = VERSIONS / version
    hashes = json.loads((base / "sha256.json").read_text(encoding="utf-8"))
    weights = ({"checkpoints/audio_autoencoder.pt", "checkpoints/audio_autoencoder.json"}
               if version == "v1" else {"checkpoints/audio_spectral_v2.json"})
    required = weights | {"data/processed/audio/" + f for f in
                          ("test_scores.csv", "audio_evidence.json", "audio_metrics.json")}
    required |= {"data/processed/fusion/" + f for f in
                 ("ablation.csv", "reliability.json", "fusion_report.csv", "work_orders.json")}
    if not required.issubset(hashes):
        raise ValueError(f"Incomplete snapshot: {version}")
    targets = []
    for name, checksum in hashes.items():
        src = base / name
        dest = PERCEPTION_DIR / name
        if not src.resolve().is_relative_to(base.resolve()) or digest(src) != checksum:
            raise ValueError(f"Invalid backup: {name}")
        # Source snapshots are for archival use. Never overwrite edited code.
        if name.startswith("audio/"):
            continue
        if not (name.startswith(("data/processed/audio/", "data/processed/fusion/"))
                or name in ("checkpoints/audio_autoencoder.pt", "checkpoints/audio_autoencoder.json",
                            "checkpoints/audio_spectral_v2.json")):
            raise ValueError(name)
        if not dest.resolve().is_relative_to(PERCEPTION_DIR.resolve()):
            raise ValueError(name)
        targets.append((src, dest))
    for src, dest in targets:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".restore")
        shutil.copy2(src, tmp)
        tmp.replace(dest)
    ACTIVE.write_text(version + "\n", encoding="utf-8")
    print(f"Active audio model: {version}. Restored {len(targets)} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v1", "v2"))
    restore(parser.parse_args().version)
