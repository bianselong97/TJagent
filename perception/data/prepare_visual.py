"""Extract SDNET2018 and build an image index with a leakage-free split.

SDNET2018 contains 56,092 sub-images (256x256) cut from 230 parent photos.
Sub-images of the same parent photo are kept in the same split, so the
test set never contains crops of a photo seen during training.

Usage (from the repository root):
    python -m perception.data.prepare_visual
"""

import argparse
import csv
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from perception.paths import PROCESSED_DIR, SDNET_INDEX, SDNET_RAW, SEED

OUTER_ZIP = SDNET_RAW / "DATA_Maguire_20180517_ALL.zip"
INNER_MEMBER = "DATA_Maguire_20180517_ALL/SDNET2018.zip"
INNER_ZIP = SDNET_RAW / "SDNET2018.zip"
EXTRACT_DIR = SDNET_RAW / "SDNET2018"

SURFACES = {"D": "deck", "W": "wall", "P": "pavement"}
SPLIT_RATIOS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def extract() -> None:
    """Extract the nested archives once; skip steps that are already done."""
    if not OUTER_ZIP.exists():
        raise FileNotFoundError(f"Missing {OUTER_ZIP}. Download SDNET2018 first (see data/README.md).")

    if not INNER_ZIP.exists():
        print(f"Extracting inner archive -> {INNER_ZIP}")
        with zipfile.ZipFile(OUTER_ZIP) as outer, outer.open(INNER_MEMBER) as src, open(INNER_ZIP, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)

    marker = EXTRACT_DIR / ".extracted"
    if marker.exists():
        print(f"Images already extracted in {EXTRACT_DIR}")
        return
    print(f"Extracting images -> {EXTRACT_DIR}")
    with zipfile.ZipFile(INNER_ZIP) as inner:
        inner.extractall(EXTRACT_DIR)
    marker.write_text("ok\n", encoding="utf-8")


def build_index() -> list[dict]:
    """Return one row per image: path, surface, label, parent id."""
    rows = []
    for img in sorted(EXTRACT_DIR.rglob("*.jpg")):
        rel = img.relative_to(EXTRACT_DIR)
        surface_code, class_dir = rel.parts[0], rel.parts[1]
        rows.append({
            "path": rel.as_posix(),
            "surface": SURFACES[surface_code],
            "label": 1 if class_dir.startswith("C") else 0,
            "parent_id": f"{surface_code}{img.stem.split('-')[0]}",
        })
    return rows


def assign_splits(rows: list[dict], seed: int) -> None:
    """Group split by parent photo, stratified by surface type."""
    parents_by_surface = defaultdict(set)
    for r in rows:
        parents_by_surface[r["surface"]].add(r["parent_id"])

    rng = random.Random(seed)
    split_of_parent = {}
    for surface in sorted(parents_by_surface):
        parents = sorted(parents_by_surface[surface])
        rng.shuffle(parents)
        n = len(parents)
        start = 0
        for i, (name, ratio) in enumerate(SPLIT_RATIOS):
            end = n if i == len(SPLIT_RATIOS) - 1 else start + round(n * ratio)
            for p in parents[start:end]:
                split_of_parent[p] = name
            start = end

    for r in rows:
        r["split"] = split_of_parent[r["parent_id"]]


def write_index(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "surface", "label", "parent_id", "split"])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> None:
    print(f"Total images: {len(rows)}")
    counts = Counter((r["split"], r["surface"], r["label"]) for r in rows)
    parents = Counter(r["split"] for r in {r["parent_id"]: r for r in rows}.values())
    print(f"Parent photos per split: {dict(parents)}")
    print(f"{'split':<6} {'surface':<9} {'crack':>6} {'no_crack':>9} {'crack_%':>8}")
    for split, _ in SPLIT_RATIOS:
        for surface in SURFACES.values():
            c, u = counts[(split, surface, 1)], counts[(split, surface, 0)]
            pct = 100 * c / (c + u) if c + u else 0
            print(f"{split:<6} {surface:<9} {c:>6} {u:>9} {pct:>7.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    extract()
    rows = build_index()
    assign_splits(rows, args.seed)
    write_index(rows, SDNET_INDEX)
    summarize(rows)
    print(f"Index written to {SDNET_INDEX.relative_to(PROCESSED_DIR.parent.parent.parent)}")


if __name__ == "__main__":
    main()
