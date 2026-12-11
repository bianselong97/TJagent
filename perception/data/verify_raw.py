"""Check that every raw dataset file is present and intact.

Usage (from the repository root):
    python -m perception.data.verify_raw
"""

import hashlib
import sys
from pathlib import Path

from perception.paths import DCASE_FAN_RAW, KW51_RAW, SDNET_RAW

# (path, size in bytes, md5, checksum source)
EXPECTED = [
    (KW51_RAW / "trackedmodes.zip", 12916665, "5cdb446519d1150228fab51b3a002239", "Zenodo 3745914"),
    (KW51_RAW / "matlab-functions.zip", 6915, "517817fd0c6196e69eb9c3ebadebc155", "Zenodo 3745914"),
    (KW51_RAW / "readme.txt", 546, "173d69dc896fa7894d78a4025ffdcdb5", "Zenodo 3745914"),
    (SDNET_RAW / "DATA_Maguire_20180517_ALL.zip", 528286896, "677411e784f194422c90f52d9ed0d7c6", "local reference"),
    (DCASE_FAN_RAW / "dev_data_fan.zip", 1354774772, "649bdfc06263ae7a838963f43b6641e6", "Zenodo 3678171"),
]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    failed = 0
    for path, size, md5, source in EXPECTED:
        name = path.relative_to(path.parents[2]).as_posix()
        if not path.exists():
            print(f"MISSING  {name}")
            failed += 1
            continue
        actual_size = path.stat().st_size
        if actual_size != size:
            print(f"BAD SIZE {name}: {actual_size} bytes, expected {size}")
            failed += 1
            continue
        ok = md5sum(path) == md5
        print(f"{'OK      ' if ok else 'BAD MD5 '} {name}  ({source})")
        failed += not ok
    print(f"\n{len(EXPECTED) - failed}/{len(EXPECTED)} files OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
