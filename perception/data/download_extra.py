"""Download the fan-bearing and impact-echo datasets from Mendeley Data (no login needed).

    UORED-VAFCLS  bearing vibration and sound, healthy / developing fault / faulty
                  https://doi.org/10.17632/y2px5tg92h.5   (only the .mat files)
    IE2020        impact-echo waveforms of sound and defective concrete
                  https://doi.org/10.17632/pnyn2ccfhg.1

Both are licensed CC BY 4.0. Files are checked against the SHA-256 published by the
repository. Run the command again to resume: complete files are skipped.
The site sometimes refuses scripts (HTTP 403). The script then stops; download the
dataset in a browser from the links above ("Download All") and import the archives.

Usage (from the repository root):
    python -m perception.data.download_extra --list    # show sizes, download nothing
    python -m perception.data.download_extra
    python -m perception.data.download_extra --zip archive.zip [more.zip]   # import browser downloads
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from perception.paths import IE2020_RAW, UORED_RAW

API = "https://data.mendeley.com/public-api/datasets"
DATASETS = (
    # name, dataset id, version, folder prefix to keep, target, number of files
    ("UORED-VAFCLS", "y2px5tg92h", 5, "3_MatLab_Raw_Data_Files (.mat)/", UORED_RAW, 60),
    ("IE2020", "pnyn2ccfhg", 1, "IE2020/", IE2020_RAW, 2016),
)
PAGE = 1000
RETRIES = 4


class Refused(Exception):
    """The site refuses the request, so trying again does not help."""


def request(url: str):
    try:
        return urllib.request.urlopen(url, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 429):
            raise Refused(f"HTTP {e.code} from {urllib.parse.urlsplit(e.url).hostname}") from e
        raise


def list_files(dataset: str, version: int, prefix: str) -> list[dict]:
    """Every file below the folder prefix: relative path, size, sha256 and url."""
    with request(f"{API}/{dataset}/folders/{version}") as r:
        folders = {f["id"]: f for f in json.load(r)}

    def path(i: str) -> str:
        f = folders[i]
        return (path(f["parent_id"]) if f.get("parent_id") in folders else "") + f["name"] + "/"

    files = []
    for i in folders:
        if not path(i).startswith(prefix):
            continue
        start = 0
        while True:
            with request(f"{API}/{dataset}/files?folder_id={i}&version={version}&$start={start}") as r:
                page = json.load(r)
            for f in page:
                d = f["content_details"]
                files.append({"path": path(i)[len(prefix):] + f["filename"], "size": f["size"],
                              "sha256": d["sha256_hash"], "url": d["download_url"]})
            start += PAGE
            if len(page) < PAGE:
                break
    return files


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(item: dict, folder: Path) -> int:
    """Download one file unless a correct copy exists. Returns the downloaded bytes."""
    if any(p in ("", ".", "..") or set(p) & set('\\:') for p in item["path"].split("/")):
        raise ValueError(f"unsafe path {item['path']}")
    target = folder / item["path"]
    if target.exists() and target.stat().st_size == item["size"] and sha256(target) == item["sha256"]:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(RETRIES):
        try:
            with request(item["url"]) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 18):
                    f.write(chunk)
            if sha256(part) != item["sha256"]:
                raise OSError("checksum mismatch")
            part.replace(target)
            return item["size"]
        except OSError:
            part.unlink(missing_ok=True)
            if attempt == RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def import_zip(archive: Path) -> int:
    """Copy the needed files of a "Download All" archive. zipfile checks the CRC of each file."""
    with zipfile.ZipFile(archive) as z:
        for name, _, _, prefix, folder, expected in DATASETS:
            # the archive may put everything below one more folder, named after the dataset
            files = {i.filename[i.filename.index(prefix) + len(prefix):]: i for i in z.infolist()
                     if not i.is_dir() and (i.filename.startswith(prefix) or f"/{prefix}" in i.filename)}
            if not files:
                continue
            print(f"{name}: {len(files)} files -> {folder}", flush=True)
            for path, info in files.items():
                if any(p in ("", ".", "..") or set(p) & set('\\:') for p in path.split("/")):
                    raise ValueError(f"unsafe path {path}")
                target = folder / path
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                with z.open(info) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                part.replace(target)
            print(f"  {len(files)}/{expected} files OK")
            return 0 if len(files) == expected else 1
    print(f"{archive.name}: no known dataset inside")
    return 1


def refused(error: Refused, dataset: str, version: int) -> int:
    print(f"\nStopped: the site refused the script ({error}). Files that are complete are kept.\n"
          f"Download in a browser instead: https://data.mendeley.com/datasets/{dataset}/{version}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show sizes only")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--zip", type=Path, nargs="+", help="import archives downloaded in a browser")
    args = parser.parse_args()
    if args.zip:
        return max(import_zip(z) for z in args.zip)

    failed = 0
    for name, dataset, version, prefix, folder, expected in DATASETS:
        try:
            files = list_files(dataset, version, prefix)
        except Refused as e:
            return refused(e, dataset, version)
        total = sum(f["size"] for f in files)
        print(f"{name}: {len(files)} files, {total / 1e6:.0f} MB -> {folder}", flush=True)
        if len(files) != expected:
            print(f"  WARNING: expected {expected} files")
            failed += 1
        if args.list:
            continue
        checked, errors, shown = 0, [], 0
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(fetch, f, folder): f for f in files}
            for job in as_completed(jobs):
                f = jobs[job]
                try:
                    job.result()
                    checked += f["size"]
                except (OSError, ValueError) as e:
                    errors.append(f"{f['path']}: {e}")
                    print(f"  FAILED {errors[-1]}", flush=True)
                except Refused as e:
                    pool.shutdown(cancel_futures=True)
                    return refused(e, dataset, version)
                if (percent := int(checked / total * 100)) >= shown + 5:
                    shown = percent
                    print(f"  {percent:3d} %  {checked / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
        print(f"  {len(files) - len(errors)}/{len(files)} files OK")
        failed += len(errors)
    if failed:
        print("\nIncomplete. Run the command again to fetch the missing files.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
