"""Build the Windows application: launcher, private Python, models and front end in one folder and one zip.

Usage (from the repository root, with the .venv that runs the perception module):
    .venv/Scripts/python.exe packaging/build_app.py                       # writes dist/
    .venv/Scripts/python.exe packaging/build_app.py --out D:/x --samples ../演示样本

Nothing is downloaded: Python and the packages are copied from this computer, the launcher is
compiled with the C# compiler of the .NET Framework that belongs to Windows. PyTorch is not
included, see perception/visual/portable.py. Settings, keys and saved sessions (runtime/) are
never copied.
"""

import argparse
import compileall
import importlib.metadata
import os
import py_compile
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
NAME = "养护窗口协同智能体"
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "pillow", "soundfile")
CSC = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
SKIP_LIB = {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data", "__pycache__"}
SKIP_DLL = {"_tkinter.pyd", "tcl86t.dll", "tk86t.dll"}
# Read by the service; everything else below data/ and checkpoints/ is only needed for training
DATA = """checkpoints/audio_spectral_v2.json checkpoints/bearing.json checkpoints/impact_echo.json
checkpoints/visual_resnet18.json checkpoints/visual_resnet18.pt data/mapping.csv data/orders.csv
data/processed/audio/audio_evidence.json data/processed/audio/audio_metrics.json
data/processed/audio/impact_echo_evidence.json data/processed/fusion/degree_reference.json
data/processed/fusion/reliability.json data/processed/vibration/bearing_evidence.json
data/processed/vibration/kw51_residuals.csv data/processed/vibration/temperature_model.json
data/processed/vibration/vibration_evidence.json data/processed/visual/visual_evidence.json
fusion/placeholder_evidence.json""".split()


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def requirements(names) -> list:
    """Installed distributions of the packages and everything they need."""
    todo, found = list(names), {}
    while todo:
        dist = importlib.metadata.distribution(todo.pop())
        key = dist.metadata["Name"].lower()
        if key in found:
            continue
        found[key] = dist
        for r in dist.requires or []:
            name, _, marker = r.partition(";")
            if "extra" in marker or ("sys_platform" in marker and "win32" not in marker) or "python_version <" in marker:
                continue
            todo.append(re.match(r"[\w.-]+", name)[0])
    return list(found.values())


def copy_python(target: Path) -> None:
    base = Path(sys.base_prefix)
    for f in ("python.exe", "python3.dll", f"python{sys.version_info[0]}{sys.version_info[1]}.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        copy(base / f, target / f)
    for f in (base / "DLLs").iterdir():
        if f.is_file() and f.name not in SKIP_DLL and not f.name.startswith("_test"):
            copy(f, target / "DLLs" / f.name)
    shutil.copytree(base / "Lib", target / "Lib", ignore=lambda folder, names: [
        n for n in names if n == "__pycache__" or (Path(folder) == base / "Lib" and n in SKIP_LIB)])
    # Search only these folders: no user packages, registry entries or environment variables
    (target / f"python{sys.version_info[0]}{sys.version_info[1]}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\\app\n", encoding="utf-8")

    site = target / "Lib" / "site-packages"
    for dist in requirements(PACKAGES):
        for f in dist.files:
            parts = Path(f).parts
            if ".." in parts or {"tests", "__pycache__", "sample_data"} & set(parts) or f.suffix in (".pyi", ".pyx", ".pxd", ".lib"):
                continue
            if (source := Path(dist.locate_file(f))).is_file():
                copy(source, site / f)
        print("  package", dist.metadata["Name"], dist.version)


def copy_app(target: Path) -> None:
    perception = ROOT / "perception"
    for f in perception.rglob("*.py"):
        parts = f.relative_to(perception).parts
        if not f.name.startswith("test_") and parts[0] != "checkpoints" and parts[:2] not in (("data", "raw"), ("data", "processed")):
            copy(f, target / "perception" / f.relative_to(perception))
    for name in DATA:
        copy(perception / name, target / "perception" / name)
    shutil.copytree(ROOT / "shared", target / "shared")
    copy(ROOT / "src" / "ui" / "web" / "index.html", target / "src" / "ui" / "web" / "index.html")


def icon(file: Path) -> None:
    image = Image.new("RGBA", (256, 256))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((8, 8, 248, 248), 48, fill="#08477E")
    white = dict(fill="white", width=14)
    d.line((32, 186, 224, 186), **white)
    for x in (70, 186):
        d.line((x, 96, x, 186), **white)
    d.arc((-46, 28, 70, 128), 20, 90, **white)
    d.arc((70, 74, 186, 214), 180, 360, **white)
    d.arc((186, 28, 302, 128), 90, 160, **white)
    image.save(file, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--samples", type=Path, help="folder with example uploads")
    args = parser.parse_args()
    folder, archive = args.out.resolve() / NAME, args.out.resolve() / f"{NAME}.zip"
    if folder.exists():
        sys.exit(f"{folder} already exists. Delete it first; it may hold settings and saved sessions in app/runtime.")

    print("Python and packages")
    copy_python(folder / "python")
    print("Service, models and front end")
    copy_app(folder / "app")
    if args.samples:
        shutil.copytree(args.samples, folder / args.samples.resolve().name)
    text = (ROOT / "packaging" / "使用说明.txt").read_text(encoding="utf-8")
    (folder / "使用说明.txt").write_text(text, encoding="utf-8-sig")
    for part in ("python/Lib", "app"):     # hashes instead of file times, which a zip does not keep exactly
        compileall.compile_dir(folder / part, quiet=2, workers=4, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)

    print("Launcher")
    ico = folder / "app" / "icon.ico"
    icon(ico)
    subprocess.run([CSC, "/nologo", "/codepage:65001", "/target:winexe", "/platform:x64", f"/win32icon:{ico}", f"/out:{folder / (NAME + '.exe')}",
                    "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", ROOT / "packaging" / "launcher.cs"], check=True)

    print("Archive")
    files = [f for f in folder.rglob("*") if f.is_file()]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for f in files:
            z.write(f, f.relative_to(folder.parent))
    print(f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB -> {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
