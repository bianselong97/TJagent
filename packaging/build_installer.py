"""Build the installer of the Windows software: one exe that copies the software to the user's
programs folder, creates shortcuts and registers an uninstaller.

    python packaging/build_installer.py --software DIR/养护窗口协同智能体.zip --out DIR

--software is the archive written by packaging/build_app.py. Nothing is downloaded: the installer is
compiled with the C# compiler of Windows. The version is the AssemblyVersion in installer.cs.
Raise it for every release: a computer that already has the same version is left unchanged.
"""

import argparse
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from build_app import CSC, NAME, ROOT

PACKAGING = ROOT / "packaging"
MANIFEST = """<?xml version="1.0" encoding="utf-8"?>
<assembly manifestVersion="1.0" xmlns="urn:schemas-microsoft-com:asm.v1">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"><security><requestedPrivileges>
    <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
  </requestedPrivileges></security></trustInfo>
  <application xmlns="urn:schemas-microsoft-com:asm.v3"><windowsSettings>
    <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true</dpiAware>
  </windowsSettings></application>
</assembly>
"""


def check(archive: Path) -> None:
    """The archive must be complete and must not contain settings, keys or sessions."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert z.testzip() is None, "damaged archive"
    assert {n.split("/")[0] for n in names} == {NAME}, "one top folder expected"
    for need in (f"{NAME}.exe", "python/python.exe", "app/perception/serve.py", "app/scheduling/plan.py"):
        assert f"{NAME}/{need}" in names, f"{need} is missing"
    private = [n for n in names if n.startswith(f"{NAME}/app/runtime/") or n.endswith(("llm.json", "session.json"))]
    assert not private, f"private files: {private}"


def build(target: Path, manifest: Path, *resources: tuple[Path, str]) -> None:
    references = [f"/r:{n}.dll" for n in ("System.Windows.Forms", "System.Drawing", "System.IO.Compression", "System.Core")]
    subprocess.run([CSC, "/nologo", "/codepage:65001", "/target:winexe", "/platform:x64", "/optimize", f"/win32icon:{PACKAGING / 'logo' / 'logo.ico'}",
                    f"/win32manifest:{manifest}", f"/out:{target}", *references, *(f"/resource:{f},{name}" for f, name in resources),
                    PACKAGING / "installer.cs"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--software", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.software)
    version = re.search(r'AssemblyVersion\("(\d+\.\d+\.\d+)', (PACKAGING / "installer.cs").read_text(encoding="utf-8"))[1]
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out.resolve() / f"Huheng_Setup_{version}.exe"            # ASCII, because GitHub drops other characters from file names
    with tempfile.TemporaryDirectory() as folder:
        manifest, remover = Path(folder) / "app.manifest", Path(folder) / "uninstall.exe"
        manifest.write_text(MANIFEST, encoding="utf-8")
        build(remover, manifest)
        build(target, manifest, (args.software.resolve(), "payload.zip"), (remover, "uninstall.exe"))
    print(f"{target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
