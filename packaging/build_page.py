"""Build the single-file demo page: one .html that opens with a double click, without Python or a service.

Usage (from the repository root, with the environment and models of the perception module):
    .venv/Scripts/python.exe packaging/build_page.py --samples ../演示样本      # writes dist/

The page is src/ui/web/index.html with its data, figures and packaging/standalone.js embedded. It has
no recognition models. Every result it can show for the sample files is computed here by
perception/upload.py, for each combination of samples and work orders; other uploads are refused.
The zip holds the page, the samples and a short manual. It contains no program.
"""

import argparse
import base64
import hashlib
import io
import itertools
import json
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NAME = "养护窗口协同智能体_网页演示"

import sys
sys.path.insert(0, str(ROOT))

from perception import llm, upload  # noqa: E402
from perception.evidence import figures  # noqa: E402
from perception.fusion.fuse import MODALITIES, SOURCES, OrderFusion, fuse_order  # noqa: E402

SHARED = ROOT / "shared"


def uri(raw: bytes, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(raw).decode()}"


def picture(file: Path) -> str:
    out = io.BytesIO()
    with Image.open(file) as image:
        image.convert("RGB").save(out, "WEBP", quality=88, method=4)
    return uri(out.getvalue(), "image/webp")


def refusal(call) -> str | None:
    try:
        call()
    except upload.UploadError as e:
        return str(e)
    return None


def recognise(samples: Path) -> dict:
    """Results of the models for the samples, in the form standalone.js looks them up."""
    a = upload.Assessor()
    scope = {f"{f}:{d}": {k: refusal(lambda: upload.check_scope(k, f, d)) for k in SOURCES} for f in upload.SURFACE for d in upload.DEFECTS}
    files, options = {}, {m: [] for m in MODALITIES}               # options: (id, source, facility -> item)
    with tempfile.TemporaryDirectory() as folder:
        def add(kind, name, raw, number, fan=None):
            items = {f: getattr(a, kind)(name, raw, f, fan) for f in (upload.SURFACE if kind == "visual" else ["T1"])}
            path = Path(folder) / "figure.png"
            getattr(figures, kind)(items["T1"][1], path)
            options[SOURCES[kind]].append((number, kind, {f: items.get(f, items["T1"])[0] for f in upload.SURFACE}))
            return {"id": number, "figure": picture(path)}, items["T1"][2]

        for i, file in enumerate(sorted(f for f in samples.iterdir() if f.suffix.lower() in upload.KINDS)):
            raw, kind = file.read_bytes(), upload.kind_of(file.name)
            entry = {"kind": kind, "warnings": []}
            if kind == "audio":
                entry["fans"] = {fan: add(kind, file.name, raw, f"f{i}.{fan}", fan)[0] for fan in a.sensors.audio["machines"]}
            else:
                found, entry["warnings"] = add(kind, file.name, raw, f"f{i}")
                entry |= found
            files[hashlib.sha256(raw).hexdigest()] = entry

    roots = {o.order_id: o for o in a.base.values()}
    roots |= {f"{f}:crack": OrderFusion("new", f, "crack") for f in upload.SURFACE}
    roots |= {f"{f}:equipment_noise": OrderFusion("new", f, "equipment_noise") for f in upload.FAN_FACILITIES}
    results = {}
    for root, known in roots.items():
        base, allowed = upload.order_state(known), scope[f"{known.facility_id}:{known.defect_type}"]
        choices = [[("base", base[m]["source"], base[m])] if m in base else [None] for m in MODALITIES]
        for m, c in zip(MODALITIES, choices):
            c += [(i, k, items[known.facility_id]) for i, k, items in options[m] if allowed[k] is None]
        for chosen in itertools.product(*choices):
            if not any(c and c[0] != "base" for c in chosen):
                continue
            o = OrderFusion(known.order_id, known.facility_id, known.defect_type)
            for c in filter(None, chosen):
                a.attach(o, c[1], c[2])
            for m in MODALITIES:
                o.evidence.setdefault(m, None)
            r = a.result(fuse_order(o, a.policy), False, [], [], {})
            results["|".join([root, *(c[0] if c else "-" for c in chosen)])] = {k: r[k] for k in ("record", "summary", "reasons", "conflict", "abnormal")}
    return {"files": files, "scope": scope, "results": results,
            "base": {i: {m: "base" for m in o.present()} for i, o in a.base.items()},
            "errors": {"twice": refusal(lambda: a.plan(["visual", "visual"], "T1", None, 1)),
                       "no_image": refusal(lambda: a.plan(["impact_echo"], "T1", None, 1))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, required=True, help="folder with the sample files")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()

    evidence = SHARED / "evidence"
    data = recognise(args.samples)
    data["shared"] = {f.name: json.loads(f.read_text(encoding="utf-8")) for f in SHARED.glob("*.json") if f.name != "plan.json"}   # out of date the next day, the page makes its own
    data["media"] = {f.relative_to(SHARED).as_posix(): picture(f) if f.suffix == ".png" else uri(f.read_bytes(), "audio/wav")
                     for f in evidence.rglob("*") if f.suffix in (".png", ".wav")}
    data["viewer"] = (evidence / "index.html").read_text(encoding="utf-8")
    data["system"] = llm.SYSTEM

    page = (ROOT / "src" / "ui" / "web" / "index.html").read_text(encoding="utf-8")
    mark = '<script type="module">'
    assert page.count(mark) == 1
    embedded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/").replace("<!--", "<\\u0021--")
    script = (ROOT / "packaging" / "standalone.js").read_text(encoding="utf-8")
    page = page.replace(mark, f'<script type="application/json" id="offline">{embedded}</script>\n<script>\n{script}</script>\n{mark}')

    args.out.mkdir(parents=True, exist_ok=True)
    html, archive = args.out / f"{NAME}.html", args.out / f"{NAME}.zip"
    html.write_text(page, encoding="utf-8", newline="\n")
    manual = (ROOT / "packaging" / "网页演示说明.txt").read_text(encoding="utf-8")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(html, f"{NAME}/{html.name}")
        z.writestr(f"{NAME}/使用说明.txt", manual.encode("utf-8-sig"))
        for f in sorted(args.samples.iterdir()):
            z.write(f, f"{NAME}/演示样本/{f.name}")
    print(f"{len(data['results'])} results for {len(data['files'])} samples; {html.name} {html.stat().st_size / 1e6:.1f} MB, {archive.name} {archive.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
