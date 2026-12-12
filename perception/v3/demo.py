"""Re-score the original ten tickets and add one seeded, explicitly simulated source."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from perception.paths import DATA_DIR, PROCESSED_DIR, SEED
from perception.fusion.fuse import MODALITIES, load_orders
from perception.schema.validate import check_schema, check_rules
from . import figures
from .risk import assess

NAMES = {"visual": "视觉", "audio": "听觉", "vibration": "振动"}
LIMITATIONS = {
    "spalling": "裂缝分类器无法确认剥落，须核对现场记录",
    "pothole": "裂缝分类器无法确认坑槽，须核对路面记录",
    "joint_damage": "裂缝分类器无法确认伸缩缝损伤，须检查接缝",
    "water_leakage": "无渗水专用检测，风机样本代替泵声，须核查渗水及排水设备",
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def mapping():
    rows = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str).fillna("")
    # No selection by label, model score or resulting risk.
    files = pd.read_csv(PROCESSED_DIR / "audio/test_scores.csv", usecols=["file"]).file
    candidates = sorted(set(files) - set(rows.sample_ref))
    chosen = str(np.random.default_rng(SEED).choice(candidates))
    if not ((rows.order_id == "W008") & (rows.modality == "audio")).any():
        rows.loc[len(rows)] = dict(order_id="W008", facility_id="E1", modality="audio",
                                   dataset="DCASE2020-fan", sample_ref=chosen,
                                   window_start="", window_end="",
                                   note="V3 only: simulated ancillary fan, independent of pavement; seed 42")
    if rows.duplicated(["order_id", "modality"]).any():
        raise ValueError("Duplicate source mapping")
    return rows


def observe(row, sensors, folder):
    m, ref = row.modality, row.sample_ref
    if m == "visual":
        e, payload = sensors.visual(ref, draw=True)
        note = f'裂缝概率 {e["score"]:.2f}，暗纹候选区占比 {e["measure"]:.2%}，可能包含接缝或阴影'
    elif m == "audio":
        machine = ref.split("_id_")[1].split("_")[0]
        e, payload = sensors.sound(ref, machine, draw=True)
        note = f'风机 {machine} 的标准化对数距离 u = {e["measure"]:.2f}，报警参考点 1.00'
    elif m == "vibration":
        data = sensors.hourly.loc[row.window_start:row.window_end]
        result = sensors.vibration(data, draw=True)
        if result is None:
            raise ValueError(f"{row.order_id} lacks a valid vibration window")
        e, payload = result
        note = payload[-1]["note"]
    else:
        raise ValueError(m)
    getattr(figures, m)(payload, folder / (m + ".png"))
    return e, note


def build(sensors, policy, out: Path):
    import jsonschema  # require schema validation even on a clean installation
    rows = mapping()
    rows.to_csv(out / "mapping.csv", index=False)
    orders, trace = [], {}
    for order in load_orders():
        oid = order["order_id"]
        folder = out / "evidence" / oid
        folder.mkdir(parents=True, exist_ok=True)
        evidence = dict.fromkeys(MODALITIES)
        items, refs = {}, {}
        limits = [LIMITATIONS[order["defect_type"]]] if order["defect_type"] in LIMITATIONS else []
        for row in rows[rows.order_id == oid].itertuples():
            if row.facility_id != order["facility_id"]:
                raise ValueError(f"{oid} facility mismatch")
            m = row.modality
            e, note = observe(row, sensors, folder)
            if row.note.startswith("V3 only"):
                note += "。附属风机模拟，不能直接证明路面病害"
            refs[m] = row.sample_ref if m != "vibration" else row.window_start + " / " + row.window_end
            items[m] = e
            evidence[m] = dict(score=e["score"], note=note,
                               figure=f"evidence/{oid}/{m}.png")
        if not items:
            raise ValueError(f"{oid}: no observations; manual review required")
        r = assess(items, policy, limitations=limits)
        export = {k: order[k] for k in ("order_id", "facility_id", "defect_type")}
        export.update(severity=r["severity"], confidence=round(r["confidence"], 2),
                      need_review=r["need_review"], evidence=evidence)
        orders.append(export)
        trace[oid] = dict(**r, description=order["description"], samples=refs, measurements=items)
        print(oid, list(items), round(r["probability"], 3), r["severity"], r["level"], r["need_review"])
    errors = check_schema(orders) + check_rules(orders)
    if errors:
        raise ValueError(errors)
    write_json(out / "work_orders.json", orders)
    write_json(out / "explanations.json", trace)
    write_json(out / "policy.json", vars(policy))
    previous = {o["order_id"]: o for o in json.loads(
        (PROCESSED_DIR / "fusion/work_orders.json").read_text(encoding="utf8"))}
    pd.DataFrame([dict(
        order_id=oid, v2_score=previous[oid]["severity"], probability=r["probability"],
        magnitude=r["degree"], priority=r["severity"], level=r["level"],
        v2_review=previous[oid]["need_review"], review=r["need_review"],
        confidence=r["confidence"], conflict=r["conflict"],
        sources="+".join(r["samples"]), reasons="；".join(r["reasons"]))
        for oid, r in trace.items()]).to_csv(out / "comparison.csv", index=False,
                                            encoding="utf-8-sig", float_format="%.6f")
    return orders, trace
