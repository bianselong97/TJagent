"""Score uploaded files and turn them into work orders.

Uploads run through the same detectors, fusion policy and severity rules as
python -m perception.run. Supported files:

    image  (.jpg .jpeg .png .bmp)  concrete surface -> crack classifier
    sound  (.wav)                  10 s, 16 kHz, mono fan recording -> fan detector
    table  (.csv)                  hourly modal frequencies of the bridge, columns
                                   timestamp, t_air_c, f3_hz, f5_hz, f6_hz, f9_hz, f13_hz;
                                   the last 24 hours are scored, earlier rows only
                                   provide the temperature history
    text   (.txt)                  impact-echo recording on concrete, time and amplitude,
                                   2000 rows at 200 kHz -> hidden-defect detector
    MATLAB (.mat)                  10 s fan bearing vibration at 42 kHz, accelerometer in
                                   the first column -> bearing detector

Only evidence about the same object is fused. Files attached to an existing order
add a source or replace the one of the same modality. Without an order, an image, an
impact-echo recording and a bridge vibration table form one crack order; a fan recording
and a bearing recording form one fan order.
The detectors cannot tell that an image or a recording is out of their scope.
"""

import base64
import binascii
import io
import json
import math
import re
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf
from PIL import Image, ImageOps, UnidentifiedImageError

from perception.audio.features import SAMPLE_RATE
from perception.audio.impact_echo import describe as describe_echo
from perception.audio.score import describe as describe_sound
from perception.evidence import figures
from perception.evidence.sensors import Sensors
from perception.fusion.compare import load_reference, summarise
from perception.fusion.fuse import MEASURE_KEYS, MODALITIES, SOURCES, OrderFusion, claims_abnormal, fuse_all, fuse_order, load_policy
from perception.paths import PROCESSED_DIR
from perception.vibration.bearing import describe as describe_bearing
from perception.vibration.score import hourly_change, window_evidence
from perception.vibration.temperature import TemperatureModel, deviation_index, frost_flag, smoothed_temperature
from perception.visual.common import describe as describe_crack

KINDS = {".jpg": "visual", ".jpeg": "visual", ".png": "visual", ".bmp": "visual", ".wav": "audio", ".csv": "vibration",
         ".txt": "impact_echo", ".mat": "bearing"}  # file type -> evidence source
SURFACE = {"T1": "wall", "B1": "deck", "B2": "deck", "E1": "pavement"}
BRIDGES = ("B1", "B2", "E1")
FAN_FACILITIES = ("T1",)
DEFECTS = ("crack", "spalling", "pothole", "joint_damage", "water_leakage", "equipment_noise")
FAN_DEFECTS = ("equipment_noise", "water_leakage")  # the fan recordings stand in for the pump
FAN_SOURCES = ("audio", "bearing")
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 50_000_000
CROP_SIZE = 256  # side of the training images
CLIP_SECONDS = 10
WINDOW = pd.Timedelta(hours=24)
MAX_HOURS = 24 * 31


class UploadError(ValueError):
    """The upload cannot be used. The message is shown to the user."""


def kind_of(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in KINDS:
        raise UploadError(f"不支持 {name} 的格式。可以上传 jpg、png、bmp、wav、csv、txt 和 mat 文件。")
    return KINDS[suffix]


def check_scope(source: str, facility: str, defect: str) -> None:
    """Refuse evidence that cannot describe the inspected object."""
    if source == "visual" and defect == "equipment_noise":
        raise UploadError("裂缝图像不能作为风机异响的证据，两者不是同一个对象。请单独上传图像。")
    if source == "audio" and (facility not in FAN_FACILITIES or defect not in FAN_DEFECTS):
        raise UploadError("声音模型只识别隧道风机，不能作为这张工单的证据。")
    if source == "bearing" and (facility not in FAN_FACILITIES or defect not in FAN_DEFECTS):
        raise UploadError("轴承振动只能作为隧道风机的证据，不能用于这张工单。")
    if source == "vibration" and facility not in BRIDGES:
        raise UploadError("桥梁振动模型只适用于桥梁和高架，不能用于隧道。")
    if source == "impact_echo" and defect in FAN_DEFECTS:
        raise UploadError("敲击回波检测混凝土内部，不能作为这张工单的证据。")


def decode(item) -> tuple[str, bytes]:
    name = item.get("name") if isinstance(item, dict) else None
    if not isinstance(name, str) or not isinstance(item.get("data"), str):
        raise UploadError("上传内容的格式不正确。")
    name = Path(name.replace("\\", "/")).name[:120]
    try:
        raw = base64.b64decode(item["data"], validate=True)
    except (binascii.Error, ValueError):
        raise UploadError(f"{name} 的内容无法读取。") from None
    if not raw:
        raise UploadError(f"{name} 是空文件。")
    if len(raw) > MAX_FILE_BYTES:
        raise UploadError(f"{name} 超过 {MAX_FILE_BYTES // 1024 ** 2} MB。")
    return name, raw


def order_state(order: OrderFusion) -> dict:
    """What has to be kept to fuse the order again with another source."""
    return {m: {**order.evidence[m], "source": order.detectors.get(m, m), "measures": order.measures.get(m, {}),
                "supports_normal": order.supports_normal.get(m, True)} for m in order.present()}


def read_state(state) -> dict:
    """Validate the evidence state sent back by the page."""
    out = {}
    try:
        for m, s in state.items():
            score, measures = float(s["score"]), {k: float(v) for k, v in s["measures"].items()}
            source = s.get("source", m)
            if m not in MODALITIES or SOURCES.get(source) != m or not 0 <= score <= 1 or not set(measures) <= set(MEASURE_KEYS) \
                    or not all(math.isfinite(v) for v in measures.values()):
                raise ValueError(m)
            out[m] = {"score": score, "note": str(s["note"]), "source": source, "measures": measures,
                      "supports_normal": bool(s["supports_normal"])}
    except (AttributeError, KeyError, TypeError, ValueError):
        raise UploadError("工单的已有证据不完整，不能补充新来源。") from None
    return out


class Assessor:
    """Detectors and fusion policy, loaded once."""

    def __init__(self):
        self.sensors = Sensors()
        self.policy = load_policy()
        self.reference = load_reference()
        self.base = {o.order_id: o for o in fuse_all()[0]}
        coefficients = json.loads((PROCESSED_DIR / "vibration" / "temperature_model.json").read_text(encoding="utf-8"))["modes"]
        self.temperature = TemperatureModel(list(coefficients), *(
            {m: c[key] for m, c in coefficients.items()} for key in ("intercept_hz", "slope_hz_per_c", "sigma_hz")))

    # ------------------------------------------------------------- one file -> evidence
    def visual(self, name: str, raw: bytes, facility: str, fan) -> tuple[dict, tuple, list[str]]:
        try:
            with Image.open(io.BytesIO(raw)) as source:
                width, height = source.size
                if width * height > MAX_PIXELS:
                    raise UploadError(f"{name} 的像素过多，请缩小到 5000 万像素以内。")
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
            raise UploadError(f"{name} 不是可以读取的图像。") from None
        entry, (_, mask, cam) = self.sensors.score_image(image, draw=True)
        warnings = []
        if max(width, height) > 2 * CROP_SIZE or max(width, height) > 1.5 * min(width, height):
            warnings.append(f"{name} 为 {width}×{height}，模型按 {CROP_SIZE}×{CROP_SIZE} 的近景图训练。"
                            "整图缩放后细裂缝可能漏检，建议裁出裂缝附近再上传。")
        item = {"score": entry["score"], "supports_normal": True, "measures": {"dark_fraction": entry["dark_fraction"]},
                "note": describe_crack(entry["score"], self.sensors.meta["threshold"], SURFACE[facility])}
        return item, (image.resize((CROP_SIZE, CROP_SIZE)), mask, cam), warnings

    def audio(self, name: str, raw: bytes, facility: str, fan) -> tuple[dict, tuple, list[str]]:
        if fan not in self.sensors.audio["machines"]:
            raise UploadError("请选择这段录音对应的风机编号：" + "、".join(self.sensors.audio["machines"]) + "。")
        try:
            info = sf.info(io.BytesIO(raw))
        except sf.LibsndfileError:
            raise UploadError(f"{name} 不是可以读取的 WAV 录音。") from None
        if (info.samplerate, info.channels, info.frames) != (SAMPLE_RATE, 1, CLIP_SECONDS * SAMPLE_RATE):
            raise UploadError(f"录音需要是 {CLIP_SECONDS} 秒、{SAMPLE_RATE // 1000} kHz、单声道。{name} 为 "
                              f"{info.duration:.1f} 秒、{info.samplerate / 1000:g} kHz、{info.channels} 声道。")
        entry, payload = self.sensors.score_sound(raw, fan, draw=True)
        item = {"score": entry["score"], "supports_normal": True, "measures": {"u": entry["u"]},
                "note": describe_sound(entry["u"], "v2")}
        return item, payload, []

    def impact_echo(self, name: str, raw: bytes, facility: str, fan) -> tuple[dict, tuple, list[str]]:
        try:
            entry, payload = self.sensors.impact_echo(raw)
        except ValueError:
            raise UploadError(f"{name} 不是可以使用的敲击回波记录。需要两列数字（时间、振幅），200 kHz，共 2000 行。") from None
        return {"score": entry["score"], "supports_normal": True, "measures": {}, "note": describe_echo(entry["score"])}, payload, []

    def bearing(self, name: str, raw: bytes, facility: str, fan) -> tuple[dict, tuple, list[str]]:
        try:
            entry, payload = self.sensors.bearing(raw)
        except ValueError:
            raise UploadError(f"{name} 不是可以使用的轴承振动记录。需要 10 秒、42 kHz 的 MAT 文件，第一列为加速度。") from None
        return {"score": entry["score"], "supports_normal": True, "measures": {"level_db": entry["level_db"]},
                "note": describe_bearing(entry["score"], entry["level_db"])}, payload, []

    def vibration(self, name: str, raw: bytes, facility: str, fan) -> tuple[dict, tuple, list[str]]:
        modes = self.temperature.modes
        columns = ["timestamp", "t_air_c", *modes]
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", encoding_errors="replace")
        except (ValueError, pd.errors.ParserError):
            raise UploadError(f"{name} 不是可以读取的 CSV 表格。") from None
        if missing := [c for c in columns if c not in df.columns]:
            raise UploadError(f"{name} 缺少列：{'、'.join(missing)}。")
        try:
            df = df[columns].assign(timestamp=pd.to_datetime(df["timestamp"])).set_index("timestamp").astype(float)
        except (TypeError, ValueError):
            raise UploadError(f"{name} 中有无法识别的时间或数值。") from None
        if df.index.hasnans or df.index.has_duplicates or df.index.tz is not None:
            raise UploadError(f"{name} 的时间列不能有空值、重复值或时区。")
        df = df.sort_index()
        if not len(df) or len(df) > MAX_HOURS or df.index[-1] - df.index[0] < WINDOW - pd.Timedelta(hours=1):
            raise UploadError(f"{name} 需要连续记录至少 24 小时，最多 31 天，每小时一行。")
        if (df.index.to_series().diff().dropna() < pd.Timedelta(hours=1)).any():
            raise UploadError(f"{name} 需要每小时一行。")

        df["t_air_6h"], df["frost"] = smoothed_temperature(df["t_air_c"]), frost_flag(df["t_air_c"])
        normal = ~df["frost"]
        predicted = self.temperature.predict(df["t_air_6h"])
        residual = self.temperature.residuals(df, df["t_air_6h"]).where(normal)
        z = self.temperature.zscores(df, df["t_air_6h"]).where(normal)
        for m in modes:
            df[f"pct_{m}"], df[f"z_{m}"] = residual[m] / predicted[m] * 100, z[m]
        df["deviation_index"] = deviation_index(z)
        window = df[df.index > df.index[-1] - WINDOW]
        change = hourly_change(window, modes)
        ev = window_evidence(window, modes, change)
        if ev is None:
            raise UploadError(f"{name} 最后 24 小时内有效数据不足 6 小时，或霜冻时段过半，无法判断。")
        item = {"score": ev["score"], "note": ev["note"], "measures": {"change_pct": ev["change_pct"]},
                "supports_normal": ev["change_pct"] == 0}
        return item, (window, modes, change, ev), []

    # ------------------------------------------------------------- files -> orders
    def plan(self, kinds: list[str], facility: str, order: dict | None, next_id: int) -> list[dict]:
        """Which orders the files belong to: [{"order": OrderFusion, "kinds", "updated"}]."""
        if len(set(kinds)) < len(kinds) or (order is not None and len({SOURCES[k] for k in kinds}) < len(kinds)):
            raise UploadError("同一类文件一次只能上传一个，请分开上传。")
        if order is not None:
            oid, defect, state = order.get("order_id"), order.get("defect_type"), order.get("state")
            if state is None and not order.get("imported") and (known := self.base.get(oid)) is not None:
                state, facility, defect = order_state(known), known.facility_id, known.defect_type
            if not isinstance(oid, str) or not re.fullmatch(r"W\d{3}", oid) or facility not in SURFACE or defect not in DEFECTS:
                raise UploadError("没有找到要补充的工单。")
            if state is None:
                raise UploadError(f"{oid} 来自导入的文件，没有程度测量值，不能直接补充证据。请新建工单。")
            target = OrderFusion(oid, facility, defect)
            for s in read_state(state).values():
                self.attach(target, s["source"], s)
            groups = [{"order": target, "kinds": kinds, "updated": True}]
        else:
            if facility not in SURFACE:
                raise UploadError("请先说明这些文件属于哪处设施。")
            structure, fan = [k for k in kinds if k not in FAN_SOURCES], [k for k in kinds if k in FAN_SOURCES]
            if structure and "visual" not in structure:
                for k in structure:
                    check_scope(k, facility, "crack")
                raise UploadError("桥梁振动和敲击回波不能单独新建工单。请和裂缝图像一起上传，或补充到已有的工单。")
            groups = []
            for members, defect in ((structure, "crack"), (fan, "equipment_noise")):
                if members:
                    number = next_id + len(groups)
                    if not 1 <= number <= 999:
                        raise UploadError("工单编号已用完。")
                    groups.append({"order": OrderFusion(f"W{number:03d}", facility, defect), "kinds": members, "updated": False})
        for g in groups:
            for m in g["kinds"]:
                check_scope(m, g["order"].facility_id, g["order"].defect_type)
        return groups

    @staticmethod
    def attach(order: OrderFusion, source: str, item: dict) -> None:
        modality = SOURCES[source]
        order.detectors[modality] = source
        order.evidence[modality] = {"score": item["score"], "note": item["note"]}
        order.measures[modality] = item["measures"]
        order.supports_normal[modality] = item["supports_normal"]

    def perceive(self, request: dict) -> list[dict]:
        files = request.get("files")
        if not isinstance(files, list) or not files:
            raise UploadError("没有收到文件。")
        names = [decode(f) for f in files]
        kinds = [kind_of(name) for name, _ in names]
        order, next_id = request.get("order"), request.get("next_id", 1)
        if not isinstance(next_id, int) or not (order is None or isinstance(order, dict)):
            raise UploadError("上传内容的格式不正确。")
        facility = order.get("facility_id") if order else request.get("facility")
        groups = self.plan(kinds, facility, order, next_id)
        loaded = dict(zip(kinds, names))

        out = []
        with tempfile.TemporaryDirectory() as folder:
            for g in groups:
                target, warnings, drawn = g["order"], [], {}
                replaced = [SOURCES[k] for k in g["kinds"] if SOURCES[k] in target.present()]
                for k in g["kinds"]:
                    item, payload, notes = getattr(self, k)(*loaded[k], target.facility_id, request.get("fan"))
                    path = Path(folder) / f"{target.order_id}_{k}.png"
                    getattr(figures, k)(payload, path)
                    drawn[SOURCES[k]] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
                    warnings += notes
                    self.attach(target, k, item)
                for m in MODALITIES:
                    target.evidence.setdefault(m, None)
                fuse_order(target, self.policy)
                out.append(self.result(target, g["updated"], replaced, warnings, drawn))
        return out

    def result(self, o: OrderFusion, updated: bool, replaced: list[str], warnings: list[str], drawn: dict) -> dict:
        items = {m: o.item(m) for m in o.present()}
        return {
            "record": o.to_output(),
            "summary": summarise(o.order_id, items, o.probability, o.degrees, o.severity, o.confidence, self.reference),
            "reasons": o.reasons, "conflict": round(o.conflict, 2), "state": order_state(o),
            "abnormal": o.probability >= 0.5 or any(claims_abnormal(m, it) for m, it in items.items()),
            "updated": updated, "replaced": replaced, "warnings": warnings, "figures": drawn,
        }
