"""Fuse per-modality evidence into work orders.

Evidence sources, per modality:
    real         perception/data/processed/<modality>/<modality>_evidence.json
    placeholder  perception/fusion/placeholder_evidence.json (mock scores), used only
                 when the real file does not exist yet; notes are prefixed with "[占位]"

A modality can come from more than one kind of source. An evidence item names its
source when it is not the default one of the modality (SOURCES):
    audio      fan recording (default) or "impact_echo", hammer tests on concrete
    vibration  modal frequencies of the bridge (default) or "bearing", fan bearings
Each source has its own reliabilities and magnitude; impact echo has no magnitude.

Which modalities an order should have comes from data/mapping.csv; order
metadata (facility, defect type) comes from data/orders.csv, i.e. the
inspection ticket, since the visual model only detects cracks.

The fusion policy comes from data/processed/fusion/reliability.json, written by
fusion/ablation.py using only the calibration half of each modality's test data:

  * class-dependent reliabilities: r_A for a modality's "abnormal" evidence and
    r_N for its "normal" evidence (a crack detector with modest recall is less
    trustworthy when it says "no crack");
  * aligned vibration evidence: with a significant frequency change the
    remaining mass goes to "unknown", not "normal";
  * severity calibration (Platt scaling of the D-S pignistic probability), so
    that severity 0.5 is the decision point between normal and abnormal, with
    separate parameters for orders that include impact echo or a fan bearing;
  * review safety net: an order is also reviewed when any modality claims
    "abnormal" but the fused anomaly probability is below 0.5.

Without the calibration file the assumed symmetric reliabilities are used and
the anomaly probability is the uncalibrated pignistic probability.

Severity separates "how sure" from "how much":

    severity = P x D

P is the calibrated anomaly probability above. D in [0, 1] is the largest
magnitude proxy among the available sources, each divided by an anchor at which
it counts as full magnitude (DEGREE_ANCHORS): dark-structure share of the image
(only when the crack score reaches 0.5), the audio deviation u, and the
temperature-corrected frequency change of the bridge, or the high-frequency level of a
fan bearing above the median healthy one. The anchors are course
demonstration values; no damage-grade labels exist to fit them, so detection
accuracy is not a severity accuracy.

An order is reviewed (assess) when any of these holds: a single source; fusion
confidence below 0.6; a source claims "abnormal" while P < 0.5 (safety net) or
while the rounded severity < 0.5; P >= 0.5 with zero magnitude; or the inspected
defect type is outside what the detectors can recognise (LIMITATIONS).
"""

import csv
import json
import math
from dataclasses import dataclass, field

from perception.fusion.ds import Mass, combine_all
from perception.paths import DATA_DIR, PERCEPTION_DIR, PROCESSED_DIR

MODALITIES = ("visual", "audio", "vibration")
SOURCES = {"visual": "visual", "audio": "audio", "vibration": "vibration",  # source -> modality
           "impact_echo": "audio", "bearing": "vibration"}

# Assumed reliabilities, used only when no calibration file exists (and as the
# "assumed" baseline in the ablation).
DEFAULT_RELIABILITY = {"visual": 0.7, "audio": 0.6, "vibration": 0.8, "impact_echo": 0.6, "bearing": 0.8}
RELIABILITY_PATH = PROCESSED_DIR / "fusion" / "reliability.json"

REVIEW_CONFIDENCE = 0.6
DECISION_SEVERITY = 0.5
CLAIM_SCORE = 0.5  # a visual / audio score at or above this counts as an "abnormal" claim

# Magnitude proxies: evidence key and the value counted as full magnitude (D = 1).
DEGREE_ANCHORS = {"visual": ("dark_fraction", 0.05), "audio": ("u", 2.0), "vibration": ("change_pct", 5.0),
                  "bearing": ("level_db", 20.0)}
MEASURE_KEYS = tuple(key for key, _ in DEGREE_ANCHORS.values())

# Defect types the detectors cannot confirm directly; such orders are always reviewed.
LIMITATIONS = {
    "spalling": "裂缝分类器无法确认剥落，须核对现场记录",
    "pothole": "裂缝分类器无法确认坑槽，须核对路面记录",
    "joint_damage": "裂缝分类器无法确认伸缩缝损伤，须检查接缝",
    "water_leakage": "无渗水专用检测，风机样本代替泵声，须核查渗水及排水设备",
}
PLACEHOLDER_TAG = "[占位] "


# ----------------------------------------------------------------------------- policy
@dataclass
class FusionPolicy:
    reliability_abnormal: dict[str, float]
    reliability_normal: dict[str, float]
    aligned: bool = True
    platt: dict[str, tuple[float, float]] | None = None  # platt_group -> (a, b), severity = sigmoid(a * logit(p) + b)
    safety_net: bool = False
    source: str = "assumed"

    @staticmethod
    def symmetric(reliability: dict[str, float], **kwargs) -> "FusionPolicy":
        return FusionPolicy(dict(reliability), dict(reliability), **kwargs)


def source_of(modality: str, item: dict) -> str:
    return item.get("source", modality)


def claims_abnormal(modality: str, item: dict) -> bool:
    """Whether a single modality, on its own, reports an abnormal state."""
    if source_of(modality, item) == "vibration" and "supports_normal" in item:
        return not item["supports_normal"]
    return item["score"] >= CLAIM_SCORE


def calibrate_severity(p: float, platt: tuple[float, float] | None) -> float:
    if platt is None:
        return p
    p = min(max(p, 1e-6), 1 - 1e-6)
    a, b = platt
    return 1.0 / (1.0 + math.exp(-(a * math.log(p / (1 - p)) + b)))


def platt_group(sources) -> str:
    """Orders with a weaker added source are calibrated separately, so that it does not move the others."""
    return next((s for s in ("impact_echo", "bearing") if s in sources), "base")


def fuse_evidence(items: dict[str, dict], policy: FusionPolicy) -> dict:
    """Fuse {modality: {"score", optional "supports_normal"}} under a policy."""
    if not items:
        raise ValueError("no evidence to fuse")
    masses = [Mass.from_score(it["score"], policy.reliability_abnormal[source_of(m, it)],
                              it.get("supports_normal", True) if policy.aligned else True,
                              policy.reliability_normal[source_of(m, it)])
              for m, it in items.items()]
    combined, k = combine_all(masses)
    group = platt_group([source_of(m, it) for m, it in items.items()])
    probability = calibrate_severity(combined.pignistic, policy.platt and policy.platt[group])
    confidence = (1.0 - k) * (1.0 - combined.theta)
    claimed = [m for m, it in items.items() if claims_abnormal(m, it)]
    safety = policy.safety_net and probability < DECISION_SEVERITY and bool(claimed)
    review = confidence < REVIEW_CONFIDENCE or len(items) == 1 or safety
    return {"pignistic": combined.pignistic, "probability": probability, "confidence": confidence,
            "conflict": k, "ignorance": combined.theta, "belief": combined.belief,
            "plausibility": combined.plausibility, "need_review": review, "safety_net": safety,
            "claimed_abnormal": claimed}


def degree(modality: str, item: dict) -> float | None:
    """Magnitude proxy in [0, 1], or None when the evidence carries no measurement."""
    source = source_of(modality, item)
    if source not in DEGREE_ANCHORS:
        return None
    key, anchor = DEGREE_ANCHORS[source]
    value = item.get(key)
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError(f"{modality}: invalid {key} {value}")
    if source == "visual" and item["score"] < CLAIM_SCORE:
        return 0.0  # dark texture without a crack signal is background
    return min(1.0, max(0.0, value / anchor))


def assess(items: dict[str, dict], policy: FusionPolicy, limitations=()) -> dict:
    """Fuse, then derive severity = P x D and the review reasons."""
    f = fuse_evidence(items, policy)
    p = f["probability"]
    degrees = {m: degree(m, it) for m, it in items.items()}
    known = [d for d in degrees.values() if d is not None]
    reasons = list(limitations)
    if known:
        d = max(known)
        severity = p * d
    else:
        d = None
        severity = p
        reasons.append("缺少程度量，严重度暂按异常概率给出")
    if len(items) == 1:
        reasons.append("仅单一来源，需补充证据")
    if f["confidence"] < REVIEW_CONFIDENCE:
        reasons.append("融合置信度低于 0.60")
    if f["safety_net"]:
        reasons.append("有来源报警，但融合异常概率低于 0.50")
    if round(severity, 2) < DECISION_SEVERITY and any(it["score"] >= CLAIM_SCORE for it in items.values()):
        reasons.append("有来源报警，但严重度低于 0.50，需核查程度")
    if p >= DECISION_SEVERITY and d == 0:
        reasons.append("异常信号缺少有效程度量，优先核查")
    return {**f, "degrees": degrees, "degree": d, "severity": severity,
            "need_review": bool(reasons), "reasons": reasons}


def load_policy() -> FusionPolicy:
    """Calibrated policy if available, else assumed symmetric reliabilities."""
    if not RELIABILITY_PATH.exists():
        return FusionPolicy.symmetric(DEFAULT_RELIABILITY, aligned=True, source="assumed")
    data = json.loads(RELIABILITY_PATH.read_text(encoding="utf-8"))
    mods, pol = data["modalities"], data.get("policy", {})
    if pol.get("class_dependent"):
        r_a = {s: float(mods[s]["reliability_abnormal"]) for s in SOURCES}
        r_n = {s: float(mods[s]["reliability_normal"]) for s in SOURCES}
    else:
        r_a = r_n = {s: float(mods[s]["reliability"]) for s in SOURCES}
    platt = {g: tuple(ab) for g, ab in pol["platt"].items()} if pol.get("platt") else None
    return FusionPolicy(r_a, r_n, aligned=pol.get("aligned", True), platt=platt,
                        safety_net=pol.get("safety_net", False), source="calibrated")


# ----------------------------------------------------------------------------- orders
@dataclass
class OrderFusion:
    order_id: str
    facility_id: str
    defect_type: str
    evidence: dict = field(default_factory=dict)  # modality -> {"score", "note"} | None
    supports_normal: dict = field(default_factory=dict)  # modality -> bool
    measures: dict = field(default_factory=dict)  # modality -> {measure key: value}
    detectors: dict = field(default_factory=dict)  # modality -> source (SOURCES), when not the default one
    sources: dict = field(default_factory=dict)   # modality -> "real" | "placeholder" | "missing"
    severity: float = 0.0       # P x D, rounded as exported
    probability: float = 0.0    # calibrated anomaly probability P
    degree: float | None = None  # magnitude proxy D
    degrees: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    pignistic: float = 0.0
    confidence: float = 0.0
    need_review: bool = False
    safety_net: bool = False
    conflict: float = 0.0
    ignorance: float = 0.0
    belief: float = 0.0
    plausibility: float = 0.0
    weighted_avg: float = 0.0

    def present(self) -> list[str]:
        return [m for m in MODALITIES if self.evidence.get(m) is not None]

    def item(self, m: str) -> dict:
        """Everything the fusion rules need to know about one modality."""
        return {"score": self.evidence[m]["score"], "source": self.detectors.get(m, m),
                "supports_normal": self.supports_normal.get(m, True), **self.measures.get(m, {})}

    def to_output(self) -> dict:
        return {
            "order_id": self.order_id,
            "facility_id": self.facility_id,
            "defect_type": self.defect_type,
            "severity": self.severity,
            "confidence": self.confidence,
            "evidence": {m: self.evidence.get(m) for m in MODALITIES},
            "need_review": self.need_review,
        }


def load_orders() -> list[dict]:
    with open(DATA_DIR / "orders.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def expected_modalities() -> dict[str, set[str]]:
    expected: dict[str, set[str]] = {}
    with open(DATA_DIR / "mapping.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            expected.setdefault(row["order_id"], set()).add(row["modality"])
    return expected


def load_evidence() -> tuple[dict[str, dict], dict[str, str]]:
    """Return evidence per modality and whether each modality is real or placeholder."""
    placeholder = json.loads((PERCEPTION_DIR / "fusion" / "placeholder_evidence.json").read_text(encoding="utf-8"))
    evidence, kind = {}, {}
    for m in MODALITIES:
        real = PROCESSED_DIR / m / f"{m}_evidence.json"
        if real.exists():
            evidence[m] = json.loads(real.read_text(encoding="utf-8"))
            kind[m] = "real"
        else:
            evidence[m] = {
                oid: {"score": ev["score"], "note": PLACEHOLDER_TAG + ev["note"]}
                for oid, ev in placeholder.get(m, {}).items()
            }
            kind[m] = "placeholder"
        for source, modality in SOURCES.items():
            extra = PROCESSED_DIR / m / f"{source}_evidence.json"
            if modality == m and source != m and extra.exists():
                items = json.loads(extra.read_text(encoding="utf-8"))
                evidence[m] |= {oid: {**ev, "source": source} for oid, ev in items.items()}
    return evidence, kind


def fuse_order(order: OrderFusion, policy: FusionPolicy) -> OrderFusion:
    present = order.present()
    if not present:
        raise ValueError(f"{order.order_id}: no evidence available from any modality")
    items = {m: order.item(m) for m in present}
    limits = [LIMITATIONS[order.defect_type]] if order.defect_type in LIMITATIONS else []
    r = assess(items, policy, limits)

    order.pignistic = r["pignistic"]
    order.conflict = r["conflict"]
    order.ignorance = r["ignorance"]
    order.belief = r["belief"]
    order.plausibility = r["plausibility"]
    order.severity = round(r["severity"], 2)
    order.probability = r["probability"]
    order.degree = r["degree"]
    order.degrees = r["degrees"]
    order.reasons = r["reasons"]
    order.confidence = round(r["confidence"], 2)
    order.need_review = r["need_review"]
    order.safety_net = r["safety_net"]

    weights = {m: policy.reliability_abnormal[source_of(m, items[m])] for m in present}
    order.weighted_avg = sum(weights[m] * order.evidence[m]["score"] for m in present) / sum(weights.values())
    return order


def fuse_all() -> tuple[list[OrderFusion], dict[str, str]]:
    evidence, kind = load_evidence()
    policy = load_policy()
    expected = expected_modalities()
    results = []
    for row in load_orders():
        oid = row["order_id"]
        order = OrderFusion(oid, row["facility_id"], row["defect_type"])
        for m in MODALITIES:
            if m not in expected.get(oid, set()):
                order.evidence[m], order.sources[m] = None, "not_mapped"
                continue
            ev = evidence[m].get(oid)
            order.evidence[m] = None if ev is None else {"score": float(ev["score"]), "note": ev["note"]}
            order.sources[m] = kind[m] if ev is not None else "missing"
            if ev is not None and m == "vibration" and "change_pct" in ev:
                order.supports_normal[m] = ev["change_pct"] == 0.0
            if ev is not None:
                order.detectors[m] = source_of(m, ev)
                order.measures[m] = {k: float(ev[k]) for k in MEASURE_KEYS if k in ev}
        results.append(fuse_order(order, policy))
    return results, kind
