"""Fuse per-modality evidence into work orders.

Evidence sources, per modality:
    real         perception/data/processed/<modality>/<modality>_evidence.json
    placeholder  perception/fusion/placeholder_evidence.json (mock scores), used only
                 when the real file does not exist yet; notes are prefixed with "[占位]"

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
    that severity 0.5 is the decision point between normal and abnormal;
  * review safety net: an order is also reviewed when any modality claims
    "abnormal" but the fused severity is below 0.5.

Without the calibration file the assumed symmetric reliabilities are used and
the severity is the uncalibrated pignistic probability.
"""

import csv
import json
import math
from dataclasses import dataclass, field

from perception.fusion.ds import Mass, combine_all
from perception.paths import DATA_DIR, PERCEPTION_DIR, PROCESSED_DIR

MODALITIES = ("visual", "audio", "vibration")

# Assumed reliabilities, used only when no calibration file exists (and as the
# "assumed" baseline in the ablation).
DEFAULT_RELIABILITY = {"visual": 0.7, "audio": 0.6, "vibration": 0.8}
RELIABILITY_PATH = PROCESSED_DIR / "fusion" / "reliability.json"

REVIEW_CONFIDENCE = 0.6
DECISION_SEVERITY = 0.5
CLAIM_SCORE = 0.5  # a visual / audio score at or above this counts as an "abnormal" claim
PLACEHOLDER_TAG = "[占位] "


# ----------------------------------------------------------------------------- policy
@dataclass
class FusionPolicy:
    reliability_abnormal: dict[str, float]
    reliability_normal: dict[str, float]
    aligned: bool = True
    platt: tuple[float, float] | None = None  # severity = sigmoid(a * logit(p) + b)
    safety_net: bool = False
    source: str = "assumed"

    @staticmethod
    def symmetric(reliability: dict[str, float], **kwargs) -> "FusionPolicy":
        return FusionPolicy(dict(reliability), dict(reliability), **kwargs)


def claims_abnormal(modality: str, item: dict) -> bool:
    """Whether a single modality, on its own, reports an abnormal state."""
    if modality == "vibration" and "supports_normal" in item:
        return not item["supports_normal"]
    return item["score"] >= CLAIM_SCORE


def calibrate_severity(p: float, platt: tuple[float, float] | None) -> float:
    if platt is None:
        return p
    p = min(max(p, 1e-6), 1 - 1e-6)
    a, b = platt
    return 1.0 / (1.0 + math.exp(-(a * math.log(p / (1 - p)) + b)))


def fuse_evidence(items: dict[str, dict], policy: FusionPolicy) -> dict:
    """Fuse {modality: {"score", optional "supports_normal"}} under a policy."""
    if not items:
        raise ValueError("no evidence to fuse")
    masses = [Mass.from_score(it["score"], policy.reliability_abnormal[m],
                              it.get("supports_normal", True) if policy.aligned else True,
                              policy.reliability_normal[m])
              for m, it in items.items()]
    combined, k = combine_all(masses)
    severity = calibrate_severity(combined.pignistic, policy.platt)
    confidence = (1.0 - k) * (1.0 - combined.theta)
    claimed = [m for m, it in items.items() if claims_abnormal(m, it)]
    safety = policy.safety_net and severity < DECISION_SEVERITY and bool(claimed)
    review = confidence < REVIEW_CONFIDENCE or len(items) == 1 or safety
    return {"pignistic": combined.pignistic, "severity": severity, "confidence": confidence,
            "conflict": k, "ignorance": combined.theta, "belief": combined.belief,
            "plausibility": combined.plausibility, "need_review": review, "safety_net": safety,
            "claimed_abnormal": claimed}


def load_policy() -> FusionPolicy:
    """Calibrated policy if available, else assumed symmetric reliabilities."""
    if not RELIABILITY_PATH.exists():
        return FusionPolicy.symmetric(DEFAULT_RELIABILITY, aligned=True, source="assumed")
    data = json.loads(RELIABILITY_PATH.read_text(encoding="utf-8"))
    mods, pol = data["modalities"], data.get("policy", {})
    if pol.get("class_dependent"):
        r_a = {m: float(mods[m]["reliability_abnormal"]) for m in MODALITIES}
        r_n = {m: float(mods[m]["reliability_normal"]) for m in MODALITIES}
    else:
        r_a = r_n = {m: float(mods[m]["reliability"]) for m in MODALITIES}
    platt = tuple(pol["platt"]) if pol.get("platt") else None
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
    sources: dict = field(default_factory=dict)   # modality -> "real" | "placeholder" | "missing"
    severity: float = 0.0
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
    return evidence, kind


def fuse_order(order: OrderFusion, policy: FusionPolicy) -> OrderFusion:
    present = order.present()
    if not present:
        raise ValueError(f"{order.order_id}: no evidence available from any modality")
    items = {m: {"score": order.evidence[m]["score"], "supports_normal": order.supports_normal.get(m, True)}
             for m in present}
    r = fuse_evidence(items, policy)

    order.pignistic = r["pignistic"]
    order.conflict = r["conflict"]
    order.ignorance = r["ignorance"]
    order.belief = r["belief"]
    order.plausibility = r["plausibility"]
    order.severity = round(r["severity"], 2)
    order.confidence = round(r["confidence"], 2)
    order.need_review = r["need_review"]
    order.safety_net = r["safety_net"]

    weights = {m: policy.reliability_abnormal[m] for m in present}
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
        results.append(fuse_order(order, policy))
    return results, kind
