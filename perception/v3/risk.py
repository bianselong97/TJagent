"""Separate detection from scheduling. These are classroom proxies, not damage labels."""

import math
import numpy as np
from scipy import ndimage

from perception.fusion.fuse import REVIEW_CONFIDENCE, fuse_evidence
from perception.schema.validate import severity_level

# Explicit demonstration anchors, not estimated engineering limits.
DARK_SHARE = 0.05
AUDIO_U = 2.0
CHANGE_PCT = 5.0


def dark_regions(image):
    """Find connected dark structures on SDNET crops. Shadows/joints can also respond."""
    x = np.asarray(image.convert("L").resize((256, 256)), dtype=float) / 255
    x = ndimage.gaussian_filter(x, 1)
    d = ndimage.grey_closing(x, size=(13, 13)) - x
    med = np.median(d)
    threshold = max(.06, med + 4 * 1.4826 * np.median(abs(d - med)))
    labels, _ = ndimage.label(d > threshold, structure=np.ones((3, 3)))
    return (labels > 0) & (np.bincount(labels.ravel())[labels] > 80)


def intensity(modality, score, measurement):
    if not math.isfinite(measurement):
        raise ValueError("Missing magnitude; manual inspection required")
    if modality == "visual":
        # Ignore background texture without a positive crack signal.
        value = measurement / DARK_SHARE if score >= .5 else 0.
    elif modality == "audio":
        value = measurement / AUDIO_U
    elif modality == "vibration":
        value = measurement / CHANGE_PCT
    else:
        raise ValueError(modality)
    return min(1., max(0., value))


def assess(items, policy, *, limitations=()):
    """Measurements: dark area fraction, standardized log distance u, frequency change %."""
    if not items:
        return dict(probability=None, severity=None, level="unknown", confidence=None,
                    conflict=None, need_review=True, reasons=["全部证据缺失，暂停自动分级"])
    f = fuse_evidence(items, policy)
    degrees = {m: intensity(m, e["score"], e["measure"]) for m, e in items.items()}
    p = f["severity"]  # original calibrated BetP, before rounding
    degree = max(degrees.values())
    risk = round(p * degree, 2)
    reasons = list(limitations)
    if len(items) == 1:
        reasons.append("仅单一来源，需补充证据")
    if f["confidence"] < REVIEW_CONFIDENCE:
        reasons.append("融合置信度低于 0.60")
    if f["safety_net"]:
        reasons.append("单源报警与融合判断不一致")
    if risk < .5 and any(e["score"] >= .5 for e in items.values()):
        reasons.append("已有单源报警，排班分低于 0.50，需核查程度")
    if p >= .5 and degree == 0:
        reasons.append("异常信号缺少有效程度量，优先核查")
    return dict(probability=p, severity=risk, level=severity_level(risk),
                degrees=degrees, degree=degree, confidence=f["confidence"],
                conflict=f["conflict"], ignorance=f["ignorance"], betp=f["pignistic"],
                need_review=bool(reasons), reasons=reasons)
