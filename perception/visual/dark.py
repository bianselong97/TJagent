"""Dark-structure share of an SDNET crop, the visual magnitude proxy for severity.

Connected dark structures are found with a morphological closing on the smoothed
grey image. Shadows and joints also respond, and the share is not a crack width.
"""

import numpy as np
from scipy import ndimage

from perception.visual.dataset import load_image


def dark_regions(image) -> np.ndarray:
    """Boolean 256x256 mask of connected dark structures larger than 80 pixels."""
    x = np.asarray(image.convert("L").resize((256, 256)), dtype=float) / 255
    x = ndimage.gaussian_filter(x, 1)
    d = ndimage.grey_closing(x, size=(13, 13)) - x
    med = np.median(d)
    threshold = max(.06, med + 4 * 1.4826 * np.median(abs(d - med)))
    labels, _ = ndimage.label(d > threshold, structure=np.ones((3, 3)))
    return (labels > 0) & (np.bincount(labels.ravel())[labels] > 80)


def dark_fraction(rel_path: str) -> float:
    return float(dark_regions(load_image(rel_path)).mean())
