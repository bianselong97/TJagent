"""Re-run the three detectors on individual samples (CPU) for evidence figures and stress tests.

Scores match the batch scoring scripts; the optional disturbances (image blur, audio
white noise, masked vibration hours) are used only by fusion/stress.py.
"""

import io
import json
import zipfile

import numpy as np
import soundfile as sf
import torch
from PIL import ImageFilter
from scipy import ndimage

from perception.audio import spectral
from perception.audio.score import score_from_u
from perception.paths import PROCESSED_DIR
from perception.vibration.score import hourly_change, load_hourly, window_evidence
from perception.visual.dataset import eval_transform, load_image
from perception.visual.model import load_checkpoint


def dark_regions(image):
    """Connected dark structures on an SDNET crop, shown next to Grad-CAM.

    Display aid only: shadows and joints also respond, and it does not measure crack width.
    """
    x = np.asarray(image.convert("L").resize((256, 256)), dtype=float) / 255
    x = ndimage.gaussian_filter(x, 1)
    d = ndimage.grey_closing(x, size=(13, 13)) - x
    med = np.median(d)
    threshold = max(.06, med + 4 * 1.4826 * np.median(abs(d - med)))
    labels, _ = ndimage.label(d > threshold, structure=np.ones((3, 3)))
    return (labels > 0) & (np.bincount(labels.ravel())[labels] > 80)


class Sensors:
    def __init__(self):
        meta = json.loads((PROCESSED_DIR / "audio" / "audio_metrics.json").read_text(encoding="utf-8"))
        if meta["checkpoint"]["architecture"] != "fan_spectral_v2":
            raise RuntimeError("The active audio detector must be the spectral model (audio.versions v2)")
        torch.set_num_threads(2)
        self.net, self.meta = load_checkpoint(torch.device("cpu"))
        self.transform = eval_transform()
        self.audio = json.loads(spectral.CHECKPOINT.read_text(encoding="utf8"))
        self.hourly, self.modes = load_hourly()
        self.change = hourly_change(self.hourly, self.modes)

    def visual(self, path, *, blur=0, draw=False):
        image = load_image(path)
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=blur))
        with torch.no_grad():
            x = self.transform(image).unsqueeze(0)
            for layer in list(self.net.children())[:-2]:
                x = layer(x)
        x.requires_grad_(True)
        logit = self.net.fc(self.net.avgpool(x).flatten(1)).squeeze()
        score = torch.sigmoid(logit.detach() / self.meta["temperature"]).item()
        entry = dict(score=round(score, 2), supports_normal=True)
        if not draw:
            return entry
        grad = torch.autograd.grad(logit, x)[0]
        cam = (x.detach() * grad.mean((2, 3), keepdim=True)).sum(1).relu()
        cam = torch.nn.functional.interpolate(cam[:, None], (256, 256), mode="bilinear",
                                              align_corners=False)[0, 0].numpy()
        return entry, (image, dark_regions(image), cam / max(float(cam.max()), 1e-8))

    def sound(self, file, machine, *, rng=None, draw=False):
        with zipfile.ZipFile(spectral.ZIP_PATH) as z:
            raw = z.read(file)
        wave, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if rng is not None:
            noise = rng.normal(size=len(wave))
            wave += noise * np.sqrt(np.mean(wave**2) / (10 * np.mean(noise**2)))  # 10 dB SNR
        spec = spectral.spectrum(wave, sr)
        _, u = spectral.predict(spec[None], [machine], self.audio)
        entry = dict(score=round(float(score_from_u(u)[0]), 2), u=float(u[0]), supports_normal=True)
        if not draw:
            return entry
        return entry, (raw, wave, sr, spec, self.audio["machines"][machine])

    def vibration(self, group, *, remove=0, draw=False):
        values = self.change.loc[group.index].copy()
        if remove:
            values.iloc[:remove] = np.nan
        ev = window_evidence(group, self.modes, values)
        if ev is None:
            return None
        entry = dict(score=ev["score"], change_pct=ev["change_pct"],
                     supports_normal=ev["change_pct"] == 0)
        if not draw:
            return entry
        return entry, (group, self.modes, values, ev)
