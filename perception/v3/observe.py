"""Recompute measurements and scores from local sensor samples, with CPU inference."""
import io
import json
import zipfile

import numpy as np
import soundfile as sf
import torch
from PIL import ImageFilter

from perception.audio import spectral
from perception.audio.score import score_from_u
from perception.visual.dataset import eval_transform, load_image
from perception.visual.model import load_checkpoint
from perception.vibration.score import load_hourly, hourly_change, window_evidence
from .risk import dark_regions


class Sensors:
    def __init__(self):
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
        mask = dark_regions(image)
        with torch.no_grad():
            x = self.transform(image).unsqueeze(0)
            for layer in list(self.net.children())[:-2]:
                x = layer(x)
        x.requires_grad_(True)
        logit = self.net.fc(self.net.avgpool(x).flatten(1)).squeeze()
        score = torch.sigmoid(logit.detach() / self.meta["temperature"]).item()
        entry = dict(score=round(score, 2), measure=float(mask.mean()), supports_normal=True)
        if not draw:
            return entry
        grad = torch.autograd.grad(logit, x)[0]
        cam = (x.detach() * grad.mean((2, 3), keepdim=True)).sum(1).relu()
        cam = torch.nn.functional.interpolate(cam[:, None], (256, 256), mode="bilinear",
                                              align_corners=False)[0, 0].numpy()
        return entry, (image, mask, cam / max(float(cam.max()), 1e-8))

    def sound(self, file, machine, *, rng=None, draw=False):
        with zipfile.ZipFile(spectral.ZIP_PATH) as z:
            raw = z.read(file)
        wave, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if rng is not None:
            noise = rng.normal(size=len(wave))
            wave += noise * np.sqrt(np.mean(wave**2) / (10 * np.mean(noise**2)))  # 10 dB
        spec = spectral.spectrum(wave, sr)
        _, u = spectral.predict(spec[None], [machine], self.audio)
        entry = dict(score=round(float(score_from_u(u)[0]), 2), measure=float(u[0]),
                     supports_normal=True)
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
        entry = dict(score=ev["score"], measure=ev["change_pct"],
                     supports_normal=ev["change_pct"] == 0)
        if not draw:
            return entry
        return entry, (group, self.modes, values, ev)
