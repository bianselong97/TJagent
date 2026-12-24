"""Re-run the detectors on individual samples (CPU) for evidence figures, stress tests and uploads.

Without PyTorch the crack classifier runs on NumPy (perception/visual/portable.py).

Scores match the batch scoring scripts; the optional disturbances (image blur, audio
white noise, masked vibration hours) are used only by fusion/stress.py.
"""

import io
import json
import zipfile

import numpy as np
import soundfile as sf
from PIL import ImageFilter

from perception.audio import impact_echo, spectral
from perception.audio.score import score_from_u
from perception.paths import PROCESSED_DIR
from perception.vibration import bearing
from perception.vibration.score import hourly_change, load_hourly, window_evidence
from perception.visual.common import load_image
from perception.visual.dark import dark_regions

try:
    import torch
except ImportError:
    torch = None


class TorchCrackNet:
    def __init__(self):
        from perception.visual.dataset import eval_transform
        from perception.visual.model import load_checkpoint

        torch.set_num_threads(2)
        self.net, self.meta = load_checkpoint(torch.device("cpu"))
        self.transform = eval_transform()

    def predict(self, image):
        """Calibrated crack probability and the Grad-CAM map (256 x 256, not normalised)."""
        with torch.no_grad():
            x = self.transform(image).unsqueeze(0)
            for layer in list(self.net.children())[:-2]:
                x = layer(x)
        x.requires_grad_(True)
        logit = self.net.fc(self.net.avgpool(x).flatten(1)).squeeze()
        grad = torch.autograd.grad(logit, x)[0]
        cam = (x.detach() * grad.mean((2, 3), keepdim=True)).sum(1).relu()
        cam = torch.nn.functional.interpolate(cam[:, None], (256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
        return torch.sigmoid(logit.detach() / self.meta["temperature"]).item(), cam


def crack_net():
    if torch is not None:
        return TorchCrackNet()
    from perception.visual.portable import CrackNet
    return CrackNet()


class Sensors:
    def __init__(self):
        meta = json.loads((PROCESSED_DIR / "audio" / "audio_metrics.json").read_text(encoding="utf-8"))
        if meta["checkpoint"]["architecture"] != "fan_spectral_v2":
            raise RuntimeError("The active audio detector must be the spectral model (audio.versions v2)")
        self.net = crack_net()
        self.meta = self.net.meta
        self.audio = json.loads(spectral.CHECKPOINT.read_text(encoding="utf8"))
        self.echo = json.loads(impact_echo.CHECKPOINT.read_text(encoding="utf-8"))
        self.fan_bearing = json.loads(bearing.CHECKPOINT.read_text(encoding="utf-8"))
        self.hourly, self.modes = load_hourly()
        self.change = hourly_change(self.hourly, self.modes)

    def visual(self, path, *, blur=0, draw=False):
        image = load_image(path)
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=blur))
        return self.score_image(image, draw=draw)

    def score_image(self, image, *, draw=False):
        mask = dark_regions(image)
        score, cam = self.net.predict(image)
        entry = dict(score=round(score, 2), dark_fraction=float(mask.mean()), supports_normal=True)
        if not draw:
            return entry
        return entry, (image, mask, cam / max(float(cam.max()), 1e-8))

    def sound(self, file, machine, *, rng=None, draw=False):
        with zipfile.ZipFile(spectral.ZIP_PATH) as z:
            raw = z.read(file)
        return self.score_sound(raw, machine, rng=rng, draw=draw)

    def score_sound(self, raw, machine, *, rng=None, draw=False):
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

    # fold: specimen or bearing whose recordings were held out; "all" for uploads
    def impact_echo(self, raw, *, fold="all"):
        wave = impact_echo.parse(raw)
        entry = dict(score=round(impact_echo.predict(wave, self.echo, fold), 2), supports_normal=True)
        return entry, (wave, impact_echo.features(wave), self.echo["reference"], entry["score"])

    def bearing(self, raw, *, fold="all"):
        wave = bearing.parse(raw)
        x = bearing.features(wave)
        score, level = bearing.predict(x, self.fan_bearing, fold)
        entry = dict(score=round(score, 2), level_db=round(level, 2), supports_normal=True)
        return entry, (wave, x, self.fan_bearing, fold, entry)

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
