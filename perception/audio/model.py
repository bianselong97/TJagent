"""Dense autoencoder from the DCASE 2020 Task 2 baseline, plus helpers.

Input vectors are 5 consecutive log-mel frames (5 x 128 = 640 values). The
anomaly score of a clip is the mean squared reconstruction error over all of
its frame windows.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from perception.paths import CHECKPOINT_DIR

N_MELS = 128
CONTEXT = 5
INPUT_DIM = N_MELS * CONTEXT

WEIGHTS_PATH = CHECKPOINT_DIR / "audio_autoencoder.pt"
META_PATH = CHECKPOINT_DIR / "audio_autoencoder.json"


def _block(i: int, o: int) -> list[nn.Module]:
    return [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU()]


class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int = INPUT_DIM, hidden: int = 128, bottleneck: int = 8):
        super().__init__()
        enc = _block(input_dim, hidden) + _block(hidden, hidden) + _block(hidden, hidden) + _block(hidden, hidden)
        dec = _block(bottleneck, hidden) + _block(hidden, hidden) + _block(hidden, hidden) + _block(hidden, hidden)
        self.net = nn.Sequential(*enc, *_block(hidden, bottleneck), *dec, nn.Linear(hidden, input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def clip_windows(logmel: torch.Tensor) -> torch.Tensor:
    """(128, T) -> (T - CONTEXT + 1, 640): stacked 5-frame windows, frame-major."""
    w = logmel.unfold(dimension=1, size=CONTEXT, step=1)  # (128, W, 5)
    return w.permute(1, 2, 0).reshape(w.shape[1], INPUT_DIM)


@torch.no_grad()
def clip_errors(model: nn.Module, features: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    """Mean reconstruction MSE per clip for an array (clips, 128, T)."""
    model.eval()
    out = []
    for start in range(0, len(features), batch):
        x = torch.from_numpy(features[start:start + batch].astype(np.float32)).to(device)
        windows = torch.stack([clip_windows(c) for c in x])  # (B, W, 640)
        b, w, d = windows.shape
        recon = model(windows.reshape(b * w, d)).reshape(b, w, d)
        out.append(((recon - windows) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy()


def save_checkpoint(model: nn.Module, meta: dict) -> None:
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_checkpoint(device: torch.device, weights_path: Path = WEIGHTS_PATH,
                    meta_path: Path = META_PATH) -> tuple[nn.Module, dict]:
    if not weights_path.exists():
        raise FileNotFoundError(f"{weights_path} not found. Train first: python -m perception.audio.train")
    model = AutoEncoder()
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return model.to(device).eval(), json.loads(meta_path.read_text(encoding="utf-8"))
