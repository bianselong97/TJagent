"""ResNet18 crack classifier with a single logit output, plus checkpoint I/O."""

import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from perception.paths import CHECKPOINT_DIR

WEIGHTS_PATH = CHECKPOINT_DIR / "visual_resnet18.pt"
META_PATH = CHECKPOINT_DIR / "visual_resnet18.json"


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def save_checkpoint(model: nn.Module, meta: dict, weights_path: Path = WEIGHTS_PATH,
                    meta_path: Path = META_PATH) -> None:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checkpoint(device: torch.device, weights_path: Path = WEIGHTS_PATH,
                    meta_path: Path = META_PATH) -> tuple[nn.Module, dict]:
    if not weights_path.exists():
        raise FileNotFoundError(f"{weights_path} not found. Train first: python -m perception.visual.train")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return model.to(device).eval(), meta


@torch.no_grad()
def predict_logits(model: nn.Module, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x).squeeze(1)
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)
