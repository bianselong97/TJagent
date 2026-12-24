"""The trained ResNet18 crack classifier without PyTorch, for computers that only score uploads.

Reads the same checkpoint as perception/visual/model.py and runs inference with NumPy.
test_portable.py compares both implementations.
"""

import json
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from perception.paths import CHECKPOINT_DIR
from perception.visual.common import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

WEIGHTS_PATH = CHECKPOINT_DIR / "visual_resnet18.pt"
META_PATH = CHECKPOINT_DIR / "visual_resnet18.json"
DTYPES = {"FloatStorage": np.dtype("<f4"), "LongStorage": np.dtype("<i8")}


class Reader(pickle.Unpickler):
    """Reads a state_dict saved by torch.save. Any other content is refused."""

    def __init__(self, archive: zipfile.ZipFile, index: str):
        super().__init__(archive.open(index))
        self.archive, self.root = archive, index.removesuffix("data.pkl")

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self.tensor
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        raise pickle.UnpicklingError(f"unexpected content: {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return np.frombuffer(self.archive.read(f"{self.root}data/{key}"), dtype)

    @staticmethod
    def tensor(storage, offset, size, stride, *_):
        return np.lib.stride_tricks.as_strided(storage[offset:], size, [s * storage.itemsize for s in stride]).copy()


def load_state(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        return dict(Reader(z, next(n for n in z.namelist() if n.endswith("data.pkl"))).load())


def conv(x: np.ndarray, weight: np.ndarray, stride: int, pad: int) -> np.ndarray:
    out, channels, k, _ = weight.shape
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    h, w = windows.shape[1:3]
    columns = windows.transpose(0, 3, 4, 1, 2).reshape(channels * k * k, h * w)
    return (weight.reshape(out, -1) @ columns).reshape(out, h, w)


def max_pool(x: np.ndarray) -> np.ndarray:
    x = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    return np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))[:, ::2, ::2].max((3, 4))


class CrackNet:
    def __init__(self, weights_path: Path = WEIGHTS_PATH, meta_path: Path = META_PATH):
        if not weights_path.exists():
            raise FileNotFoundError(f"{weights_path} not found. Train first: python -m perception.visual.train")
        self.state = load_state(weights_path)
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def norm(self, x: np.ndarray, name: str) -> np.ndarray:
        w, b, mean, var = (self.state[f"{name}.{k}"][:, None, None] for k in ("weight", "bias", "running_mean", "running_var"))
        return (x - mean) * (w / np.sqrt(var + np.float32(1e-5))) + b

    def step(self, x: np.ndarray, conv_name: str, norm_name: str, stride: int, pad: int) -> np.ndarray:
        return self.norm(conv(x, self.state[conv_name + ".weight"], stride, pad), norm_name)

    def features(self, image: Image.Image) -> np.ndarray:
        """Output of the last residual stage, 512 x 7 x 7."""
        x = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), np.float32) / 255
        x = ((x - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)).transpose(2, 0, 1)
        x = max_pool(np.maximum(self.step(x, "conv1", "bn1", 2, 3), 0))
        for layer in range(1, 5):
            for block in range(2):
                name, stride = f"layer{layer}.{block}", 2 if layer > 1 and block == 0 else 1
                y = np.maximum(self.step(x, f"{name}.conv1", f"{name}.bn1", stride, 1), 0)
                y = self.step(y, f"{name}.conv2", f"{name}.bn2", 1, 1)
                if stride == 2:
                    x = self.step(x, f"{name}.downsample.0", f"{name}.downsample.1", 2, 0)
                x = np.maximum(x + y, 0)
        return x

    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Calibrated crack probability and the Grad-CAM map (256 x 256, not normalised)."""
        x, weight = self.features(image), self.state["fc.weight"][0]
        logit = float(x.mean((1, 2)) @ weight + self.state["fc.bias"][0])
        # The classifier is linear in the average of x, so its gradient is weight / 49 everywhere.
        cam = np.maximum(np.tensordot(weight / x[0].size, x, 1), 0)
        at = (np.arange(256) + 0.5) * cam.shape[0] / 256 - 0.5
        grid = np.arange(cam.shape[0])
        cam = np.stack([np.interp(at, grid, row) for row in cam])
        cam = np.stack([np.interp(at, grid, column) for column in cam.T], axis=1)
        return 1 / (1 + float(np.exp(-logit / self.meta["temperature"]))), cam
