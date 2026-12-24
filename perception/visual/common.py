"""Image constants, loading and wording shared by training, scoring and the front end. Needs no PyTorch."""

from PIL import Image

from perception.paths import SDNET_RAW

IMAGE_ROOT = SDNET_RAW / "SDNET2018"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SURFACE_CN = {"deck": "桥面", "wall": "墙体", "pavement": "路面"}


def load_image(rel_path: str) -> Image.Image:
    with Image.open(IMAGE_ROOT / rel_path) as img:
        return img.convert("RGB")


def describe(prob: float, threshold: float, surface: str) -> str:
    where = SURFACE_CN[surface]
    if prob >= threshold:
        level = "明显" if prob >= 0.8 else "疑似"
        return f"{where}图像检出{level}裂缝（裂缝概率 {prob:.2f}）"
    return f"{where}图像未检出裂缝（裂缝概率 {prob:.2f}）"
