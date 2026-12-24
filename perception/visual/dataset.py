"""SDNET2018 dataset and image transforms.

Images are 256x256 crops. Training uses mild geometric and photometric
augmentation; evaluation resizes the whole crop to 224x224 so that cracks near
the border are not cut off. Normalisation uses ImageNet statistics to match the
pretrained backbone.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from perception.paths import SDNET_INDEX
from perception.visual.common import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_image


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_index(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(SDNET_INDEX)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


class SDNETDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].astype("float32").tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.transform(load_image(self.paths[i])), torch.tensor(self.labels[i])
