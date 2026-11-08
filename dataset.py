"""Paired hazy / clear image dataset (works for RESIDE ITS, OTS and SOTS naming)."""
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


class HazeDataset(Dataset):
    """
    RESIDE names a hazy image after its clear image plus extras, e.g.
        hazy:  1_1_0.90179.png   (ITS)      1400_1.png (SOTS)
        clear: 1.png                        1400.png
    so the clear image id is everything before the first underscore.

    train=True  -> random crop + random flip / 90-degree rotation (data augmentation)
    train=False -> full image, untouched (the network is fully convolutional)
    """

    def __init__(self, hazy_dir, clear_dir, train=True, crop_size=256):
        self.train, self.crop_size = train, crop_size
        self.hazy_paths = sorted(p for p in Path(hazy_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
        self.clear_by_id = {p.stem: p for p in Path(clear_dir).iterdir() if p.suffix.lower() in IMG_EXTS}

        # Fail early if some hazy image has no clear partner
        missing = [p.name for p in self.hazy_paths if p.stem.split("_")[0] not in self.clear_by_id]
        if missing:
            raise FileNotFoundError(f"{len(missing)} hazy images have no clear match, e.g. {missing[:3]}")

    def __len__(self):
        return len(self.hazy_paths)

    def __getitem__(self, idx):
        hazy_path = self.hazy_paths[idx]
        clear_path = self.clear_by_id[hazy_path.stem.split("_")[0]]
        hazy = Image.open(hazy_path).convert("RGB")
        clear = Image.open(clear_path).convert("RGB")

        if self.train:
            hazy, clear = self._augment(hazy, clear)
        return TF.to_tensor(hazy), TF.to_tensor(clear), hazy_path.name   # tensors in [0, 1]

    def _augment(self, hazy, clear):
        # Same random crop for both images, otherwise the pair would no longer line up
        w, h = hazy.size
        if min(w, h) < self.crop_size:                                   # tiny images: upscale first
            scale = self.crop_size / min(w, h)
            new_size = (round(w * scale), round(h * scale))
            hazy, clear = hazy.resize(new_size, Image.BICUBIC), clear.resize(new_size, Image.BICUBIC)
            w, h = hazy.size
        left, top = random.randint(0, w - self.crop_size), random.randint(0, h - self.crop_size)
        box = (left, top, left + self.crop_size, top + self.crop_size)
        hazy, clear = hazy.crop(box), clear.crop(box)

        if random.random() < 0.5:                                         # horizontal flip
            hazy, clear = TF.hflip(hazy), TF.hflip(clear)
        k = random.choice([0, 90, 180, 270])                              # rotation
        if k:
            hazy, clear = TF.rotate(hazy, k), TF.rotate(clear, k)
        return hazy, clear
