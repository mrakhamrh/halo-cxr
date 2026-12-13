"""PyTorch datasets on top of the uint8 caches written by data_prep.py.

Images are returned as single-channel float tensors in [0, 1]; channel replication and
backbone-specific normalisation happen inside the model (so XAI perturbations and shortcut
tests can work in plain intensity space). Lung masks are transformed jointly with the image.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

from .utils import load_json


def load_index(cache_dir) -> pd.DataFrame:
    return pd.read_csv(Path(cache_dir) / "index.csv")


def dilate(mask: torch.Tensor, px: int) -> torch.Tensor:
    """mask: (...,H,W) in [0,1]; square dilation by px pixels via max-pool."""
    if px <= 0:
        return mask
    k = 2 * px + 1
    shp = mask.shape
    m = mask.reshape(-1, 1, shp[-2], shp[-1])
    m = F.max_pool2d(m, k, stride=1, padding=px)
    return m.reshape(shp)


class CXRDataset(Dataset):
    def __init__(self, cache_dir, split: str, img_size: int = 224, train: bool = False, n_views: int = 1,
                 rotate: float = 15.0, hflip: float = 0.5, scale=(1.0, 1.0), max_samples: int | None = None,
                 indices=None, seed: int = 0, return_inf: bool = False):
        self.cache_dir = str(cache_dir)
        df = load_index(cache_dir)
        if indices is not None:
            df = df.set_index("idx").loc[list(indices)].reset_index()
        elif split != "all":
            df = df[df.split == split].reset_index(drop=True)
        if max_samples is not None and len(df) > max_samples:
            # stratified subsample (used by the quick/smoke tiers)
            df = (df.groupby("label", group_keys=False)
                    .apply(lambda g: g.sample(max(1, int(round(max_samples * len(g) / len(df)))),
                                              random_state=seed))
                    .reset_index(drop=True))
        self.df = df
        self.idx = df["idx"].values.astype(np.int64)
        self.labels = df["label"].values.astype(np.int64)
        self.has_lung = df["has_lung"].values.astype(np.int64)
        self.inf_row = df["inf_row"].values.astype(np.int64)
        self.img_size = img_size
        self.train = train
        self.n_views = n_views
        self.rotate, self.hflip, self.scale = rotate, hflip, tuple(scale)
        self.return_inf = return_inf
        self._imgs = self._lung = self._inf = None

    def _open(self):
        if self._imgs is None:
            d = Path(self.cache_dir)
            self._imgs = np.load(d / "images.npy", mmap_mode="r")
            self._lung = np.load(d / "lung.npy", mmap_mode="r")
            if (d / "inf.npy").exists():
                self._inf = np.load(d / "inf.npy", mmap_mode="r")

    def __len__(self):
        return len(self.idx)

    def _augment(self, img, msk):
        # joint geometric augmentation of image and mask (XConViT: rotation 15 deg + hflip 0.5)
        if self.hflip > 0 and random.random() < self.hflip:
            img, msk = TF.hflip(img), TF.hflip(msk)
        ang = random.uniform(-self.rotate, self.rotate) if self.rotate > 0 else 0.0
        sc = random.uniform(*self.scale) if self.scale != (1.0, 1.0) else 1.0
        if ang != 0.0 or sc != 1.0:
            img = TF.affine(img, angle=ang, translate=[0, 0], scale=sc, shear=[0.0],
                            interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)
            msk = TF.affine(msk, angle=ang, translate=[0, 0], scale=sc, shear=[0.0],
                            interpolation=TF.InterpolationMode.BILINEAR, fill=0.0)
        return img, msk

    def __getitem__(self, i):
        self._open()
        j = self.idx[i]
        img = torch.from_numpy(np.array(self._imgs[j], dtype=np.float32) / 255.0)[None]
        msk = torch.from_numpy(np.array(self._lung[j], dtype=np.float32) / 255.0)[None]
        size = [self.img_size, self.img_size]
        views_i, views_m = [], []
        for _ in range(self.n_views if self.train else 1):
            a, b = (self._augment(img, msk) if self.train else (img, msk))
            views_i.append(TF.resize(a, size, antialias=True))
            views_m.append(TF.resize(b, size, antialias=True))
        out = {
            "image": torch.stack(views_i) if self.train else views_i[0],
            "lung": torch.stack(views_m) if self.train else views_m[0],
            "label": int(self.labels[i]),
            "has_lung": int(self.has_lung[i]),
            "idx": int(j),
        }
        if self.return_inf:
            r = self.inf_row[i]
            if r >= 0 and self._inf is not None:
                inf = torch.from_numpy(np.array(self._inf[r], dtype=np.float32) / 255.0)[None]
                out["inf"] = TF.resize(inf, size, antialias=True)
                out["has_inf"] = 1
            else:
                out["inf"] = torch.zeros(1, *size)
                out["has_inf"] = 0
        return out


def class_counts(cache_dir, split="train", n_classes=3):
    df = load_index(cache_dir)
    c = np.bincount(df[df.split == split].label.values, minlength=n_classes)
    return c


def make_loader(ds, batch_size, shuffle, num_workers, drop_last=False):
    """Training loaders keep their workers alive; evaluation loaders use fewer, short-lived workers
    (each worker is a full Python process: on Windows ~0.5 GB RAM each)."""
    from torch.utils.data import DataLoader
    import sys
    train = shuffle
    nw = num_workers if train else min(num_workers, 2)
    if sys.platform == "win32":
        # Windows: every worker re-imports torch+CUDA and reserves a lot of page file;
        # too many workers -> "Couldn't open shared file mapping ... error code 1455"
        nw = min(nw, 2) if train else 0
    kw = dict(batch_size=batch_size, shuffle=shuffle, num_workers=nw, drop_last=drop_last,
              pin_memory=torch.cuda.is_available())
    if nw > 0:
        kw["persistent_workers"] = train
        kw["prefetch_factor"] = 2
    return DataLoader(ds, **kw)


def patch_fraction(mask: torch.Tensor, grid) -> torch.Tensor:
    """mask (B,1,H,W) in [0,1] -> fraction of lung per patch, (B, gh*gw)."""
    gh, gw = grid
    return F.adaptive_avg_pool2d(mask, (gh, gw)).flatten(1)
