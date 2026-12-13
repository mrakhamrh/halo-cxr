"""Lung-field segmenter used to give Kermany (no masks) pseudo lung masks.

Trained ONLY on the COVID-QU-Ex train split (expert-verified lung masks), selected on its val split,
reported on its test split (Dice/IoU go into the paper as a sanity check), then applied to Kermany.

  python -m halo.segmenter train   --covidqu data_cache/covidqu --out runs/segmenter
  python -m halo.segmenter predict --ckpt runs/segmenter/unet.pt --target data_cache/kermany
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import CXRDataset, make_loader
from .utils import Timer, get_device, get_logger, save_json, seed_everything


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(1, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.out(x)


def dice_iou(logits, target):
    p = (torch.sigmoid(logits) > 0.5).float()
    inter = (p * target).sum((1, 2, 3))
    s = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    union = s - inter
    return (2 * inter / (s + 1e-6)), (inter / (union + 1e-6))


def postprocess(prob: np.ndarray) -> np.ndarray:
    """keep the two largest connected components (left/right lung) and fill holes."""
    m = (prob > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        keep = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2]
        m = np.isin(lab, keep).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    return filled * 255


def train(a):
    seed_everything(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("seg", out / "train.log")
    size = a.size
    tr = CXRDataset(a.covidqu, "train", size, train=True, n_views=1, rotate=10, hflip=0.5,
                    max_samples=a.max_train)
    va = CXRDataset(a.covidqu, "val", size, max_samples=a.max_eval)
    te = CXRDataset(a.covidqu, "test", size, max_samples=a.max_eval)
    tl = make_loader(tr, a.bs, True, a.workers, drop_last=True)
    vl = make_loader(va, a.bs, False, a.workers)
    tel = make_loader(te, a.bs, False, a.workers)
    net = UNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tl))
    best, t = -1, Timer()

    def evaluate(loader):
        net.eval()
        ds, js = [], []
        with torch.no_grad():
            for b in loader:
                x, m = b["image"].to(dev), (b["lung"] > 0.5).float().to(dev)
                d, j = dice_iou(net(x), m)
                ds.append(d.cpu())
                js.append(j.cpu())
        return float(torch.cat(ds).mean()), float(torch.cat(js).mean())

    for ep in range(a.epochs):
        net.train()
        for b in tl:
            x = b["image"][:, 0].to(dev)
            m = (b["lung"][:, 0] > 0.5).float().to(dev)
            lg = net(x)
            pr = torch.sigmoid(lg)
            loss = F.binary_cross_entropy_with_logits(lg, m) + \
                (1 - (2 * (pr * m).sum((1, 2, 3)) + 1) / (pr.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        vd, vj = evaluate(vl)
        log.info(f"epoch {ep+1}/{a.epochs} loss {loss.item():.4f} val dice {vd:.4f} iou {vj:.4f} ({t.elapsed()/60:.1f} min)")
        if vd > best:
            best = vd
            torch.save({"state": net.state_dict(), "size": size}, out / "unet.pt")
    net.load_state_dict(torch.load(out / "unet.pt", map_location=dev)["state"])
    td, tj = evaluate(tel)
    log.info(f"TEST dice {td:.4f} iou {tj:.4f}")
    save_json({"val_dice_best": best, "test_dice": td, "test_iou": tj, "epochs": a.epochs,
               "minutes": t.elapsed() / 60, "n_train": len(tr)}, out / "metrics.json")


def predict(a):
    dev = get_device()
    ck = torch.load(a.ckpt, map_location=dev)
    net = UNet().to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    size = ck["size"]
    tgt = Path(a.target)
    imgs = np.load(tgt / "images.npy", mmap_mode="r")
    lung = np.load(tgt / "lung.npy", mmap_mode="r+")
    S = imgs.shape[1]
    with torch.no_grad():
        for s in range(0, len(imgs), a.bs):
            x = torch.from_numpy(np.asarray(imgs[s:s + a.bs], dtype=np.float32) / 255.0)[:, None]
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False).to(dev)
            p = torch.sigmoid(net(x))
            p = F.interpolate(p, size=(S, S), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            for k in range(len(p)):
                lung[s + k] = postprocess(p[k])
    lung.flush()
    idx = pd.read_csv(tgt / "index.csv")
    idx["has_lung"] = 1
    idx["lung_pseudo"] = 1
    idx.to_csv(tgt / "index.csv", index=False)
    frac = float((np.asarray(lung[:: max(1, len(lung) // 200)]) > 0).mean())
    save_json({"n": int(len(imgs)), "mean_lung_fraction_sample": frac, "ckpt": str(a.ckpt)},
              tgt / "pseudo_mask_report.json")
    print(f"wrote pseudo lung masks for {len(imgs)} images (mean lung fraction ~{frac:.3f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--covidqu", required=True)
    t.add_argument("--out", default="runs/segmenter")
    t.add_argument("--size", type=int, default=256)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--max-train", type=int, default=None)
    t.add_argument("--max-eval", type=int, default=None)
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
