"""Download every backbone used by the chosen tier and run one forward/backward + all XAI methods
at the real input size, so problems show up in minutes instead of after hours of training.

  python -m halo.check_models --tier P1
"""
from __future__ import annotations

import argparse

import torch

from . import xai as X
from .configs import TIER_ORDER, experiments_for_tier, get_config
from .models import CXRClassifier, count_params
from .utils import get_device


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="P1", choices=TIER_ORDER)
    ap.add_argument("--backbone", help="override (self-test only)")
    ap.add_argument("--img-size", type=int)
    a = ap.parse_args(argv)
    dev = get_device()
    seen, ok = set(), True
    for e in experiments_for_tier(a.tier):
        cfg = get_config(e, "covidqu", {"backbone": a.backbone, "img_size": a.img_size,
                                        "pretrained": False if a.backbone else None})
        key = (cfg["backbone"], cfg["head"], cfg["lora_r"])
        if key in seen:
            continue
        seen.add(key)
        try:
            m = CXRClassifier(cfg, 3).to(dev)
            tot, trn = count_params(m)
            x = torch.rand(2, 1, cfg["img_size"], cfg["img_size"], device=dev)
            out = m(x)
            out["logits"].sum().backward()
            sal = X.saliency(m, x, torch.tensor([0, 1], device=dev), X.available_methods(m))
            print(f"[OK] {e:14s} {cfg['backbone']:14s} grid {out['grid']} params {tot/1e6:.1f}M "
                  f"trainable {trn/1e6:.2f}M  xai {list(sal)}")
            del m
        except Exception as ex:
            ok = False
            print(f"[FAIL] {e:14s} {cfg['backbone']}: {ex!r}")
            if cfg["backbone"] == "raddino":
                print("       RAD-DINO is downloaded from huggingface.co/microsoft/rad-dino. Check internet / "
                      "`huggingface-cli login`. Fallback: add `-- --backbone dinov2_b14` (natural-image DINOv2).")
    print("ALL BACKBONES OK" if ok else "SOME BACKBONES FAILED (see above)")


if __name__ == "__main__":
    main()
