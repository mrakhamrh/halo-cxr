"""Measure training/inference speed on THIS machine and estimate how long each tier takes.

  python -m halo.bench --tier P0 --seeds 3
Writes runs/bench.json (included in the results zip).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .configs import EXPERIMENTS, TIER_ORDER, experiments_for_tier, get_config
from .losses import contrastive_loss
from .models import CXRClassifier
from .utils import Timer, env_info, get_device, save_json, sync

DEFAULT_SIZES = {"covidqu": (21715, 5417, 6788), "kermany": (4700, 530, 624)}


def sizes(cache_root, d):
    p = Path(cache_root) / d / "index.csv"
    if p.exists():
        df = pd.read_csv(p)
        return tuple(int((df.split == s).sum()) for s in ("train", "val", "test"))
    return DEFAULT_SIZES[d]


def bench_one(cfg, dev, iters=5):
    model = CXRClassifier(cfg, 3).to(dev)
    bs = cfg["batch_size"] * cfg["n_views"]
    x = torch.rand(bs, 1, cfg["img_size"], cfg["img_size"], device=dev)
    y = torch.randint(0, 3, (bs,), device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    model.train()

    def step():
        out = model(x)
        loss = torch.nn.functional.cross_entropy(out["logits"], y)
        if "z" in out:
            loss = loss + contrastive_loss(out["z"], y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(2):
        step()
    sync(dev)
    t = Timer()
    for _ in range(iters):
        step()
    sync(dev)
    train_step = t.elapsed() / iters
    model.eval()
    xe = torch.rand(32, 1, cfg["img_size"], cfg["img_size"], device=dev)
    with torch.no_grad():
        model(xe)
        sync(dev)
        t = Timer()
        for _ in range(3):
            model(xe)
        sync(dev)
    eval_img = t.elapsed() / (3 * 32)
    del model, opt
    return train_step, eval_img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="P0", choices=TIER_ORDER)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cache-root", default="data_cache")
    ap.add_argument("--out", default="runs/bench.json")
    ap.add_argument("--backbone", help="override backbone (self-test only)")
    ap.add_argument("--img-size", type=int)
    a = ap.parse_args(argv)
    dev = get_device()
    print(f"device: {dev}")
    rows, cache = [], {}
    ov = {"backbone": a.backbone, "img_size": a.img_size, "pretrained": False if a.backbone else None}
    for e in experiments_for_tier(a.tier):
        for d in ("kermany", "covidqu"):
            cfg = get_config(e, d, ov)
            if a.backbone and EXPERIMENTS[e]["backbone"] in ("resnet50", "densenet121", "efficientnet_b0"):
                cfg["backbone"] = "test_cnn"
            key = (cfg["backbone"], cfg["n_views"], cfg["head"], cfg["lora_r"], cfg["con_weight"] > 0, cfg["batch_size"])
            if key not in cache:
                try:
                    cache[key] = bench_one(cfg, dev)
                except Exception as ex:
                    print(f"  bench failed for {e}: {ex}")
                    cache[key] = (np.nan, np.nan)
            step, ev = cache[key]
            ntr, nva, nte = sizes(a.cache_root, d)
            ep_min = (ntr // cfg["batch_size"]) * step / 60 + nva * ev / 60
            mc_extra = (nte * ev * cfg["mc_samples"] / 60) if cfg["mc_scope"] == "all" else 0.0
            eval_min = (nte * ev * 4 + cfg["xai_n"] * ev * 6 + cfg["faith_n"] * ev * 22 * 4) / 60 + mc_extra
            worst = cfg["epochs"] * ep_min + eval_min
            typical = min(cfg["epochs"], max(6, int(cfg["epochs"] * 0.6))) * ep_min + eval_min
            rows.append(dict(exp=e, tier=EXPERIMENTS[e]["tier"], dataset=d, backbone=cfg["backbone"],
                             train_step_s=round(step, 3), eval_s_per_img=round(ev, 4),
                             epoch_min=round(ep_min, 1), run_hours_typical=round(typical / 60, 2),
                             run_hours_worst=round(worst / 60, 2)))
            print(f"  {e:16s} {d:8s} step {step:.2f}s  epoch {ep_min:6.1f} min  run ~{typical/60:5.1f} h "
                  f"(max {worst/60:.1f} h)")
    df = pd.DataFrame(rows)
    summ = {}
    for t in TIER_ORDER[: TIER_ORDER.index(a.tier) + 1]:
        sub = df[df.tier.isin(TIER_ORDER[: TIER_ORDER.index(t) + 1])]
        summ[t] = {"hours_typical": float(sub.run_hours_typical.sum() * a.seeds),
                   "hours_worst": float(sub.run_hours_worst.sum() * a.seeds)}
        print(f"tier <= {t}: ~{summ[t]['hours_typical']:.0f} h typical, <= {summ[t]['hours_worst']:.0f} h worst "
              f"({a.seeds} seeds, both datasets)")
    save_json({"device": str(dev), "env": env_info(), "rows": rows, "summary": summ}, a.out)


if __name__ == "__main__":
    main()
