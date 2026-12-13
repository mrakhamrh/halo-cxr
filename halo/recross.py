"""Recompute ONLY the cross-dataset evaluation of finished runs (e.g. after the Kermany cache was
rebuilt with the patient-level split). Needs the saved ckpt_trainable.pt of each run.

  python -m halo.recross                 # all finished COVID-QU-Ex runs -> new Kermany test set
  python -m halo.recross --dataset kermany
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import evaluate as E
from .configs import DATASETS
from .datasets import CXRDataset, make_loader
from .models import CXRClassifier
from .train import run_eval
from .utils import get_device, save_json


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="covidqu", choices=list(DATASETS), help="source dataset of the runs")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache-root", default="data_cache")
    a = ap.parse_args(argv)
    dev = get_device()
    other = "kermany" if a.dataset == "covidqu" else "covidqu"
    ocache = Path(a.cache_root) / other
    for flag in sorted((Path(a.runs) / a.dataset).glob("*/seed*/done.flag")):
        d = flag.parent
        ck = d / "ckpt_trainable.pt"
        if not ck.exists():
            print(f"[skip] {d}: no checkpoint")
            continue
        cfg = json.loads((d / "config.json").read_text())
        model = CXRClassifier(cfg, len(cfg["classes"])).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev), strict=False)
        o_ds = CXRDataset(ocache, "test", cfg["img_size"])
        oe = run_eval(model, make_loader(o_ds, 32, False, 0), dev)
        m = json.loads((d / "metrics.json").read_text())
        T = float(m.get("temperature", 1.0))
        ni_src, ni_tgt = DATASETS[a.dataset]["normal_idx"], DATASETS[other]["normal_idx"]
        y_abn = (oe["y"] != ni_tgt).astype(int)
        cross = m.get("cross", {})
        cross.update({"target": other, "n_target_test": len(o_ds),
                      "raw": E.binary_metrics(E.binary_from_multiclass(E.softmax(oe["logits"]), ni_src), y_abn),
                      "ts": E.binary_metrics(E.binary_from_multiclass(E.softmax(oe["logits"], T), ni_src), y_abn)})
        m["cross"] = cross
        save_json(m, d / "metrics.json")
        z = dict(np.load(d / "predictions.npz"))
        z.update(cross_idx=oe["idx"], cross_y=oe["y"], cross_logits=oe["logits"].astype(np.float32))
        np.savez_compressed(d / "predictions.npz", **z)
        print(f"[ok] {d}: cross AUROC {cross['raw']['auroc']:.4f} on {len(o_ds)} {other} test images")
        del model


if __name__ == "__main__":
    main()
