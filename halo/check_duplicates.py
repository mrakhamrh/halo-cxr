"""Exact and near-duplicate detection within and across the cached datasets.

Reads the CLAHE-processed 256x256 caches written by ``halo.data_prep`` and reports, for each
dataset, duplicate pairs between splits (train-val, train-test, val-test) and, across datasets,
COVID-QU-Ex <-> Kermany matches. The flagged test images are written out so that every metric
can be recomputed with them excluded (``analysis/paper_stats.py --exclude results/duplicates.json``).

Procedure
  1. exact duplicates: identical MD5 of the cached 256x256 uint8 image;
  2. candidate near-duplicates: 256-bit difference hash (dHash, 17x16 grid) with Hamming
     distance <= --ham (default 20 bits, ~8 %);
  3. confirmation: Pearson correlation of the 64x64 down-sampled images >= --corr (default 0.98).
A pair counts as a near-duplicate only if it passes steps 2 and 3.

Usage
  python -m halo.check_duplicates --cache data_cache --out results/duplicates.json
Runtime: a few minutes on a laptop CPU for both datasets (~40k images).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.uint16)
    return POP8[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1).astype(np.uint16)


def load(cache: Path, name: str):
    d = cache / name
    idx = pd.read_csv(d / "index.csv")
    imgs = np.load(d / "images.npy", mmap_mode="r")
    return idx, imgs


def fingerprints(imgs) -> tuple[np.ndarray, np.ndarray, list[str]]:
    n = len(imgs)
    hashes = np.zeros((n, 4), dtype=np.uint64)
    small = np.zeros((n, 64 * 64), dtype=np.float32)
    md5 = []
    for i in range(n):
        a = np.asarray(imgs[i])
        md5.append(hashlib.md5(a.tobytes()).hexdigest())
        g = cv2.resize(a, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (g[:, 1:] > g[:, :-1]).reshape(-1)                      # 256 bits
        hashes[i] = np.packbits(bits).view(">u8").astype(np.uint64)
        s = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        s -= s.mean(); nrm = np.linalg.norm(s)
        small[i] = s / nrm if nrm > 0 else s
    return hashes, small, md5


def match(hA, sA, mA, hB, sB, mB, ham: int, corr: float, chunk: int = 256):
    """Pairs (i in A, j in B) that are exact or confirmed near-duplicates."""
    exact, near = [], []
    md5B = {}
    for j, m in enumerate(mB):
        md5B.setdefault(m, []).append(j)
    for i, m in enumerate(mA):
        for j in md5B.get(m, []):
            exact.append((i, j))
    for s in range(0, len(hA), chunk):
        blk = hA[s:s + chunk]
        d = np.zeros((len(blk), len(hB)), dtype=np.uint16)
        for w in range(4):
            d += _popcount64(np.bitwise_xor(blk[:, w:w + 1], hB[None, :, w]))
        ii, jj = np.nonzero(d <= ham)
        if len(ii):
            r = np.einsum("ij,ij->i", sA[s + ii], sB[jj])
            keep = r >= corr
            near += [(int(s + a), int(b)) for a, b in zip(ii[keep], jj[keep])]
    return exact, near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--out", default="results/duplicates.json")
    ap.add_argument("--ham", type=int, default=20)
    ap.add_argument("--corr", type=float, default=0.98)
    a = ap.parse_args()
    cache = Path(a.cache)
    data = {}
    for name in ["covidqu", "kermany"]:
        if not (cache / name / "images.npy").exists():
            print(f"[dup] skip {name}: no cache"); continue
        idx, imgs = load(cache, name)
        print(f"[dup] fingerprinting {name} ({len(idx)} images)")
        data[name] = (idx, *fingerprints(imgs))

    out = {"method": {"exact": "md5 of cached 256x256 image", "hash": "256-bit dHash",
                      "ham_max": a.ham, "corr_min": a.corr}, "within": {}, "across": {}}
    flagged_test = {}
    for name, (idx, h, s, m) in data.items():
        sp = idx.split.values
        res = {}
        flag = set()
        for A, B in [("train", "val"), ("train", "test"), ("val", "test")]:
            ia, ib = np.where(sp == A)[0], np.where(sp == B)[0]
            ex, nr = match(h[ia], s[ia], [m[k] for k in ia], h[ib], s[ib], [m[k] for k in ib], a.ham, a.corr)
            ex_pairs = {(int(ia[i]), int(ib[j])) for i, j in ex}
            nr_pairs = {(int(ia[i]), int(ib[j])) for i, j in nr} - ex_pairs
            res[f"{A}-{B}"] = {"exact_pairs": len(ex_pairs), "near_pairs": len(nr_pairs),
                               f"{B}_images_involved": len({j for _, j in ex_pairs | nr_pairs})}
            if B == "test":
                flag |= {int(idx.idx[j]) for _, j in ex_pairs | nr_pairs}
        out["within"][name] = res
        flagged_test[name] = sorted(flag)
        out["within"][name]["test_images_flagged"] = len(flag)
        out["within"][name]["n_test"] = int((sp == "test").sum())

    if "covidqu" in data and "kermany" in data:
        ic, hc, sc, mc = data["covidqu"]; ik, hk, sk, mk = data["kermany"]
        ex, nr = match(hk, sk, mk, hc, sc, mc, a.ham, a.corr)
        pairs = set(ex) | set(nr)
        kset = sorted({i for i, _ in pairs}); cset = sorted({j for _, j in pairs})
        out["across"] = {
            "kermany_images_also_in_covidqu": len(kset),
            "by_kermany_split": ik.iloc[kset].split.value_counts().to_dict() if kset else {},
            "by_covidqu_split": ic.iloc[cset].split.value_counts().to_dict() if cset else {},
            "by_covidqu_class": ic.iloc[cset].label_name.value_counts().to_dict() if cset else {},
        }
    out["flagged_test_idx"] = flagged_test
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "flagged_test_idx"}, indent=2))
    print(f"[dup] written {a.out}")


if __name__ == "__main__":
    main()
