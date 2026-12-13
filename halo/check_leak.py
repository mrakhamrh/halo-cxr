"""Check whether the OFFICIAL Kermany split leaks patients between train and test.

Same patient ID in train and test could be the same person (leak) or just a re-used number.
For every test image whose ID also appears in train we rank, among ALL train images, how similar
the same-ID train image is (normalised correlation of 64x64 equalised thumbnails). Same person ->
rank ~1; coincidence -> rank ~N/2. Also writes kermany_leak_check.png with example pairs.

  python -m halo.check_leak --root chest_xray
"""
from __future__ import annotations

import argparse
import os
import re

import cv2
import numpy as np

from .utils import save_json

P = re.compile(r"(person\d+)", re.I)


def pid(fn):
    s = os.path.splitext(fn)[0]
    m = P.search(s)
    return m.group(1).lower() if m else re.sub(r"-\d+$", "", s).lower()


def vec(p):
    im = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    im = cv2.equalizeHist(cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)).astype(np.float32).ravel()
    return (im - im.mean()) / (im.std() + 1e-6)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/kermany_leak_check")
    a = ap.parse_args(argv)
    rows, seen = [], set()
    for dp, dn, fn in os.walk(a.root):
        dn[:] = [d for d in dn if not d.startswith("__MACOSX")]
        parts = [x.lower() for x in dp.split(os.sep)]
        if parts[-1] not in ("normal", "pneumonia"):
            continue
        split = next((x for x in reversed(parts) if x in ("train", "val", "test")), None)
        for f in fn:
            if not f.lower().endswith((".jpeg", ".jpg", ".png")) or f.startswith("."):
                continue
            k = (split, parts[-1], f)
            if k in seen:
                continue
            seen.add(k)
            lab = "normal" if parts[-1] == "normal" else ("bacteria" if "bacteria" in f.lower() else "virus")
            rows.append((os.path.join(dp, f), "test" if split == "test" else "train", lab, pid(f)))
    tr = [r for r in rows if r[1] == "train"]
    te = [r for r in rows if r[1] == "test"]
    print(f"{len(rows)} images ({len(tr)} official train+val, {len(te)} official test); reading ...")
    Xtr = np.stack([vec(r[0]) for r in tr])
    Xte = np.stack([vec(r[0]) for r in te])
    S = Xte @ Xtr.T / Xtr.shape[1]
    trp = np.array([r[3] for r in tr])
    trl = np.array([r[2] for r in tr])
    ov = set(r[3] for r in te) & set(trp)
    ranks, same_lab, pairs = [], [], []
    for i, r in enumerate(te):
        if r[3] not in ov:
            continue
        js = np.where(trp == r[3])[0]
        best = js[np.argmax(S[i, js])]
        ranks.append(int((S[i] > S[i, best]).sum()) + 1)
        same_lab.append(r[2] in set(trl[js]))
        pairs.append((float(S[i, best]), r[0], tr[best][0]))
    N = len(tr)
    res = {"n_train": N, "n_test": len(te), "shared_ids": len(ov), "test_images_with_shared_id": len(ranks)}
    if ranks:
        ranks = np.array(ranks)
        res.update(same_label_pct=float(np.mean(same_lab) * 100), median_rank=float(np.median(ranks)),
                   top5_pct=float((ranks <= 5).mean() * 100), top1_pct=float((ranks == 1).mean() * 100),
                   chance_median_rank=N / 2, chance_top5_pct=5 / N * 100)
        verdict = "LEAK (same patients)" if res["top5_pct"] > 25 else "probably re-used numbers (no clear leak)"
        res["verdict"] = verdict
        print(f"shared patient IDs: {len(ov)} | test images with a shared ID: {len(ranks)}")
        print(f"same disease label as the same-ID train images: {res['same_label_pct']:.1f}%")
        print(f"median similarity rank of the same-ID train image: {res['median_rank']:.0f} of {N} "
              f"(chance ~{N//2})")
        print(f"same-ID image among the 5 most similar: {res['top5_pct']:.1f}% (chance {res['chance_top5_pct']:.2f}%), "
              f"rank 1: {res['top1_pct']:.1f}%")
        print(f"VERDICT: {verdict}")
        pairs.sort(key=lambda x: -x[0])
        tiles = []
        for s, x, y in pairs[:4] + pairs[len(pairs) // 2:len(pairs) // 2 + 2]:
            A = cv2.resize(cv2.imread(x, 0), (256, 256))
            B = cv2.resize(cv2.imread(y, 0), (256, 256))
            t = np.hstack([A, B])
            cv2.putText(t, f"r={s:.2f}", (5, 20), 0, 0.6, 255, 2)
            tiles.append(t)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        cv2.imwrite(a.out + ".png", np.vstack(tiles))
        print(f"example pairs (left = test, right = train with same ID) -> {a.out}.png")
    else:
        res["verdict"] = "no shared IDs"
        print("no shared patient IDs")
    save_json(res, a.out + ".json")


if __name__ == "__main__":
    main()
