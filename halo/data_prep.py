"""Index the raw datasets, apply CLAHE once, and cache everything as uint8 memory-maps.

Usage
  python -m halo.data_prep --dataset covidqu --root "/path/to/COVID-QU-Ex" --out data_cache/covidqu
  python -m halo.data_prep --dataset kermany --root "/path/to/chest_xray"  --out data_cache/kermany

COVID-QU-Ex (Tahir et al., 2021; Kaggle "anasmohammedtahir/covidqu"):
  * uses the OFFICIAL Train/Val/Test split as distributed. COVID-QU-Ex ships no patient IDs, so
    patient-level independence of this split cannot be verified; exact and near-duplicate images
    across partitions are searched with `python -m halo.check_duplicates`
    (folders "Lung Segmentation Data/.../{Train,Val,Test}/{COVID-19,Non-COVID,Normal}/{images,lung masks}")
  * lung masks exist for every image; infection masks (COVID-19 subset, folder
    "Infection Segmentation Data") are matched to the classification images by file name and,
    if that fails, by a perceptual hash. Only matches are used, and only on the test split, for
    quantitative XAI.
Kermany (Kermany et al., 2018; Kaggle "paultimothymooney/chest-xray-pneumonia" or Mendeley v2/v3):
  * labels Bacterial / Viral / Normal from file names
  * patient id parsed from file names (person123_bacteria_45.jpeg -> person123)
  * --kermany-split grouped (DEFAULT): everything pooled and split 70/10/20 by PATIENT.
    Reason: the official Kaggle split shares 170 patient/series IDs (320 test images) between train and test
    (checked by this script, see prep_report.json and `python -m halo.check_leak`).
  * --kermany-split official: official test set kept (only for a side analysis; leaky)
  * no lung masks: halo.segmenter later writes pseudo lung masks into lung.npy
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .configs import DATASETS
from .utils import save_json

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}
CQ_CLASS = {"covid-19": "COVID-19", "covid": "COVID-19", "non-covid": "Non-COVID",
            "non_covid": "Non-COVID", "noncovid": "Non-COVID", "normal": "Normal"}

# ------------------------------------------------------------------------- image ops


def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # some PNGs are 16-bit / palette: fall back to IMREAD_UNCHANGED
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"cannot read {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def clahe_resize(path: str, size: int, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    img = read_gray(path)
    img = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def mask_resize(path: str, size: int) -> np.ndarray:
    m = read_gray(path)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return ((m > 127).astype(np.uint8) * 255)


def ahash(path: str) -> str:
    """16x16 average hash (robust to re-encoding) for matching infection-mask images."""
    img = cv2.resize(read_gray(path), (16, 16), interpolation=cv2.INTER_AREA)
    bits = (img > img.mean()).flatten()
    return hashlib.md5(np.packbits(bits).tobytes()).hexdigest()


def _job_img(args):
    path, size = args
    return clahe_resize(path, size)


def _job_mask(args):
    path, size = args
    return mask_resize(path, size)


def _job_hash(path):
    try:
        return ahash(path)
    except Exception:
        return None


def _pmap_iter(fn, items, workers):
    """Streams results in order (never holds the whole dataset in RAM)."""
    if workers <= 1:
        for x in items:
            yield fn(x)
        return
    with Pool(workers, maxtasksperchild=500) as p:
        for r in p.imap(fn, items, chunksize=16):
            yield r


def _pmap(fn, items, workers):
    return list(_pmap_iter(fn, items, workers))


# ------------------------------------------------------------------------- indexing


def _norm(s: str) -> str:
    return s.strip().lower()


def _walk_images(root: Path):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith("__MACOSX") and not d.startswith(".")]
        for f in fn:
            if f.startswith("._") or f.startswith("."):
                continue
            if Path(f).suffix.lower() in IMG_EXT:
                yield Path(dp) / f


def index_covidqu(root: Path, workers: int):
    lung_rows, inf_rows = [], []
    for p in _walk_images(root):
        parts = [_norm(x) for x in p.parts]
        if parts[-2] != "images":
            continue
        src = "infection" if any("infection" in x for x in parts) else "lung"
        split = next((SPLIT_ALIASES[x] for x in reversed(parts) if x in SPLIT_ALIASES), None)
        cls = next((CQ_CLASS[x] for x in reversed(parts) if x in CQ_CLASS), None)
        if split is None or cls is None:
            continue
        base = p.parent.parent
        row = dict(path=str(p), split=split, label_name=cls, fname=p.name)
        if src == "lung":
            lm = base / "lung masks" / p.name
            row["lung_path"] = str(lm) if lm.exists() else None
            lung_rows.append(row)
        else:
            im = base / "infection masks" / p.name
            row["inf_path"] = str(im) if im.exists() else None
            if row["inf_path"]:
                inf_rows.append(row)
    if not lung_rows:
        raise SystemExit("No 'Lung Segmentation Data/.../images' folders found under --root. "
                         "Point --root at the extracted COVID-QU-Ex folder.")
    df = pd.DataFrame(lung_rows).sort_values(["split", "label_name", "fname"]).reset_index(drop=True)
    classes = DATASETS["covidqu"]["classes"]
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(classes)})
    df["patient"] = None

    # ---- match infection masks to classification images (COVID-19 class only)
    df["inf_path"] = None
    inf = pd.DataFrame(inf_rows)
    n_name = n_hash = 0
    if len(inf):
        inf = inf[inf["label_name"] == "COVID-19"]
        by_name = defaultdict(list)
        for i, r in df[df.label_name == "COVID-19"].iterrows():
            by_name[r.fname].append(i)
        unmatched = []
        for _, r in inf.iterrows():
            idxs = by_name.get(r.fname, [])
            if len(idxs) == 1:
                df.at[idxs[0], "inf_path"] = r.inf_path
                n_name += 1
            else:
                unmatched.append(r)
        if unmatched:
            # perceptual-hash fallback
            cov_idx = df.index[df.label_name == "COVID-19"].tolist()
            h_cls = _pmap(_job_hash, [df.at[i, "path"] for i in cov_idx], workers)
            hmap = defaultdict(list)
            for i, h in zip(cov_idx, h_cls):
                if h:
                    hmap[h].append(i)
            h_inf = _pmap(_job_hash, [r.path for r in unmatched], workers)
            for r, h in zip(unmatched, h_inf):
                idxs = hmap.get(h, [])
                if len(idxs) == 1 and df.at[idxs[0], "inf_path"] is None:
                    df.at[idxs[0], "inf_path"] = r.inf_path
                    n_hash += 1
    report = {"n_images": len(df), "n_infection_mask_files": int(len(inf)),
              "inf_matched_by_name": n_name, "inf_matched_by_hash": n_hash,
              "inf_matched_in_test": int(df[(df.split == "test") & df.inf_path.notna()].shape[0])}
    return df, report


_PERSON = re.compile(r"(person\d+)", re.I)


def kermany_patient(fname: str) -> str:
    stem = Path(fname).stem
    m = _PERSON.search(stem)
    if m:
        return m.group(1).lower()
    return re.sub(r"-\d+$", "", stem).lower()        # IM-0115-0001 -> im-0115 ; NORMAL2-IM-1427-0001


def index_kermany(root: Path, split_mode: str, seed: int):
    from sklearn.model_selection import StratifiedGroupKFold
    rows, seen = [], set()
    for p in _walk_images(root):
        parts = [_norm(x) for x in p.parts]
        if parts[-2] not in ("normal", "pneumonia"):
            continue
        split = next((SPLIT_ALIASES[x] for x in reversed(parts) if x in SPLIT_ALIASES), None)
        if split is None:
            continue
        key = (split, parts[-2], p.name)
        if key in seen:              # Kaggle zip contains a duplicated nested copy
            continue
        seen.add(key)
        low = p.name.lower()
        if parts[-2] == "normal":
            lab = "Normal"
        elif "bacteria" in low:
            lab = "Bacterial"
        elif "virus" in low:
            lab = "Viral"
        else:
            continue
        rows.append(dict(path=str(p), official_split=split, label_name=lab, fname=p.name,
                         patient=kermany_patient(p.name), lung_path=None, inf_path=None))
    if not rows:
        raise SystemExit("No NORMAL/PNEUMONIA folders found under --root (expected chest_xray/{train,val,test}/...).")
    df = pd.DataFrame(rows).sort_values(["official_split", "label_name", "fname"]).reset_index(drop=True)
    classes = DATASETS["kermany"]["classes"]
    df["label"] = df["label_name"].map({c: i for i, c in enumerate(classes)})

    tr_p = set(df[df.official_split != "test"].patient)
    te_p = set(df[df.official_split == "test"].patient)
    overlap = sorted(tr_p & te_p)

    df["split"] = None
    if split_mode == "official":
        df.loc[df.official_split == "test", "split"] = "test"
        pool = df[df.official_split != "test"]
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        tr_i, va_i = next(sgkf.split(pool, pool.label, groups=pool.patient))
        df.loc[pool.index[tr_i], "split"] = "train"
        df.loc[pool.index[va_i], "split"] = "val"
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        rest_i, te_i = next(sgkf.split(df, df.label, groups=df.patient))
        df.loc[df.index[te_i], "split"] = "test"
        rest = df.iloc[rest_i]
        sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
        tr_i, va_i = next(sgkf2.split(rest, rest.label, groups=rest.patient))
        df.loc[rest.index[tr_i], "split"] = "train"
        df.loc[rest.index[va_i], "split"] = "val"
    leak = {s: sorted(set(df[df.split == s].patient)) for s in ["train", "val", "test"]}
    report = {"n_images": len(df), "split_mode": split_mode,
              "official_train_test_patient_overlap": len(overlap),
              "overlap_examples": overlap[:20],
              "patient_overlap_train_val": len(set(leak["train"]) & set(leak["val"])),
              "patient_overlap_train_test": len(set(leak["train"]) & set(leak["test"]))}
    return df, report


# ------------------------------------------------------------------------- cache writing


def write_cache(df: pd.DataFrame, out: Path, size: int, workers: int, report: dict):
    out.mkdir(parents=True, exist_ok=True)
    n = len(df)
    df = df.reset_index(drop=True)
    df["idx"] = np.arange(n)

    imgs = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size))
    for i, a in enumerate(_pmap_iter(_job_img, [(p, size) for p in df.path], workers)):
        imgs[i] = a
    imgs.flush()

    lung = np.lib.format.open_memmap(out / "lung.npy", mode="w+", dtype=np.uint8, shape=(n, size, size))
    has = df["lung_path"].notna().values
    if has.any():
        res = _pmap_iter(_job_mask, [(p, size) for p in df.lung_path[has]], workers)
        for i, a in zip(np.where(has)[0], res):
            lung[i] = a
    lung.flush()
    df["has_lung"] = has.astype(int)
    df["lung_pseudo"] = 0

    hinf = df["inf_path"].notna().values
    df["inf_row"] = -1
    if hinf.any():
        inf = np.lib.format.open_memmap(out / "inf.npy", mode="w+", dtype=np.uint8,
                                        shape=(int(hinf.sum()), size, size))
        res = _pmap_iter(_job_mask, [(p, size) for p in df.inf_path[hinf]], workers)
        for j, (i, a) in enumerate(zip(np.where(hinf)[0], res)):
            inf[j] = a
            df.at[i, "inf_row"] = j
        inf.flush()

    cols = ["idx", "split", "label", "label_name", "patient", "fname", "has_lung", "lung_pseudo",
            "inf_row", "path"]
    df[cols].to_csv(out / "index.csv", index=False)
    counts = {s: dict(Counter(df[df.split == s].label_name)) for s in ["train", "val", "test"]}
    report.update({"size": size, "counts": counts})
    save_json(report, out / "prep_report.json")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)),
                    help="parallel image readers (lower it if RAM is tight)")
    ap.add_argument("--kermany-split", default="grouped", choices=["official", "grouped"])
    ap.add_argument("--split-seed", type=int, default=2026)
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    if a.dataset == "covidqu":
        df, rep = index_covidqu(root, a.workers)
    else:
        df, rep = index_kermany(root, a.kermany_split, a.split_seed)
    rep = write_cache(df, Path(a.out), a.size, a.workers, rep)
    import json
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
