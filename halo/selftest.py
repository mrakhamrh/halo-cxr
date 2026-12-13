"""End-to-end self-test on SYNTHETIC data with tiny random backbones (no downloads, ~5-10 min).
Checks that data prep, segmenter, every loss/head/backbone type, MC dropout, XAI, shortcut and
cross-dataset evaluation, collect and zip all run on this machine.

  python -m halo.selftest
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def _img(rng, cls, covid_style):
    """256x256 fake CXR: two dark lung ellipses + class-specific bright opacities inside them."""
    H = 256
    img = (rng.normal(150, 12, (H, H))).clip(0, 255).astype(np.float32)
    lung = np.zeros((H, H), np.uint8)
    cv2.ellipse(lung, (85, 128), (40, 85), 0, 0, 360, 255, -1)
    cv2.ellipse(lung, (171, 128), (40, 85), 0, 0, 360, 255, -1)
    img[lung > 0] -= 70
    inf = np.zeros((H, H), np.uint8)
    if cls == 0:          # COVID-19 / bacterial: focal bright blobs in lower lobes
        for _ in range(3):
            c = (int(rng.integers(60, 200)), int(rng.integers(150, 200)))
            cv2.circle(inf, c, int(rng.integers(10, 18)), 255, -1)
    elif cls == 1:        # non-COVID / viral: diffuse texture
        for _ in range(8):
            c = (int(rng.integers(60, 200)), int(rng.integers(60, 200)))
            cv2.circle(inf, c, int(rng.integers(4, 8)), 255, -1)
    inf = (inf > 0) & (lung > 0)
    img[inf] += 60 if covid_style else 45
    # a spurious corner marker (a "shortcut") correlated with class 0
    if cls == 0 and rng.random() < 0.5:
        img[5:25, 5:25] = 250
    return img.clip(0, 255).astype(np.uint8), lung, (inf * 255).astype(np.uint8)


def make_covidqu(root: Path, rng):
    names = {"COVID-19": ("covid_", 0), "Non-COVID": ("non_COVID (", 1), "Normal": ("Normal (", 2)}
    n = {"Train": 16, "Val": 8, "Test": 8}
    k = 0
    for split, cnt in n.items():
        for cname, (pref, c) in names.items():
            for i in range(cnt):
                k += 1
                fn = f"{pref}{k}.png" if c == 0 else f"{pref}{k}).png"
                im, lung, inf = _img(rng, c, True)
                base = root / "Lung Segmentation Data" / "Lung Segmentation Data" / split / cname
                (base / "images").mkdir(parents=True, exist_ok=True)
                (base / "lung masks").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(base / "images" / fn), im)
                cv2.imwrite(str(base / "lung masks" / fn), lung)
                if c == 0 and split == "Test":
                    ib = root / "Infection Segmentation Data" / "Infection Segmentation Data" / "Test" / cname
                    for sub, arr in (("images", im), ("infection masks", inf), ("lung masks", lung)):
                        (ib / sub).mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(ib / sub / fn), arr)


def make_kermany(root: Path, rng):
    pid = 0
    for split, cnt in (("train", 24), ("val", 2), ("test", 8)):
        for folder, kinds in (("NORMAL", [None]), ("PNEUMONIA", ["bacteria", "virus"])):
            for kind in kinds:
                for i in range(cnt):
                    pid += 1
                    c = 2 if kind is None else (0 if kind == "bacteria" else 1)
                    im, _, _ = _img(rng, c, False)
                    im = cv2.resize(im, (300, 260))
                    fn = f"IM-{pid:04d}-0001.jpeg" if kind is None else f"person{pid}_{kind}_{i}.jpeg"
                    d = root / "chest_xray" / split / folder
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / fn), im)


def sh(args):
    import subprocess
    print("$", " ".join(args))
    r = subprocess.run([sys.executable, "-m"] + args)
    if r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(args)}")


def main():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="halo_selftest_"))
    print(f"working in {tmp}")
    rng = np.random.default_rng(0)
    make_covidqu(tmp / "raw_cq", rng)
    make_kermany(tmp / "raw_k", rng)
    cache, runs = tmp / "cache", tmp / "runs"
    sh(["halo.data_prep", "--dataset", "covidqu", "--root", str(tmp / "raw_cq"), "--out", str(cache / "covidqu"),
        "--workers", "2"])
    # leak an ID on purpose (like the official Kaggle split) to exercise the guards
    trp = sorted((tmp / "raw_k" / "chest_xray" / "train" / "PNEUMONIA").glob("*.jpeg"))[:3]
    for f in trp:
        shutil.copy(f, tmp / "raw_k" / "chest_xray" / "test" / "PNEUMONIA" / (f.stem + "_dup.jpeg"))
    # old behaviour (official split) must be refused by train.py and repaired by verify_data
    sh(["halo.data_prep", "--dataset", "kermany", "--root", str(tmp / "raw_k"), "--out", str(cache / "kermany"),
        "--workers", "2", "--kermany-split", "official"])
    import subprocess
    rc = subprocess.run([sys.executable, "-m", "halo.train", "--exp", "vit_b16_ce", "--dataset", "kermany",
                         "--backbone", "test_vit", "--no-pretrained", "--img-size", "64", "--epochs", "1",
                         "--num-workers", "0", "--cache-root", str(cache), "--out-root", str(runs)]).returncode
    assert rc == 3, f"leak guard did not trigger (rc={rc})"
    sh(["halo.verify_data", "--cache-root", str(cache), "--runs", str(runs)])
    assert not (cache / "kermany").exists() and not (runs / "kermany").exists()
    sh(["halo.data_prep", "--dataset", "kermany", "--root", str(tmp / "raw_k"), "--out", str(cache / "kermany"),
        "--workers", "2"])
    sh(["halo.verify_data", "--cache-root", str(cache), "--runs", str(runs)])
    sh(["halo.check_leak", "--root", str(tmp / "raw_k"), "--out", str(tmp / "results" / "kermany_leak_check")])
    sh(["halo.segmenter", "train", "--covidqu", str(cache / "covidqu"), "--out", str(runs / "segmenter"),
        "--epochs", "1", "--bs", "8", "--workers", "0"])
    sh(["halo.segmenter", "predict", "--ckpt", str(runs / "segmenter" / "unet.pt"), "--target", str(cache / "kermany")])
    common = ["--cache-root", str(cache), "--out-root", str(runs), "--img-size", "64", "--epochs", "2",
              "--batch-size", "8", "--num-workers", "0", "--mc-samples", "5", "--xai-n", "12", "--faith-n", "4",
              "--no-pretrained"]
    plan = [("xconvit", "test_vit", [0, 1]), ("halo", "test_hf", [0, 1]), ("halo_no_anat", "test_hf", [0]),
            ("halo_in21k", "test_vit", [0]), ("raddino_ce", "test_hf", [0]), ("cnn_resnet50", "test_cnn", [0])]
    for exp, bb, seeds in plan:
        for d in ("kermany", "covidqu"):
            for s in seeds:
                sh(["halo.train", "--exp", exp, "--dataset", d, "--seed", str(s), "--backbone", bb] + common)
    sh(["halo.recross", "--runs", str(runs), "--cache-root", str(cache)])
    sh(["halo.bench", "--tier", "P0", "--seeds", "1", "--cache-root", str(cache), "--out", str(runs / "bench.json"),
        "--backbone", "test_vit", "--img-size", "64"])
    zp = tmp / "bundle.zip"
    sh(["halo.collect", "--runs", str(runs), "--cache-root", str(cache), "--out", str(tmp / "results"), "--zip",
        "--zip-path", str(zp)])
    assert zp.exists() and zp.stat().st_size > 10_000
    print(f"\nSELFTEST PASSED in {(time.time()-t0)/60:.1f} min  ({tmp})")
    if "--keep" not in sys.argv:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
