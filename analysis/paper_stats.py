"""Statistics reported in the paper, computed from the saved test/validation predictions.

Reads runs/<dataset>/<experiment>/seed<k>/predictions.npz written by ``halo.train`` and produces
  * macro-F1 with percentile bootstrap 95 % CI (1,000 resamples of test images, seed 1);
  * paired comparison of HALO-ViT with every other model: accuracy and macro-F1 differences with
    paired bootstrap 95 % CIs (2,000 resamples, seed 0) and the exact McNemar test;
  * split conformal prediction with SEPARATED roles of the validation data: the validation split
    is halved (stratified by class); the temperature is fitted on half A and the conformal
    quantiles on half B; coverage and set size are measured on the test split. The halving is
    repeated 200 times (seeds 0-199) and the mean and SD are reported.
Optionally, test images flagged by ``halo.check_duplicates`` are excluded (--exclude).

Usage
  python analysis/paper_stats.py --runs runs --seed 0 --out results/paper_stats
  python analysis/paper_stats.py --runs runs --seed 0 --exclude results/duplicates.json --out results/paper_stats_dedup
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ORDER = ["xconvit", "vit_b16_ce", "raddino_ce", "halo_in21k", "halo_no_anat", "halo"]
DATASETS = ["covidqu", "kermany"]


def load(runs: Path, ds: str, exp: str, seed: int, exclude: set[int]):
    z = np.load(runs / ds / exp / f"seed{seed}" / "predictions.npz")
    o = np.argsort(z["test_idx"])
    keep = ~np.isin(z["test_idx"][o], list(exclude))
    return (z["val_logits"].astype(np.float64), z["val_y"],
            z["test_logits"][o][keep].astype(np.float64), z["test_y"][o][keep])


def fit_temperature(logits, y):
    f = lambda lt: -log_softmax(logits / np.exp(lt), axis=1)[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


def _qhat(scores, alpha):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]


def _aps(p):
    o = np.argsort(-p, axis=1)
    cs = np.cumsum(np.take_along_axis(p, o, axis=1), axis=1)
    s = np.empty_like(p); np.put_along_axis(s, o, cs, axis=1)
    return s


def conformal(pc, yc, pt, yt, alpha=0.10):
    K = pc.shape[1]; r = {}
    q = _qhat(1 - pc[np.arange(len(yc)), yc], alpha)          # LAC, marginal
    S = (1 - pt) <= q
    r["lac_cov"] = S[np.arange(len(yt)), yt].mean(); r["lac_size"] = S.sum(1).mean()
    sc, st = _aps(pc), _aps(pt)                                 # APS, class-conditional (Mondrian)
    qs = np.array([_qhat(sc[yc == c, c], alpha) for c in range(K)])
    S2 = st <= qs[None, :]; cov = S2[np.arange(len(yt)), yt]
    r["aps_cov"] = cov.mean(); r["aps_worst_class_cov"] = min(cov[yt == c].mean() for c in range(K))
    r["aps_size"] = S2.sum(1).mean()
    return r


def halves(y, rng):
    A, B = [], []
    for c in np.unique(y):
        i = np.where(y == c)[0]; rng.shuffle(i); h = len(i) // 2
        A += list(i[:h]); B += list(i[h:])
    return np.array(A), np.array(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None); ap.add_argument("--out", default="results/paper_stats")
    ap.add_argument("--n-halvings", type=int, default=200)
    a = ap.parse_args(); runs = Path(a.runs); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    excl = {ds: set() for ds in DATASETS}
    if a.exclude:
        f = json.loads(Path(a.exclude).read_text())["flagged_test_idx"]
        excl.update({k: set(v) for k, v in f.items()})

    ci, paired, conf = [], [], []
    rng_ci = np.random.default_rng(1)          # one stream over datasets and models, in this order
    for ds in DATASETS:
        P = {e: load(runs, ds, e, a.seed, excl[ds]) for e in ORDER}
        for e in ORDER:
            _, _, tl, ty = P[e]; yh = tl.argmax(1); n = len(ty)
            bs = [f1_score(ty[i], yh[i], average="macro") for i in (rng_ci.integers(0, n, n) for _ in range(1000))]
            ci.append(dict(dataset=ds, exp=e, n_test=n, acc=(yh == ty).mean(),
                           macro_f1=f1_score(ty, yh, average="macro"),
                           f1_lo=np.percentile(bs, 2.5), f1_hi=np.percentile(bs, 97.5)))
            res = []
            vl, vy = P[e][0], P[e][1]
            for r in range(a.n_halvings):
                A, B = halves(vy, np.random.default_rng(r)); T = fit_temperature(vl[A], vy[A])
                res.append(conformal(softmax(vl[B] / T, 1), vy[B], softmax(tl / T, 1), ty))
            R = pd.DataFrame(res)
            conf.append(dict(dataset=ds, exp=e, n_temp=len(A), n_cal=len(B),
                             **{f"{k}_mean": R[k].mean() for k in R}, **{f"{k}_sd": R[k].std() for k in R}))
        _, _, hl, hy = P["halo"]; ph = hl.argmax(1); n = len(hy)
        for e in ORDER[:-1]:
            pe = P[e][2].argmax(1); rng = np.random.default_rng(0); da, df = [], []
            for _ in range(2000):
                i = rng.integers(0, n, n)
                da.append((ph[i] == hy[i]).mean() - (pe[i] == hy[i]).mean())
                df.append(f1_score(hy[i], ph[i], average="macro") - f1_score(hy[i], pe[i], average="macro"))
            b = int(((ph == hy) & (pe != hy)).sum()); c = int(((ph != hy) & (pe == hy)).sum())
            paired.append(dict(dataset=ds, vs=e, d_acc=100 * ((ph == hy).mean() - (pe == hy).mean()),
                               acc_lo=100 * np.percentile(da, 2.5), acc_hi=100 * np.percentile(da, 97.5),
                               d_f1=100 * (f1_score(hy, ph, average="macro") - f1_score(hy, pe, average="macro")),
                               f1_lo=100 * np.percentile(df, 2.5), f1_hi=100 * np.percentile(df, 97.5),
                               halo_only=b, other_only=c, p_mcnemar=binomtest(b, b + c, 0.5).pvalue if b + c else 1.0))
    pd.DataFrame(ci).to_csv(out / "macro_f1_bootstrap_ci.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_vs_halo.csv", index=False)
    pd.DataFrame(conf).to_csv(out / "conformal_split_validation.csv", index=False)
    print(pd.DataFrame(ci).round(4).to_string()); print(pd.DataFrame(paired).round(3).to_string())
    print(pd.DataFrame(conf).round(3).to_string())


if __name__ == "__main__":
    main()
