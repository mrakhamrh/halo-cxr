"""Numpy-only metrics so they can be recomputed later from saved predictions.

classification : accuracy, balanced accuracy, macro/weighted P/R/F1, per-class, macro OvR AUROC
calibration    : ECE (15 bins, top-label), classwise-ECE, Brier, NLL, temperature scaling
selective      : risk-coverage, AURC, E-AURC, accuracy/F1 at 80/90/95% coverage (XConViT Tables 8-9)
conformal      : split conformal (LAC & APS), marginal and class-conditional, alpha 0.10/0.05
uncertainty    : predictive entropy, expected (aleatoric) entropy, mutual information (epistemic)
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax as _softmax
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)


def softmax(logits, T=1.0):
    return _softmax(np.asarray(logits, dtype=np.float64) / T, axis=1)


# ----------------------------------------------------------------------------- classification
def cls_metrics(probs, y, class_names=None):
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    pred = probs.argmax(1)
    C = probs.shape[1]
    out = {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "macro_p": precision_score(y, pred, average="macro", zero_division=0),
        "macro_r": recall_score(y, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_p": precision_score(y, pred, average="weighted", zero_division=0),
        "weighted_r": recall_score(y, pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
    }
    try:
        out["auroc_macro"] = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(C)))
    except ValueError:
        out["auroc_macro"] = float("nan")
    names = class_names or [str(c) for c in range(C)]
    f1s = f1_score(y, pred, average=None, labels=list(range(C)), zero_division=0)
    rec = recall_score(y, pred, average=None, labels=list(range(C)), zero_division=0)
    out["per_class_f1"] = {n: float(v) for n, v in zip(names, f1s)}
    out["per_class_recall"] = {n: float(v) for n, v in zip(names, rec)}
    out["confusion"] = confusion_matrix(y, pred, labels=list(range(C))).tolist()
    return out


# ----------------------------------------------------------------------------- calibration
def ece(probs, y, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64)
    conf = probs.max(1)
    acc = (probs.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def classwise_ece(probs, y, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64)
    C = probs.shape[1]
    bins = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for c in range(C):
        p = probs[:, c]
        t = (y == c).astype(float)
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p > lo) & (p <= hi)
            if m.any():
                tot += m.mean() * abs(t[m].mean() - p[m].mean())
    return float(tot / C)


def brier(probs, y):
    probs = np.asarray(probs, dtype=np.float64)
    oh = np.eye(probs.shape[1])[y]
    return float(((probs - oh) ** 2).sum(1).mean())


def nll(probs, y):
    probs = np.asarray(probs, dtype=np.float64)
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def calib_metrics(probs, y):
    return {"ece": ece(probs, y), "cw_ece": classwise_ece(probs, y), "brier": brier(probs, y), "nll": nll(probs, y)}


def fit_temperature(logits, y, max_iter=200):
    """Guo et al. (2017) temperature scaling, fitted on the validation set (CPU, float64)."""
    import torch
    lg = torch.tensor(np.asarray(logits), dtype=torch.float64)
    yt = torch.tensor(np.asarray(y), dtype=torch.long)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / logT.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(logT.exp().item())
    return T if np.isfinite(T) and 0.05 < T < 20 else 1.0


# ----------------------------------------------------------------------------- uncertainty
def entropy(p, axis=-1):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1)
    return -(p * np.log(p)).sum(axis)


def mc_decompose(mc_probs):
    """mc_probs (T,N,C) -> mean probs, total (predictive entropy), aleatoric (expected entropy),
    epistemic (mutual information). Entropies normalised by log(C) to lie in [0,1]."""
    mc = np.asarray(mc_probs, dtype=np.float64)
    C = mc.shape[-1]
    mean = mc.mean(0)
    tot = entropy(mean) / np.log(C)
    ale = entropy(mc).mean(0) / np.log(C)
    return mean, tot, ale, np.clip(tot - ale, 0, None)


# ----------------------------------------------------------------------------- selective prediction
def risk_coverage(probs, y, score=None):
    """score: higher = more confident. Defaults to max softmax probability."""
    probs = np.asarray(probs)
    conf = probs.max(1) if score is None else np.asarray(score)
    order = np.argsort(-conf, kind="stable")
    err = (probs.argmax(1) != y).astype(float)[order]
    n = len(y)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return cov, risk, order


def aurc(probs, y, score=None):
    cov, risk, _ = risk_coverage(probs, y, score)
    a = float(risk.mean())
    r = float((probs.argmax(1) != y).mean())
    opt = r + (1 - r) * np.log(1 - r + 1e-12) if r > 0 else 0.0     # optimal AURC (Geifman et al. 2019)
    return {"aurc": a, "eaurc": a - opt}


def selective_at(probs, y, coverages=(0.8, 0.9, 0.95), score=None):
    probs = np.asarray(probs)
    conf = probs.max(1) if score is None else np.asarray(score)
    order = np.argsort(-conf, kind="stable")
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        sel = order[:k]
        pr = probs[sel].argmax(1)
        out[f"{int(c*100)}"] = {"acc": accuracy_score(y[sel], pr),
                                "macro_f1": f1_score(y[sel], pr, average="macro", zero_division=0),
                                "n": int(k)}
    return out


# ----------------------------------------------------------------------------- conformal prediction
def _scores(probs, kind, rng=None):
    probs = np.asarray(probs, dtype=np.float64)
    if kind == "lac":
        return 1.0 - probs                                            # (N,C): score of each label
    # APS (Romano et al., 2020), randomised
    rng = rng or np.random.default_rng(0)
    order = np.argsort(-probs, axis=1)
    sp = np.take_along_axis(probs, order, 1)
    cum = np.cumsum(sp, 1)
    u = rng.random((probs.shape[0], 1))
    sc_sorted = cum - u * sp
    sc = np.empty_like(sc_sorted)
    np.put_along_axis(sc, order, sc_sorted, 1)
    return sc


def _q(s, alpha):
    n = len(s)
    if n == 0:
        return np.inf
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(np.sort(s)[k - 1])


def conformal(cal_probs, cal_y, test_probs, test_y, alpha=0.1, kind="aps", class_conditional=False):
    cal_s = _scores(cal_probs, kind, np.random.default_rng(1))
    te_s = _scores(test_probs, kind, np.random.default_rng(2))
    C = cal_probs.shape[1]
    cs = cal_s[np.arange(len(cal_y)), cal_y]
    if class_conditional:
        qs = np.array([_q(cs[cal_y == c], alpha) for c in range(C)])
        sets = te_s <= qs[None, :]
    else:
        sets = te_s <= _q(cs, alpha)
    cover = sets[np.arange(len(test_y)), test_y]
    size = sets.sum(1)
    return {
        "coverage": float(cover.mean()),
        "avg_size": float(size.mean()),
        "singleton_rate": float((size == 1).mean()),
        "empty_rate": float((size == 0).mean()),
        "class_coverage": [float(cover[test_y == c].mean()) if (test_y == c).any() else float("nan")
                           for c in range(C)],
    }


def conformal_suite(cal_probs, cal_y, test_probs, test_y):
    out = {}
    for kind in ("lac", "aps"):
        for cc in (False, True):
            for a in (0.1, 0.05):
                out[f"{kind}_{'cc' if cc else 'marg'}_a{int(a*100):02d}"] = conformal(
                    cal_probs, cal_y, test_probs, test_y, a, kind, cc)
    return out


# ----------------------------------------------------------------------------- binary (cross-dataset)
def binary_from_multiclass(probs, normal_idx):
    """P(abnormal) = 1 - P(normal)."""
    return 1.0 - np.asarray(probs)[:, normal_idx]


def binary_metrics(p_abn, y_abn):
    p_abn = np.asarray(p_abn, dtype=np.float64)
    pred = (p_abn >= 0.5).astype(int)
    out = {"acc": accuracy_score(y_abn, pred), "bal_acc": balanced_accuracy_score(y_abn, pred),
           "f1": f1_score(y_abn, pred, zero_division=0),
           "sensitivity": recall_score(y_abn, pred, zero_division=0),
           "specificity": recall_score(1 - y_abn, 1 - pred, zero_division=0)}
    try:
        out["auroc"] = roc_auc_score(y_abn, p_abn)
    except ValueError:
        out["auroc"] = float("nan")
    p2 = np.stack([1 - p_abn, p_abn], 1)
    out["ece"] = ece(p2, y_abn)
    return out


def full_report(probs, y, class_names, cal_probs=None, cal_y=None, unc_score=None):
    r = {"cls": cls_metrics(probs, y, class_names), "calib": calib_metrics(probs, y),
         "selective": selective_at(probs, y), **{"aurc": aurc(probs, y)}}
    if unc_score is not None:
        r["selective_unc"] = selective_at(probs, y, score=-np.asarray(unc_score))
        r["aurc_unc"] = aurc(probs, y, score=-np.asarray(unc_score))
    if cal_probs is not None:
        r["conformal"] = conformal_suite(cal_probs, cal_y, probs, y)
    return r
