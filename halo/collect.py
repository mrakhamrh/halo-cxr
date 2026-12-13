"""Aggregate all finished runs into paper tables + statistics, and pack ONE zip for analysis.

  python -m halo.collect --zip
  -> results/tables/*.csv, results/summary.md, results_bundle_<date>.zip

The zip holds everything needed to write the paper (metrics, predictions, embeddings, XAI examples,
logs, configs, data reports, benchmark, environment), but no images/caches/checkpoints.
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import evaluate as E
from .configs import DATASETS, EXPERIMENTS
from .utils import env_info, save_json

REF = "halo"


def load_runs(root: Path):
    runs = []
    for mj in sorted(root.glob("*/*/seed*/metrics.json")):
        d = mj.parent
        if not (d / "done.flag").exists():
            continue
        m = json.loads(mj.read_text(encoding="utf-8"))
        m["_dir"] = d
        m["_exp_dir"] = d.parent.name
        runs.append(m)
    return runs


def g(d, path, default=np.nan):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def ms(vals, fmt="{:.4f}"):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], dtype=float)
    if len(v) == 0:
        return "", np.nan, np.nan
    if len(v) == 1:
        return fmt.format(v[0]), v[0], 0.0
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}", v.mean(), v.std(ddof=1)


def table(runs, spec, by=("dataset", "_exp_dir")):
    rows = {}
    for r in runs:
        rows.setdefault(tuple(r[k] for k in by), []).append(r)
    out_txt, out_num = [], []
    for key, rs in sorted(rows.items()):
        t = dict(zip(["dataset", "exp"], key))
        t["n_seeds"] = len(rs)
        n = dict(t)
        for col, path in spec.items():
            s, mu, sd = ms([g(r, path) for r in rs])
            t[col] = s
            n[col + "_mean"], n[col + "_std"] = mu, sd
        out_txt.append(t)
        out_num.append(n)
    return pd.DataFrame(out_txt), pd.DataFrame(out_num)


MAIN = {"acc": "test_raw.cls.acc", "bal_acc": "test_raw.cls.bal_acc", "macro_p": "test_raw.cls.macro_p",
        "macro_r": "test_raw.cls.macro_r", "macro_f1": "test_raw.cls.macro_f1", "weighted_f1": "test_raw.cls.weighted_f1",
        "auroc": "test_raw.cls.auroc_macro"}
CALIB = {"ece_raw": "test_raw.calib.ece", "ece_ts": "test_ts.calib.ece", "cw_ece_ts": "test_ts.calib.cw_ece",
         "brier_ts": "test_ts.calib.brier", "nll_ts": "test_ts.calib.nll", "aurc": "test_raw.aurc.aurc",
         "eaurc": "test_raw.aurc.eaurc", "ece_mc": "test_mc.calib.ece", "temperature": "temperature"}
UNC = {"u_total": "uncertainty.total_mean", "u_correct": "uncertainty.total_correct",
       "u_incorrect": "uncertainty.total_incorrect", "u_epistemic": "uncertainty.epistemic_mean",
       "u_aleatoric": "uncertainty.aleatoric_mean", "err_det_auroc_total": "uncertainty.auroc_error_detection_total",
       "err_det_auroc_msp": "uncertainty.auroc_error_detection_msp", "ece_mc": "test_mc.calib.ece"}
SELECT = {f"{k}_{c}": f"test_raw.selective.{c}.{k}" for c in ("80", "90", "95") for k in ("acc", "macro_f1")}
SELECT.update({f"unc_{k}_{c}": f"test_mc.selective_unc.{c}.{k}" for c in ("80", "90", "95") for k in ("acc",)})
CONF = {f"{kind}_{cc}_a10_{q}": f"test_ts.conformal.{kind}_{cc}_a10.{qq}"
        for kind in ("lac", "aps") for cc in ("marg", "cc") for q, qq in (("cov", "coverage"), ("size", "avg_size"))}
SHORT = {"full_acc": "test_raw.cls.acc", "lung_only_acc": "shortcut.lung_only.acc",
         "lungs_removed_acc": "shortcut.lungs_removed.acc", "lungs_removed_f1": "shortcut.lungs_removed.macro_f1"}
CROSS = {"in_domain_auroc": "cross.in_domain_raw.auroc", "cross_auroc": "cross.raw.auroc", "cross_acc": "cross.raw.acc",
         "cross_bal_acc": "cross.raw.bal_acc", "cross_sens": "cross.raw.sensitivity", "cross_spec": "cross.raw.specificity",
         "cross_ece_ts": "cross.ts.ece"}
COST = {"params_M": "params_total", "trainable_M": "params_trainable", "gflops": "gflops",
        "sec_epoch": "sec_per_epoch", "infer_s_det": "infer_sec_per_img_det", "infer_s_mc": "infer_sec_per_img_mc",
        "best_epoch": "best_epoch"}


def xai_table(runs):
    rows = {}
    for r in runs:
        x = r.get("xai")
        if not x:
            continue
        for m in x["methods"]:
            rows.setdefault((r["dataset"], r["_exp_dir"], m), []).append(x[m])
    keys = ["energy_lung", "point_lung", "energy_inf", "point_inf", "auroc_inf", "iou_inf", "dice_inf",
            "deletion_auc", "insertion_auc", "deletion_rand_auc", "insertion_rand_auc"]
    out = []
    for (d, e, m), rs in sorted(rows.items()):
        t = {"dataset": d, "exp": e, "method": m, "n_seeds": len(rs)}
        for k in keys:
            t[k] = ms([q.get(k) for q in rs])[0]
        out.append(t)
    return pd.DataFrame(out)


def ensemble_preds(runs, dataset, exp):
    """seed-ensemble (deep ensemble across seeds) aligned on test idx."""
    P, y, idx = [], None, None
    for r in runs:
        if r["dataset"] != dataset or r["_exp_dir"] != exp:
            continue
        z = np.load(r["_dir"] / "predictions.npz")
        o = np.argsort(z["test_idx"])
        if idx is None:
            idx, y = z["test_idx"][o], z["test_y"][o]
        elif not np.array_equal(idx, z["test_idx"][o]):
            continue
        P.append(E.softmax(z["test_logits"][o]))
    if not P:
        return None
    return np.mean(P, 0), y, idx, len(P)


def stats_tests(runs, datasets, exps, ref=REF, n_boot=2000):
    out = []
    rng = np.random.default_rng(0)
    for d in datasets:
        R = {e: {r["seed"]: r for r in runs if r["dataset"] == d and r["_exp_dir"] == e} for e in exps}
        if ref not in R or not R[ref]:
            continue
        ens_ref = ensemble_preds(runs, d, ref)
        for e in exps:
            if e == ref or not R.get(e):
                continue
            row = {"dataset": d, "ref": ref, "vs": e}
            common = sorted(set(R[ref]) & set(R[e]))
            for name, path in (("acc", "test_raw.cls.acc"), ("macro_f1", "test_raw.cls.macro_f1"),
                               ("ece_ts", "test_ts.calib.ece")):
                a = np.array([g(R[ref][s], path) for s in common])
                b = np.array([g(R[e][s], path) for s in common])
                row[f"d_{name}_mean"] = float((a - b).mean()) if len(common) else np.nan
                row[f"d_{name}_p_paired_t"] = (float(stats.ttest_rel(a, b).pvalue)
                                               if len(common) >= 3 and np.std(a - b) > 0 else np.nan)
            row["n_paired_seeds"] = len(common)
            ens_e = ensemble_preds(runs, d, e)
            if ens_ref and ens_e and np.array_equal(ens_ref[2], ens_e[2]):
                pa, y = ens_ref[0].argmax(1), ens_ref[1]
                pb = ens_e[0].argmax(1)
                ca, cb = pa == y, pb == y
                n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                row["mcnemar_ref_only_correct"], row["mcnemar_other_only_correct"] = n01, n10
                row["mcnemar_p"] = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 > 0 else 1.0
                N = len(y)
                da, df1 = [], []
                for _ in range(n_boot):
                    ii = rng.integers(0, N, N)
                    da.append(ca[ii].mean() - cb[ii].mean())
                    from sklearn.metrics import f1_score
                    df1.append(f1_score(y[ii], pa[ii], average="macro") - f1_score(y[ii], pb[ii], average="macro"))
                row["ens_d_acc"] = float(ca.mean() - cb.mean())
                row["ens_d_acc_ci95"] = [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]
                row["ens_d_f1_ci95"] = [float(np.percentile(df1, 2.5)), float(np.percentile(df1, 97.5))]
            out.append(row)
    return pd.DataFrame(out)


def ensemble_table(runs, datasets, exps):
    out = []
    for d in datasets:
        for e in exps:
            en = ensemble_preds(runs, d, e)
            if not en:
                continue
            p, y, _, k = en
            cm = E.cls_metrics(p, y)
            out.append({"dataset": d, "exp": e, "n_models": k, "acc": cm["acc"], "macro_f1": cm["macro_f1"],
                        "bal_acc": cm["bal_acc"], "auroc": cm["auroc_macro"], "ece": E.ece(p, y),
                        "brier": E.brier(p, y)})
    return pd.DataFrame(out)


def to_md(df, title):
    if df is None or len(df) == 0:
        return f"\n### {title}\n\n(no data)\n"
    try:
        return f"\n### {title}\n\n" + df.to_markdown(index=False) + "\n"
    except Exception:
        return f"\n### {title}\n\n```\n{df.to_string(index=False)}\n```\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--cache-root", default="data_cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--zip-path", default=None)
    ap.add_argument("--include-quick", action="store_true")
    a = ap.parse_args(argv)
    root, out = Path(a.runs), Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    if not a.include_quick:
        runs = [r for r in runs if "__quick" not in r["_exp_dir"]]
    print(f"{len(runs)} finished runs")
    datasets = sorted({r["dataset"] for r in runs})
    exps = sorted({r["_exp_dir"] for r in runs})
    md = [f"# HALO-ViT results summary ({time.strftime('%Y-%m-%d %H:%M')})\n",
          f"finished runs: {len(runs)}; datasets: {datasets}; experiments: {exps}\n",
          "values are mean ± std over seeds (test split).\n"]
    for name, spec in [("main", MAIN), ("calibration", CALIB), ("uncertainty", UNC), ("selective", SELECT),
                       ("conformal", CONF), ("shortcut", SHORT), ("cross_dataset", CROSS), ("cost", COST)]:
        if not runs:
            break
        txt, num = table(runs, spec)
        txt.to_csv(out / "tables" / f"{name}.csv", index=False)
        num.to_csv(out / "tables" / f"{name}_numeric.csv", index=False)
        md.append(to_md(txt, name))
    if runs:
        xt = xai_table(runs)
        xt.to_csv(out / "tables" / "xai.csv", index=False)
        md.append(to_md(xt, "xai (plausibility vs expert/pseudo masks + faithfulness)"))
        et = ensemble_table(runs, datasets, exps)
        et.to_csv(out / "tables" / "seed_ensemble.csv", index=False)
        md.append(to_md(et, "seed ensemble (average of seeds' probabilities)"))
        st = stats_tests(runs, datasets, exps)
        st.to_csv(out / "tables" / "stats_vs_halo.csv", index=False)
        md.append(to_md(st, f"statistics: {REF} vs others (paired t over seeds, McNemar + bootstrap on ensembles)"))
    lit = Path(__file__).resolve().parent.parent / "literature" / "reported_results.csv"
    if lit.exists():
        md.append(to_md(pd.read_csv(lit), "literature (REPORTED numbers, different protocols - do not mix with reproduced rows)"))
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    save_json(env_info(), out / "env_info.json")
    print(f"tables -> {out/'tables'}; summary -> {out/'summary.md'}")

    if a.zip:
        zp = Path(a.zip_path or f"results_bundle_{time.strftime('%Y%m%d_%H%M')}.zip")
        keep_suffix = {".json", ".csv", ".npz", ".log", ".flag", ".md", ".txt"}
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in keep_suffix and "ckpt" not in p.name:
                    z.write(p, Path("runs") / p.relative_to(root))
            for p in out.rglob("*"):
                if p.is_file():
                    z.write(p, Path("results") / p.relative_to(out))
            cr = Path(a.cache_root)
            for p in list(cr.glob("*/prep_report.json")) + list(cr.glob("*/pseudo_mask_report.json")) + \
                    list(cr.glob("*/index.csv")):
                arc = Path("data_cache") / p.relative_to(cr)
                if p.name == "index.csv":   # drop absolute local paths (privacy) but keep everything else
                    df = pd.read_csv(p).drop(columns=["path"], errors="ignore")
                    z.writestr(str(arc), df.to_csv(index=False))
                else:
                    z.write(p, arc)
            z.writestr("experiments_registry.json", json.dumps(EXPERIMENTS, indent=2, default=str))
            if lit.exists():
                z.write(lit, "literature/reported_results.csv")
        mb = zp.stat().st_size / 1e6
        print(f"\nZIP ready: {zp.resolve()} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
