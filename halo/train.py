"""Train + fully evaluate ONE experiment on ONE dataset with ONE seed.

  python -m halo.train --exp halo --dataset kermany --seed 0
  python -m halo.train --exp xconvit --dataset covidqu --seed 0

Writes runs/<dataset>/<exp>/seed<k>/:
  config.json, train.log, history.csv, metrics.json, predictions.npz, embeddings.npz,
  xai_examples.npz, ckpt_trainable.pt (optional), done.flag
Everything needed for the paper (tables, stats tests, figures) is recomputable from these files.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from logging import shutdown as logging_shutdown
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import evaluate as E
from . import xai as X
from .configs import DATASETS, get_config
from .datasets import CXRDataset, class_counts, dilate, make_loader, patch_fraction
from .losses import anatomy_loss, contrastive_loss, logit_adjusted_ce, seg_aux_loss
from .models import CXRClassifier, count_params, set_dropout
from .utils import Timer, empty_cache, env_info, get_device, get_logger, save_json, seed_everything, sync


# ----------------------------------------------------------------------------- helpers
def autocast_ctx(dev, enabled):
    if not enabled:
        return contextlib.nullcontext()
    try:
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float16
        return torch.autocast(device_type=dev.type, dtype=dt)
    except Exception:
        return contextlib.nullcontext()


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    keep = {k: v.detach().cpu().clone() for k, v in sd.items()
            if k in names or k.endswith("protos") or k.endswith("protos_init")}
    return keep


@torch.no_grad()
def run_eval(model, loader, dev, transform=None, want_feat=False):
    model.eval()
    L, Y, I, Fe, Z = [], [], [], [], []
    for b in loader:
        x = b["image"].to(dev)
        if transform is not None:
            x = transform(x, b["lung"].to(dev))
        out = model(x)
        L.append(out["logits"].float().cpu())
        Y.append(b["label"])
        I.append(b["idx"])
        if want_feat:
            Fe.append(out["feat"].float().cpu())
            if "z" in out:
                Z.append(out["z"].float().cpu())
    res = {"logits": torch.cat(L).numpy(), "y": torch.cat(Y).numpy(), "idx": torch.cat(I).numpy()}
    if want_feat:
        res["feat"] = torch.cat(Fe)
        res["z"] = torch.cat(Z).numpy() if Z else None
    return res


@torch.no_grad()
def mc_dropout(model, loader, dev, T, scope, feats=None):
    """Returns (T,N,C) probabilities. scope='head' re-samples only the classifier dropout on cached
    features (identical result to full passes when dropout exists only in the head)."""
    model.eval()
    if scope == "head" and feats is not None:
        set_dropout(model, True, "head")
        out = []
        f = feats.to(dev)
        for _ in range(T):
            ps = []
            for s in range(0, len(f), 512):
                ps.append(torch.softmax(model.classifier(f[s:s + 512]).float(), 1).cpu())
            out.append(torch.cat(ps))
        set_dropout(model, False, "all")
        return torch.stack(out).numpy()
    set_dropout(model, True, "all")
    allp = []
    for b in loader:
        x = b["image"].to(dev)
        allp.append(torch.stack([torch.softmax(model(x)["logits"].float(), 1).cpu() for _ in range(T)]))
    set_dropout(model, False, "all")
    return torch.cat(allp, 1).numpy()


def lr_lambda_factory(total, warm):
    def f(step):
        if warm > 0 and step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def pick_xai_indices(ds, n, seed=0):
    """all infection-mask images first (they carry the strongest ground truth), then stratified fill."""
    rng = np.random.default_rng(seed)
    pos = np.arange(len(ds))
    inf_first = pos[ds.inf_row >= 0]
    rng.shuffle(inf_first)
    chosen = list(inf_first[: n // 2]) if len(inf_first) else []
    rest = np.setdiff1d(pos, chosen)
    need = n - len(chosen)
    if need > 0 and len(rest):
        labs = ds.labels[rest]
        for c in np.unique(labs):
            rc = rest[labs == c]
            k = int(round(need * len(rc) / len(rest)))
            chosen += list(rng.choice(rc, min(k, len(rc)), replace=False))
    return np.array(sorted(chosen[:n]))


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-root", default="data_cache")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--backbone")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--mc-samples", type=int)
    ap.add_argument("--xai-n", type=int)
    ap.add_argument("--faith-n", type=int)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-eval-samples", type=int)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-xai", action="store_true")
    ap.add_argument("--no-cross", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing (less GPU memory, same maths, slower); used automatically after a CUDA OOM")
    ap.add_argument("--allow-patient-overlap", action="store_true",
                    help="allow a cache whose splits share patients (side analysis only)")
    ap.add_argument("--tag", default="", help="suffix for the run folder (e.g. quick)")
    a = ap.parse_args(argv)

    ov = dict(epochs=a.epochs, batch_size=a.batch_size, img_size=a.img_size, backbone=a.backbone,
              num_workers=a.num_workers, mc_samples=a.mc_samples, xai_n=a.xai_n, faith_n=a.faith_n)
    if a.no_pretrained:
        ov["pretrained"] = False
    if a.amp:
        ov["amp"] = True
    cfg = get_config(a.exp, a.dataset, ov)
    cfg.update(seed=a.seed, max_train_samples=a.max_train_samples, max_eval_samples=a.max_eval_samples)
    exp_dir = a.exp + (f"__{a.tag}" if a.tag else "")
    out = Path(a.out_root) / a.dataset / exp_dir / f"seed{a.seed}"
    if (out / "done.flag").exists() and not a.force:
        print(f"[skip] {out} already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"{a.exp}-{a.dataset}-{a.seed}", out / "train.log")

    def _hook(t, v, tb):   # every crash ends up in train.log (and therefore in the results zip)
        import traceback
        log.error("CRASH:\n" + "".join(traceback.format_exception(t, v, tb)))
        oom = isinstance(v, torch.cuda.OutOfMemoryError) or "out of memory" in str(v).lower()
        if oom:
            log.error("CUDA out of memory -> run_experiments will retry this run with --grad-ckpt")
            logging_shutdown()
            os._exit(42)
        sys.__excepthook__(t, v, tb)
    sys.excepthook = _hook
    seed_everything(a.seed)
    dev = get_device()
    cache = Path(a.cache_root) / a.dataset
    C = len(cfg["classes"])
    # ---- guard against patient leakage (e.g. the official Kermany split shares patients)
    rep_p = cache / "prep_report.json"
    prep = __import__("json").loads(rep_p.read_text()) if rep_p.exists() else {}
    leak = int(prep.get("patient_overlap_train_test", 0) or 0) + int(prep.get("patient_overlap_train_val", 0) or 0)
    if leak > 0 and not a.allow_patient_overlap:
        log.error(f"{cache} has {leak} patient IDs shared between splits (split_mode={prep.get('split_mode')}). "
                  f"Rebuild it with:  python -m halo.data_prep --dataset {a.dataset} --root <folder> "
                  f"--out {cache} --kermany-split grouped   (or pass --allow-patient-overlap for a side analysis)")
        raise SystemExit(3)
    cfg["data_split"] = {"split_mode": prep.get("split_mode", "official"), "patient_overlap": leak,
                         "counts": prep.get("counts")}
    cfg["device"] = str(dev)
    cfg["env"] = env_info()
    save_json(cfg, out / "config.json")
    log.info(f"== {a.exp} on {a.dataset} seed {a.seed} | device {dev} | {cfg['desc']}")

    # ---------------------------------------------------------------- data
    nw = cfg["num_workers"]
    tr_ds = CXRDataset(cache, "train", cfg["img_size"], train=True, n_views=cfg["n_views"],
                       rotate=cfg["aug_rotate"], hflip=cfg["aug_hflip"], scale=cfg["aug_scale"],
                       max_samples=a.max_train_samples, seed=a.seed)
    va_ds = CXRDataset(cache, "val", cfg["img_size"], max_samples=a.max_eval_samples, seed=a.seed)
    te_ds = CXRDataset(cache, "test", cfg["img_size"], max_samples=a.max_eval_samples, seed=a.seed,
                       return_inf=True)
    bs = cfg["batch_size"]
    tr_dl = make_loader(tr_ds, bs, True, nw, drop_last=True)
    va_dl = make_loader(va_ds, 32, False, nw)
    te_dl = make_loader(te_ds, 32, False, nw)
    counts = np.bincount(tr_ds.labels, minlength=C)
    log_prior = torch.tensor(np.log(counts / counts.sum() + 1e-12), dtype=torch.float32)
    lung_available = bool(tr_ds.has_lung.mean() > 0.99)
    if (cfg["anat_weight"] > 0 or cfg["seg_weight"] > 0) and not lung_available:
        msg = (f"{a.dataset} has no lung masks yet, but '{a.exp}' needs them. Run first:\n"
               f"  python -m halo.segmenter train --covidqu {a.cache_root}/covidqu --out runs/segmenter\n"
               f"  python -m halo.segmenter predict --ckpt runs/segmenter/unet.pt --target {cache}")
        log.error(msg)
        raise SystemExit(2)
    log.info(f"train {len(tr_ds)} val {len(va_ds)} test {len(te_ds)} | class counts {counts.tolist()}")

    # ---------------------------------------------------------------- model / optim
    model = CXRClassifier(cfg, C)
    if a.grad_ckpt:
        model.backbone.enable_grad_ckpt()
        cfg["grad_ckpt"] = True
        log.info("gradient checkpointing ON")
    model = model.to(dev)
    n_tot, n_trn = count_params(model)
    log.info(f"params total {n_tot/1e6:.2f}M trainable {n_trn/1e6:.2f}M")
    groups = []
    if model.backbone_params():
        groups.append({"params": model.backbone_params(), "lr": cfg["lr_backbone"]})
    groups.append({"params": model.head_params(), "lr": cfg["lr_head"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(1, len(tr_dl))
    total = cfg["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, int(cfg["warmup_epochs"] * steps_per_epoch)))
    parents = cfg["parents"]

    # ---------------------------------------------------------------- train
    best, best_state, best_ep, bad = (-1.0, 1e9), None, -1, 0
    hist, t_all = [], Timer()
    ep_times = []
    if os.environ.get("HALO_FAKE_OOM") and not a.grad_ckpt:      # self-test hook for the OOM retry path
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
    for ep in range(cfg["epochs"]):
        model.train()
        t_ep = Timer()
        agg = {"loss": 0.0, "ce": 0.0, "con": 0.0, "anat": 0.0, "seg": 0.0}
        nb = 0
        for b in tr_dl:
            V = b["image"].shape[1]
            x = b["image"].flatten(0, 1).to(dev, non_blocking=True)
            y = b["label"].repeat_interleave(V).to(dev)
            with autocast_ctx(dev, cfg["amp"]):
                out_ = model(x)
            l_ce = logit_adjusted_ce(out_["logits"], y, log_prior, cfg["logit_adjust_tau"])
            loss = cfg["ce_weight"] * l_ce
            l_con = l_an = l_sg = torch.zeros((), device=dev)
            if cfg["con_weight"] > 0:
                protos = None
                if cfg["prototypes"] and bool(model.protos_init.all()):
                    protos = model.protos
                l_con = contrastive_loss(out_["z"], y, cfg["con_tau"], parents,
                                         cfg["hier_beta"] if cfg["con_type"] == "hibacon" else 0.0,
                                         cfg["class_balanced"], protos, C)
                loss = loss + cfg["con_weight"] * l_con
            if cfg["anat_weight"] > 0 or cfg["seg_weight"] > 0:
                lung = b["lung"].flatten(0, 1).to(dev)
                grid = out_["grid"]
                if cfg["anat_weight"] > 0 and out_["pool_w"] is not None:
                    frac_d = patch_fraction(dilate(lung, cfg["mask_dilate_px"]), grid)
                    l_an = anatomy_loss(out_["pool_w"], frac_d)
                    loss = loss + cfg["anat_weight"] * l_an
                if cfg["seg_weight"] > 0:
                    l_sg = seg_aux_loss(out_["seg_logits"], patch_fraction(lung, grid))
                    loss = loss + cfg["seg_weight"] * l_sg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], cfg["grad_clip"])
            opt.step()
            sched.step()
            if cfg["con_weight"] > 0 and cfg["prototypes"]:
                model.update_prototypes(out_["z"].detach().float(), y)
            for k, v in zip(agg, [loss, l_ce, l_con, l_an, l_sg]):
                agg[k] += float(v.detach())
            nb += 1
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("loss is NaN/inf")
        sync(dev)
        ve = run_eval(model, va_dl, dev)
        vp = E.softmax(ve["logits"])
        vm = E.cls_metrics(vp, ve["y"])
        vloss = E.nll(vp, ve["y"])
        et = t_ep.elapsed()
        ep_times.append(et)
        row = {"epoch": ep + 1, **{f"train_{k}": v / max(1, nb) for k, v in agg.items()},
               "val_acc": vm["acc"], "val_macro_f1": vm["macro_f1"], "val_nll": vloss,
               "lr": opt.param_groups[-1]["lr"], "sec": et}
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        log.info(f"ep {ep+1:02d} loss {row['train_loss']:.4f} (ce {row['train_ce']:.3f} con {row['train_con']:.3f} "
                 f"anat {row['train_anat']:.3f} seg {row['train_seg']:.3f}) | val acc {vm['acc']:.4f} "
                 f"F1 {vm['macro_f1']:.4f} nll {vloss:.4f} | {et/60:.1f} min")
        score = (vm["macro_f1"], -vloss)
        if score[0] > best[0] or (score[0] == best[0] and score[1] > best[1]):
            best, best_ep, bad = score, ep + 1, 0
            best_state = trainable_state(model)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log.info(f"early stop at epoch {ep+1} (best {best_ep})")
                break
    train_minutes = t_all.elapsed() / 60
    model.load_state_dict(best_state, strict=False)
    if not a.no_ckpt:
        try:
            torch.save(best_state, out / "ckpt_trainable.pt")
        except Exception as e:   # e.g. disk full: keep going, the evaluation matters more
            log.warning(f"could not save checkpoint ({e}); continuing without it")

    # ---------------------------------------------------------------- evaluation
    log.info("evaluating ...")
    t_inf = Timer()
    ve = run_eval(model, va_dl, dev)
    te = run_eval(model, te_dl, dev, want_feat=True)
    sync(dev)
    det_sec = t_inf.elapsed() / (len(va_ds) + len(te_ds))
    T = E.fit_temperature(ve["logits"], ve["y"])
    names = cfg["classes"]
    vp, vpt = E.softmax(ve["logits"]), E.softmax(ve["logits"], T)
    tp, tpt = E.softmax(te["logits"]), E.softmax(te["logits"], T)
    t_mc = Timer()
    mc = mc_dropout(model, te_dl, dev, cfg["mc_samples"], cfg["mc_scope"], te["feat"])
    sync(dev)
    mc_sec = t_mc.elapsed() / len(te_ds)
    mc_mean, u_tot, u_ale, u_epi = E.mc_decompose(mc)
    yt = te["y"]
    correct = mc_mean.argmax(1) == yt
    metrics = {
        "exp": a.exp, "dataset": a.dataset, "seed": a.seed, "best_epoch": best_ep,
        "data_split": cfg["data_split"], "grad_ckpt": bool(cfg.get("grad_ckpt", False)), "n_train": len(tr_ds), "n_val": len(va_ds), "n_test": len(te_ds),
        "epochs_run": len(hist), "train_minutes": train_minutes, "sec_per_epoch": float(np.mean(ep_times)),
        "params_total": n_tot, "params_trainable": n_trn, "temperature": T,
        "infer_sec_per_img_det": det_sec,
        "infer_sec_per_img_mc": mc_sec + det_sec, "mc_samples": cfg["mc_samples"], "mc_scope": cfg["mc_scope"],
        "val": E.cls_metrics(vp, ve["y"], names),
        "test_raw": E.full_report(tp, yt, names, vp, ve["y"]),
        "test_ts": E.full_report(tpt, yt, names, vpt, ve["y"]),
        "test_mc": E.full_report(mc_mean, yt, names, unc_score=u_tot),
        "uncertainty": {
            "total_mean": float(u_tot.mean()), "aleatoric_mean": float(u_ale.mean()),
            "epistemic_mean": float(u_epi.mean()),
            "total_correct": float(u_tot[correct].mean()) if correct.any() else None,
            "total_incorrect": float(u_tot[~correct].mean()) if (~correct).any() else None,
            "auroc_error_detection_total": _safe_auc(~correct, u_tot),
            "auroc_error_detection_epistemic": _safe_auc(~correct, u_epi),
            "auroc_error_detection_msp": _safe_auc(~correct, 1 - tp.max(1)),
        },
    }
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.zeros(1, 1, cfg["img_size"], cfg["img_size"], device=dev))
        metrics["gflops"] = fc.get_total_flops() / 2e9    # MACs-based GFLOPs convention
    except Exception as e:
        log.info(f"flop count skipped: {e}")
    pred_store = {"test_idx": te["idx"], "test_y": yt, "test_logits": te["logits"].astype(np.float32),
                  "val_idx": ve["idx"], "val_y": ve["y"], "val_logits": ve["logits"].astype(np.float32),
                  "temperature": np.array([T]), "mc_probs": mc.astype(np.float16),
                  "u_total": u_tot.astype(np.float32), "u_aleatoric": u_ale.astype(np.float32),
                  "u_epistemic": u_epi.astype(np.float32)}
    log.info(f"TEST raw acc {metrics['test_raw']['cls']['acc']:.4f} F1 {metrics['test_raw']['cls']['macro_f1']:.4f} "
             f"ECE {metrics['test_raw']['calib']['ece']:.4f} -> TS ECE {metrics['test_ts']['calib']['ece']:.4f} (T={T:.2f})")

    # embeddings (t-SNE / UMAP figures)
    rng = np.random.default_rng(a.seed)
    sel = rng.choice(len(yt), min(cfg["embed_n"], len(yt)), replace=False)
    emb = {"idx": te["idx"][sel], "y": yt[sel], "feat": te["feat"].numpy()[sel].astype(np.float16)}
    if te["z"] is not None:
        emb["z"] = te["z"][sel].astype(np.float16)
    np.savez_compressed(out / "embeddings.npz", **emb)
    del te["feat"]

    # shortcut test
    if bool(te_ds.has_lung.mean() > 0.99):
        lo = run_eval(model, te_dl, dev, transform=lambda x, m: X.shortcut_inputs(x, m, cfg["mask_dilate_px"])[0])
        nl = run_eval(model, te_dl, dev, transform=lambda x, m: X.shortcut_inputs(x, m, cfg["mask_dilate_px"])[1])
        metrics["shortcut"] = {"lung_only": E.cls_metrics(E.softmax(lo["logits"]), yt, names),
                               "lungs_removed": E.cls_metrics(E.softmax(nl["logits"]), yt, names),
                               "pseudo_masks": bool(te_ds.df.get("lung_pseudo", pd.Series([0])).max() > 0)}
        pred_store["shortcut_lung_only_logits"] = lo["logits"].astype(np.float32)
        pred_store["shortcut_no_lung_logits"] = nl["logits"].astype(np.float32)
        log.info(f"shortcut: lung-only acc {metrics['shortcut']['lung_only']['acc']:.4f} | "
                 f"lungs-removed acc {metrics['shortcut']['lungs_removed']['acc']:.4f}")

    # cross-dataset generalisation (binary normal vs abnormal)
    other = "kermany" if a.dataset == "covidqu" else "covidqu"
    ocache = Path(a.cache_root) / other
    if not a.no_cross and (ocache / "index.csv").exists():
        o_ds = CXRDataset(ocache, "test", cfg["img_size"], max_samples=a.max_eval_samples, seed=a.seed)
        oe = run_eval(model, make_loader(o_ds, 32, False, nw), dev)
        ni_src, ni_tgt = DATASETS[a.dataset]["normal_idx"], DATASETS[other]["normal_idx"]
        y_abn = (oe["y"] != ni_tgt).astype(int)
        metrics["cross"] = {"target": other, "n_target_test": len(o_ds),
                            "raw": E.binary_metrics(E.binary_from_multiclass(E.softmax(oe["logits"]), ni_src), y_abn),
                            "ts": E.binary_metrics(E.binary_from_multiclass(E.softmax(oe["logits"], T), ni_src), y_abn)}
        # in-domain binary reference
        yin = (yt != ni_src).astype(int)
        metrics["cross"]["in_domain_raw"] = E.binary_metrics(E.binary_from_multiclass(tp, ni_src), yin)
        pred_store.update(cross_idx=oe["idx"], cross_y=oe["y"], cross_logits=oe["logits"].astype(np.float32))
        log.info(f"cross -> {other}: AUROC {metrics['cross']['raw']['auroc']:.4f} acc {metrics['cross']['raw']['acc']:.4f}")
    np.savez_compressed(out / "predictions.npz", **pred_store)

    # quantitative XAI
    if not a.no_xai and cfg["xai_n"] > 0:
        try:
            metrics["xai"] = run_xai(model, te_ds, cfg, dev, out, log, a.seed)
        except Exception as e:  # never lose a finished training run because of XAI
            log.exception(f"XAI failed: {e}")
            metrics["xai_error"] = repr(e)

    metrics["total_minutes"] = t_all.elapsed() / 60
    save_json(metrics, out / "metrics.json")
    (out / "done.flag").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log.info(f"done in {metrics['total_minutes']:.1f} min -> {out}")
    empty_cache(dev)


def _safe_auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def run_xai(model, te_ds, cfg, dev, out, log, seed):
    methods = X.available_methods(model)
    sel = pick_xai_indices(te_ds, min(cfg["xai_n"], len(te_ds)), seed=0)   # same images for every run
    sub = torch.utils.data.Subset(te_ds, sel.tolist())
    dl = torch.utils.data.DataLoader(sub, batch_size=8, shuffle=False, num_workers=0)
    per = {m: {} for m in methods}
    pc_energy = {m: {c: [] for c in range(len(cfg["classes"]))} for m in methods}
    faith = {m: {} for m in methods}
    examples = {"idx": [], "label": [], "pred": [], **{m: [] for m in methods}}
    n_faith, t = 0, Timer()
    rng = np.random.default_rng(0)
    for b in dl:
        x = b["image"].to(dev)
        y = b["label"].to(dev)
        lung = (b["lung"][:, 0] > 0.5).numpy()
        inf = b["inf"][:, 0].numpy()
        has_inf = b["has_inf"].numpy().astype(bool)
        sal = X.saliency(model, x, y, methods)                      # plausibility: explain the true class
        with torch.no_grad():
            pred = model(x)["logits"].argmax(1)
        for m, s in sal.items():
            r = X.plausibility(s, lung, inf, has_inf)
            for k, v in r.items():
                per[m].setdefault(k, []).extend(np.asarray(v).tolist())
            for c, e in zip(b["label"].numpy(), r["energy_lung"]):
                pc_energy[m][int(c)].append(float(e))
        if len(examples["idx"]) < 24:
            examples["idx"] += b["idx"].tolist()
            examples["label"] += b["label"].tolist()
            examples["pred"] += pred.cpu().tolist()
            for m in methods:
                examples[m] += list(sal[m].astype(np.float16))
        if n_faith < cfg["faith_n"]:
            k = min(len(x), cfg["faith_n"] - n_faith)
            salp = X.saliency(model, x[:k], pred[:k], methods)          # faithfulness: explain the prediction
            for m, s in salp.items():
                r = X.deletion_insertion(model, x[:k], pred[:k].cpu().numpy(), s, rng=rng)
                for kk, v in r.items():
                    faith[m].setdefault(kk, []).extend(v.tolist())
            n_faith += k
    res = {"methods": methods, "n_images": int(len(sel)),
           "n_with_infection_mask": int((te_ds.inf_row[sel] >= 0).sum()),
           "lung_masks_are_pseudo": bool(te_ds.df.get("lung_pseudo", pd.Series([0])).max() > 0),
           "minutes": t.elapsed() / 60}
    for m in methods:
        res[m] = {k: float(np.nanmean(v)) if len(v) else None for k, v in per[m].items()}
        res[m].update({f"{k}_auc": float(np.mean(v)) for k, v in faith[m].items()})
        res[m]["energy_lung_per_class"] = {cfg["classes"][c]: (float(np.mean(v)) if v else None)
                                           for c, v in pc_energy[m].items()}
    ex = {"idx": np.array(examples["idx"][:24]), "label": np.array(examples["label"][:24]),
          "pred": np.array(examples["pred"][:24])}
    for m in methods:
        ex[m] = np.stack(examples[m][:24])
    np.savez_compressed(out / "xai_examples.npz", **ex)
    log.info("XAI: " + " | ".join(f"{m}: E_lung {res[m].get('energy_lung', 0):.3f} "
                                  f"del {res[m].get('deletion_auc', float('nan')):.3f}" for m in methods))
    return res


if __name__ == "__main__":
    main()
