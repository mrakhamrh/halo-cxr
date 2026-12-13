"""Quantitative explainability + shortcut ("Clever Hans") tests.

Saliency methods (all return a (B,gh,gw) map on the patch grid):
  pool      intrinsic attention-pool weights (only for head="pool"; the proposed model)
  gradcam   Grad-CAM on the input tokens of the last block (ViT) / last feature map (CNN)
  rollout   attention rollout (Abnar & Zuidema 2020) -- as used by XConViT
  chefer    gradient-weighted attention relevance (Chefer et al., ICCV 2021, generic rule)

Plausibility metrics (against expert masks, COVID-QU-Ex):
  energy_lung   fraction of saliency inside the lung mask        (all classes)
  point_lung    pointing game against the lung mask
  energy_inf / point_inf / auroc_inf / iou_inf / dice_inf against the COVID-19 infection masks
Faithfulness:
  deletion / insertion AUC (Petsiuk et al. 2018), patches removed/inserted in saliency order,
  blurred image as baseline; a random-order curve is computed as reference.
Shortcut test:
  accuracy on "lung only" (outside the dilated lungs replaced by the image mean) and
  "lungs removed" (inside replaced). A model that still beats chance with the lungs removed
  is using non-pulmonary cues.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score

from .datasets import dilate

METHODS = ("pool", "gradcam", "rollout", "chefer")


def available_methods(model):
    m = ["gradcam"]
    if model.head_type == "pool":
        m = ["pool"] + m
    if model.backbone.is_transformer:
        m += ["rollout", "chefer"]
    return m


def _query(model, out, B, Ntot, device):
    """Which output token(s) the explanation is about: CLS row, or the attention-pool weights."""
    npf = model.backbone.num_prefix
    q = torch.zeros(B, Ntot, device=device)
    if model.head_type == "pool":
        q[:, npf:] = out["pool_w"].detach()
    elif model.head_type == "cls":
        q[:, 0] = 1.0
    else:
        q[:, npf:] = 1.0 / (Ntot - npf)
    return q


def saliency(model, x, target, methods):
    """x (B,1,H,W) on device; target (B,) long. Returns {method: np.ndarray (B,gh,gw)}."""
    model.eval()
    x = x.clone().requires_grad_(True)
    need_attn = any(m in ("rollout", "chefer") for m in methods)
    with torch.enable_grad():
        out = model(x, capture=True)   # capture=True also keeps grads of pre-tokens
        score = out["logits"].gather(1, target[:, None]).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
    gh, gw = out["grid"]
    B = x.shape[0]
    npf = model.backbone.num_prefix
    res = {}
    if "pool" in methods and out["pool_w"] is not None:
        res["pool"] = out["pool_w"].detach().reshape(B, gh, gw)
    if "gradcam" in methods:
        pre = out["pre_tokens"]
        g = pre.grad
        if g is None:
            g = torch.zeros_like(pre)
        if pre.ndim == 4:      # CNN (B,C,h,w)
            w = g.mean((2, 3), keepdim=True)
            cam = F.relu((w * pre).sum(1))
        else:
            t, gt = pre[:, npf:], g[:, npf:]
            w = gt.mean(1, keepdim=True)
            cam = F.relu((w * t).sum(-1)).reshape(B, gh, gw)
        res["gradcam"] = cam.detach()
    if need_attn and out.get("attns"):
        attns = out["attns"]
        Ntot = attns[0].shape[-1]
        q = _query(model, out, B, Ntot, x.device)
        eye = torch.eye(Ntot, device=x.device).expand(B, Ntot, Ntot)
        if "rollout" in methods:
            R = eye.clone()
            for A in attns:
                a = A.detach().float().mean(1)
                a = a + torch.eye(Ntot, device=x.device)
                a = a / a.sum(-1, keepdim=True)
                R = torch.bmm(a, R)
            r = torch.bmm(q[:, None, :], R).squeeze(1)[:, npf:]
            res["rollout"] = r.reshape(B, gh, gw)
        if "chefer" in methods:
            R = eye.clone()
            for A in attns:
                gA = A.grad if A.grad is not None else torch.zeros_like(A)
                cam = (gA.float() * A.detach().float()).clamp(min=0).mean(1)
                R = R + torch.bmm(cam, R)
            r = torch.bmm(q[:, None, :], R).squeeze(1)[:, npf:]
            res["chefer"] = r.reshape(B, gh, gw)
    model.zero_grad(set_to_none=True)
    return {k: v.float().cpu().numpy() for k, v in res.items()}


def _up(sal, H, W):
    t = torch.from_numpy(sal)[:, None].float()
    t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    t = t - t.amin((1, 2), keepdim=True)
    t = t / (t.amax((1, 2), keepdim=True) + 1e-12)
    return t.numpy()


def plausibility(sal_grid, lung, inf=None, has_inf=None):
    """sal_grid (B,gh,gw); lung/inf (B,H,W) binary numpy. Returns per-image dict of arrays."""
    B, H, W = lung.shape
    s = _up(sal_grid, H, W)
    tot = s.reshape(B, -1).sum(1) + 1e-12
    am = s.reshape(B, -1).argmax(1)
    res = {"energy_lung": (s * lung).reshape(B, -1).sum(1) / tot,
           "point_lung": lung.reshape(B, -1)[np.arange(B), am].astype(float)}
    if inf is not None and has_inf is not None and has_inf.any():
        e, p, au, iou, dice = [], [], [], [], []
        for b in np.where(has_inf)[0]:
            m = inf[b] > 0.5
            if m.sum() == 0:
                continue
            sb = s[b]
            e.append((sb * m).sum() / (sb.sum() + 1e-12))
            p.append(float(m.reshape(-1)[am[b]]))
            ds, dm = sb[::4, ::4].ravel(), m[::4, ::4].ravel()
            au.append(roc_auc_score(dm, ds) if 0 < dm.mean() < 1 else np.nan)
            bm = sb >= 0.5
            inter, uni = (bm & m).sum(), (bm | m).sum()
            iou.append(inter / (uni + 1e-12))
            dice.append(2 * inter / (bm.sum() + m.sum() + 1e-12))
        res.update(energy_inf=np.array(e), point_inf=np.array(p), auroc_inf=np.array(au),
                   iou_inf=np.array(iou), dice_inf=np.array(dice))
    return res


@torch.no_grad()
def _probs(model, x):
    return torch.softmax(model(x)["logits"].float(), 1)


def deletion_insertion(model, x, target, sal_grid, steps=10, rng=None):
    """x (B,1,H,W) on device; returns per-image deletion AUC, insertion AUC and random-order AUCs."""
    B, _, H, W = x.shape
    gh, gw = sal_grid.shape[1:]
    blur = TF.gaussian_blur(x, kernel_size=31, sigma=10.0)
    rng = rng or np.random.default_rng(0)
    fr = np.linspace(0, 1, steps + 1)
    out = {"deletion": [], "insertion": [], "deletion_rand": [], "insertion_rand": []}
    for b in range(B):
        orders = {"": np.argsort(-sal_grid[b].ravel(), kind="stable"),
                  "_rand": rng.permutation(gh * gw)}
        for suf, order in orders.items():
            masks = []
            for f in fr:
                k = int(round(f * gh * gw))
                m = np.zeros(gh * gw, dtype=np.float32)
                m[order[:k]] = 1
                masks.append(m.reshape(gh, gw))
            M = torch.from_numpy(np.stack(masks))[:, None].to(x.device)
            M = F.interpolate(M, size=(H, W), mode="nearest")
            xb, bb = x[b:b + 1], blur[b:b + 1]
            dele = xb * (1 - M) + bb * M
            ins = bb * (1 - M) + xb * M
            pd_ = _probs(model, dele)[:, target[b]].cpu().numpy()
            pi_ = _probs(model, ins)[:, target[b]].cpu().numpy()
            out["deletion" + suf].append(float(np.trapezoid(pd_, fr)) if hasattr(np, "trapezoid")
                                         else float(np.trapz(pd_, fr)))
            out["insertion" + suf].append(float(np.trapezoid(pi_, fr)) if hasattr(np, "trapezoid")
                                          else float(np.trapz(pi_, fr)))
    return {k: np.array(v) for k, v in out.items()}


def shortcut_inputs(x, lung, dilate_px=9):
    """x, lung (B,1,H,W) -> (lung_only, lungs_removed) with the per-image mean as filler."""
    m = (dilate(lung, dilate_px) > 0.5).float()
    fill = x.mean((1, 2, 3), keepdim=True)
    return x * m + fill * (1 - m), x * (1 - m) + fill * m
