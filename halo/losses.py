"""Losses.

SupCon (Khosla et al., NeurIPS 2020) and the proposed HiBaCon:

  HiBaCon = Hierarchy-aware, class-Balanced supervised Contrastive loss.
  For an anchor i with label y_i and parent pi(y_i) (normal vs. pneumonia family):
    positive weight  w_ik = 1     if y_k = y_i
                     w_ik = beta  if y_k != y_i but pi(y_k) = pi(y_i)   (sibling classes, e.g. bacterial/viral)
                     w_ik = 0     otherwise
    denominator      D_i  = sum_c (1/n_ic) sum_{k in c, k != i} exp(s_ik)    (class-averaged, as in BCL,
                                                                              Zhu et al., CVPR 2022)
    keys             batch embeddings + EMA class prototypes (every class always present)
    L_i = - sum_k w_ik (s_ik - log D_i) / sum_k w_ik ,    s_ik = z_i . z_k / tau
  beta=0, no class averaging, no prototypes  ->  exactly SupCon.

Lung-anchored prior (proposed): attention-pool mass that falls outside the (dilated) lung field,
  L_anat = mean_b sum_i a_bi (1 - m_bi)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_loss(z, y, tau=0.07, parents=None, beta=0.0, class_balanced=False, prototypes=None,
                     num_classes=None):
    z = z.float()
    M = z.shape[0]
    keys, ky = z, y
    if prototypes is not None:
        keys = torch.cat([z, prototypes.float().detach()], 0)
        ky = torch.cat([y, torch.arange(prototypes.shape[0], device=y.device)], 0)
    K = keys.shape[0]
    s = z @ keys.t() / tau                                           # (M,K)
    self_mask = torch.zeros(M, K, dtype=torch.bool, device=z.device)
    self_mask[:, :M] = torch.eye(M, dtype=torch.bool, device=z.device)
    s = s.masked_fill(self_mask, -1e9)

    same = (y[:, None] == ky[None, :]).float()
    w = same
    if parents is not None and beta > 0:
        par = torch.as_tensor(parents, device=y.device)
        sib = (par[y][:, None] == par[ky][None, :]).float() * (1 - same)
        w = same + beta * sib
    w = w.masked_fill(self_mask, 0.0)

    smax = s.max(dim=1, keepdim=True).values.detach()
    e = torch.exp(s - smax).masked_fill(self_mask, 0.0)
    if class_balanced:
        C = num_classes or int(ky.max().item()) + 1
        oh = F.one_hot(ky, C).float()                                 # (K,C)
        per_c = e @ oh                                               # (M,C)
        cnt = (~self_mask).float() @ oh                              # (M,C)
        denom = (per_c / cnt.clamp(min=1)).sum(1, keepdim=True)
    else:
        denom = e.sum(1, keepdim=True)
    log_prob = (s - smax) - torch.log(denom + 1e-12)
    wsum = w.sum(1)
    valid = wsum > 0
    if not valid.any():
        return z.sum() * 0.0
    loss = -(w * log_prob).sum(1)[valid] / wsum[valid]
    return loss.mean()


def logit_adjusted_ce(logits, y, log_prior=None, tau=0.0):
    logits = logits.float()
    if log_prior is not None and tau > 0:
        logits = logits + tau * log_prior.to(logits.device)
    return F.cross_entropy(logits, y)


def anatomy_loss(pool_w, lung_frac):
    """pool_w (B,N) sums to 1; lung_frac (B,N) in [0,1] -> expected attention mass outside the lungs."""
    return (pool_w.float() * (1.0 - lung_frac.float())).sum(1).mean()


def seg_aux_loss(seg_logits, lung_frac):
    return F.binary_cross_entropy_with_logits(seg_logits.float(), lung_frac.float())
