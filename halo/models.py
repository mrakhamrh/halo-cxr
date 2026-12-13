"""Classifier = backbone + (cls | gated-attention-pool | gap) head + projection head + optional
patch-level lung segmentation head + EMA class prototypes (for HiBaCon)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import build_backbone


class GatedAttentionPool(nn.Module):
    """Ilse et al. (ICML 2018) gated attention pooling over patch tokens.
    Its weights a_i form an *intrinsic* explanation map and are what the lung-anchored prior acts on."""

    def __init__(self, d, hidden=128):
        super().__init__()
        self.V = nn.Linear(d, hidden)
        self.U = nn.Linear(d, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, tok):                      # tok (B,N,D)
        s = self.w(torch.tanh(self.V(tok)) * torch.sigmoid(self.U(tok))).squeeze(-1)
        a = torch.softmax(s, dim=1)
        return (a.unsqueeze(-1) * tok).sum(1), a


class CXRClassifier(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        self.cfg = cfg
        self.backbone = build_backbone(cfg["backbone"], cfg.get("pretrained", True), cfg["img_size"],
                                       cfg.get("backbone_drop", 0.0), cfg.get("lora_r", 0),
                                       cfg.get("lora_alpha", 32), cfg.get("lora_targets"),
                                       cfg.get("train_norms", True))
        d = self.backbone.embed_dim
        self.head_type = cfg["head"]
        self.pool = GatedAttentionPool(d) if self.head_type == "pool" else None
        self.classifier = nn.Sequential(nn.Dropout(cfg.get("head_dropout", 0.0)), nn.Linear(d, num_classes))
        self.projector = None
        if cfg.get("con_weight", 0) > 0:
            pd_ = cfg.get("proj_dim", 128)
            self.projector = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, pd_))
            self.register_buffer("protos", torch.zeros(num_classes, pd_))
            self.register_buffer("protos_init", torch.zeros(num_classes, dtype=torch.bool))
        self.seg_head = nn.Linear(d, 1) if cfg.get("seg_weight", 0) > 0 else None
        self.num_classes = num_classes

    def head_params(self):
        mods = [self.pool, self.classifier, self.projector, self.seg_head]
        return [p for m in mods if m is not None for p in m.parameters() if p.requires_grad]

    def backbone_params(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def features(self, x, capture=False):
        out = self.backbone(x, capture=capture)
        tok = out["tokens"]
        pool_w = None
        if self.head_type == "pool":
            feat, pool_w = self.pool(tok)
        elif self.head_type == "cls" and out["cls"] is not None:
            feat = out["cls"]
        else:
            feat = tok.mean(1)
        out.update(feat=feat, pool_w=pool_w)
        return out

    def forward(self, x, capture=False):
        out = self.features(x, capture)
        out["logits"] = self.classifier(out["feat"])
        if self.projector is not None:
            out["z"] = F.normalize(self.projector(out["feat"]), dim=-1)
        if self.seg_head is not None:
            out["seg_logits"] = self.seg_head(out["tokens"]).squeeze(-1)
        return out

    @torch.no_grad()
    def update_prototypes(self, z, y, momentum=0.9):
        if self.projector is None:
            return
        for c in y.unique():
            zc = F.normalize(z[y == c].mean(0), dim=-1)
            c = int(c)
            if not bool(self.protos_init[c]):
                self.protos[c] = zc
                self.protos_init[c] = True
            else:
                self.protos[c] = F.normalize(momentum * self.protos[c] + (1 - momentum) * zc, dim=-1)


def set_dropout(model: nn.Module, active: bool, scope: str = "all"):
    """Turn (only) Dropout modules on for MC sampling; BatchNorm/LayerNorm stay in eval mode."""
    root = model.classifier if scope == "head" else model
    for m in root.modules():
        if isinstance(m, nn.Dropout):
            m.train(active)


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, trn
