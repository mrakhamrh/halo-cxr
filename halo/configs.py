"""Experiment registry.

Every experiment is a dict of hyper-parameters on top of BASE. The same registry drives
train.py (one run), run_experiments.py (the whole plan), bench.py (time estimates) and
collect.py (tables). Keep names stable: they become folder names and table rows.

Priorities (tiers):
  P0 = minimum set for the paper (main table + key ablations + XConViT reproduction)
  P1 = extra baselines and loss ablations
  P2 = nice-to-have (expensive / extra ViT variants)
"""
from __future__ import annotations

import copy

DATASETS = {
    # class order is fixed; "parents" defines the 2-level hierarchy used by HiBaCon
    # (0 = normal, 1 = abnormal/pneumonia family).
    "covidqu": {"classes": ["COVID-19", "Non-COVID", "Normal"], "parents": [1, 1, 0], "normal_idx": 2},
    "kermany": {"classes": ["Bacterial", "Viral", "Normal"], "parents": [1, 1, 0], "normal_idx": 2},
}

BASE = dict(
    # data
    img_size=224,
    n_views=1,                 # >=2 for contrastive runs (two augmented views per image)
    aug_rotate=15.0,           # XConViT: random rotation up to 15 deg
    aug_hflip=0.5,             # XConViT: horizontal flip p=0.5
    aug_scale=(1.0, 1.0),      # optional random zoom (kept off for parity with XConViT)
    batch_size=16,             # XConViT: 16
    num_workers=4,
    # model
    backbone="vit_b16_in21k",
    pretrained=True,
    head="cls",                # cls | pool (gated attention pooling over patch tokens) | gap
    head_dropout=0.3,          # XConViT: dropout 0.3 (also used for MC dropout)
    backbone_drop=0.0,         # proj-dropout inside ViT blocks (MC dropout over backbone if >0)
    proj_dim=128,
    lora_r=0,                  # 0 = full fine-tuning
    lora_alpha=32,
    lora_targets=None,         # None = auto (qkv / q_proj+v_proj / query+value)
    train_norms=True,          # with LoRA: keep LayerNorm params trainable
    # optimisation
    lr_backbone=5e-5,          # XConViT: AdamW lr 5e-5, wd 0.003, cosine
    lr_head=5e-5,
    weight_decay=0.003,
    warmup_epochs=0.0,
    epochs={"kermany": 25, "covidqu": 12},
    patience=5,                # early stopping on val macro-F1
    grad_clip=1.0,
    amp=False,
    # loss
    ce_weight=1.0,
    logit_adjust_tau=0.0,      # >0 = logit-adjusted CE (Menon et al., ICLR 2021) for imbalance
    con_weight=0.0,
    con_type="supcon",         # supcon | hibacon
    con_tau=0.07,              # XConViT: 0.07
    hier_beta=0.0,             # weight of sibling-class (same parent) positives in HiBaCon
    class_balanced=False,      # BCL-style class-averaged denominator
    prototypes=False,          # EMA class prototypes as extra contrastive keys
    anat_weight=0.0,           # lung-anchored attention prior (needs head="pool")
    seg_weight=0.0,            # auxiliary patch-level lung segmentation
    mask_dilate_px=9,          # dilate lung masks before using them as a prior
    # uncertainty / evaluation
    mc_samples=30,             # XConViT: 30 stochastic passes
    mc_scope="head",           # head (cheap, features computed once) | all (backbone dropout too)
    xai_n=600,                 # test images for localisation metrics (all infection-mask images first)
    faith_n=200,               # test images for deletion/insertion faithfulness
    embed_n=3000,              # test embeddings saved for t-SNE/UMAP
)

EXPERIMENTS = {}


def _reg(name, tier, desc, **kw):
    cfg = copy.deepcopy(BASE)
    cfg.update(kw)
    cfg["name"] = name
    cfg["tier"] = tier
    cfg["desc"] = desc
    EXPERIMENTS[name] = cfg


# ---------------------------------------------------------------- reproduction of the reference paper
_reg("vit_b16_ce", "P0", "ViT-B/16 (ImageNet-21k) + cross-entropy = XConViT's ViT-Base-16 baseline")
_reg("xconvit", "P0",
     "XConViT reproduction: ViT-B/16-in21k, 0.5*CE + 0.5*SupCon (tau .07), MC dropout over backbone+head",
     con_weight=0.5, ce_weight=0.5, con_type="supcon", con_tau=0.07, n_views=2,
     backbone_drop=0.1, mc_scope="all")
# L = a*CE + (1-a)*SupCon with a = 0.5 (XConViT Table 4).

# ---------------------------------------------------------------- proposed method (HALO-ViT)
HALO = dict(
    backbone="raddino", lora_r=16, lora_alpha=32, head="pool",
    lr_backbone=2e-4, lr_head=5e-4, weight_decay=0.01, warmup_epochs=1.0,
    n_views=2, logit_adjust_tau=1.0,
    con_weight=0.5, con_type="hibacon", con_tau=0.1, hier_beta=0.5, class_balanced=True, prototypes=True,
    anat_weight=1.0, seg_weight=0.2,
)
_reg("halo", "P0", "PROPOSED: RAD-DINO+LoRA, attention-pool head, LA-CE + HiBaCon + lung-anchored prior", **HALO)
_reg("halo_no_anat", "P0", "Ablation: HALO without lung-anchored prior and seg-aux",
     **{**HALO, "anat_weight": 0.0, "seg_weight": 0.0})
_reg("halo_in21k", "P0", "Ablation: HALO with ImageNet-21k ViT-B/16 backbone (same as XConViT)",
     **{**HALO, "backbone": "vit_b16_in21k"})
_reg("raddino_ce", "P0", "Ablation/baseline: RAD-DINO+LoRA with plain CE + CLS head (backbone effect alone)",
     backbone="raddino", lora_r=16, lora_alpha=32, head="cls",
     lr_backbone=2e-4, lr_head=5e-4, weight_decay=0.01, warmup_epochs=1.0)

_reg("halo_supcon", "P1", "Ablation: HALO with standard SupCon instead of HiBaCon",
     **{**HALO, "con_type": "supcon", "hier_beta": 0.0, "class_balanced": False, "prototypes": False})
_reg("halo_no_con", "P1", "Ablation: HALO without contrastive loss",
     **{**HALO, "con_weight": 0.0})
_reg("halo_no_la", "P1", "Ablation: HALO without logit adjustment (plain CE)",
     **{**HALO, "logit_adjust_tau": 0.0})

# ---------------------------------------------------------------- CNN baselines (as in XConViT tables)
for nm, bb in [("cnn_resnet50", "resnet50"), ("cnn_densenet121", "densenet121"), ("cnn_effb0", "efficientnet_b0")]:
    _reg(nm, "P1", f"Baseline {bb} + CE", backbone=bb, head="gap", lr_backbone=1e-4, lr_head=1e-4,
         weight_decay=1e-4)

# ---------------------------------------------------------------- P2
_reg("halo_fullft", "P2", "Ablation: HALO with full fine-tuning instead of LoRA",
     **{**HALO, "lora_r": 0, "lr_backbone": 2e-5})
_reg("vit_s16_ce", "P2", "Baseline ViT-S/16 (in21k) + CE", backbone="vit_s16_in21k")
_reg("deit_b16_ce", "P2", "Baseline DeiT-B/16 + CE", backbone="deit_b16")
_reg("dinov2_ce", "P2", "Baseline DINOv2 ViT-B/14 (natural images) + LoRA + CE",
     backbone="dinov2_b14", lora_r=16, lora_alpha=32, head="cls",
     lr_backbone=2e-4, lr_head=5e-4, weight_decay=0.01, warmup_epochs=1.0)

TIER_ORDER = ["P0", "P1", "P2"]


def get_config(name: str, dataset: str, overrides: dict | None = None) -> dict:
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment '{name}'. Available: {sorted(EXPERIMENTS)}")
    cfg = copy.deepcopy(EXPERIMENTS[name])
    cfg["dataset"] = dataset
    cfg.update(DATASETS[dataset])
    if isinstance(cfg["epochs"], dict):
        cfg["epochs"] = cfg["epochs"][dataset]
    for k, v in (overrides or {}).items():
        if v is not None:
            cfg[k] = v
    return cfg


def experiments_for_tier(tier: str) -> list[str]:
    """All experiments with priority <= tier (P1 includes P0, ...)."""
    allowed = TIER_ORDER[: TIER_ORDER.index(tier) + 1]
    return [n for n, c in EXPERIMENTS.items() if c["tier"] in allowed]
