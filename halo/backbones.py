"""Backbone wrappers with one common interface + LoRA.

forward(x) with x = (B,1,H,W) grayscale in [0,1] returns a dict:
  cls        (B,D) or None      CLS token after final norm (None for CNNs)
  tokens     (B,N,D)            final patch tokens (CNN: flattened last feature map)
  pre_tokens (B,Ntot,D)         input of the last transformer block incl. prefix tokens (Grad-CAM for
                                ViTs); for CNNs the last feature map tokens
  grid       (gh,gw)
  attns      list[(B,heads,Ntot,Ntot)] when capture=True (transformers only)
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.utils.checkpoint

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

TIMM_NAMES = {
    "vit_b16_in21k": "vit_base_patch16_224.augreg_in21k",
    "vit_s16_in21k": "vit_small_patch16_224.augreg_in21k",
    "vit_t16_in21k": "vit_tiny_patch16_224.augreg_in21k",
    "deit_b16": "deit_base_patch16_224.fb_in1k",
    "dinov2_b14": "vit_base_patch14_dinov2.lvd142m",
    "resnet50": "resnet50.a1_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    # tiny random models used only by the self-test
    "test_vit": "vit_tiny_patch16_224",
    "test_cnn": "resnet18",
}
HF_NAMES = {"raddino": "microsoft/rad-dino"}


# ----------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


DEFAULT_LORA_TARGETS = ("qkv", "q_proj", "v_proj", "query", "value")


def apply_lora(model: nn.Module, r: int, alpha: float, targets=None, train_norms=True) -> int:
    targets = tuple(targets or DEFAULT_LORA_TARGETS)
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                setattr(mod, cname, LoRALinear(child, r, alpha))
                n += 1
    if n == 0:
        raise RuntimeError(f"LoRA: no Linear layer matched targets {targets}")
    if train_norms:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.LayerNorm) or "norm" in name.split(".")[-1].lower():
                for p in mod.parameters(recurse=False):
                    p.requires_grad = True
    return n


# ----------------------------------------------------------------------------- wrappers
class _Base(nn.Module):
    is_transformer = True
    num_prefix = 1

    def enable_grad_ckpt(self):
        """Recompute activations in the backward pass: same maths, much less GPU memory, ~30% slower."""
        if isinstance(self, HFDinov2):
            try:
                self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                try:
                    self.m.gradient_checkpointing_enable()
                except Exception:
                    self.m.encoder.gradient_checkpointing = True
        elif hasattr(self, "grad_ckpt"):
            self.grad_ckpt = True
        else:
            try:
                self.m.set_grad_checkpointing(True)
            except Exception:
                pass

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def prep(self, x):
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std


class TimmViT(_Base):
    def __init__(self, timm_name, pretrained, img_size, backbone_drop=0.0):
        import timm
        m = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, img_size=img_size,
                              proj_drop_rate=backbone_drop, drop_rate=0.0)
        cfg = m.pretrained_cfg or {}
        super().__init__(cfg.get("mean", IMAGENET_MEAN), cfg.get("std", IMAGENET_STD))
        self.m = m
        self.embed_dim = m.num_features
        self.num_prefix = m.num_prefix_tokens
        self._store = None
        self.grad_ckpt = False
        for blk in m.blocks:
            blk.attn.attn_drop.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self._store is not None:
            a = inp[0]
            if a.requires_grad:
                a.retain_grad()
            self._store.append(a)

    def forward(self, x, capture=False):
        m = self.m
        x = self.prep(x)
        if capture:
            self._store = []
            for blk in m.blocks:
                blk.attn.fused_attn = False
        try:
            h = m.patch_embed(x)
            gh, gw = h.shape[1:3] if h.ndim == 4 else m.patch_embed.grid_size
            h = m._pos_embed(h)
            h = m.patch_drop(h)
            h = m.norm_pre(h)
            use_ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled() and not capture
            for blk in m.blocks[:-1]:
                h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False) if use_ckpt else blk(h)
            pre = h
            if capture and pre.requires_grad:
                pre.retain_grad()
            h = m.blocks[-1](h)
            h = m.norm(h)
        finally:
            attns = self._store
            self._store = None
            if capture:
                for blk in m.blocks:
                    blk.attn.fused_attn = True
        npf = self.num_prefix
        return {"cls": h[:, 0], "tokens": h[:, npf:], "pre_tokens": pre, "grid": (int(gh), int(gw)),
                "attns": attns}


class HFDinov2(_Base):
    """RAD-DINO (Perez-Garcia et al., Nature Machine Intelligence 2025) via HuggingFace transformers."""

    def __init__(self, hf_name, pretrained, img_size, model=None):
        from transformers import AutoModel
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        if model is None:
            if not pretrained:
                raise ValueError("RAD-DINO is only meaningful with pretrained weights")
            model = AutoModel.from_pretrained(hf_name)
            try:
                from transformers import AutoImageProcessor
                proc = AutoImageProcessor.from_pretrained(hf_name)
                mean, std = tuple(proc.image_mean), tuple(proc.image_std)
            except Exception as e:  # pragma: no cover
                warnings.warn(f"could not read image processor stats ({e}); using ImageNet stats")
        super().__init__(mean, std)
        self.m = model
        self.embed_dim = model.config.hidden_size
        self.patch = model.config.patch_size
        self.num_prefix = 1 + int(getattr(model.config, "num_register_tokens", 0) or 0)

    def _set_attn(self, impl):
        try:
            self.m.set_attn_implementation(impl)
        except Exception:
            self.m.config._attn_implementation = impl

    def forward(self, x, capture=False):
        x = self.prep(x)
        if capture:
            self._set_attn("eager")
        try:
            out = self.m(pixel_values=x, output_attentions=capture, output_hidden_states=True)
        finally:
            if capture:
                self._set_attn("sdpa")
        h = out.last_hidden_state
        pre = out.hidden_states[-2]
        attns = None
        if capture:
            attns = list(out.attentions)
            for a in attns + [pre]:
                if a.requires_grad:
                    a.retain_grad()
        gh, gw = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        npf = self.num_prefix
        return {"cls": h[:, 0], "tokens": h[:, npf:], "pre_tokens": pre, "grid": (gh, gw), "attns": attns}


class TimmCNN(_Base):
    is_transformer = False
    num_prefix = 0

    def __init__(self, timm_name, pretrained):
        import timm
        m = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, global_pool="")
        cfg = m.pretrained_cfg or {}
        super().__init__(cfg.get("mean", IMAGENET_MEAN), cfg.get("std", IMAGENET_STD))
        self.m = m
        self.embed_dim = m.num_features

    def forward(self, x, capture=False):
        f = self.m.forward_features(self.prep(x))           # (B,C,h,w)
        if capture and f.requires_grad:
            f.retain_grad()
        B, C, gh, gw = f.shape
        tok = f.flatten(2).transpose(1, 2)
        return {"cls": None, "tokens": tok, "pre_tokens": f, "grid": (gh, gw), "attns": None}


def _tiny_hf_dinov2():
    from transformers import Dinov2Config, Dinov2Model
    cfg = Dinov2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                       image_size=64, patch_size=8)
    return Dinov2Model(cfg)


def build_backbone(name: str, pretrained: bool = True, img_size: int = 224, backbone_drop: float = 0.0,
                   lora_r: int = 0, lora_alpha: float = 32, lora_targets=None, train_norms=True):
    if name in HF_NAMES:
        bb = HFDinov2(HF_NAMES[name], pretrained, img_size)
    elif name == "test_hf":
        bb = HFDinov2(None, False, img_size, model=_tiny_hf_dinov2())
    elif name in TIMM_NAMES and name in ("resnet50", "densenet121", "efficientnet_b0", "test_cnn"):
        bb = TimmCNN(TIMM_NAMES[name], pretrained and name != "test_cnn")
    elif name in TIMM_NAMES:
        bb = TimmViT(TIMM_NAMES[name], pretrained and name != "test_vit", img_size, backbone_drop)
    else:
        raise KeyError(f"unknown backbone {name}")
    if lora_r and lora_r > 0:
        if not bb.is_transformer:
            raise ValueError("LoRA is only wired for transformer backbones")
        n = apply_lora(bb.m, lora_r, lora_alpha, lora_targets, train_norms)
        bb.lora_layers = n
    return bb
