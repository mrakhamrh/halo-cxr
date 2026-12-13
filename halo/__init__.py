"""HALO-ViT: Hierarchy-aware contrastive, Anatomy(Lung)-anchored, calibrated Vision Transformer
for multi-class chest X-ray classification.

Reference (paper being extended):
  Pinem, Astuti, Adiwijaya. "A contrastive and uncertainty-aware analytics framework for reliable
  lung disease detection from chest imaging" (XConViT), Healthcare Analytics 10 (2026) 100476.
"""
import os

# Must be set before torch is imported anywhere: lets unsupported MPS ops fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "1.5.0"
