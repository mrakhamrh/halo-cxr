# HALO-ViT: method and evaluation protocol (draft for the Methods section)

Working title: *Anatomy-anchored, hierarchy-aware contrastive adaptation of a chest-radiograph foundation model for calibrated and verifiably grounded multi-class lung disease classification.*

Reference work extended: Pinem, Astuti & Adiwijaya, "A contrastive and uncertainty-aware analytics framework for reliable lung disease detection from chest imaging" (XConViT), *Healthcare Analytics* 10 (2026) 100476.

## 1. Research questions and hypotheses

| RQ | Hypothesis | Evidence produced by the code |
|---|---|---|
| RQ1: Does a CXR-pretrained backbone adapted with LoRA outperform an ImageNet-21k ViT trained like XConViT, under one strict protocol? | H1: higher macro-F1 / balanced accuracy with ≈1–2% trainable parameters | `main`, `cost` tables; `halo` vs `xconvit`, `raddino_ce` vs `vit_b16_ce` |
| RQ2: Does a hierarchy-aware, class-balanced contrastive loss reduce confusion between sibling classes (bacterial/viral, COVID/non-COVID) better than SupCon? | H2: higher per-class F1 on the minority/sibling classes | `halo` vs `halo_supcon`, `halo_no_con`; per-class F1 and confusion matrices in `metrics.json` |
| RQ3: Does a lung-anchored attention prior make explanations anatomically plausible without hurting accuracy, and reduce reliance on non-pulmonary cues? | H3: higher energy/pointing inside lungs and infection masks, lower accuracy when the lungs are removed, equal or better cross-dataset AUROC | `xai`, `shortcut`, `cross_dataset` tables; `halo` vs `halo_no_anat` |
| RQ4: Are the predictions calibrated and is the uncertainty useful for triage? | H4: lower ECE after TS, lower AURC, valid conformal coverage with small sets | `calibration`, `selective`, `conformal`, `uncertainty` tables |

## 2. Model

- **Backbone.** RAD-DINO (ViT-B/14, self-supervised on chest radiographs; HF `microsoft/rad-dino`), input 224×224 (16×16 patches, positional embeddings interpolated). Grayscale CLAHE images are replicated to 3 channels and normalised with the backbone's own statistics.
- **Parameter-efficient adaptation.** LoRA (rank 16, α = 32) on the query and value projections of every block (for the ImageNet-21k timm ViT used in the `halo_in21k` ablation, on the fused qkv projection); LayerNorm parameters trainable; all other backbone weights frozen.
- **Lung-anchored gated attention pooling.** Patch tokens h_i are pooled with gated attention weights a_i = softmax_i(wᵀ(tanh(V h_i) ⊙ σ(U h_i))) (Ilse et al., 2018). The pooled vector feeds (i) a dropout(0.3)+linear classifier and (ii) a 2-layer projection head (128-d, ℓ2-normalised) for the contrastive loss. The weights a_i are an intrinsic explanation map.
- **Auxiliary patch-level lung segmentation.** A linear head predicts, per patch, the fraction of lung it contains (BCE, soft targets).

## 3. Training objective

L = L_LA-CE + λ_con · L_HiBaCon + λ_anat · L_anat + λ_seg · L_seg,  with λ_con = 0.5, λ_anat = 1.0, λ_seg = 0.2.

- **Logit-adjusted cross-entropy** (Menon et al., ICLR 2021): CE(f(x) + τ log π, y) with class priors π from the training split, τ = 1; prediction uses the unadjusted logits.
- **HiBaCon** (proposed). Two augmented views per image; for anchor i with label y_i and parent π(y_i) ∈ {normal, pneumonia-family}:
  - positive weights w_ik = 1 if y_k = y_i, β (= 0.5) if y_k ≠ y_i but π(y_k) = π(y_i), 0 otherwise;
  - class-averaged denominator D_i = Σ_c (1/n_ic) Σ_{k∈c, k≠i} exp(z_i·z_k/τ) (as in BCL, Zhu et al., CVPR 2022);
  - keys = batch embeddings ∪ EMA class prototypes (momentum 0.9), so every class appears in every batch;
  - L_i = −Σ_k w_ik (z_i·z_k/τ − log D_i) / Σ_k w_ik, τ = 0.1. With β = 0, no class averaging and no prototypes it reduces exactly to SupCon.
- **Lung-anchored prior** (proposed). L_anat = E_b Σ_i a_bi (1 − m_bi), where m_bi is the fraction of patch i inside the lung mask dilated by 9 px (so pleural/border findings are not penalised). COVID-QU-Ex: expert-verified lung masks. Kermany: pseudo-masks from a U-Net trained only on COVID-QU-Ex training masks (its Dice/IoU on the COVID-QU-Ex test split is reported).
- Optimiser AdamW (LoRA lr 2e-4, heads 5e-4, wd 0.01), 1 warm-up epoch + cosine decay, batch 16 images × 2 views, gradient clipping 1.0, early stopping on validation macro-F1 (patience 5), max 25 epochs (Kermany) / 12 epochs (COVID-QU-Ex). Augmentation identical to XConViT (rotation ±15°, horizontal flip p = 0.5), applied jointly to image and mask.

## 4. Data and protocol

- **COVID-QU-Ex** (33,920 CXRs; COVID-19 / non-COVID pneumonia / normal): official patient- and repository-independent train/val/test split (21,715 / 5,417 / 6,788). Lung masks for all images; COVID-19 infection masks matched to test images by file name/perceptual hash and used only for evaluation.
- **Kermany** (paediatric; bacterial / viral / normal; 5,856 images): the official Kaggle split shares 159 patient IDs between train and test. We therefore pool all images and split 70/10/20 by patient ID (StratifiedGroupKFold, fixed seed 2026), guaranteeing zero shared patients. Whether the shared IDs in the official split are the same individuals is verified with an image-similarity ranking test (`halo.check_leak`; reported as a data-quality finding).
- Preprocessing identical for all models: grayscale, CLAHE (clip 2.0, 8×8 tiles), resize.
- Each configuration is trained with seeds 0, 1, 2 (optionally 3, 4). All baselines, including the XConViT reproduction, are re-trained under exactly this protocol.

## 5. Evaluation

- **Classification:** accuracy, balanced accuracy, macro/weighted P/R/F1, macro one-vs-rest AUROC, per-class F1/recall, confusion matrix.
- **Calibration:** ECE (15 bins), class-wise ECE, Brier, NLL; before and after temperature scaling fitted on validation.
- **Uncertainty:** MC dropout (30 samples), predictive entropy / expected entropy (aleatoric) / mutual information (epistemic), normalised by log C; AUROC of uncertainty for error detection.
- **Selective prediction:** risk–coverage curve, AURC, E-AURC, accuracy/F1 at 80/90/95% coverage (same coverages as XConViT Tables 8–9).
- **Conformal prediction:** split conformal with the validation set as calibration set; LAC and APS scores; marginal and class-conditional; α = 0.10 and 0.05; empirical coverage, mean set size, singleton rate.
- **Explainability, plausibility:** for the intrinsic pooling map, Grad-CAM (last-block tokens), attention rollout and gradient-weighted attention relevance (Chefer et al., 2021): energy and pointing game inside lung masks (all classes); energy, pointing game, pixel AUROC, IoU and Dice against COVID-19 infection masks.
- **Explainability, faithfulness:** deletion/insertion AUC over the 196/256 patches with a blurred baseline, against a random-order reference.
- **Shortcut test:** accuracy with only the (dilated) lungs visible and with the lungs removed (filled with the image mean).
- **Cross-dataset generalisation:** a model trained on one dataset is evaluated on the other's test set as normal vs. abnormal (P(abnormal) = 1 − P(normal)): AUROC, balanced accuracy, sensitivity, specificity, ECE (adult → paediatric and back).
- **Statistics:** mean ± SD over seeds; paired t-test over seeds; McNemar test and bootstrap 95% CI (2,000 resamples) of Δaccuracy and Δmacro-F1 on seed-ensembled predictions.
- **Cost:** total/trainable parameters, GFLOPs, seconds per epoch, inference time per image with and without MC sampling, on the same Apple-silicon machine.
