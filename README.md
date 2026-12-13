# HALO-ViT: a lung-anchored attention analytics framework for explainable chest radiograph classification

Code accompanying the article *"A Lung-Anchored Attention Analytics Framework for Explainable Chest Radiograph Classification Using Foundation Models"* (submitted to *Healthcare Analytics*).

The repository contains everything needed to reproduce every number, table and figure in the article: data indexing and pre-processing, the exact data partitions, the lung segmenter, all six models, evaluation (discrimination, calibration, selective and conformal prediction, quantitative explainability, shortcut and cross-dataset tests), duplicate detection and the statistical analysis.

## 1. Repository layout

| Path | Content |
|---|---|
| `halo/` | Python package: data preparation (`data_prep.py`), datasets and augmentation, backbones (RAD-DINO, ViT-B/16), LoRA, attention-pool head, losses (LA-CE, HiBaCon, lung-anchoring), training (`train.py`), evaluation (`evaluate.py`, `xai.py`), lung U-Net (`segmenter.py`), leakage checks (`check_leak.py`, `check_duplicates.py`), experiment runner (`run_experiments.py`) |
| `analysis/paper_stats.py` | Bootstrap confidence intervals, paired tests (bootstrap + exact McNemar) and split-validation conformal prediction reported in the article |
| `configs/` | The full configuration of each of the 12 reported runs (`<dataset>__<experiment>.json`), as written by the training script |
| `data_splits/` | Exact partitions: `covidqu_ex_official_split.csv` (33,920 images) and `kermany_patient_grouped_split.csv` (5,856 images, with group identifier) |
| `results_reference/` | Reference outputs of the reported runs (metrics, statistics, conformal results, environment, Kermany split audit, segmenter metrics) to check a reproduction against |
| `METHOD.md` | Technical description of the method |
| `run_all.sh`, `run_all.ps1` | One-command pipeline (Linux/macOS, Windows) |

## 2. Data

Both datasets are public and must be downloaded by the user under their own licences.

| Dataset | Version | Licence | Source |
|---|---|---|---|
| COVID-QU-Ex | Kaggle version 7 | CC BY-SA 4.0 | https://www.kaggle.com/datasets/anasmohammedtahir/covidqu |
| Kermany paediatric pneumonia | Mendeley Data version 2 (identical Kaggle mirror, version 2) | CC BY 4.0 | https://doi.org/10.17632/rscbjbr9sj.2 ; https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia |

`data_splits/` lists, for every image, its file name, partition and label (and, for Kermany, the patient or image-series identifier used for grouping). These files are produced by `halo.data_prep` and are provided so that the partitions can be checked without re-running it.

## 3. Environment

Results in the article were produced with:

- Python 3.12.10, PyTorch 2.14.1 (CUDA 13.0), timm 1.0.32, Transformers 5.27.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, pandas 3.1.2, OpenCV 5.1.0
- one NVIDIA GeForce RTX 3060 (12 GB), Windows 11

`requirements-lock.txt` pins these versions; `requirements.txt` gives the minimum versions. Pre-trained weights (RAD-DINO: `microsoft/rad-dino`; ViT-B/16 ImageNet-21k via timm) are downloaded automatically on first use.

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: setup_windows.ps1
pip install -r requirements-lock.txt
python -m halo.selftest                                     # 5-10 min smoke test on synthetic data
```

## 4. Random seeds

| Purpose | Seed |
|---|---|
| Kermany patient-grouped split (`--split-seed`) | 2026 |
| Model training (all 12 reported runs) | 0 |
| Macro-F1 bootstrap CIs (1,000 resamples) | 1 |
| Paired bootstrap comparisons (2,000 resamples) | 0 |
| Conformal calibration halvings | 0-199 |
| t-SNE projection | 0 |

## 5. Reproducing the article

```bash
# 1) index, CLAHE, cache at 256x256; Kermany split grouped by patient (70/10/20, seed 2026)
python -m halo.data_prep --dataset covidqu --root "/path/to/COVID-QU-Ex" --out data_cache/covidqu
python -m halo.data_prep --dataset kermany --root "/path/to/chest_xray" --out data_cache/kermany --kermany-split grouped --split-seed 2026

# 2) leakage controls
python -m halo.check_leak --root "/path/to/chest_xray"            # audit of the official Kermany split
python -m halo.check_duplicates --cache data_cache --out results/duplicates.json   # exact / near duplicates

# 3) lung U-Net (COVID-QU-Ex training masks only) -> Kermany pseudo-masks
python -m halo.segmenter train   --covidqu data_cache/covidqu --out runs/segmenter
python -m halo.segmenter predict --ckpt runs/segmenter/unet.pt --target data_cache/kermany

# 4) the six models on both datasets, seed 0
python -m halo.run_experiments --datasets covidqu kermany --seeds 0 \
    --exps xconvit vit_b16_ce raddino_ce halo_in21k halo_no_anat halo

# 5) tables and statistics
python -m halo.collect --out results
python analysis/paper_stats.py --runs runs --seed 0 --out results/paper_stats
# if duplicates.json flags test images, recompute without them:
python analysis/paper_stats.py --runs runs --seed 0 --exclude results/duplicates.json --out results/paper_stats_dedup
```

`bash run_all.sh "/path/to/COVID-QU-Ex" "/path/to/chest_xray"` runs steps 1-5 with skipping of finished steps (set `TIER=P0 SEEDS="0"`).

| Experiment name | Model in the article |
|---|---|
| `xconvit` | XConViT (re-implementation) |
| `vit_b16_ce` | ViT-B/16 + CE |
| `raddino_ce` | RAD-DINO + CE |
| `halo_in21k` | HALO, in21k backbone |
| `halo_no_anat` | HALO w/o lung prior |
| `halo` | HALO-ViT (proposed) |

## 6. Separation of data roles

Model parameters are fitted on the training partition only. The validation partition is used for early stopping (macro-F1) and for post-hoc calibration. For conformal prediction the validation partition is split, stratified by class, into two halves: the temperature is fitted on one half and the conformal quantile computed on the other; the split is repeated 200 times. The test partition is used once, for reporting.

## 7. Licence

Code: MIT licence (see `LICENSE`). The datasets are not redistributed here and remain under their own licences.

## 8. Citation

If you use this code, please cite the article (citation will be added upon publication).
