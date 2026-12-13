#!/usr/bin/env bash
# Full pipeline. Safe to re-run: every step is skipped when its output already exists.
#   bash run_all.sh "/path/to/COVID-QU-Ex" "/path/to/chest_xray"
# Optional env vars:  TIER=P0|P1|P2 (default P1)   SEEDS="0 1 2"   EXTRA="--batch-size 8"
set -euo pipefail
cd "$(dirname "$0")"
CQ="${1:?give the COVID-QU-Ex folder as 1st argument}"
KM="${2:?give the Kermany chest_xray folder as 2nd argument}"
TIER="${TIER:-P1}"
SEEDS="${SEEDS:-0 1 2}"
EXTRA="${EXTRA:-}"
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 0) Kermany must use the patient-level split (fixes caches/runs made by the older code version)
python -m halo.verify_data

# 1) data caches
[ -f data_cache/covidqu/index.csv ] || python -m halo.data_prep --dataset covidqu --root "$CQ" --out data_cache/covidqu
[ -f data_cache/kermany/index.csv ] || \
  python -m halo.data_prep --dataset kermany --root "$KM" --out data_cache/kermany --kermany-split grouped

# 2) lung segmenter (COVID-QU-Ex masks) -> pseudo lung masks for Kermany
[ -f runs/segmenter/metrics.json ] || python -m halo.segmenter train --covidqu data_cache/covidqu --out runs/segmenter
[ -f data_cache/kermany/pseudo_mask_report.json ] || \
  python -m halo.segmenter predict --ckpt runs/segmenter/unet.pt --target data_cache/kermany

# 3) documents the leak in the OFFICIAL Kermany split (for the paper; takes a few minutes, runs once)
[ -f results/kermany_leak_check.json ] || python -m halo.check_leak --root "$KM" || true

# 4) model check + speed estimate
python -m halo.check_models --tier "$TIER"
[ -f runs/bench.json ] || python -m halo.bench --tier "$TIER" --seeds "$(echo $SEEDS | wc -w | tr -d ' ')"

# 5) experiments. caffeinate keeps the Mac awake (plug in the charger, keep the lid open!)
#    P0 first for all seeds, then the rest of the requested tier
caffeinate -dims python -m halo.run_experiments --tier P0 --seeds $SEEDS -- $EXTRA
if [ "$TIER" != "P0" ]; then
  caffeinate -dims python -m halo.run_experiments --tier "$TIER" --seeds $SEEDS -- $EXTRA
fi

# 6) one zip with everything needed for the analysis/paper
python -m halo.collect --zip
echo "Done. Upload the newest results_bundle_*.zip file for analysis."
