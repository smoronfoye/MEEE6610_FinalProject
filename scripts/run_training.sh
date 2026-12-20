#!/usr/bin/env bash
# Main TRAINING script: runs every training step with no intervention.
# Author: om2425 (Oluwaseyi Moronfoye). 
#
# Usage (from the repository root):   bash scripts/run_training.sh [--download] [--workers N]
#   --download   also (re)build data/processed from the raw FAIR-MAST data (needs internet,
#                ~1.2 GB download, ~20 min). Without it the committed processed data is used.
#   --workers N  parallel processes for downloads / controller simulations (default 4)
#
# Steps:
#   1. scripts/01_build_dataset.py   (only with --download, or if data/processed is missing)
#   2. scripts/02_train_models.py    fit all forecasting models -> models/forecast_<protocol>.pkl
#   3. scripts/03_tune_controllers.py tune the controllers on 30 training shots
#                                     -> models/controller_gains.json
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DOWNLOAD=0
WORKERS=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --download) DOWNLOAD=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

if [[ $DOWNLOAD -eq 1 || ! -d data/processed ]]; then
  echo "== 1/3 build dataset"
  $PY scripts/01_build_dataset.py --workers "$WORKERS"
else
  echo "== 1/3 build dataset: using committed data/processed (pass --download to rebuild)"
fi
echo "== 2/3 train forecasting models"
$PY scripts/02_train_models.py --protocol both
echo "== 3/3 tune controllers"
$PY scripts/03_tune_controllers.py --n-tune 30 --workers "$WORKERS"
echo "training done: models/ is up to date"
