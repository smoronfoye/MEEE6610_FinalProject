#!/usr/bin/env bash
# Main TESTING / INFERENCE script: evaluates the trained models and rebuilds every result file,
# figure and table with no intervention. Needs models/ (from run_training.sh, or the
# committed trained models) and data/processed.
# Author: om2425 (Oluwaseyi Moronfoye). 
#
# Usage (from the repository root):   bash scripts/run_testing.sh [--workers N]
#   --workers N  parallel processes for the closed-loop simulations (default 4)
#
# Steps:
#   4. scripts/04_evaluate_forecasts.py --split val / test   Task 2-1 NRMSE of all models
#   5. scripts/05_online_estimation.py  --split val / test   adaptive law on real shots (open loop)
#   6. scripts/06_closed_loop_test.py                         closed-loop comparison on 100 test shots
#   7. scripts/07_summary_figures.py                          fig_ip_test, fig_campaign, tab_currents,
#                                                             tab_closed_loop, summary numbers
#   8. scripts/08_shot_figures.py                             fig_example_shot, fig_online_resistance,
#                                                             fig_closed_loop_example, tab_example_shot
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
WORKERS=4
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done

for split in val test; do
  echo "== 4 forecast evaluation ($split)"
  $PY scripts/04_evaluate_forecasts.py --split "$split"
  echo "== 5 online estimation ($split)"
  $PY scripts/05_online_estimation.py --split "$split"
done
echo "== 6 closed-loop test"
$PY scripts/06_closed_loop_test.py --workers "$WORKERS"
echo "== 7 summary figures, tables and numbers"
$PY scripts/07_summary_figures.py > results/summary_numbers.txt
echo "== 8 example-shot and simulation figures"
$PY scripts/08_shot_figures.py
echo "testing done: see results/, figures/, tables/"
