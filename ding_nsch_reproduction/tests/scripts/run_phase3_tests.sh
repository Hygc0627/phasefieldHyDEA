#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/weiyy/phaseField/dinghang/ding_nsch_reproduction"
BUILD_DIR="$ROOT/build"
RESULTS_DIR="$ROOT/results/phase3"
LOG_DIR="$RESULTS_DIR/logs"

cd "$ROOT"

mkdir -p "$LOG_DIR" "$RESULTS_DIR/figures" "$RESULTS_DIR/tables" "$RESULTS_DIR/data"

cmake -S "$ROOT" -B "$BUILD_DIR"
cmake --build "$BUILD_DIR" -j

"$BUILD_DIR/phase3_unit_tests" | tee "$LOG_DIR/unit_tests.log"

cases=(
  "$ROOT/cases/phase3/static_droplet_64_cn03.cfg"
  "$ROOT/cases/phase3/static_droplet_96_cn03.cfg"
  "$ROOT/cases/phase3/static_droplet_128_cn03.cfg"
  "$ROOT/cases/phase3/static_droplet_96_cn02.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_fixedcn_64.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_fixedcn_96.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_fixedcn_128.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_ehalfh_64.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_ehalfh_96.cfg"
  "$ROOT/cases/phase3/static_droplet_ding_ehalfh_128.cfg"
)

for case_cfg in "${cases[@]}"; do
  case_name="$(basename "$case_cfg" .cfg)"
  "$BUILD_DIR/run_phase3_coupled" "$case_cfg" | tee "$LOG_DIR/${case_name}.log"
done

MPLBACKEND=Agg OMP_NUM_THREADS=1 python3 "$ROOT/python/plot_phase3_results.py" --results-root "$RESULTS_DIR"
