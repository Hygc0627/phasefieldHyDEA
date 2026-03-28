#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/weiyy/phaseField/dinghang/ding_nsch_reproduction"
BUILD_DIR="$ROOT/build"
RESULTS_DIR="$ROOT/results/phase2"
LOG_DIR="$RESULTS_DIR/logs"

cd "$ROOT"

mkdir -p "$LOG_DIR" "$RESULTS_DIR/figures" "$RESULTS_DIR/tables" "$RESULTS_DIR/data"

cmake -S "$ROOT" -B "$BUILD_DIR"
cmake --build "$BUILD_DIR" -j

"$BUILD_DIR/phase2_unit_tests" | tee "$LOG_DIR/unit_tests.log"

cases=(
  "$ROOT/cases/phase2/static_interface_32.cfg"
  "$ROOT/cases/phase2/static_interface_64.cfg"
  "$ROOT/cases/phase2/static_interface_128.cfg"
  "$ROOT/cases/phase2/relaxation_energy_64.cfg"
  "$ROOT/cases/phase2/advection_uniform_64.cfg"
  "$ROOT/cases/phase2/wall_zero_flux_64.cfg"
)

for case_cfg in "${cases[@]}"; do
  case_name="$(basename "$case_cfg" .cfg)"
  "$BUILD_DIR/run_phase2_ch" "$case_cfg" | tee "$LOG_DIR/${case_name}.log"
done

MPLBACKEND=Agg OMP_NUM_THREADS=1 python3 "$ROOT/python/plot_phase2_results.py" --results-root "$RESULTS_DIR"
