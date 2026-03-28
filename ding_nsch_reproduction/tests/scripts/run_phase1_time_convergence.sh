#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/weiyy/phaseField/dinghang/ding_nsch_reproduction"
BUILD_DIR="$ROOT/build"
RESULTS_DIR="$ROOT/results/phase1"
LOG_DIR="$RESULTS_DIR/logs"

cd "$ROOT"

mkdir -p "$LOG_DIR" "$RESULTS_DIR/figures" "$RESULTS_DIR/tables" "$RESULTS_DIR/data"

cmake -S "$ROOT" -B "$BUILD_DIR"
cmake --build "$BUILD_DIR" -j

cases=(
  "$ROOT/cases/phase1/taylor_green_time_dt_2000.cfg"
  "$ROOT/cases/phase1/taylor_green_time_dt_1000.cfg"
  "$ROOT/cases/phase1/taylor_green_time_dt_500.cfg"
  "$ROOT/cases/phase1/taylor_green_time_dt_250.cfg"
  "$ROOT/cases/phase1/taylor_green_time_dt_125.cfg"
)

for case_cfg in "${cases[@]}"; do
  case_name="$(basename "$case_cfg" .cfg)"
  "$BUILD_DIR/run_phase1_ns" "$case_cfg" | tee "$LOG_DIR/${case_name}.log"
done

MPLBACKEND=Agg OMP_NUM_THREADS=1 python3 "$ROOT/python/plot_phase1_results.py" --results-root "$RESULTS_DIR"
