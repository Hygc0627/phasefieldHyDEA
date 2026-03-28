#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
LOG_DIR="${REPO_ROOT}/results/phase4/logs"

mkdir -p "${LOG_DIR}"

cmake --build "${BUILD_DIR}" -j4

cd "${REPO_ROOT}"

"${BUILD_DIR}/phase4_unit_tests" > "${LOG_DIR}/unit_tests.log" 2>&1

cases=(
  "testcases/phase4/01_variable_density_transport_dr10_64.cfg"
  "testcases/phase4/02_variable_viscosity_shear_mu10_64.cfg"
  "testcases/phase4/03_static_droplet_dr10_mu10_64.cfg"
)

for case_path in "${cases[@]}"; do
  case_name="$(basename "${case_path}" .cfg)"
  "${BUILD_DIR}/ding_nsch" "${REPO_ROOT}/${case_path}" > "${LOG_DIR}/${case_name}.log" 2>&1
done

MPLBACKEND=Agg \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 \
/home/weiyy/anaconda3/envs/pybind_env/bin/python3 \
  "${REPO_ROOT}/python/plot_phase4_results.py" --results-root "${REPO_ROOT}/results/phase4"
