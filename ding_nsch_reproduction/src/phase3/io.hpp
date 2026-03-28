#pragma once

#include "solver.hpp"

namespace ding::phase3 {

void write_phase3_outputs(const Phase3Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const ScalarField &c, const ScalarField &mu,
                          const ScalarField &pressure, const UFaceField &u, const VFaceField &v);

} // namespace ding::phase3
