#pragma once

#include "solver.hpp"

#include <functional>

namespace ding::phase2 {

void write_phase2_outputs(const Phase2Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const ScalarField &c, const ScalarField &mu,
                          const std::function<double(double, double)> &exact_phase);

} // namespace ding::phase2
