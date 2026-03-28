#pragma once

#include "config.hpp"
#include "solver.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace ding::phase1 {

void write_phase1_outputs(const Phase1Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const UFaceField &u, const VFaceField &v,
                          const ScalarField &pressure,
                          const std::function<std::pair<double, double>(double, double)> &exact_velocity);

} // namespace ding::phase1
