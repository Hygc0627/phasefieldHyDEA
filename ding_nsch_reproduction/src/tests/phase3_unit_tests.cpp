#include "phase3/solver.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void expect(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void run_periodic_smoke() {
  ding::phase3::Phase3Config cfg;
  cfg.name = "phase3_unit_periodic";
  cfg.output_root = "/tmp/phase3_unit_periodic";
  cfg.nx = 16;
  cfg.ny = 16;
  cfg.steps = 1;
  cfg.output_every = 1;
  cfg.dt = 1.0e-7;
  cfg.verbose = false;
  cfg.write_final_fields = false;
  cfg.coupling_iterations = 2;
  cfg.coupling_tolerance = 1.0e-10;
  cfg.ch_inner_iterations = 10;
  cfg.velocity_iterations = 200;
  cfg.poisson_iterations = 200;
  cfg.poisson_tolerance = 1.0e-8;
  ding::phase3::CoupledStaticDropletSolver solver(cfg);
  solver.run();
  const auto &summary = solver.summary();
  expect(std::isfinite(summary.mass_drift), "periodic mass drift must be finite");
  expect(summary.mass_drift < 1.0e-8, "periodic smoke mass drift too large");
  expect(std::isfinite(summary.max_speed), "periodic max speed must be finite");
  expect(summary.max_speed >= 0.0, "periodic max speed must be non-negative");
  expect(summary.coupling_iterations >= 1, "periodic coupling iterations must be positive");
  expect(std::isfinite(summary.coupling_residual), "periodic coupling residual must be finite");
}

void run_wall_smoke() {
  ding::phase3::Phase3Config cfg;
  cfg.name = "phase3_unit_wall";
  cfg.output_root = "/tmp/phase3_unit_wall";
  cfg.nx = 16;
  cfg.ny = 16;
  cfg.steps = 1;
  cfg.output_every = 1;
  cfg.dt = 1.0e-7;
  cfg.verbose = false;
  cfg.write_final_fields = false;
  cfg.coupling_iterations = 2;
  cfg.coupling_tolerance = 1.0e-10;
  cfg.ch_inner_iterations = 10;
  cfg.velocity_iterations = 200;
  cfg.poisson_iterations = 200;
  cfg.poisson_tolerance = 1.0e-8;
  cfg.velocity_bc.x = ding::phase3::BoundaryCondition::no_slip;
  cfg.velocity_bc.y = ding::phase3::BoundaryCondition::no_slip;
  ding::phase3::CoupledStaticDropletSolver solver(cfg);
  solver.run();
  const auto &summary = solver.summary();
  expect(std::isfinite(summary.divergence_l2), "wall divergence must be finite");
  expect(summary.divergence_l2 < 1.0e-4, "wall divergence too large");
  expect(summary.coupling_iterations >= 1, "wall coupling iterations must be positive");
}

} // namespace

int main() {
  try {
    run_periodic_smoke();
    run_wall_smoke();
  } catch (const std::exception &ex) {
    std::cerr << "phase3 unit test failed: " << ex.what() << "\n";
    return 1;
  }

  std::cout << "phase3 unit tests passed\n";
  return 0;
}
