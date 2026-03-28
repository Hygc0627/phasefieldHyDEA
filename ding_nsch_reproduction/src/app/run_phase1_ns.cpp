#include "phase1/config.hpp"
#include "phase1/solver.hpp"

#include <exception>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: run_phase1_ns <case.cfg>\n";
    return 1;
  }

  try {
    ding::phase1::Phase1Config cfg = ding::phase1::load_config(argv[1]);
    ding::phase1::SinglePhaseSolver solver(cfg);
    solver.run();
    const auto &summary = solver.summary();
    std::cout << "PHASE1_RESULT name=" << summary.name << " benchmark=" << summary.benchmark
              << " nx=" << summary.nx << " ny=" << summary.ny << " vel_l2=" << summary.velocity_l2_error
              << " pgrad_l2=" << summary.pressure_gradient_l2_error << " div_l2=" << summary.divergence_l2
              << " poisson_res=" << summary.poisson_residual << " poisson_it=" << summary.poisson_iterations << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "phase1 error: " << ex.what() << "\n";
    return 1;
  }
}
