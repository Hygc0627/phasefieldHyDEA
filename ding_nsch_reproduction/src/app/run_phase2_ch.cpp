#include "phase2/config.hpp"
#include "phase2/solver.hpp"

#include <exception>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: run_phase2_ch <case.cfg>\n";
    return 1;
  }

  try {
    ding::phase2::Phase2Config cfg = ding::phase2::load_config(argv[1]);
    ding::phase2::CahnHilliardSolver solver(cfg);
    solver.run();
    const auto &summary = solver.summary();
    std::cout << "PHASE2_RESULT name=" << summary.name << " nx=" << summary.nx << " ny=" << summary.ny
              << " mass_drift=" << summary.mass_drift << " free_energy=" << summary.free_energy
              << " c_min=" << summary.c_min << " c_max=" << summary.c_max
              << " interface_l2=" << summary.interface_error_l2 << " interface_thickness=" << summary.interface_thickness
              << " ch_iter=" << summary.ch_iterate_residual << " ch_eq=" << summary.ch_equation_residual << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "phase2 error: " << ex.what() << "\n";
    return 1;
  }
}
