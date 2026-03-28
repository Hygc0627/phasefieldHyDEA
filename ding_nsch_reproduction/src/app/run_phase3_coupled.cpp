#include "phase3/config.hpp"
#include "phase3/solver.hpp"

#include <exception>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: run_phase3_coupled <config.cfg>\n";
    return 1;
  }

  try {
    ding::phase3::CoupledStaticDropletSolver solver(ding::phase3::load_config(argv[1]));
    solver.run();
  } catch (const std::exception &ex) {
    std::cerr << "phase3 failed: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
