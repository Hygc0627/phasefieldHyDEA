#pragma once

#include "field.hpp"

#include <string>

namespace ding::phase1 {

enum class BenchmarkType {
  taylor_green,
  poiseuille,
};

struct Phase1Config {
  std::string name = "phase1_case";
  BenchmarkType benchmark = BenchmarkType::taylor_green;
  std::string output_root = "results/phase1";
  int nx = 32;
  int ny = 32;
  int steps = 20;
  int output_every = 10;
  double dt = 1.0e-3;
  double lx = 1.0;
  double ly = 1.0;
  double viscosity = 1.0e-2;
  double density = 1.0;
  double body_force_x = 0.0;
  double body_force_y = 0.0;
  int velocity_iterations = 4000;
  int poisson_iterations = 4000;
  double velocity_tolerance = 1.0e-10;
  double poisson_tolerance = 1.0e-10;
  double velocity_relaxation = 0.95;
  double poisson_relaxation = 1.7;
  bool write_final_fields = true;
  bool verbose = true;
  BoundarySet velocity_bc{};
};

Phase1Config load_config(const std::string &path);
std::string benchmark_name(BenchmarkType type);

} // namespace ding::phase1
