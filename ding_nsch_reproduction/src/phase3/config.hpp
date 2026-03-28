#pragma once

#include "phase1/field.hpp"

#include <string>

namespace ding::phase3 {

using Grid2D = ding::phase1::Grid2D;
using BoundaryCondition = ding::phase1::BoundaryCondition;
using BoundarySet = ding::phase1::BoundarySet;
using ScalarField = ding::phase1::ScalarField;
using UFaceField = ding::phase1::UFaceField;
using VFaceField = ding::phase1::VFaceField;

struct Phase3Config {
  std::string name = "phase3_case";
  std::string output_root = "results/phase3";
  int nx = 64;
  int ny = 64;
  int steps = 20;
  int output_every = 10;
  double dt = 1.0e-6;
  double lx = 1.0;
  double ly = 1.0;
  double pe = 250.0;
  double cn = 0.03;
  double re = 50.0;
  double ca = 1.0;
  double stabilization_a1 = 4.0;
  double stabilization_a2 = 0.5;
  int coupling_iterations = 1;
  double coupling_tolerance = 1.0e-8;
  int ch_inner_iterations = 40;
  double ch_tolerance = 1.0e-10;
  int velocity_iterations = 4000;
  double velocity_tolerance = 1.0e-10;
  double velocity_relaxation = 0.95;
  int poisson_iterations = 4000;
  double poisson_tolerance = 1.0e-10;
  double poisson_relaxation = 1.7;
  bool verbose = true;
  bool write_final_fields = true;
  bool use_phase_clamp_debug_only = false;
  BoundarySet velocity_bc{};
  double interface_center_x = 0.5;
  double interface_center_y = 0.5;
  double interface_radius = 0.18;
  double body_force_x = 0.0;
  double body_force_y = 0.0;
};

Phase3Config load_config(const std::string &path);

} // namespace ding::phase3
