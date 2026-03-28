#pragma once

#include "phase1/field.hpp"

#include <string>

namespace ding::phase2 {

using Grid2D = ding::phase1::Grid2D;
using BoundaryCondition = ding::phase1::BoundaryCondition;
using BoundarySet = ding::phase1::BoundarySet;
using ScalarField = ding::phase1::ScalarField;
using UFaceField = ding::phase1::UFaceField;
using VFaceField = ding::phase1::VFaceField;

enum class InitialCondition {
  flat_interface,
  perturbed_interface,
};

enum class VelocityFieldType {
  zero,
  uniform,
};

struct Phase2Config {
  std::string name = "phase2_case";
  std::string output_root = "results/phase2";
  int nx = 64;
  int ny = 64;
  int steps = 20;
  int output_every = 10;
  double dt = 1.0e-5;
  double lx = 1.0;
  double ly = 1.0;
  double pe = 200.0;
  double cn = 0.02;
  double stabilization_a1 = 4.0;
  double stabilization_a2 = 0.5;
  int ch_inner_iterations = 50;
  double ch_tolerance = 1.0e-10;
  bool verbose = true;
  bool write_final_fields = true;
  bool use_phase_clamp_debug_only = false;
  BoundarySet scalar_bc{};
  InitialCondition initial_condition = InitialCondition::flat_interface;
  VelocityFieldType velocity_field = VelocityFieldType::zero;
  double interface_center_y = 0.5;
  double interface_amplitude = 0.0;
  double interface_wavenumber = 1.0;
  double advect_u = 0.0;
  double advect_v = 0.0;
};

Phase2Config load_config(const std::string &path);
std::string initial_condition_name(InitialCondition type);
std::string velocity_field_name(VelocityFieldType type);

} // namespace ding::phase2
