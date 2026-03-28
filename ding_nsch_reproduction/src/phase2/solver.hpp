#pragma once

#include "config.hpp"

#include <vector>

namespace ding::phase2 {

struct StepRecord {
  int step = 0;
  double time = 0.0;
  double mass = 0.0;
  double mass_drift = 0.0;
  double free_energy = 0.0;
  double c_min = 0.0;
  double c_max = 0.0;
  double iterate_residual = 0.0;
  double equation_residual = 0.0;
  double interface_error_l2 = 0.0;
};

struct SummaryRecord {
  std::string name;
  int nx = 0;
  int ny = 0;
  double dt = 0.0;
  int steps = 0;
  double final_time = 0.0;
  double mass = 0.0;
  double mass_drift = 0.0;
  double free_energy = 0.0;
  double c_min = 0.0;
  double c_max = 0.0;
  double interface_error_l2 = 0.0;
  double interface_thickness = 0.0;
  double interface_thickness_error = 0.0;
  double ch_iterate_residual = 0.0;
  double ch_equation_residual = 0.0;
};

class CahnHilliardSolver {
public:
  explicit CahnHilliardSolver(Phase2Config cfg);

  void run();
  const SummaryRecord &summary() const { return summary_; }
  const std::vector<StepRecord> &history() const { return history_; }

private:
  Phase2Config cfg_;
  Grid2D grid_;
  ScalarField c_;
  ScalarField c_previous_step_;
  ScalarField c_two_steps_back_;
  ScalarField mu_;
  ScalarField phase_explicit_operator_prev_;
  UFaceField u_adv_;
  VFaceField v_adv_;
  std::vector<StepRecord> history_;
  SummaryRecord summary_{};
  double initial_mass_ = 0.0;
  double last_equation_residual_ = 0.0;

  void initialize_phase();
  void initialize_velocity_field();
  void advance_step(int step);
  void update_chemical_potential(const ScalarField &c_state, ScalarField &mu_state) const;
  void build_phase_explicit_operator(const ScalarField &c_state, ScalarField &explicit_operator) const;
  void solve_phase_linear_system_eq25(double alpha0, const ScalarField &rhs_field, double target_mean, ScalarField &c_state,
                                      double &iterate_residual, double &equation_residual) const;
  double solve_cahn_hilliard_semi_implicit(int step);
  double compute_mass(const ScalarField &field) const;
  double compute_free_energy() const;
  double clamp_phase_debug(double value) const;
  double exact_phase_value(double x, double y, double time) const;
  double compute_interface_error_l2(double time) const;
  double compute_interface_thickness() const;
  void finalize_summary();
};

} // namespace ding::phase2
