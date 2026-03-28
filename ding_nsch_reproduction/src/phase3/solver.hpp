#pragma once

#include "config.hpp"

#include <string>
#include <vector>

namespace ding::phase3 {

struct StepRecord {
  int step = 0;
  double time = 0.0;
  double mass = 0.0;
  double mass_drift = 0.0;
  double free_energy = 0.0;
  double c_min = 0.0;
  double c_max = 0.0;
  double max_speed = 0.0;
  double kinetic_energy = 0.0;
  double divergence_l2 = 0.0;
  double divergence_max = 0.0;
  double pressure_jump = 0.0;
  double ch_iterate_residual = 0.0;
  double ch_equation_residual = 0.0;
  double poisson_residual = 0.0;
  int poisson_iterations = 0;
  double coupling_residual = 0.0;
  int coupling_iterations = 0;
};

struct SummaryRecord {
  std::string name;
  int nx = 0;
  int ny = 0;
  double dt = 0.0;
  int steps = 0;
  double final_time = 0.0;
  double cn = 0.0;
  double re = 0.0;
  double ca = 0.0;
  double mass = 0.0;
  double mass_drift = 0.0;
  double free_energy = 0.0;
  double c_min = 0.0;
  double c_max = 0.0;
  double max_speed = 0.0;
  double peak_max_speed = 0.0;
  double divergence_l2 = 0.0;
  double divergence_max = 0.0;
  double pressure_jump = 0.0;
  double laplace_pressure_jump_estimate = 0.0;
  double ch_iterate_residual = 0.0;
  double ch_equation_residual = 0.0;
  double poisson_residual = 0.0;
  int poisson_iterations = 0;
  double coupling_residual = 0.0;
  int coupling_iterations = 0;
};

class CoupledStaticDropletSolver {
public:
  explicit CoupledStaticDropletSolver(Phase3Config cfg);

  void run();
  const SummaryRecord &summary() const { return summary_; }
  const std::vector<StepRecord> &history() const { return history_; }
  const Grid2D &grid() const { return grid_; }
  const ScalarField &phase() const { return c_; }
  const ScalarField &pressure() const { return pressure_; }

private:
  Phase3Config cfg_;
  Grid2D grid_;
  ScalarField c_;
  ScalarField c_previous_step_;
  ScalarField c_two_steps_back_;
  ScalarField mu_;
  ScalarField phase_explicit_operator_prev_;
  ScalarField pressure_;
  ScalarField pressure_correction_;
  UFaceField u_;
  VFaceField v_;
  UFaceField u_star_;
  VFaceField v_star_;
  UFaceField conv_u_;
  VFaceField conv_v_;
  UFaceField conv_u_prev_;
  VFaceField conv_v_prev_;
  UFaceField surface_fx_u_;
  VFaceField surface_fy_v_;
  std::vector<StepRecord> history_;
  SummaryRecord summary_{};
  double initial_mass_ = 0.0;
  double last_ch_equation_residual_ = 0.0;
  double last_peak_speed_ = 0.0;

  void initialize_fields();
  void initialize_phase();
  void initialize_velocity();
  void advance_step(int step);
  void update_chemical_potential(const ScalarField &c_state, ScalarField &mu_state) const;
  void build_phase_explicit_operator(const ScalarField &c_state, const UFaceField &u_adv, const VFaceField &v_adv,
                                     ScalarField &explicit_operator) const;
  void solve_phase_linear_system_eq25(double alpha0, const ScalarField &rhs_field, double target_mean, ScalarField &c_state,
                                      double &iterate_residual, double &equation_residual) const;
  double solve_cahn_hilliard_semi_implicit(int step, const ScalarField &explicit_operator_prev_time,
                                           ScalarField &explicit_operator_current);
  void update_surface_tension_force(const ScalarField &c_old, const ScalarField &c_new);
  void compute_convection_terms();
  double solve_u_helmholtz(double alpha, const UFaceField &rhs);
  double solve_v_helmholtz(double alpha, const VFaceField &rhs);
  double u_operator_diagonal(double alpha, int j) const;
  double v_operator_diagonal(double alpha, int i) const;
  double solve_velocity_predictor(int step);
  double solve_pressure_correction(int &iterations);
  void apply_pressure_velocity_correction();
  double compute_mass(const ScalarField &field) const;
  double compute_free_energy() const;
  double clamp_phase_debug(double value) const;
  double divergence_l2() const;
  double divergence_max() const;
  double kinetic_energy() const;
  double max_speed() const;
  double pressure_jump() const;
  double scalar_diff_l2(const ScalarField &current, const ScalarField &reference) const;
  double u_diff_l2(const UFaceField &current, const UFaceField &reference) const;
  double v_diff_l2(const VFaceField &current, const VFaceField &reference) const;
  double compute_coupling_residual(const ScalarField &c_old, const UFaceField &u_old, const VFaceField &v_old,
                                   const ScalarField &p_old) const;
  void finalize_summary();
};

} // namespace ding::phase3
