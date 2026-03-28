#pragma once

#include "config.hpp"
#include "operators.hpp"

#include <string>
#include <vector>

namespace ding::phase1 {

struct StepRecord {
  int step = 0;
  double time = 0.0;
  double divergence_l2 = 0.0;
  double divergence_max = 0.0;
  double kinetic_energy = 0.0;
  double poisson_residual = 0.0;
  int poisson_iterations = 0;
};

struct SummaryRecord {
  std::string name;
  std::string benchmark;
  int nx = 0;
  int ny = 0;
  double dt = 0.0;
  int steps = 0;
  double final_time = 0.0;
  double viscosity = 0.0;
  double velocity_l2_error = 0.0;
  double pressure_gradient_l2_error = 0.0;
  double divergence_l2 = 0.0;
  double divergence_max = 0.0;
  double kinetic_energy = 0.0;
  double poisson_residual = 0.0;
  int poisson_iterations = 0;
};

struct ProjectionReport {
  int iterations = 0;
  double residual = 0.0;
  double divergence_before = 0.0;
  double divergence_after = 0.0;
};

ProjectionReport apply_projection(const Grid2D &grid, const BoundarySet &bc, const Phase1Config &cfg, UFaceField &u,
                                  VFaceField &v, ScalarField &pressure, ScalarField &phi);

class SinglePhaseSolver {
public:
  explicit SinglePhaseSolver(Phase1Config cfg);

  void run();
  const SummaryRecord &summary() const { return summary_; }
  const std::vector<StepRecord> &history() const { return history_; }
  const Grid2D &grid() const { return grid_; }
  const UFaceField &u() const { return u_; }
  const VFaceField &v() const { return v_; }
  const ScalarField &pressure() const { return pressure_; }

private:
  Phase1Config cfg_;
  Grid2D grid_;
  UFaceField u_;
  VFaceField v_;
  UFaceField u_star_;
  VFaceField v_star_;
  UFaceField conv_u_;
  VFaceField conv_v_;
  UFaceField conv_u_prev_;
  VFaceField conv_v_prev_;
  ScalarField pressure_;
  ScalarField phi_;
  std::vector<StepRecord> history_;
  SummaryRecord summary_{};

  void initialize_fields();
  void initialize_taylor_green();
  void initialize_poiseuille();
  void advance_step(int step);
  void solve_velocity_predictor(double alpha);
  double solve_u_helmholtz(double alpha, const UFaceField &rhs);
  double solve_v_helmholtz(double alpha, const VFaceField &rhs);
  double u_operator_diagonal(double alpha, int j) const;
  double v_operator_diagonal(double alpha, int i) const;
  double kinetic_energy() const;
  double exact_u(double x, double y, double time) const;
  double exact_v(double x, double y, double time) const;
  double exact_pressure(double x, double y, double time) const;
  double exact_dpdx(double x, double y, double time) const;
  double exact_dpdy(double x, double y, double time) const;
  void finalize_summary();
};

} // namespace ding::phase1
