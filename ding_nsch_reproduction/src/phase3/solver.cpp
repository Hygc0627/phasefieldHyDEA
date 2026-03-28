#include "solver.hpp"

#include "io.hpp"
#include "phase1/operators.hpp"
#include "phase2/operators.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ding::phase3 {

namespace p1 = ding::phase1;
namespace p2 = ding::phase2;

namespace {

double square(double value) { return value * value; }

} // namespace

CoupledStaticDropletSolver::CoupledStaticDropletSolver(Phase3Config cfg)
    : cfg_(std::move(cfg)), grid_(cfg_.nx, cfg_.ny, cfg_.lx, cfg_.ly), c_(grid_, 3), c_previous_step_(grid_, 3),
      c_two_steps_back_(grid_, 3), mu_(grid_, 3), phase_explicit_operator_prev_(grid_, 3), pressure_(grid_),
      pressure_correction_(grid_), u_(grid_), v_(grid_), u_star_(grid_), v_star_(grid_), conv_u_(grid_),
      conv_v_(grid_), conv_u_prev_(grid_), conv_v_prev_(grid_), surface_fx_u_(grid_, 1), surface_fy_v_(grid_, 1) {}

void CoupledStaticDropletSolver::run() {
  initialize_fields();
  history_.clear();

  double c_min = c_(0, 0);
  double c_max = c_(0, 0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      c_min = std::min(c_min, c_(i, j));
      c_max = std::max(c_max, c_(i, j));
    }
  }

  history_.push_back({0, 0.0, initial_mass_, 0.0, compute_free_energy(), c_min, c_max, max_speed(), kinetic_energy(),
                      divergence_l2(), divergence_max(), pressure_jump(), 0.0, 0.0, 0.0, 0, 0.0, 0});
  for (int step = 1; step <= cfg_.steps; ++step) {
    advance_step(step);
  }

  finalize_summary();
  write_phase3_outputs(cfg_, grid_, history_, summary_, c_, mu_, pressure_, u_, v_);
}

void CoupledStaticDropletSolver::initialize_fields() {
  initialize_phase();
  initialize_velocity();
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, c_);
  c_previous_step_ = c_;
  c_two_steps_back_ = c_;
  phase_explicit_operator_prev_.fill(0.0);
  conv_u_prev_.fill(0.0);
  conv_v_prev_.fill(0.0);
  surface_fx_u_.fill(0.0);
  surface_fy_v_.fill(0.0);
  pressure_.fill(0.0);
  pressure_correction_.fill(0.0);
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_);
  update_chemical_potential(c_, mu_);
  initial_mass_ = compute_mass(c_);
  last_peak_speed_ = 0.0;
}

void CoupledStaticDropletSolver::initialize_phase() {
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      const double rx = x - cfg_.interface_center_x;
      const double ry = y - cfg_.interface_center_y;
      const double r = std::sqrt(rx * rx + ry * ry);
      // Match the diffuse-interface equilibrium profile used by the current free-energy density.
      c_(i, j) = 0.5 - 0.5 * std::tanh((r - cfg_.interface_radius) / (2.0 * std::sqrt(2.0) * cfg_.cn));
    }
  }
}

void CoupledStaticDropletSolver::initialize_velocity() {
  u_.fill(0.0);
  v_.fill(0.0);
  p1::apply_velocity_bc(grid_, cfg_.velocity_bc, u_, v_);
}

void CoupledStaticDropletSolver::advance_step(int step) {
  c_two_steps_back_ = c_previous_step_;
  c_previous_step_ = c_;
  const ScalarField explicit_operator_prev_time = phase_explicit_operator_prev_;
  ScalarField explicit_operator_current(grid_, 3, 0.0);

  double ch_iterate_residual = 0.0;
  double poisson_residual = 0.0;
  int poisson_iterations = 0;
  double coupling_residual = 0.0;
  int coupling_iterations_used = 0;
  for (int outer = 0; outer < std::max(cfg_.coupling_iterations, 1); ++outer) {
    const ScalarField c_old = c_;
    const UFaceField u_old = u_;
    const VFaceField v_old = v_;
    const ScalarField pressure_old = pressure_;

    ch_iterate_residual = solve_cahn_hilliard_semi_implicit(step - 1, explicit_operator_prev_time, explicit_operator_current);
    update_surface_tension_force(c_previous_step_, c_);
    compute_convection_terms();
    solve_velocity_predictor(step - 1);

    poisson_residual = solve_pressure_correction(poisson_iterations);
    apply_pressure_velocity_correction();

    coupling_residual = compute_coupling_residual(c_old, u_old, v_old, pressure_old);
    coupling_iterations_used = outer + 1;
    if (coupling_residual < cfg_.coupling_tolerance) {
      break;
    }
  }
  phase_explicit_operator_prev_ = explicit_operator_current;

  conv_u_prev_ = conv_u_;
  conv_v_prev_ = conv_v_;

  const double time = static_cast<double>(step) * cfg_.dt;
  double c_min = c_(0, 0);
  double c_max = c_(0, 0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      c_min = std::min(c_min, c_(i, j));
      c_max = std::max(c_max, c_(i, j));
    }
  }

  const double current_max_speed = max_speed();
  last_peak_speed_ = std::max(last_peak_speed_, current_max_speed);
  const StepRecord record{step,
                          time,
                          compute_mass(c_),
                          std::abs(compute_mass(c_) - initial_mass_),
                          compute_free_energy(),
                          c_min,
                          c_max,
                          current_max_speed,
                          kinetic_energy(),
                          divergence_l2(),
                          divergence_max(),
                          pressure_jump(),
                          ch_iterate_residual,
                          last_ch_equation_residual_,
                          poisson_residual,
                          poisson_iterations,
                          coupling_residual,
                          coupling_iterations_used};
  history_.push_back(record);

  if (cfg_.verbose && (step % cfg_.output_every == 0 || step == cfg_.steps)) {
    std::cout << "[phase3 step " << step << "] t=" << std::fixed << std::setprecision(6) << time
              << " max_u=" << std::scientific << record.max_speed << " mass_drift=" << record.mass_drift
              << " div_l2=" << record.divergence_l2 << " dp=" << record.pressure_jump
              << " ch_eq=" << record.ch_equation_residual << " poisson=" << record.poisson_residual
              << " cpl=" << record.coupling_residual << " outer=" << record.coupling_iterations << "\n";
  }
}

void CoupledStaticDropletSolver::update_chemical_potential(const ScalarField &c_state, ScalarField &mu_state) const {
  ScalarField work = c_state;
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, work);
  const double alpha = 6.0 * std::sqrt(2.0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double c = work(i, j);
      const double dw = 0.5 * c * (1.0 - c) * (1.0 - 2.0 * c);
      mu_state(i, j) = alpha * (dw / cfg_.cn - cfg_.cn * p2::laplacian_center(grid_, work, i, j));
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, mu_state);
}

void CoupledStaticDropletSolver::build_phase_explicit_operator(const ScalarField &c_state, const UFaceField &u_adv,
                                                               const VFaceField &v_adv,
                                                               ScalarField &explicit_operator) const {
  ScalarField mobility(grid_, 3, 0.0);
  ScalarField mu_state(grid_, 3, 0.0);
  UFaceField adv_flux_x(grid_, 1, 0.0);
  VFaceField adv_flux_y(grid_, 1, 0.0);
  ScalarField adv_rhs(grid_, 3, 0.0);
  UFaceField diff_flux_x(grid_, 1, 0.0);
  VFaceField diff_flux_y(grid_, 1, 0.0);
  ScalarField diff_div(grid_, 3, 0.0);
  ScalarField lap_c(grid_, 3, 0.0);
  ScalarField biharm_c(grid_, 3, 0.0);
  ScalarField work = c_state;

  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, work);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      mobility(i, j) = std::max(0.0, work(i, j) * (1.0 - work(i, j)));
      lap_c(i, j) = p2::laplacian_center(grid_, work, i, j);
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, mobility);
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, lap_c);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      biharm_c(i, j) = p2::laplacian_center(grid_, lap_c, i, j);
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, biharm_c);

  update_chemical_potential(work, mu_state);
  p2::build_phase_advection_fluxes(grid_, cfg_.velocity_bc, work, u_adv, v_adv, adv_flux_x, adv_flux_y, adv_rhs);
  p2::build_phase_diffusion_fluxes(grid_, cfg_.velocity_bc, mu_state, mobility, diff_flux_x, diff_flux_y, diff_div);

  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      explicit_operator(i, j) =
          diff_div(i, j) / cfg_.pe -
          (cfg_.stabilization_a1 * lap_c(i, j) - cfg_.stabilization_a2 * biharm_c(i, j)) / cfg_.pe + adv_rhs(i, j);
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, explicit_operator);
}

void CoupledStaticDropletSolver::solve_phase_linear_system_eq25(double alpha0, const ScalarField &rhs_field,
                                                                double target_mean, ScalarField &c_state,
                                                                double &iterate_residual,
                                                                double &equation_residual) const {
  ScalarField c_iter = c_state;
  ScalarField lap_c(grid_, 3, 0.0);
  ScalarField biharm_c(grid_, 3, 0.0);
  const double omega = 0.4;
  iterate_residual = 0.0;
  equation_residual = 0.0;

  for (int iter = 0; iter < cfg_.ch_inner_iterations; ++iter) {
    p2::apply_scalar_bc(grid_, cfg_.velocity_bc, c_iter);
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        lap_c(i, j) = p2::laplacian_center(grid_, c_iter, i, j);
      }
    }
    p2::apply_scalar_bc(grid_, cfg_.velocity_bc, lap_c);
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        biharm_c(i, j) = p2::laplacian_center(grid_, lap_c, i, j);
      }
    }
    p2::apply_scalar_bc(grid_, cfg_.velocity_bc, biharm_c);

    double residual_sq = 0.0;
    double norm_sq = 0.0;
    double diff_sq = 0.0;
    double diff_norm_sq = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        const double lhs =
            alpha0 * c_iter(i, j) - (cfg_.stabilization_a1 * lap_c(i, j) - cfg_.stabilization_a2 * biharm_c(i, j)) / cfg_.pe;
        const double residual = rhs_field(i, j) - lhs;
        const double diag = alpha0 +
                            (cfg_.stabilization_a1 / cfg_.pe) * (2.0 / (grid_.dx * grid_.dx) + 2.0 / (grid_.dy * grid_.dy)) +
                            (cfg_.stabilization_a2 / cfg_.pe) *
                                square(2.0 / (grid_.dx * grid_.dx) + 2.0 / (grid_.dy * grid_.dy));
        const double c_new = clamp_phase_debug(c_iter(i, j) + omega * residual / std::max(diag, 1.0e-30));
        if (!std::isfinite(c_new)) {
          throw std::runtime_error("phase3 CH iteration produced a non-finite phase value");
        }
        residual_sq += square(residual);
        norm_sq += square(rhs_field(i, j));
        diff_sq += square(c_new - c_iter(i, j));
        diff_norm_sq += square(c_new);
        c_iter(i, j) = c_new;
      }
    }

    double current_mean = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        current_mean += c_iter(i, j);
      }
    }
    current_mean /= static_cast<double>(grid_.nx * grid_.ny);
    const double shift = target_mean - current_mean;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        c_iter(i, j) += shift;
      }
    }

    equation_residual = std::sqrt(residual_sq / std::max(norm_sq, 1.0e-30));
    iterate_residual = std::sqrt(diff_sq / std::max(diff_norm_sq, 1.0e-30));
    if (equation_residual < cfg_.ch_tolerance) {
      break;
    }
  }

  c_state = c_iter;
}

double CoupledStaticDropletSolver::solve_cahn_hilliard_semi_implicit(int step,
                                                                     const ScalarField &explicit_operator_prev_time,
                                                                     ScalarField &explicit_operator_current) {
  ScalarField rhs_field(grid_, 3, 0.0);
  ScalarField c_state = c_;

  build_phase_explicit_operator(c_, u_, v_, explicit_operator_current);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      if (step == 0) {
        rhs_field(i, j) = c_previous_step_(i, j) / cfg_.dt + explicit_operator_current(i, j);
      } else {
        rhs_field(i, j) = (4.0 * c_previous_step_(i, j) - c_two_steps_back_(i, j)) / (2.0 * cfg_.dt) +
                          2.0 * explicit_operator_current(i, j) - explicit_operator_prev_time(i, j);
      }
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, rhs_field);

  const double target_mean = (step == 0)
                                 ? compute_mass(c_previous_step_) / (grid_.lx * grid_.ly)
                                 : (4.0 * compute_mass(c_previous_step_) - compute_mass(c_two_steps_back_)) /
                                       (3.0 * grid_.lx * grid_.ly);
  const double alpha0 = (step == 0) ? (1.0 / cfg_.dt) : (3.0 / (2.0 * cfg_.dt));
  double iterate_residual = 0.0;
  double equation_residual = 0.0;
  solve_phase_linear_system_eq25(alpha0, rhs_field, target_mean, c_state, iterate_residual, equation_residual);

  c_ = c_state;
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, c_);
  update_chemical_potential(c_, mu_);
  last_ch_equation_residual_ = equation_residual;
  return iterate_residual;
}

void CoupledStaticDropletSolver::update_surface_tension_force(const ScalarField &c_old, const ScalarField &c_new) {
  ScalarField c_mid = c_new;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      c_mid(i, j) = 0.5 * (c_old(i, j) + c_new(i, j));
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, c_mid);

  ScalarField mu_mid(grid_, 3, 0.0);
  update_chemical_potential(c_mid, mu_mid);

  const double scale = 1.0 / (cfg_.re * cfg_.ca);
  for (int i = 0; i <= grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double mu_face = (i <= 0)
                                 ? 0.5 * (mu_mid(grid_.nx - 1, j) + mu_mid(0, j))
                                 : (i >= grid_.nx ? 0.5 * (mu_mid(grid_.nx - 1, j) + mu_mid(0, j))
                                                  : 0.5 * (mu_mid(i - 1, j) + mu_mid(i, j)));
      surface_fx_u_(i, j) = scale * mu_face * p2::grad_face_x_centered(grid_, c_mid, i, j);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j <= grid_.ny; ++j) {
      const double mu_face = (j <= 0)
                                 ? 0.5 * (mu_mid(i, grid_.ny - 1) + mu_mid(i, 0))
                                 : (j >= grid_.ny ? 0.5 * (mu_mid(i, grid_.ny - 1) + mu_mid(i, 0))
                                                  : 0.5 * (mu_mid(i, j - 1) + mu_mid(i, j)));
      surface_fy_v_(i, j) = scale * mu_face * p2::grad_face_y_centered(grid_, c_mid, i, j);
    }
  }
  p2::apply_u_bc(grid_, cfg_.velocity_bc, surface_fx_u_);
  p2::apply_v_bc(grid_, cfg_.velocity_bc, surface_fy_v_);
}

void CoupledStaticDropletSolver::compute_convection_terms() {
  p1::compute_convection(grid_, cfg_.velocity_bc, u_, v_, conv_u_, conv_v_);
}

double CoupledStaticDropletSolver::solve_u_helmholtz(double alpha, const UFaceField &rhs) {
  double max_residual = std::numeric_limits<double>::infinity();
  const int i_begin = cfg_.velocity_bc.periodic_x() ? 0 : 1;
  const int i_end = grid_.nx;

  for (int iter = 0; iter < cfg_.velocity_iterations; ++iter) {
    p1::apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);
    max_residual = 0.0;
    for (int i = i_begin; i < i_end; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        const double residual = rhs(i, j) - (u_star_(i, j) - alpha * p1::u_laplacian(grid_, u_star_, i, j));
        u_star_(i, j) += cfg_.velocity_relaxation * residual / u_operator_diagonal(alpha, j);
        max_residual = std::max(max_residual, std::abs(residual));
      }
    }
    if (max_residual < cfg_.velocity_tolerance) {
      break;
    }
  }
  return max_residual;
}

double CoupledStaticDropletSolver::solve_v_helmholtz(double alpha, const VFaceField &rhs) {
  double max_residual = std::numeric_limits<double>::infinity();
  const int j_begin = cfg_.velocity_bc.periodic_y() ? 0 : 1;
  const int j_end = grid_.ny;

  for (int iter = 0; iter < cfg_.velocity_iterations; ++iter) {
    p1::apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);
    max_residual = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = j_begin; j < j_end; ++j) {
        const double residual = rhs(i, j) - (v_star_(i, j) - alpha * p1::v_laplacian(grid_, v_star_, i, j));
        v_star_(i, j) += cfg_.velocity_relaxation * residual / v_operator_diagonal(alpha, i);
        max_residual = std::max(max_residual, std::abs(residual));
      }
    }
    if (max_residual < cfg_.velocity_tolerance) {
      break;
    }
  }
  return max_residual;
}

double CoupledStaticDropletSolver::u_operator_diagonal(double alpha, int j) const {
  double coeff_x = 2.0 / (grid_.dx * grid_.dx);
  double coeff_y = 0.0;
  if (cfg_.velocity_bc.periodic_y() || j > 0) {
    coeff_y += 1.0 / (grid_.dy * grid_.dy);
  } else {
    coeff_y += (1.0 - (cfg_.velocity_bc.y == BoundaryCondition::no_slip ? -1.0 : 1.0)) / (grid_.dy * grid_.dy);
  }
  if (cfg_.velocity_bc.periodic_y() || j < grid_.ny - 1) {
    coeff_y += 1.0 / (grid_.dy * grid_.dy);
  } else {
    coeff_y += (1.0 - (cfg_.velocity_bc.y == BoundaryCondition::no_slip ? -1.0 : 1.0)) / (grid_.dy * grid_.dy);
  }
  return 1.0 + alpha * (coeff_x + coeff_y);
}

double CoupledStaticDropletSolver::v_operator_diagonal(double alpha, int i) const {
  double coeff_y = 2.0 / (grid_.dy * grid_.dy);
  double coeff_x = 0.0;
  if (cfg_.velocity_bc.periodic_x() || i > 0) {
    coeff_x += 1.0 / (grid_.dx * grid_.dx);
  } else {
    coeff_x += (1.0 - (cfg_.velocity_bc.x == BoundaryCondition::no_slip ? -1.0 : 1.0)) / (grid_.dx * grid_.dx);
  }
  if (cfg_.velocity_bc.periodic_x() || i < grid_.nx - 1) {
    coeff_x += 1.0 / (grid_.dx * grid_.dx);
  } else {
    coeff_x += (1.0 - (cfg_.velocity_bc.x == BoundaryCondition::no_slip ? -1.0 : 1.0)) / (grid_.dx * grid_.dx);
  }
  return 1.0 + alpha * (coeff_x + coeff_y);
}

double CoupledStaticDropletSolver::solve_velocity_predictor(int step) {
  u_star_ = u_;
  v_star_ = v_;
  const double alpha = 0.5 * cfg_.dt / cfg_.re;
  const bool first_step = (step == 0);
  UFaceField rhs_u(grid_);
  VFaceField rhs_v(grid_);
  const int u_i_begin = cfg_.velocity_bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid_.nx;
  const int v_j_begin = cfg_.velocity_bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid_.ny;

  for (int i = u_i_begin; i < u_i_end; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double conv = first_step ? conv_u_(i, j) : 1.5 * conv_u_(i, j) - 0.5 * conv_u_prev_(i, j);
      rhs_u(i, j) = u_(i, j) + cfg_.dt *
                                  (-conv - p1::pressure_gradient_u(grid_, cfg_.velocity_bc, pressure_, i, j) +
                                   cfg_.body_force_x + surface_fx_u_(i, j)) +
                    alpha * p1::u_laplacian(grid_, u_, i, j);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = v_j_begin; j < v_j_end; ++j) {
      const double conv = first_step ? conv_v_(i, j) : 1.5 * conv_v_(i, j) - 0.5 * conv_v_prev_(i, j);
      rhs_v(i, j) = v_(i, j) + cfg_.dt *
                                  (-conv - p1::pressure_gradient_v(grid_, cfg_.velocity_bc, pressure_, i, j) +
                                   cfg_.body_force_y + surface_fy_v_(i, j)) +
                    alpha * p1::v_laplacian(grid_, v_, i, j);
    }
  }

  const double residual_u = solve_u_helmholtz(alpha, rhs_u);
  const double residual_v = solve_v_helmholtz(alpha, rhs_v);
  p1::apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);
  return std::max(residual_u, residual_v);
}

double CoupledStaticDropletSolver::solve_pressure_correction(int &iterations) {
  pressure_correction_.fill(0.0);
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_correction_);
  double residual = 0.0;

  for (int iter = 0; iter < cfg_.poisson_iterations; ++iter) {
    double max_residual = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        const bool east_open = cfg_.velocity_bc.periodic_x() || i < grid_.nx - 1;
        const bool west_open = cfg_.velocity_bc.periodic_x() || i > 0;
        const bool north_open = cfg_.velocity_bc.periodic_y() || j < grid_.ny - 1;
        const bool south_open = cfg_.velocity_bc.periodic_y() || j > 0;
        const double ae = east_open ? 1.0 / (grid_.dx * grid_.dx) : 0.0;
        const double aw = west_open ? 1.0 / (grid_.dx * grid_.dx) : 0.0;
        const double an = north_open ? 1.0 / (grid_.dy * grid_.dy) : 0.0;
        const double as = south_open ? 1.0 / (grid_.dy * grid_.dy) : 0.0;
        const double ap = ae + aw + an + as;
        const double rhs = p1::divergence_cell(grid_, u_star_, v_star_, i, j) / cfg_.dt;
        const double residual_local = ae * pressure_correction_(i + 1, j) + aw * pressure_correction_(i - 1, j) +
                                      an * pressure_correction_(i, j + 1) + as * pressure_correction_(i, j - 1) -
                                      ap * pressure_correction_(i, j) - rhs;
        pressure_correction_(i, j) += cfg_.poisson_relaxation * residual_local / std::max(ap, 1.0e-30);
        max_residual = std::max(max_residual, std::abs(residual_local));
      }
    }
    p2::apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_correction_);

    double mean = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        mean += pressure_correction_(i, j);
      }
    }
    mean /= static_cast<double>(grid_.nx * grid_.ny);
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        pressure_correction_(i, j) -= mean;
      }
    }
    p2::apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_correction_);
    residual = max_residual;
    iterations = iter + 1;
    if (max_residual < cfg_.poisson_tolerance) {
      break;
    }
  }

  return residual;
}

void CoupledStaticDropletSolver::apply_pressure_velocity_correction() {
  const int u_i_begin = cfg_.velocity_bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid_.nx;
  const int v_j_begin = cfg_.velocity_bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid_.ny;

  for (int i = u_i_begin; i < u_i_end; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      u_(i, j) = u_star_(i, j) - cfg_.dt * p1::pressure_gradient_u(grid_, cfg_.velocity_bc, pressure_correction_, i, j);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = v_j_begin; j < v_j_end; ++j) {
      v_(i, j) = v_star_(i, j) - cfg_.dt * p1::pressure_gradient_v(grid_, cfg_.velocity_bc, pressure_correction_, i, j);
    }
  }
  p1::apply_velocity_bc(grid_, cfg_.velocity_bc, u_, v_);

  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      pressure_(i, j) += pressure_correction_(i, j);
    }
  }
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_);
}

double CoupledStaticDropletSolver::compute_mass(const ScalarField &field) const {
  double sum = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      sum += field(i, j) * grid_.dx * grid_.dy;
    }
  }
  return sum;
}

double CoupledStaticDropletSolver::compute_free_energy() const {
  double energy = 0.0;
  const double alpha = 6.0 * std::sqrt(2.0);
  ScalarField work = c_;
  p2::apply_scalar_bc(grid_, cfg_.velocity_bc, work);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double c = work(i, j);
      const double bulk = 0.25 * c * c * square(1.0 - c) / cfg_.cn;
      const double grad_sq =
          square(p2::grad_center_x(grid_, work, i, j)) + square(p2::grad_center_y(grid_, work, i, j));
      energy += alpha * (bulk + 0.5 * cfg_.cn * grad_sq) * grid_.dx * grid_.dy;
    }
  }
  return energy;
}

double CoupledStaticDropletSolver::clamp_phase_debug(double value) const {
  if (!cfg_.use_phase_clamp_debug_only) {
    return value;
  }
  return std::clamp(value, -0.05, 1.05);
}

double CoupledStaticDropletSolver::divergence_l2() const { return p1::divergence_l2(grid_, u_, v_); }

double CoupledStaticDropletSolver::divergence_max() const { return p1::divergence_max_abs(grid_, u_, v_); }

double CoupledStaticDropletSolver::kinetic_energy() const {
  double value = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double uc = p1::cell_centered_u(u_, i, j);
      const double vc = p1::cell_centered_v(v_, i, j);
      value += 0.5 * (uc * uc + vc * vc) * grid_.dx * grid_.dy;
    }
  }
  return value;
}

double CoupledStaticDropletSolver::max_speed() const {
  double value = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double uc = p1::cell_centered_u(u_, i, j);
      const double vc = p1::cell_centered_v(v_, i, j);
      value = std::max(value, std::sqrt(uc * uc + vc * vc));
    }
  }
  return value;
}

double CoupledStaticDropletSolver::pressure_jump() const {
  double inside_sum = 0.0;
  double outside_sum = 0.0;
  double inside_count = 0.0;
  double outside_count = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      if (c_(i, j) > 0.75) {
        inside_sum += pressure_(i, j);
        inside_count += 1.0;
      } else if (c_(i, j) < 0.25) {
        outside_sum += pressure_(i, j);
        outside_count += 1.0;
      }
    }
  }
  if (inside_count <= 0.0 || outside_count <= 0.0) {
    return 0.0;
  }
  return inside_sum / inside_count - outside_sum / outside_count;
}

double CoupledStaticDropletSolver::scalar_diff_l2(const ScalarField &current, const ScalarField &reference) const {
  double diff_sq = 0.0;
  double norm_sq = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      diff_sq += square(current(i, j) - reference(i, j));
      norm_sq += square(current(i, j));
    }
  }
  return std::sqrt(diff_sq / std::max(norm_sq, 1.0e-30));
}

double CoupledStaticDropletSolver::u_diff_l2(const UFaceField &current, const UFaceField &reference) const {
  double diff_sq = 0.0;
  double norm_sq = 0.0;
  for (int i = 0; i <= grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      diff_sq += square(current(i, j) - reference(i, j));
      norm_sq += square(current(i, j));
    }
  }
  return std::sqrt(diff_sq / std::max(norm_sq, 1.0e-30));
}

double CoupledStaticDropletSolver::v_diff_l2(const VFaceField &current, const VFaceField &reference) const {
  double diff_sq = 0.0;
  double norm_sq = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j <= grid_.ny; ++j) {
      diff_sq += square(current(i, j) - reference(i, j));
      norm_sq += square(current(i, j));
    }
  }
  return std::sqrt(diff_sq / std::max(norm_sq, 1.0e-30));
}

double CoupledStaticDropletSolver::compute_coupling_residual(const ScalarField &c_old, const UFaceField &u_old,
                                                             const VFaceField &v_old, const ScalarField &p_old) const {
  const double rc = scalar_diff_l2(c_, c_old);
  const double ru = u_diff_l2(u_, u_old);
  const double rv = v_diff_l2(v_, v_old);
  const double rp = scalar_diff_l2(pressure_, p_old);
  return std::max(std::max(rc, ru), std::max(rv, rp));
}

void CoupledStaticDropletSolver::finalize_summary() {
  const StepRecord &last = history_.back();
  summary_.name = cfg_.name;
  summary_.nx = cfg_.nx;
  summary_.ny = cfg_.ny;
  summary_.dt = cfg_.dt;
  summary_.steps = cfg_.steps;
  summary_.final_time = static_cast<double>(cfg_.steps) * cfg_.dt;
  summary_.cn = cfg_.cn;
  summary_.re = cfg_.re;
  summary_.ca = cfg_.ca;
  summary_.mass = last.mass;
  summary_.mass_drift = last.mass_drift;
  summary_.free_energy = last.free_energy;
  summary_.c_min = last.c_min;
  summary_.c_max = last.c_max;
  summary_.max_speed = last.max_speed;
  summary_.peak_max_speed = last_peak_speed_;
  summary_.divergence_l2 = last.divergence_l2;
  summary_.divergence_max = last.divergence_max;
  summary_.pressure_jump = last.pressure_jump;
  summary_.laplace_pressure_jump_estimate =
      cfg_.interface_radius > 0.0 ? (1.0 / (cfg_.re * cfg_.ca * cfg_.interface_radius)) : 0.0;
  summary_.ch_iterate_residual = last.ch_iterate_residual;
  summary_.ch_equation_residual = last.ch_equation_residual;
  summary_.poisson_residual = last.poisson_residual;
  summary_.poisson_iterations = last.poisson_iterations;
  summary_.coupling_residual = last.coupling_residual;
  summary_.coupling_iterations = last.coupling_iterations;
}

} // namespace ding::phase3
