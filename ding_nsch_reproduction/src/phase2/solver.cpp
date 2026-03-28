#include "solver.hpp"

#include "io.hpp"
#include "operators.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace ding::phase2 {

namespace {

double square(double x) { return x * x; }

constexpr double kPi = 3.14159265358979323846;

} // namespace

CahnHilliardSolver::CahnHilliardSolver(Phase2Config cfg)
    : cfg_(std::move(cfg)), grid_(cfg_.nx, cfg_.ny, cfg_.lx, cfg_.ly), c_(grid_, 3), c_previous_step_(grid_, 3),
      c_two_steps_back_(grid_, 3), mu_(grid_, 3), phase_explicit_operator_prev_(grid_, 3), u_adv_(grid_, 1),
      v_adv_(grid_, 1) {}

void CahnHilliardSolver::run() {
  initialize_phase();
  initialize_velocity_field();
  apply_scalar_bc(grid_, cfg_.scalar_bc, c_);
  c_previous_step_ = c_;
  c_two_steps_back_ = c_;
  phase_explicit_operator_prev_.fill(0.0);
  update_chemical_potential(c_, mu_);
  initial_mass_ = compute_mass(c_);

  double c_min = c_(0, 0);
  double c_max = c_(0, 0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      c_min = std::min(c_min, c_(i, j));
      c_max = std::max(c_max, c_(i, j));
    }
  }

  history_.clear();
  history_.push_back({0, 0.0, initial_mass_, 0.0, compute_free_energy(), c_min, c_max, 0.0, 0.0,
                      compute_interface_error_l2(0.0)});

  for (int step = 1; step <= cfg_.steps; ++step) {
    advance_step(step);
  }
  finalize_summary();
  write_phase2_outputs(cfg_, grid_, history_, summary_, c_, mu_, [this](double x, double y) {
    return exact_phase_value(x, y, summary_.final_time);
  });
}

void CahnHilliardSolver::initialize_phase() {
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      c_(i, j) = exact_phase_value(x, y, 0.0);
    }
  }
}

void CahnHilliardSolver::initialize_velocity_field() {
  u_adv_.fill(0.0);
  v_adv_.fill(0.0);
  if (cfg_.velocity_field == VelocityFieldType::uniform) {
    for (int i = 0; i <= grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        u_adv_(i, j) = cfg_.advect_u;
      }
    }
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j <= grid_.ny; ++j) {
        v_adv_(i, j) = cfg_.advect_v;
      }
    }
  }
  apply_u_bc(grid_, cfg_.scalar_bc, u_adv_);
  apply_v_bc(grid_, cfg_.scalar_bc, v_adv_);
}

void CahnHilliardSolver::advance_step(int step) {
  c_two_steps_back_ = c_previous_step_;
  c_previous_step_ = c_;
  const double iterate_residual = solve_cahn_hilliard_semi_implicit(step - 1);
  const double time = static_cast<double>(step) * cfg_.dt;

  double c_min = c_(0, 0);
  double c_max = c_(0, 0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      c_min = std::min(c_min, c_(i, j));
      c_max = std::max(c_max, c_(i, j));
    }
  }
  const StepRecord record{step, time, compute_mass(c_), std::abs(compute_mass(c_) - initial_mass_), compute_free_energy(),
                          c_min, c_max, iterate_residual, last_equation_residual_, compute_interface_error_l2(time)};
  history_.push_back(record);

  if (cfg_.verbose && (step % cfg_.output_every == 0 || step == cfg_.steps)) {
    std::cout << "[phase2 step " << step << "] t=" << std::fixed << std::setprecision(6) << time
              << " mass_drift=" << std::scientific << record.mass_drift << " free_energy=" << record.free_energy
              << " c_min=" << record.c_min << " c_max=" << record.c_max
              << " ch_iter=" << record.iterate_residual << " ch_eq=" << record.equation_residual
              << " interface_l2=" << record.interface_error_l2 << "\n";
  }
}

void CahnHilliardSolver::update_chemical_potential(const ScalarField &c_state, ScalarField &mu_state) const {
  ScalarField work = c_state;
  apply_scalar_bc(grid_, cfg_.scalar_bc, work);
  const double alpha = 6.0 * std::sqrt(2.0);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double c = work(i, j);
      const double dw = 0.5 * c * (1.0 - c) * (1.0 - 2.0 * c);
      mu_state(i, j) = alpha * (dw / cfg_.cn - cfg_.cn * laplacian_center(grid_, work, i, j));
    }
  }
  apply_scalar_bc(grid_, cfg_.scalar_bc, mu_state);
}

void CahnHilliardSolver::build_phase_explicit_operator(const ScalarField &c_state, ScalarField &explicit_operator) const {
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
  apply_scalar_bc(grid_, cfg_.scalar_bc, work);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      mobility(i, j) = std::max(0.0, work(i, j) * (1.0 - work(i, j)));
      lap_c(i, j) = laplacian_center(grid_, work, i, j);
    }
  }
  apply_scalar_bc(grid_, cfg_.scalar_bc, mobility);
  apply_scalar_bc(grid_, cfg_.scalar_bc, lap_c);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      biharm_c(i, j) = laplacian_center(grid_, lap_c, i, j);
    }
  }
  apply_scalar_bc(grid_, cfg_.scalar_bc, biharm_c);

  update_chemical_potential(work, mu_state);
  build_phase_advection_fluxes(grid_, cfg_.scalar_bc, work, u_adv_, v_adv_, adv_flux_x, adv_flux_y, adv_rhs);
  build_phase_diffusion_fluxes(grid_, cfg_.scalar_bc, mu_state, mobility, diff_flux_x, diff_flux_y, diff_div);

  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      explicit_operator(i, j) =
          diff_div(i, j) / cfg_.pe -
          (cfg_.stabilization_a1 * lap_c(i, j) - cfg_.stabilization_a2 * biharm_c(i, j)) / cfg_.pe + adv_rhs(i, j);
    }
  }
  apply_scalar_bc(grid_, cfg_.scalar_bc, explicit_operator);
}

void CahnHilliardSolver::solve_phase_linear_system_eq25(double alpha0, const ScalarField &rhs_field, double target_mean, ScalarField &c_state,
                                                        double &iterate_residual, double &equation_residual) const {
  ScalarField c_iter = c_state;
  ScalarField lap_c(grid_, 3, 0.0);
  ScalarField biharm_c(grid_, 3, 0.0);
  const double omega = 0.9;
  iterate_residual = 0.0;
  equation_residual = 0.0;

  for (int iter = 0; iter < cfg_.ch_inner_iterations; ++iter) {
    apply_scalar_bc(grid_, cfg_.scalar_bc, c_iter);
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        lap_c(i, j) = laplacian_center(grid_, c_iter, i, j);
      }
    }
    apply_scalar_bc(grid_, cfg_.scalar_bc, lap_c);
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        biharm_c(i, j) = laplacian_center(grid_, lap_c, i, j);
      }
    }
    apply_scalar_bc(grid_, cfg_.scalar_bc, biharm_c);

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

double CahnHilliardSolver::solve_cahn_hilliard_semi_implicit(int step) {
  ScalarField rhs_field(grid_, 3, 0.0);
  ScalarField explicit_operator_n(grid_, 3, 0.0);
  ScalarField c_state = c_;

  build_phase_explicit_operator(c_, explicit_operator_n);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      if (step == 0) {
        rhs_field(i, j) = c_previous_step_(i, j) / cfg_.dt + explicit_operator_n(i, j);
      } else {
        rhs_field(i, j) = (4.0 * c_previous_step_(i, j) - c_two_steps_back_(i, j)) / (2.0 * cfg_.dt) +
                          2.0 * explicit_operator_n(i, j) - phase_explicit_operator_prev_(i, j);
      }
    }
  }
  apply_scalar_bc(grid_, cfg_.scalar_bc, rhs_field);

  const double target_mean = (step == 0)
                                 ? compute_mass(c_previous_step_) / (grid_.lx * grid_.ly)
                                 : (4.0 * compute_mass(c_previous_step_) - compute_mass(c_two_steps_back_)) /
                                       (3.0 * grid_.lx * grid_.ly);
  const double alpha0 = (step == 0) ? (1.0 / cfg_.dt) : (3.0 / (2.0 * cfg_.dt));
  double iterate_residual = 0.0;
  double equation_residual = 0.0;
  solve_phase_linear_system_eq25(alpha0, rhs_field, target_mean, c_state, iterate_residual, equation_residual);

  c_ = c_state;
  apply_scalar_bc(grid_, cfg_.scalar_bc, c_);
  update_chemical_potential(c_, mu_);
  last_equation_residual_ = equation_residual;
  phase_explicit_operator_prev_ = explicit_operator_n;
  return iterate_residual;
}

double CahnHilliardSolver::compute_mass(const ScalarField &field) const {
  double sum = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      sum += field(i, j) * grid_.dx * grid_.dy;
    }
  }
  return sum;
}

double CahnHilliardSolver::compute_free_energy() const {
  double energy = 0.0;
  const double alpha = 6.0 * std::sqrt(2.0);
  ScalarField work = c_;
  apply_scalar_bc(grid_, cfg_.scalar_bc, work);
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double c = work(i, j);
      const double bulk = 0.25 * c * c * square(1.0 - c) / cfg_.cn;
      const double grad_sq = square(grad_center_x(grid_, work, i, j)) + square(grad_center_y(grid_, work, i, j));
      energy += alpha * (bulk + 0.5 * cfg_.cn * grad_sq) * grid_.dx * grid_.dy;
    }
  }
  return energy;
}

double CahnHilliardSolver::clamp_phase_debug(double value) const {
  if (!cfg_.use_phase_clamp_debug_only) {
    return value;
  }
  return std::clamp(value, -0.05, 1.05);
}

double CahnHilliardSolver::exact_phase_value(double x, double y, double time) const {
  double x_shift = x;
  double y_shift = y;
  if (cfg_.velocity_field == VelocityFieldType::uniform && cfg_.scalar_bc.periodic_x()) {
    x_shift -= cfg_.advect_u * time;
    x_shift = std::fmod(x_shift, grid_.lx);
    if (x_shift < 0.0) {
      x_shift += grid_.lx;
    }
  }
  if (cfg_.velocity_field == VelocityFieldType::uniform && cfg_.scalar_bc.periodic_y()) {
    y_shift -= cfg_.advect_v * time;
    y_shift = std::fmod(y_shift, grid_.ly);
    if (y_shift < 0.0) {
      y_shift += grid_.ly;
    }
  }

  double y0 = cfg_.interface_center_y;
  if (cfg_.initial_condition == InitialCondition::perturbed_interface) {
    y0 += cfg_.interface_amplitude * std::cos(2.0 * kPi * cfg_.interface_wavenumber * x_shift / grid_.lx);
  }
  // For W(c)=0.25*c^2*(1-c)^2, the 1D equilibrium interface width is 2*sqrt(2)*Cn.
  return 0.5 - 0.5 * std::tanh((y_shift - y0) / (2.0 * std::sqrt(2.0) * cfg_.cn));
}

double CahnHilliardSolver::compute_interface_error_l2(double time) const {
  if (cfg_.initial_condition == InitialCondition::perturbed_interface &&
      cfg_.velocity_field != VelocityFieldType::uniform) {
    return 0.0;
  }
  double sum = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      const double diff = c_(i, j) - exact_phase_value(x, y, time);
      sum += diff * diff;
    }
  }
  return std::sqrt(sum / static_cast<double>(grid_.nx * grid_.ny));
}

double CahnHilliardSolver::compute_interface_thickness() const {
  if (cfg_.initial_condition != InitialCondition::flat_interface) {
    return 0.0;
  }
  std::vector<double> avg_c(static_cast<std::size_t>(grid_.ny), 0.0);
  for (int j = 0; j < grid_.ny; ++j) {
    for (int i = 0; i < grid_.nx; ++i) {
      avg_c[static_cast<std::size_t>(j)] += c_(i, j);
    }
    avg_c[static_cast<std::size_t>(j)] /= static_cast<double>(grid_.nx);
  }

  auto crossing = [&](double target) {
    for (int j = 0; j < grid_.ny - 1; ++j) {
      const double c0 = avg_c[static_cast<std::size_t>(j)];
      const double c1 = avg_c[static_cast<std::size_t>(j + 1)];
      if ((c0 - target) * (c1 - target) <= 0.0 && std::abs(c1 - c0) > 1.0e-14) {
        const double y0 = (static_cast<double>(j) + 0.5) * grid_.dy;
        const double y1 = (static_cast<double>(j + 1) + 0.5) * grid_.dy;
        const double ratio = (target - c0) / (c1 - c0);
        return y0 + ratio * (y1 - y0);
      }
    }
    return 0.0;
  };

  const double y_lo = crossing(0.9);
  const double y_hi = crossing(0.1);
  return std::abs(y_hi - y_lo);
}

void CahnHilliardSolver::finalize_summary() {
  const StepRecord &last = history_.back();
  const double thickness = compute_interface_thickness();
  const double exact_thickness = 2.0 * std::sqrt(2.0) * cfg_.cn * std::atanh(0.8);
  summary_.name = cfg_.name;
  summary_.nx = cfg_.nx;
  summary_.ny = cfg_.ny;
  summary_.dt = cfg_.dt;
  summary_.steps = cfg_.steps;
  summary_.final_time = static_cast<double>(cfg_.steps) * cfg_.dt;
  summary_.mass = last.mass;
  summary_.mass_drift = last.mass_drift;
  summary_.free_energy = last.free_energy;
  summary_.c_min = last.c_min;
  summary_.c_max = last.c_max;
  summary_.interface_error_l2 = last.interface_error_l2;
  summary_.interface_thickness = thickness;
  summary_.interface_thickness_error = thickness > 0.0 ? std::abs(thickness - exact_thickness) : 0.0;
  summary_.ch_iterate_residual = last.iterate_residual;
  summary_.ch_equation_residual = last.equation_residual;
}

} // namespace ding::phase2
