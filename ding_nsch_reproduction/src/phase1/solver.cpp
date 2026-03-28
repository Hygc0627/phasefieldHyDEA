#include "solver.hpp"

#include "io.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ding::phase1 {

namespace {

double square(double value) { return value * value; }

constexpr double kPi = 3.14159265358979323846;

} // namespace

ProjectionReport apply_projection(const Grid2D &grid, const BoundarySet &bc, const Phase1Config &cfg, UFaceField &u,
                                  VFaceField &v, ScalarField &pressure, ScalarField &phi) {
  apply_velocity_bc(grid, bc, u, v);
  ProjectionReport report;
  report.divergence_before = divergence_l2(grid, u, v);
  phi.fill(0.0);
  apply_scalar_bc(grid, bc, phi);

  for (int iter = 0; iter < cfg.poisson_iterations; ++iter) {
    double max_residual = 0.0;
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        const bool east_open = bc.periodic_x() || i < grid.nx - 1;
        const bool west_open = bc.periodic_x() || i > 0;
        const bool north_open = bc.periodic_y() || j < grid.ny - 1;
        const bool south_open = bc.periodic_y() || j > 0;
        const double ae = east_open ? 1.0 / (grid.dx * grid.dx) : 0.0;
        const double aw = west_open ? 1.0 / (grid.dx * grid.dx) : 0.0;
        const double an = north_open ? 1.0 / (grid.dy * grid.dy) : 0.0;
        const double as = south_open ? 1.0 / (grid.dy * grid.dy) : 0.0;
        const double ap = ae + aw + an + as;
        const double rhs = divergence_cell(grid, u, v, i, j) / cfg.dt;
        const double residual = (ae * phi(i + 1, j) + aw * phi(i - 1, j) + an * phi(i, j + 1) +
                                 as * phi(i, j - 1) - ap * phi(i, j) - rhs);
        phi(i, j) += cfg.poisson_relaxation * residual / std::max(ap, 1.0e-30);
        max_residual = std::max(max_residual, std::abs(residual));
      }
    }
    apply_scalar_bc(grid, bc, phi);

    double mean = 0.0;
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        mean += phi(i, j);
      }
    }
    mean /= static_cast<double>(grid.nx * grid.ny);
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        phi(i, j) -= mean;
      }
    }
    apply_scalar_bc(grid, bc, phi);
    report.iterations = iter + 1;
    report.residual = max_residual;
    if (max_residual < cfg.poisson_tolerance) {
      break;
    }
  }

  const int u_i_begin = bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid.nx;
  for (int i = u_i_begin; i < u_i_end; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      u(i, j) -= cfg.dt * pressure_gradient_u(grid, bc, phi, i, j);
    }
  }

  const int v_j_begin = bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid.ny;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = v_j_begin; j < v_j_end; ++j) {
      v(i, j) -= cfg.dt * pressure_gradient_v(grid, bc, phi, i, j);
    }
  }

  apply_velocity_bc(grid, bc, u, v);
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      pressure(i, j) += phi(i, j);
    }
  }
  apply_scalar_bc(grid, bc, pressure);

  report.divergence_after = divergence_l2(grid, u, v);
  return report;
}

SinglePhaseSolver::SinglePhaseSolver(Phase1Config cfg)
    : cfg_(std::move(cfg)), grid_(cfg_.nx, cfg_.ny, cfg_.lx, cfg_.ly), u_(grid_), v_(grid_), u_star_(grid_),
      v_star_(grid_), conv_u_(grid_), conv_v_(grid_), conv_u_prev_(grid_), conv_v_prev_(grid_),
      pressure_(grid_), phi_(grid_) {}

void SinglePhaseSolver::run() {
  initialize_fields();
  history_.clear();
  history_.push_back({0, 0.0, divergence_l2(grid_, u_, v_), divergence_max_abs(grid_, u_, v_), kinetic_energy(), 0.0, 0});

  for (int step = 1; step <= cfg_.steps; ++step) {
    advance_step(step);
  }

  finalize_summary();
  write_phase1_outputs(cfg_, grid_, history_, summary_, u_, v_, pressure_, [this](double x, double y) {
    return std::pair<double, double>{exact_u(x, y, summary_.final_time), exact_v(x, y, summary_.final_time)};
  });
}

void SinglePhaseSolver::initialize_fields() {
  u_.fill(0.0);
  v_.fill(0.0);
  pressure_.fill(0.0);
  phi_.fill(0.0);
  conv_u_prev_.fill(0.0);
  conv_v_prev_.fill(0.0);

  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green:
    initialize_taylor_green();
    break;
  case BenchmarkType::poiseuille:
    initialize_poiseuille();
    break;
  }

  apply_velocity_bc(grid_, cfg_.velocity_bc, u_, v_);
  apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_);
}

void SinglePhaseSolver::initialize_taylor_green() {
  for (int i = 0; i <= grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = static_cast<double>(i) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      u_(i, j) = exact_u(x, y, 0.0);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j <= grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = static_cast<double>(j) * grid_.dy;
      v_(i, j) = exact_v(x, y, 0.0);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      pressure_(i, j) = exact_pressure(x, y, 0.0);
    }
  }
}

void SinglePhaseSolver::initialize_poiseuille() {
  for (int i = 0; i <= grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      u_(i, j) = exact_u(static_cast<double>(i) * grid_.dx, y, 0.0);
    }
  }
}

void SinglePhaseSolver::advance_step(int step) {
  apply_velocity_bc(grid_, cfg_.velocity_bc, u_, v_);
  apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_);
  compute_convection(grid_, cfg_.velocity_bc, u_, v_, conv_u_, conv_v_);

  UFaceField rhs_u(grid_);
  VFaceField rhs_v(grid_);
  const double alpha = 0.5 * cfg_.viscosity * cfg_.dt;
  const bool first_step = (step == 1);
  const int u_i_begin = cfg_.velocity_bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid_.nx;
  const int v_j_begin = cfg_.velocity_bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid_.ny;

  for (int i = u_i_begin; i < u_i_end; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double conv = first_step ? conv_u_(i, j) : 1.5 * conv_u_(i, j) - 0.5 * conv_u_prev_(i, j);
      rhs_u(i, j) = u_(i, j) + cfg_.dt * (-conv - pressure_gradient_u(grid_, cfg_.velocity_bc, pressure_, i, j) +
                                          cfg_.body_force_x) +
                    alpha * u_laplacian(grid_, u_, i, j);
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = v_j_begin; j < v_j_end; ++j) {
      const double conv = first_step ? conv_v_(i, j) : 1.5 * conv_v_(i, j) - 0.5 * conv_v_prev_(i, j);
      rhs_v(i, j) = v_(i, j) + cfg_.dt * (-conv - pressure_gradient_v(grid_, cfg_.velocity_bc, pressure_, i, j) +
                                          cfg_.body_force_y) +
                    alpha * v_laplacian(grid_, v_, i, j);
    }
  }

  u_star_ = u_;
  v_star_ = v_;
  solve_u_helmholtz(alpha, rhs_u);
  solve_v_helmholtz(alpha, rhs_v);
  apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);

  const ProjectionReport projection =
      apply_projection(grid_, cfg_.velocity_bc, cfg_, u_star_, v_star_, pressure_, phi_);
  u_ = u_star_;
  v_ = v_star_;

  conv_u_prev_ = conv_u_;
  conv_v_prev_ = conv_v_;

  const double time = static_cast<double>(step) * cfg_.dt;
  const StepRecord record{step, time, divergence_l2(grid_, u_, v_), divergence_max_abs(grid_, u_, v_), kinetic_energy(),
                          projection.residual, projection.iterations};
  history_.push_back(record);
  if (cfg_.verbose && (step % cfg_.output_every == 0 || step == cfg_.steps)) {
    std::cout << "[phase1 step " << step << "] t=" << std::fixed << std::setprecision(6) << time
              << " div_l2=" << std::scientific << record.divergence_l2 << " div_max=" << record.divergence_max
              << " poisson_res=" << projection.residual << " poisson_it=" << projection.iterations << "\n";
  }
}

double SinglePhaseSolver::solve_u_helmholtz(double alpha, const UFaceField &rhs) {
  double max_residual = std::numeric_limits<double>::infinity();
  const int u_i_begin = cfg_.velocity_bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid_.nx;

  for (int iter = 0; iter < cfg_.velocity_iterations; ++iter) {
    apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);
    max_residual = 0.0;
    for (int i = u_i_begin; i < u_i_end; ++i) {
      for (int j = 0; j < grid_.ny; ++j) {
        const double residual = rhs(i, j) - (u_star_(i, j) - alpha * u_laplacian(grid_, u_star_, i, j));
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

double SinglePhaseSolver::solve_v_helmholtz(double alpha, const VFaceField &rhs) {
  double max_residual = std::numeric_limits<double>::infinity();
  const int v_j_begin = cfg_.velocity_bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid_.ny;

  for (int iter = 0; iter < cfg_.velocity_iterations; ++iter) {
    apply_velocity_bc(grid_, cfg_.velocity_bc, u_star_, v_star_);
    max_residual = 0.0;
    for (int i = 0; i < grid_.nx; ++i) {
      for (int j = v_j_begin; j < v_j_end; ++j) {
        const double residual = rhs(i, j) - (v_star_(i, j) - alpha * v_laplacian(grid_, v_star_, i, j));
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

double SinglePhaseSolver::u_operator_diagonal(double alpha, int j) const {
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

double SinglePhaseSolver::v_operator_diagonal(double alpha, int i) const {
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

double SinglePhaseSolver::kinetic_energy() const {
  double energy = 0.0;
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double uc = cell_centered_u(u_, i, j);
      const double vc = cell_centered_v(v_, i, j);
      energy += 0.5 * cfg_.density * (uc * uc + vc * vc) * grid_.dx * grid_.dy;
    }
  }
  return energy;
}

double SinglePhaseSolver::exact_u(double x, double y, double time) const {
  const double kx = 2.0 * kPi / grid_.lx;
  const double ky = 2.0 * kPi / grid_.ly;
  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green: {
    const double decay = std::exp(-(square(kx) + square(ky)) * cfg_.viscosity * time);
    return -std::cos(kx * x) * std::sin(ky * y) * decay;
  }
  case BenchmarkType::poiseuille: {
    const double g = cfg_.body_force_x;
    return g * y * (grid_.ly - y) / (2.0 * cfg_.viscosity);
  }
  }
  return 0.0;
}

double SinglePhaseSolver::exact_v(double x, double y, double time) const {
  const double kx = 2.0 * kPi / grid_.lx;
  const double ky = 2.0 * kPi / grid_.ly;
  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green: {
    const double decay = std::exp(-(square(kx) + square(ky)) * cfg_.viscosity * time);
    return std::sin(kx * x) * std::cos(ky * y) * decay;
  }
  case BenchmarkType::poiseuille:
    return 0.0;
  }
  return 0.0;
}

double SinglePhaseSolver::exact_pressure(double x, double y, double time) const {
  const double kx = 2.0 * kPi / grid_.lx;
  const double ky = 2.0 * kPi / grid_.ly;
  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green: {
    const double decay = std::exp(-2.0 * (square(kx) + square(ky)) * cfg_.viscosity * time);
    return -0.25 * (std::cos(2.0 * kx * x) + std::cos(2.0 * ky * y)) * decay;
  }
  case BenchmarkType::poiseuille:
    return 0.0;
  }
  return 0.0;
}

double SinglePhaseSolver::exact_dpdx(double x, double y, double time) const {
  (void)y;
  const double kx = 2.0 * kPi / grid_.lx;
  const double ky = 2.0 * kPi / grid_.ly;
  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green: {
    const double decay = std::exp(-2.0 * (square(kx) + square(ky)) * cfg_.viscosity * time);
    return 0.5 * kx * std::sin(2.0 * kx * x) * decay;
  }
  case BenchmarkType::poiseuille:
    return 0.0;
  }
  return 0.0;
}

double SinglePhaseSolver::exact_dpdy(double x, double y, double time) const {
  (void)x;
  const double kx = 2.0 * kPi / grid_.lx;
  const double ky = 2.0 * kPi / grid_.ly;
  switch (cfg_.benchmark) {
  case BenchmarkType::taylor_green: {
    const double decay = std::exp(-2.0 * (square(kx) + square(ky)) * cfg_.viscosity * time);
    return 0.5 * ky * std::sin(2.0 * ky * y) * decay;
  }
  case BenchmarkType::poiseuille:
    return 0.0;
  }
  return 0.0;
}

void SinglePhaseSolver::finalize_summary() {
  const double final_time = static_cast<double>(cfg_.steps) * cfg_.dt;
  double velocity_error_sq = 0.0;
  double pressure_grad_error_sq = 0.0;
  int pressure_grad_count = 0;

  apply_velocity_bc(grid_, cfg_.velocity_bc, u_, v_);
  apply_scalar_bc(grid_, cfg_.velocity_bc, pressure_);

  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      const double ue = exact_u(x, y, final_time);
      const double ve = exact_v(x, y, final_time);
      velocity_error_sq += square(cell_centered_u(u_, i, j) - ue) + square(cell_centered_v(v_, i, j) - ve);
    }
  }

  for (int i = 0; i <= grid_.nx; ++i) {
    if (!cfg_.velocity_bc.periodic_x() && (i == 0 || i == grid_.nx)) {
      continue;
    }
    for (int j = 0; j < grid_.ny; ++j) {
      const double x = static_cast<double>(i) * grid_.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid_.dy;
      pressure_grad_error_sq += square(pressure_gradient_u(grid_, cfg_.velocity_bc, pressure_, i, j) -
                                       exact_dpdx(x, y, final_time));
      ++pressure_grad_count;
    }
  }
  for (int i = 0; i < grid_.nx; ++i) {
    for (int j = 0; j <= grid_.ny; ++j) {
      if (!cfg_.velocity_bc.periodic_y() && (j == 0 || j == grid_.ny)) {
        continue;
      }
      const double x = (static_cast<double>(i) + 0.5) * grid_.dx;
      const double y = static_cast<double>(j) * grid_.dy;
      pressure_grad_error_sq += square(pressure_gradient_v(grid_, cfg_.velocity_bc, pressure_, i, j) -
                                       exact_dpdy(x, y, final_time));
      ++pressure_grad_count;
    }
  }

  const StepRecord &last = history_.back();
  summary_.name = cfg_.name;
  summary_.benchmark = benchmark_name(cfg_.benchmark);
  summary_.nx = cfg_.nx;
  summary_.ny = cfg_.ny;
  summary_.dt = cfg_.dt;
  summary_.steps = cfg_.steps;
  summary_.final_time = final_time;
  summary_.viscosity = cfg_.viscosity;
  summary_.velocity_l2_error = std::sqrt(velocity_error_sq / static_cast<double>(2 * grid_.nx * grid_.ny));
  summary_.pressure_gradient_l2_error =
      std::sqrt(pressure_grad_error_sq / std::max(static_cast<double>(pressure_grad_count), 1.0));
  summary_.divergence_l2 = last.divergence_l2;
  summary_.divergence_max = last.divergence_max;
  summary_.kinetic_energy = last.kinetic_energy;
  summary_.poisson_residual = last.poisson_residual;
  summary_.poisson_iterations = last.poisson_iterations;
}

} // namespace ding::phase1
