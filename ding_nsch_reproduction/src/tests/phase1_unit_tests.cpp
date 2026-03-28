#include "phase1/config.hpp"
#include "phase1/operators.hpp"
#include "phase1/solver.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using ding::phase1::BoundaryCondition;
using ding::phase1::BoundarySet;
using ding::phase1::Grid2D;
using ding::phase1::Phase1Config;
using ding::phase1::ScalarField;
using ding::phase1::UFaceField;
using ding::phase1::VFaceField;

constexpr double kPi = 3.14159265358979323846;

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_operator_exactness() {
  const Grid2D grid(16, 12, 1.0, 1.0);
  const BoundarySet bc{BoundaryCondition::periodic, BoundaryCondition::periodic};
  ScalarField scalar(grid);
  UFaceField u(grid);
  VFaceField v(grid);

  for (int i = -1; i <= grid.nx; ++i) {
    for (int j = -1; j <= grid.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid.dy;
      scalar(i, j) = 2.0 * x - 3.0 * y;
    }
  }
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      require(std::abs(ding::phase1::scalar_laplacian(grid, scalar, i, j)) < 1.0e-12,
              "linear scalar field should have zero Laplacian");
    }
  }

  for (int i = -1; i <= grid.nx + 1; ++i) {
    for (int j = -1; j < grid.ny + 1; ++j) {
      u(i, j) = 1.5;
    }
  }
  for (int i = -1; i < grid.nx + 1; ++i) {
    for (int j = -1; j <= grid.ny + 1; ++j) {
      v(i, j) = -0.75;
    }
  }
  ding::phase1::apply_velocity_bc(grid, bc, u, v);
  require(ding::phase1::divergence_l2(grid, u, v) < 1.0e-14, "uniform velocity should be divergence free");
}

void test_divergence_of_gradient() {
  const Grid2D grid(48, 48, 1.0, 1.0);
  const BoundarySet bc{BoundaryCondition::periodic, BoundaryCondition::periodic};
  ScalarField pressure(grid);
  UFaceField grad_u(grid);
  VFaceField grad_v(grid);

  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid.dy;
      pressure(i, j) = std::sin(2.0 * kPi * x) * std::sin(2.0 * kPi * y);
    }
  }
  ding::phase1::apply_scalar_bc(grid, bc, pressure);

  for (int i = 0; i <= grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      grad_u(i, j) = ding::phase1::pressure_gradient_u(grid, bc, pressure, i, j);
    }
  }
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j <= grid.ny; ++j) {
      grad_v(i, j) = ding::phase1::pressure_gradient_v(grid, bc, pressure, i, j);
    }
  }
  ding::phase1::apply_velocity_bc(grid, bc, grad_u, grad_v);

  double error_sq = 0.0;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid.dy;
      const double exact = -8.0 * kPi * kPi * std::sin(2.0 * kPi * x) * std::sin(2.0 * kPi * y);
      const double discrete = ding::phase1::divergence_cell(grid, grad_u, grad_v, i, j);
      error_sq += (discrete - exact) * (discrete - exact);
    }
  }
  const double l2 = std::sqrt(error_sq / static_cast<double>(grid.nx * grid.ny));
  require(l2 < 2.0e-1, "div(grad(p)) should approximate analytic Laplacian");
}

void test_projection_reduces_divergence() {
  const Grid2D grid(32, 32, 1.0, 1.0);
  const BoundarySet bc{BoundaryCondition::periodic, BoundaryCondition::periodic};
  UFaceField u(grid);
  VFaceField v(grid);
  ScalarField p(grid);
  ScalarField phi(grid);
  for (int i = 0; i <= grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      const double x = static_cast<double>(i) * grid.dx;
      const double y = (static_cast<double>(j) + 0.5) * grid.dy;
      u(i, j) = std::sin(2.0 * kPi * x) * std::sin(2.0 * kPi * y);
    }
  }
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j <= grid.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double y = static_cast<double>(j) * grid.dy;
      v(i, j) = 0.5 * std::cos(2.0 * kPi * x) * std::sin(2.0 * kPi * y);
    }
  }
  ding::phase1::apply_velocity_bc(grid, bc, u, v);
  p.fill(0.0);

  Phase1Config cfg;
  cfg.dt = 1.0e-3;
  cfg.poisson_iterations = 5000;
  cfg.poisson_tolerance = 1.0e-12;
  cfg.poisson_relaxation = 1.7;
  cfg.velocity_bc = bc;
  const ding::phase1::ProjectionReport report = ding::phase1::apply_projection(grid, bc, cfg, u, v, p, phi);

  require(report.divergence_after < report.divergence_before * 1.0e-3,
          "projection should significantly reduce divergence");
}

} // namespace

int main() {
  try {
    test_operator_exactness();
    std::cout << "PASS test_operator_exactness\n";
    test_divergence_of_gradient();
    std::cout << "PASS test_divergence_of_gradient\n";
    test_projection_reduces_divergence();
    std::cout << "PASS test_projection_reduces_divergence\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}
