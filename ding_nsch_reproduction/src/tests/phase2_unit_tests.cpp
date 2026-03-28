#include "phase2/config.hpp"
#include "phase2/operators.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using ding::phase2::BoundaryCondition;
using ding::phase2::BoundarySet;
using ding::phase2::Grid2D;
using ding::phase2::ScalarField;
using ding::phase2::UFaceField;
using ding::phase2::VFaceField;

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_scalar_bc_zero_flux() {
  const Grid2D grid(8, 8, 1.0, 1.0);
  const BoundarySet bc{BoundaryCondition::periodic, BoundaryCondition::no_slip};
  ScalarField field(grid, 3, 0.0);
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      field(i, j) = static_cast<double>(j);
    }
  }
  ding::phase2::apply_scalar_bc(grid, bc, field);
  require(std::abs(field(3, -1) - field(3, 0)) < 1.0e-14, "wall scalar ghost should copy boundary value");
  require(std::abs(field(3, grid.ny) - field(3, grid.ny - 1)) < 1.0e-14,
          "top scalar ghost should copy boundary value");
}

void test_weno_constant_state() {
  const Grid2D grid(8, 8, 1.0, 1.0);
  ScalarField c(grid, 3, 0.25);
  UFaceField u(grid, 1, 1.0);
  VFaceField v(grid, 1, -1.0);
  require(std::abs(ding::phase2::phase_weno_x_face_value(c, u, 3, 3) - 0.25) < 1.0e-14,
          "WENO x reconstruction should preserve constants");
  require(std::abs(ding::phase2::phase_weno_y_face_value(c, v, 3, 3) - 0.25) < 1.0e-14,
          "WENO y reconstruction should preserve constants");
}

void test_uniform_advection_zero_rhs_on_constant() {
  const Grid2D grid(16, 16, 1.0, 1.0);
  const BoundarySet bc{BoundaryCondition::periodic, BoundaryCondition::periodic};
  ScalarField c(grid, 3, 0.4);
  UFaceField u(grid, 1, 0.2);
  VFaceField v(grid, 1, 0.1);
  UFaceField flux_x(grid, 1, 0.0);
  VFaceField flux_y(grid, 1, 0.0);
  ScalarField rhs(grid, 3, 0.0);
  ding::phase2::apply_u_bc(grid, bc, u);
  ding::phase2::apply_v_bc(grid, bc, v);
  ding::phase2::build_phase_advection_fluxes(grid, bc, c, u, v, flux_x, flux_y, rhs);
  double max_rhs = 0.0;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      max_rhs = std::max(max_rhs, std::abs(rhs(i, j)));
    }
  }
  require(max_rhs < 1.0e-14, "constant phase should have zero advection rhs");
}

} // namespace

int main() {
  try {
    test_scalar_bc_zero_flux();
    std::cout << "PASS test_scalar_bc_zero_flux\n";
    test_weno_constant_state();
    std::cout << "PASS test_weno_constant_state\n";
    test_uniform_advection_zero_rhs_on_constant();
    std::cout << "PASS test_uniform_advection_zero_rhs_on_constant\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}
