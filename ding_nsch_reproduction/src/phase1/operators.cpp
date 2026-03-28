#include "operators.hpp"

#include <algorithm>
#include <cmath>

namespace ding::phase1 {

namespace {

double tangential_sign(BoundaryCondition bc) {
  return bc == BoundaryCondition::no_slip ? -1.0 : 1.0;
}

} // namespace

void apply_scalar_bc(const Grid2D &grid, const BoundarySet &bc, ScalarField &field) {
  for (int j = 0; j < grid.ny; ++j) {
    field(-1, j) = bc.periodic_x() ? field(grid.nx - 1, j) : field(0, j);
    field(grid.nx, j) = bc.periodic_x() ? field(0, j) : field(grid.nx - 1, j);
  }
  for (int i = -1; i <= grid.nx; ++i) {
    field(i, -1) = bc.periodic_y() ? field(i, grid.ny - 1) : field(i, 0);
    field(i, grid.ny) = bc.periodic_y() ? field(i, 0) : field(i, grid.ny - 1);
  }
}

void apply_velocity_bc(const Grid2D &grid, const BoundarySet &bc, UFaceField &u, VFaceField &v) {
  if (bc.periodic_x()) {
    for (int j = 0; j < grid.ny; ++j) {
      u(grid.nx, j) = u(0, j);
      u(-1, j) = u(grid.nx - 1, j);
      u(grid.nx + 1, j) = u(1, j);
    }
    for (int j = 0; j <= grid.ny; ++j) {
      v(-1, j) = v(grid.nx - 1, j);
      v(grid.nx, j) = v(0, j);
    }
  } else {
    for (int j = 0; j < grid.ny; ++j) {
      u(0, j) = 0.0;
      u(grid.nx, j) = 0.0;
      u(-1, j) = -u(1, j);
      u(grid.nx + 1, j) = -u(grid.nx - 1, j);
    }
    const double sign = tangential_sign(bc.x);
    for (int j = 0; j <= grid.ny; ++j) {
      v(-1, j) = sign * v(0, j);
      v(grid.nx, j) = sign * v(grid.nx - 1, j);
    }
  }

  if (bc.periodic_y()) {
    for (int i = 0; i <= grid.nx; ++i) {
      u(i, -1) = u(i, grid.ny - 1);
      u(i, grid.ny) = u(i, 0);
    }
    for (int i = 0; i < grid.nx; ++i) {
      v(i, grid.ny) = v(i, 0);
      v(i, -1) = v(i, grid.ny - 1);
      v(i, grid.ny + 1) = v(i, 1);
    }
  } else {
    const double sign = tangential_sign(bc.y);
    for (int i = 0; i <= grid.nx; ++i) {
      u(i, -1) = sign * u(i, 0);
      u(i, grid.ny) = sign * u(i, grid.ny - 1);
    }
    for (int i = 0; i < grid.nx; ++i) {
      v(i, 0) = 0.0;
      v(i, grid.ny) = 0.0;
      v(i, -1) = -v(i, 1);
      v(i, grid.ny + 1) = -v(i, grid.ny - 1);
    }
  }
}

double divergence_cell(const Grid2D &grid, const UFaceField &u, const VFaceField &v, int i, int j) {
  return (u(i + 1, j) - u(i, j)) / grid.dx + (v(i, j + 1) - v(i, j)) / grid.dy;
}

double cell_centered_u(const UFaceField &u, int i, int j) { return 0.5 * (u(i, j) + u(i + 1, j)); }

double cell_centered_v(const VFaceField &v, int i, int j) { return 0.5 * (v(i, j) + v(i, j + 1)); }

double cell_centered_vorticity(const Grid2D &grid, const UFaceField &u, const VFaceField &v, int i, int j) {
  return (v(i, j) - v(i - 1, j)) / grid.dx - (u(i, j) - u(i, j - 1)) / grid.dy;
}

double scalar_laplacian(const Grid2D &grid, const ScalarField &field, int i, int j) {
  return (field(i + 1, j) - 2.0 * field(i, j) + field(i - 1, j)) / (grid.dx * grid.dx) +
         (field(i, j + 1) - 2.0 * field(i, j) + field(i, j - 1)) / (grid.dy * grid.dy);
}

double pressure_gradient_u(const Grid2D &grid, const BoundarySet &bc, const ScalarField &pressure, int i, int j) {
  if (bc.periodic_x()) {
    if (i == 0) {
      return (pressure(0, j) - pressure(grid.nx - 1, j)) / grid.dx;
    }
    if (i == grid.nx) {
      return (pressure(0, j) - pressure(grid.nx - 1, j)) / grid.dx;
    }
  }
  return (pressure(i, j) - pressure(i - 1, j)) / grid.dx;
}

double pressure_gradient_v(const Grid2D &grid, const BoundarySet &bc, const ScalarField &pressure, int i, int j) {
  if (bc.periodic_y()) {
    if (j == 0) {
      return (pressure(i, 0) - pressure(i, grid.ny - 1)) / grid.dy;
    }
    if (j == grid.ny) {
      return (pressure(i, 0) - pressure(i, grid.ny - 1)) / grid.dy;
    }
  }
  return (pressure(i, j) - pressure(i, j - 1)) / grid.dy;
}

double u_laplacian(const Grid2D &grid, const UFaceField &u, int i, int j) {
  return (u(i + 1, j) - 2.0 * u(i, j) + u(i - 1, j)) / (grid.dx * grid.dx) +
         (u(i, j + 1) - 2.0 * u(i, j) + u(i, j - 1)) / (grid.dy * grid.dy);
}

double v_laplacian(const Grid2D &grid, const VFaceField &v, int i, int j) {
  return (v(i + 1, j) - 2.0 * v(i, j) + v(i - 1, j)) / (grid.dx * grid.dx) +
         (v(i, j + 1) - 2.0 * v(i, j) + v(i, j - 1)) / (grid.dy * grid.dy);
}

double divergence_l2(const Grid2D &grid, const UFaceField &u, const VFaceField &v) {
  double sum = 0.0;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      const double div = divergence_cell(grid, u, v, i, j);
      sum += div * div;
    }
  }
  return std::sqrt(sum / static_cast<double>(grid.nx * grid.ny));
}

double divergence_max_abs(const Grid2D &grid, const UFaceField &u, const VFaceField &v) {
  double value = 0.0;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      value = std::max(value, std::abs(divergence_cell(grid, u, v, i, j)));
    }
  }
  return value;
}

void compute_convection(const Grid2D &grid, const BoundarySet &bc, UFaceField &u, VFaceField &v, UFaceField &conv_u,
                        VFaceField &conv_v) {
  apply_velocity_bc(grid, bc, u, v);
  conv_u.fill(0.0);
  conv_v.fill(0.0);

  const int u_i_begin = bc.periodic_x() ? 0 : 1;
  const int u_i_end = grid.nx;
  for (int i = u_i_begin; i < u_i_end; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      const double u_e = 0.5 * (u(i, j) + u(i + 1, j));
      const double u_w = 0.5 * (u(i, j) + u(i - 1, j));
      const double u_n = 0.5 * (u(i, j) + u(i, j + 1));
      const double u_s = 0.5 * (u(i, j) + u(i, j - 1));
      const double v_n = 0.5 * (v(i - 1, j + 1) + v(i, j + 1));
      const double v_s = 0.5 * (v(i - 1, j) + v(i, j));
      conv_u(i, j) = (u_e * u_e - u_w * u_w) / grid.dx + (u_n * v_n - u_s * v_s) / grid.dy;
    }
  }

  const int v_j_begin = bc.periodic_y() ? 0 : 1;
  const int v_j_end = grid.ny;
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = v_j_begin; j < v_j_end; ++j) {
      const double u_e = 0.5 * (u(i + 1, j - 1) + u(i + 1, j));
      const double u_w = 0.5 * (u(i, j - 1) + u(i, j));
      const double v_e = 0.5 * (v(i, j) + v(i + 1, j));
      const double v_w = 0.5 * (v(i, j) + v(i - 1, j));
      const double v_n = 0.5 * (v(i, j) + v(i, j + 1));
      const double v_s = 0.5 * (v(i, j) + v(i, j - 1));
      conv_v(i, j) = (u_e * v_e - u_w * v_w) / grid.dx + (v_n * v_n - v_s * v_s) / grid.dy;
    }
  }

  apply_velocity_bc(grid, bc, conv_u, conv_v);
}

} // namespace ding::phase1
