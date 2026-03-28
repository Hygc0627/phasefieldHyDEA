#include "operators.hpp"

#include <algorithm>
#include <cmath>

namespace ding::phase2 {

namespace {

double square(double x) { return x * x; }

} // namespace

void apply_scalar_bc(const Grid2D &grid, const BoundarySet &bc, ScalarField &field) {
  for (int g = 1; g <= field.ghost(); ++g) {
    for (int j = 0; j < grid.ny; ++j) {
      field(-g, j) = bc.periodic_x() ? field(grid.nx - g, j) : field(0, j);
      field(grid.nx - 1 + g, j) = bc.periodic_x() ? field(g - 1, j) : field(grid.nx - 1, j);
    }
    for (int i = -field.ghost(); i < grid.nx + field.ghost(); ++i) {
      field(i, -g) = bc.periodic_y() ? field(i, grid.ny - g) : field(i, 0);
      field(i, grid.ny - 1 + g) = bc.periodic_y() ? field(i, g - 1) : field(i, grid.ny - 1);
    }
  }
}

void apply_u_bc(const Grid2D &grid, const BoundarySet &bc, UFaceField &field) {
  if (bc.periodic_x()) {
    for (int j = 0; j < grid.ny; ++j) {
      field(grid.nx, j) = field(0, j);
    }
  }
  for (int g = 1; g <= field.ghost(); ++g) {
    for (int j = 0; j < grid.ny; ++j) {
      field(-g, j) = bc.periodic_x() ? field(grid.nx - g - 1, j) : 0.0;
      field(grid.nx - 1 + g, j) = bc.periodic_x() ? field(g, j) : 0.0;
    }
    for (int i = -field.ghost(); i < grid.nx + 1 + field.ghost(); ++i) {
      field(i, -g) = bc.periodic_y() ? field(i, grid.ny - g) : -field(i, g - 1);
      field(i, grid.ny - 1 + g) = bc.periodic_y() ? field(i, g - 1) : -field(i, grid.ny - g);
    }
  }
  if (!bc.periodic_y()) {
    for (int i = 0; i <= grid.nx; ++i) {
      field(i, 0) = 0.0;
      field(i, grid.ny - 1) = 0.0;
    }
  }
}

void apply_v_bc(const Grid2D &grid, const BoundarySet &bc, VFaceField &field) {
  if (bc.periodic_y()) {
    for (int i = 0; i < grid.nx; ++i) {
      field(i, grid.ny) = field(i, 0);
    }
  }
  for (int g = 1; g <= field.ghost(); ++g) {
    for (int j = 0; j < grid.ny + 1; ++j) {
      field(-g, j) = bc.periodic_x() ? field(grid.nx - g, j) : -field(g - 1, j);
      field(grid.nx - 1 + g, j) = bc.periodic_x() ? field(g - 1, j) : -field(grid.nx - g, j);
    }
    for (int i = -field.ghost(); i < grid.nx + field.ghost(); ++i) {
      field(i, -g) = bc.periodic_y() ? field(i, grid.ny - g - 1) : 0.0;
      field(i, grid.ny - 1 + g) = bc.periodic_y() ? field(i, g) : 0.0;
    }
  }
  if (!bc.periodic_x()) {
    for (int j = 0; j <= grid.ny; ++j) {
      field(0, j) = 0.0;
      field(grid.nx - 1, j) = 0.0;
    }
  }
}

double laplacian_center(const Grid2D &grid, const ScalarField &field, int i, int j) {
  return (field(i + 1, j) - 2.0 * field(i, j) + field(i - 1, j)) / (grid.dx * grid.dx) +
         (field(i, j + 1) - 2.0 * field(i, j) + field(i, j - 1)) / (grid.dy * grid.dy);
}

double grad_center_x(const Grid2D &grid, const ScalarField &field, int i, int j) {
  return (field(i + 1, j) - field(i - 1, j)) / (2.0 * grid.dx);
}

double grad_center_y(const Grid2D &grid, const ScalarField &field, int i, int j) {
  return (field(i, j + 1) - field(i, j - 1)) / (2.0 * grid.dy);
}

double grad_face_x_centered(const Grid2D &grid, const ScalarField &field, int i_face, int j) {
  return (field(i_face, j) - field(i_face - 1, j)) / grid.dx;
}

double grad_face_y_centered(const Grid2D &grid, const ScalarField &field, int i, int j_face) {
  return (field(i, j_face) - field(i, j_face - 1)) / grid.dy;
}

double weno5_left(double v1, double v2, double v3, double v4, double v5) {
  const double eps = 1.0e-6;
  const double q0 = (2.0 * v1 - 7.0 * v2 + 11.0 * v3) / 6.0;
  const double q1 = (-v2 + 5.0 * v3 + 2.0 * v4) / 6.0;
  const double q2 = (2.0 * v3 + 5.0 * v4 - v5) / 6.0;
  const double b0 = 13.0 / 12.0 * square(v1 - 2.0 * v2 + v3) + 0.25 * square(v1 - 4.0 * v2 + 3.0 * v3);
  const double b1 = 13.0 / 12.0 * square(v2 - 2.0 * v3 + v4) + 0.25 * square(v2 - v4);
  const double b2 = 13.0 / 12.0 * square(v3 - 2.0 * v4 + v5) + 0.25 * square(3.0 * v3 - 4.0 * v4 + v5);
  const double a0 = 0.1 / square(eps + b0);
  const double a1 = 0.6 / square(eps + b1);
  const double a2 = 0.3 / square(eps + b2);
  const double sum = a0 + a1 + a2;
  return (a0 * q0 + a1 * q1 + a2 * q2) / sum;
}

double weno5_right(double v1, double v2, double v3, double v4, double v5) { return weno5_left(v5, v4, v3, v2, v1); }

double phase_weno_x_face_value(const ScalarField &c_state, const UFaceField &u_adv, int i, int j) {
  return (u_adv(i, j) >= 0.0)
             ? weno5_left(c_state(i - 3, j), c_state(i - 2, j), c_state(i - 1, j), c_state(i, j), c_state(i + 1, j))
             : weno5_right(c_state(i - 2, j), c_state(i - 1, j), c_state(i, j), c_state(i + 1, j), c_state(i + 2, j));
}

double phase_weno_y_face_value(const ScalarField &c_state, const VFaceField &v_adv, int i, int j) {
  return (v_adv(i, j) >= 0.0)
             ? weno5_left(c_state(i, j - 3), c_state(i, j - 2), c_state(i, j - 1), c_state(i, j), c_state(i, j + 1))
             : weno5_right(c_state(i, j - 2), c_state(i, j - 1), c_state(i, j), c_state(i, j + 1), c_state(i, j + 2));
}

void build_phase_advection_fluxes(const Grid2D &grid, const BoundarySet &bc, const ScalarField &c_state,
                                  const UFaceField &u_adv, const VFaceField &v_adv, UFaceField &adv_flux_x,
                                  VFaceField &adv_flux_y, ScalarField &adv_rhs) {
  ScalarField c_ext = c_state;
  apply_scalar_bc(grid, bc, c_ext);

  for (int i = 0; i < grid.nx + 1; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      adv_flux_x(i, j) = u_adv(i, j) * phase_weno_x_face_value(c_ext, u_adv, i, j);
    }
  }
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny + 1; ++j) {
      adv_flux_y(i, j) = v_adv(i, j) * phase_weno_y_face_value(c_ext, v_adv, i, j);
    }
  }
  apply_u_bc(grid, bc, adv_flux_x);
  apply_v_bc(grid, bc, adv_flux_y);

  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      adv_rhs(i, j) = -(adv_flux_x(i + 1, j) - adv_flux_x(i, j)) / grid.dx -
                      (adv_flux_y(i, j + 1) - adv_flux_y(i, j)) / grid.dy;
    }
  }
  apply_scalar_bc(grid, bc, adv_rhs);
}

void build_phase_diffusion_fluxes(const Grid2D &grid, const BoundarySet &bc, const ScalarField &scalar_field,
                                  const ScalarField &mobility, UFaceField &flux_x, VFaceField &flux_y,
                                  ScalarField &divergence) {
  for (int i = 0; i < grid.nx + 1; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      double m_face = 0.0;
      if (i <= 0) {
        m_face = bc.periodic_x() ? 0.5 * (mobility(grid.nx - 1, j) + mobility(0, j)) : mobility(0, j);
      } else if (i >= grid.nx) {
        m_face = bc.periodic_x() ? 0.5 * (mobility(grid.nx - 1, j) + mobility(0, j)) : mobility(grid.nx - 1, j);
      } else {
        m_face = 0.5 * (mobility(i - 1, j) + mobility(i, j));
      }
      flux_x(i, j) = m_face * grad_face_x_centered(grid, scalar_field, i, j);
    }
  }
  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny + 1; ++j) {
      double m_face = 0.0;
      if (j <= 0) {
        m_face = bc.periodic_y() ? 0.5 * (mobility(i, grid.ny - 1) + mobility(i, 0)) : mobility(i, 0);
      } else if (j >= grid.ny) {
        m_face = bc.periodic_y() ? 0.5 * (mobility(i, grid.ny - 1) + mobility(i, 0)) : mobility(i, grid.ny - 1);
      } else {
        m_face = 0.5 * (mobility(i, j - 1) + mobility(i, j));
      }
      flux_y(i, j) = m_face * grad_face_y_centered(grid, scalar_field, i, j);
    }
  }
  apply_u_bc(grid, bc, flux_x);
  apply_v_bc(grid, bc, flux_y);

  for (int i = 0; i < grid.nx; ++i) {
    for (int j = 0; j < grid.ny; ++j) {
      divergence(i, j) = (flux_x(i + 1, j) - flux_x(i, j)) / grid.dx +
                         (flux_y(i, j + 1) - flux_y(i, j)) / grid.dy;
    }
  }
  apply_scalar_bc(grid, bc, divergence);
}

} // namespace ding::phase2
