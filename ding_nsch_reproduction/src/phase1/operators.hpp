#pragma once

#include "field.hpp"

namespace ding::phase1 {

void apply_scalar_bc(const Grid2D &grid, const BoundarySet &bc, ScalarField &field);
void apply_velocity_bc(const Grid2D &grid, const BoundarySet &bc, UFaceField &u, VFaceField &v);

double divergence_cell(const Grid2D &grid, const UFaceField &u, const VFaceField &v, int i, int j);
double cell_centered_u(const UFaceField &u, int i, int j);
double cell_centered_v(const VFaceField &v, int i, int j);
double cell_centered_vorticity(const Grid2D &grid, const UFaceField &u, const VFaceField &v, int i, int j);
double scalar_laplacian(const Grid2D &grid, const ScalarField &field, int i, int j);
double pressure_gradient_u(const Grid2D &grid, const BoundarySet &bc, const ScalarField &pressure, int i, int j);
double pressure_gradient_v(const Grid2D &grid, const BoundarySet &bc, const ScalarField &pressure, int i, int j);
double u_laplacian(const Grid2D &grid, const UFaceField &u, int i, int j);
double v_laplacian(const Grid2D &grid, const VFaceField &v, int i, int j);
double divergence_l2(const Grid2D &grid, const UFaceField &u, const VFaceField &v);
double divergence_max_abs(const Grid2D &grid, const UFaceField &u, const VFaceField &v);

void compute_convection(const Grid2D &grid, const BoundarySet &bc, UFaceField &u, VFaceField &v, UFaceField &conv_u,
                        VFaceField &conv_v);

} // namespace ding::phase1
