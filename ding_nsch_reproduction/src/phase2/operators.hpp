#pragma once

#include "config.hpp"

namespace ding::phase2 {

void apply_scalar_bc(const Grid2D &grid, const BoundarySet &bc, ScalarField &field);
void apply_u_bc(const Grid2D &grid, const BoundarySet &bc, UFaceField &field);
void apply_v_bc(const Grid2D &grid, const BoundarySet &bc, VFaceField &field);

double laplacian_center(const Grid2D &grid, const ScalarField &field, int i, int j);
double grad_center_x(const Grid2D &grid, const ScalarField &field, int i, int j);
double grad_center_y(const Grid2D &grid, const ScalarField &field, int i, int j);
double grad_face_x_centered(const Grid2D &grid, const ScalarField &field, int i_face, int j);
double grad_face_y_centered(const Grid2D &grid, const ScalarField &field, int i, int j_face);

double weno5_left(double v1, double v2, double v3, double v4, double v5);
double weno5_right(double v1, double v2, double v3, double v4, double v5);
double phase_weno_x_face_value(const ScalarField &c_state, const UFaceField &u_adv, int i, int j);
double phase_weno_y_face_value(const ScalarField &c_state, const VFaceField &v_adv, int i, int j);

void build_phase_advection_fluxes(const Grid2D &grid, const BoundarySet &bc, const ScalarField &c_state,
                                  const UFaceField &u_adv, const VFaceField &v_adv, UFaceField &adv_flux_x,
                                  VFaceField &adv_flux_y, ScalarField &adv_rhs);
void build_phase_diffusion_fluxes(const Grid2D &grid, const BoundarySet &bc, const ScalarField &scalar_field,
                                  const ScalarField &mobility, UFaceField &flux_x, VFaceField &flux_y,
                                  ScalarField &divergence);

} // namespace ding::phase2
