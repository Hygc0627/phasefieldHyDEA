#include "io.hpp"

#include "phase1/operators.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ding::phase3 {

namespace fs = std::filesystem;

void write_phase3_outputs(const Phase3Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const ScalarField &c, const ScalarField &mu,
                          const ScalarField &pressure, const UFaceField &u, const VFaceField &v) {
  const fs::path case_dir = fs::path(cfg.output_root) / "data" / cfg.name;
  fs::create_directories(case_dir);

  {
    std::ofstream out(case_dir / "summary.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase3 summary.csv");
    }
    out << "name,nx,ny,dt,steps,final_time,cn,re,ca,mass,mass_drift,free_energy,c_min,c_max,max_speed,"
           "peak_max_speed,divergence_l2,divergence_max,pressure_jump,laplace_pressure_jump_estimate,"
           "ch_iterate_residual,ch_equation_residual,poisson_residual,poisson_iterations,"
           "coupling_residual,coupling_iterations\n";
    out << std::setprecision(17) << summary.name << "," << summary.nx << "," << summary.ny << "," << summary.dt
        << "," << summary.steps << "," << summary.final_time << "," << summary.cn << "," << summary.re << ","
        << summary.ca << "," << summary.mass << "," << summary.mass_drift << "," << summary.free_energy << ","
        << summary.c_min << "," << summary.c_max << "," << summary.max_speed << "," << summary.peak_max_speed << ","
        << summary.divergence_l2 << "," << summary.divergence_max << "," << summary.pressure_jump << ","
        << summary.laplace_pressure_jump_estimate << "," << summary.ch_iterate_residual << ","
        << summary.ch_equation_residual << "," << summary.poisson_residual << "," << summary.poisson_iterations
        << "," << summary.coupling_residual << "," << summary.coupling_iterations
        << "\n";
  }

  {
    std::ofstream out(case_dir / "history.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase3 history.csv");
    }
    out << "step,time,mass,mass_drift,free_energy,c_min,c_max,max_speed,kinetic_energy,divergence_l2,divergence_max,"
           "pressure_jump,ch_iterate_residual,ch_equation_residual,poisson_residual,poisson_iterations,"
           "coupling_residual,coupling_iterations\n";
    out << std::setprecision(17);
    for (const StepRecord &record : history) {
      out << record.step << "," << record.time << "," << record.mass << "," << record.mass_drift << ","
          << record.free_energy << "," << record.c_min << "," << record.c_max << "," << record.max_speed << ","
          << record.kinetic_energy << "," << record.divergence_l2 << "," << record.divergence_max << ","
          << record.pressure_jump << "," << record.ch_iterate_residual << "," << record.ch_equation_residual << ","
          << record.poisson_residual << "," << record.poisson_iterations << "," << record.coupling_residual << ","
          << record.coupling_iterations << "\n";
    }
  }

  {
    std::ofstream out(case_dir / "pressure_profile.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase3 pressure_profile.csv");
    }
    out << "x,radius,pressure,c,speed\n";
    out << std::setprecision(17);
    const int j_center = std::clamp(static_cast<int>(cfg.interface_center_y / grid.dy - 0.5), 0, grid.ny - 1);
    for (int i = 0; i < grid.nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * grid.dx;
      const double radius = std::abs(x - cfg.interface_center_x);
      const double uc = ding::phase1::cell_centered_u(u, i, j_center);
      const double vc = ding::phase1::cell_centered_v(v, i, j_center);
      out << x << "," << radius << "," << pressure(i, j_center) << "," << c(i, j_center) << ","
          << std::sqrt(uc * uc + vc * vc) << "\n";
    }
  }

  if (!cfg.write_final_fields) {
    return;
  }

  {
    std::ofstream out(case_dir / "final_cell_fields.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase3 final_cell_fields.csv");
    }
    out << "x,y,c,mu,pressure,u,v,speed\n";
    out << std::setprecision(17);
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        const double x = (static_cast<double>(i) + 0.5) * grid.dx;
        const double y = (static_cast<double>(j) + 0.5) * grid.dy;
        const double uc = ding::phase1::cell_centered_u(u, i, j);
        const double vc = ding::phase1::cell_centered_v(v, i, j);
        out << x << "," << y << "," << c(i, j) << "," << mu(i, j) << "," << pressure(i, j) << "," << uc << ","
            << vc << "," << std::sqrt(uc * uc + vc * vc) << "\n";
      }
    }
  }
}

} // namespace ding::phase3
