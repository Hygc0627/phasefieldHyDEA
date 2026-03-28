#include "io.hpp"

#include "operators.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ding::phase1 {

namespace fs = std::filesystem;

void write_phase1_outputs(const Phase1Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const UFaceField &u, const VFaceField &v,
                          const ScalarField &pressure,
                          const std::function<std::pair<double, double>(double, double)> &exact_velocity) {
  const fs::path case_dir = fs::path(cfg.output_root) / "data" / cfg.name;
  fs::create_directories(case_dir);

  {
    std::ofstream out(case_dir / "summary.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase1 summary.csv");
    }
    out << "name,benchmark,nx,ny,dt,steps,final_time,viscosity,velocity_l2_error,pressure_gradient_l2_error,"
           "divergence_l2,divergence_max,kinetic_energy,poisson_residual,poisson_iterations\n";
    out << summary.name << "," << summary.benchmark << "," << summary.nx << "," << summary.ny << ","
        << std::setprecision(17) << summary.dt << "," << summary.steps << "," << summary.final_time << ","
        << summary.viscosity << "," << summary.velocity_l2_error << "," << summary.pressure_gradient_l2_error << ","
        << summary.divergence_l2 << "," << summary.divergence_max << "," << summary.kinetic_energy << ","
        << summary.poisson_residual << "," << summary.poisson_iterations << "\n";
  }

  {
    std::ofstream out(case_dir / "divergence_history.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase1 divergence_history.csv");
    }
    out << "step,time,divergence_l2,divergence_max,kinetic_energy,poisson_residual,poisson_iterations\n";
    out << std::setprecision(17);
    for (const StepRecord &record : history) {
      out << record.step << "," << record.time << "," << record.divergence_l2 << "," << record.divergence_max << ","
          << record.kinetic_energy << "," << record.poisson_residual << "," << record.poisson_iterations << "\n";
    }
  }

  if (!cfg.write_final_fields) {
    return;
  }

  {
    std::ofstream out(case_dir / "final_cell_fields.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase1 final_cell_fields.csv");
    }
    out << "x,y,u,v,speed,vorticity,pressure,exact_u,exact_v,u_error,v_error\n";
    out << std::setprecision(17);
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        const double x = (static_cast<double>(i) + 0.5) * grid.dx;
        const double y = (static_cast<double>(j) + 0.5) * grid.dy;
        const double uc = cell_centered_u(u, i, j);
        const double vc = cell_centered_v(v, i, j);
        const auto [ue, ve] = exact_velocity(x, y);
        const double speed = std::sqrt(uc * uc + vc * vc);
        const double vort = cell_centered_vorticity(grid, u, v, i, j);
        out << x << "," << y << "," << uc << "," << vc << "," << speed << "," << vort << "," << pressure(i, j)
            << "," << ue << "," << ve << "," << (uc - ue) << "," << (vc - ve) << "\n";
      }
    }
  }
}

} // namespace ding::phase1
