#include "io.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace ding::phase2 {

namespace fs = std::filesystem;

void write_phase2_outputs(const Phase2Config &cfg, const Grid2D &grid, const std::vector<StepRecord> &history,
                          const SummaryRecord &summary, const ScalarField &c, const ScalarField &mu,
                          const std::function<double(double, double)> &exact_phase) {
  const fs::path case_dir = fs::path(cfg.output_root) / "data" / cfg.name;
  fs::create_directories(case_dir);

  {
    std::ofstream out(case_dir / "summary.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase2 summary.csv");
    }
    out << "name,nx,ny,dt,steps,final_time,mass,mass_drift,free_energy,c_min,c_max,interface_error_l2,"
           "interface_thickness,interface_thickness_error,ch_iterate_residual,ch_equation_residual\n";
    out << std::setprecision(17) << summary.name << "," << summary.nx << "," << summary.ny << "," << summary.dt << ","
        << summary.steps << "," << summary.final_time << "," << summary.mass << "," << summary.mass_drift << ","
        << summary.free_energy << "," << summary.c_min << "," << summary.c_max << "," << summary.interface_error_l2
        << "," << summary.interface_thickness << "," << summary.interface_thickness_error << ","
        << summary.ch_iterate_residual << "," << summary.ch_equation_residual << "\n";
  }

  {
    std::ofstream out(case_dir / "history.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase2 history.csv");
    }
    out << "step,time,mass,mass_drift,free_energy,c_min,c_max,iterate_residual,equation_residual,interface_error_l2\n";
    out << std::setprecision(17);
    for (const StepRecord &record : history) {
      out << record.step << "," << record.time << "," << record.mass << "," << record.mass_drift << ","
          << record.free_energy << "," << record.c_min << "," << record.c_max << "," << record.iterate_residual
          << "," << record.equation_residual << "," << record.interface_error_l2 << "\n";
    }
  }

  if (!cfg.write_final_fields) {
    return;
  }

  {
    std::ofstream out(case_dir / "final_cell_fields.csv");
    if (!out) {
      throw std::runtime_error("cannot write phase2 final_cell_fields.csv");
    }
    out << "x,y,c,mu,exact_c,c_error\n";
    out << std::setprecision(17);
    for (int i = 0; i < grid.nx; ++i) {
      for (int j = 0; j < grid.ny; ++j) {
        const double x = (static_cast<double>(i) + 0.5) * grid.dx;
        const double y = (static_cast<double>(j) + 0.5) * grid.dy;
        const double exact_c = exact_phase(x, y);
        out << x << "," << y << "," << c(i, j) << "," << mu(i, j) << "," << exact_c << "," << (c(i, j) - exact_c)
            << "\n";
      }
    }
  }
}

} // namespace ding::phase2
