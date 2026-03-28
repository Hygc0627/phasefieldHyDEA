#include "solver.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ding {

namespace {

std::string trim(const std::string &s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

bool parse_bool(const std::string &value) {
  std::string lower = value;
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return lower == "1" || lower == "true" || lower == "yes" || lower == "on";
}

double square(double x) { return x * x; }

struct SparseMatrixCSR {
  int n = 0;
  std::vector<int> row_ptr;
  std::vector<int> col_idx;
  std::vector<int> diag_pos;
  std::vector<double> values;
};

struct LowerTransposeEntry {
  int row = 0;
  double value = 0.0;
};

} // namespace

Field2D::Field2D(int nx_, int ny_, int ghost_, double value)
    : nx(nx_), ny(ny_), ghost(ghost_),
      data(static_cast<std::size_t>(nx_ + 2 * ghost_) * static_cast<std::size_t>(ny_ + 2 * ghost_), value) {}

double &Field2D::operator()(int i, int j) {
  const int ii = i + ghost;
  const int jj = j + ghost;
  return data[static_cast<std::size_t>(ii) * static_cast<std::size_t>(ny + 2 * ghost) + static_cast<std::size_t>(jj)];
}

double Field2D::operator()(int i, int j) const {
  const int ii = i + ghost;
  const int jj = j + ghost;
  return data[static_cast<std::size_t>(ii) * static_cast<std::size_t>(ny + 2 * ghost) + static_cast<std::size_t>(jj)];
}

void Field2D::fill(double value) {
  std::fill(data.begin(), data.end(), value);
}

Config load_config(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open config: " + path);
  }

  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(in, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos) {
      line = line.substr(0, hash);
    }
    line = trim(line);
    if (line.empty()) {
      continue;
    }
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    kv[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
  }

  Config cfg;
  auto set_int = [&](const char *key, int &value) {
    if (kv.count(key) != 0) {
      value = std::stoi(kv[key]);
    }
  };
  auto set_double = [&](const char *key, double &value) {
    if (kv.count(key) != 0) {
      value = std::stod(kv[key]);
    }
  };
  auto set_bool = [&](const char *key, bool &value) {
    if (kv.count(key) != 0) {
      value = parse_bool(kv[key]);
    }
  };
  auto set_string = [&](const char *key, std::string &value) {
    if (kv.count(key) != 0) {
      value = kv[key];
    }
  };

  set_string("name", cfg.name);
  set_string("mode", cfg.mode);
  set_string("momentum_advection_scheme", cfg.momentum_advection_scheme);
  set_string("pressure_scheme", cfg.pressure_scheme);
  set_string("output_dir", cfg.output_dir);
  set_string("petsc_python_executable", cfg.petsc_python_executable);
  set_string("petsc_solver_script", cfg.petsc_solver_script);
  set_string("petsc_solver_config", cfg.petsc_solver_config);
  set_string("hydea_solver_script", cfg.hydea_solver_script);
  set_string("hydea_solver_config", cfg.hydea_solver_config);
  set_string("hydea_model_path", cfg.hydea_model_path);
  set_int("petsc_pressure_log_every", cfg.petsc_pressure_log_every);
  set_int("nx", cfg.nx);
  set_int("ny", cfg.ny);
  set_int("ghost", cfg.ghost);
  set_int("steps", cfg.steps);
  set_int("output_every", cfg.output_every);
  set_int("write_every", cfg.write_every);
  set_int("coupling_iterations", cfg.coupling_iterations);
  set_int("ch_inner_iterations", cfg.ch_inner_iterations);
  set_int("momentum_iterations", cfg.momentum_iterations);
  set_int("poisson_iterations", cfg.poisson_iterations);
  set_double("dt", cfg.dt);
  set_double("lx", cfg.lx);
  set_double("ly", cfg.ly);
  set_double("re", cfg.re);
  set_double("ca", cfg.ca);
  set_double("pe", cfg.pe);
  set_double("cn", cfg.cn);
  set_double("density_ratio", cfg.density_ratio);
  set_double("viscosity_ratio", cfg.viscosity_ratio);
  set_double("stabilization_a1", cfg.stabilization_a1);
  set_double("stabilization_a2", cfg.stabilization_a2);
  set_double("coupling_tolerance", cfg.coupling_tolerance);
  set_double("ch_tolerance", cfg.ch_tolerance);
  set_double("pressure_tolerance", cfg.pressure_tolerance);
  set_double("momentum_tolerance", cfg.momentum_tolerance);
  set_double("body_force_x", cfg.body_force_x);
  set_double("body_force_y", cfg.body_force_y);
  set_double("interface_center_x", cfg.interface_center_x);
  set_double("interface_center_y", cfg.interface_center_y);
  set_double("interface_radius", cfg.interface_radius);
  set_double("interface_amplitude", cfg.interface_amplitude);
  set_double("interface_wavenumber", cfg.interface_wavenumber);
  set_double("advect_u", cfg.advect_u);
  set_double("advect_v", cfg.advect_v);
  set_double("check_mass_drift_max", cfg.check_mass_drift_max);
  set_double("check_divergence_max", cfg.check_divergence_max);
  set_double("check_mu_max", cfg.check_mu_max);
  set_double("check_velocity_max", cfg.check_velocity_max);
  set_bool("periodic_x", cfg.periodic_x);
  set_bool("periodic_y", cfg.periodic_y);
  set_bool("verbose", cfg.verbose);
  set_bool("write_vtk", cfg.write_vtk);
  set_bool("use_phase_clamp_debug_only", cfg.use_phase_clamp_debug_only);
  return cfg;
}

Solver::Solver(Config cfg)
    : cfg_(std::move(cfg)),
      dx_(cfg_.lx / static_cast<double>(cfg_.nx)),
      dy_(cfg_.ly / static_cast<double>(cfg_.ny)),
      c_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      c_previous_step_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      c_two_steps_back_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      mu_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      rho_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      eta_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      rho_previous_step_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      eta_previous_step_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      rho_mid_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      eta_mid_(cfg_.nx, cfg_.ny, cfg_.ghost, 1.0),
      pressure_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      pressure_previous_step_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      pressure_correction_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      u_(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0),
      v_(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0),
      u_previous_step_(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0),
      v_previous_step_(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0),
      u_star_(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0),
      v_star_(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0),
      surface_fx_cell_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      surface_fy_cell_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      surface_fx_u_(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0),
      surface_fy_v_(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0),
      phase_advection_rhs_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      phase_advection_rhs_prev_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      phase_explicit_operator_prev_(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0),
      momentum_u_rhs_prev_(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0),
      momentum_v_rhs_prev_(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0) {}

void Solver::initialize() {
  initialize_phase();
  initialize_velocity();
  apply_scalar_bc(c_);
  c_previous_step_ = c_;
  c_two_steps_back_ = c_;
  u_previous_step_ = u_;
  v_previous_step_ = v_;
  update_materials();
  rho_previous_step_ = rho_;
  eta_previous_step_ = eta_;
  rho_mid_ = rho_;
  eta_mid_ = eta_;
  update_chemical_potential(c_, mu_);
  initial_mass_ = compute_mass(c_);
  pressure_.fill(0.0);
  apply_scalar_bc(pressure_);
  pressure_previous_step_ = pressure_;
  phase_explicit_operator_prev_.fill(0.0);
}

void Solver::initialize_phase() {
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const double x = (static_cast<double>(i) + 0.5) * dx_;
      const double y = (static_cast<double>(j) + 0.5) * dy_;
      double value = 1.0;

      if (cfg_.mode == "coupled" || cfg_.mode == "equilibrium" || cfg_.mode == "ch_only") {
        if (cfg_.interface_radius > 0.0) {
          const double rx = x - cfg_.interface_center_x;
          const double ry = y - cfg_.interface_center_y;
          const double r = std::sqrt(rx * rx + ry * ry);
          // For W(c)=0.25*c^2*(1-c)^2, the equilibrium tanh profile uses 2*sqrt(2)*Cn.
          value = 0.5 - 0.5 * std::tanh((r - cfg_.interface_radius) / (2.0 * std::sqrt(2.0) * cfg_.cn));
        } else {
          const double y0 = cfg_.interface_center_y +
                            cfg_.interface_amplitude *
                                std::cos(2.0 * M_PI * cfg_.interface_wavenumber * x / std::max(cfg_.lx, 1.0e-12));
          value = 0.5 - 0.5 * std::tanh((y - y0) / (2.0 * std::sqrt(2.0) * cfg_.cn));
        }
      }

      c_(i, j) = value;
    }
  }
}

void Solver::initialize_velocity() {
  for (int i = 0; i < u_.nx; ++i) {
    for (int j = 0; j < u_.ny; ++j) {
      u_(i, j) = cfg_.advect_u;
    }
  }
  for (int i = 0; i < v_.nx; ++i) {
    for (int j = 0; j < v_.ny; ++j) {
      v_(i, j) = cfg_.advect_v;
    }
  }
  apply_u_bc(u_);
  apply_v_bc(v_);
}

void Solver::apply_scalar_bc(Field2D &field) const {
  for (int g = 1; g <= field.ghost; ++g) {
    for (int j = 0; j < field.ny; ++j) {
      field(-g, j) = cfg_.periodic_x ? field(field.nx - g, j) : field(0, j);
      field(field.nx - 1 + g, j) = cfg_.periodic_x ? field(g - 1, j) : field(field.nx - 1, j);
    }
    for (int i = -field.ghost; i < field.nx + field.ghost; ++i) {
      field(i, -g) = cfg_.periodic_y ? field(i, field.ny - g) : field(i, 0);
      field(i, field.ny - 1 + g) = cfg_.periodic_y ? field(i, g - 1) : field(i, field.ny - 1);
    }
  }
}

void Solver::apply_u_bc(Field2D &field) const {
  if (cfg_.periodic_x) {
    for (int j = 0; j < field.ny; ++j) {
      field(field.nx - 1, j) = field(0, j);
    }
  }
  for (int g = 1; g <= field.ghost; ++g) {
    for (int j = 0; j < field.ny; ++j) {
      field(-g, j) = cfg_.periodic_x ? field(field.nx - g - 1, j) : 0.0;
      field(field.nx - 1 + g, j) = cfg_.periodic_x ? field(g, j) : 0.0;
    }
    for (int i = -field.ghost; i < field.nx + field.ghost; ++i) {
      field(i, -g) = cfg_.periodic_y ? field(i, field.ny - g) : -field(i, g - 1);
      field(i, field.ny - 1 + g) = cfg_.periodic_y ? field(i, g - 1) : -field(i, field.ny - g);
    }
  }
  if (!cfg_.periodic_y) {
    for (int i = 0; i < field.nx; ++i) {
      field(i, 0) = 0.0;
      field(i, field.ny - 1) = 0.0;
    }
  }
}

void Solver::apply_v_bc(Field2D &field) const {
  if (cfg_.periodic_y) {
    for (int i = 0; i < field.nx; ++i) {
      field(i, field.ny - 1) = field(i, 0);
    }
  }
  for (int g = 1; g <= field.ghost; ++g) {
    for (int j = 0; j < field.ny; ++j) {
      field(-g, j) = cfg_.periodic_x ? field(field.nx - g, j) : -field(g - 1, j);
      field(field.nx - 1 + g, j) = cfg_.periodic_x ? field(g - 1, j) : -field(field.nx - g, j);
    }
    for (int i = -field.ghost; i < field.nx + field.ghost; ++i) {
      field(i, -g) = cfg_.periodic_y ? field(i, field.ny - g - 1) : 0.0;
      field(i, field.ny - 1 + g) = cfg_.periodic_y ? field(i, g) : 0.0;
    }
  }
  if (!cfg_.periodic_x) {
    for (int j = 0; j < field.ny; ++j) {
      field(0, j) = 0.0;
      field(field.nx - 1, j) = 0.0;
    }
  }
}

double Solver::clamp_phase_debug(double value) const {
  if (!cfg_.use_phase_clamp_debug_only) {
    return value;
  }
  return std::clamp(value, -0.05, 1.05);
}

void Solver::update_materials_from_phase(const Field2D &c_state, Field2D &rho_state, Field2D &eta_state) const {
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      rho_state(i, j) = c_state(i, j) + (1.0 - c_state(i, j)) * cfg_.density_ratio;
      eta_state(i, j) = c_state(i, j) + (1.0 - c_state(i, j)) * cfg_.viscosity_ratio;
    }
  }
  apply_scalar_bc(rho_state);
  apply_scalar_bc(eta_state);
}

void Solver::update_materials() { update_materials_from_phase(c_, rho_, eta_); }

void Solver::update_midpoint_materials() {
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      rho_mid_(i, j) = 0.5 * (rho_previous_step_(i, j) + rho_(i, j));
      eta_mid_(i, j) = 0.5 * (eta_previous_step_(i, j) + eta_(i, j));
    }
  }
  apply_scalar_bc(rho_mid_);
  apply_scalar_bc(eta_mid_);
}

double Solver::laplacian_center(const Field2D &field, int i, int j) const {
  return (field(i + 1, j) - 2.0 * field(i, j) + field(i - 1, j)) / (dx_ * dx_) +
         (field(i, j + 1) - 2.0 * field(i, j) + field(i, j - 1)) / (dy_ * dy_);
}

double Solver::grad_center_x(const Field2D &field, int i, int j) const {
  return (field(i + 1, j) - field(i - 1, j)) / (2.0 * dx_);
}

double Solver::grad_center_y(const Field2D &field, int i, int j) const {
  return (field(i, j + 1) - field(i, j - 1)) / (2.0 * dy_);
}

double Solver::grad_face_x_centered(const Field2D &field, int i_face, int j) const {
  return (field(i_face, j) - field(i_face - 1, j)) / dx_;
}

double Solver::grad_face_y_centered(const Field2D &field, int i, int j_face) const {
  return (field(i, j_face) - field(i, j_face - 1)) / dy_;
}

double Solver::cell_centered_u(const Field2D &u_state, int i, int j) const {
  return 0.5 * (u_state(i, j) + u_state(i + 1, j));
}

double Solver::cell_centered_v(const Field2D &v_state, int i, int j) const {
  return 0.5 * (v_state(i, j) + v_state(i, j + 1));
}

double Solver::rho_u_face(int i, int j) const { return rho_u_face(rho_, i, j); }

double Solver::rho_u_face(const Field2D &rho_field, int i, int j) const {
  if (i <= 0) {
    return cfg_.periodic_x ? 0.5 * (rho_field(cfg_.nx - 1, j) + rho_field(0, j)) : rho_field(0, j);
  }
  if (i >= cfg_.nx) {
    return cfg_.periodic_x ? 0.5 * (rho_field(cfg_.nx - 1, j) + rho_field(0, j)) : rho_field(cfg_.nx - 1, j);
  }
  return 0.5 * (rho_field(i - 1, j) + rho_field(i, j));
}

double Solver::rho_v_face(int i, int j) const { return rho_v_face(rho_, i, j); }

double Solver::rho_v_face(const Field2D &rho_field, int i, int j) const {
  if (j <= 0) {
    return cfg_.periodic_y ? 0.5 * (rho_field(i, cfg_.ny - 1) + rho_field(i, 0)) : rho_field(i, 0);
  }
  if (j >= cfg_.ny) {
    return cfg_.periodic_y ? 0.5 * (rho_field(i, cfg_.ny - 1) + rho_field(i, 0)) : rho_field(i, cfg_.ny - 1);
  }
  return 0.5 * (rho_field(i, j - 1) + rho_field(i, j));
}

double Solver::eta_u_face(int i, int j) const { return eta_u_face(eta_, i, j); }

double Solver::eta_u_face(const Field2D &eta_field, int i, int j) const {
  if (i <= 0) {
    return cfg_.periodic_x ? 0.5 * (eta_field(cfg_.nx - 1, j) + eta_field(0, j)) : eta_field(0, j);
  }
  if (i >= cfg_.nx) {
    return cfg_.periodic_x ? 0.5 * (eta_field(cfg_.nx - 1, j) + eta_field(0, j)) : eta_field(cfg_.nx - 1, j);
  }
  return 0.5 * (eta_field(i - 1, j) + eta_field(i, j));
}

double Solver::eta_v_face(int i, int j) const { return eta_v_face(eta_, i, j); }

double Solver::eta_v_face(const Field2D &eta_field, int i, int j) const {
  if (j <= 0) {
    return cfg_.periodic_y ? 0.5 * (eta_field(i, cfg_.ny - 1) + eta_field(i, 0)) : eta_field(i, 0);
  }
  if (j >= cfg_.ny) {
    return cfg_.periodic_y ? 0.5 * (eta_field(i, cfg_.ny - 1) + eta_field(i, 0)) : eta_field(i, cfg_.ny - 1);
  }
  return 0.5 * (eta_field(i, j - 1) + eta_field(i, j));
}

double Solver::rho_corner(int i, int j) const { return rho_corner(rho_, i, j); }

double Solver::rho_corner(const Field2D &rho_field, int i, int j) const {
  return 0.25 * (rho_field(i, j) + rho_field(i - 1, j) + rho_field(i, j - 1) + rho_field(i - 1, j - 1));
}

double Solver::eta_corner(int i, int j) const { return eta_corner(eta_, i, j); }

double Solver::eta_corner(const Field2D &eta_field, int i, int j) const {
  return 0.25 * (eta_field(i, j) + eta_field(i - 1, j) + eta_field(i, j - 1) + eta_field(i - 1, j - 1));
}

double Solver::divergence_cell(const Field2D &u_state, const Field2D &v_state, int i, int j) const {
  return (u_state(i + 1, j) - u_state(i, j)) / dx_ + (v_state(i, j + 1) - v_state(i, j)) / dy_;
}

double Solver::pressure_gradient_u_face(const Field2D &pressure_like, int i, int j) const {
  if (!cfg_.periodic_x && (i <= 0 || i >= cfg_.nx)) {
    return 0.0;
  }
  return (pressure_like(i, j) - pressure_like(i - 1, j)) / dx_;
}

double Solver::pressure_gradient_v_face(const Field2D &pressure_like, int i, int j) const {
  if (!cfg_.periodic_y && (j <= 0 || j >= cfg_.ny)) {
    return 0.0;
  }
  return (pressure_like(i, j) - pressure_like(i, j - 1)) / dy_;
}

bool Solver::use_liu_pressure_split() const {
  return cfg_.pressure_scheme == "liu_split_icpcg" || cfg_.pressure_scheme == "split_icpcg";
}

double Solver::liu_split_reference_density() const { return std::min(1.0, cfg_.density_ratio); }

void Solver::build_liu_split_pressure_extrapolation(Field2D &pressure_extrapolated) const {
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      pressure_extrapolated(i, j) = (current_step_index_ == 0)
                                        ? pressure_(i, j)
                                        : (2.0 * pressure_(i, j) - pressure_previous_step_(i, j));
    }
  }
  apply_scalar_bc(pressure_extrapolated);
}

double Solver::liu_split_explicit_divergence(const Field2D &pressure_extrapolated, int i, int j) const {
  const double rho_ref = liu_split_reference_density();
  const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
  const bool west_open = cfg_.periodic_x || i > 0;
  const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
  const bool south_open = cfg_.periodic_y || j > 0;

  const double flux_e = east_open ? (1.0 - rho_ref / rho_u_face(rho_mid_, i + 1, j)) *
                                        grad_face_x_centered(pressure_extrapolated, i + 1, j)
                                  : 0.0;
  const double flux_w = west_open ? (1.0 - rho_ref / rho_u_face(rho_mid_, i, j)) *
                                        grad_face_x_centered(pressure_extrapolated, i, j)
                                  : 0.0;
  const double flux_n = north_open ? (1.0 - rho_ref / rho_v_face(rho_mid_, i, j + 1)) *
                                         grad_face_y_centered(pressure_extrapolated, i, j + 1)
                                   : 0.0;
  const double flux_s = south_open ? (1.0 - rho_ref / rho_v_face(rho_mid_, i, j)) *
                                         grad_face_y_centered(pressure_extrapolated, i, j)
                                   : 0.0;
  return (flux_e - flux_w) / dx_ + (flux_n - flux_s) / dy_;
}

void Solver::update_chemical_potential(const Field2D &c_state, Field2D &mu_state) const {
  Field2D work = c_state;
  apply_scalar_bc(work);
  const double alpha = 6.0 * std::sqrt(2.0);
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const double c = work(i, j);
      const double dw = 0.5 * c * (1.0 - c) * (1.0 - 2.0 * c);
      mu_state(i, j) = alpha * (dw / cfg_.cn - cfg_.cn * laplacian_center(work, i, j));
    }
  }
  apply_scalar_bc(mu_state);
}

double Solver::second_order_upwind(double vel, double q_mm, double q_m, double q_p, double q_pp) const {
  if (vel >= 0.0) {
    return 0.5 * (3.0 * q_m - q_mm);
  }
  return 0.5 * (3.0 * q_p - q_pp);
}

double Solver::weno5_left(double v1, double v2, double v3, double v4, double v5) const {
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

double Solver::weno5_right(double v1, double v2, double v3, double v4, double v5) const {
  return weno5_left(v5, v4, v3, v2, v1);
}

double Solver::phase_weno_x_face_value(const Field2D &c_state, const Field2D &u_adv, int i, int j) const {
  // The same five-point WENO stencil is used at interior and non-periodic boundaries.
  // For non-periodic walls, scalar ghost cells are filled by apply_scalar_bc() with
  // zero-normal-gradient extension, so the face reconstruction remains a one-sided
  // WENO closure instead of falling back to first-order constant face values.
  return (u_adv(i, j) >= 0.0)
             ? weno5_left(c_state(i - 3, j), c_state(i - 2, j), c_state(i - 1, j), c_state(i, j), c_state(i + 1, j))
             : weno5_right(c_state(i - 2, j), c_state(i - 1, j), c_state(i, j), c_state(i + 1, j), c_state(i + 2, j));
}

double Solver::phase_weno_y_face_value(const Field2D &c_state, const Field2D &v_adv, int i, int j) const {
  return (v_adv(i, j) >= 0.0)
             ? weno5_left(c_state(i, j - 3), c_state(i, j - 2), c_state(i, j - 1), c_state(i, j), c_state(i, j + 1))
             : weno5_right(c_state(i, j - 2), c_state(i, j - 1), c_state(i, j), c_state(i, j + 1), c_state(i, j + 2));
}

double Solver::reconstruct_with_scheme(double vel, double q_mm, double q_m, double q_p, double q_pp) const {
  if (cfg_.momentum_advection_scheme == "centered") {
    return 0.5 * (q_m + q_p);
  }
  if (cfg_.momentum_advection_scheme == "donor-cell") {
    return vel >= 0.0 ? q_m : q_p;
  }
  return second_order_upwind(vel, q_mm, q_m, q_p, q_pp);
}

double Solver::momentum_u_face_value(const Field2D &u_state, int i, int j) const {
  return reconstruct_with_scheme(u_state(i, j), u_state(i - 2, j), u_state(i - 1, j), u_state(i, j), u_state(i + 1, j));
}

double Solver::momentum_v_face_value(const Field2D &v_state, int i, int j) const {
  return reconstruct_with_scheme(v_state(i, j), v_state(i, j - 2), v_state(i, j - 1), v_state(i, j), v_state(i, j + 1));
}

void Solver::update_surface_tension_force(const Field2D &c_old, const Field2D &c_new) {
  Field2D c_mid = c_new;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      c_mid(i, j) = 0.5 * (c_old(i, j) + c_new(i, j));
    }
  }
  apply_scalar_bc(c_mid);

  Field2D mu_mid(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  update_chemical_potential(c_mid, mu_mid);

  const double scale = 1.0 / (cfg_.re * cfg_.ca);
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      surface_fx_cell_(i, j) = scale * mu_mid(i, j) * grad_center_x(c_mid, i, j);
      surface_fy_cell_(i, j) = scale * mu_mid(i, j) * grad_center_y(c_mid, i, j);
    }
  }
  apply_scalar_bc(surface_fx_cell_);
  apply_scalar_bc(surface_fy_cell_);

  for (int i = 0; i < u_.nx; ++i) {
    for (int j = 0; j < u_.ny; ++j) {
      const double mu_face = (i <= 0)
                                 ? 0.5 * (mu_mid(cfg_.nx - 1, j) + mu_mid(0, j))
                                 : (i >= cfg_.nx ? 0.5 * (mu_mid(cfg_.nx - 1, j) + mu_mid(0, j))
                                                 : 0.5 * (mu_mid(i - 1, j) + mu_mid(i, j)));
      // Face force is built directly on the velocity control-volume face so that
      // force/rho_face is collocated with the pressure-gradient/rho_face term.
      surface_fx_u_(i, j) = scale * mu_face * grad_face_x_centered(c_mid, i, j);
    }
  }

  for (int i = 0; i < v_.nx; ++i) {
    for (int j = 0; j < v_.ny; ++j) {
      const double mu_face = (j <= 0)
                                 ? 0.5 * (mu_mid(i, cfg_.ny - 1) + mu_mid(i, 0))
                                 : (j >= cfg_.ny ? 0.5 * (mu_mid(i, cfg_.ny - 1) + mu_mid(i, 0))
                                                 : 0.5 * (mu_mid(i, j - 1) + mu_mid(i, j)));
      surface_fy_v_(i, j) = scale * mu_face * grad_face_y_centered(c_mid, i, j);
    }
  }
  apply_u_bc(surface_fx_u_);
  apply_v_bc(surface_fy_v_);
}

void Solver::build_phase_advection_fluxes(const Field2D &c_state, const Field2D &u_adv, const Field2D &v_adv,
                                          Field2D &adv_flux_x, Field2D &adv_flux_y, Field2D &adv_rhs) const {
  Field2D c_ext = c_state;
  apply_scalar_bc(c_ext);

  for (int i = 0; i < cfg_.nx + 1; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const double c_face = phase_weno_x_face_value(c_ext, u_adv, i, j);
      adv_flux_x(i, j) = u_adv(i, j) * c_face;
    }
  }

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny + 1; ++j) {
      const double c_face = phase_weno_y_face_value(c_ext, v_adv, i, j);
      adv_flux_y(i, j) = v_adv(i, j) * c_face;
    }
  }
  apply_u_bc(adv_flux_x);
  apply_v_bc(adv_flux_y);

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      adv_rhs(i, j) = -(adv_flux_x(i + 1, j) - adv_flux_x(i, j)) / dx_ -
                      (adv_flux_y(i, j + 1) - adv_flux_y(i, j)) / dy_;
    }
  }
  apply_scalar_bc(adv_rhs);
}

void Solver::build_phase_diffusion_fluxes(const Field2D &scalar_field, const Field2D &mobility, Field2D &flux_x,
                                          Field2D &flux_y, Field2D &divergence) const {
  for (int i = 0; i < cfg_.nx + 1; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      double m_face = 0.0;
      if (i <= 0) {
        m_face = cfg_.periodic_x ? 0.5 * (mobility(cfg_.nx - 1, j) + mobility(0, j)) : mobility(0, j);
      } else if (i >= cfg_.nx) {
        m_face = cfg_.periodic_x ? 0.5 * (mobility(cfg_.nx - 1, j) + mobility(0, j)) : mobility(cfg_.nx - 1, j);
      } else {
        m_face = 0.5 * (mobility(i - 1, j) + mobility(i, j));
      }
      flux_x(i, j) = m_face * grad_face_x_centered(scalar_field, i, j);
    }
  }

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny + 1; ++j) {
      double m_face = 0.0;
      if (j <= 0) {
        m_face = cfg_.periodic_y ? 0.5 * (mobility(i, cfg_.ny - 1) + mobility(i, 0)) : mobility(i, 0);
      } else if (j >= cfg_.ny) {
        m_face = cfg_.periodic_y ? 0.5 * (mobility(i, cfg_.ny - 1) + mobility(i, 0)) : mobility(i, cfg_.ny - 1);
      } else {
        m_face = 0.5 * (mobility(i, j - 1) + mobility(i, j));
      }
      flux_y(i, j) = m_face * grad_face_y_centered(scalar_field, i, j);
    }
  }
  apply_u_bc(flux_x);
  apply_v_bc(flux_y);

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      divergence(i, j) = (flux_x(i + 1, j) - flux_x(i, j)) / dx_ +
                         (flux_y(i, j + 1) - flux_y(i, j)) / dy_;
    }
  }
  apply_scalar_bc(divergence);
}

void Solver::build_phase_explicit_operator(const Field2D &c_state, const Field2D &u_adv, const Field2D &v_adv,
                                           Field2D &explicit_operator) const {
  Field2D mobility(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D mu_state(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D adv_flux_x(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0);
  Field2D adv_flux_y(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0);
  Field2D adv_rhs(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D diff_flux_x(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0);
  Field2D diff_flux_y(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0);
  Field2D diff_div(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D lap_c(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D biharm_c(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      mobility(i, j) = std::max(0.0, c_state(i, j) * (1.0 - c_state(i, j)));
      lap_c(i, j) = laplacian_center(c_state, i, j);
    }
  }
  apply_scalar_bc(mobility);
  apply_scalar_bc(lap_c);
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      biharm_c(i, j) = laplacian_center(lap_c, i, j);
    }
  }
  apply_scalar_bc(biharm_c);

  update_chemical_potential(c_state, mu_state);
  build_phase_advection_fluxes(c_state, u_adv, v_adv, adv_flux_x, adv_flux_y, adv_rhs);
  build_phase_diffusion_fluxes(mu_state, mobility, diff_flux_x, diff_flux_y, diff_div);

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      explicit_operator(i, j) =
          diff_div(i, j) / cfg_.pe - (cfg_.stabilization_a1 * lap_c(i, j) - cfg_.stabilization_a2 * biharm_c(i, j)) / cfg_.pe +
          adv_rhs(i, j);
    }
  }
  apply_scalar_bc(explicit_operator);
}

void Solver::solve_phase_linear_system_eq25(const Field2D &rhs_field, double target_mean, Field2D &c_state,
                                            double &iterate_residual, double &equation_residual) const {
  Field2D c_iter = c_state;
  Field2D lap_c(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D biharm_c(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  const double alpha0 = 3.0 / (2.0 * cfg_.dt);
  const double omega = 0.9;
  iterate_residual = 0.0;
  equation_residual = 0.0;

  for (int iter = 0; iter < cfg_.ch_inner_iterations; ++iter) {
    apply_scalar_bc(c_iter);
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        lap_c(i, j) = laplacian_center(c_iter, i, j);
      }
    }
    apply_scalar_bc(lap_c);
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        biharm_c(i, j) = laplacian_center(lap_c, i, j);
      }
    }
    apply_scalar_bc(biharm_c);

    double residual_sq = 0.0;
    double norm_sq = 0.0;
    double diff_sq = 0.0;
    double diff_norm_sq = 0.0;
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        const double lhs = alpha0 * c_iter(i, j) - (cfg_.stabilization_a1 * lap_c(i, j) - cfg_.stabilization_a2 * biharm_c(i, j)) / cfg_.pe;
        const double residual = rhs_field(i, j) - lhs;
        const double diag = alpha0 +
                            (cfg_.stabilization_a1 / cfg_.pe) * (2.0 / (dx_ * dx_) + 2.0 / (dy_ * dy_)) +
                            (cfg_.stabilization_a2 / cfg_.pe) *
                                square(2.0 / (dx_ * dx_) + 2.0 / (dy_ * dy_));
        const double c_new = clamp_phase_debug(c_iter(i, j) + omega * residual / std::max(diag, 1.0e-30));
        residual_sq += square(residual);
        norm_sq += square(rhs_field(i, j));
        diff_sq += square(c_new - c_iter(i, j));
        diff_norm_sq += square(c_new);
        c_iter(i, j) = c_new;
      }
    }

    double current_mean = 0.0;
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        current_mean += c_iter(i, j);
      }
    }
    current_mean /= static_cast<double>(cfg_.nx * cfg_.ny);
    const double shift = target_mean - current_mean;
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        c_iter(i, j) += shift;
      }
    }

    equation_residual = std::sqrt(residual_sq / std::max(norm_sq, 1.0e-30));
    iterate_residual = std::sqrt(diff_sq / std::max(diff_norm_sq, 1.0e-30));
    if (equation_residual < cfg_.ch_tolerance) {
      break;
    }
  }

  c_state = c_iter;
}

double Solver::solve_cahn_hilliard_semi_implicit(const Field2D &u_adv, const Field2D &v_adv, int step) {
  Field2D mobility(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D adv_flux_x(cfg_.nx + 1, cfg_.ny, cfg_.ghost, 0.0);
  Field2D adv_flux_y(cfg_.nx, cfg_.ny + 1, cfg_.ghost, 0.0);
  Field2D adv_rhs(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D rhs_field(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D explicit_operator_n(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  Field2D c_state = c_;
  Field2D mu_state = mu_;

  // Ding 2007 Eq. (25):
  // (3 C^{n+1} - 4 C^n + C^{n-1}) / (2 dt)
  //   = (a1 Lap C^{n+1} - a2 Lap^2 C^{n+1}) / Pe + [ 2 A(C^n,u^n) - A(C^{n-1},u^{n-1}) ]
  // with A defined by Eq. (26).
  // This implementation matches that split BDF2/AB2/stabilized structure.
  // Remaining engineering approximation: the implicit linear system is solved by stationary iteration, not by a direct sparse solve.
  build_phase_advection_fluxes(c_, u_adv, v_adv, adv_flux_x, adv_flux_y, adv_rhs);
  build_phase_explicit_operator(c_, u_adv, v_adv, explicit_operator_n);

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      mobility(i, j) = std::max(0.0, c_(i, j) * (1.0 - c_(i, j)));
      if (step == 0) {
        rhs_field(i, j) = c_previous_step_(i, j) / cfg_.dt + explicit_operator_n(i, j);
      } else {
        rhs_field(i, j) = (4.0 * c_previous_step_(i, j) - c_two_steps_back_(i, j)) / (2.0 * cfg_.dt) +
                          2.0 * explicit_operator_n(i, j) - phase_explicit_operator_prev_(i, j);
      }
    }
  }
  apply_scalar_bc(mobility);
  apply_scalar_bc(rhs_field);

  const double target_mean = (step == 0)
                                 ? compute_mass(c_previous_step_) / (cfg_.lx * cfg_.ly)
                                 : (4.0 * compute_mass(c_previous_step_) - compute_mass(c_two_steps_back_)) /
                                       (3.0 * cfg_.lx * cfg_.ly);
  double iterate_residual = 0.0;
  double equation_residual = 0.0;
  solve_phase_linear_system_eq25(rhs_field, target_mean, c_state, iterate_residual, equation_residual);

  c_ = c_state;
  apply_scalar_bc(c_);
  update_chemical_potential(c_, mu_);
  mu_state = mu_;
  apply_scalar_bc(mu_);
  last_ch_equation_residual_ = equation_residual;
  phase_advection_rhs_prev_ = adv_rhs;
  phase_explicit_operator_prev_ = explicit_operator_n;
  return iterate_residual;
}

void Solver::compute_momentum_fluxes(Field2D &u_adv, Field2D &v_adv) const {
  u_adv.fill(0.0);
  v_adv.fill(0.0);

  for (int i = 0; i < u_.nx; ++i) {
    for (int j = 0; j < u_.ny; ++j) {
      // Ding 2007 §3.2: momentum convection is discretized with central finite differences
      // on the staggered grid. Here H(u) approximates u du/dx + v du/dy on the u-face.
      const double u_face = u_(i, j);
      const double du_dx = (u_(i + 1, j) - u_(i - 1, j)) / (2.0 * dx_);
      const double du_dy = (u_(i, j + 1) - u_(i, j - 1)) / (2.0 * dy_);
      const double v_face =
          0.25 * (v_(i - 1, j) + v_(i, j) + v_(i - 1, j + 1) + v_(i, j + 1));
      u_adv(i, j) = u_face * du_dx + v_face * du_dy;
    }
  }

  for (int i = 0; i < v_.nx; ++i) {
    for (int j = 0; j < v_.ny; ++j) {
      // H(v) approximates u dv/dx + v dv/dy on the v-face.
      const double v_face = v_(i, j);
      const double dv_dx = (v_(i + 1, j) - v_(i - 1, j)) / (2.0 * dx_);
      const double dv_dy = (v_(i, j + 1) - v_(i, j - 1)) / (2.0 * dy_);
      const double u_face =
          0.25 * (u_(i, j - 1) + u_(i, j) + u_(i + 1, j - 1) + u_(i + 1, j));
      v_adv(i, j) = u_face * dv_dx + v_face * dv_dy;
    }
  }
  apply_u_bc(u_adv);
  apply_v_bc(v_adv);
}

double Solver::stress_divergence_u(const Field2D &u_state, const Field2D &v_state, int i, int j) const {
  return stress_divergence_u(u_state, v_state, eta_, i, j);
}

double Solver::stress_divergence_u(const Field2D &u_state, const Field2D &v_state, const Field2D &eta_field, int i,
                                   int j) const {
  // u-control volume:
  // d/dx [ 2 eta du/dx ] + d/dy [ eta (du/dy + dv/dx) ]
  const double eta_e = eta_u_face(eta_field, i + 1, j);
  const double eta_w = eta_u_face(eta_field, i, j);
  const double dudx_e = (u_state(i + 1, j) - u_state(i, j)) / dx_;
  const double dudx_w = (u_state(i, j) - u_state(i - 1, j)) / dx_;
  const double normal = (2.0 * eta_e * dudx_e - 2.0 * eta_w * dudx_w) / dx_;

  const double eta_n = eta_corner(eta_field, i, j + 1);
  const double eta_s = eta_corner(eta_field, i, j);
  const double dudy_n = (u_state(i, j + 1) - u_state(i, j)) / dy_;
  const double dudy_s = (u_state(i, j) - u_state(i, j - 1)) / dy_;
  const double dvdx_n = (v_state(i, j + 1) - v_state(i - 1, j + 1)) / dx_;
  const double dvdx_s = (v_state(i, j) - v_state(i - 1, j)) / dx_;
  const double shear = (eta_n * (dudy_n + dvdx_n) - eta_s * (dudy_s + dvdx_s)) / dy_;

  return normal + shear;
}

double Solver::stress_divergence_v(const Field2D &u_state, const Field2D &v_state, int i, int j) const {
  return stress_divergence_v(u_state, v_state, eta_, i, j);
}

double Solver::stress_divergence_v(const Field2D &u_state, const Field2D &v_state, const Field2D &eta_field, int i,
                                   int j) const {
  // v-control volume:
  // d/dx [ eta (dv/dx + du/dy) ] + d/dy [ 2 eta dv/dy ]
  const double eta_e = eta_corner(eta_field, i + 1, j);
  const double eta_w = eta_corner(eta_field, i, j);
  const double dvdx_e = (v_state(i + 1, j) - v_state(i, j)) / dx_;
  const double dvdx_w = (v_state(i, j) - v_state(i - 1, j)) / dx_;
  const double dudy_e = (u_state(i + 1, j) - u_state(i + 1, j - 1)) / dy_;
  const double dudy_w = (u_state(i, j) - u_state(i, j - 1)) / dy_;
  const double shear = (eta_e * (dvdx_e + dudy_e) - eta_w * (dvdx_w + dudy_w)) / dx_;

  const double eta_n = eta_v_face(eta_field, i, j + 1);
  const double eta_s = eta_v_face(eta_field, i, j);
  const double dvdy_n = (v_state(i, j + 1) - v_state(i, j)) / dy_;
  const double dvdy_s = (v_state(i, j) - v_state(i, j - 1)) / dy_;
  const double normal = (2.0 * eta_n * dvdy_n - 2.0 * eta_s * dvdy_s) / dy_;

  return shear + normal;
}

double Solver::solve_momentum_predictor(const Field2D &u_adv, const Field2D &v_adv, int step) {
  u_star_ = u_;
  v_star_ = v_;
  double residual = 0.0;
  Field2D visc_old_u(u_.nx, u_.ny, u_.ghost, 0.0);
  Field2D visc_old_v(v_.nx, v_.ny, v_.ghost, 0.0);

  for (int i = 0; i < u_.nx; ++i) {
    for (int j = 0; j < u_.ny; ++j) {
      visc_old_u(i, j) = stress_divergence_u(u_, v_, eta_previous_step_, i, j) / cfg_.re;
    }
  }
  for (int i = 0; i < v_.nx; ++i) {
    for (int j = 0; j < v_.ny; ++j) {
      visc_old_v(i, j) = stress_divergence_v(u_, v_, eta_previous_step_, i, j) / cfg_.re;
    }
  }

  // Ding 2007 Eq. (27):
  // - convection uses Adams-Bashforth in time
  // - old pressure does not enter the predictor explicitly
  // - viscous stress uses Crank-Nicolson with eta^n in the old term and eta^{n+1} in the new term
  int iterations = 0;
  const double omega = 1.0;
  for (int iter = 0; iter < cfg_.momentum_iterations; ++iter) {
    double diff_sq = 0.0;
    double norm_sq = 0.0;
    Field2D u_next = u_star_;
    Field2D v_next = v_star_;

    for (int i = 0; i < u_.nx; ++i) {
      for (int j = 0; j < u_.ny; ++j) {
        const double rho_face = rho_u_face(rho_mid_, i, j);
        const double conv = (step == 0) ? u_adv(i, j) : 1.5 * u_adv(i, j) - 0.5 * momentum_u_rhs_prev_(i, j);
        const double visc_new = stress_divergence_u(u_star_, v_star_, eta_, i, j) / cfg_.re;
        const double explicit_rhs =
            u_(i, j) + cfg_.dt * (-conv + cfg_.body_force_x + surface_fx_u_(i, j) / rho_face) +
            0.5 * cfg_.dt * visc_old_u(i, j) / rho_face;
        const double eta_e = eta_u_face(eta_, i + 1, j);
        const double eta_w = eta_u_face(eta_, i, j);
        const double eta_n = eta_corner(eta_, i, j + 1);
        const double eta_s = eta_corner(eta_, i, j);
        const double diag_abs =
            2.0 * (eta_e + eta_w) / (dx_ * dx_) + (eta_n + eta_s) / (dy_ * dy_);
        const double diag = 1.0 + 0.5 * cfg_.dt * diag_abs / std::max(cfg_.re * rho_face, 1.0e-30);
        const double residual_local = explicit_rhs - (u_star_(i, j) - 0.5 * cfg_.dt * visc_new / rho_face);
        u_next(i, j) = u_star_(i, j) + omega * residual_local / std::max(diag, 1.0e-30);
        diff_sq += square(u_next(i, j) - u_star_(i, j));
        norm_sq += square(u_next(i, j));
      }
    }
    apply_u_bc(u_next);

    for (int i = 0; i < v_.nx; ++i) {
      for (int j = 0; j < v_.ny; ++j) {
        const double rho_face = rho_v_face(rho_mid_, i, j);
        const double conv = (step == 0) ? v_adv(i, j) : 1.5 * v_adv(i, j) - 0.5 * momentum_v_rhs_prev_(i, j);
        const double visc_new = stress_divergence_v(u_star_, v_star_, eta_, i, j) / cfg_.re;
        const double explicit_rhs =
            v_(i, j) + cfg_.dt * (-conv + cfg_.body_force_y + surface_fy_v_(i, j) / rho_face) +
            0.5 * cfg_.dt * visc_old_v(i, j) / rho_face;
        const double eta_e = eta_corner(eta_, i + 1, j);
        const double eta_w = eta_corner(eta_, i, j);
        const double eta_n = eta_v_face(eta_, i, j + 1);
        const double eta_s = eta_v_face(eta_, i, j);
        const double diag_abs =
            (eta_e + eta_w) / (dx_ * dx_) + 2.0 * (eta_n + eta_s) / (dy_ * dy_);
        const double diag = 1.0 + 0.5 * cfg_.dt * diag_abs / std::max(cfg_.re * rho_face, 1.0e-30);
        const double residual_local = explicit_rhs - (v_star_(i, j) - 0.5 * cfg_.dt * visc_new / rho_face);
        v_next(i, j) = v_star_(i, j) + omega * residual_local / std::max(diag, 1.0e-30);
        diff_sq += square(v_next(i, j) - v_star_(i, j));
        norm_sq += square(v_next(i, j));
      }
    }
    apply_v_bc(v_next);

    u_star_ = u_next;
    v_star_ = v_next;
    residual = std::sqrt(diff_sq / std::max(norm_sq, 1.0e-30));
    iterations = iter + 1;
    if (residual < cfg_.momentum_tolerance) {
      break;
    }
  }

  momentum_u_rhs_prev_ = u_adv;
  momentum_v_rhs_prev_ = v_adv;
  last_momentum_iterations_ = iterations;
  return residual;
}

void Solver::subtract_mean(Field2D &field) const {
  double mean = 0.0;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      mean += field(i, j);
    }
  }
  mean /= static_cast<double>(cfg_.nx * cfg_.ny);
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      field(i, j) -= mean;
    }
  }
}

double Solver::solve_pressure_correction_jacobi() {
  pressure_correction_.fill(0.0);
  apply_scalar_bc(pressure_correction_);
  double residual = 0.0;
  last_pressure_iterations_ = 0;
  const double omega = 1.4;

  for (int iter = 0; iter < cfg_.poisson_iterations; ++iter) {
    double max_residual = 0.0;

    apply_scalar_bc(pressure_correction_);
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        // Non-incremental projection solve for the current pressure field:
        // div( (1/rho) grad(p^{n+1/2}) ) = div(u*) / dt
        // Periodic directions keep the wrapped face coefficients.
        // Non-periodic directions use zero normal derivative for pressure, so the boundary face coefficient is omitted.
        const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
        const bool west_open = cfg_.periodic_x || i > 0;
        const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
        const bool south_open = cfg_.periodic_y || j > 0;

        const double ae = east_open ? 1.0 / (rho_u_face(rho_mid_, i + 1, j) * dx_ * dx_) : 0.0;
        const double aw = west_open ? 1.0 / (rho_u_face(rho_mid_, i, j) * dx_ * dx_) : 0.0;
        const double an = north_open ? 1.0 / (rho_v_face(rho_mid_, i, j + 1) * dy_ * dy_) : 0.0;
        const double as = south_open ? 1.0 / (rho_v_face(rho_mid_, i, j) * dy_ * dy_) : 0.0;
        const double ap = ae + aw + an + as;
        const double rhs = divergence_cell(u_star_, v_star_, i, j) / cfg_.dt;
        const double residual_local = ae * pressure_correction_(i + 1, j) + aw * pressure_correction_(i - 1, j) +
                                      an * pressure_correction_(i, j + 1) + as * pressure_correction_(i, j - 1) -
                                      ap * pressure_correction_(i, j) - rhs;
        pressure_correction_(i, j) += omega * residual_local / std::max(ap, 1.0e-30);
        max_residual = std::max(max_residual, std::abs(residual_local));
      }
    }

    subtract_mean(pressure_correction_);
    residual = max_residual;
    last_pressure_iterations_ = iter + 1;
    if (cfg_.verbose) {
      std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
                << " iter " << (iter + 1) << "] residual=" << std::scientific << std::setprecision(6) << residual
                << "\n";
    }
    if (residual < cfg_.pressure_tolerance) {
      break;
    }
  }
  apply_scalar_bc(pressure_correction_);
  return residual;
}

double Solver::solve_pressure_correction_icpcg() {
  pressure_correction_.fill(0.0);
  apply_scalar_bc(pressure_correction_);
  last_pressure_iterations_ = 0;

  const int n = cfg_.nx * cfg_.ny;
  SparseMatrixCSR matrix;
  matrix.n = n;
  matrix.row_ptr.reserve(static_cast<std::size_t>(n + 1));
  matrix.diag_pos.resize(static_cast<std::size_t>(n), -1);
  std::vector<std::map<int, double>> row_maps(static_cast<std::size_t>(n));
  std::vector<double> rhs(static_cast<std::size_t>(n), 0.0);

  auto row_index = [&](int i, int j) { return i * cfg_.ny + j; };

  double max_diag = 0.0;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
      const bool west_open = cfg_.periodic_x || i > 0;
      const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
      const bool south_open = cfg_.periodic_y || j > 0;
      const double ae = east_open ? 1.0 / (rho_u_face(rho_mid_, i + 1, j) * dx_ * dx_) : 0.0;
      const double aw = west_open ? 1.0 / (rho_u_face(rho_mid_, i, j) * dx_ * dx_) : 0.0;
      const double an = north_open ? 1.0 / (rho_v_face(rho_mid_, i, j + 1) * dy_ * dy_) : 0.0;
      const double as = south_open ? 1.0 / (rho_v_face(rho_mid_, i, j) * dy_ * dy_) : 0.0;
      const double ap = ae + aw + an + as;
      max_diag = std::max(max_diag, ap);

      const int row = row_index(i, j);
      row_maps[static_cast<std::size_t>(row)][row] += ap;
      if (east_open) {
        const int ie = cfg_.periodic_x && i == cfg_.nx - 1 ? 0 : i + 1;
        row_maps[static_cast<std::size_t>(row)][row_index(ie, j)] += -ae;
      }
      if (west_open) {
        const int iw = cfg_.periodic_x && i == 0 ? cfg_.nx - 1 : i - 1;
        row_maps[static_cast<std::size_t>(row)][row_index(iw, j)] += -aw;
      }
      if (north_open) {
        const int jn = cfg_.periodic_y && j == cfg_.ny - 1 ? 0 : j + 1;
        row_maps[static_cast<std::size_t>(row)][row_index(i, jn)] += -an;
      }
      if (south_open) {
        const int js = cfg_.periodic_y && j == 0 ? cfg_.ny - 1 : j - 1;
        row_maps[static_cast<std::size_t>(row)][row_index(i, js)] += -as;
      }
      rhs[static_cast<std::size_t>(row)] = -divergence_cell(u_star_, v_star_, i, j) / cfg_.dt;
    }
  }

  const double rhs_mean =
      std::accumulate(rhs.begin(), rhs.end(), 0.0) / std::max(static_cast<double>(n), 1.0);
  for (double &value : rhs) {
    value -= rhs_mean;
  }

  const double gauge_shift = std::max(1.0, max_diag) * 1.0e-12;
  for (int row = 0; row < n; ++row) {
    row_maps[static_cast<std::size_t>(row)][row] += gauge_shift;
  }

  matrix.row_ptr.push_back(0);
  for (int row = 0; row < n; ++row) {
    for (const auto &[col, value] : row_maps[static_cast<std::size_t>(row)]) {
      matrix.col_idx.push_back(col);
      matrix.values.push_back(value);
      if (col == row) {
        matrix.diag_pos[static_cast<std::size_t>(row)] = static_cast<int>(matrix.values.size()) - 1;
      }
    }
    matrix.row_ptr.push_back(static_cast<int>(matrix.values.size()));
  }

  std::vector<double> lower(matrix.values.size(), 0.0);
  std::vector<double> diag(static_cast<std::size_t>(n), gauge_shift);

  auto find_lower_entry = [&](int row, int target_col) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row || col > target_col) {
        break;
      }
      if (col == target_col) {
        return lower[static_cast<std::size_t>(pos)];
      }
    }
    return 0.0;
  };

  for (int row = 0; row < n; ++row) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      double sum = matrix.values[static_cast<std::size_t>(pos)];
      for (int prev = matrix.row_ptr[static_cast<std::size_t>(row)]; prev < pos; ++prev) {
        const int k = matrix.col_idx[static_cast<std::size_t>(prev)];
        if (k >= col) {
          break;
        }
        const double l_jk = find_lower_entry(col, k);
        if (l_jk != 0.0) {
          sum -= lower[static_cast<std::size_t>(prev)] * diag[static_cast<std::size_t>(k)] * l_jk;
        }
      }
      lower[static_cast<std::size_t>(pos)] = sum / std::max(diag[static_cast<std::size_t>(col)], gauge_shift);
    }

    double d = matrix.values[static_cast<std::size_t>(matrix.diag_pos[static_cast<std::size_t>(row)])];
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      d -= square(lower[static_cast<std::size_t>(pos)]) * diag[static_cast<std::size_t>(col)];
    }
    diag[static_cast<std::size_t>(row)] = std::max(d, gauge_shift);
  }

  std::vector<std::vector<LowerTransposeEntry>> lower_transpose(static_cast<std::size_t>(n));
  for (int row = 0; row < n; ++row) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      lower_transpose[static_cast<std::size_t>(col)].push_back({row, lower[static_cast<std::size_t>(pos)]});
    }
  }

  auto apply_matrix = [&](const std::vector<double> &x, std::vector<double> &y) {
    std::fill(y.begin(), y.end(), 0.0);
    for (int row = 0; row < n; ++row) {
      double sum = 0.0;
      for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
           pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
        sum += matrix.values[static_cast<std::size_t>(pos)] * x[static_cast<std::size_t>(matrix.col_idx[static_cast<std::size_t>(pos)])];
      }
      y[static_cast<std::size_t>(row)] = sum;
    }
  };

  auto apply_preconditioner = [&](const std::vector<double> &r, std::vector<double> &z) {
    std::vector<double> y(static_cast<std::size_t>(n), 0.0);
    for (int row = 0; row < n; ++row) {
      double sum = r[static_cast<std::size_t>(row)];
      for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
           pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
        const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
        if (col >= row) {
          break;
        }
        sum -= lower[static_cast<std::size_t>(pos)] * y[static_cast<std::size_t>(col)];
      }
      y[static_cast<std::size_t>(row)] = sum;
    }
    for (int row = 0; row < n; ++row) {
      y[static_cast<std::size_t>(row)] /= std::max(diag[static_cast<std::size_t>(row)], gauge_shift);
    }
    z = y;
    for (int row = n - 1; row >= 0; --row) {
      double sum = z[static_cast<std::size_t>(row)];
      for (const LowerTransposeEntry &entry : lower_transpose[static_cast<std::size_t>(row)]) {
        sum -= entry.value * z[static_cast<std::size_t>(entry.row)];
      }
      z[static_cast<std::size_t>(row)] = sum;
    }
  };

  auto dot_product = [](const std::vector<double> &a, const std::vector<double> &b) {
    double value = 0.0;
    for (std::size_t idx = 0; idx < a.size(); ++idx) {
      value += a[idx] * b[idx];
    }
    return value;
  };

  std::vector<double> x(static_cast<std::size_t>(n), 0.0);
  std::vector<double> r = rhs;
  std::vector<double> z(static_cast<std::size_t>(n), 0.0);
  std::vector<double> p(static_cast<std::size_t>(n), 0.0);
  std::vector<double> ap(static_cast<std::size_t>(n), 0.0);

  const double rhs_norm = std::sqrt(std::max(dot_product(rhs, rhs), 0.0));
  if (rhs_norm < 1.0e-30) {
    if (cfg_.verbose) {
      std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
                << "] [ICPCG] iter 0 residual=0.000000e+00 rel=0.000000e+00\n";
    }
    apply_scalar_bc(pressure_correction_);
    return 0.0;
  }

  apply_preconditioner(r, z);
  p = z;
  double rz_old = dot_product(r, z);
  if (!std::isfinite(rz_old) || rz_old <= 0.0) {
    throw std::runtime_error("ICPCG preconditioner breakdown: non-positive r^T M^{-1} r");
  }

  double residual = std::sqrt(std::max(dot_product(r, r), 0.0));
  double relative_residual = residual / std::max(rhs_norm, 1.0e-30);

  for (int iter = 0; iter < cfg_.poisson_iterations; ++iter) {
    apply_matrix(p, ap);
    const double pap = dot_product(p, ap);
    if (!std::isfinite(pap) || std::abs(pap) < 1.0e-30) {
      throw std::runtime_error("ICPCG breakdown: p^T A p is invalid");
    }

    const double alpha = rz_old / pap;
    for (int idx = 0; idx < n; ++idx) {
      x[static_cast<std::size_t>(idx)] += alpha * p[static_cast<std::size_t>(idx)];
      r[static_cast<std::size_t>(idx)] -= alpha * ap[static_cast<std::size_t>(idx)];
    }

    residual = std::sqrt(std::max(dot_product(r, r), 0.0));
    relative_residual = residual / std::max(rhs_norm, 1.0e-30);
    last_pressure_iterations_ = iter + 1;
    if (cfg_.verbose) {
      std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
                << "] [ICPCG] iter " << (iter + 1) << " residual=" << std::scientific << std::setprecision(6)
                << residual << " rel=" << relative_residual << "\n";
    }
    if (relative_residual < cfg_.pressure_tolerance || residual < cfg_.pressure_tolerance) {
      break;
    }

    apply_preconditioner(r, z);
    const double rz_new = dot_product(r, z);
    if (!std::isfinite(rz_new) || rz_new <= 0.0) {
      throw std::runtime_error("ICPCG preconditioner breakdown: non-positive new r^T M^{-1} r");
    }
    const double beta = rz_new / rz_old;
    for (int idx = 0; idx < n; ++idx) {
      p[static_cast<std::size_t>(idx)] = z[static_cast<std::size_t>(idx)] + beta * p[static_cast<std::size_t>(idx)];
    }
    rz_old = rz_new;
  }

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      pressure_correction_(i, j) = x[static_cast<std::size_t>(row_index(i, j))];
    }
  }
  subtract_mean(pressure_correction_);
  apply_scalar_bc(pressure_correction_);
  return relative_residual;
}

double Solver::solve_pressure_correction_liu_split_icpcg() {
  pressure_correction_.fill(0.0);
  apply_scalar_bc(pressure_correction_);
  last_pressure_iterations_ = 0;

  Field2D pressure_extrapolated(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  build_liu_split_pressure_extrapolation(pressure_extrapolated);
  const double rho_ref = liu_split_reference_density();

  const int n = cfg_.nx * cfg_.ny;
  SparseMatrixCSR matrix;
  matrix.n = n;
  matrix.row_ptr.reserve(static_cast<std::size_t>(n + 1));
  matrix.diag_pos.resize(static_cast<std::size_t>(n), -1);
  std::vector<std::map<int, double>> row_maps(static_cast<std::size_t>(n));
  std::vector<double> rhs(static_cast<std::size_t>(n), 0.0);

  auto row_index = [&](int i, int j) { return i * cfg_.ny + j; };

  double max_diag = 0.0;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
      const bool west_open = cfg_.periodic_x || i > 0;
      const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
      const bool south_open = cfg_.periodic_y || j > 0;
      const double ae = east_open ? 1.0 / (dx_ * dx_) : 0.0;
      const double aw = west_open ? 1.0 / (dx_ * dx_) : 0.0;
      const double an = north_open ? 1.0 / (dy_ * dy_) : 0.0;
      const double as = south_open ? 1.0 / (dy_ * dy_) : 0.0;
      const double ap = ae + aw + an + as;
      max_diag = std::max(max_diag, ap);

      const int row = row_index(i, j);
      row_maps[static_cast<std::size_t>(row)][row] += ap;
      if (east_open) {
        const int ie = cfg_.periodic_x && i == cfg_.nx - 1 ? 0 : i + 1;
        row_maps[static_cast<std::size_t>(row)][row_index(ie, j)] += -ae;
      }
      if (west_open) {
        const int iw = cfg_.periodic_x && i == 0 ? cfg_.nx - 1 : i - 1;
        row_maps[static_cast<std::size_t>(row)][row_index(iw, j)] += -aw;
      }
      if (north_open) {
        const int jn = cfg_.periodic_y && j == cfg_.ny - 1 ? 0 : j + 1;
        row_maps[static_cast<std::size_t>(row)][row_index(i, jn)] += -an;
      }
      if (south_open) {
        const int js = cfg_.periodic_y && j == 0 ? cfg_.ny - 1 : j - 1;
        row_maps[static_cast<std::size_t>(row)][row_index(i, js)] += -as;
      }

      // Liu et al. (2021), Eq. (25):
      // laplacian(p^{n+1/2}) = div[(1-rho_ref/rho_mid) grad(p_ext)] + rho_ref/dt * div(u*)
      const double rhs_continuous =
          liu_split_explicit_divergence(pressure_extrapolated, i, j) + rho_ref * divergence_cell(u_star_, v_star_, i, j) / cfg_.dt;
      rhs[static_cast<std::size_t>(row)] = -rhs_continuous;
    }
  }

  const double rhs_mean =
      std::accumulate(rhs.begin(), rhs.end(), 0.0) / std::max(static_cast<double>(n), 1.0);
  for (double &value : rhs) {
    value -= rhs_mean;
  }

  const double gauge_shift = std::max(1.0, max_diag) * 1.0e-12;
  for (int row = 0; row < n; ++row) {
    row_maps[static_cast<std::size_t>(row)][row] += gauge_shift;
  }

  matrix.row_ptr.push_back(0);
  for (int row = 0; row < n; ++row) {
    for (const auto &[col, value] : row_maps[static_cast<std::size_t>(row)]) {
      matrix.col_idx.push_back(col);
      matrix.values.push_back(value);
      if (col == row) {
        matrix.diag_pos[static_cast<std::size_t>(row)] = static_cast<int>(matrix.values.size()) - 1;
      }
    }
    matrix.row_ptr.push_back(static_cast<int>(matrix.values.size()));
  }

  std::vector<double> lower(matrix.values.size(), 0.0);
  std::vector<double> diag(static_cast<std::size_t>(n), gauge_shift);

  auto find_lower_entry = [&](int row, int target_col) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row || col > target_col) {
        break;
      }
      if (col == target_col) {
        return lower[static_cast<std::size_t>(pos)];
      }
    }
    return 0.0;
  };

  for (int row = 0; row < n; ++row) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      double sum = matrix.values[static_cast<std::size_t>(pos)];
      for (int prev = matrix.row_ptr[static_cast<std::size_t>(row)]; prev < pos; ++prev) {
        const int k = matrix.col_idx[static_cast<std::size_t>(prev)];
        if (k >= col) {
          break;
        }
        const double l_jk = find_lower_entry(col, k);
        if (l_jk != 0.0) {
          sum -= lower[static_cast<std::size_t>(prev)] * diag[static_cast<std::size_t>(k)] * l_jk;
        }
      }
      lower[static_cast<std::size_t>(pos)] = sum / std::max(diag[static_cast<std::size_t>(col)], gauge_shift);
    }

    double d = matrix.values[static_cast<std::size_t>(matrix.diag_pos[static_cast<std::size_t>(row)])];
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      d -= square(lower[static_cast<std::size_t>(pos)]) * diag[static_cast<std::size_t>(col)];
    }
    diag[static_cast<std::size_t>(row)] = std::max(d, gauge_shift);
  }

  std::vector<std::vector<LowerTransposeEntry>> lower_transpose(static_cast<std::size_t>(n));
  for (int row = 0; row < n; ++row) {
    for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
         pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
      const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
      if (col >= row) {
        break;
      }
      lower_transpose[static_cast<std::size_t>(col)].push_back({row, lower[static_cast<std::size_t>(pos)]});
    }
  }

  auto apply_matrix = [&](const std::vector<double> &x, std::vector<double> &y) {
    std::fill(y.begin(), y.end(), 0.0);
    for (int row = 0; row < n; ++row) {
      double sum = 0.0;
      for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
           pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
        sum += matrix.values[static_cast<std::size_t>(pos)] *
               x[static_cast<std::size_t>(matrix.col_idx[static_cast<std::size_t>(pos)])];
      }
      y[static_cast<std::size_t>(row)] = sum;
    }
  };

  auto apply_preconditioner = [&](const std::vector<double> &r, std::vector<double> &z) {
    std::vector<double> y(static_cast<std::size_t>(n), 0.0);
    for (int row = 0; row < n; ++row) {
      double sum = r[static_cast<std::size_t>(row)];
      for (int pos = matrix.row_ptr[static_cast<std::size_t>(row)];
           pos < matrix.row_ptr[static_cast<std::size_t>(row + 1)]; ++pos) {
        const int col = matrix.col_idx[static_cast<std::size_t>(pos)];
        if (col >= row) {
          break;
        }
        sum -= lower[static_cast<std::size_t>(pos)] * y[static_cast<std::size_t>(col)];
      }
      y[static_cast<std::size_t>(row)] = sum;
    }
    for (int row = 0; row < n; ++row) {
      y[static_cast<std::size_t>(row)] /= std::max(diag[static_cast<std::size_t>(row)], gauge_shift);
    }
    z = y;
    for (int row = n - 1; row >= 0; --row) {
      double sum = z[static_cast<std::size_t>(row)];
      for (const LowerTransposeEntry &entry : lower_transpose[static_cast<std::size_t>(row)]) {
        sum -= entry.value * z[static_cast<std::size_t>(entry.row)];
      }
      z[static_cast<std::size_t>(row)] = sum;
    }
  };

  auto dot_product = [](const std::vector<double> &a, const std::vector<double> &b) {
    double value = 0.0;
    for (std::size_t idx = 0; idx < a.size(); ++idx) {
      value += a[idx] * b[idx];
    }
    return value;
  };

  std::vector<double> x(static_cast<std::size_t>(n), 0.0);
  std::vector<double> r = rhs;
  std::vector<double> z(static_cast<std::size_t>(n), 0.0);
  std::vector<double> p(static_cast<std::size_t>(n), 0.0);
  std::vector<double> ap(static_cast<std::size_t>(n), 0.0);

  const double rhs_norm = std::sqrt(std::max(dot_product(rhs, rhs), 0.0));
  if (rhs_norm < 1.0e-30) {
    if (cfg_.verbose) {
      std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
                << "] [LiuSplitICPCG] iter 0 residual=0.000000e+00 rel=0.000000e+00\n";
    }
    apply_scalar_bc(pressure_correction_);
    return 0.0;
  }

  apply_preconditioner(r, z);
  p = z;
  double rz_old = dot_product(r, z);
  if (!std::isfinite(rz_old) || rz_old <= 0.0) {
    throw std::runtime_error("Liu split ICPCG preconditioner breakdown: non-positive r^T M^{-1} r");
  }

  double residual = std::sqrt(std::max(dot_product(r, r), 0.0));
  double relative_residual = residual / std::max(rhs_norm, 1.0e-30);

  for (int iter = 0; iter < cfg_.poisson_iterations; ++iter) {
    apply_matrix(p, ap);
    const double pap = dot_product(p, ap);
    if (!std::isfinite(pap) || std::abs(pap) < 1.0e-30) {
      throw std::runtime_error("Liu split ICPCG breakdown: p^T A p is invalid");
    }

    const double alpha = rz_old / pap;
    for (int idx = 0; idx < n; ++idx) {
      x[static_cast<std::size_t>(idx)] += alpha * p[static_cast<std::size_t>(idx)];
      r[static_cast<std::size_t>(idx)] -= alpha * ap[static_cast<std::size_t>(idx)];
    }

    residual = std::sqrt(std::max(dot_product(r, r), 0.0));
    relative_residual = residual / std::max(rhs_norm, 1.0e-30);
    last_pressure_iterations_ = iter + 1;
    if (cfg_.verbose) {
      std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
                << "] [LiuSplitICPCG] iter " << (iter + 1) << " residual=" << std::scientific
                << std::setprecision(6) << residual << " rel=" << relative_residual << "\n";
    }
    if (relative_residual < cfg_.pressure_tolerance || residual < cfg_.pressure_tolerance) {
      break;
    }

    apply_preconditioner(r, z);
    const double rz_new = dot_product(r, z);
    if (!std::isfinite(rz_new) || rz_new <= 0.0) {
      throw std::runtime_error("Liu split ICPCG preconditioner breakdown: non-positive new r^T M^{-1} r");
    }
    const double beta = rz_new / rz_old;
    for (int idx = 0; idx < n; ++idx) {
      p[static_cast<std::size_t>(idx)] = z[static_cast<std::size_t>(idx)] + beta * p[static_cast<std::size_t>(idx)];
    }
    rz_old = rz_new;
  }

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      pressure_correction_(i, j) = x[static_cast<std::size_t>(row_index(i, j))];
    }
  }
  subtract_mean(pressure_correction_);
  apply_scalar_bc(pressure_correction_);
  return relative_residual;
}

double Solver::solve_pressure_correction_petsc() {
  namespace fs = std::filesystem;
  last_pressure_iterations_ = 0;

  const fs::path solver_dir = pressure_solver_dir();
  fs::create_directories(solver_dir);

  const fs::path matrix_path = solver_dir / "matrix_triplets.txt";
  const fs::path rhs_path = solver_dir / "rhs.txt";
  const fs::path solution_path = solver_dir / "solution.txt";
  const fs::path report_path = solver_dir / "report.txt";
  const bool write_monitor_log =
      cfg_.petsc_pressure_log_every > 0 && ((current_step_index_ + 1) % cfg_.petsc_pressure_log_every == 0);
  std::ostringstream monitor_name;
  monitor_name << "residual_step_" << std::setw(6) << std::setfill('0') << (current_step_index_ + 1) << ".log";
  const fs::path monitor_log_path = solver_dir / monitor_name.str();

  const int n = cfg_.nx * cfg_.ny;
  std::vector<double> rhs_values(static_cast<std::size_t>(n), 0.0);
  std::size_t nnz = 0;

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
      const bool west_open = cfg_.periodic_x || i > 0;
      const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
      const bool south_open = cfg_.periodic_y || j > 0;
      const double ae = east_open ? 1.0 / (rho_u_face(rho_mid_, i + 1, j) * dx_ * dx_) : 0.0;
      const double aw = west_open ? 1.0 / (rho_u_face(rho_mid_, i, j) * dx_ * dx_) : 0.0;
      const double an = north_open ? 1.0 / (rho_v_face(rho_mid_, i, j + 1) * dy_ * dy_) : 0.0;
      const double as = south_open ? 1.0 / (rho_v_face(rho_mid_, i, j) * dy_ * dy_) : 0.0;
      const double ap = ae + aw + an + as;
        const int rhs_index = i * cfg_.ny + j;
        rhs_values[static_cast<std::size_t>(rhs_index)] = -divergence_cell(u_star_, v_star_, i, j) / cfg_.dt;
      nnz += 1;
      if (east_open) {
        ++nnz;
      }
      if (west_open) {
        ++nnz;
      }
      if (north_open) {
        ++nnz;
      }
      if (south_open) {
        ++nnz;
      }
      (void)ap;
    }
  }

  {
    std::ofstream matrix_out(matrix_path);
    if (!matrix_out) {
      throw std::runtime_error("cannot open PETSc pressure matrix file: " + matrix_path.string());
    }
    matrix_out << n << " " << n << " " << nnz << "\n";
    matrix_out << std::setprecision(17);
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
        const bool west_open = cfg_.periodic_x || i > 0;
        const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
        const bool south_open = cfg_.periodic_y || j > 0;
        const double ae = east_open ? 1.0 / (rho_u_face(rho_mid_, i + 1, j) * dx_ * dx_) : 0.0;
        const double aw = west_open ? 1.0 / (rho_u_face(rho_mid_, i, j) * dx_ * dx_) : 0.0;
        const double an = north_open ? 1.0 / (rho_v_face(rho_mid_, i, j + 1) * dy_ * dy_) : 0.0;
        const double as = south_open ? 1.0 / (rho_v_face(rho_mid_, i, j) * dy_ * dy_) : 0.0;
        const double ap = ae + aw + an + as;
        const int row = i * cfg_.ny + j;

        matrix_out << row << " " << row << " " << ap << "\n";
        if (east_open) {
          const int ie = cfg_.periodic_x && i == cfg_.nx - 1 ? 0 : i + 1;
          matrix_out << row << " " << (ie * cfg_.ny + j) << " " << -ae << "\n";
        }
        if (west_open) {
          const int iw = cfg_.periodic_x && i == 0 ? cfg_.nx - 1 : i - 1;
          matrix_out << row << " " << (iw * cfg_.ny + j) << " " << -aw << "\n";
        }
        if (north_open) {
          const int jn = cfg_.periodic_y && j == cfg_.ny - 1 ? 0 : j + 1;
          matrix_out << row << " " << (i * cfg_.ny + jn) << " " << -an << "\n";
        }
        if (south_open) {
          const int js = cfg_.periodic_y && j == 0 ? cfg_.ny - 1 : j - 1;
          matrix_out << row << " " << (i * cfg_.ny + js) << " " << -as << "\n";
        }
      }
    }
  }

  {
    std::ofstream rhs_out(rhs_path);
    if (!rhs_out) {
      throw std::runtime_error("cannot open PETSc pressure rhs file: " + rhs_path.string());
    }
    rhs_out << n << "\n";
    rhs_out << std::setprecision(17);
    for (double value : rhs_values) {
      rhs_out << value << "\n";
    }
  }

  const fs::path script_path = cfg_.petsc_solver_script;
  const fs::path options_path = cfg_.petsc_solver_config;
  std::ostringstream command;
  command << "PETSC_DIR=/home/weiyy/petsc PETSC_ARCH=arch-linux-c-debug "
          << cfg_.petsc_python_executable << " " << script_path.string() << " --matrix " << matrix_path.string()
          << " --rhs " << rhs_path.string() << " --solution " << solution_path.string() << " --report "
          << report_path.string() << " --config " << options_path.string();
  if (cfg_.verbose) {
    command << " --log-prefix \"[pressure step " << (current_step_index_ + 1) << " outer "
            << (current_coupling_iteration_ + 1) << "]\"";
  }
  if (write_monitor_log) {
    command << " --monitor-log " << monitor_log_path.string();
  }

  const int code = std::system(command.str().c_str());
  if (code != 0) {
    throw std::runtime_error("PETSc pressure solve failed with exit code " + std::to_string(code));
  }

  {
    std::ifstream solution_in(solution_path);
    if (!solution_in) {
      throw std::runtime_error("cannot open PETSc pressure solution file: " + solution_path.string());
    }
    int read_n = 0;
    solution_in >> read_n;
    if (read_n != n) {
      throw std::runtime_error("PETSc pressure solution size mismatch");
    }
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        solution_in >> pressure_correction_(i, j);
      }
    }
  }

  double residual = 0.0;
  {
    std::ifstream report_in(report_path);
    if (!report_in) {
      throw std::runtime_error("cannot open PETSc pressure report file: " + report_path.string());
    }
    std::string key;
    while (report_in >> key) {
      if (key == "residual_norm") {
        report_in >> residual;
      } else if (key == "iterations") {
        report_in >> last_pressure_iterations_;
      } else {
        std::string value;
        report_in >> value;
      }
    }
  }

  subtract_mean(pressure_correction_);
  apply_scalar_bc(pressure_correction_);
  return residual;
}

double Solver::solve_pressure_correction_hydea() {
  namespace fs = std::filesystem;
  last_pressure_iterations_ = 0;

  const fs::path solver_dir = pressure_solver_dir();
  fs::create_directories(solver_dir);

  const fs::path matrix_path = solver_dir / "matrix_triplets.txt";
  const fs::path rhs_path = solver_dir / "rhs.txt";
  const fs::path solution_path = solver_dir / "solution.txt";
  const fs::path report_path = solver_dir / "report.txt";
  const bool write_monitor_log =
      cfg_.petsc_pressure_log_every > 0 && ((current_step_index_ + 1) % cfg_.petsc_pressure_log_every == 0);
  std::ostringstream monitor_name;
  monitor_name << "residual_step_" << std::setw(6) << std::setfill('0') << (current_step_index_ + 1) << ".log";
  const fs::path monitor_log_path = solver_dir / monitor_name.str();

  const int n = cfg_.nx * cfg_.ny;
  std::vector<double> rhs_values(static_cast<std::size_t>(n), 0.0);
  std::size_t nnz = 0;

  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
      const bool west_open = cfg_.periodic_x || i > 0;
      const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
      const bool south_open = cfg_.periodic_y || j > 0;
      const int rhs_index = i * cfg_.ny + j;
      rhs_values[static_cast<std::size_t>(rhs_index)] = -divergence_cell(u_star_, v_star_, i, j) / cfg_.dt;
      nnz += 1;
      if (east_open) ++nnz;
      if (west_open) ++nnz;
      if (north_open) ++nnz;
      if (south_open) ++nnz;
    }
  }

  {
    std::ofstream matrix_out(matrix_path);
    if (!matrix_out) {
      throw std::runtime_error("cannot open HyDEA pressure matrix file: " + matrix_path.string());
    }
    matrix_out << n << " " << n << " " << nnz << "\n";
    matrix_out << std::setprecision(17);
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        const bool east_open = cfg_.periodic_x || i < cfg_.nx - 1;
        const bool west_open = cfg_.periodic_x || i > 0;
        const bool north_open = cfg_.periodic_y || j < cfg_.ny - 1;
        const bool south_open = cfg_.periodic_y || j > 0;
        const double ae = east_open ? 1.0 / (rho_u_face(rho_mid_, i + 1, j) * dx_ * dx_) : 0.0;
        const double aw = west_open ? 1.0 / (rho_u_face(rho_mid_, i, j) * dx_ * dx_) : 0.0;
        const double an = north_open ? 1.0 / (rho_v_face(rho_mid_, i, j + 1) * dy_ * dy_) : 0.0;
        const double as = south_open ? 1.0 / (rho_v_face(rho_mid_, i, j) * dy_ * dy_) : 0.0;
        const double ap = ae + aw + an + as;
        const int row = i * cfg_.ny + j;

        matrix_out << row << " " << row << " " << ap << "\n";
        if (east_open) {
          const int ie = cfg_.periodic_x && i == cfg_.nx - 1 ? 0 : i + 1;
          matrix_out << row << " " << (ie * cfg_.ny + j) << " " << -ae << "\n";
        }
        if (west_open) {
          const int iw = cfg_.periodic_x && i == 0 ? cfg_.nx - 1 : i - 1;
          matrix_out << row << " " << (iw * cfg_.ny + j) << " " << -aw << "\n";
        }
        if (north_open) {
          const int jn = cfg_.periodic_y && j == cfg_.ny - 1 ? 0 : j + 1;
          matrix_out << row << " " << (i * cfg_.ny + jn) << " " << -an << "\n";
        }
        if (south_open) {
          const int js = cfg_.periodic_y && j == 0 ? cfg_.ny - 1 : j - 1;
          matrix_out << row << " " << (i * cfg_.ny + js) << " " << -as << "\n";
        }
      }
    }
  }

  {
    std::ofstream rhs_out(rhs_path);
    if (!rhs_out) {
      throw std::runtime_error("cannot open HyDEA pressure rhs file: " + rhs_path.string());
    }
    rhs_out << n << "\n";
    rhs_out << std::setprecision(17);
    for (double value : rhs_values) {
      rhs_out << value << "\n";
    }
  }

  const fs::path script_path = cfg_.hydea_solver_script;
  const fs::path options_path = cfg_.hydea_solver_config;
  std::ostringstream command;
  command << "PETSC_DIR=/home/weiyy/petsc PETSC_ARCH=arch-linux-c-debug "
          << cfg_.petsc_python_executable << " " << script_path.string()
          << " --matrix " << matrix_path.string()
          << " --rhs " << rhs_path.string()
          << " --solution " << solution_path.string()
          << " --report " << report_path.string()
          << " --config " << options_path.string()
          << " --model-path " << cfg_.hydea_model_path
          << " --grid-nx " << cfg_.nx
          << " --grid-ny " << cfg_.ny;
  if (cfg_.verbose) {
    command << " --log-prefix \"[pressure step " << (current_step_index_ + 1) << " outer "
            << (current_coupling_iteration_ + 1) << "]\"";
  }
  if (write_monitor_log) {
    command << " --monitor-log " << monitor_log_path.string();
  }

  const int code = std::system(command.str().c_str());
  if (code != 0) {
    throw std::runtime_error("HyDEA pressure solve failed with exit code " + std::to_string(code));
  }

  {
    std::ifstream solution_in(solution_path);
    if (!solution_in) {
      throw std::runtime_error("cannot open HyDEA pressure solution file: " + solution_path.string());
    }
    int read_n = 0;
    solution_in >> read_n;
    if (read_n != n) {
      throw std::runtime_error("HyDEA pressure solution size mismatch");
    }
    for (int i = 0; i < cfg_.nx; ++i) {
      for (int j = 0; j < cfg_.ny; ++j) {
        solution_in >> pressure_correction_(i, j);
      }
    }
  }

  double residual = 0.0;
  {
    std::ifstream report_in(report_path);
    if (!report_in) {
      throw std::runtime_error("cannot open HyDEA pressure report file: " + report_path.string());
    }
    std::string key;
    while (report_in >> key) {
      if (key == "residual_norm") {
        report_in >> residual;
      } else if (key == "iterations") {
        report_in >> last_pressure_iterations_;
      } else {
        std::string value;
        report_in >> value;
      }
    }
  }

  subtract_mean(pressure_correction_);
  apply_scalar_bc(pressure_correction_);
  return residual;
}

double Solver::solve_pressure_correction() {
  const char *solver_name = "Jacobi";
  double residual = 0.0;
  if (cfg_.pressure_scheme == "petsc_pcg") {
    solver_name = "PETSc";
    residual = solve_pressure_correction_petsc();
  } else if (cfg_.pressure_scheme == "hydea") {
    solver_name = "HyDEA";
    residual = solve_pressure_correction_hydea();
  } else if (use_liu_pressure_split()) {
    solver_name = "LiuSplitICPCG";
    residual = solve_pressure_correction_liu_split_icpcg();
  } else if (cfg_.pressure_scheme == "icpcg") {
    solver_name = "ICPCG";
    residual = solve_pressure_correction_icpcg();
  } else {
    residual = solve_pressure_correction_jacobi();
  }
  if (cfg_.verbose) {
    std::cout << "[pressure step " << (current_step_index_ + 1) << " outer " << (current_coupling_iteration_ + 1)
              << "] [" << solver_name << "] done iterations=" << last_pressure_iterations_ << " residual="
              << std::scientific << std::setprecision(6) << residual << "\n";
  }
  return residual;
}

double Solver::periodic_boundary_speed_stat(const Field2D &u_state, const Field2D &v_state) const {
  double max_speed = 0.0;
  if (cfg_.periodic_x) {
    for (int j = 0; j < u_state.ny; ++j) {
      max_speed = std::max(max_speed, std::abs(u_state(0, j)));
      max_speed = std::max(max_speed, std::abs(u_state(cfg_.nx, j)));
    }
  }
  if (cfg_.periodic_y) {
    for (int i = 0; i < v_state.nx; ++i) {
      max_speed = std::max(max_speed, std::abs(v_state(i, 0)));
      max_speed = std::max(max_speed, std::abs(v_state(i, cfg_.ny)));
    }
  }
  return max_speed;
}

void Solver::apply_pressure_velocity_correction() {
  last_boundary_speed_pre_correction_ = periodic_boundary_speed_stat(u_star_, v_star_);

  Field2D pressure_extrapolated(cfg_.nx, cfg_.ny, cfg_.ghost, 0.0);
  const bool liu_split = use_liu_pressure_split();
  const double rho_ref = liu_split ? liu_split_reference_density() : 1.0;
  if (liu_split) {
    build_liu_split_pressure_extrapolation(pressure_extrapolated);
  }

  for (int i = 0; i < u_.nx; ++i) {
    for (int j = 0; j < u_.ny; ++j) {
      if (!cfg_.periodic_x && (i == 0 || i == cfg_.nx)) {
        u_(i, j) = 0.0;
      } else {
        // Liu et al. (2021), Eq. (26):
        // u^{n+1} = u* - dt [ (1/rho_ref) grad(p^{n+1/2}) + (1/rho_mid - 1/rho_ref) grad(p_ext) ]
        const double split_explicit = liu_split
                                          ? (1.0 / rho_u_face(rho_mid_, i, j) - 1.0 / rho_ref) *
                                                pressure_gradient_u_face(pressure_extrapolated, i, j)
                                          : 0.0;
        const double split_implicit =
            liu_split ? pressure_gradient_u_face(pressure_correction_, i, j) / rho_ref
                      : pressure_gradient_u_face(pressure_correction_, i, j) / rho_u_face(rho_mid_, i, j);
        u_(i, j) = u_star_(i, j) - cfg_.dt * (split_implicit + split_explicit);
      }
    }
  }

  for (int i = 0; i < v_.nx; ++i) {
    for (int j = 0; j < v_.ny; ++j) {
      if (!cfg_.periodic_y && (j == 0 || j == cfg_.ny)) {
        v_(i, j) = 0.0;
      } else {
        const double split_explicit = liu_split
                                          ? (1.0 / rho_v_face(rho_mid_, i, j) - 1.0 / rho_ref) *
                                                pressure_gradient_v_face(pressure_extrapolated, i, j)
                                          : 0.0;
        const double split_implicit =
            liu_split ? pressure_gradient_v_face(pressure_correction_, i, j) / rho_ref
                      : pressure_gradient_v_face(pressure_correction_, i, j) / rho_v_face(rho_mid_, i, j);
        v_(i, j) = v_star_(i, j) - cfg_.dt * (split_implicit + split_explicit);
      }
    }
  }
  apply_u_bc(u_);
  apply_v_bc(v_);
  last_boundary_speed_post_correction_ = periodic_boundary_speed_stat(u_, v_);

  // Ding 2007 Eq. (28)-(29):
  // pressure_correction_ here stores the projected pressure p^{n+1/2},
  // not an incremental delta_p.
  pressure_previous_step_ = pressure_;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      pressure_(i, j) = pressure_correction_(i, j);
    }
  }
  subtract_mean(pressure_);
  apply_scalar_bc(pressure_);
}

double Solver::field_diff_l2(const Field2D &a, const Field2D &b, int i_begin, int i_end, int j_begin, int j_end) const {
  double diff_sq = 0.0;
  double norm_sq = 0.0;
  for (int i = i_begin; i < i_end; ++i) {
    for (int j = j_begin; j < j_end; ++j) {
      diff_sq += square(a(i, j) - b(i, j));
      norm_sq += square(a(i, j));
    }
  }
  return std::sqrt(diff_sq / std::max(norm_sq, 1.0e-30));
}

double Solver::compute_coupling_residuals(const Field2D &c_old, const Field2D &u_old, const Field2D &v_old,
                                          const Field2D &p_old) const {
  const double rc = field_diff_l2(c_, c_old, 0, cfg_.nx, 0, cfg_.ny);
  const double ru = field_diff_l2(u_, u_old, 0, u_.nx, 0, u_.ny);
  const double rv = field_diff_l2(v_, v_old, 0, v_.nx, 0, v_.ny);
  const double rp = field_diff_l2(pressure_, p_old, 0, cfg_.nx, 0, cfg_.ny);
  return std::max(std::max(rc, ru), std::max(rv, rp));
}

bool Solver::advance_one_timestep(int step) {
  current_step_index_ = step;
  c_two_steps_back_ = c_previous_step_;
  c_previous_step_ = c_;
  rho_previous_step_ = rho_;
  eta_previous_step_ = eta_;
  u_previous_step_ = u_;
  v_previous_step_ = v_;

  double ch_residual = 0.0;
  double coupling_residual = 0.0;
  double pressure_residual = 0.0;
  double momentum_residual = 0.0;
  const int outer_iterations = 1;
  current_coupling_iteration_ = 0;

  // Ding 2007 §3:
  // (1) solve CH with u^n
  // (2) compute surface tension with 0.5*(C^n + C^{n+1})
  // (3) solve NS/projection once to obtain u^{n+1}
  ch_residual = solve_cahn_hilliard_semi_implicit(u_, v_, step);
  update_materials();
  update_midpoint_materials();
  update_surface_tension_force(c_previous_step_, c_);

  Field2D u_adv(u_.nx, u_.ny, u_.ghost, 0.0);
  Field2D v_adv(v_.nx, v_.ny, v_.ghost, 0.0);
  compute_momentum_fluxes(u_adv, v_adv);
  momentum_residual = solve_momentum_predictor(u_adv, v_adv, step);
  pressure_residual = solve_pressure_correction();
  apply_pressure_velocity_correction();

  update_chemical_potential(c_, mu_);
  last_coupling_iterations_ = outer_iterations;
  last_diag_ = compute_diagnostics();
  last_diag_.ch_inner_residual = ch_residual;
  last_diag_.ch_equation_residual = last_ch_equation_residual_;
  last_diag_.coupling_residual = coupling_residual;
  last_diag_.pressure_correction_residual = pressure_residual;
  last_diag_.momentum_residual = momentum_residual;
  return true;
}

double Solver::compute_mass(const Field2D &field) const {
  double sum = 0.0;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      sum += field(i, j) * dx_ * dy_;
    }
  }
  return sum;
}

double Solver::compute_free_energy() const {
  double energy = 0.0;
  const double alpha = 6.0 * std::sqrt(2.0);
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const double c = c_(i, j);
      const double bulk = 0.25 * c * c * square(1.0 - c) / cfg_.cn;
      const double grad_sq = square(grad_center_x(c_, i, j)) + square(grad_center_y(c_, i, j));
      energy += alpha * (bulk + 0.5 * cfg_.cn * grad_sq) * dx_ * dy_;
    }
  }
  return energy;
}

Diagnostics Solver::compute_diagnostics() const {
  Diagnostics diag;
  diag.mass = compute_mass(c_);
  diag.mass_drift = std::abs(diag.mass - initial_mass_);

  double div_sq = 0.0;
  double div_max = 0.0;
  double mu_max = 0.0;
  double vel_max = 0.0;
  double ke = 0.0;
  double rho_min = std::numeric_limits<double>::infinity();
  double rho_max = 0.0;
  double eta_min = std::numeric_limits<double>::infinity();
  double eta_max = 0.0;
  for (int i = 0; i < cfg_.nx; ++i) {
    for (int j = 0; j < cfg_.ny; ++j) {
      const double div = divergence_cell(u_, v_, i, j);
      const double uc = cell_centered_u(u_, i, j);
      const double vc = cell_centered_v(v_, i, j);
      div_sq += div * div;
      div_max = std::max(div_max, std::abs(div));
      mu_max = std::max(mu_max, std::abs(mu_(i, j)));
      vel_max = std::max(vel_max, std::sqrt(uc * uc + vc * vc));
      ke += 0.5 * rho_(i, j) * (uc * uc + vc * vc) * dx_ * dy_;
      rho_min = std::min(rho_min, rho_(i, j));
      rho_max = std::max(rho_max, rho_(i, j));
      eta_min = std::min(eta_min, eta_(i, j));
      eta_max = std::max(eta_max, eta_(i, j));
    }
  }

  diag.divergence_l2 = std::sqrt(div_sq / static_cast<double>(cfg_.nx * cfg_.ny));
  diag.max_divergence_after_correction = div_max;
  diag.max_abs_mu = mu_max;
  diag.max_velocity = vel_max;
  diag.kinetic_energy = ke;
  diag.total_free_energy = compute_free_energy();
  diag.ch_equation_residual = last_ch_equation_residual_;
  diag.boundary_speed_pre_correction = last_boundary_speed_pre_correction_;
  diag.boundary_speed_post_correction = last_boundary_speed_post_correction_;
  diag.rho_min = rho_min;
  diag.rho_max = rho_max;
  diag.eta_min = eta_min;
  diag.eta_max = eta_max;
  diag.coupling_iterations = last_coupling_iterations_;
  diag.pressure_iterations = last_pressure_iterations_;
  diag.momentum_iterations = last_momentum_iterations_;
  return diag;
}

void Solver::print_diagnostics(int step, const Diagnostics &diag) const {
  std::ostringstream out;
  out << std::fixed << std::setprecision(6)
      << "[step " << step << "] mass=" << diag.mass << " mass_drift=" << diag.mass_drift
      << " div_l2=" << diag.divergence_l2 << " div_max=" << diag.max_divergence_after_correction
      << " max|mu|=" << diag.max_abs_mu << " max|u|=" << diag.max_velocity;
  out << std::scientific << std::setprecision(3)
      << " ch_res=" << diag.ch_inner_residual << " ch_eq_res=" << diag.ch_equation_residual
      << " coupling_res=" << diag.coupling_residual << " p_corr_res=" << diag.pressure_correction_residual
      << " mom_res=" << diag.momentum_residual;
  out << std::fixed << std::setprecision(6)
      << " bc_pre=" << diag.boundary_speed_pre_correction
      << " bc_post=" << diag.boundary_speed_post_correction << " free_energy=" << diag.total_free_energy
      << " rho=[" << diag.rho_min << "," << diag.rho_max << "]"
      << " eta=[" << diag.eta_min << "," << diag.eta_max << "]"
      << " outer_it=" << diag.coupling_iterations
      << " p_it=" << diag.pressure_iterations
      << " mom_it=" << diag.momentum_iterations;
  std::cout << out.str() << "\n";
}

std::string Solver::case_output_dir() const {
  namespace fs = std::filesystem;
  return (fs::path(cfg_.output_dir) / cfg_.name).string();
}

std::string Solver::pressure_solver_dir() const {
  namespace fs = std::filesystem;
  return (fs::path(case_output_dir()) / "pressure_solver").string();
}

void Solver::write_visualization(int step) const {
  namespace fs = std::filesystem;
  const fs::path output_path = case_output_dir();
  fs::create_directories(output_path);

  std::ostringstream path;
  path << output_path.string() << "/" << cfg_.name << "_step_" << std::setw(6) << std::setfill('0') << step << ".vtk";
  std::ofstream out(path.str());
  if (!out) {
    throw std::runtime_error("cannot open visualization file: " + path.str());
  }

  out << "# vtk DataFile Version 3.0\n";
  out << "ding_nsch fields\n";
  out << "ASCII\n";
  out << "DATASET STRUCTURED_POINTS\n";
  out << "DIMENSIONS " << cfg_.nx << " " << cfg_.ny << " 1\n";
  out << "ORIGIN " << 0.5 * dx_ << " " << 0.5 * dy_ << " 0\n";
  out << "SPACING " << dx_ << " " << dy_ << " 1\n";
  out << "POINT_DATA " << cfg_.nx * cfg_.ny << "\n";

  out << "SCALARS phase_fraction double 1\n";
  out << "LOOKUP_TABLE default\n";
  for (int j = 0; j < cfg_.ny; ++j) {
    for (int i = 0; i < cfg_.nx; ++i) {
      out << c_(i, j) << "\n";
    }
  }

  out << "SCALARS pressure double 1\n";
  out << "LOOKUP_TABLE default\n";
  for (int j = 0; j < cfg_.ny; ++j) {
    for (int i = 0; i < cfg_.nx; ++i) {
      out << pressure_(i, j) << "\n";
    }
  }

  out << "SCALARS chemical_potential double 1\n";
  out << "LOOKUP_TABLE default\n";
  for (int j = 0; j < cfg_.ny; ++j) {
    for (int i = 0; i < cfg_.nx; ++i) {
      out << mu_(i, j) << "\n";
    }
  }

  out << "VECTORS velocity double\n";
  for (int j = 0; j < cfg_.ny; ++j) {
    for (int i = 0; i < cfg_.nx; ++i) {
      out << cell_centered_u(u_, i, j) << " " << cell_centered_v(v_, i, j) << " 0\n";
    }
  }

  write_pvd_index();
}

void Solver::write_pvd_index() const {
  namespace fs = std::filesystem;
  const fs::path output_path = case_output_dir();
  fs::create_directories(output_path);

  std::ofstream out((output_path / (cfg_.name + ".pvd")).string());
  if (!out) {
    throw std::runtime_error("cannot open PVD index file");
  }

  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out << "  <Collection>\n";

  auto write_frame = [&](int step) {
    std::ostringstream vtk_name;
    vtk_name << cfg_.name << "_step_" << std::setw(6) << std::setfill('0') << step << ".vtk";
    out << "    <DataSet timestep=\"" << std::fixed << std::setprecision(12) << step * cfg_.dt
        << "\" group=\"\" part=\"0\" file=\"" << vtk_name.str() << "\"/>\n";
  };

  write_frame(0);
  for (int step = 1; step <= cfg_.steps; ++step) {
    if (step % cfg_.write_every == 0 || step == cfg_.steps) {
      write_frame(step);
    }
  }

  out << "  </Collection>\n";
  out << "</VTKFile>\n";
}

void Solver::write_summary_csv() const {
  namespace fs = std::filesystem;
  const fs::path output_path = case_output_dir();
  fs::create_directories(output_path);
  std::ofstream out((output_path / "summary.csv").string());
  if (!out) {
    throw std::runtime_error("cannot open summary.csv");
  }
  out << "name,nx,ny,dt,steps,final_time,mass,mass_drift,divergence_l2,max_divergence,max_abs_mu,max_velocity,"
         "kinetic_energy,total_free_energy,ch_inner_residual,ch_equation_residual,coupling_residual,"
         "pressure_correction_residual,momentum_residual,boundary_speed_pre_correction,"
         "boundary_speed_post_correction,rho_min,rho_max,eta_min,eta_max,coupling_iterations,"
         "pressure_iterations,momentum_iterations\n";
  out << std::setprecision(17) << cfg_.name << "," << cfg_.nx << "," << cfg_.ny << "," << cfg_.dt << ","
      << cfg_.steps << "," << cfg_.steps * cfg_.dt << "," << last_diag_.mass << "," << last_diag_.mass_drift << ","
      << last_diag_.divergence_l2 << "," << last_diag_.max_divergence_after_correction << ","
      << last_diag_.max_abs_mu << "," << last_diag_.max_velocity << "," << last_diag_.kinetic_energy << ","
      << last_diag_.total_free_energy << "," << last_diag_.ch_inner_residual << ","
      << last_diag_.ch_equation_residual << "," << last_diag_.coupling_residual << ","
      << last_diag_.pressure_correction_residual << "," << last_diag_.momentum_residual << ","
      << last_diag_.boundary_speed_pre_correction << "," << last_diag_.boundary_speed_post_correction << ","
      << last_diag_.rho_min << "," << last_diag_.rho_max << "," << last_diag_.eta_min << "," << last_diag_.eta_max
      << "," << last_diag_.coupling_iterations << "," << last_diag_.pressure_iterations << ","
      << last_diag_.momentum_iterations << "\n";
}

void Solver::write_history_csv() const {
  namespace fs = std::filesystem;
  const fs::path output_path = case_output_dir();
  fs::create_directories(output_path);
  std::ofstream out((output_path / "history.csv").string());
  if (!out) {
    throw std::runtime_error("cannot open history.csv");
  }
  out << "step,time,mass,mass_drift,divergence_l2,max_divergence,max_abs_mu,max_velocity,kinetic_energy,"
         "total_free_energy,ch_inner_residual,ch_equation_residual,coupling_residual,pressure_correction_residual,"
         "momentum_residual,boundary_speed_pre_correction,boundary_speed_post_correction,rho_min,rho_max,eta_min,"
         "eta_max,coupling_iterations,pressure_iterations,momentum_iterations\n";
  out << std::setprecision(17);
  for (const HistoryEntry &entry : history_) {
    const Diagnostics &diag = entry.diag;
    out << entry.step << "," << entry.time << "," << diag.mass << "," << diag.mass_drift << "," << diag.divergence_l2
        << "," << diag.max_divergence_after_correction << "," << diag.max_abs_mu << "," << diag.max_velocity << ","
        << diag.kinetic_energy << "," << diag.total_free_energy << "," << diag.ch_inner_residual << ","
        << diag.ch_equation_residual << "," << diag.coupling_residual << "," << diag.pressure_correction_residual
        << "," << diag.momentum_residual << "," << diag.boundary_speed_pre_correction << ","
        << diag.boundary_speed_post_correction << "," << diag.rho_min << "," << diag.rho_max << "," << diag.eta_min
        << "," << diag.eta_max << "," << diag.coupling_iterations << "," << diag.pressure_iterations << ","
        << diag.momentum_iterations << "\n";
  }
}

void Solver::write_final_cell_fields_csv() const {
  namespace fs = std::filesystem;
  const fs::path output_path = case_output_dir();
  fs::create_directories(output_path);
  std::ofstream out((output_path / "final_cell_fields.csv").string());
  if (!out) {
    throw std::runtime_error("cannot open final_cell_fields.csv");
  }
  out << "i,j,x,y,c,rho,eta,pressure,chemical_potential,u,v,divergence\n";
  out << std::setprecision(17);
  for (int j = 0; j < cfg_.ny; ++j) {
    for (int i = 0; i < cfg_.nx; ++i) {
      const double x = (static_cast<double>(i) + 0.5) * dx_;
      const double y = (static_cast<double>(j) + 0.5) * dy_;
      out << i << "," << j << "," << x << "," << y << "," << c_(i, j) << "," << rho_(i, j) << "," << eta_(i, j)
          << "," << pressure_(i, j) << "," << mu_(i, j) << "," << cell_centered_u(u_, i, j) << ","
          << cell_centered_v(v_, i, j) << "," << divergence_cell(u_, v_, i, j) << "\n";
    }
  }
}

bool Solver::run() {
  initialize();
  last_diag_ = compute_diagnostics();
  history_.clear();
  history_.push_back({0, 0.0, last_diag_});
  if (cfg_.verbose) {
    print_diagnostics(0, last_diag_);
  }
  if (cfg_.write_vtk) {
    write_visualization(0);
  }

  for (int step = 1; step <= cfg_.steps; ++step) {
    if (!advance_one_timestep(step - 1)) {
      return false;
    }

    if (cfg_.verbose && (step % cfg_.output_every == 0 || step == cfg_.steps)) {
      print_diagnostics(step, last_diag_);
    }
    if (cfg_.write_vtk && (step % cfg_.write_every == 0 || step == cfg_.steps)) {
      write_visualization(step);
    }
    history_.push_back({step, static_cast<double>(step) * cfg_.dt, last_diag_});

    if (!std::isfinite(last_diag_.mass_drift) || !std::isfinite(last_diag_.divergence_l2) ||
        !std::isfinite(last_diag_.max_velocity) || !std::isfinite(last_diag_.max_abs_mu)) {
      std::cerr << "non-finite diagnostic detected\n";
      return false;
    }
  }

  const bool ok = last_diag_.mass_drift <= cfg_.check_mass_drift_max &&
                  last_diag_.divergence_l2 <= cfg_.check_divergence_max &&
                  last_diag_.max_abs_mu <= cfg_.check_mu_max &&
                  last_diag_.max_velocity <= cfg_.check_velocity_max;

  std::ostringstream summary;
  summary << std::fixed << std::setprecision(6)
          << "RESULT name=" << cfg_.name << " status=" << (ok ? "PASS" : "FAIL")
          << " mass_drift=" << last_diag_.mass_drift << " div_l2=" << last_diag_.divergence_l2
          << " max_mu=" << last_diag_.max_abs_mu << " max_u=" << last_diag_.max_velocity;
  summary << std::scientific << std::setprecision(3)
          << " ch_res=" << last_diag_.ch_inner_residual << " ch_eq_res=" << last_diag_.ch_equation_residual
          << " coupling_res=" << last_diag_.coupling_residual
          << " p_corr_res=" << last_diag_.pressure_correction_residual;
  summary << std::fixed << std::setprecision(6)
          << " bc_pre=" << last_diag_.boundary_speed_pre_correction
          << " bc_post=" << last_diag_.boundary_speed_post_correction
          << " outer_it=" << last_diag_.coupling_iterations
          << " p_it=" << last_diag_.pressure_iterations
          << " mom_it=" << last_diag_.momentum_iterations;
  write_summary_csv();
  write_history_csv();
  write_final_cell_fields_csv();
  std::cout << summary.str() << "\n";
  return ok;
}

} // namespace ding
