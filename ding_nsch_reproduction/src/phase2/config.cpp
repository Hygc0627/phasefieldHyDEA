#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <stdexcept>

namespace ding::phase2 {

namespace {

std::string trim(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

std::string lower_copy(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

bool parse_bool(const std::string &value) {
  const std::string lower = lower_copy(value);
  return lower == "1" || lower == "true" || lower == "yes" || lower == "on";
}

BoundaryCondition parse_boundary(const std::string &value) {
  const std::string lower = lower_copy(value);
  if (lower == "periodic") {
    return BoundaryCondition::periodic;
  }
  if (lower == "wall" || lower == "neumann" || lower == "zero_flux") {
    return BoundaryCondition::no_slip;
  }
  throw std::runtime_error("unsupported phase2 boundary condition: " + value);
}

InitialCondition parse_initial_condition(const std::string &value) {
  const std::string lower = lower_copy(value);
  if (lower == "flat_interface") {
    return InitialCondition::flat_interface;
  }
  if (lower == "perturbed_interface") {
    return InitialCondition::perturbed_interface;
  }
  throw std::runtime_error("unsupported initial condition: " + value);
}

VelocityFieldType parse_velocity_field(const std::string &value) {
  const std::string lower = lower_copy(value);
  if (lower == "zero") {
    return VelocityFieldType::zero;
  }
  if (lower == "uniform") {
    return VelocityFieldType::uniform;
  }
  throw std::runtime_error("unsupported velocity field: " + value);
}

} // namespace

Phase2Config load_config(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open phase2 config: " + path);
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

  Phase2Config cfg;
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
  set_string("output_root", cfg.output_root);
  set_int("nx", cfg.nx);
  set_int("ny", cfg.ny);
  set_int("steps", cfg.steps);
  set_int("output_every", cfg.output_every);
  set_double("dt", cfg.dt);
  set_double("lx", cfg.lx);
  set_double("ly", cfg.ly);
  set_double("pe", cfg.pe);
  set_double("cn", cfg.cn);
  set_double("stabilization_a1", cfg.stabilization_a1);
  set_double("stabilization_a2", cfg.stabilization_a2);
  set_int("ch_inner_iterations", cfg.ch_inner_iterations);
  set_double("ch_tolerance", cfg.ch_tolerance);
  set_bool("verbose", cfg.verbose);
  set_bool("write_final_fields", cfg.write_final_fields);
  set_bool("use_phase_clamp_debug_only", cfg.use_phase_clamp_debug_only);
  set_double("interface_center_y", cfg.interface_center_y);
  set_double("interface_amplitude", cfg.interface_amplitude);
  set_double("interface_wavenumber", cfg.interface_wavenumber);
  set_double("advect_u", cfg.advect_u);
  set_double("advect_v", cfg.advect_v);

  if (kv.count("bc_x") != 0) {
    cfg.scalar_bc.x = parse_boundary(kv["bc_x"]);
  }
  if (kv.count("bc_y") != 0) {
    cfg.scalar_bc.y = parse_boundary(kv["bc_y"]);
  }
  if (kv.count("initial_condition") != 0) {
    cfg.initial_condition = parse_initial_condition(kv["initial_condition"]);
  }
  if (kv.count("velocity_field") != 0) {
    cfg.velocity_field = parse_velocity_field(kv["velocity_field"]);
  }
  return cfg;
}

std::string initial_condition_name(InitialCondition type) {
  switch (type) {
  case InitialCondition::flat_interface:
    return "flat_interface";
  case InitialCondition::perturbed_interface:
    return "perturbed_interface";
  }
  return "unknown";
}

std::string velocity_field_name(VelocityFieldType type) {
  switch (type) {
  case VelocityFieldType::zero:
    return "zero";
  case VelocityFieldType::uniform:
    return "uniform";
  }
  return "unknown";
}

} // namespace ding::phase2
