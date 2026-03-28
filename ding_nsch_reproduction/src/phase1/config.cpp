#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <stdexcept>

namespace ding::phase1 {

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
  if (lower == "no_slip" || lower == "noslip" || lower == "wall") {
    return BoundaryCondition::no_slip;
  }
  if (lower == "slip") {
    return BoundaryCondition::slip;
  }
  throw std::runtime_error("unsupported boundary condition: " + value);
}

BenchmarkType parse_benchmark(const std::string &value) {
  const std::string lower = lower_copy(value);
  if (lower == "taylor_green") {
    return BenchmarkType::taylor_green;
  }
  if (lower == "poiseuille") {
    return BenchmarkType::poiseuille;
  }
  throw std::runtime_error("unsupported benchmark: " + value);
}

} // namespace

Phase1Config load_config(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open phase1 config: " + path);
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

  Phase1Config cfg;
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
  set_double("viscosity", cfg.viscosity);
  set_double("density", cfg.density);
  set_double("body_force_x", cfg.body_force_x);
  set_double("body_force_y", cfg.body_force_y);
  set_int("velocity_iterations", cfg.velocity_iterations);
  set_int("poisson_iterations", cfg.poisson_iterations);
  set_double("velocity_tolerance", cfg.velocity_tolerance);
  set_double("poisson_tolerance", cfg.poisson_tolerance);
  set_double("velocity_relaxation", cfg.velocity_relaxation);
  set_double("poisson_relaxation", cfg.poisson_relaxation);
  set_bool("write_final_fields", cfg.write_final_fields);
  set_bool("verbose", cfg.verbose);

  if (kv.count("benchmark") != 0) {
    cfg.benchmark = parse_benchmark(kv["benchmark"]);
  }
  if (kv.count("bc_x") != 0) {
    cfg.velocity_bc.x = parse_boundary(kv["bc_x"]);
  }
  if (kv.count("bc_y") != 0) {
    cfg.velocity_bc.y = parse_boundary(kv["bc_y"]);
  }

  return cfg;
}

std::string benchmark_name(BenchmarkType type) {
  switch (type) {
  case BenchmarkType::taylor_green:
    return "taylor_green";
  case BenchmarkType::poiseuille:
    return "poiseuille";
  }
  return "unknown";
}

} // namespace ding::phase1
