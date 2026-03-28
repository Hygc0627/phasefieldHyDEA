#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ding::phase1 {

enum class Location {
  cell,
  x_face,
  y_face,
};

enum class BoundaryCondition {
  periodic,
  no_slip,
  slip,
};

struct Grid2D {
  int nx = 0;
  int ny = 0;
  double lx = 1.0;
  double ly = 1.0;
  double dx = 1.0;
  double dy = 1.0;

  Grid2D() = default;
  Grid2D(int nx_in, int ny_in, double lx_in, double ly_in)
      : nx(nx_in), ny(ny_in), lx(lx_in), ly(ly_in), dx(lx_in / static_cast<double>(nx_in)),
        dy(ly_in / static_cast<double>(ny_in)) {
    if (nx <= 0 || ny <= 0) {
      throw std::runtime_error("grid dimensions must be positive");
    }
  }
};

struct BoundarySet {
  BoundaryCondition x = BoundaryCondition::periodic;
  BoundaryCondition y = BoundaryCondition::periodic;

  bool periodic_x() const { return x == BoundaryCondition::periodic; }
  bool periodic_y() const { return y == BoundaryCondition::periodic; }
};

template <Location L> class StaggeredField {
public:
  StaggeredField() = default;
  explicit StaggeredField(const Grid2D &grid, int ghost = 1, double value = 0.0)
      : ghost_(ghost), nx_(physical_nx(grid)), ny_(physical_ny(grid)),
        data_(static_cast<std::size_t>(nx_ + 2 * ghost_) * static_cast<std::size_t>(ny_ + 2 * ghost_), value) {}

  int nx() const { return nx_; }
  int ny() const { return ny_; }
  int ghost() const { return ghost_; }

  double &operator()(int i, int j) {
    return data_.at(index(i, j));
  }

  double operator()(int i, int j) const {
    return data_.at(index(i, j));
  }

  void fill(double value) { std::fill(data_.begin(), data_.end(), value); }

private:
  int ghost_ = 1;
  int nx_ = 0;
  int ny_ = 0;
  std::vector<double> data_;

  static int physical_nx(const Grid2D &grid) {
    if constexpr (L == Location::cell) {
      return grid.nx;
    }
    if constexpr (L == Location::x_face) {
      return grid.nx + 1;
    }
    return grid.nx;
  }

  static int physical_ny(const Grid2D &grid) {
    if constexpr (L == Location::cell) {
      return grid.ny;
    }
    if constexpr (L == Location::x_face) {
      return grid.ny;
    }
    return grid.ny + 1;
  }

  std::size_t index(int i, int j) const {
    const int ii = i + ghost_;
    const int jj = j + ghost_;
    const int stride = ny_ + 2 * ghost_;
    if (ii < 0 || ii >= nx_ + 2 * ghost_ || jj < 0 || jj >= ny_ + 2 * ghost_) {
      throw std::out_of_range("field index out of range");
    }
    return static_cast<std::size_t>(ii) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(jj);
  }
};

using ScalarField = StaggeredField<Location::cell>;
using UFaceField = StaggeredField<Location::x_face>;
using VFaceField = StaggeredField<Location::y_face>;

inline std::string boundary_condition_name(BoundaryCondition bc) {
  switch (bc) {
  case BoundaryCondition::periodic:
    return "periodic";
  case BoundaryCondition::no_slip:
    return "no_slip";
  case BoundaryCondition::slip:
    return "slip";
  }
  return "unknown";
}

} // namespace ding::phase1
