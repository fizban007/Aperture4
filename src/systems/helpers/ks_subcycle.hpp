#pragma once

#include "framework/environment.h"

#include <cmath>
#include <stdexcept>

namespace Aperture {

// Derive the same integer face on every rank, including copies in halo cells.
struct ks_subcycle_schedule {
  int ratio = 1, face = 0;
  double radius = 0;
};

template <class Grid>
ks_subcycle_schedule ks_subcycle_grid(const Grid& grid) {
  auto& params = sim_env().params();
  double r_split = 8.0, lower[2]{}, size[2]{};
  int ratio = 2, cells[2]{};
  params.get_value("ks_subcycle_ratio", ratio);
  params.get_value("r_split", r_split);
  params.get_array("lower", lower);
  params.get_array("size", size);
  params.get_array("N", cells);
  if (ratio != 1 && ratio != 2 && ratio != 4)
    throw std::invalid_argument("ks_subcycle_ratio must be 1, 2, or 4");
  if (!(size[0] > 0 && cells[0] > 1 && std::isfinite(r_split) && r_split > 0))
    throw std::invalid_argument("invalid radial subcycle grid or r_split");
  const double face = (std::log(r_split) - lower[0]) * cells[0] / size[0];
  if (!(face >= 0.5 && face < cells[0] - 0.5))
    throw std::invalid_argument("r_split must select an interior radial face");
  const int global = int(std::lround(face));
  return {ratio, global - grid.offset[0] + int(grid.guard[0]),
          std::exp(lower[0] + global * size[0] / cells[0])};
}

}  // namespace Aperture
