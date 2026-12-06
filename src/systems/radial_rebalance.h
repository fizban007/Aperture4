#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Aperture {
class H5File;
namespace detail {

// Cartesian MPI ranks have index radial * polar_ranks + polar.
struct radial_layout {
  std::vector<int> cuts;
  int nr, nth, gr, gt, polar_ranks;
  std::vector<int> metadata() const;
  void set_uniform(int ranks);
};

radial_layout snapshot_radial_layout(H5File& file, const radial_layout& reader,
                                     int radial_ranks);

// The flattened census is indexed by destination polar rank, then radial cell.
std::vector<int> minimax_radial_cuts(const radial_layout& mesh, int ranks,
                                     const std::vector<uint64_t>& histogram,
                                     int alignment, int inner, int outer,
                                     double cell_weight, double ptc_weight,
                                     const std::vector<int>& clock_faces = {},
                                     int min_width = 1);

std::vector<int> rebalance_snapshot(
    const std::string& path, const radial_layout& reader, int ranks,
    bool radial_fast, const std::vector<int>& clock_faces = {},
    int min_width = 1, std::vector<uint64_t>* global_census = nullptr);
}  // namespace detail
}  // namespace Aperture
