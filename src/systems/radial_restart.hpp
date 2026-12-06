#pragma once

#include "core/typedefs_and_constants.h"
#include "systems/radial_rebalance.h"
#include "utils/hdf_wrapper.h"
#include "utils/mpi_helper.h"
#include <algorithm>
#include <climits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace Aperture::detail {

inline void
require_on_all(bool valid, const char* message) {
  int ok = valid;
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!ok) throw std::runtime_error(message);
}

// Read one old rank's contiguous HDF5 slice per current rank. Build the routing
// permutation once for the entire SoA, then exchange one occupied column at a
// time. Empty slots have no physical location and drop out during repartition.
template <class Conf, class PtcData>
void
read_radial_particles(H5File& file, const std::string& name, PtcData& pool,
                      size_t number, size_t offset, int rank,
                      const radial_layout& old, const radial_layout& dst,
                      const std::vector<int>& collar_faces = {},
                      int collar_width = 0, int predictor_width = 0) {
  int ranks = (dst.cuts.size() - 1) * dst.polar_ranks;
  require_on_all(number <= INT_MAX,
                 "Particle count exceeds MPI_Alltoallv limit");
  std::vector<uint32_t> cells(std::max(size_t(1), number));
  file.read_subset(cells.data(), number, name + "_cell", offset, number, 0);

  int ir = rank / old.polar_ranks, it = rank % old.polar_ranks;
  int old_width = old.cuts[ir + 1] - old.cuts[ir];
  int old_height = old.nth / old.polar_ranks;
  int height = dst.nth / dst.polar_ranks;
  extent_t<2> old_ext(old_width + 2 * old.gr, old_height + 2 * old.gt);
  std::vector<int> radial_owner(dst.nr);
  std::vector<extent_t<2>> extents;
  // Ordinary decomposition has zero predictor width. At a temporal seam
  // the finer rank owns the crossing collar in its predictor storage.
  std::vector<int> particle_cuts = dst.cuts;
  for (int face : collar_faces) {
    auto it = std::lower_bound(dst.cuts.begin(), dst.cuts.end(), face);
    if (it == dst.cuts.end() || *it != face || it == dst.cuts.begin() ||
        it + 1 == dst.cuts.end())
      throw std::invalid_argument("Missing interior particle clock face");
    particle_cuts[it - dst.cuts.begin()] += collar_width;
  }
  for (size_t r = 0; r + 1 < dst.cuts.size(); ++r) {
    std::fill(radial_owner.begin() + particle_cuts[r],
              radial_owner.begin() + particle_cuts[r + 1], r);
    int extra = ((r > 0) + (r + 2 < dst.cuts.size())) * predictor_width;
    extents.emplace_back(dst.cuts[r + 1] - dst.cuts[r] + 2 * dst.gr + extra,
                         height + 2 * dst.gt);
  }
  std::vector<int> owners(number, -1), send(ranks), recv(ranks);
  bool valid = true;
  for (size_t i = 0; i < number; ++i) {
    if (cells[i] == empty_cell) continue;
    auto pos = get_pos(Conf::idx(cells[i], old_ext), old_ext);
    int x = pos[0] - old.gr, y = pos[1] - old.gt;
    if (cells[i] >= old_ext.size() || x < 0 || x >= old_width || y < 0 ||
        y >= old_height) {
      valid = false;
      continue;
    }
    x += old.cuts[ir];
    y += it * old_height;
    int radial = radial_owner[x], polar = y / height;
    owners[i] = radial * dst.polar_ranks + polar;
    ++send[owners[i]];
    pos[0] = x - dst.cuts[radial] + dst.gr + (radial ? predictor_width : 0);
    pos[1] = y - polar * height + dst.gt;
    cells[i] = Conf::idx(pos, extents[radial]).linear;
  }
  require_on_all(
      valid,
      "Snapshot contains live particles outside their writer's owned mesh");
  MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT,
               MPI_COMM_WORLD);
  size_t incoming = std::accumulate(recv.begin(), recv.end(), size_t(0));
  require_on_all(
      incoming <= pool.size() && incoming <= INT_MAX,
      "Repartitioned particles exceed destination capacity or MPI count");
  std::vector<int> so(ranks), ro(ranks);
  std::partial_sum(send.begin(), send.end() - 1, so.begin() + 1);
  std::partial_sum(recv.begin(), recv.end() - 1, ro.begin() + 1);
  auto next = so;
  std::vector<int> order(so.back() + send.back());
  for (size_t i = 0; i < number; ++i)
    if (owners[i] >= 0) order[next[owners[i]]++] = i;
  std::vector<int>().swap(owners);

  visit_struct::for_each(
      static_cast<typename PtcData::base_type&>(pool),
      [&](const char* entry, auto& column) {
        using T = std::remove_pointer_t<decltype(column.host_ptr())>;
        std::vector<T> input;
        const T* source = nullptr;
        if constexpr (std::is_same_v<T, uint32_t>) {
          if (std::string(entry) == "cell") source = cells.data();
        }
        if (!source) {
          input.resize(std::max(number, size_t(1)));
          file.read_subset(input.data(), number, name + "_" + entry, offset,
                           number, 0);
          source = input.data();
        }
        std::vector<T> packed(std::max(order.size(), size_t(1)));
        for (size_t i = 0; i < order.size(); ++i) packed[i] = source[order[i]];
        std::vector<T> output(std::max(incoming, size_t(1)));
        auto type = MPI_Helper::get_mpi_datatype(T{});
        MPI_Alltoallv(packed.data(), send.data(), so.data(), type,
                      output.data(), recv.data(), ro.data(), type,
                      MPI_COMM_WORLD);
        column.copy_prefix_from_host(output.data(), incoming);
      });
  pool.set_num(incoming);
}
}  // namespace Aperture::detail
