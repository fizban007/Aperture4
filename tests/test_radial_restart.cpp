#include "data/fields.h"
#include "data/particle_data.h"
#include "data/rng_states.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "systems/data_exporter.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/radial_rebalance.h"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

using namespace Aperture;
using Conf = Config<2>;
using Exec = exec_policy_dynamic<Conf>;

// Enumerate every legal three-slab partition of small two-band meshes. Include
// empty/skewed bands, non-integral costs, ties, and different sponge widths.
static bool
check_minimax() {
  const detail::radial_layout mesh{{}, 24, 16, 2, 2, 2};
  for (int sample = 0; sample < 64; ++sample) {
    std::vector<uint64_t> hist(mesh.nr * mesh.polar_ranks);
    uint32_t seed = 1 + sample;
    for (auto& n : hist) {
      seed = seed * 1664525u + 1013904223u;
      n = sample == 0 ? 0 : seed >> (24 + sample % 6);
    }
    const double wc = sample % 3 == 0 ? 0.0 : 0.125;
    const double wp = sample % 3 == 1 ? 0.0 : 0.3125;
    const int inner = 2 + sample % 5, outer = 2 + sample % 4;
    auto cuts =
        detail::minimax_radial_cuts(mesh, 3, hist, 2, inner, outer, wc, wp);
    auto peak = [&](int a, int b) {
      int ends[] = {0, a, b, mesh.nr};
      double max_work = 0;
      for (int t = 0; t < 2; ++t) {
        const auto p = hist.begin() + t * mesh.nr;
        for (int i = 0; i < 3; ++i) {
          int l = ends[i], r = ends[i + 1];
          auto count = std::accumulate(p + l, p + r, uint64_t{0});
          max_work = std::max(max_work, wc * 8 * (r - l) + wp * count);
        }
      }
      return max_work;
    };
    double best = std::numeric_limits<double>::infinity();
    for (int a = 2; a < mesh.nr; a += 2)
      for (int b = a + 2; b < mesh.nr; b += 2)
        if (a >= inner && mesh.nr - b >= outer)
          best = std::min(best, peak(a, b));
    if (cuts.size() != 4 || cuts.front() != 0 || cuts.back() != mesh.nr ||
        cuts[1] % 2 || cuts[2] % 2 || cuts[1] < inner ||
        cuts[2] - cuts[1] < 2 || mesh.nr - cuts[2] < outer ||
        peak(cuts[1], cuts[2]) != best)
      return false;
  }
  // Five temporal levels, one available rank per 4-column slab on the
  // finest-equivalent mesh. Integer marker totals exceed UINT32_MAX.
  detail::radial_layout mesh64{{}, 124, 8, 2, 2, 1};
  const uint64_t per_cell = 100000000;
  std::vector<uint64_t> large(mesh64.nr, per_cell);
  const auto nested = detail::minimax_radial_cuts(mesh64, 5, large, 2, 2, 2, 1,
                                                  .25, {4, 12, 28, 60}, 2);
  if (nested != std::vector<int>{0, 4, 12, 28, 60, 124}) return false;
  // With ten ranks the exact optimum divides each level in half. A
  // rate-blind partition or a truncated population picks different widths.
  return detail::minimax_radial_cuts(mesh64, 10, large, 2, 2, 2, 1, .25,
                                     {4, 12, 28, 60}, 2) ==
         std::vector<int>{0, 2, 4, 8, 12, 20, 28, 44, 60, 92, 124};
}

int
main(int argc, char** argv) {
  auto& env = sim_environment::instance(&argc, &argv, true);
  domain_comm<Conf, exec_policy_dynamic> comm;
  grid_t<Conf> grid(comm);
  auto field = env.register_data<scalar_field<Conf>>("scalar", grid,
                                                     MemType::host_device);
  auto ptc = env.register_data<particle_data_t>("particles", 4096,
                                                Exec::tmp_mem_type());
  auto ph =
      env.register_data<photon_data_t>("photons", 4096, Exec::tmp_mem_type());
  auto rng =
      env.register_data<rng_states_t<typename Exec::exec_tag>>("rng_states");
  for (auto& it : env.data_map()) it.second->include_in_snapshot(true);
  auto io = env.register_system<data_exporter<Conf, exec_policy_dynamic>>(
      grid, &comm);
  env.init();
  std::vector<int> expected;
  if (env.params().has("expected_fixture_cuts")) {
    auto cuts =
        env.params().get_as<std::vector<int64_t>>("expected_fixture_cuts");
    expected.assign(cuts.begin(), cuts.end());
  }
  bool valid = grid.radial_cuts() == expected;
  const auto input = env.params().get_as<std::string>("input_fixture", "");
  const auto output = env.params().get_as<std::string>("output_fixture", "");
  if (input.empty() && comm.rank() == 0) valid &= check_minimax();
  auto global = [&](int i, int j) {
    return (grid.offset[0] + i + 128) % 128 +
           128 * ((grid.offset[1] + j + 32) % 32);
  };
  auto local_cell = [&](int x, int y) {
    return uint32_t(grid.get_idx(x + grid.guard[0], y + grid.guard[1]).linear);
  };
  std::vector<uint64_t> words(4 * rng->size());
  for (size_t i = 0; i < words.size(); ++i)
    words[i] = (uint64_t(comm.rank() + 1) << 40) + i;
  if (input.empty()) {
    for (auto idx : (*field)[0].indices()) {
      auto p = idx.get_pos();
      (*field)[0][idx] = global(p[0] - grid.guard[0], p[1] - grid.guard[1]);
    }
    field->copy_to_device();
    std::memcpy(rng->states().host_ptr(), words.data(),
                words.size() * sizeof(uint64_t));
    rng->copy_to_device();
  } else {
    uint32_t step = 0;
    double time = 0;
    io->load_snapshot(input, step, time);
    env.finish_restart();
    valid &= step == 71 && time == 0.125;
    rng->copy_to_host();
    valid &= std::memcmp(rng->states().host_ptr(), words.data(),
                         words.size() * sizeof(uint64_t)) == 0;
    field->copy_to_host();
    for (auto idx : (*field)[0].indices()) {
      auto p = idx.get_pos();
      valid &= (*field)[0][idx] ==
               global(p[0] - grid.guard[0], p[1] - grid.guard[1]);
    }
  }
  auto check_pool = [&](auto& pool, int salt) {
    std::vector<uint32_t> cells;
    std::vector<int> keys;
    for (int j = 0; j < int(grid.N[1]); ++j)
      for (int i = 0; i < int(grid.N[0]); ++i) {
        int key = global(i, j);
        if ((key + salt) % 3 ||
            (salt == 2 && (key % 128 < 100 || key / 128 >= 16)))
          continue;
        keys.push_back(key);
        cells.push_back(local_cell(i, j));
      }
    bool holes =
        input.empty() || env.params().get_as<bool>("expect_holes", false);
    if (holes) {
      keys.push_back(0);
      cells.push_back(empty_cell);
      if (input.empty()) pool.set_num(cells.size());
    }
    valid &= cells.size() == pool.number();
    std::vector<uint32_t> actual_cells(pool.number());
    int col = 0;
    using Pool = std::decay_t<decltype(pool)>;
    visit_struct::for_each(
        static_cast<typename Pool::base_type&>(pool),
        [&](const char* name, auto& column) {
          using T = std::remove_pointer_t<decltype(column.host_ptr())>;
          std::vector<T> values(pool.number());
          if (input.empty()) {
            for (size_t i = 0; i < keys.size(); ++i)
              values[i] =
                  std::string(name) == "cell"
                      ? cells[i]
                      : T(keys[i] + 8192 * (salt + col)) +
                            (std::is_same_v<T, uint64_t> ? (1ull << 48) : 0);
            column.copy_prefix_from_host(values.data(), values.size());
          } else {
            pool.cell.copy_prefix_to_host(actual_cells.data(),
                                          actual_cells.size());
            column.copy_prefix_to_host(values.data(), values.size());
            for (size_t i = 0; i < values.size(); ++i) {
              if (actual_cells[i] == empty_cell && holes) {
                valid &= i + 1 == cells.size();
                if (std::string(name) != "cell")
                  valid &= values[i] ==
                           T(8192 * (salt + col)) +
                               (std::is_same_v<T, uint64_t> ? (1ull << 48) : 0);
                continue;
              }
              if (actual_cells[i] >= grid.size()) {
                valid = false;
                continue;
              }
              auto pos = get_pos(Conf::idx(actual_cells[i], grid.extent()),
                                 grid.extent());
              int key = global(pos[0] - grid.guard[0], pos[1] - grid.guard[1]);
              valid &= grid.is_in_bound(pos) && (key + salt) % 3 == 0;
              if (std::string(name) != "cell")
                valid &= values[i] ==
                         T(key + 8192 * (salt + col)) +
                             (std::is_same_v<T, uint64_t> ? (1ull << 48) : 0);
            }
          }
          ++col;
        });
    if (!input.empty()) {
      std::sort(actual_cells.begin(), actual_cells.end());
      std::sort(cells.begin(), cells.end());
      valid &= actual_cells == cells;
    }
  };
  check_pool(*ptc, 1);
  check_pool(*ph, 2);
  if (!output.empty()) valid &= io->write_snapshot(output, 71, 0.125);
  // Four edges and four corners, including periodic wrap. Annotate the
  // guard-cell packets with their global destination, then verify local IDs.
  std::vector<uint32_t> cells, flags;
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;
      int x = dx < 0 ? -1 : (dx > 0 ? int(grid.N[0]) : 3),
          y = dy < 0 ? -1 : (dy > 0 ? int(grid.N[1]) : 2);
      cells.push_back(local_cell(x, y));
      flags.push_back(global(x, y));
    }
  ptc->cell.copy_prefix_from_host(cells.data(), cells.size());
  ptc->flag.copy_prefix_from_host(flags.data(), flags.size());
  ptc->set_num(cells.size());
  comm.send_particles(*ptc, grid);
  cells.resize(ptc->number());
  flags.resize(ptc->number());
  ptc->cell.copy_prefix_to_host(cells.data(), cells.size());
  ptc->flag.copy_prefix_to_host(flags.data(), flags.size());
  int live = 0;
  for (size_t i = 0; i < cells.size(); ++i)
    if (cells[i] != empty_cell) {
      ++live;
      if (cells[i] >= grid.size()) {
        valid = false;
        continue;
      }
      auto p = get_pos(Conf::idx(cells[i], grid.extent()), grid.extent());
      valid &= grid.is_in_bound(p) &&
               flags[i] == global(p[0] - grid.guard[0], p[1] - grid.guard[1]);
    }
  for (const auto& invalid :
       std::vector<std::vector<int64_t>>{{0, 19, 56, 84, 128},
                                         {0, 4, 56, 84, 128},
                                         {0, 20, 56, 124, 128},
                                         {0, 20, 20, 84, 128},
                                         {0, 20, 56, 84, 124}}) {
    env.params().add("radial_cuts", invalid);
    try {
      grid_t<Conf> rejected(comm.domain_info());
      valid = false;
    } catch (const std::invalid_argument&) {
      // Each rank sees the same invalid global layout at setup.
    }
  }
  int ok = valid && live == 8;
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!comm.rank())
    std::cout << "Radial restart, guards, RNG, migration: " << ok << "\n";
  return ok ? 0 : 1;
}
