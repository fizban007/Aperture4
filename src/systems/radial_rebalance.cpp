#include "systems/radial_rebalance.h"
#include "core/typedefs_and_constants.h"
#include "framework/environment.h"
#include "utils/hdf_wrapper.h"
#include <algorithm>
#include <cmath>
#include <fmt/ranges.h>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace Aperture::detail {

std::vector<int>
radial_layout::metadata() const {
  return {nr, nth, gr, gt, int(cuts.size()) - 1, polar_ranks};
}

void
radial_layout::set_uniform(int ranks) {
  if (ranks <= 0 || nr % ranks)
    throw std::runtime_error(
        "Legacy radial partition does not divide the mesh");
  cuts.resize(ranks + 1);
  for (int i = 0; i <= ranks; ++i) cuts[i] = i * (nr / ranks);
}

radial_layout
snapshot_radial_layout(H5File& file, const radial_layout& reader,
                       int radial_ranks) {
  radial_layout writer = reader;
  const int ranks = radial_ranks * reader.polar_ranks;
  if (file.exists("radial_cuts")) {
    writer.cuts = file.read_vector<int>("radial_cuts");
    const auto meta = file.read_vector<int>("radial_layout");
    if (meta.size() != 6) throw std::runtime_error("Invalid radial_layout");
    writer.polar_ranks = meta[5];
    if (meta != writer.metadata() || meta[4] <= 0 || meta[5] <= 0 ||
        int64_t(meta[4]) * meta[5] != ranks || writer.nth % meta[5] ||
        writer.cuts.front() != 0 || writer.cuts.back() != writer.nr ||
        std::adjacent_find(writer.cuts.begin(), writer.cuts.end(),
                           std::greater_equal<int>()) != writer.cuts.end())
      throw std::runtime_error("Incompatible snapshot geometry or rank count");
  } else {
    int old[2] = {radial_ranks, reader.polar_ranks};
    if (sim_env().params().has("restart_ranks"))
      sim_env().params().get_array("restart_ranks", old);
    if (old[0] <= 0 || old[1] <= 0 || int64_t(old[0]) * old[1] != ranks ||
        writer.nth % old[1])
      throw std::runtime_error("Incompatible legacy restart_ranks");
    writer.set_uniform(old[0]);
    writer.polar_ranks = old[1];
  }
  for (const char* key : {"ptc_num", "ph_num"})
    if (file.exists(key) &&
        file.shape(key) != std::vector<hsize_t>{hsize_t(ranks)})
      throw std::runtime_error(
          "Changing the RNG rank count on restart is unsupported");
  return writer;
}

std::vector<int>
minimax_radial_cuts(const radial_layout& mesh, int ranks,
                    const std::vector<uint64_t>& hist, int ds, int inner,
                    int outer, double wc, double wp,
                    const std::vector<int>& faces, int min_width) {
  if (ds <= 0 || ranks <= 0 || mesh.nr <= 0 || mesh.nr % ds ||
      mesh.polar_ranks <= 0 || mesh.nth <= 0 || mesh.nth % mesh.polar_ranks ||
      hist.size() != size_t(mesh.nr) * mesh.polar_ranks || mesh.gr < 0 ||
      mesh.gt < 0 || !std::isfinite(wc) || !std::isfinite(wp) || wc < 0 ||
      wp < 0 || (wc == 0 && wp == 0))
    throw std::invalid_argument(
        "Invalid radial rebalance mesh or cost weights");

  const int height = mesh.nth / mesh.polar_ranks;
  const int n = mesh.nr / ds;
  const int64_t max_width =
      int64_t(UINT32_MAX / (height + 2LL * mesh.gt)) - 2LL * mesh.gr;
  if (faces.size() > 4 || !std::is_sorted(faces.begin(), faces.end()) ||
      std::adjacent_find(faces.begin(), faces.end()) != faces.end())
    throw std::invalid_argument(
        "Need at most four strictly increasing clock interfaces");
  for (int f : faces)
    if (f <= 0 || f >= mesh.nr || f % ds)
      throw std::invalid_argument(
          "Clock interface off the aligned interior mesh");
  std::vector<int> widths(ranks, std::max({1, mesh.gr, min_width}));
  widths.front() = std::max(widths.front(), inner);
  widths.back() = std::max(widths.back(), outer);
  for (auto& width : widths) width = 1 + (width - 1) / ds;
  if (height < mesh.gt || height % ds ||
      std::accumulate(widths.begin(), widths.end(), int64_t{0}) > n)
    throw std::invalid_argument(
        "No radial partition satisfies guard, downsample and sponge bounds");

  // Prefix marker counts at legal cuts, independently for each polar band.
  std::vector<std::vector<uint64_t>> prefix(mesh.polar_ranks,
                                            std::vector<uint64_t>(n + 1));
  for (int t = 0; t < mesh.polar_ranks; ++t) {
    auto begin = hist.begin() + size_t(t) * mesh.nr;
    for (int j = 0; j < n; ++j)
      prefix[t][j + 1] =
          std::accumulate(begin + j * ds, begin + (j + 1) * ds, prefix[t][j]);
  }
  auto cost = [&](int l, int r) {
    uint64_t peak = 0;
    for (const auto& p : prefix) peak = std::max(peak, p[r] - p[l]);
    return (long double)wc * ((r - l) * ds) * height + (long double)wp * peak;
  };

  // For each endpoint, feasible starts are an interval. Track all reachable
  // endpoints: taking only the longest feasible slab can starve a sponge.
  auto feasible = [&](long double limit, std::vector<int>* cuts) {
    std::vector<int> earliest(n + 1), previous(n + 1, -1), next(n + 1);
    int l = 0;
    int level = 0;
    for (int e = 1; e <= n; ++e) {
      if (level < int(faces.size()) && (e - 1) * ds == faces[level]) {
        l = e - 1;  // No slab may straddle a clock interface.
        ++level;
      }
      while (l < e && ((e - l) * ds > max_width ||
                       cost(l, e) > std::ldexp(limit, level)))
        ++l;
      earliest[e] = l;
    }
    previous[0] = 0;
    std::vector<std::vector<int>> parents;
    for (int width : widths) {
      int latest = -1;
      for (int e = 0; e <= n; ++e) {
        if (e >= width && previous[e - width] >= 0) latest = e - width;
        next[e] = latest >= earliest[e] ? latest : -1;
      }
      previous.swap(next);
      if (cuts) parents.push_back(previous);
    }
    if (previous[n] < 0) return false;
    if (cuts) {
      cuts->resize(ranks + 1);
      int e = n;
      for (int k = ranks; k > 0; --k) {
        (*cuts)[k] = e * ds;
        e = parents[k - 1][e];
      }
      (*cuts)[0] = 0;
    }
    return true;
  };
  long double low = 0, high = cost(0, n);
  if (!feasible(high, nullptr))
    throw std::invalid_argument(
        "No radial partition fits the local cell index");
  // Stop at adjacent representable costs, with a feasible upper endpoint.
  // There is no arbitrary floating-point tolerance in the minimax decision.
  while (true) {
    long double mid = low + (high - low) / 2;
    if (mid == low || mid == high) break;
    if (feasible(mid, nullptr))
      high = mid;
    else
      low = mid;
  }
  std::vector<int> cuts;
  feasible(high, &cuts);
  return cuts;
}

namespace {
void
census_pool(H5File& file, const char* counts, const char* cells,
            const radial_layout& writer, const radial_layout& dst,
            bool radial_fast, int rank, int ranks, std::vector<uint64_t>& hist,
            std::vector<uint64_t>& old_live) {
  if (!file.exists(counts) && !file.exists(cells)) return;
  if (!file.exists(counts) || !file.exists(cells))
    throw std::runtime_error(std::string("Incomplete snapshot pool: ") + cells);
  auto slots = file.read_vector<uint64_t>(counts);
  std::vector<uint64_t> offsets(ranks + 1);
  std::partial_sum(slots.begin(), slots.end(), offsets.begin() + 1);
  uint64_t total = offsets.back();
  if (!std::is_sorted(offsets.begin(), offsets.end()) ||
      file.shape(cells) != std::vector<hsize_t>{total})
    throw std::runtime_error(
        std::string("Invalid snapshot cell column length: ") + cells);

  // Split the file evenly by slot, regardless of how skewed the old ranks
  // were. Collective reads use identical round counts, including empty ranks.
  uint64_t base = total / ranks, extra = total % ranks;
  uint64_t first = rank * base + std::min<uint64_t>(rank, extra);
  uint64_t count = base + (uint64_t(rank) < extra);
  const uint64_t longest = base + (extra != 0);
  constexpr uint64_t chunk = 1u << 20;
  std::vector<uint32_t> buf(std::max<uint64_t>(1, std::min(count, chunk)));
  const int old_height = writer.nth / writer.polar_ranks;
  const int new_height = dst.nth / dst.polar_ranks;
  int ok = 1;
  for (uint64_t k = 0; k < longest; k += chunk) {
    uint64_t len = std::min(chunk, count - std::min(k, count));
    uint64_t pos = first + std::min(k, count);
    ok &= file.read_subset(buf.data(), buf.size(), cells, pos, len, 0);
    for (uint64_t i = 0; i < len;) {
      int owner =
          int(std::upper_bound(offsets.begin(), offsets.end(), pos + i) -
              offsets.begin() - 1);
      int ir = owner / writer.polar_ranks, it = owner % writer.polar_ranks;
      int width = writer.cuts[ir + 1] - writer.cuts[ir];
      uint64_t stride =
          radial_fast ? width + 2LL * writer.gr : old_height + 2LL * writer.gt;
      auto end = std::min(len, offsets[owner + 1] - pos);
      for (; i < end; ++i) {
        uint32_t c = buf[i];
        if (c == empty_cell) continue;
        int64_t x = int64_t(radial_fast ? c % stride : c / stride) - writer.gr;
        int64_t y = int64_t(radial_fast ? c / stride : c % stride) - writer.gt;
        if (x < 0 || x >= width || y < 0 || y >= old_height) {
          ok = 0;
          continue;
        }
        int polar = (it * old_height + y) / new_height;
        ++hist[size_t(polar) * dst.nr + writer.cuts[ir] + x];
        ++old_live[owner];
      }
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!ok)
    throw std::runtime_error(
        std::string("Failed census or non-owned cell in ") + cells);
}
}  // namespace

std::vector<int>
rebalance_snapshot(const std::string& path, const radial_layout& reader,
                   int ranks, bool radial_fast, const std::vector<int>& faces,
                   int min_width, std::vector<uint64_t>* global_census) {
  int rank, world;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  if (int64_t(ranks) * reader.polar_ranks != world || reader.polar_ranks <= 0 ||
      reader.nr <= 0 || reader.nth <= 0 || reader.gr < 0 || reader.gt < 0 ||
      reader.nth % reader.polar_ranks ||
      int64_t(reader.nr) * reader.polar_ranks > INT_MAX)
    throw std::invalid_argument("Automatic cuts need the full 2D MPI topology");
  auto start = MPI_Wtime();
  auto& params = sim_env().params();
  auto int_option = [&](const char* name, int fallback) {
    auto n = params.get_as<int64_t>(name, fallback);
    if (n < 0 || n > INT_MAX) throw std::invalid_argument(name);
    return int(n);
  };
  int ds = int_option("downsample", 1);
  int inner = int_option("damping_length_horizon", 20);
  int outer = int_option("damping_length", 20);
  double wc = params.get_as<double>("rebalance_cell_weight", 1.0);
  double wp = params.get_as<double>("rebalance_ptc_weight", 0.25);
  std::vector<uint64_t> hist(size_t(reader.nr) * reader.polar_ranks);
  std::vector<uint64_t> old_live(world);
  radial_layout writer;
  {
    H5File file(path, H5OpenMode::read_parallel);
    if (!file.is_valid())
      throw std::runtime_error("Cannot open restart census: " + path);
    writer = snapshot_radial_layout(file, reader, ranks);
    census_pool(file, "ptc_num", "particles_cell", writer, reader, radial_fast,
                rank, world, hist, old_live);
    census_pool(file, "ph_num", "photons_cell", writer, reader, radial_fast,
                rank, world, hist, old_live);
  }
  MPI_Allreduce(MPI_IN_PLACE, hist.data(), int(hist.size()), MPI_UINT64_T,
                MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, old_live.data(), world, MPI_UINT64_T, MPI_SUM,
                MPI_COMM_WORLD);
  auto cuts = minimax_radial_cuts(reader, ranks, hist, ds, inner, outer, wc, wp,
                                  faces, min_width);
  double elapsed = MPI_Wtime() - start;
  MPI_Reduce(rank == 0 ? MPI_IN_PLACE : &elapsed, &elapsed, 1, MPI_DOUBLE,
             MPI_MAX, 0, MPI_COMM_WORLD);
  if (!rank) {
    double old_max = 0, new_max = 0;
    for (int i = 0; i < world; ++i) {
      int ir = i / writer.polar_ranks;
      old_max = std::max(old_max, wc * (writer.cuts[ir + 1] - writer.cuts[ir]) *
                                          (writer.nth / writer.polar_ranks) +
                                      wp * old_live[i]);
      int r = i / reader.polar_ranks;
      auto row = hist.begin() + size_t(i % reader.polar_ranks) * reader.nr;
      uint64_t live =
          std::accumulate(row + cuts[r], row + cuts[r + 1], uint64_t{0});
      new_max = std::max(new_max, wc * (cuts[r + 1] - cuts[r]) *
                                          (reader.nth / reader.polar_ranks) +
                                      wp * live);
    }
    auto total = std::accumulate(old_live.begin(), old_live.end(), uint64_t{0});
    double mean = (wc * reader.nr * reader.nth + wp * total) / world;
    Logger::print_info("Auto radial_cuts = [{}]", fmt::join(cuts, ", "));
    Logger::print_info(
        "Radial restart census live={} old_peak={} new_peak={} old_max/mean={} "
        "new_max/mean={} elapsed_ms={:.3f}",
        total, old_max, new_max, mean ? old_max / mean : 0,
        mean ? new_max / mean : 0, elapsed * 1000);
  }
  if (!rank && !faces.empty()) {
    double peak = 0, sum = 0;
    for (int band = 0; band < reader.polar_ranks; ++band) {
      auto row = hist.begin() + size_t(band) * reader.nr;
      for (int r = 0; r < ranks; ++r) {
        auto count =
            std::accumulate(row + cuts[r], row + cuts[r + 1], uint64_t{0});
        int level = std::upper_bound(faces.begin(), faces.end(), cuts[r]) -
                    faces.begin();
        double work = std::ldexp(
            wc * (cuts[r + 1] - cuts[r]) * (reader.nth / reader.polar_ranks) +
                wp * count,
            -level);
        peak = std::max(peak, work);
        sum += work;
      }
    }
    Logger::print_info("Rate-weighted work per fine tick peak={} mean={}", peak,
                       sum / world);
  }
  if (global_census) *global_census = std::move(hist);
  return cuts;
}
}  // namespace Aperture::detail
