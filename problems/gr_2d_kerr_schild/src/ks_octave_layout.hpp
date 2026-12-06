// Neighbor clocks and aligned radial ownership for the independent KS patch
// driver.
#pragma once
#include "systems/radial_rebalance.h"

constexpr int pad = 14, collar = 3;
struct Layout {
  int rank, ranks, nr, nt, ratio, macro, low, high, start, stop, left, right,
      pleft, pright, sm, sort_interval;
  int neighbor[2];
  double lower, dx, h, density, bp;
  uint64_t initial_slots;
  std::vector<int> faces, cuts;
  bool active(int side, int tick) const {
    return neighbor[side] && tick % neighbor[side] == 0;
  }
  int neighbor_ratio(int side) const { return neighbor[side]; }
};

Layout
partition(const std::string& layout, const std::string& problem, int nr, int nt,
          int sm, int rank, int ranks) {
  auto& params = sim_env().params();
  bool tor = problem == "torus", nested = layout == "octaves";
  bool mixed = nested || layout == "split" || layout == "split_fixed";
  bool align = mixed || layout == "split_control";
  if (!align && layout != "uniform" && layout != "weighted")
    throw std::invalid_argument("unknown clock layout");
  if (nr < 2 * pad || nt < 16 || sm < 0 || collar + sm + 3 > pad)
    throw std::invalid_argument("invalid mesh or unsupported filter width");
  double lower = tor ? 0. : std::log(8.), extent = tor ? 4.5 : std::log(2.);
  if (tor && (params.has("lower") || params.has("size"))) {
    auto lower_xy = params.has("lower")
                        ? params.get_as<std::vector<double>>("lower")
                        : std::vector<double>{0., 0.};
    auto size_xy = params.has("size")
                       ? params.get_as<std::vector<double>>("size")
                       : std::vector<double>{4.5, M_PI};
    if (lower_xy.size() != 2 || size_xy.size() != 2 || lower_xy[1] != 0. ||
        std::abs(size_xy[1] - M_PI) > 1e-7 || !std::isfinite(lower_xy[0]) ||
        !std::isfinite(size_xy[0]) || size_xy[0] <= 0)
      throw std::invalid_argument("Clock driver needs a full polar KS mesh");
    lower = lower_xy[0];
    extent = size_xy[0];
  }
  double dx = extent / nr;
  int ds = params.get_as<int64_t>("downsample", 1);
  if (ds <= 0 || nr % ds || nt % ds)
    throw std::invalid_argument("invalid downsample");
  std::vector<int> faces;
  if (params.has("ks_octave_cells") && params.has("ks_octave_radii"))
    throw std::invalid_argument(
        "Specify either cells or radii for clock faces");
  if (params.has("ks_octave_cells")) {
    for (auto f : params.get_as<std::vector<int64_t>>("ks_octave_cells")) {
      if (f <= 0 || f >= nr)
        throw std::invalid_argument("clock cell outside mesh");
      faces.push_back(int(f));
    }
  } else if (params.has("ks_octave_radii")) {
    for (double r : params.get_as<std::vector<double>>("ks_octave_radii")) {
      if (!(r > std::exp(lower) && r < std::exp(lower + extent)))
        throw std::invalid_argument("clock radius outside mesh");
      faces.push_back(ds * std::lround((std::log(r) - lower) / (ds * dx)));
    }
  } else {
    faces = {nr / 2};
  }
  if (faces.size() > 4 || faces.empty() ||
      !std::is_sorted(faces.begin(), faces.end()) ||
      std::adjacent_find(faces.begin(), faces.end()) != faces.end())
    throw std::invalid_argument("Need 1 to 4 strictly increasing clock faces");
  for (int face : faces)
    if (face <= 0 || face >= nr || face % ds)
      throw std::invalid_argument("Clock face must be internal and aligned");
  auto level = [&](int i) {
    return int(std::upper_bound(faces.begin(), faces.end(), i) - faces.begin());
  };
  std::vector<int> rates = align ? faces : std::vector<int>{};
  // Count the quiet loader's two staggered sample positions. Work is
  // distributed across ranks; exploiting the monotone latitude support makes
  // setup O(Nr log Nt).
  std::vector<uint64_t> hist(nr);
  const auto orbit = torus();
  const auto restart = params.get_as<std::string>("ks_restart_snapshot", "");
  if (!restart.empty() && !tor)
    throw std::invalid_argument("Torus restart requires a torus problem");
  if (tor && restart.empty())
    for (int i = rank; i < nr; i += ranks)
      for (double f : {.25, .75}) {
        double r = std::exp(lower + (i + f) * dx);
        if (r < orbit.r_in) continue;
        // Use the exact integer bounds on both sides of the equator.
        auto inside = [&](int j) {
          return BL(r, M_PI * (j + 1 - f) / nt, orbit.lz).emin < orbit.emax;
        };
        int mid = nt / 2;
        if (!inside(mid) && !inside(mid - 1)) continue;
        if (!inside(mid)) --mid;
        int lo = 0, hi = mid;
        while (lo < hi) {
          int m = (lo + hi) / 2;
          if (inside(m))
            hi = m;
          else
            lo = m + 1;
        }
        int first = lo;
        lo = mid;
        hi = nt;
        while (lo + 1 < hi) {
          int m = (lo + hi) / 2;
          if (inside(m))
            lo = m;
          else
            hi = m;
        }
        hist[i] += uint64_t(lo + 1 - first) * 8;
      }
  MPI_Allreduce(MPI_IN_PLACE, hist.data(), nr, MPI_UINT64_T, MPI_SUM,
                MPI_COMM_WORLD);
  detail::radial_layout mesh{{}, nr, nt, 2, 2, 1};
  double wc = params.get_as<double>("rebalance_cell_weight", 1.);
  double wp = layout == "uniform" || layout == "split_fixed"
                  ? 0.
                  : params.get_as<double>("rebalance_ptc_weight", .25);
  std::vector<int> cuts;
  if (!restart.empty()) {
    cuts = detail::rebalance_snapshot(
        restart, mesh, ranks, std::is_same_v<Conf::idx_t, idx_col_major_t<2>>,
        rates, 2 * pad, &hist);
    if (!params.get_as<bool>("auto_rebalance_radial_cuts", false)) {
      H5File file(restart, H5OpenMode::read_parallel);
      auto saved = detail::snapshot_radial_layout(file, mesh, ranks);
      if (saved.polar_ranks == 1 &&
          std::includes(saved.cuts.begin(), saved.cuts.end(), rates.begin(),
                        rates.end()) &&
          std::all_of(saved.cuts.begin(), saved.cuts.end(),
                      [&](int n) { return n % ds == 0; }) &&
          std::adjacent_find(saved.cuts.begin(), saved.cuts.end(),
                             [](int x, int y) { return y - x < 2 * pad; }) ==
              saved.cuts.end())
        cuts = saved.cuts;
    }
  } else if (params.has("radial_cuts")) {
    auto saved = params.get_as<std::vector<int64_t>>("radial_cuts");
    if (saved.size() != size_t(ranks + 1) || saved.front() != 0 ||
        saved.back() != nr)
      throw std::invalid_argument("Wrong radial_cuts layout");
    for (int i = 0; i <= ranks; ++i) {
      if (saved[i] < 0 || saved[i] > nr || saved[i] % ds ||
          (i && saved[i] - saved[i - 1] < 2 * pad))
        throw std::invalid_argument("Illegal slab width or cut alignment");
      cuts.push_back(int(saved[i]));
    }
    for (int f : rates)
      if (!std::binary_search(cuts.begin(), cuts.end(), f))
        throw std::invalid_argument(
            "A radial cut is required at each clock face");
  } else {
    cuts = detail::minimax_radial_cuts(
        mesh, ranks, hist, ds, 2 * pad,
        std::max<int>(2 * pad, params.get_as<int64_t>("damping_length", 0)), wc,
        wp, rates, 2 * pad);
  }
  int lo = cuts[rank], hi = cuts[rank + 1];
  int base = lo - (rank ? pad : 0), stop = hi + (rank + 1 < ranks ? pad : 0);
  int left = 2 + lo - base, right = 2 + hi - base;
  auto stride = [&](int i) { return mixed ? 1 << level(i) : 1; };
  bool lc = align && std::binary_search(faces.begin(), faces.end(), lo);
  bool rc = align && std::binary_search(faces.begin(), faces.end(), hi);
  int pl = lo + (lc ? collar : 0), pr = hi + (rc ? collar : 0);
  auto count =
      std::accumulate(hist.begin() + pl, hist.begin() + pr, uint64_t(0));
  auto cadence = params.get_as<int64_t>("sort_interval", 20);
  if (cadence < 0 || cadence > INT_MAX)
    throw std::invalid_argument("Invalid local sort interval");
  int sort = int(cadence);
  if (params.has("ks_level_sort_intervals")) {
    auto intervals =
        params.get_as<std::vector<int64_t>>("ks_level_sort_intervals");
    if (intervals.size() != 1 + faces.size() ||
        std::any_of(intervals.begin(), intervals.end(),
                    [](int64_t n) { return n < 0 || n > INT_MAX; }))
      throw std::invalid_argument(
          "Expected a nonnegative sort interval per level");
    sort = intervals[mixed ? level(lo) : 0];
  }
  if (!rank)
    Logger::print_info("Patch cuts [{}]; temporal interfaces [{}]",
                       fmt::join(cuts, ", "), fmt::join(rates, ", "));
  return {rank,
          ranks,
          nr,
          nt,
          stride(lo),
          1 << faces.size(),
          lo,
          hi,
          base,
          stop,
          left,
          right,
          left + pl - lo,
          right + pr - hi,
          sm,
          sort,
          {rank ? stride(lo - 1) : 0, rank + 1 < ranks ? stride(hi) : 0},
          lower,
          dx,
          params.get_as<double>("patch_dt", tor ? .0012 : .0016),
          params.get_as<double>("torus_max_density", 20.95),
          params.get_as<double>("Bp", .0587437841858445),
          count,
          faces,
          cuts};
}
