#include "catch2/catch_test_macros.hpp"
#include "data/particle_data.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_updater.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

using namespace Aperture;

namespace {
using Conf = Config<2>;
using Solver = field_solver_mod<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>;
constexpr double dt = 0.006;
const double split = std::sqrt(128.0);

void configure(int ratio) {
  auto& env = sim_env();
  env.reset();
  auto& p = env.params();
  p.add("N", std::vector<int64_t>{96, 24});
  p.add("guard", std::vector<int64_t>{2, 2});
  p.add("lower", std::vector<double>{std::log(8.), 0.});
  p.add("size", std::vector<double>{std::log(2.), M_PI});
  p.add("dt", dt);
  p.add("bh_spin", 0.998);
  p.add("ks_subcycle", ratio != 0);
  p.add("ks_subcycle_ratio", int64_t(ratio));
  p.add("r_split", split);
  p.add("max_ptc_num", int64_t(16));
  p.add("max_ph_num", int64_t(1));
  p.add("sort_interval", int64_t(0));
  p.add("current_smoothing", int64_t(0));
  p.add("damping_length", int64_t(0));
  p.add("fld_output_interval", int64_t(100000));
  p.add("rho_interval", int64_t(1));
  p.add("q_e", 1.0);
  p.add("ptc_buffer_size", int64_t(32));
  p.add("ph_buffer_size", int64_t(1));
}

template <typename F>
F& field(const char* name) {
  F* f;
  sim_env().get_data(name, &f);
  return *f;
}

struct trace {
  std::vector<double> probe, transmitted;
};

// Launch an outgoing poloidal-B / toroidal-D packet. KS curvature and the
// discrete IC itself can backscatter, so subtract the identical uniform trace.
trace wave(int ratio) {
  configure(ratio);
  auto& env = sim_env();
  grid_ks_t<Conf> grid;
  auto solver = env.register_system<Solver>(grid);
  env.init();
  auto& b = field<vector_field<Conf>>("Bdelta");
  auto& d = field<vector_field<Conf>>("Edelta");
  auto pulse = [](double x) {
    double r = std::exp(x);
    return std::exp(-0.5 * square((r - 10.4) / 0.16)) / r;
  };
  d.set_values(2, [&](auto x, auto, auto) { return pulse(x); });
  b.set_values(1, [&](auto x, auto th, auto) { return -pulse(x) * std::sin(th); });
  auto idx = [&](double r) {
    const int i = grid.guard[0] + int(std::lround(std::log(r / 8.0) / grid.delta[0]));
    return Conf::idx(index_t<2>(i, grid.guard[1] + 12), grid.extent());
  };
  auto before = idx(10.7), after = idx(12.0);
  trace result;
  for (int step = 0; step < 680; ++step) {
    solver->update(dt, step);
    if (step % 4 == 3) {
      d[2].copy_to_host();
      result.probe.push_back(d[2][before]);
      result.transmitted.push_back(d[2][after]);
    }
  }
  return result;
}
}  // namespace

TEST_CASE("KS split preserves both discrete constraints on counterstreaming crossings",
          "[subcycle][crossing]") {
  sim_env();
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  REQUIRE((ranks == 1 || ranks == 2));
  std::unique_ptr<domain_comm<Conf, exec_policy_dynamic>> comm;
  for (int ratio : {1, 2, 4}) {
    configure(ratio);
    auto& env = sim_env();
    env.params().add("ks_subcycle_orbits", true);
    env.params().add("ranks", std::vector<int64_t>{ranks, 1});
    if (ranks > 1 && !comm)
      comm = std::make_unique<domain_comm<Conf, exec_policy_dynamic>>();
    auto local = comm ? std::make_unique<grid_ks_t<Conf>>(*comm)
                      : std::make_unique<grid_ks_t<Conf>>();
    auto& grid = *local;
    env.register_system<ptc_updater<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(grid, comm.get());
    auto solver = env.register_system<Solver>(grid, comm.get());
    env.init();
    auto& particles = field<particle_data_t>("particles");
    auto& div_b = field<scalar_field<Conf>>("divB");
    auto& div_d = field<scalar_field<Conf>>("divE");
    auto& rho = field<scalar_field<Conf>>("Rho_total");
    const int face = int(grid.guard[0]) + 48 - grid.offset[0], j = grid.guard[1] + 11;
    auto cell = [&](int i, int k) { return Conf::idx(index_t<2>(i, k), grid.extent()); };
    // Each pair is initially colocated and neutral, hence D=B=0 solves both
    // constraints. Opposite radial momenta then drive current across the seam.
    for (int side : {-1, 1}) {
      const int i = face + (side < 0 ? -1 : 0);
      if (i < int(grid.guard[0]) || i >= int(grid.guard[0] + grid.N[0])) continue;
      const auto c = cell(i, j + side);
      for (int sign : {-1, 1})
        ptc_append(exec_tags::dynamic{}, particles, {side < 0 ? 0.995 : 0.005, 0.4, 0},
                   {double(sign)*3., 0.2, 1.}, c.linear, 1.0,
                   gen_ptc_type_flag(sign < 0 ? PtcType::electron : PtcType::positron));
    }
    // A second neutral pair in the coarse interior crosses an ordinary cell
    // face on a dense orbit. Its per-tick Gauss residual is tested as well.
    const int bulk = face + 12;
    if (bulk >= int(grid.guard[0]) && bulk < int(grid.guard[0] + grid.N[0]))
      for (int sign : {-1, 1})
        ptc_append(exec_tags::dynamic{}, particles, {0.995, 0.6, 0},
                   {double(sign)*3., 0.2, 1.}, cell(bulk,j).linear, 1.0,
                   gen_ptc_type_flag(sign < 0 ? PtcType::electron : PtcType::positron));
    double worst_g = 0, worst_b = 0, signal = 0;
    for (int step = 0; step < 16; ++step) {
      env.update();
      solver->compute_divs_e_b();
      for (auto f : {&div_b, &div_d, &rho}) f->copy_to_host();
      for (int i = face-3; i <= bulk+3; ++i) {
        if (i < int(grid.guard[0]) || i >= int(grid.guard[0] + grid.N[0])) continue;
        for (int k = j-3; k <= j+3; ++k) {
          auto c = cell(i,k);
          double charge = rho[0][c], g = double(div_d[0][c]) - charge, b = div_b[0][c];
          REQUIRE(std::isfinite(g));
          REQUIRE(std::isfinite(b));
          signal = std::max(signal, std::abs(charge));
          worst_g = std::max(worst_g, std::abs(g));
          worst_b = std::max(worst_b, std::abs(b));
        }
      }
    }
    std::vector<uint32_t> cells(particles.number());
    particles.cell.copy_prefix_to_host(cells.data(), cells.size());
    int counts[4]{};
    for (size_t n = 0; n < particles.number(); ++n) {
      if (cells[n] == empty_cell) continue;
      ++counts[0];
      const auto pos = Conf::idx_t(cells[n], grid.extent()).get_pos();
      if (pos[1] == j-1 && pos[0] >= face) ++counts[1];
      if (pos[1] == j+1 && pos[0] < face) ++counts[2];
      if (pos[1] == j && pos[0] > bulk) ++counts[3];
    }
    MPI_Allreduce(MPI_IN_PLACE, counts, 4, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(counts[0] == 6);
    for (int k = 1; k <= 3; ++k) CHECK(counts[k] == 1);
    MPI_Allreduce(MPI_IN_PLACE, &worst_g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &worst_b, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &signal, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::cout << "crossing ratio=" << ratio << " maxG=" << worst_g
              << " maxDivB=" << worst_b << " peakRho=" << signal << '\n';
    REQUIRE(signal > 0);
    CHECK(worst_g < 1.e-5 * signal);
    CHECK(worst_b < 1.e-5 * signal);
  }
}

TEST_CASE("Coarse KS orbit lands on its Boris/geodesic endpoint", "[subcycle][orbit]") {
  auto endpoint = [](int ratio, bool dense) {
    configure(ratio);
    auto& env = sim_env();
    env.params().add("ks_subcycle_orbits", dense);
    grid_ks_t<Conf> grid;
    auto updater = env.register_system<ptc_updater<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(grid);
    env.register_system<Solver>(grid);
    env.init();
    auto& e = field<vector_field<Conf>>("E");
    auto& b = field<vector_field<Conf>>("B");
    e.set_values(0, [](auto, auto, auto) { return 0.02; });
    b.set_values(1, [](auto, auto, auto) { return 0.1; });
    auto& particles = field<particle_data_t>("particles");
    auto c = Conf::idx(index_t<2>(64, 14), grid.extent());
    ptc_append(exec_tags::dynamic{}, particles, {0.995, 0.3, 0.2}, {3., 0.2, 1.},
               c.linear, 1., gen_ptc_type_flag(PtcType::electron));
    const int steps = dense ? ratio : 1;
    for (int step = 0; step < steps; ++step)
      updater->update_particles(dense ? dt : ratio*dt, step, 0, particles.number());
    uint32_t cell;
    particles.cell.copy_prefix_to_host(&cell, 1);
    std::array<double,8> result{double(cell)};
    size_t k = 1;
    for (const auto* f : {&particles.x1, &particles.x2, &particles.x3, &particles.p1,
                          &particles.p2, &particles.p3, &particles.E}) {
      Scalar value;
      f->copy_prefix_to_host(&value, 1);
      result[k++] = value;
    }
    return result;
  };
  for (int ratio : {2,4}) {
    const auto coarse = endpoint(ratio, false);
    const auto dense = endpoint(ratio, true);
    for (int k = 0; k < 7; ++k) CHECK(dense[k] == coarse[k]);
    CHECK(std::abs(dense[7] - coarse[7]) < 2.e-6 * coarse[7]);
  }
}

TEST_CASE("Inner KS cells retain the stock predictor before a signal can reach the split",
          "[subcycle][inner]") {
  auto interior = [](int ratio) {
    configure(ratio);
    auto& env = sim_env();
    env.params().add("use_implicit", true);
    grid_ks_t<Conf> grid;
    auto solver = env.register_system<Solver>(grid);
    env.init();
    auto& b = field<vector_field<Conf>>("Bdelta");
    auto& d = field<vector_field<Conf>>("Edelta");
    d.set_values(2, [](auto x, auto th, auto) {
      const double r = std::exp(x);
      return r > 9 && r < 9.4 ? 0.01 * std::sin(th) : 0.;
    });
    for (int step = 0; step < 4; ++step) solver->update(dt, step);
    std::vector<Scalar> result;
    for (auto f : {&b, &d}) {
      f->copy_to_host();
      for (int c = 0; c < 3; ++c)
        for (int i = 8; i < 26; ++i)
          result.push_back((*f)[c][Conf::idx(index_t<2>(i,14),grid.extent())]);
    }
    return result;
  };
  CHECK(interior(4) == interior(0));
}

TEST_CASE("KS pulse transmitted through the temporal interface has small added reflection",
          "[subcycle][wave]") {
  const auto control = wave(1);
  for (int ratio : {2, 4}) {
    const auto run = wave(ratio);
    double incident = 0, transmitted = 0, reflected = 0, transmission_error = 0;
    for (size_t k = 0; k < run.probe.size(); ++k) {
      double time = 4*dt*(k+1);
      REQUIRE(std::isfinite(run.probe[k]));
      REQUIRE(std::isfinite(run.transmitted[k]));
      if (time < 1.3) incident = std::max(incident, std::abs(control.probe[k]));
      if (time > 1.6)
        reflected = std::max(reflected, std::abs(run.probe[k] - control.probe[k]));
      transmitted = std::max(transmitted, std::abs(control.transmitted[k]));
      transmission_error = std::max(transmission_error,
                                    std::abs(run.transmitted[k] - control.transmitted[k]));
    }
    REQUIRE(incident > 0.06);
    REQUIRE(transmitted > 0.5 * incident);
    std::cout << "wave ratio=" << ratio << " incident=" << incident
              << " reflected/incident=" << reflected/incident
              << " transmitted delta/peak=" << transmission_error/transmitted << '\n';
    CHECK(reflected/incident < 0.01);
    CHECK(transmission_error/transmitted < 0.015);
  }
}
