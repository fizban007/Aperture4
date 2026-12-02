#include "catch2/catch_test_macros.hpp"
#include "data/particle_data.h"
#include "framework/config.h"
#include "systems/data_exporter.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/policies/exec_policy_host.hpp"
#include "systems/ptc_updater.h"
#include "systems/policies/coord_policy_cartesian.hpp"
#include "systems/radiation/default_radiation_scheme.hpp"
#include "systems/radiative_transfer.h"

#include <array>
#include <cmath>
#include <csignal>

using namespace Aperture;

namespace {
using Conf = Config<2>;

void configure_grid() {
  auto& env = sim_env();
  env.reset();
  env.params().add("N", std::vector<int64_t>{12, 14});
  env.params().add("guard", std::vector<int64_t>{2, 2});
  env.params().add("size", std::vector<double>{std::log(4.), 2.4});
  env.params().add("lower", std::vector<double>{std::log(3.), 0.3});
  env.params().add("dt", 0.0125);
  env.params().add("bh_spin", 0.99);
}

struct signal_source : system_t {
  signal_source(int output, int rank) : output_step(output), signal_rank(rank) {}
  static std::string name() { return "signal_source"; }
  void update(double, uint32_t step) override {
    if (step == 1 && sim_env().get_rank() == signal_rank) std::raise(SIGUSR1);
    if (int(step) == output_step) sim_env().mark_output_step();
  }
  int output_step;
  int signal_rank;
};
}  // namespace

TEST_CASE("SIGUSR1 on one rank checkpoints at the first shared poll", "[stop_poll]") {
  auto& env = sim_env();
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  int last = 110, output = -1, expected = 100;
  SECTION("ordinary cadence") {}
  SECTION("actual output") { output = 7; expected = 8; }
  SECTION("final step") { last = 4; expected = 5; }
  env.reset();
  env.params().add("max_steps", int64_t(last));
  env.register_system<signal_source>(output, ranks - 1);
  int checkpoint = 0;
  env.register_force_snapshot([&](uint32_t step, double) {
    checkpoint = int(step);
    return true;
  });
  env.init();
  sim_environment_impl::s_stop_requested = 0;
  env.run();
  CHECK(checkpoint == (ranks == 1 ? 2 : expected));
  CHECK(env.get_step() == checkpoint);
  env.register_force_snapshot({});
  sim_environment_impl::s_stop_requested = 0;
}

TEST_CASE("2D KS log-radius motion resolves small geodesic steps at 100 horizons",
          "[gr2d][log1p]") {
  configure_grid();
  grid_ks_t<Conf> grid;
  coord_policy_gr_ks_sph<Conf> coordinates(grid);
  const Scalar r = 100 * (1 + std::sqrt(1 - grid.a * grid.a));
  const Scalar dt = 0.002;
  grid.inv_delta[0] = 1024;
  for (bool photon : {false, true}) {
    for (Scalar ur : {Scalar(-1), Scalar(1)}) {
      ptc_context<2, int32_t, uint32_t, Scalar> ctx{};
      index_t<2> pos(7, 8);
      ctx.x = {0.03125, 0.5, 0};
      ctx.p = {ur, 0, 2};
      vec_t<Scalar, 3> x(r, 1.3, 0);
      vec_t<double, 3> xd(r, x[1], 0), ud(ur, 0., 2.);
      gr_ks_geodesic_advance(double(grid.a), double(dt), xd, ud, photon);
      const double reference = std::log1p((xd[0] - r) / r);
      coordinates.move_ptc(grid, ctx, x, pos, dt, photon);
      const double actual = (ctx.dc[0] + double(ctx.new_x[0]) - ctx.x[0]) /
                            grid.inv_delta[0];
      CAPTURE(photon, ur, reference, actual);
      CHECK(std::abs(reference) > 1e-5);
      CHECK(std::abs(actual - reference) < 5e-12);
      if (sizeof(Scalar) == sizeof(float)) {
        const double old = std::log(x[0]) - std::log(r);
        CHECK(std::abs(old - reference) > 100 * std::abs(actual - reference));
      }
    }
  }
}

TEST_CASE("2D KS charged push, deposit and predictor-corrector parity",
          "[gr2d][parity]") {
  configure_grid();
  auto& env = sim_env();
  env.params().add("max_ptc_num", int64_t(16));
  env.params().add("sort_interval", int64_t(0));
  env.params().add("damping_length", int64_t(3));
  env.params().add("damping_length_horizon", int64_t(3));
  env.params().add("fld_output_interval", int64_t(2));
  env.params().add("rho_interval", int64_t(1));
  grid_ks_t<Conf> grid;
  env.register_system<ptc_updater<Conf, exec_policy_host, coord_policy_gr_ks_sph>>(grid);
  env.register_system<field_solver_mod<Conf, exec_policy_host, coord_policy_gr_ks_sph>>(grid);
  env.init();

  particle_data_t* ptc;
  vector_field<Conf> *E, *B, *dE, *dB, *J;
  scalar_field<Conf>* rho;
  env.get_data("particles", &ptc);
  env.get_data("E", &E);
  env.get_data("B", &B);
  env.get_data("Edelta", &dE);
  env.get_data("Bdelta", &dB);
  env.get_data("J", &J);
  env.get_data("Rho_total", &rho);
  for (auto f : {E, dE}) f->set_values([](int c, auto x, auto y, auto) {
    return 0.012 * (c + 1) * (x + y);
  });
  for (auto f : {B, dB}) f->set_values([](int c, auto x, auto y, auto) {
    return 0.027 * (c + 1) * (x - y);
  });
  const auto cell = Conf::idx(index_t<2>(6, 7), grid.extent()).linear;
  ptc_append(exec_tags::host{}, *ptc, {0.999, 0.3, 0.2}, {1.3, 0.1, 2},
             cell, 0.7, gen_ptc_type_flag(PtcType::electron));
  ptc_append(exec_tags::host{}, *ptc, {0.4, 0.2, 0.3}, {-0.8, 0.4, 1},
             cell, 1.2, gen_ptc_type_flag(PtcType::positron));
  for (int step = 0; step < 3; ++step) {
    J->assign(37);
    rho->assign(41);
    env.update();
  }
  REQUIRE(ptc->number() == 2);
  REQUIRE(ptc->cell[0] == Conf::idx(index_t<2>(7, 7), grid.extent()).linear);
  REQUIRE(ptc->cell[1] == cell);
  // Component norms include guard cells. Reference recorded with the same
  // three coupled steps on 5d617ece, before the fp32 radial increment fix.
  const auto norm = [](const auto& array) {
    double sum = 0;
    for (auto idx : array.indices()) sum += double(array[idx]) * array[idx];
    return std::sqrt(sum);
  };
  std::array<double, 12> observed{
      norm((*E)[0]), norm((*E)[1]), norm((*E)[2]),
      norm((*B)[0]), norm((*B)[1]), norm((*B)[2]),
      norm((*J)[0]), norm((*J)[1]), norm((*J)[2]), norm((*rho)[0]),
      ptc->x1[0], ptc->x1[1]};
  const std::array<double, 12> reference{
      0.689930606089, 1.38522761167, 1.90624470454,
      0.454562183088, 0.923167795672, 1.44546994731,
      0.00490368691509, 8.39883417497e-5, 0.000187155939275,
      0.00544057397479, 0.0163337811828, 0.355970025063};
  for (size_t i = 0; i < observed.size(); ++i) {
    CAPTURE(i, observed[i], reference[i]);
    CHECK(std::abs(observed[i] - reference[i]) <= 1e-4 * reference[i]);
  }
}

TEST_CASE("Export-time photon reduction contains each rank exactly once",
          "[.photon_map]") {
  using GridConf = Config<3>;
  auto& env = sim_env();
  int ranks = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  REQUIRE(ranks == 2);
  env.params().add("ranks", std::vector<int64_t>{2, 1, 1});
  env.params().add("N", std::vector<int64_t>{8, 4, 4});
  env.params().add("max_ph_num", int64_t(32));
  env.params().add("fld_output_interval", int64_t(2));
  env.params().add("ptc_output_interval", int64_t(0));
  env.params().add("downsample", int64_t(1));
  env.params().add("emit_photons", false);
  env.params().add("produce_pairs", false);
  domain_comm<GridConf, exec_policy_host> comm;
  grid_t<GridConf> grid(comm);
  env.register_data<particle_data_t>("particles", 1, MemType::host_only);
  env.register_data<rng_states_t<exec_tags::host>>("rng_states", 1);
  auto radiation = env.register_system<radiative_transfer<
      GridConf, exec_policy_host, coord_policy_cartesian, default_radiation_scheme>>(grid, &comm);
  auto exporter = env.register_system<data_exporter<GridConf, exec_policy_host>>(grid, &comm);
  env.init();
  photon_data_t* photons;
  multi_array_data<uint32_t, 3>* counts;
  env.get_data("photons", &photons);
  env.get_data("ph_number", &counts);
  REQUIRE(counts->gather_to_root);
  for (uint32_t step = 1; step <= 4; ++step) {
    photons->set_num(step + comm.rank());
    radiation->update(0.01, step);
    for (int rank = 0; rank < ranks; ++rank)
      CHECK((*counts)(rank, 0, 0) == (rank == comm.rank() ? step + rank : 0));
    exporter->update(0.01, step);
    if (comm.is_root()) {
      for (int rank = 0; rank < ranks; ++rank) {
        const bool gathered = step % 2 == 0;
        CHECK((*counts)(rank, 0, 0) == (gathered || rank == 0 ? step + rank : 0));
      }
    }
  }
}
