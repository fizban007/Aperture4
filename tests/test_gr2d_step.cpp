#include "catch2/catch_session.hpp"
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

int main(int argc, char** argv) {
  int result = Catch::Session().run(argc, argv);
  // A filtered test can initialize MPI without constructing a domain_comm.
  sim_environment::kill_instance();
  return result;
}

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

TEST_CASE("2D KS midpoint agrees with fixed five and an fp64 trajectory",
          "[gr2d][picard]") {
  const float a = 0.998f;
  const float horizon = 1 + std::sqrt(1 - a*a);
  float r = 12, theta = 1.5f, dt = 0.000125f;
  vec_t<float, 3> momentum(0.16f, 0.03f, 3.8f);
  SECTION("torus body") {}
  SECTION("infall at 1.2 horizons") { r = 1.2f*horizon; momentum = {-0.6f, 0.13f, 0.8f}; }
  SECTION("polar passage at theta 0.01") {
    r = 1.2f*horizon; theta = 0.01f;
    momentum = {-0.6f, -0.3f, 0.065f};
    dt = 0.0004f;
  }
  for (bool photon : {false, true}) {
    vec_t<float, 3> x(r, theta, 0), u = momentum, xf = x, uf = u;
    auto fixed_cse_x = x, fixed_cse_u = u;
    vec_t<double, 3> xd(r, theta, 0), ud(u[0], u[1], u[2]);
    int sum = 0, max_sweeps = 0;
    double err = 0, fixed_err = 0, mismatch = 0;
    for (int i = 0; i < 96; ++i) {
      auto step = gr_ks_geodesic_advance_2d(a, dt, x, u, photon, 1.e-6f);
      REQUIRE(gr_ks_geodesic_advance_2d(a, dt, fixed_cse_x, fixed_cse_u, photon, 0.f).sweeps == 5);
      gr_ks_geodesic_advance(a, dt, xf, uf, photon, 5);
      gr_ks_geodesic_advance(double(a), double(dt), xd, ud, photon, 5);
      REQUIRE(step.sweeps >= 2);
      REQUIRE(step.sweeps <= 5);
      max_sweeps = std::max(max_sweeps, step.sweeps);
      sum += step.sweeps;
      for (int k = 0; k < 3; ++k) {
        REQUIRE(std::isfinite(x[k]));
        REQUIRE(std::isfinite(u[k]));
        CHECK(std::abs(x[k] - fixed_cse_x[k]) < 3.e-6*(1 + std::abs(x[k])));
        CHECK(std::abs(u[k] - fixed_cse_u[k]) < 3.e-6*(1 + std::abs(u[k])));
        for (auto v : {std::array<double,3>{x[k], xf[k], xd[k]},
                       std::array<double,3>{u[k], uf[k], ud[k]}}) {
          const auto scale = 1.0 + std::abs(v[2]);
          err = std::max(err, std::abs(v[0]-v[2])/scale);
          fixed_err = std::max(fixed_err, std::abs(v[1]-v[2])/scale);
          mismatch = std::max(mismatch, std::abs(v[0]-v[1])/scale);
        }
      }
    }
    CAPTURE(r, theta, photon, sum, max_sweeps, err, fixed_err, mismatch);
    CHECK(u[2] == momentum[2]);
    if (photon) CHECK(err < 2.e-5);
    else CHECK(err <= 1.e-6);
    CHECK(mismatch < 5.e-6);
    if (r == 12) CHECK(sum <= 96 * (photon ? 3 : 2));
    if (theta == 0.01f) CHECK(max_sweeps == 5);
  }
}

TEST_CASE("Signed torus radial increments agree with fp64 under charge cancellation",
          "[gr2d][log1p]") {
  const float a = 0.998f, dt = 0.000125f;
  double old_sse = 0, new_sse = 0, signal = 0;
  int old_zero = 0;
  // Identical rounded input to all three evaluations. Pairing nearby momenta
  // isolates the small signed radial-current signal from the individual flux.
  for (int i = 0; i < 256; ++i) {
    const float r = 6.2f + 0.1f*i, th = 1.25f + 0.002f*i;
    std::array<double,3> sum{};
    for (int charge : {-1, 1}) {
      vec_t<float,3> x(r, th, 0), u(0.15f + 0.015f*charge, 0.02f, 3.7f);
      vec_t<double,3> xd(r, th, 0), ud(u[0], u[1], u[2]);
      float dr = gr_ks_geodesic_advance(a, dt, x, u);
      double dr64 = gr_ks_geodesic_advance(double(a), double(dt), xd, ud);
      sum[0] += charge * (std::log(x[0]) - std::log(r));
      sum[1] += charge * std::log1p(dr/r);
      sum[2] += charge * std::log1p(dr64/r);
    }
    old_zero += sum[0] == 0.0;
    old_sse += square(sum[0] - sum[2]);
    new_sse += square(sum[1] - sum[2]);
    signal += square(sum[2]);
  }
  CAPTURE(old_zero, std::sqrt(old_sse/signal), std::sqrt(new_sse/signal));
  CHECK(old_zero > 0);
  CHECK(old_sse > 0.01 * signal);
  CHECK(new_sse < 1.e-10 * signal);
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
  // Reference from the same three CPU steps using interpolator<bspline<1>, 2>
  // for both electromagnetic kicks. Field and current norms include guards.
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
      0.689930606097, 1.38522761131, 1.90624470454,
      0.454562183088, 0.923167795672, 1.44546994731,
      0.00490350628147, 8.41771719469e-5, 0.000187157398950,
      0.00544056489798, 0.0163340196013, 0.355969965458};
  for (size_t i = 0; i < observed.size(); ++i) {
    CAPTURE(i, observed[i], reference[i]);
    CHECK(std::abs(observed[i] - reference[i]) <= 1e-4 * reference[i]);
  }
}

namespace {
void check_guard_exchange(bool periodic) {
  auto& env = sim_env();
  env.reset();
  int ranks;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  REQUIRE(ranks == 2);
  env.params().add("ranks", std::vector<int64_t>{2, 1});
  env.params().add("periodic_boundary", std::vector<bool>{periodic, periodic});
  env.params().add("N", std::vector<int64_t>{16, 8});
  env.params().add("guard", std::vector<int64_t>{2, 2});
  env.params().add("ptc_buffer_size", int64_t(8));
  env.params().add("ph_buffer_size", int64_t(8));
  domain_comm<Conf, exec_policy_host> comm;
  grid_t<Conf> grid(comm);
  REQUIRE(grid.dims[0] == 12);
  REQUIRE(grid.dims[1] == 12);
  scalar_field<Conf> scalar(grid);
  vector_field<Conf> a(grid), b(grid), single(grid);
  const int rank = comm.rank();
  auto seed = [](int rank, int x, int y) { return Scalar(1000*rank + 20*y + x + 1); };
  for (bool add : {false, true}) {
    for (int x = 0; x < 12; ++x) for (int y = 0; y < 12; ++y) {
      scalar[0](x,y) = seed(rank,x,y);
      for (int c = 0; c < 3; ++c) {
        a[c](x,y) = (c+1)*seed(rank,x,y);
        b[c](x,y) = (c+4)*seed(rank,x,y);
        single[c](x,y) = a[c](x,y);
      }
    }
    if (add) {
      comm.send_add_guard_cells(scalar);
      comm.send_add_guard_cells(a);
      comm.send_add_guard_cells(b);
    } else {
      comm.send_guard_cells(scalar);
      comm.send_guard_cells(a,b);
      comm.send_guard_cells(single);
    }
    // The midpoint of each slab isolates the two independent 1D exchanges.
    for (int dim = 0; dim < 2; ++dim) for (int n = 0; n < 12; ++n) {
      auto value = [&](int owner, int i) {
        return dim == 0 ? seed(owner,i,5) : seed(owner,5,i);
      };
      auto want = value(rank,n);
      int peer = dim == 0 ? 1-rank : rank;
      bool left = dim == 0 ? periodic || rank == 1 : periodic;
      bool right = dim == 0 ? periodic || rank == 0 : periodic;
      if (add) {
        if (left && n >= 2 && n < 4) want += value(peer,n+8);
        if (right && n >= 8 && n < 10) want += value(peer,n-8);
      } else {
        if (left && n < 2) want = value(peer,n+8);
        if (right && n >= 10) want = value(peer,n-8);
      }
      const int x = dim == 0 ? n : 5, y = dim == 0 ? 5 : n;
      CAPTURE(add, dim, n, rank);
      CHECK(scalar[0](x,y) == want);
      for (int c = 0; c < 3; ++c) {
        CHECK(a[c](x,y) == (c+1)*want);
        CHECK(b[c](x,y) == (c+4)*want);
        if (!add) CHECK(single[c](x,y) == (c+1)*want);
      }
    }
  }
}

}  // namespace

TEST_CASE("Physical guard slabs with a single peer", "[.gr2d_halo_open]") {
  check_guard_exchange(false);
}

TEST_CASE("Periodic guard slabs with repeated and self neighbors", "[.gr2d_halo_periodic]") {
  check_guard_exchange(true);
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
