#include "../problems/gr_2d_kerr_schild/src/injector.h"
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "framework/config.h"
#include "systems/policies/coord_policy_cartesian.hpp"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include "systems/policies/exec_policy_host.hpp"
#include "systems/ptc_updater.h"
#include "systems/vlasov_solver.h"

using namespace Aperture;

namespace {
using Conf = Config<2>;
using Updater = ptc_updater<Conf, exec_policy_host, coord_policy_gr_ks_sph>;

template <class Base>
struct SpeciesTables : Base {
  using Base::Base;
  using Base::m_charges;
  using Base::m_masses;
};

void
configure(bool ion_units) {
  sim_env().reset();
  auto& p = sim_env().params();
  p.add("N", std::vector<int64_t>{16, 16});
  p.add("guard", std::vector<int64_t>{2, 2});
  p.add("size", std::vector<double>{std::log(5.), 2.4});
  p.add("lower", std::vector<double>{0., 0.3});
  p.add("dt", 0.001);
  p.add("bh_spin", 0.99);
  p.add("q_e", 2.0);
  p.add("ion_mass", 8.0);
  p.add("normalize_to_ion_mass", ion_units);
  p.add("num_species", int64_t(3));
  p.add("max_ptc_num", int64_t(8192));
  p.add("damping_length", int64_t(2));
  p.add("damping_length_horizon", int64_t(2));
}

template <typename T>
T&
data(const char* name) {
  T* ptr = nullptr;
  sim_env().get_data(name, &ptr);
  return *ptr;
}

struct FloorGrid {
  grid_ks_t<Conf> grid;
  Updater& updater;
  bh_injector<Conf>& injector;
  FloorGrid()
      : updater(*sim_env().register_system<Updater>(grid)),
        injector(*sim_env().register_system<bh_injector<Conf>>(grid)) {
    sim_env().init();
  }
};
}  // namespace

TEST_CASE("PIC and Vlasov use the same physical species scales", "[ion_mass]") {
  using One = Config<1>;
  using PIC =
      SpeciesTables<ptc_updater<One, exec_policy_host, coord_policy_cartesian>>;
  using Vlasov = SpeciesTables<
      vlasov_solver<One, 1, exec_policy_host, coord_policy_cartesian>>;
  for (int mode : {-1, 0, 1}) {
    sim_env().reset();
    auto& p = sim_env().params();
    p.add("N", std::vector<int64_t>{8});
    p.add("guard", std::vector<int64_t>{2});
    p.add("lower", std::vector<double>{0});
    p.add("size", std::vector<double>{1});
    p.add("momentum_ext", std::vector<int64_t>{8});
    p.add("momentum_lower", std::vector<double>{-1});
    p.add("momentum_upper", std::vector<double>{1});
    p.add("q_e", 2.5);
    p.add("ion_mass", 8.0);
    if (mode >= 0) p.add("normalize_to_ion_mass", mode == 1);
    grid_t<One> grid;
    PIC pic(grid);
    Vlasov vlasov(grid);
    for (int sp = 0; sp < 3; ++sp) {
      auto mass =
          sp == 2 ? (mode == 1 ? 2.5 : 20.) : (mode == 1 ? 0.3125 : 2.5);
      CHECK(pic.m_masses[sp] == mass);
      CHECK(vlasov.m_masses[sp] == mass);
      CHECK(pic.m_charges[sp] == (sp == 0 ? -2.5 : 2.5));
      CHECK(vlasov.m_charges[sp] == pic.m_charges[sp]);
    }
    p.add("ion_mass", 0.0);
    CHECK_THROWS_AS(PIC{grid}, std::invalid_argument);
    CHECK_THROWS_AS(Vlasov{grid}, std::invalid_argument);
  }
}

TEST_CASE(
    "KS floor uses fresh total fields, species mass and the charge cadence",
    "[bh_floor]") {
  int64_t cells = 16;
  SECTION("16 x 16") {}
  SECTION("32 x 32") { cells = 32; }
  for (bool ion_units : {false, true}) {
    configure(ion_units);
    auto& env = sim_env();
    auto& p = env.params();
    p.add("N", std::vector<int64_t>{cells, cells});
    p.add("fld_output_interval", int64_t(3));
    p.add("rho_interval", int64_t(10));
    p.add("inj_start_time", 4.0);
    p.add("inj_threshold", 0.1);
    p.add("inj_pairs_per_cell", int64_t(3));
    FloorGrid f;
    auto& ptc = data<particle_data_t>("particles");
    auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
    auto& ion = data<scalar_field<Conf>>("Rho_i")[0];
    auto& b = data<vector_field<Conf>>("B");
    auto& d = data<vector_field<Conf>>("E");
    const auto ext = f.grid.extent();
    const index_t<2> pos(9, 10);
    auto idx = Conf::idx(pos, ext);
    auto rv = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], true));
    auto th = f.grid.coord(1, pos[1], true);
    auto b2 = Metric_KS::g_11(f.grid.a, rv, std::sin(th), std::cos(th));
    ion.assign(1000);
    // The local samples are zero. The staggered neighbors interpolate to one.
    b[0][idx.dec_y()] = 2;
    d[0][idx.dec_x()] = 2;
    const auto target = b2 / 20;
    const Scalar ion_ratio = ion_units ? 1 : 8;
    const Scalar me = ion_units ? 0.25 : 2;
    ion[idx] = 1.1 * target / ion_ratio;
    env.set_time(4.);
    f.injector.update(0.01, 10);
    CHECK(ptc.number() ==
          0);  // Ion-loaded disk, electron-only sigma would fire.
    ion[idx] = 0.25 * target / ion_ratio;
    env.set_time(3.99);
    f.injector.update(0.01, 10);
    env.set_time(4.);
    f.injector.update(0.01, 12);  // Field output cadence alone is insufficient.
    d[0].assign(0);
    f.injector.update(0.01, 20);
    CHECK(ptc.number() == 0);
    CHECK(injected[idx] == 0);
    d[0][idx.dec_x()] = -2;
    f.injector.update(0.01, 30);
    REQUIRE(ptc.number() == 6);
    auto deficit = target - ion_ratio * ion[idx];
    auto delta = deficit / (2 * me);
    CHECK(injected[idx] == Catch::Approx(2 * delta));
    double expected_charge = 0;
    for (int i = 0; i < 6; ++i) {
      CHECK(ptc.cell[i] == idx.linear);
      CHECK(check_flag(ptc.flag[i], PtcFlag::secondary));
      CHECK(get_ptc_type(ptc.flag[i]) == unsigned(i % 2));
      auto r = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], ptc.x1[i]));
      auto theta = f.grid.coord(1, pos[1], ptc.x2[i]);
      auto jacobian = r * Metric_KS::sqrt_gamma(f.grid.a, r, theta);
      CHECK(ptc.x1[i] == ptc.x1[i & ~1]);
      CHECK(ptc.x2[i] == ptc.x2[i & ~1]);
      if (i % 2 == 1) expected_charge += 2 * ptc.weight[i];
      CHECK(ptc.weight[i] == Catch::Approx(delta * jacobian / 3));
      CHECK(ptc.E[i] ==
            Catch::Approx(Metric_KS::u0(f.grid.a, r, theta, {0, 0, 0}, false)));
    }
    // Redeposit through the production spline and finite-volume normalization.
    f.updater.update_particles(1e-10, 30);
    CHECK(ptc.x1[0] != ptc.x1[2]);
    auto& re = data<scalar_field<Conf>>("Rho_e")[0];
    auto& rp = data<scalar_field<Conf>>("Rho_p")[0];
    double deposited_charge = 0;
    for (auto v : rp.indices()) {
      CHECK(re[v] == Catch::Approx(-rp[v]).margin(1e-8));
      deposited_charge += rp[v] * f.grid.m_Ad[2][v] / f.grid.cell_size();
    }
    CHECK(deposited_charge == Catch::Approx(expected_charge));
  }
}

TEST_CASE("KS floor rate, radial and polar cuts use physical coordinates",
          "[bh_floor]") {
  for (int interval : {1, 10}) {
    configure(true);
    auto& p = sim_env().params();
    // Leave rho_interval unset to exercise fallback to fld_output_interval.
    p.add("fld_output_interval", int64_t(interval));
    p.add("sigma_threshold", 0.0);
    p.add("inj_density_floor", 100.);
    p.add("inj_rate", 0.5);
    p.add("inj_start_time", 0.);
    p.add("inj_r_min_factor", 1.4);
    p.add("inj_r_max", 3.0);
    FloorGrid f;
    for (int step = 0; step < 10; ++step) f.injector.update(0.1, step);
    auto& ptc = data<particle_data_t>("particles");
    auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
    const auto live = coord_policy_gr_ks_sph<Conf>::make_inj_pos_validator();
    int eligible = 0;
    for (auto idx : injected.indices()) {
      auto pos = get_pos(idx, f.grid.extent());
      auto r = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], true));
      auto th = f.grid.coord(1, pos[1], true);
      bool inside = f.grid.is_in_bound(pos) &&
                    r > 1.4 * Metric_KS::rH(f.grid.a) && r <= 3 &&
                    f.grid.coord(1, pos[1] + 1, true) > live.th_lo &&
                    th < live.th_hi;
      CHECK(injected[idx] == Catch::Approx(inside ? 1 : 0));
      eligible += inside;
    }
    REQUIRE(eligible > 0);
    REQUIRE(ptc.number() == 2 * eligible * (10 / interval));
    for (size_t i = 0; i < ptc.number(); i += 2) {
      auto pos =
          get_pos(Conf::idx(ptc.cell[i], f.grid.extent()), f.grid.extent());
      auto r = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], ptc.x1[i]));
      auto th = f.grid.coord(1, pos[1], ptc.x2[i]);
      CHECK(r > Scalar(1.4) * Metric_KS::rH(f.grid.a));
      CHECK(r <= 3);
      CHECK(th >= live.th_lo);
      CHECK(th < live.th_hi);
    }
  }
}

TEST_CASE("Thinned KS injection preserves the mean rate without overshoot",
          "[bh_floor]") {
  for (double rate : {0., 0.25, 1.5}) {
    configure(true);  // m_e = 0.25, so a unit mass deficit needs two pairs.
    auto& p = sim_env().params();
    p.add("sigma_threshold", 0.0);
    p.add("inj_density_floor", 1.0);
    p.add("inj_start_time", 0.);
    p.add("inj_rate", rate);
    p.add("inj_prob", 0.5);
    FloorGrid f;
    auto& ptc = data<particle_data_t>("particles");
    auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
    const double need = 2;
    const double p_eff = rate > 0 ? std::max(0.5, rate / need) : 0.5;
    const double per_trigger = rate > 0 ? rate / p_eff : need;
    const auto live = coord_policy_gr_ks_sph<Conf>::make_inj_pos_validator();
    size_t eligible = 0;
    for (auto idx : injected.indices()) {
      auto pos = get_pos(idx, f.grid.extent());
      auto r = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], true));
      auto th = f.grid.coord(1, pos[1], true);
      eligible += f.grid.is_in_bound(pos) &&
                  r > Scalar(1.02) * Metric_KS::rH(f.grid.a) && r < 3.5 &&
                  f.grid.coord(1, pos[1] + 1, true) > live.th_lo &&
                  th < live.th_hi;
    }
    // Each call sees the same unmet deficit. Count independent Bernoulli draws
    // over cells and times, including the regime where p_eff must exceed
    // inj_prob.
    const int steps = 128;
    size_t triggers = 0;
    for (int step = 0; step < steps; ++step) {
      ptc.set_num(0);
      injected.assign(0);
      f.injector.update(1., step);
      triggers += ptc.number() / 2;
      for (auto idx : injected.indices()) {
        if (injected[idx] == 0) continue;
        REQUIRE(injected[idx] * 0.5 == Catch::Approx(per_trigger));
        REQUIRE(injected[idx] * 0.5 <= need);
      }
    }
    auto n = eligible * steps;
    double deviation = std::abs(triggers - n * p_eff);
    CAPTURE(rate, n, triggers);
    REQUIRE(deviation < 6 * std::sqrt(n * p_eff * (1 - p_eff)));
  }
}

TEST_CASE("Full particle storage records only pairs actually injected",
          "[bh_floor]") {
  configure(true);
  auto& p = sim_env().params();
  p.add("max_ptc_num", int64_t(5));
  p.add("inj_pairs_per_cell", int64_t(2));
  p.add("inj_start_time", 0.);
  p.add("inj_density_floor", 1.);
  FloorGrid f;
  f.injector.update(1., 0);
  f.injector.update(1., 1);
  auto& ptc = data<particle_data_t>("particles");
  auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
  REQUIRE(ptc.number() == 4);
  double total = 0;
  for (auto idx : injected.indices()) total += injected[idx];
  CHECK(total == 4.0);
}

TEST_CASE("An invalid charge cadence is rejected before the first modulo",
          "[bh_floor]") {
  configure(true);
  sim_env().params().add("rho_interval", int64_t(0));
  grid_ks_t<Conf> grid;
  CHECK_THROWS_AS(Updater{grid}, std::invalid_argument);
}
