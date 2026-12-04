#include "../problems/gr_2d_kerr_schild/src/injector.h"
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "framework/config.h"
#include "systems/policies/coord_policy_cartesian.hpp"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include "systems/policies/exec_policy_host.hpp"
#include "systems/ptc_updater.h"
#include "systems/vlasov_solver.h"
#include <array>
#include <cmath>
#include <utility>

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
  int64_t quanta = 0;
  SECTION("16 x 16") {}
  SECTION("32 x 32") { cells = 32; }
  SECTION("Quantum follows the local magnetic target") { quanta = 4; }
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
    if (quanta) p.add("inj_floor_pairs_per_cell", quanta);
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
    auto delta = (quanta ? target / quanta : deficit) / (2 * me);
    CHECK(injected[idx] == Catch::Approx(2 * delta));
    double expected_charge = 0;
    for (int i = 0; i < 6; ++i) {
      CHECK(ptc.cell[i] == idx.linear);
      CHECK(check_flag(ptc.flag[i], PtcFlag::secondary));
      CHECK(get_ptc_type(ptc.flag[i]) == unsigned(i % 2));
      CHECK(ptc.p1[i] == 0);
      CHECK(ptc.p2[i] == 0);
      CHECK(ptc.p3[i] == 0);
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

TEST_CASE("KS floor quantizes the local target independently of macro pair count",
          "[bh_floor][floor_quantum]") {
  int quanta = 4;
  SECTION("One target quantum per event") {}
  SECTION("Omitting the parameter fills the deficit") { quanta = -1; }
  SECTION("Explicit zero fills the deficit") { quanta = 0; }
  configure(true);  // q_e = 2, m_e = 0.25, m_i / q_e = 1
  auto& p = sim_env().params();
  if (quanta >= 0) p.add("inj_floor_pairs_per_cell", int64_t(quanta));
  p.add("inj_pairs_per_cell", int64_t(3));
  p.add("inj_start_time", 0.);
  p.add("sigma_threshold", 0.);
  p.add("inj_density_floor", 8.);
  FloorGrid f;
  auto& ptc = data<particle_data_t>("particles");
  auto& ion = data<scalar_field<Conf>>("Rho_i")[0];
  auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
  const index_t<2> pos(9, 10);
  const auto idx = Conf::idx(pos, f.grid.extent());
  ion.assign(8);
  // Just below the required deficit, exactly one quantum, and four quanta.
  for (Scalar mass : {std::nextafter(Scalar(6), Scalar(8)), Scalar(6), Scalar(0)}) {
    CAPTURE(quanta, mass);
    ion[idx] = mass;
    const auto start = ptc.number();
    const auto previous = injected[idx];
    f.injector.update(1., 0);
    if (quanta > 0 && mass > 6) {
      REQUIRE(ptc.number() == start);
      CHECK(injected[idx] == previous);
      continue;
    }
    const Scalar event_mass = quanta > 0 ? 2 : 8 - mass;
    const Scalar delta_n = event_mass / (2 * Scalar(0.25));
    REQUIRE(ptc.number() == start + 6);
    CHECK(injected[idx] == previous + 2 * delta_n);
    for (auto i = start; i < ptc.number(); ++i) {
      const auto r = grid_ks_t<Conf>::radius(f.grid.coord(0, pos[0], ptc.x1[i]));
      const auto th = f.grid.coord(1, pos[1], ptc.x2[i]);
      CHECK(ptc.cell[i] == idx.linear);
      CHECK(get_ptc_type(ptc.flag[i]) == (i - start) % 2);
      CHECK(ptc.weight[i] == Catch::Approx(delta_n / 3 * r *
                                           Metric_KS::sqrt_gamma(f.grid.a, r, th)));
    }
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
  bool quantized = false;
  SECTION("Legacy deficit weights") {}
  SECTION("Fixed quantum weights") { quantized = true; }
  for (double rate : {0., 0.0625, 0.25, 1.5}) {
    configure(true);  // m_e = 0.25, so a unit mass deficit needs two pairs.
    auto& p = sim_env().params();
    p.add("sigma_threshold", 0.0);
    p.add("inj_density_floor", 1.0);
    p.add("inj_start_time", 0.);
    p.add("inj_rate", rate);
    p.add("inj_prob", 0.5);
    if (quantized) p.add("inj_floor_pairs_per_cell", int64_t(4));
    FloorGrid f;
    auto& ptc = data<particle_data_t>("particles");
    auto& injected = data<scalar_field<Conf>>("pair_injected")[0];
    const double need = quantized ? 0.5 : 2.;
    const double fraction = std::min(1., rate / need);
    const double p_eff = rate <= 0 ? 0.5 : (quantized ? fraction : std::max(0.5, fraction));
    const double per_trigger = rate > 0 && !quantized ? rate / p_eff : need;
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
    REQUIRE(deviation <= 6 * std::sqrt(n * p_eff * (1 - p_eff)));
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

namespace {
// Integrate the density in du, without a momentum-space Jacobian. Truncating
// the symmetric distribution here leaves less than e^-40 in the tail.
struct JuttnerMoments {
  double gamma = 0, gamma_sq = 0, abs_u = 0, u_sq = 0;
};

JuttnerMoments
juttner_reference(double theta) {
  JuttnerMoments ref;
  double weight = 0;
  constexpr int bins = 16384;
  double du = 40 * (1 + theta) / bins;
  for (int i = 0; i < bins; ++i) {
    double u = (i + 0.5) * du, gamma = std::hypot(1., u);
    double w = std::exp(-(gamma - 1) / theta);
    weight += w;
    ref.gamma += w * gamma;
    ref.gamma_sq += w * gamma * gamma;
    ref.abs_u += w * u;
    ref.u_sq += w * u * u;
  }
  return {ref.gamma / weight, ref.gamma_sq / weight, ref.abs_u / weight,
          ref.u_sq / weight};
}

// Affine in the mesh coordinates, so the exact field at each random birth
// position is known independently of the pusher's staggered interpolation.
vec_t<double, 3>
test_field(double log_r, double th) {
  return {0.4 + 0.3 * log_r - 0.2 * th, -0.35 + 0.14 * th,
          -0.2 + 0.27 * log_r + 0.13 * th};
}
}  // namespace

TEST_CASE("Thermal KS pairs sample independent field-aligned 1D momenta",
          "[bh_floor][thermal]") {
  for (double theta : {0.2, 2.0}) {
    configure(true);
    auto& p = sim_env().params();
    p.add("bh_spin", 0.998);
    p.add("inj_start_time", 0.);
    p.add("sigma_threshold", 0.);
    p.add("inj_density_floor", 1.);
    p.add("inj_kT_par", theta);
    p.add("max_ptc_num", int64_t(65536));
    p.add("inj_pairs_per_cell", int64_t(128));
    FloorGrid f;
    auto& b = data<vector_field<Conf>>("B");
    const auto ext = f.grid.extent();
    for (int c = 0; c < 3; ++c) {
      for (auto idx : b[c].indices()) {
        auto pos = get_pos(idx, ext);
        b[c][idx] = test_field(f.grid.coord(0, pos[0], c == 0),
                               f.grid.coord(1, pos[1], c == 1))[c];
      }
    }
    f.injector.update(1., 0);
    auto& ptc = data<particle_data_t>("particles");
    const auto n = ptc.number() / 2;
    REQUIRE(n >= 10000);
    const auto ref = juttner_reference(theta);
    std::array<double, 2> sum_u{}, sum_gamma{};
    double sign_product = 0, abs_covariance = 0;
    double max_perp = 0, max_norm_error = 0, max_energy_error = 0;
    using metric = Metric_KS::spatial<double>;
    const double a = f.grid.a;
    for (size_t j = 0; j < n; ++j) {
      auto pos = get_pos(Conf::idx(ptc.cell[2 * j], ext), ext);
      double log_r = f.grid.coord(0, pos[0], ptc.x1[2 * j]);
      double th = f.grid.coord(1, pos[1], ptc.x2[2 * j]);
      double r = std::exp(log_r), s = std::sin(th), c = std::cos(th);
      auto field = test_field(log_r, th);
      const double g13 = metric::g_13(a, r, s, c);
      vec_t<double, 3> lower(
          metric::g_11(a, r, s, c) * field[0] + g13 * field[2],
          metric::g_22(a, r, s, c) * field[1],
          metric::g_33(a, r, s, c) * field[2] + g13 * field[0]);
      double mag = std::sqrt(field.dot(lower));
      std::array<double, 2> u;
      for (int sp = 0; sp < 2; ++sp) {
        size_t i = 2 * j + sp;
        vec_t<double, 3> mom(ptc.p1[i], ptc.p2[i], ptc.p3[i]);
        u[sp] = mom.dot(field) / mag;
        auto perp = mom - lower * (u[sp] / mag);
        double p2 = metric::dot_product_l(mom, mom, a, r, s, c);
        double perp2 = metric::dot_product_l(perp, perp, a, r, s, c);
        double gamma = std::hypot(1., u[sp]);
        if (!std::isfinite(p2 + perp2 + ptc.E[i]))
          FAIL("non-finite KS birth momentum or energy at particle " << i);
        max_perp = std::max(max_perp, std::sqrt(perp2) / gamma);
        max_norm_error =
            std::max(max_norm_error, std::abs(p2 - u[sp] * u[sp]) / (1 + p2));
        // The local FIDO Lorentz factor is alpha times the stored u^0.
        double stored_gamma = metric::alpha(a, r, s, c) * ptc.E[i];
        max_energy_error =
            std::max(max_energy_error, std::abs(stored_gamma / gamma - 1));
        sum_u[sp] += u[sp];
        sum_gamma[sp] += gamma;
      }
      sign_product += u[0] * u[1];
      abs_covariance +=
          (std::abs(u[0]) - ref.abs_u) * (std::abs(u[1]) - ref.abs_u);
    }
    CAPTURE(theta, n, max_perp, max_norm_error, max_energy_error);
    CHECK(max_perp < 2e-6);
    CHECK(max_norm_error < 2e-6);
    CHECK(max_energy_error < 2e-6);
    // Independent samples for the two species, in both sign and magnitude.
    CHECK(std::abs(sign_product / n) < 6 * ref.u_sq / std::sqrt(n));
    CHECK(std::abs(abs_covariance / n) <
          6 * (ref.u_sq - ref.abs_u * ref.abs_u) / std::sqrt(n));
    for (int sp = 0; sp < 2; ++sp) {
      double mean_u = sum_u[sp] / n, mean_gamma = sum_gamma[sp] / n;
      CAPTURE(sp, mean_u, mean_gamma, ref.gamma);
      CHECK(std::abs(mean_u) < 6 * std::sqrt(ref.u_sq / n));
      CHECK(std::abs(mean_gamma - ref.gamma) <
            6 * std::sqrt((ref.gamma_sq - ref.gamma * ref.gamma) / n));
    }
  }
}

TEST_CASE("Cold KS pairs and the weak-field fallback start at FIDO rest",
          "[bh_floor][thermal]") {
  for (auto [temperature, radial_b] :
       {std::pair{0., 1.}, {0.2, 0.}, {0.2, 0.25e-20}, {0.2, 2e-20}}) {
    configure(true);
    auto& p = sim_env().params();
    p.add("inj_start_time", 0.);
    p.add("inj_density_floor", 1.);
    p.add("inj_kT_par", temperature);
    FloorGrid f;
    data<vector_field<Conf>>("B")[0].assign(radial_b);
    f.injector.update(1., 0);
    auto& ptc = data<particle_data_t>("particles");
    REQUIRE(ptc.number() > 0);
    const auto ext = f.grid.extent();
    bool any_momentum = false;
    for (size_t i = 0; i < ptc.number(); ++i) {
      if (temperature > 0 && radial_b >= 2e-20) {
        any_momentum |= ptc.p1[i] != 0;
      } else {
        CHECK(ptc.p1[i] == 0);
        CHECK(ptc.p2[i] == 0);
        CHECK(ptc.p3[i] == 0);
        auto pos = get_pos(Conf::idx(ptc.cell[i], ext), ext);
        auto r = f.grid.radius(f.grid.coord(0, pos[0], ptc.x1[i]));
        auto th = f.grid.coord(1, pos[1], ptc.x2[i]);
        CHECK(ptc.E[i] ==
              Scalar(1) /
                  Metric_KS::alpha(f.grid.a, r, math::sin(th), math::cos(th)));
      }
    }
    CHECK(any_momentum == (temperature > 0 && radial_b >= 2e-20));
  }
}

TEST_CASE("Negative parallel injection temperature is rejected",
          "[bh_floor][thermal]") {
  configure(true);
  sim_env().params().add("inj_kT_par", -0.2);
  CHECK_THROWS_AS(FloorGrid{}, std::invalid_argument);
}
