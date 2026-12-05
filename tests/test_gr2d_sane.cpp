#include "../problems/gr_2d_kerr_schild/src/torus_sane.h"
#include "catch2/catch_test_macros.hpp"
#include "framework/environment.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace Aperture;

namespace {
constexpr torus_orbit orbit{
    0.998, 6.2, 12.0, 0.9597275391714795, 0.9874620731279036, 3.718418277416382,
    0.02};

// Independent density and local polar pressure from the truncated energy PDF.
// Integrate its quantiles; the poloidal momentum angle is averaged
// analytically.
struct moment {
  double rho, pressure;
};
moment
reference(double r, double th, bool pressure = false) {
  if (r <= orbit.r_in || th <= 0 || th >= M_PI) return {};
  const double a = orbit.a, l = orbit.lz, t = orbit.temp;
  double s = std::sin(th), h = r * r + square(a * std::cos(th)),
         d = r * r - 2 * r + a * a;
  double area = square(r * r + a * a) - d * square(a * s);
  double c = std::sqrt(1 + l * l * h / (area * s * s)),
         al = std::sqrt(d * h / area);
  double em = 2 * a * r * l / area + al * c;
  if (em >= orbit.emax) return {};
  double low = std::exp((orbit.e0 - em) / t),
         high = std::exp((orbit.e0 - orbit.emax) / t);
  double lapse = 1 / std::sqrt(1 + 2 * r / h);
  double rho = -2 * M_PI * t * lapse / (std::sqrt(d) * s * d * h) *
               (area * ((t - em) * low - (t - orbit.emax) * high) -
                2 * a * r * (low - high));
  double thermal = 0;
  if (pressure) {
    for (int k = 0; k < 12; ++k) {
      double kinetic = -t * std::log1p(-(k + 0.5) / 12 * (1 - high / low));
      double g = 1 + kinetic / (al * c), p2 = c * c * (g * g - 1);
      double u = lapse * c * g / al, v2 = square(2 * r * lapse) * p2 / (d * h);
      thermal += p2 / (u + std::sqrt(u * u - v2)) / 12;
    }
  }
  return {rho, rho * thermal};
}
}  // namespace

TEST_CASE("SANE torus seeds two closed Yee flux loops", "[gr2d_sane]") {
  using Conf = Config<2>;
  using T = Conf::value_t;
  auto& params = sim_env().params();
  params.add("N", std::vector<int64_t>{384, 256});
  params.add("guard", std::vector<int64_t>{2, 2});
  params.add("lower", std::vector<double>{0, 0});
  params.add("size", std::vector<double>{4.45, M_PI});
  params.add("bh_spin", orbit.a);
  params.add("dt", 0.00015);
  grid_ks_t<Conf> grid;
  vector_field<Conf> b(grid, exec_policy_dynamic<Conf>::data_mem_type());
  b.assign(7);
  // Both a missing key and an explicit legacy selection preserve every field.
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) params.add("torus_field_mode", std::string("legacy"));
    REQUIRE_FALSE(init_sane_torus_field(b, grid, orbit, 0.45));
    b.copy_to_host();
    for (int k = 0; k < 3; ++k)
      REQUIRE(std::all_of(b[k].host_ptr(), b[k].host_ptr() + b[k].size(),
                          [](T x) { return x == 7; }));
  }
  params.add("torus_field_mode", std::string("sane_double_loop"));
  REQUIRE(init_sane_torus_field(b, grid, orbit, 0.45));
  b.copy_to_host();
  const int i0 = grid.guard[0], j0 = grid.guard[1];
  auto r_at = [&](double i) { return std::exp((i - i0) * grid.delta[0]); };
  auto th_at = [&](double j) { return (j - j0) * grid.delta[1]; };
  double peak_rho = 0, r0 = 0;
  for (int i = i0; i <= i0 + grid.N[0]; ++i) {
    double rho = reference(r_at(i), M_PI / 2).rho;
    if (rho > peak_rho) {
      peak_rho = rho;
      r0 = r_at(i);
    }
  }
  double bmax = 0, inv_beta_max = 0, rb = 0, rp = 0, tb = 0, tp = 0;
  double max_div_flux = 0, max_face_flux = 0;
  double negative = 0, positive = 0, max_closure = 0;
  double unorm = 0, cross = 0, flux_norm = 0;
  auto flux = [&](int k, int i, int j) {
    auto idx = grid.get_idx(i, j);
    return double(b[k][idx]) * grid.m_Ab[k][idx];
  };
  for (int i = i0; i < i0 + grid.N[0]; ++i) {
    double aphi = 0;
    for (int j = j0; j < j0 + grid.N[1]; ++j) {
      double r = r_at(i + 0.5), th = th_at(j + 0.5);
      double h = r * r + square(orbit.a * std::cos(th));
      auto idx = grid.get_idx(i, j);
      double br = 0.5 * (b[0][idx] + b[0][idx.inc_x()]);
      double bt = 0.5 * (b[1][idx] + b[1][idx.inc_y()]);
      double b2 = (1 + 2 * r / h) * br * br + h * bt * bt;
      if (b2 > bmax) {
        bmax = b2;
        rb = r;
        tb = th;
      }
      if (b2 > 0) {
        auto m = reference(r, th, true);
        REQUIRE(m.pressure > 0);
        if (b2 / m.pressure > inv_beta_max) {
          inv_beta_max = b2 / m.pressure;
          rp = r;
          tp = th;
        }
      }
      double fr = flux(0, i, j), ft = flux(1, i, j);
      max_face_flux = std::max({max_face_flux, std::abs(fr), std::abs(ft)});
      max_div_flux = std::max(max_div_flux, std::abs(flux(0, i + 1, j) - fr +
                                                     flux(1, i, j + 1) - ft));
      // Recover A_phi from radial-face flux and compare the entire profile to
      // the eighth-power cutoff, up to the single unknown normalization.
      double x = r_at(i) / r0;
      double excess =
          std::max(reference(r_at(i), th_at(j)).rho / peak_rho - 0.15, 0.0);
      double shape = x * x * std::log(x) * std::pow(excess, 8);
      unorm += shape * shape;
      cross += shape * aphi;
      flux_norm += aphi * aphi;
      if (j == j0 + grid.N[1] / 2) {
        negative = std::min(negative, aphi);
        positive = std::max(positive, aphi);
      }
      aphi += fr;
    }
    max_closure = std::max(max_closure, std::abs(aphi));
  }
  CHECK(std::abs(std::sqrt(bmax) - 0.45) < 2e-6);
  CHECK(std::abs(rb - r0) < 0.5);
  CHECK(std::abs(rp - r0) < 0.5);
  CHECK(std::abs(tb - M_PI / 2) < 0.02);
  CHECK(std::abs(tp - M_PI / 2) < 0.02);
  CHECK(max_div_flux / max_face_flux < 4 * std::numeric_limits<T>::epsilon());
  CHECK(negative < -0.1 * positive);
  CHECK(positive > 0);
  CHECK(max_closure / positive < 2e-6);
  CHECK(cross > 0);
  CHECK(std::abs(1 - cross * cross / (unorm * flux_norm)) < 1e-9);

  Logger::print_info(
      "Yee closure / max face flux={}, peak B={} at r={}, "
      "minimum polar beta={} at r={}, rho/rho_peak={}",
      max_div_flux / max_face_flux, std::sqrt(bmax), rb,
      2250.0 / (reference(12, M_PI / 2).rho * inv_beta_max), rp,
      reference(rp, tp).rho / peak_rho);

  // Recover the flux along a second equatorial cut with user overrides.
  // A negative Bp reverses both lobes, with the same prescribed peak modulus.
  params.add("torus_loop_r0", 11.0);
  params.add("torus_loop_p", 2.0);
  params.add("torus_loop_q", 1.0);
  params.add("torus_loop_rho_c", 0.4);
  REQUIRE(init_sane_torus_field(b, grid, orbit, -0.2));
  b.copy_to_host();
  unorm = cross = flux_norm = 0;
  double outside = 0;
  for (int i = i0; i < i0 + grid.N[0]; ++i) {
    double row_flux = 0;
    for (int j = j0; j < j0 + grid.N[1] / 2; ++j) row_flux += flux(0, i, j);
    double x = r_at(i) / 11;
    double excess =
        std::max(reference(r_at(i), M_PI / 2).rho / peak_rho - 0.4, 0.0);
    double shape = x * std::log(x) * excess * excess;
    if (excess == 0) outside = std::max(outside, std::abs(row_flux));
    unorm += shape * shape;
    cross += shape * row_flux;
    flux_norm += row_flux * row_flux;
  }
  CHECK(cross < 0);
  CHECK(std::abs(1 - cross * cross / (unorm * flux_norm)) < 1e-9);
  CHECK(outside < 2e-6 * positive);

  auto snapshot = [&]() {
    std::vector<T> values;
    for (int k = 0; k < 3; ++k)
      values.insert(values.end(), b[k].host_ptr(),
                    b[k].host_ptr() + b[k].size());
    return values;
  };
  auto original = snapshot();
  params.add("torus_loop_taper_r", 0.0);
  params.add("torus_guide_kappa", 0.0);
  REQUIRE(init_sane_torus_field(b, grid, orbit, -0.2));
  b.copy_to_host();
  CHECK(std::memcmp(original.data(), snapshot().data(),
                    original.size() * sizeof(T)) == 0);

  params.add("torus_loop_taper_r", 8.0);
  params.add("torus_loop_taper_width", 0.55);
  REQUIRE(init_sane_torus_field(b, grid, orbit, -0.2));
  b.copy_to_host();
  auto tapered = snapshot();
  REQUIRE(tapered != original);
  double center_peak = 0;
  unorm = cross = flux_norm = max_div_flux = max_face_flux = bmax = 0;
  for (int i = i0; i < i0 + grid.N[0]; ++i) {
    double radial = (r_at(i) / 11) * std::log(r_at(i) / 11) /
                    (1 + std::exp((8.0 - r_at(i)) / 0.55));
    double aphi = 0;
    for (int j = j0; j < j0 + grid.N[1]; ++j) {
      double excess =
          std::max(0., reference(r_at(i), th_at(j)).rho / peak_rho - 0.4);
      double shape = radial * excess * excess;
      unorm += shape * shape;
      cross += shape * aphi;
      flux_norm += aphi * aphi;
      double r = r_at(i + 0.5), th = th_at(j + 0.5);
      double h = r * r + square(orbit.a * std::cos(th));
      auto idx = grid.get_idx(i, j);
      double br = 0.5 * (b[0][idx] + b[0][idx.inc_x()]);
      double bt = 0.5 * (b[1][idx] + b[1][idx.inc_y()]);
      bmax = std::max(bmax, (1 + 2 * r / h) * br * br + h * bt * bt);
      center_peak =
          std::max(center_peak, reference(r, th).rho / peak_rho - 0.4);
      double fr = flux(0, i, j), ft = flux(1, i, j);
      max_div_flux = std::max(max_div_flux, std::abs(flux(0, i + 1, j) - fr +
                                                     flux(1, i, j + 1) - ft));
      max_face_flux = std::max({max_face_flux, std::abs(fr), std::abs(ft)});
      aphi += fr;
    }
  }
  CHECK(cross < 0);
  CHECK(std::abs(1 - cross * cross / (unorm * flux_norm)) < 1e-9);
  CHECK(std::abs(std::sqrt(bmax) - 0.2) < 2e-6);
  CHECK(max_div_flux / max_face_flux < 4 * std::numeric_limits<T>::epsilon());
  REQUIRE(center_peak > 0);
  for (double kappa : {0.71, -1.0}) {
    params.add("torus_guide_kappa", kappa);
    REQUIRE(init_sane_torus_field(b, grid, orbit, -0.2));
    b.copy_to_host();
    for (int k = 0; k < 2; ++k)
      CHECK(std::memcmp(b[k].host_ptr(), tapered.data() + k * b[k].size(),
                        b[k].size() * sizeof(T)) == 0);
    double max_error = 0, max_guide = 0, leakage = 0;
    for (auto idx : b[2].indices()) {
      auto pos = get_pos(idx, grid.extent());
      double r = r_at(pos[0] + 0.5), th = th_at(pos[1] + 0.5);
      double excess = reference(r, th).rho / peak_rho - 0.4;
      double s2 = square(std::sin(th)),
             h = r * r + square(orbit.a * std::cos(th));
      double gpp = s2 * (r * r + orbit.a * orbit.a * (1 + 2 * r * s2 / h));
      double guide = std::sqrt(gpp) * b[2][idx];
      REQUIRE(std::isfinite(guide));
      if (excess <= 0) leakage = std::max(leakage, std::abs(guide));
      max_error = std::max(
          max_error,
          std::abs(guide +
                   0.2 * kappa * square(std::max(0., excess) / center_peak)));
      max_guide = std::max(max_guide, std::abs(guide));
    }
    CHECK(leakage == 0);
    CHECK(max_error < 2e-6);
    CHECK(std::abs(max_guide - std::abs(0.2 * kappa)) < 2e-6);
  }
  params.add("torus_loop_taper_width", 0.0);
  REQUIRE_THROWS_AS(init_sane_torus_field(b, grid, orbit, 0.45),
                    std::invalid_argument);
  params.add("torus_loop_taper_width", 1.0);
  params.add("torus_guide_kappa", std::numeric_limits<double>::infinity());
  REQUIRE_THROWS_AS(init_sane_torus_field(b, grid, orbit, 0.45),
                    std::invalid_argument);
  params.add("torus_guide_kappa", 0.0);
  params.add("torus_loop_r0", 100.0);
  REQUIRE_THROWS_AS(init_sane_torus_field(b, grid, orbit, 0.45),
                    std::runtime_error);
}
