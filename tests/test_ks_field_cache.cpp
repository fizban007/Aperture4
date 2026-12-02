#include "catch2/catch_test_macros.hpp"
#include "framework/config.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/helpers/ptc_update_helper.hpp"
#include "systems/ptc_updater.h"
#if defined(__HIPCC__) || defined(__CUDACC__)
#include "systems/policies/exec_policy_gpu.hpp"
#else
#include "systems/policies/exec_policy_host.hpp"
#endif

#include <cmath>
#include <limits>

namespace {
using namespace Aperture;
using Conf = Config<2>;
#if defined(__HIPCC__) || defined(__CUDACC__)
using Policy = exec_policy_gpu<Conf>;
using Updater = ptc_updater<Conf, exec_policy_gpu, coord_policy_gr_ks_sph>;
using Solver = field_solver_mod<Conf, exec_policy_gpu, coord_policy_gr_ks_sph>;
#else
using Policy = exec_policy_host<Conf>;
using Updater = ptc_updater<Conf, exec_policy_host, coord_policy_gr_ks_sph>;
using Solver = field_solver_mod<Conf, exec_policy_host, coord_policy_gr_ks_sph>;
#endif

// Evaluate the uncached staggered-grid constitutive relations on the same
// backend as the solver. Each radius is rounded at its original half step.
template <bool Electric>
void
reference_aux(vector_field<Conf>& result, vector_field<Conf>& primary,
              vector_field<Conf>& dual, Scalar spin) {
  Policy::launch(
      [spin] LAMBDA(auto out, auto p, auto q) {
        const auto& grid = Policy::grid();
        auto ext = grid.extent();
        Policy::loop(Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
          auto pos = get_pos(idx, ext);
          if (pos[0] == 0 || pos[0] == grid.dims[0] - 1) {
            for (int c = 0; c < 3; ++c) out[c][idx] = 0;
            return;
          }
          const auto dx = grid.delta[0], dy = grid.delta[1];
          auto x = grid.coord(0, pos[0], !Electric);
          auto y = grid.coord(1, pos[1], Electric);
          auto r = grid_ks_t<Conf>::radius(x);
          auto rm = grid_ks_t<Conf>::radius(x - 0.5f * dx);
          auto rp = grid_ks_t<Conf>::radius(x + 0.5f * dx);
          auto wm = Metric_KS::sqrt_gamma_tild(spin, rm, y);
          auto wp = Metric_KS::sqrt_gamma_tild(spin, rp, y);
          auto lo = Electric ? idx : idx.dec_x();
          auto hi = Electric ? idx.inc_x() : idx;
          auto stag = grid.coord(1, pos[1], true);
          bool axis =
              math::abs(stag) < 0.1f * dy || math::abs(stag - M_PI) < 0.1f * dy;
          auto cross = (wm * Metric_KS::g_13(spin, rm, y) * p[2][lo] +
                        wp * Metric_KS::g_13(spin, rp, y) * p[2][hi]) /
                       (wm + wp);
          out[0][idx] =
              Electric && axis
                  ? r * dx * Metric_KS::ag_11(spin, r, y) * p[0][idx]
                  : r * dx * Metric_KS::alpha(spin, r, y) *
                        (Metric_KS::g_11(spin, r, y) * p[0][idx] + cross);

          auto x2 = grid.coord(0, pos[0], Electric);
          auto r2 = Electric ? rm : rp;
          rm = Electric ? grid_ks_t<Conf>::radius(x2 - 0.5f * dx) : r;
          rp = Electric ? r : grid_ks_t<Conf>::radius(x2 + 0.5f * dx);
          auto lo2 = Electric ? idx.dec_x() : idx;
          auto hi2 = Electric ? idx : idx.inc_x();
          auto y2 = grid.coord(1, pos[1], !Electric);
          wm = Metric_KS::sqrt_gamma_tild(spin, rm, y2);
          wp = Metric_KS::sqrt_gamma_tild(spin, rp, y2);
          auto shift =
              (wm * Metric_KS::sq_gamma_beta(spin, rm, y2) * q[2][lo2] +
               wp * Metric_KS::sq_gamma_beta(spin, rp, y2) * q[2][hi2]) /
              (wm + wp);
          auto diagonal = Metric_KS::alpha(spin, r2, y2) *
                          Metric_KS::g_22(spin, r2, y2) * p[1][idx];
          out[1][idx] = !Electric && axis ? 0
                                          : dy * (Electric ? diagonal - shift
                                                           : diagonal + shift);

          wm = Metric_KS::sqrt_gamma_tild(spin, rm, y);
          wp = Metric_KS::sqrt_gamma_tild(spin, rp, y);
          cross = (wm * Metric_KS::g_13(spin, rm, y) * p[0][lo2] +
                   wp * Metric_KS::g_13(spin, rp, y) * p[0][hi2]) /
                  (wp + wm);
          shift = (wm * Metric_KS::sq_gamma_beta(spin, rm, y) * q[1][lo2] +
                   wp * Metric_KS::sq_gamma_beta(spin, rp, y) * q[1][hi2]) /
                  (wp + wm);
          auto alpha = Metric_KS::alpha(spin, r2, y);
          auto azimuthal =
              alpha * (Metric_KS::g_33(spin, r2, y) * p[2][idx] + cross);
          out[2][idx] = Electric && axis ? alpha * cross
                                         : (Electric ? azimuthal + shift
                                                     : azimuthal - shift);
        });
      },
      result, primary, dual);
}
// Dyadic inputs make every current and density addition exactly representable.
template <bool SkipZero, typename T>
void deposit_test_wave(buffer<T>& result, bool density, bool tiny) {
  Policy::launch([density, tiny] LAMBDA(auto out) {
    auto ext = extent(8, 8);
    ndptr<T, 2> j[] = {out, out + 64, out + 128};
    ndptr<T, 2> species[] = {out + 192, out + 256};
    ndptr<T, 2> total(out + 320);
    Policy::loop(0, tiny ? 1 : 137, [&] LAMBDA(int n) {
      // Two full waves and a tail, with holes, mixed vertices/species, and
      // three different extents of the crossing stencil in each direction.
      if (n % 11 == 2) return;
      ptc_context<2, int32_t, uint32_t, T> p;
      p.x = {T(0.25), T(0.75), T(0)};
      p.new_x = {T(0.5), T(0.25), T(0)};
      p.dc = {n % 7 == 0 ? -1 : int(n % 13 == 0),
              n % 5 == 0 ? 1 : -int(n % 17 == 0)};
      if (tiny) {
        // A single particle leaves only one ulp of radial displacement.
        p.dc = {0, 0};
        p.new_x = p.x;
        p.new_x[0] += std::numeric_limits<T>::epsilon() / T(4);
      }
      p.sp = n < 64 ? n % 2 : (n / 3) % 2;
      p.weight = p.sp ? T(-2) : T(1);
      const auto idx = Conf::idx_t(index_t<2>(2 + (n % 9 == 0), 3), ext);
      deposit_t<2, bspline<1>, SkipZero>{}(p, j, species, total, idx, ext,
                                        T(0.125), density);
    });
  }, result);
}

template <typename T>
void check_deposit_wave() {
  buffer<T> optimized(6 * 64, Policy::data_mem_type());
  buffer<T> scalar(6 * 64, Policy::data_mem_type());
  for (bool density : {false, true}) {
    for (bool tiny : {false, true}) {
      optimized.assign(T(0));
      scalar.assign(T(0));
      deposit_test_wave<true>(optimized, density, tiny);
      deposit_test_wave<false>(scalar, density, tiny);
      Policy::sync_stream();
      optimized.copy_to_host();
      scalar.copy_to_host();
      for (size_t i = 0; i < optimized.size(); ++i) {
        CAPTURE(density, tiny, i);
        CHECK(optimized[i] == scalar[i]);
      }
    }
  }
}
}  // namespace

TEST_CASE("Cached KS fields agree with direct metric at both axes and guards",
          "[gr2d][field_cache]") {
  auto& env = sim_env();
  env.reset();
  const float spin = 0.998f;
  env.params().add("bh_spin", double(spin));
  env.params().add("N", std::vector<int64_t>{29, 27});
  env.params().add("guard", std::vector<int64_t>{2, 2});
  env.params().add("lower", std::vector<double>{std::log(1.05), 0});
  env.params().add("size", std::vector<double>{std::log(110.), M_PI});
  grid_ks_t<Conf> grid;
  auto solver = env.register_system<Solver>(grid);
  env.init();
  vector_field<Conf>*b, *d, *e, *h;
  env.get_data("B", &b);
  env.get_data("E", &d);
  env.get_data("auxE", &e);
  env.get_data("auxH", &h);
  // Check each input component independently, then their superposition.
  // Oppositely signed terms in H_r can nearly cancel. For the mixed case
  // measure roundoff against the sum of the six local response magnitudes.
  const auto cells = grid.extent().size();
  std::vector<double> magnitude(6 * cells);
  for (int source = 0; source <= 6; ++source) {
    b->set_values([source](int c, auto x, auto y, auto) {
      return source == c || source == 6 ? 0.2 * (1 + c) + x * y - y * y : 0.;
    });
    d->set_values([source](int c, auto x, auto y, auto) {
      return source == c + 3 || source == 6 ? x * x - y * (0.3 + c) : 0.;
    });
    // Poison the radial end planes too; the kernel must assign them.
    e->assign(17);
    h->assign(-31);
    solver->compute_aux_E(*b, *d);
    solver->compute_aux_H(*b, *d);
    for (auto actual : {e, h}) {
      vector_field<Conf> ref(grid, field_type::cell_centered,
                             Policy::data_mem_type());
      if (actual == e)
        reference_aux<true>(ref, *d, *b, spin);
      else
        reference_aux<false>(ref, *b, *d, spin);
      Policy::sync_stream();
      actual->copy_to_host();
      ref.copy_to_host();
      double worst = 0;
      size_t worst_cell = 0;
      int worst_component = 0;
      double worst_ref = 0;
      for (int c = 0; c < 3; ++c) {
        for (auto idx : ref[c].indices()) {
          double x = (*actual)[c][idx], y = ref[c][idx];
          REQUIRE(std::isfinite(x));
          REQUIRE(std::isfinite(y));
          auto& scale =
              magnitude[((actual == e ? 0 : 3) + c) * cells + idx.linear];
          if (source < 6) scale += std::abs(y);
          double error =
              std::abs(x - y) / (1 + (source == 6 ? scale : std::abs(y)));
          if (error > worst) {
            worst = error;
            worst_cell = idx.linear;
            worst_component = c;
            worst_ref = y;
          }
        }
      }
      CAPTURE(source, sizeof(Scalar),
              worst / std::numeric_limits<Scalar>::epsilon(), worst_cell,
              worst_component, worst_ref);
      CHECK(worst <= 8 * std::numeric_limits<Scalar>::epsilon());
    }
  }
}

TEST_CASE("KS deposit preserves all nonzero currents and densities",
          "[gr2d][ks_deposit]") {
  check_deposit_wave<float>();
  check_deposit_wave<double>();
}

TEST_CASE("Second KS gather matches the original in each half cell",
          "[gr2d][gather]") {
  auto ext = extent(8, 7);
  Conf::multi_array_t field(ext, Policy::data_mem_type());
  for (auto idx : field.indices()) field[idx] = std::sin(0.71 * idx.linear);
  field.copy_to_device();
  constexpr int count = 4 * 9 * 9;
  buffer<Scalar> diff(count, Policy::data_mem_type());
  Policy::launch(
      [ext] LAMBDA(auto f, auto errors) {
        Policy::loop(0, count, [&] LAMBDA(int n) {
          vec_t<Scalar, 3> x(Scalar(n % 9) / 9, Scalar((n / 9) % 9) / 9, 0);
          if (n % 9 == 4) x[0] = Scalar(0.5);
          if ((n / 9) % 9 == 4) x[1] = Scalar(0.5);
          stagger_t stagger(n / 81);
          Conf::idx_t idx(index_t<2>(4, 3), ext);
          errors[n] = ks_linear_gather_2d{}(x, f, idx, ext, stagger) -
                      interp_t<1, 2>{}(x, f, idx, ext, stagger);
        });
      },
      field, diff);
  Policy::sync_stream();
  diff.copy_to_host();
  for (int n = 0; n < count; ++n) {
    CAPTURE(n);
    CHECK(diff[n] == 0);
  }
}

TEST_CASE("Charged KS orbit agrees with an fp64 fixed-five reference",
          "[gr2d][charged_orbit]") {
  buffer<double> worst(3, Policy::data_mem_type());
  Policy::launch(
      [] LAMBDA(auto errors) {
        Policy::loop(0, 3, [&] LAMBDA(int n) {
          const Scalar a = 0.998f, dt = 0.000125f;
          const Scalar horizon = 1 + math::sqrt(1 - a * a);
          vec_t<Scalar, 3> x(n == 0 ? 12 : Scalar(1.2) * horizon,
                             n == 2 ? Scalar(0.01) : Scalar(1.5), 0);
          vec_t<Scalar, 3> u(n == 0 ? 0.16 : -0.6, n == 2 ? -0.3 : 0.03,
                             n == 2 ? 0.065 : 3.8);
          vec_t<Scalar, 3> b(0.0625, -0.03125, 0.125), e(0.015625, 0, -0.0625);
          vec_t<double, 3> xd(x[0], x[1], x[2]), ud(u[0], u[1], u[2]);
          vec_t<double, 3> bd(b[0], b[1], b[2]), ed(e[0], e[1], e[2]);
          Scalar gamma = 1;
          double gd = 1, err = 0;
          for (int i = 0; i < 8; ++i) {
            gr_ks_boris_update<Scalar, true>(a, x, u, gamma, b, e, dt / 2,
                                             Scalar(1));
            gr_ks_geodesic_advance_2d(
                a, dt, x, u, false, Scalar(sizeof(Scalar) == 4 ? 1e-6 : 1e-12));
            gr_ks_boris_update<Scalar, true>(a, x, u, gamma, b, e, dt / 2,
                                             Scalar(1));
            gr_ks_boris_update(double(a), xd, ud, gd, bd, ed, double(dt) / 2,
                               1.);
            gr_ks_geodesic_advance(double(a), double(dt), xd, ud, false, 5);
            gr_ks_boris_update(double(a), xd, ud, gd, bd, ed, double(dt) / 2,
                               1.);
            for (int k = 0; k < 3; ++k) {
              if (!std::isfinite(x[k]) || !std::isfinite(xd[k]) ||
                  !std::isfinite(u[k]) || !std::isfinite(ud[k]))
                err = 1;
              err = std::max(err, math::abs(double(x[k]) - xd[k]) /
                                      (1 + math::abs(xd[k])));
              err = std::max(err, math::abs(double(u[k]) - ud[k]) /
                                      (1 + math::abs(ud[k])));
            }
            if (!std::isfinite(gamma) || !std::isfinite(gd)) err = 1;
            err = std::max(err,
                           math::abs(double(gamma) - gd) / (1 + math::abs(gd)));
          }
          errors[n] = err;
        });
      },
      worst);
  Policy::sync_stream();
  worst.copy_to_host();
  for (int n = 0; n < 3; ++n) {
    CAPTURE(n, worst[n]);
    CHECK(worst[n] <= 1.e-6);
  }
}

TEST_CASE("Current filtering writes deterministic physical exterior guards",
          "[gr2d][filter_guard]") {
  auto& env = sim_env();
  env.reset();
  env.params().add("N", std::vector<int64_t>{17, 13});
  env.params().add("guard", std::vector<int64_t>{2, 2});
  env.params().add("lower", std::vector<double>{0.2, 0.});
  env.params().add("size", std::vector<double>{1., M_PI});
  env.params().add("max_ptc_num", int64_t(16));
  grid_ks_t<Conf> grid;
  auto updater = env.register_system<Updater>(grid);
  env.register_system<Solver>(grid);
  env.init();
  vector_field<Conf>* j;
  env.get_data("J", &j);
  j->assign(3);
  updater->filter_current(5, 0);
  Policy::sync_stream();
  j->copy_to_host();
  const auto ext = grid.extent();
  for (int c = 0; c < 3; ++c) {
    CHECK((*j)[c][Conf::idx_t(index_t<2>(5, 5), ext)] > 0);
    for (int x = 0; x < int(grid.dims[0]); ++x) {
      CHECK((*j)[c][Conf::idx_t(index_t<2>(x, 0), ext)] == 0);
    }
  }
}
