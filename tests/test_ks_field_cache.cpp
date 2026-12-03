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

#include <algorithm>
#include <array>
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

// Gather references. Linear interpolation reproduces an affine field exactly,
// so the affine value at the particle is an absolute reference;
// interpolator<bspline<1>> places centred values through interp_cell and is an
// independent implementation. Values sit at i + (1 - stagger) / 2 per axis.
// Each stagger gets its own block of one array, along the last axis, so a
// single field argument covers all of them.
HD_INLINE Scalar
gather_coef(int d) {
  return d == 0 ? Scalar(1.25) : d == 1 ? Scalar(0.75) : d == 2 ? Scalar(-0.375) : Scalar(0.5);
}
HD_INLINE int
gather_base(int d) {
  return d == 0 ? 4 : 3;
}
constexpr int gather_block = 8;  // cells per stagger block along the last axis
constexpr int gather_ns = 8;     // samples per axis

buffer<Scalar>
gather_samples() {
  // Both sides of the centred-stencil switch at x = 1/2 and the neighbouring
  // representable values.
  buffer<Scalar> xs(gather_ns, Policy::data_mem_type());
  Scalar v[gather_ns] = {0,
                         Scalar(0.125),
                         Scalar(0.3),
                         std::nextafter(Scalar(0.5), Scalar(0)),
                         Scalar(0.5),
                         std::nextafter(Scalar(0.5), Scalar(1)),
                         Scalar(0.7),
                         std::nextafter(Scalar(1), Scalar(0))};
  for (int i = 0; i < gather_ns; ++i) xs[i] = v[i];
  xs.copy_to_device();
  return xs;
}

template <int Dim>
extent_t<Dim>
gather_extent() {
  if constexpr (Dim == 1) return extent(gather_block << 1);
  else if constexpr (Dim == 2) return extent(9, gather_block << 2);
  else return extent(9, 8, gather_block << 3);
}

template <int Dim>
multi_array<Scalar, Dim>
affine_blocks() {
  auto ext = gather_extent<Dim>();
  multi_array<Scalar, Dim> f(ext, Policy::data_mem_type());
  for (auto idx : f.indices()) {
    auto pos = idx.get_pos();
    stagger_t st(pos[Dim - 1] / gather_block);
    pos[Dim - 1] %= gather_block;
    Scalar v = gather_coef(0);
    for (int d = 0; d < Dim; ++d)
      v += gather_coef(d + 1) * (Scalar(pos[d]) + Scalar(0.5) * Scalar(1 - st[d]));
    f[idx] = v;
  }
  f.copy_to_device();
  return f;
}

template <int Dim>
HD_INLINE index_t<Dim>
block_index(int st) {
  index_t<Dim> p;
  for (int d = 0; d < Dim; ++d) p[d] = gather_base(d);
  p[Dim - 1] += gather_block * st;
  return p;
}

// For every stagger and every sample combination: deviation from the affine
// value of interp_t<1, Dim>, of interpolator<bspline<1>, Dim>, and in 2D of
// ks_linear_gather_2d.
template <int Dim>
std::array<Scalar, 3>
worst_affine_error() {
  auto ext = gather_extent<Dim>();
  auto f = affine_blocks<Dim>();
  auto xs = gather_samples();
  int per = 1;
  for (int d = 0; d < Dim; ++d) per *= gather_ns;
  const int count = per << Dim;
  buffer<Scalar> err(3 * count, Policy::data_mem_type());
  Policy::launch(
      [ext, per, count] LAMBDA(auto f, auto xs, auto err) {
        Policy::loop(0, count, [&] LAMBDA(int n) {
          int st = n / per;
          vec_t<Scalar, 3> x(0, 0, 0);
          Scalar exact = gather_coef(0);
          for (int d = 0, m = n % per; d < Dim; ++d, m /= gather_ns) {
            x[d] = xs[m % gather_ns];
            exact += gather_coef(d + 1) * (Scalar(gather_base(d)) + x[d]);
          }
          default_idx_t<Dim> idx(block_index<Dim>(st), ext);
          stagger_t stagger(st);
          err[3 * n] = interp_t<1, Dim>{}(x, f, idx, ext, stagger) - exact;
          err[3 * n + 1] =
              interpolator<bspline<1>, Dim>{}(x, f, idx, ext, stagger) - exact;
          if constexpr (Dim == 2)
            err[3 * n + 2] = ks_linear_gather_2d{}(x, f, idx, ext, stagger) - exact;
          else
            err[3 * n + 2] = 0;
        });
      },
      f, xs, err);
  Policy::sync_stream();
  err.copy_to_host();
  std::array<Scalar, 3> worst{0, 0, 0};
  for (int n = 0; n < count; ++n)
    for (int k = 0; k < 3; ++k)
      worst[k] = std::max(worst[k], std::abs(err[3 * n + k]));
  return worst;
}

TEST_CASE("KS gather and interp_t reproduce affine fields at every stagger",
          "[gr2d][gather]") {
  // A few float roundings of values near 4; the swapped centred weights were
  // off by up to a full cell times the gradient (>= 0.375 here).
  const Scalar tol = 4e-6f;
  auto e1 = worst_affine_error<1>();
  auto e2 = worst_affine_error<2>();
  auto e3 = worst_affine_error<3>();
  CAPTURE(e1[0], e1[1], e2[0], e2[1], e2[2], e3[0], e3[1]);
  CHECK(e1[0] <= tol);  // interp_t<1, 1>
  CHECK(e1[1] <= tol);  // interpolator<bspline<1>, 1>
  CHECK(e2[0] <= tol);  // interp_t<1, 2>
  CHECK(e2[1] <= tol);  // interpolator<bspline<1>, 2>
  CHECK(e2[2] <= tol);  // ks_linear_gather_2d
  CHECK(e3[0] <= tol);  // interp_t<1, 3>
  CHECK(e3[1] <= tol);  // interpolator<bspline<1>, 3>
}

TEST_CASE("Second KS gather matches interp_t exactly and bspline<1> closely",
          "[gr2d][gather]") {
  auto ext = extent(8, 7);
  Conf::multi_array_t field(ext, Policy::data_mem_type());
  for (auto idx : field.indices()) field[idx] = std::sin(0.71 * idx.linear);
  field.copy_to_device();
  auto xs = gather_samples();
  constexpr int count = 4 * gather_ns * gather_ns;
  buffer<Scalar> diff(2 * count, Policy::data_mem_type());
  Policy::launch(
      [ext] LAMBDA(auto f, auto xs, auto errors) {
        Policy::loop(0, count, [&] LAMBDA(int n) {
          vec_t<Scalar, 3> x(xs[n % gather_ns], xs[(n / gather_ns) % gather_ns], 0);
          stagger_t stagger(n / (gather_ns * gather_ns));
          Conf::idx_t idx(index_t<2>(4, 3), ext);
          auto ks = ks_linear_gather_2d{}(x, f, idx, ext, stagger);
          errors[2 * n] = ks - interp_t<1, 2>{}(x, f, idx, ext, stagger);
          errors[2 * n + 1] =
              ks - interpolator<bspline<1>, 2>{}(x, f, idx, ext, stagger);
        });
      },
      field, xs, diff);
  Policy::sync_stream();
  diff.copy_to_host();
  for (int n = 0; n < count; ++n) {
    CAPTURE(n);
    CHECK(diff[2 * n] == 0);  // same weights, same nesting
    CHECK(std::abs(diff[2 * n + 1]) <= 4e-7f);
  }
}

TEST_CASE("Centred gathers return the centre value at x = 1/2",
          "[gr2d][gather]") {
  // Centred values (L, C, R) = (2, 5, 8) along x around index 4, constant along
  // the other axes, which sit on nodes at x = 1/4 (weights 3/4 and 1/4 sum to 1
  // exactly). The swapped weights returned R = 8 at x = 1/2 and L = 2 just
  // below it.
  auto ext1 = extent(9);
  auto ext2 = extent(9, 8);
  auto ext3 = extent(9, 8, 7);
  multi_array<Scalar, 1> f1(ext1, Policy::data_mem_type());
  multi_array<Scalar, 2> f2(ext2, Policy::data_mem_type());
  multi_array<Scalar, 3> f3(ext3, Policy::data_mem_type());
  for (auto idx : f1.indices()) f1[idx] = 5 + 3 * (Scalar(idx.get_pos()[0]) - 4);
  for (auto idx : f2.indices()) f2[idx] = 5 + 3 * (Scalar(idx.get_pos()[0]) - 4);
  for (auto idx : f3.indices()) f3[idx] = 5 + 3 * (Scalar(idx.get_pos()[0]) - 4);
  f1.copy_to_device();
  f2.copy_to_device();
  f3.copy_to_device();
  buffer<Scalar> x0(3, Policy::data_mem_type());
  x0[0] = std::nextafter(Scalar(0.5), Scalar(0));
  x0[1] = Scalar(0.5);
  x0[2] = std::nextafter(Scalar(0.5), Scalar(1));
  x0.copy_to_device();
  buffer<Scalar> out(3 * 7, Policy::data_mem_type());
  Policy::launch(
      [ext1, ext2, ext3] LAMBDA(auto f1, auto f2, auto f3, auto x0, auto out) {
        Policy::loop(0, 3, [&] LAMBDA(int n) {
          vec_t<Scalar, 3> x(x0[n], Scalar(0.25), Scalar(0.25));
          default_idx_t<1> i1(index_t<1>(4), ext1);
          default_idx_t<2> i2(index_t<2>(4, 3), ext2);
          default_idx_t<3> i3(index_t<3>(4, 3, 3), ext3);
          auto* o = &out[7 * n];
          o[0] = interp_t<1, 1>{}(x, f1, i1, ext1, stagger_t(0b0));
          o[1] = interpolator<bspline<1>, 1>{}(x, f1, i1, ext1, stagger_t(0b0));
          o[2] = interp_t<1, 2>{}(x, f2, i2, ext2, stagger_t(0b10));
          o[3] = interpolator<bspline<1>, 2>{}(x, f2, i2, ext2, stagger_t(0b10));
          o[4] = ks_linear_gather_2d{}(x, f2, i2, ext2, stagger_t(0b10));
          o[5] = interp_t<1, 3>{}(x, f3, i3, ext3, stagger_t(0b110));
          o[6] = interpolator<bspline<1>, 3>{}(x, f3, i3, ext3, stagger_t(0b110));
        });
      },
      f1, f2, f3, x0, out);
  Policy::sync_stream();
  out.copy_to_host();
  const Scalar eps = 8 * std::numeric_limits<Scalar>::epsilon() * 5;
  for (int k = 0; k < 7; ++k) {
    CAPTURE(k, out[k], out[7 + k], out[14 + k]);
    CHECK(out[7 + k] == Scalar(5));               // x = 1/2 exactly
    CHECK(std::abs(out[k] - Scalar(5)) <= eps);   // just below 1/2
    CHECK(std::abs(out[14 + k] - Scalar(5)) <= eps);  // just above 1/2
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

TEST_CASE("KS radial excision conserves charge on the first dual cells",
          "[gr2d][ks_excision]") {
  using namespace Aperture;
  int smooth = 0;
  SECTION("raw Esirkepov flux") {}
  SECTION("five metric-weighted filter passes") { smooth = 5; }
  auto& env = sim_env();
  env.reset();
  env.params().add("N", std::vector<int64_t>{32, 48});
  env.params().add("guard", std::vector<int64_t>{3, 3});
  env.params().add("lower", std::vector<double>{0, 0});
  env.params().add("size", std::vector<double>{0.128, M_PI});
  env.params().add("bh_spin", 0.998);
  env.params().add("dt", 0.001);
  env.params().add("max_ptc_num", int64_t(16));
  env.params().add("sort_interval", int64_t(0));
  env.params().add("current_smoothing", int64_t(smooth));
  env.params().add("fld_output_interval", int64_t(1));
  env.params().add("rho_interval", int64_t(1));
  env.params().add("damping_length", int64_t(2));
  env.params().add("use_implicit", true);
  env.params().add("ks_inner_excision", true);
  env.params().add("q_e", 1.0);
  grid_ks_t<Conf> grid;
  env.register_system<Updater>(grid);
  env.register_system<Solver>(grid);
  env.init();
  particle_data_t* ptc;
  scalar_field<Conf> *rho, *div;
  vector_field<Conf>* j;
  env.get_data("particles", &ptc);
  env.get_data("Rho_total", &rho);
  env.get_data("divE", &div);
  env.get_data("J", &j);
  const int g = grid.guard[0];
  const auto ext = grid.extent();
  const auto start = Conf::idx(index_t<2>(g, 27), ext).linear;
  // The two opposite charges start at the same point, hence G^0=0.
  // The electron exits immediately and the positron stays on the mesh.
  for (int sp = 0; sp < 2; ++sp)
    ptc_append(typename Policy::exec_tag{}, *ptc, {0.08, 0.99999, 0},
               {sp == 0 ? Scalar(-8) : Scalar(30), 1, 1}, start, 2,
               gen_ptc_type_flag(sp == 0 ? PtcType::electron : PtcType::positron));
  buffer<uint32_t> cells(2, Policy::data_mem_type());
  for (int n = 0; n < 6; ++n) {
    env.update();
    rho->copy_to_host();
    div->copy_to_host();
    j->copy_to_host();
    Policy::launch([] LAMBDA(auto particles, auto result) {
      Policy::loop(0, 2, [&] LAMBDA(int i) { result[i] = particles.cell[i]; });
    }, *ptc, cells);
    Policy::sync_stream();
    cells.copy_to_host();
    REQUIRE(cells[0] == empty_cell);
    REQUIRE(cells[1] != empty_cell);
    double error = 0, signal = 0, wall_flux = 0;
    for (int y = 15; y <= 39; ++y) {
      auto wall = Conf::idx(index_t<2>(g - 1, y), ext);
      wall_flux += (*j)[0][wall] * grid.m_Ad[0][wall];
      for (int x = g; x < g + 8; ++x) {
        auto i = Conf::idx(index_t<2>(x, y), ext);
        error = std::max(error, std::abs(double((*rho)[0][i]) - (*div)[0][i]));
        signal = std::max(signal, std::abs(double((*rho)[0][i])));
      }
    }
    CAPTURE(smooth, n, signal, error, wall_flux);
    REQUIRE(signal > 0);
    CHECK(error < 24 * std::numeric_limits<Scalar>::epsilon() * signal);
    // A negative charge of weight two leaves toward decreasing radius.
    // The remaining positive particle has zero shape outside the wall.
    const double expected_flux = n == 0 ? 2 * grid.cell_size() / 0.001 : 0;
    CHECK(std::abs(wall_flux - expected_flux) <
          12 * std::numeric_limits<Scalar>::epsilon() * (1 + expected_flux));
  }
}

TEST_CASE("KS particles reflect and conserve charge at both physical poles",
          "[gr2d][ks_axis2d]") {
  using namespace Aperture;
  int smooth = 0;
  bool exact_axis = false;
  SECTION("raw current") {}
  SECTION("regular meridional orbit at the pole") { exact_axis = true; smooth = 5; }
  SECTION("production five-pass current filter") { smooth = 5; }
  auto& env = sim_env();
  env.reset();
  constexpr int nr = 32, nt = 48, g = 3;
  env.params().add("N", std::vector<int64_t>{nr, nt});
  env.params().add("guard", std::vector<int64_t>{g, g});
  env.params().add("lower", std::vector<double>{std::log(3.), 0});
  env.params().add("size", std::vector<double>{0.32, M_PI});
  env.params().add("bh_spin", exact_axis ? 0.0 : 0.998);
  env.params().add("dt", 0.005);
  env.params().add("max_ptc_num", int64_t(16));
  env.params().add("sort_interval", int64_t(0));
  env.params().add("current_smoothing", int64_t(smooth));
  env.params().add("fld_output_interval", int64_t(1));
  env.params().add("rho_interval", int64_t(1));
  env.params().add("damping_length", int64_t(2));
  env.params().add("use_implicit", true);
  env.params().add("ks_inner_excision", true);
  env.params().add("q_e", 1.);
  grid_ks_t<Conf> grid;
  auto photons = env.register_data<photon_data_t>("photons", 2, Policy::data_mem_type());
  env.register_data<scalar_field<Conf>>("Rho_ph", grid, field_type::vert_centered,
                                        Policy::data_mem_type());
  env.register_system<Updater>(grid);
  env.register_system<Solver>(grid);
  env.init();
  particle_data_t* ptc;
  scalar_field<Conf> *rho, *div, *electrons, *positrons;
  env.get_data("particles", &ptc);
  env.get_data("Rho_total", &rho);
  env.get_data("divE", &div);
  env.get_data("Rho_e", &electrons);
  env.get_data("Rho_p", &positrons);
  vector_field<Conf>* current;
  env.get_data("J", &current);
  const auto ext = grid.extent();
  for (int pole = 0; pole < 2; ++pole) {
    const auto start = Conf::idx(index_t<2>(g + nr / 2, pole ? g + nt - 1 : g), ext);
    const Scalar sign = pole ? 1 : -1;
    // Equal and opposite charges start co-located (initial Gauss residual zero).
    // Only the fast electron crosses on the first step. The positron moves away.
    const Scalar y = exact_axis ? (pole ? std::nextafter(Scalar(1), Scalar(0)) : Scalar(0))
                                : (pole ? Scalar(0.999) : Scalar(0.001));
    for (int sp = 0; sp < 2; ++sp)
      ptc_append(typename Policy::exec_tag{}, *ptc, {0.3, y, 0},
                 {0, sign * (sp ? -1 : 8), 0}, start.linear, 0.25,
                 gen_ptc_type_flag(sp ? PtcType::positron : PtcType::electron));
    ptc_append(typename Policy::exec_tag{}, *photons, {0.3, y, 0}, {0, sign * 8, 0},
               start.linear, 1, 0);
  }
  buffer<Scalar> state(6 * 5, Policy::data_mem_type());
  for (int step = 0; step < 6; ++step) {
    env.update();
    rho->copy_to_host();
    div->copy_to_host();
    electrons->copy_to_host();
    positrons->copy_to_host();
    if (exact_axis) current->copy_to_host();
    auto read_state = [&](auto& data, int count, int offset) {
      Policy::launch([=] LAMBDA(auto particles, auto out) {
        Policy::loop(0, count, [&] LAMBDA(int i) {
          const int k = 5 * (offset + i);
          out[k] = particles.cell[i] != empty_cell;
          out[k + 1] = particles.p2[i];
          out[k + 2] = particles.x2[i];
          out[k + 3] = particles.x3[i];
          out[k + 4] = particles.E[i];
        });
      }, data, state);
    };
    read_state(*ptc, 4, 0);
    read_state(*photons, 2, 4);
    Policy::sync_stream();
    state.copy_to_host();
    for (int i = 0; i < 6; ++i) {
      CAPTURE(step, smooth, i);
      REQUIRE(state[5 * i] == 1);
      for (int k = 1; k < 5; ++k) REQUIRE(std::isfinite(state[5 * i + k]));
      CHECK(state[5 * i + 2] >= 0);
      CHECK(state[5 * i + 2] < 1);
      if (step == 0 && (i % 2 == 0 || i >= 4)) {
        CHECK((i == 0 || i == 4 ? 1 : -1) * state[5 * i + 1] > 0);
        CHECK(std::abs(state[5 * i + 3]) > 3);
      }
    }
    for (int pole = 0; pole < 2; ++pole) {
      double signal = 0, error = 0, charge_scale = 0;
      std::array<double, 8> row_error{};
      for (int j = 0; j < 8; ++j) {
        const int y = pole ? g + nt - j : g + j;
        for (int x = g; x < g + nr; ++x) {
          auto i = Conf::idx(index_t<2>(x, y), ext);
          const double q = (*rho)[0][i], d = (*div)[0][i];
          if (exact_axis) CHECK((*current)[2][i] == 0);
          REQUIRE(std::isfinite(d));
          REQUIRE(std::isfinite(q));
          row_error[j] = std::max(row_error[j], std::abs(d - q));
          error = std::max(error, row_error[j]);
          charge_scale = std::max(charge_scale, std::abs(double((*electrons)[0][i])) +
                                               std::abs(double((*positrons)[0][i])));
          signal = std::max(signal, std::abs(q));
        }
      }
      CAPTURE(step, smooth, exact_axis, pole, signal, error, charge_scale,
              row_error[0], row_error[1]);
      REQUIRE(signal > 0);
      CHECK(error < 4 * std::numeric_limits<Scalar>::epsilon() * charge_scale);
    }
  }
}

TEST_CASE("3D KS retains its half-cell absorbing polar buffer", "[gr2d][ks_axis3d]") {
  using namespace Aperture;
  using C = Config<3>;
#if defined(__HIPCC__) || defined(__CUDACC__)
  using P = exec_policy_gpu<C>;
#else
  using P = exec_policy_host<C>;
#endif
  auto& env = sim_env();
  env.reset();
  env.params().add("N", std::vector<int64_t>{8, 8, 4});
  env.params().add("guard", std::vector<int64_t>{2, 2, 2});
  env.params().add("size", std::vector<double>{0.2, M_PI, 2 * M_PI});
  env.params().add("lower", std::vector<double>{0, 0, 0});
  grid_ks_t<C> grid;
  P::set_grid(grid);
  coord_policy_gr_ks_sph<C> policy(grid);
  particle_data_t particles(4, P::data_mem_type());
  const auto ext = grid.extent();
  for (int i = 0; i < 4; ++i) {
    const auto idx = C::idx(index_t<3>(3, i < 2 ? 2 : 9, 3), ext);
    ptc_append(typename P::exec_tag{}, particles, {0.5, i % 2 ? 0.75 : 0.25, 0.5},
               {0, 0, 0}, idx.linear, 1, 0);
  }
  policy.clear_excluded_ptc(P{}, particles);
  buffer<uint32_t> cells(4, P::data_mem_type());
  P::launch([] LAMBDA(auto ptc, auto out) {
    P::loop(0, 4, [&] LAMBDA(int i) { out[i] = ptc.cell[i]; });
  }, particles, cells);
  P::sync_stream();
  cells.copy_to_host();
  CHECK(cells[0] == empty_cell);
  CHECK(cells[1] != empty_cell);
  CHECK(cells[2] != empty_cell);
  CHECK(cells[3] == empty_cell);
}
