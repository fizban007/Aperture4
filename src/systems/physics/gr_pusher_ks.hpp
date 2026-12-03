/*
 * Copyright (c) 2021 Alex Chen.
 * This file is part of Aperture (https://github.com/fizban007/Aperture4.git).
 *
 * Aperture is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Aperture is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include <limits>

#include "core/cuda_control.h"
#include "core/math.hpp"
#include "systems/physics/geodesic_ks.hpp"
#include "systems/physics/metric_kerr_schild.hpp"
#include "systems/physics/pushers.hpp"  // vay_pusher (gr_ks_vay_update)

namespace Aperture {

// =========================================================================
// Grid-free GR (Kerr-Schild spherical) particle push primitives.
//
// Coordinate and momentum conventions:
//
//   x = (r, θ, φ)  — the PHYSICAL Kerr-Schild spherical chart (not code
//                    coordinates; any log-r remapping is the caller's
//                    business);
//   u = (u_r, u_θ, u_φ)  — COVARIANT spatial 4-velocity per unit mass;
//   gamma = u^0 = dt/dτ  — recomputed from u via Metric_KS::u0, never
//                    integrated (mass shell preserved by construction);
//   E, B  — CONTRAVARIANT D^i, B^i in the KS coordinate basis;
//   dt    — COORDINATE time.
//
// gr_ks_boris_update: closed-form Boris kick.  α multiplies only the
// electric kick; there is no β anywhere in the kick — the shift drift
// lives entirely in the geodesic position advance (geodesic_ks_x_rhs).
//
// gr_ks_geodesic_advance: implicit midpoint on (x, u) jointly, solved
// by n_iter Picard sweeps (default 5).  u_φ is exactly conserved
// (axisymmetric metric — geodesic_ks_u_rhs sets that component to 0).
// =========================================================================

// Quantities shared by the spatial velocity, momentum gradient and Boris
// rotations at a single physical (r, theta) in the spherical 2D policy.
template <typename T>
struct ks_metric_2d {
  T a, r, sth, cth, rho2, inv_rho2, g11, alpha, beta, gu11;

  // A spherical chart has no invertible phi basis exactly at a pole. Use
  // the one-sided metric within one angular roundoff unit only. Positions
  // and the charge shape retain their actual cell coordinates.
  HD_INLINE static T polar_sine(T theta) {
    const T s = math::sin(theta);
    constexpr T eps = std::numeric_limits<T>::epsilon();
    if (math::abs(s) >= eps) return s;
    return theta < T(0) || theta > T(M_PI) ? -eps : eps;
  }

  HD_INLINE ks_metric_2d(T spin, T radius, T theta, bool regular_poles = true)
      : a(spin),
        r(radius),
        sth(regular_poles ? polar_sine(theta) : math::sin(theta)),
        cth(math::cos(theta)),
        rho2(r * r + a * a * cth * cth),
        inv_rho2(T(1) / rho2),
        g11(T(1) + T(2) * r * inv_rho2),
        alpha(T(1) / math::sqrt(g11)),
        beta(T(2) * r / (rho2 + T(2) * r)),
        gu11((a * a + r * r) * inv_rho2 - beta) {}

  HD_INLINE T u0(const vec_t<T, 3> &u, bool photon = false) const {
    const T norm = gu11 * u[0] * u[0] +
                   inv_rho2 * (u[1] * u[1] + u[2] * (u[2] / square(sth)) +
                               T(2) * a * u[0] * u[2]);
    return math::sqrt(norm + (photon ? T(0) : T(1))) / alpha;
  }
};

template <typename value_t, bool spherical_2d = false>
HOST_DEVICE void
gr_ks_boris_update(value_t a, const vec_t<value_t, 3> &x, vec_t<value_t, 3> &u,
                   value_t &gamma, const vec_t<value_t, 3> &B,
                   const vec_t<value_t, 3> &D, value_t dt, value_t e_over_m) {
  using metric = Metric_KS::spatial<value_t>;
  const ks_metric_2d<value_t> position(a, x[0], x[1], spherical_2d);
  const auto sth = position.sth, cth = position.cth;
  const auto alpha =
      spherical_2d ? position.alpha : metric::alpha(a, x[0], sth, cth);
  const auto g_11 =
      spherical_2d ? position.g11 : metric::g_11(a, x[0], sth, cth);
  const auto g_22 =
      spherical_2d ? position.rho2 : metric::g_22(a, x[0], sth, cth);
  const auto g_13 =
      spherical_2d ? -a * square(sth) * g_11 : metric::g_13(a, x[0], sth, cth);
  const auto g_33 = spherical_2d ? metric::Sigma(a, x[0], sth, cth) *
                                       square(sth) * position.inv_rho2
                                 : metric::g_33(a, x[0], sth, cth);
  const auto gu11 =
      spherical_2d ? position.gu11 : metric::gu11(a, x[0], sth, cth);
  const auto gu22 =
      spherical_2d ? position.inv_rho2 : metric::gu22(a, x[0], sth, cth);
  const auto gu33 =
      spherical_2d ? gu22 / square(sth) : metric::gu33(a, x[0], sth, cth);
  const auto gu13 = spherical_2d ? a * gu22 : metric::gu13(a, x[0], sth, cth);
  const auto sqrtg = spherical_2d ? position.rho2 * sth / alpha
                                  : metric::sqrt_gamma(a, x[0], sth, cth);

  vec_t<value_t, 3> D_l(0.0f);
  D_l[0] = g_11 * D[0] + g_13 * D[2];
  D_l[1] = g_22 * D[1];
  D_l[2] = g_33 * D[2] + g_13 * D[0];
  D_l *= 0.5f * dt * e_over_m * alpha;

  vec_t<value_t, 3> u_minus = u + D_l;

  vec_t<value_t, 3> t = B * 0.5f * dt * e_over_m /
                        (spherical_2d ? position.u0(u_minus)
                                      : metric::u0(a, x[0], sth, cth, u_minus));
  value_t t2 = g_11 * t[0] * t[0] + g_22 * t[1] * t[1] + g_33 * t[2] * t[2] +
               2.0f * g_13 * t[0] * t[2];
  value_t s = 2.0f / (1.0f + t2);

  vec_t<value_t, 3> u_prime = u_minus;
  u_prime[0] += sqrtg * (gu22 * u_minus[1] * t[2] -
                         (gu33 * u_minus[2] + gu13 * u_minus[0]) * t[1]);
  u_prime[1] += sqrtg * ((gu33 * u_minus[2] + gu13 * u_minus[0]) * t[0] -
                         (gu11 * u_minus[0] + gu13 * u_minus[2]) * t[2]);
  u_prime[2] += sqrtg * ((gu11 * u_minus[0] + gu13 * u_minus[2]) * t[1] -
                         gu22 * u_minus[1] * t[0]);

  u = u_minus + D_l;
  u[0] += sqrtg *
          (gu22 * u_prime[1] * t[2] -
           (gu33 * u_prime[2] + gu13 * u_prime[0]) * t[1]) *
          s;
  u[1] += sqrtg *
          ((gu33 * u_prime[2] + gu13 * u_prime[0]) * t[0] -
           (gu11 * u_prime[0] + gu13 * u_prime[2]) * t[2]) *
          s;
  u[2] += sqrtg *
          ((gu11 * u_prime[0] + gu13 * u_prime[2]) * t[1] -
           gu22 * u_prime[1] * t[0]) *
          s;
  gamma = spherical_2d ? position.u0(u) : metric::u0(a, x[0], sth, cth, u, false);
}

template <typename value_t>
HOST_DEVICE void
gr_ks_vay_update(value_t a, const vec_t<value_t, 3> &x, vec_t<value_t, 3> &u,
                 value_t &gamma, const vec_t<value_t, 3> &B,
                 const vec_t<value_t, 3> &D, value_t dt, value_t e_over_m) {
  value_t sth = math::sin(x[1]);
  value_t cth = math::cos(x[1]);
  vec_t<value_t, 4> u_4;
  u_4[0] = Metric_KS::u_0(a, x[0], sth, cth, u, false);
  u_4[1] = u[0];
  u_4[2] = u[1];
  u_4[3] = u[2];

  auto u_fido = Metric_KS::convert_to_FIDO_lower(u_4, a, x[0], sth, cth);
  u_fido[0] = -u_fido[0]; // convert u_0 to gamma
  value_t g_11 = Metric_KS::g_11(a, x[0], sth, cth);
  value_t g_22 = Metric_KS::g_22(a, x[0], sth, cth);
  value_t g_33 = Metric_KS::g_33(a, x[0], sth, cth);
  value_t g_13 = Metric_KS::g_13(a, x[0], sth, cth);
  value_t sqrt_g11 = math::sqrt(g_11);
  value_t sqrt_g22 = math::sqrt(g_22);
  value_t sqrt_factor = math::sqrt(g_33 - g_13 * g_13 / g_11);

  value_t E1 = (D[0] * g_11 + D[2] * g_13) / sqrt_g11;
  value_t E2 = D[1] * sqrt_g22;
  value_t E3 = D[2] * sqrt_factor;
  value_t B1 = (B[0] * g_11 + B[2] * g_13) / sqrt_g11;
  value_t B2 = B[1] * sqrt_g22;
  value_t B3 = B[2] * sqrt_factor;

  vay_pusher pusher;
  pusher(u_fido[1], u_fido[2], u_fido[3], u_fido[0], E1, E2, E3, B1, B2, B3,
         dt * e_over_m * 0.5f, dt);
  u_fido[0] = -u_fido[0]; // convert gamma back to u_0

  u_4 = Metric_KS::convert_from_FIDO_lower(u_fido, a, x[0], sth, cth);
  u[0] = u_4[1];
  u[1] = u_4[2];
  u[2] = u_4[3];
  gamma = Metric_KS::u0(a, x[0], sth, cth, u, false);
}

template <typename value_t>
HOST_DEVICE void
gr_ks_momentum_advance(value_t a, value_t dt, vec_t<value_t, 3> &x,
                       vec_t<value_t, 3> &u, bool is_photon = false,
                       int n_iter = 3) {
  vec_t<value_t, 3> u0 = u, u1 = u;

  for (int i = 0; i < n_iter; i++) {
    // auto x_tmp = (x0 + x) * 0.5;
    auto u_tmp = (u0 + u1) * 0.5;
    u1 = u0 + geodesic_ks_u_rhs(a, x, u_tmp, is_photon) * dt;
  }
  u = u1;
}

// WARNING: carried over verbatim, UNUSED, and KNOWN-BUGGY — the update
// below calls geodesic_ks_u_rhs where it should call geodesic_ks_x_rhs.
// Kept only so the extraction is a pure move; do not use without fixing.
template <typename value_t>
HOST_DEVICE void
gr_ks_position_advance(value_t a, value_t dt, vec_t<value_t, 3> &x,
                       vec_t<value_t, 3> &u, bool is_photon = false,
                       int n_iter = 3) {
  vec_t<value_t, 3> x0 = x, x1 = x;

  for (int i = 0; i < n_iter; i++) {
    auto x_tmp = (x0 + x1) * 0.5;
    // auto u_tmp = (u0 + u1) * 0.5;
    x1 = x0 + geodesic_ks_u_rhs(a, x_tmp, u, is_photon) * dt;
  }
  x = x1;
}

// Return the final midpoint radial increment before it is rounded into x[0].
template <typename value_t>
HOST_DEVICE value_t
gr_ks_geodesic_advance(value_t a, value_t dt, vec_t<value_t, 3> &x,
                       vec_t<value_t, 3> &u, bool is_photon = false,
                       int n_iter = 5) {
  vec_t<value_t, 3> x0 = x, x1 = x;
  vec_t<value_t, 3> u0 = u, u1 = u;

  // if (is_photon) {
  //   // Use simple RK4 for photon
  //   auto kx1 = geodesic_ks_x_rhs(a, x, u, is_photon);
  //   auto ku1 = geodesic_ks_u_rhs(a, x, u, is_photon);
  //   auto kx2 = geodesic_ks_x_rhs(a, x + 0.5f * dt * kx1, u + 0.5f * dt * ku1,
  //                                 is_photon);
  //   auto ku2 = geodesic_ks_u_rhs(a, x + 0.5f * dt * kx1, u + 0.5f * dt * ku1,
  //                                 is_photon);
  //   auto kx3 = geodesic_ks_x_rhs(a, x + 0.5f * dt * kx2, u + 0.5f * dt * ku2,
  //                                 is_photon);
  //   auto ku3 = geodesic_ks_u_rhs(a, x + 0.5f * dt * kx2, u + 0.5f * dt * ku2,
  //                                 is_photon);
  //   auto kx4 = geodesic_ks_x_rhs(a, x + dt * kx3, u + dt * ku3, is_photon);
  //   auto ku4 = geodesic_ks_u_rhs(a, x + dt * kx3, u + dt * ku3, is_photon);

  //   x = x0 + (dt / 6.0f) * (kx1 + 2.0f * kx2 + 2.0f * kx3 + kx4);
  //   u = u0 + (dt / 6.0f) * (ku1 + 2.0f * ku2 + 2.0f * ku3 + ku4);
  //   // printf("x is %f, %f, %f, u is %f, %f, %f\n", x[0], x[1], x[2], u[0], u[1], u[2]);
  //   // printf("u_0 is %f\n", Metric_KS::u_0(a, x[0], x[1], u));
  // } else {
    // Use predictor-corrector for particle
    value_t dr = 0;
    for (int i = 0; i < n_iter; i++) {
      auto x_tmp = (x0 + x1) * 0.5;
      auto u_tmp = (u0 + u1) * 0.5;
      auto dx = geodesic_ks_x_rhs(a, x_tmp, u_tmp, is_photon) * dt;
      dr = dx[0];
      x1 = x0 + dx;
      u1 = u0 + geodesic_ks_u_rhs(a, x_tmp, u_tmp, is_photon) * dt;
    }
    // printf("x is %f, %f, %f, u is %f, %f, %f\n", x1[0], x1[1], x1[2], u1[0], u1[1], u1[2]);
    // printf("u_0 is %f\n", Metric_KS::u_0(a, x1[0], x1[1], u1));
    x = x1;
    u = u1;
    return dr;
    // }
}

// Axisymmetry makes phi cyclic and u_phi constant. Test the change in
// midpoint derivatives before adding dt * velocity to a rounded position.
template <typename T>
struct ks_midpoint_result {
  T dr;
  int sweeps;
  T dtheta;
};

template <typename T>
HD_INLINE ks_midpoint_result<T>
gr_ks_geodesic_advance_2d(T a, T dt, vec_t<T, 3> &x, vec_t<T, 3> &u,
                          bool photon, T tol) {
  vec_t<T, 3> velocity(T(0)), force(T(0));
  int sweeps = 0;
  while (sweeps < 5) {
    const T r = x[0] + (dt * T(0.5)) * velocity[0];
    const T th = x[1] + (dt * T(0.5)) * velocity[1];
    const auto um = u + force * (dt * T(0.5));
    const ks_metric_2d<T> m(a, r, th);
    const T u0 = m.u0(um, photon);
    const T inv_u0 = T(1) / u0;
    const T angular = m.inv_rho2 * inv_u0;
    const vec_t<T, 3> next_v(
        (m.gu11 * um[0] + a * um[2] * m.inv_rho2) * inv_u0 - m.beta,
        um[1] * angular, (um[2] / square(m.sth) + a * um[0]) * angular);
    const auto next_f =
        geodesic_ks_gradient(a, r, m.sth, m.cth, m.alpha, u0, m.rho2, um);
    ++sweeps;
    bool converged = tol > 0 && sweeps > 1;
    if (converged) {
      for (int k = 0; k < 3; ++k)
        converged &= math::abs(next_v[k] - velocity[k]) <
                     tol * (T(1) + math::abs(next_v[k]));
      for (int k = 0; k < 2; ++k)
        converged &= math::abs(next_f[k] - force[k]) <
                     tol * (T(1) + math::abs(next_f[k]));
    }
    velocity = next_v;
    force = next_f;
    if (converged) break;
  }
  x += velocity * dt;
  u += force * dt;
  return {velocity[0] * dt, sweeps, velocity[1] * dt};
}

}  // namespace Aperture
