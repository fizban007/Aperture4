/*
 * Copyright (c) 2020 Alex Chen.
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

#include "core/cuda_control.h"
#include "core/math.hpp"
#include "systems/physics/metric_kerr_schild.hpp"
#include "utils/util_functions.h"
#include "utils/vec.hpp"

namespace Aperture {

// Momentum gradient shared by the standalone RHS and the fused 2D midpoint.
template <typename value_t>
HD_INLINE vec_t<value_t, 3>
geodesic_ks_gradient(value_t a, value_t r, value_t sth, value_t cth,
                     value_t alpha, value_t u0, value_t rho2,
                     const vec_t<value_t, 3>& u) {
  vec_t<value_t, 3> result;
  result[2] = 0;
  // first term -\alpha u^0 \partial_i \alpha
  value_t factor = math::sqrt(cube(1.0f + 2.0f * r / rho2)) * square(rho2);
  result[0] = -alpha * u0 * (r * r - square(a * cth)) / factor;
  result[1] = alpha * u0 * 2.0f * a * a * r * sth * cth / factor;

  // second term u_r \partial_i \beta^r
  factor = square(2.0f * r + rho2);
  result[0] += u[0] * 2.0f * (square(a * cth) - r * r) / factor;
  result[1] += u[0] * 4.0f * a * a * r * sth * cth / factor;

  // third term -u_ju_k \partial_i \gamma^jk
  value_t rho2p2r = rho2 + 2.0f * r;
  value_t a2r2 = a * a + r * r;
  result[0] -=
      (u[0] * u[0] *
           ((r - r * a2r2 / rho2) / rho2 +
            (2.0f * r * (1.0f + r) / rho2p2r - 1.0f) / rho2p2r) -
       r / square(rho2) *
           (u[1] * u[1] + 2.0f * a * u[0] * u[2] + u[2] * u[2] / square(sth))) /
      u0;
  result[1] -= (u[0] * u[0] * a * a * sth * cth *
                    (a2r2 / square(rho2) - 2.0f * r / square(rho2p2r)) +
                a * a * sth * cth / square(rho2) *
                    (u[1] * u[1] + 2.0f * a * u[0] * u[2]) -
                (rho2 - square(a * sth)) * cth / (square(rho2) * cube(sth)) *
                    u[2] * u[2]) /
               u0;

  return result;
}

template <typename value_t = Scalar>
HOST_DEVICE vec_t<value_t, 3>
geodesic_ks_u_rhs(value_t a, const vec_t<value_t, 3>& x,
                  const vec_t<value_t, 3>& u, bool is_photon = false) {
  using metric = Metric_KS::spatial<value_t>;

  value_t r = x[0];
  value_t th = x[1];
  // regularize theta from the axis
  // if (th < 1.0e-5f) th = 1.0e-5f;
  // if (th > M_PI - 1.0e-5f) th = M_PI - 1.0e-5f;

  value_t sth = math::sin(th);
  value_t cth = math::cos(th);
  value_t alpha = metric::alpha(a, r, sth, cth);
  value_t u0 = metric::u0(a, r, sth, cth, u, is_photon);
  value_t rho2 = metric::rho2(a, r, sth, cth);

  return geodesic_ks_gradient(a, r, sth, cth, alpha, u0, rho2, u);
}

template <typename value_t = Scalar>
HOST_DEVICE vec_t<value_t, 3>
geodesic_ks_x_rhs(value_t a, const vec_t<value_t, 3>& x,
                  const vec_t<value_t, 3>& u, bool is_photon = false) {
  using metric = Metric_KS::spatial<value_t>;
  vec_t<value_t, 3> result;

  value_t r = x[0];
  value_t th = x[1];
  // regularize theta from the axis
  // if (th < 1.0e-5f) th = 1.0e-5f;
  // if (th > M_PI - 1.0e-5f) th = M_PI - 1.0e-5f;

  value_t sth = math::sin(th);
  value_t cth = math::cos(th);
  value_t u0 = metric::u0(a, r, sth, cth, u, is_photon);
  value_t rho2 = metric::rho2(a, r, sth, cth);

  result[0] = (metric::gu11(a, r, sth, cth) * u[0] + a * u[2] / rho2) / u0 -
              metric::beta1(a, r, sth, cth);
  result[1] = u[1] / rho2 / u0;
  result[2] = (u[2] / square(sth) + a * u[0]) / rho2 / u0;

  return result;
}

}  // namespace Aperture
