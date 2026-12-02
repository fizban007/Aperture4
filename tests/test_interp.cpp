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

#include "catch2/catch_all.hpp"
#include "core/multi_array.hpp"
#include "utils/interpolation.hpp"
#include "utils/logger.h"
#include <algorithm>
#include <cmath>
#include <limits>

using namespace Aperture;

namespace {

// Field values sit at i + (1 - stagger) / 2 along each axis: on the integer
// node for stagger 1 and at the cell centre for stagger 0.
template <typename T>
T
node(int i, int stagger) {
  return T(i) + T(0.5) * T(1 - stagger);
}

// Linear interpolation reproduces an affine field exactly, so an affine field
// gives an absolute reference that does not depend on any interpolator.
constexpr double coef[4] = {1.25, 0.75, -0.375, 0.5};
constexpr int base[3] = {4, 3, 3};

template <int Dim>
extent_t<Dim>
test_extent() {
  if constexpr (Dim == 1) return extent(9);
  else if constexpr (Dim == 2) return extent(9, 8);
  else return extent(9, 8, 7);
}

template <int Dim>
index_t<Dim>
test_index() {
  if constexpr (Dim == 1) return index(base[0]);
  else if constexpr (Dim == 2) return index(base[0], base[1]);
  else return index(base[0], base[1], base[2]);
}

// Positions on both sides of the centred-stencil switch at x = 1/2, including
// the neighbouring representable values.
template <typename T>
std::vector<T>
samples() {
  return {T(0),
          T(0.125),
          T(0.3),
          std::nextafter(T(0.5), T(0)),
          T(0.5),
          std::nextafter(T(0.5), T(1)),
          T(0.7),
          std::nextafter(T(1), T(0))};
}

template <typename T, int Dim>
void
check_affine(T tol) {
  auto ext = test_extent<Dim>();
  auto v = make_multi_array<T>(ext, MemType::host_only);
  auto idx = default_idx_t<Dim>(test_index<Dim>(), ext);
  auto xs = samples<T>();
  int ns = xs.size(), total = 1;
  for (int d = 0; d < Dim; d++) total *= ns;

  for (int st = 0; st < (1 << Dim); st++) {
    stagger_t stagger(st);
    for (auto n : v.indices()) {
      auto pos = n.get_pos();
      T val = coef[0];
      for (int d = 0; d < Dim; d++) val += coef[d + 1] * node<T>(pos[d], stagger[d]);
      v[n] = val;
    }
    T worst_t = 0, worst_b = 0;
    int at_t = -1, at_b = -1;
    for (int k = 0; k < total; k++) {
      vec_t<T, 3> x(0, 0, 0);
      T exact = coef[0];
      for (int d = 0, m = k; d < Dim; d++, m /= ns) {
        x[d] = xs[m % ns];
        exact += coef[d + 1] * (T(base[d]) + x[d]);
      }
      T et = std::abs(interp_t<1, Dim>{}(x, v, idx, ext, stagger) - exact);
      T eb = std::abs(interpolator<bspline<1>, Dim>{}(x, v, idx, ext, stagger) -
                      exact);
      if (et > worst_t) worst_t = et, at_t = k;
      if (eb > worst_b) worst_b = eb, at_b = k;
    }
    CAPTURE(Dim, st, at_t, at_b, sizeof(T));
    CHECK(worst_t <= tol);
    CHECK(worst_b <= tol);
  }
}

// Centred values (L, C, R) = (2, 5, 8) along x, constant along the other axes
// (integer nodes, x = 1/4, whose weights 3/4 and 1/4 sum to 1 exactly).
template <typename T, int Dim>
void
check_centre_sentinel() {
  auto ext = test_extent<Dim>();
  auto v = make_multi_array<T>(ext, MemType::host_only);
  auto idx = default_idx_t<Dim>(test_index<Dim>(), ext);
  for (auto n : v.indices()) v[n] = T(5) + T(3) * T(n.get_pos()[0] - base[0]);
  stagger_t stagger((1 << Dim) - 2);  // x centred, the rest on nodes
  auto at = [&](T x0) {
    vec_t<T, 3> x(x0, Dim > 1 ? T(0.25) : T(0), Dim > 2 ? T(0.25) : T(0));
    return std::make_pair(interp_t<1, Dim>{}(x, v, idx, ext, stagger),
                          interpolator<bspline<1>, Dim>{}(x, v, idx, ext, stagger));
  };
  CAPTURE(Dim, sizeof(T));
  // Exactly the centre value at x = 1/2 (the swapped weights returned R = 8).
  CHECK(at(T(0.5)).first == T(5));
  CHECK(at(T(0.5)).second == T(5));
  // Continuous across 1/2 (the swapped weights jumped from L = 2 to R = 8).
  T eps = 8 * std::numeric_limits<T>::epsilon() * 5;
  for (T x0 : {std::nextafter(T(0.5), T(0)), std::nextafter(T(0.5), T(1))}) {
    CHECK(std::abs(at(x0).first - T(5)) <= eps);
    CHECK(std::abs(at(x0).second - T(5)) <= eps);
  }
  // Half a cell to either side lands on L and R.
  CHECK(std::abs(at(T(0)).first - T(3.5)) <= eps);
  CHECK(std::abs(at(std::nextafter(T(1), T(0))).first - T(6.5)) <= eps);
}

}  // namespace

TEST_CASE("Linear interp_t matches bspline<1> and affine fields at every stagger",
          "[interp][centered]") {
  check_affine<double, 1>(1e-12);
  check_affine<double, 2>(1e-12);
  check_affine<double, 3>(1e-12);
  check_affine<float, 1>(4e-6f);
  check_affine<float, 2>(4e-6f);
  check_affine<float, 3>(4e-6f);
}

TEST_CASE("Centred linear interpolation returns the centre value at x = 1/2",
          "[interp][centered]") {
  check_centre_sentinel<double, 1>();
  check_centre_sentinel<double, 2>();
  check_centre_sentinel<double, 3>();
  check_centre_sentinel<float, 1>();
  check_centre_sentinel<float, 2>();
  check_centre_sentinel<float, 3>();
}

TEST_CASE("1D linear interpolation", "[interp]") {
  auto ext = extent(4);
  auto v = make_multi_array<double>(ext, MemType::host_only);
  auto interp = interpolator<bspline<1>, 1>{};

  v[0] = 3.0;
  v[1] = 4.0;
  v[2] = 5.0;
  v[3] = 6.0;
  auto idx = v.get_idx(1);
  // auto pos = idx.get_pos();
  REQUIRE(interp(vec_t<float, 3>(0.1, 0.2, 0.3), v, idx, ext) ==
          Catch::Approx(0.1 * 5.0 + 0.9 * 4.0));
}

TEST_CASE("2D cubic interpolation", "[interp]") {
  auto ext = extent(4, 4);
  auto v = make_multi_array<double>(ext, MemType::host_only);
  auto interp = interpolator<bspline<3>, 2>{};

  v.assign(1.0);
  auto idx = v.get_idx(1, 1);
  double a = interp(vec_t<float, 3>(0.3, 0.4, 0.5), v, idx, ext);
  REQUIRE(a == Catch::Approx(1.0));

  v.emplace(0, {1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 6.0, 4.0,
                5.0, 6.0, 7.0});
  a = interp(vec_t<double, 3>(0.0, 1.0, 0.5), v, idx, ext);
  REQUIRE(a == Catch::Approx(4.0));
}

TEST_CASE("3D linear interpolation", "[interp]") {
  auto ext = extent(4, 4, 4);
  auto v = make_multi_array<double>(ext, MemType::host_only);
  auto interp = interp_t<1, 3>{};

  for (auto idx : v.indices()) {
    auto pos = idx.get_pos();
    v[idx] = pos[0] + 0.1 * pos[1] + 0.2 * pos[2];
  }

  auto idx = default_idx_t<3>(index(2, 2, 2), ext);
  auto x = vec_t<double, 3>(0.3, 0.45, 0.65);
  auto a = interp(x, v, idx, ext);

  REQUIRE(a == Catch::Approx(2.6 * 0.7 * 0.55 * 0.35 + 3.6 * 0.3 * 0.55 * 0.35 +
                      2.7 * 0.7 * 0.45 * 0.35 + 3.7 * 0.3 * 0.45 * 0.35 +
                      2.8 * 0.7 * 0.55 * 0.65 + 3.8 * 0.3 * 0.55 * 0.65 +
                      2.9 * 0.7 * 0.45 * 0.65 + 3.9 * 0.3 * 0.45 * 0.65));

  auto interp_old = interpolator<bspline<1>, 3>{};
  auto b = interp_old(x, v, idx, ext);

  REQUIRE(a == Catch::Approx(b));

  auto v2 = make_multi_array<double, idx_zorder_t>(ext);
  for (auto idx : v2.indices()) {
    auto pos = idx.get_pos();
    v2[idx] = pos[0] + 0.1 * pos[1] + 0.2 * pos[2];
  }
  auto idx2 = idx_zorder_t<3>(index(2, 2, 2), ext);
  b = interp(x, v2, idx2, ext);
  REQUIRE(a == Catch::Approx(b));
}
