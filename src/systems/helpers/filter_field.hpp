/*
 * Copyright (c) 2024 Alex Chen.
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

#include "core/multi_array.hpp"
#include "utils/stagger.h"

namespace Aperture {

namespace detail {

template <int Dim>
struct field_filter;

template <>
struct field_filter<1> {
  template <typename Array>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const vec_t<bool, 2>& is_boundary) {
    return 0.5f * f[idx] + 0.25f * f[idx.inc_x(!is_boundary[1])] +
           0.25f * f[idx.dec_x(!is_boundary[0])];
  }
};

template <>
struct field_filter<2> {
  template <typename Array>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const vec_t<bool, 4>& is_boundary) {
    return 0.25f * f[idx] 
         + 0.125f * f[idx.inc_x(!is_boundary[1])] 
         + 0.125f * f[idx.dec_x(!is_boundary[0])]
         + 0.125f * f[idx.inc_y(!is_boundary[3])]
         + 0.125f * f[idx.dec_y(!is_boundary[2])]
         + 0.0625f * f[idx.inc_y(!is_boundary[3]).inc_x(!is_boundary[1])]
         + 0.0625f * f[idx.inc_y(!is_boundary[3]).dec_x(!is_boundary[0])]
         + 0.0625f * f[idx.dec_y(!is_boundary[2]).inc_x(!is_boundary[1])]
         + 0.0625f * f[idx.dec_y(!is_boundary[2]).dec_x(!is_boundary[0])];
  }
};

template <>
struct field_filter<3> {
  template <typename Array>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const vec_t<bool, 6>& is_boundary) {
    auto boundary_lower = is_boundary.template subset<0, 4>();
    auto f_m = field_filter<2>::apply(idx, f, boundary_lower);

    auto idx_l = idx.template dec<2>(!is_boundary[4]);
    auto f_l = field_filter<2>::apply(idx_l, f, boundary_lower);

    auto idx_r = idx.template inc<2>(!is_boundary[5]);
    auto f_r = field_filter<2>::apply(idx_r, f, boundary_lower);
    return 0.25f * f_l + 0.5f * f_m + 0.25f * f_r;
  }
};

// template <int Dim>
// struct field_filter {
//   template <typename Array>
//   static HD_INLINE typename Array::value_t apply(
//       const typename Array::idx_t& idx, const Array& f,
//       const vec_t<bool, Dim * 2>& is_boundary) {
//     auto boundary_lower = is_boundary.template subset<0, (Dim - 1) * 2>();
//     auto f_m = field_filter<Dim - 1>::apply(idx, f, boundary_lower);

//     auto idx_l = idx.template dec<Dim - 1>(!is_boundary[(Dim - 1) * 2]);
//     auto f_l = field_filter<Dim - 1>::apply(idx_l, f, boundary_lower);

//     auto idx_r = idx.template inc<Dim - 1>(!is_boundary[(Dim - 1) * 2 + 1]);
//     auto f_r = field_filter<Dim - 1>::apply(idx_r, f, boundary_lower);
//     return 0.25f * f_l + 0.5f * f_m + 0.25f * f_r;
//   }
// };

template <int Dim>
struct field_filter_with_geom_factor;

template <>
struct field_filter_with_geom_factor<1> {
  template <typename Array, typename ConstArray>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const ConstArray& factor, const vec_t<bool, 2>& is_boundary) {
    return 0.5f * f[idx] * factor[idx] +
           0.25f * f[idx.inc_x(!is_boundary[1])] *
               factor[idx.inc_x(!is_boundary[1])] +
           0.25f * f[idx.dec_x(!is_boundary[0])] *
               factor[idx.dec_x(!is_boundary[0])];
  }
};

template <>
struct field_filter_with_geom_factor<2> {
  template <typename Array, typename ConstArray>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const ConstArray& factor, const vec_t<bool, 4>& is_boundary,
      vec_t<bool, 2> zero_y = {false, false}) {
    // At a true pole the dual cell has no exterior theta flux. The
    // divergence of this zero-extended flux filter equals the clamped
    // charge filter, including on the first and last charge vertices.
    const bool zero_lo = zero_y[0] && is_boundary[2];
    const bool zero_hi = zero_y[1] && is_boundary[3];
    if (zero_lo || zero_hi) {
      const auto x_edges = is_boundary.template subset<0, 2>();
      const auto center = field_filter_with_geom_factor<1>::apply(idx, f, factor, x_edges);
      if (zero_lo && zero_hi) return 0.5f * center;
      const auto inner = zero_lo ? idx.inc_y(!is_boundary[3]) : idx.dec_y(!is_boundary[2]);
      return 0.5f * center +
             0.25f * field_filter_with_geom_factor<1>::apply(inner, f, factor, x_edges);
    }
    return 0.25f * f[idx] * factor[idx]
         + 0.125f * f[idx.inc_x(!is_boundary[1])] * factor[idx.inc_x(!is_boundary[1])]
         + 0.125f * f[idx.dec_x(!is_boundary[0])] * factor[idx.dec_x(!is_boundary[0])]
         + 0.125f * f[idx.inc_y(!is_boundary[3])] * factor[idx.inc_y(!is_boundary[3])]
         + 0.125f * f[idx.dec_y(!is_boundary[2])] * factor[idx.dec_y(!is_boundary[2])]
         + 0.0625f * f[idx.inc_y(!is_boundary[3]).inc_x(!is_boundary[1])]
                   * factor[idx.inc_y(!is_boundary[3]).inc_x(!is_boundary[1])]
         + 0.0625f * f[idx.inc_y(!is_boundary[3]).dec_x(!is_boundary[0])]
                   * factor[idx.inc_y(!is_boundary[3]).dec_x(!is_boundary[0])]
         + 0.0625f * f[idx.dec_y(!is_boundary[2]).inc_x(!is_boundary[1])]
                   * factor[idx.dec_y(!is_boundary[2]).inc_x(!is_boundary[1])]
         + 0.0625f * f[idx.dec_y(!is_boundary[2]).dec_x(!is_boundary[0])]
                   * factor[idx.dec_y(!is_boundary[2]).dec_x(!is_boundary[0])];
  }
};

template <>
struct field_filter_with_geom_factor<3> {
  template <typename Array, typename ConstArray>
  static HD_INLINE typename Array::value_t apply(
      const typename Array::idx_t& idx, const Array& f,
      const ConstArray& factor, const vec_t<bool, 6>& is_boundary) {
      auto boundary_lower = is_boundary.template subset<0, 4>();
      auto f_m = field_filter_with_geom_factor<2>::apply(idx, f, factor,
                                                               boundary_lower);

      auto idx_l = idx.template dec<2>(!is_boundary[4]);
      auto f_l = field_filter_with_geom_factor<2>::apply(idx_l, f, factor,
                                                               boundary_lower);

      auto idx_r = idx.template inc<2>(!is_boundary[5]);
      auto f_r = field_filter_with_geom_factor<2>::apply(idx_r, f, factor,
                                                               boundary_lower);
      return 0.25f * f_l + 0.5f * f_m + 0.25f * f_r;
    }
};

// template <int Dim>
// struct field_filter_with_geom_factor {
//   template <typename Array, typename ConstArray>
//   static HD_INLINE typename Array::value_t apply(
//       const typename Array::idx_t& idx, const Array& f,
//       const ConstArray& factor, const vec_t<bool, Dim * 2>& is_boundary) {
//     auto boundary_lower = is_boundary.template subset<0, (Dim - 1) * 2>();
//     auto f_m = field_filter_with_geom_factor<Dim - 1>::apply(idx, f, factor,
//                                                              boundary_lower);

//     auto idx_l = idx.template dec<Dim - 1>(!is_boundary[(Dim - 1) * 2]);
//     auto f_l = field_filter_with_geom_factor<Dim - 1>::apply(idx_l, f, factor,
//                                                              boundary_lower);

//     auto idx_r = idx.template inc<Dim - 1>(!is_boundary[(Dim - 1) * 2 + 1]);
//     auto f_r = field_filter_with_geom_factor<Dim - 1>::apply(idx_r, f, factor,
//                                                              boundary_lower);
//     return 0.25f * f_l + 0.5f * f_m + 0.25f * f_r;
//   }
// };

// 2D filter with explicit radial (dimension 0) weights (wm, w0, wp) for the cells at index -1, 0, +1, and the usual
// 1/4, 1/2, 1/4 in theta (mirrored at a theta boundary as above). With (1/4, 1/2, 1/4) this is exactly
// field_filter_with_geom_factor<2> (that stencil is the product of the two 1D 1-2-1 filters). Zero weights are
// skipped, so a guard cell with zero weight is never read. Used by the inner-conductor mode (2026-10-29).
template <typename Array, typename ConstArray>
HD_INLINE typename Array::value_t
theta_row_with_geom_factor(const typename Array::idx_t& idx, const Array& f,
                           const ConstArray& factor,
                           const vec_t<bool, 4>& is_boundary) {
  auto ip = idx.inc_y(!is_boundary[3]);
  auto im = idx.dec_y(!is_boundary[2]);
  return 0.5f * f[idx] * factor[idx] + 0.25f * f[ip] * factor[ip] +
         0.25f * f[im] * factor[im];
}

template <typename Array, typename ConstArray>
HD_INLINE typename Array::value_t
filter_rweights_with_geom_factor(const typename Array::idx_t& idx,
                                 const Array& f, const ConstArray& factor,
                                 const vec_t<bool, 4>& is_boundary,
                                 typename Array::value_t wm,
                                 typename Array::value_t w0,
                                 typename Array::value_t wp) {
  typename Array::value_t s = w0 * theta_row_with_geom_factor(idx, f, factor, is_boundary);
  if (wm != 0.0f) s += wm * theta_row_with_geom_factor(idx.dec_x(), f, factor, is_boundary);
  if (wp != 0.0f) s += wp * theta_row_with_geom_factor(idx.inc_x(), f, factor, is_boundary);
  return s;
}

}  // namespace detail

// When `extend` is positive, the filter also computes `extend` guard rings on
// sides facing an MPI neighbor (physical-boundary sides are unchanged). Those
// rings have valid stencil inputs as long as extend < guard, which allows
// running multiple filter passes between guard-cell exchanges.
template <typename ExecPolicy, int Dim, typename value_t, typename Idx_t>
void
filter_field_component(multi_array<value_t, Dim, Idx_t>& field,
                       multi_array<value_t, Dim, Idx_t>& tmp,
                       const vec_t<bool, 2 * Dim>& is_boundary,
                       stagger_t stagger, int extend = 0) {
  ExecPolicy::launch(
      [is_boundary, stagger, extend] LAMBDA(auto result, auto f) {
        auto& grid = ExecPolicy::grid();
        auto ext = grid.extent();
        // vec_t<int, Dim> offsets;
        // for (int i = 0; i < Dim; i++) {
        //   offsets[i] = (stagger[i] ? 1 : 0);
        // }
        ExecPolicy::loop(
            Idx_t(0, ext), Idx_t(ext.size(), ext), [&] LAMBDA(auto idx) {
              auto pos = get_pos(idx, ext);
              bool in_bound = true;
#pragma unroll
              for (int i = 0; i < Dim; i++) {
                int lo = grid.guard[i] - (is_boundary[i * 2] ? 0 : extend);
                int hi = grid.dims[i] - grid.guard[i] + stagger[i] +
                         (is_boundary[i * 2 + 1] ? 0 : extend);
                if (pos[i] < lo || pos[i] >= hi) in_bound = false;
              }
              if (in_bound) {
                vec_t<bool, 2 * Dim> boundary_cell = is_boundary;
#pragma unroll
                for (int i = 0; i < Dim; i++) {
                  boundary_cell[i * 2] =
                      is_boundary[i * 2] && (pos[i] == grid.guard[i]);
                  boundary_cell[i * 2 + 1] =
                      is_boundary[i * 2 + 1] &&
                      (pos[i] == grid.dims[i] - grid.guard[i] - 1 + stagger[i]);
                }
                result[idx] =
                    detail::field_filter<Dim>::apply(idx, f, boundary_cell);
              }
            });
        // result, f);
      },
      tmp, field);
  // The scratch copy follows the filter on the same stream.
  // Note: This drops the guard cell content in the original field array
  field.copy_from_on_stream(tmp);
}

// inner_mode (2026-10-29, key filter_inner_conductor, read by coord_policy_spherical): 0 = the filter as before.
// 1 = at a physical lower boundary in dimension 0 (the stellar surface, a conductor), change the radial weights so
// that filtering keeps discrete charge conservation, d(filtered Q)/dt = -div(filtered flux) with Q = rho dV and flux
// = J A (this overload filters f * factor, i.e. those). Without it the mirrored stencil breaks Gauss's law on the
// first nodes above the surface, one node per pass (wiki projects/twist-structure/replicate-2017.md, research journal
// 2026-10-29). With g = guard[0] (stagger bit 0 = 1: the node r_min; 0: the face just above it):
//   node quantities in r (Rho, J_theta, J_phi): index g (the surface node; the conductor sets its field)
//     unfiltered in r; index g+1 uses (0, 3/4, 1/4) so that no weight comes from the surface node;
//   centre quantities in r (J_r): index g (the flux between the surface node and g+1) unfiltered in r;
//   everything else, and theta, unchanged. Only implemented for Dim == 2; other Dim ignore it.
template <typename ExecPolicy, int Dim, typename value_t, typename Idx_t>
void
filter_field_component(multi_array<value_t, Dim, Idx_t>& field,
                       multi_array<value_t, Dim, Idx_t>& tmp,
                       const multi_array<value_t, Dim, Idx_t>& geom_factor,
                       const vec_t<bool, 2 * Dim>& is_boundary,
                       stagger_t stagger, int extend = 0,
                       vec_t<bool, 2> zero_y = {false, false},
                       int inner_mode = 0) {
  ExecPolicy::launch(
      [is_boundary, stagger, extend, zero_y, inner_mode] LAMBDA(auto result, auto f, auto factor) {
        auto& grid = ExecPolicy::grid();
        auto ext = grid.extent();
        // vec_t<int, Dim> offsets;
        // bool extra_boundary = false;
        // for (int i = 0; i < Dim; i++) {
        //   offsets[i] = stagger[i];
        // }
        ExecPolicy::loop(
            Idx_t(0, ext), Idx_t(ext.size(), ext),
            // 0, ext.size(),
            [&] LAMBDA(auto idx) {
              // auto idx = Idx_t(n, ext);
              auto pos = get_pos(idx, ext);
              bool in_bound = true;
#pragma unroll
              for (int i = 0; i < Dim; i++) {
                int lo = grid.guard[i] - (is_boundary[i * 2] ? 0 : extend);
                int hi = grid.dims[i] - grid.guard[i] + stagger[i] +
                         (is_boundary[i * 2 + 1] ? 0 : extend);
                if (pos[i] < lo || pos[i] >= hi) in_bound = false;
              }
              if (in_bound) {
                vec_t<bool, 2 * Dim> boundary_cell = is_boundary;
#pragma unroll
                for (int i = 0; i < Dim; i++) {
                  boundary_cell[i * 2] =
                      is_boundary[i * 2] && (pos[i] == grid.guard[i]);
                  boundary_cell[i * 2 + 1] =
                      is_boundary[i * 2 + 1] &&
                      (pos[i] == grid.dims[i] - grid.guard[i] - 1 + stagger[i]);
                }
                if constexpr (Dim == 2)
                  result[idx] = detail::field_filter_with_geom_factor<2>::apply(
                                    idx, f, factor, boundary_cell, zero_y) / factor[idx];
                else
                  result[idx] = detail::field_filter_with_geom_factor<Dim>::apply(
                                    idx, f, factor, boundary_cell) / factor[idx];
                if constexpr (Dim == 2) {
                  if (inner_mode == 1 && is_boundary[0] &&
                      pos[0] <= grid.guard[0] + 1) {
                    value_t wm = 0.25f, w0 = 0.5f, wp = 0.25f;
                    if (pos[0] == grid.guard[0]) {
                      wm = 0.0f; w0 = 1.0f; wp = 0.0f;
                    } else if (stagger[0]) {
                      wm = 0.0f; w0 = 0.75f; wp = 0.25f;
                    }
                    vec_t<bool, 4> bc_theta = boundary_cell;
                    result[idx] = detail::filter_rweights_with_geom_factor(
                                      idx, f, factor, bc_theta, wm, w0, wp) /
                                  factor[idx];
                  }
                }
              }
            });
        // result, f, factor);
      },
      tmp, field, geom_factor);
  // The scratch copy follows the filter on the same stream.
  // Note: This drops the guard cell content in the original field array
  field.copy_from_on_stream(tmp);
}

}  // namespace Aperture
