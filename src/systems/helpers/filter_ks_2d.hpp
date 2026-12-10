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

#include "framework/config.h"
#include "systems/grid_ks.h"
#include "systems/helpers/filter_field.hpp"
#include "systems/policies.h"

namespace Aperture {

template <class Conf>
struct ks_filter_planes {
  static constexpr int capacity = 4 + max_ptc_types;
  typename Conf::ndptr_t src[capacity], dst[capacity];
  stagger_t stagger[capacity];
  bool inner_excision = false;
  vec_t<bool, 2> polar_flux = {false, false};
};

// The batch kernel for a given component count. A named function rather than a
// generic lambda, because nvcc does not allow an extended __device__ lambda inside
// a generic lambda.
template <class ExecPolicy, class Conf, class Components>
void
filter_ks_batch_launch(Components components, ks_filter_planes<Conf> ports,
                       typename Conf::multi_array_t& carry,
                       const grid_ks_t<Conf>& grid_ks,
                       const vec_t<bool, 4>& boundary, int extend) {
  using idx_t = typename Conf::idx_t;
  using value_t = typename Conf::value_t;
  ExecPolicy::launch(
      [=] LAMBDA(auto history, auto area0, auto area1, auto area2) {
        auto& grid = ExecPolicy::grid();
        const auto ext = grid.extent();
        ExecPolicy::loop(
            idx_t(0, ext), idx_t(ext.size(), ext), [&] LAMBDA(auto idx) {
              auto pos = get_pos(idx, ext);
              // The first component overwrites every strict interior cell on
              // every pass, independently of staggering, halo depth and rho
              // cadence.
              const bool interior =
                  pos[0] > grid.guard[0] && pos[1] > grid.guard[1] &&
                  pos[0] < grid.dims[0] - grid.guard[0] - 1 &&
                  pos[1] < grid.dims[1] - grid.guard[1] - 1;
              value_t value = interior ? value_t(0) : history[idx];
              for (int c = 0; c < components; ++c) {
                const auto st = ports.stagger[c];
                bool inside = true;
                vec_t<bool, 4> edge;
                edge.set(false);
                if (!interior) {
                  for (int d = 0; d < 2; ++d) {
                    const int lo = grid.guard[d],
                              hi = grid.dims[d] - lo + st[d];
                    const bool normal = ports.inner_excision && c == 0 && d == 0;
                    inside &=
                        pos[d] >= lo - (boundary[2 * d] ? int(normal) : extend) &&
                        pos[d] < hi + (boundary[2 * d + 1] ? 0 : extend);
                    edge[2 * d] = boundary[2 * d] && pos[d] == lo;
                    edge[2 * d + 1] = boundary[2 * d + 1] && pos[d] == hi - 1;
                    if (normal && pos[d] <= lo) {
                      // Charge uses a clamped binomial at the first vertex.
                      // Its commuting flux filter holds the wall face fixed
                      // radially and includes it in the next face stencil.
                      edge[0] = edge[1] = pos[d] < lo;
                    }
                  }
                }
                if (inside) {
                  const auto area = c == 0 ? area0 : (c == 1 ? area1 : area2);
                  const value_t sum =
                      detail::field_filter_with_geom_factor<2>::apply(
                          idx, ports.src[c], area, edge,
                          c == 1 ? ports.polar_flux : vec_t<bool, 2>{false, false});
                  value = sum / area[idx];
                }
                ports.dst[c].p[idx.linear] = value;
                if (c == 0 && ports.inner_excision && pos[0] + 1 == grid.guard[0])
                  value = history[idx];  // Other components do not own this face.
              }
              if (!interior) history[idx] = value;
            });
      },
      carry, grid_ks.m_Ad[0], grid_ks.m_Ad[1], grid_ks.m_Ad[2]);
}

// Each cell carries the last valid scalar result through component order.
// This includes the exterior cells that appear in full-grid checkpoints.
template <class ExecPolicy, class Conf>
void
filter_ks_batch(ExecPolicy, ks_filter_planes<Conf> ports, int count,
                typename Conf::multi_array_t& carry,
                const grid_ks_t<Conf>& grid_ks, const vec_t<bool, 4>& boundary,
                int extend) {
  if (count == 3)
    filter_ks_batch_launch<ExecPolicy, Conf>(std::integral_constant<int, 3>{}, ports,
                                             carry, grid_ks, boundary, extend);
  else if (count == 6)
    filter_ks_batch_launch<ExecPolicy, Conf>(std::integral_constant<int, 6>{}, ports,
                                             carry, grid_ks, boundary, extend);
  else
    filter_ks_batch_launch<ExecPolicy, Conf>(count, ports, carry, grid_ks, boundary,
                                             extend);
}

#if defined(__HIPCC__)
// Defined in the regular-precision updater TU. Its area division must agree
// with the scalar filter even when the geodesic TU enables fast FP32 divide.
void filter_ks_batch(exec_policy_gpu<Config<2>>, ks_filter_planes<Config<2>>,
                     int, Config<2>::multi_array_t&,
                     const grid_ks_t<Config<2>>&, const vec_t<bool, 4>&, int);
#endif

}  // namespace Aperture
