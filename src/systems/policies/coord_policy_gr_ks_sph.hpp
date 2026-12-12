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

#include "core/cuda_control.h"
#include "core/math.hpp"
// #include "core/multi_array_exp.hpp"
#include "core/particles.h"
#include "data/data_array.hpp"
#include "data/fields.h"
#include "framework/environment.h"
#include "systems/grid_ks.h"
#include "systems/helpers/filter_ks_2d.hpp"
#include "systems/helpers/ptc_update_helper.hpp"
#include "systems/physics/geodesic_ks.hpp"
#include "systems/physics/gr_pusher_ks.hpp"
#include "systems/physics/metric_kerr_schild.hpp"
#include "utils/interpolation.hpp"

namespace Aperture {

// Adjacent particles can sit on opposite halves of a cell. Select the two
// stencil indices once, before the loads, to keep both halves on one wave path.
// Preserve the weights and nesting of interp_t<1, 2> used by the second kick.
// On a centred axis the stencil (lo, lo + 1) is (i - 1, i) at x < 1/2, with
// values at -1/2 and +1/2, and (i, i + 1) at x >= 1/2, with values at +1/2 and
// +3/2; each weight is the distance to the other value.
struct ks_linear_gather_2d {
  template <typename T, typename Ptr, typename Idx>
  HD_INLINE T operator()(const vec_t<T, 3>& x, const Ptr& f, const Idx& idx,
                         const extent_t<2>&, stagger_t stagger) const {
    const bool xl = x[0] < T(0.5), yl = x[1] < T(0.5);
    auto lo = idx.inc_x(-int(!stagger[0] && xl)).inc_y(-int(!stagger[1] && yl));
    T x0 = stagger[0] ? T(1) - x[0] : (xl ? T(0.5) - x[0] : T(1.5) - x[0]);
    T x1 = stagger[0] ? x[0] : (xl ? x[0] + T(0.5) : x[0] - T(0.5));
    T y0 = stagger[1] ? T(1) - x[1] : (yl ? T(0.5) - x[1] : T(1.5) - x[1]);
    T y1 = stagger[1] ? x[1] : (yl ? x[1] + T(0.5) : x[1] - T(0.5));
    auto hi = lo.inc_y();
    return y0 * (x0 * f[lo] + x1 * f[lo.inc_x()]) +
           y1 * (x0 * f[hi] + x1 * f[hi.inc_x()]);
  }
};

/// This is the Kerr Schild coordinate policy
template <typename Conf>
class coord_policy_gr_ks_sph {
 public:
  using value_t = typename Conf::value_t;
  using grid_type = grid_ks_t<Conf>;
  using this_type = coord_policy_gr_ks_sph<Conf>;

  coord_policy_gr_ks_sph(const grid_t<Conf> &grid)
      : m_grid(dynamic_cast<const grid_type &>(grid)) {
    m_a = m_grid.a;
    if constexpr (Conf::dim == 2) {
      sim_env().params().get_value("gr_ks_picard_tol", m_picard_tol);
      sim_env().params().get_value("ks_inner_excision", m_inner_excision);
    }
    vec_t<value_t, Conf::dim> sim_lower, sim_size;
    sim_env().params().get_vec_t("lower", sim_lower);
    sim_env().params().get_vec_t("size", sim_size);
    m_theta_min = sim_lower[1];
    m_theta_max = sim_lower[1] + sim_size[1];
  }
  ~coord_policy_gr_ks_sph() = default;
  bool inner_excision() const { return m_inner_excision; }

  void init() {
    nonown_ptr<vector_field<Conf>> E;
    sim_env().get_data("E", E);
    nonown_ptr<vector_field<Conf>> B;
    sim_env().get_data("B", B);
#ifdef GPU_ENABLED
    m_E[0] = E->at(0).dev_ndptr_const();
    m_E[1] = E->at(1).dev_ndptr_const();
    m_E[2] = E->at(2).dev_ndptr_const();
    m_B[0] = B->at(0).dev_ndptr_const();
    m_B[1] = B->at(1).dev_ndptr_const();
    m_B[2] = B->at(2).dev_ndptr_const();
#else
    m_E[0] = E->at(0).host_ndptr_const();
    m_E[1] = E->at(1).host_ndptr_const();
    m_E[2] = E->at(2).host_ndptr_const();
    m_B[0] = B->at(0).host_ndptr_const();
    m_B[1] = B->at(1).host_ndptr_const();
    m_B[2] = B->at(2).host_ndptr_const();
#endif
  }

  // Static coordinate functions
  HD_INLINE static value_t weight_func(value_t x1, value_t x2,
                                       value_t x3 = 0.0f) {
    return math::sin(grid_type::theta(x2));
  }

  HD_INLINE static value_t x1(value_t x) { return grid_type::radius(x); }
  HD_INLINE static value_t x2(value_t x) { return grid_type::theta(x); }
  HD_INLINE static value_t x3(value_t x) { return x; }

  // Inline functions to be called in the particle update loop
  template <typename PtcContext>
  HD_INLINE void update_ptc(const Grid<Conf::dim, value_t> &grid,
                            const extent_t<Conf::dim> &ext, PtcContext &context,
                            index_t<Conf::dim> &pos, value_t dt) const {
    vec_t<value_t, 3> x_global = grid.coord_global(pos, context.x);
    x_global[0] = x1(x_global[0]);
    x_global[1] = x2(x_global[1]);

    if (!check_flag(context.flag, PtcFlag::ignore_EM)) {
      gr_ks_boris_update<value_t, Conf::dim == 2>(
          m_a, x_global, context.p, context.gamma, context.B, context.E,
          0.5f * dt, context.q / context.m);
      // printf("%f, %f, %f\n", context.B[0], context.B[1], context.B[2]);
    }

    // The final kick computes u^0 for charged particles. Only a particle
    // that skips that kick needs the geodesic energy here.
    move_ptc(grid, context, x_global, pos, dt, false,
             Conf::dim != 2 || check_flag(context.flag, PtcFlag::ignore_EM));

    // Second half push
    if (!check_flag(context.flag, PtcFlag::ignore_EM)) {
      auto idx = typename Conf::idx_t(pos, ext);
      std::conditional_t<Conf::dim == 2, ks_linear_gather_2d,
                         interp_t<1, Conf::dim>> interp;
      context.E[0] = interp(context.new_x, m_E[0], idx, ext, stagger_t(0b110));
      context.E[1] = interp(context.new_x, m_E[1], idx, ext, stagger_t(0b101));
      context.E[2] = interp(context.new_x, m_E[2], idx, ext, stagger_t(0b011));
      context.B[0] = interp(context.new_x, m_B[0], idx, ext, stagger_t(0b001));
      context.B[1] = interp(context.new_x, m_B[1], idx, ext, stagger_t(0b010));
      context.B[2] = interp(context.new_x, m_B[2], idx, ext, stagger_t(0b100));

      // Note: context.p stores the lower components u_i, while gamma is upper
      // u^0.
      gr_ks_boris_update<value_t, Conf::dim == 2>(
          m_a, x_global, context.p, context.gamma, context.B, context.E,
          0.5f * dt, context.q / context.m);
    }
  }

  template <typename PtcContext>
  HD_INLINE value_t orbit_energy(const Grid<Conf::dim, value_t>& grid,
                                 const PtcContext& ctx, const index_t<Conf::dim>& pos) const {
    const auto r = x1(grid.coord(0, pos[0], ctx.new_x[0]));
    const auto th = x2(grid.coord(1, pos[1], ctx.new_x[1]));
    return ks_metric_2d<value_t>(m_a, r, th).u0(ctx.p, false);
  }

  // Abstracted moving routine that is shared by both ptc and ph
  template <typename PtcContext>
  HD_INLINE void move_ptc(const Grid<Conf::dim, value_t> &grid,
                          PtcContext &context, vec_t<value_t, 3> &new_x,
                          index_t<Conf::dim> &pos, value_t dt,
                          bool is_photon, bool store_energy = true) const {
    vec_t<value_t, 3> x_global = new_x;
    // Both new_x and u are updated
    value_t dr;
    if constexpr (Conf::dim == 2) {
      const auto advance = gr_ks_geodesic_advance_2d(
          m_a, dt, new_x, context.p, is_photon, m_picard_tol);
      dr = advance.dr;
      const bool north = pos[1] == int(grid.guard[1]) &&
                         math::abs(grid.lower[1]) < 0.1 * grid.delta[1];
      const bool south = pos[1] == int(grid.guard[1] + grid.N[1] - 1) &&
                         math::abs(grid.lower[1] + grid.sizes[1] - M_PI) <
                             0.1 * grid.delta[1];
      if (north || south) {
        // At pi, subtracting two global fp32 angles can put the endpoint
        // in a guard cell. Reflect in the original cell's local coordinate.
        auto y = context.x[1] + advance.dtheta * grid.inv_delta[1];
        const bool cross_north = north && y <= 0 && advance.dtheta < 0;
        if (cross_north || (south && y >= 1 && advance.dtheta > 0)) {
          y = cross_north ? -y : 1 - (y - 1);
          context.p[1] = -context.p[1];
          // The chart relabels phi by pi. It is not an azimuthal current:
          // the depositor takes new_x[2] - x[2] for that component.
          const value_t shift = cross_north ? value_t(M_PI) : -value_t(M_PI);
          new_x[2] += shift;
          context.x[2] += shift;
        }
        // The south endpoint belongs to the last physical half-open cell.
        if (south && y == 1)
          y = 1 - std::numeric_limits<value_t>::epsilon() / 2;
        context.new_x[1] = y;
        new_x[1] = grid.template coord<1>(pos[1], y);
      } else {
        context.new_x[1] = context.x[1] + (new_x[1] - x_global[1]) *
                                              grid.inv_delta[1];
      }
    } else {
      dr = gr_ks_geodesic_advance(m_a, dt, new_x, context.p, is_photon);
      context.new_x[1] = context.x[1] + (grid_type::from_theta(new_x[1]) -
                                         grid_type::from_theta(x_global[1])) *
                                            grid.inv_delta[1];
    }
    auto r = new_x[0];
    auto th = new_x[1];

    if constexpr (Conf::dim == 2) {
      context.new_x[0] = context.x[0] + math::log1p(dr / x_global[0]) * grid.inv_delta[0];
    } else {
      context.new_x[0] = context.x[0] + (grid_type::from_radius(new_x[0]) -
                                         grid_type::from_radius(x_global[0])) *
                                            grid.inv_delta[0];
    }
    if (Conf::dim == 2) {
      context.new_x[2] = new_x[2];
    } else {
      context.new_x[2] =
          context.x[2] + (new_x[2] - x_global[2]) * grid.inv_delta[2];
    }

#pragma unroll
    for (int i = 0; i < Conf::dim; i++) {
      context.dc[i] = std::floor(context.new_x[i]);
      pos[i] += context.dc[i];
      context.new_x[i] -= (value_t)context.dc[i];
    }

    // Update the energy of the particle for reference
    if (store_energy) {
      if constexpr (Conf::dim == 2)
        context.gamma = ks_metric_2d<value_t>(m_a, r, th).u0(context.p, is_photon);
      else
        context.gamma = Metric_KS::u0(m_a, r, th, context.p, is_photon);
    }
  }

  // Inline functions to be called in the photon update loop
  HD_INLINE void update_ph(const Grid<Conf::dim, value_t> &grid,
                           ph_context<Conf::dim, value_t> &context,
                           index_t<Conf::dim> &pos, value_t dt) const {
    vec_t<value_t, 3> x_global = grid.coord_global(pos, context.x);
    x_global[0] = x1(x_global[0]);
    x_global[1] = x2(x_global[1]);

    move_ptc(grid, context, x_global, pos, dt, true);
  }

  // Extra processing routines
  template <typename ExecPolicy>
  void process_J_Rho(vector_field<Conf> &J, data_array<scalar_field<Conf>> &Rho,
                     scalar_field<Conf> &rho_total, value_t dt, bool process_rho) const {
    auto num_species = Rho.size();
    auto a = m_a;
    ExecPolicy::launch(
        [dt, num_species, process_rho, a] LAMBDA(auto j, auto rho,
                                                 auto rho_total, auto grid_ptrs) {
          auto &grid = ExecPolicy::grid();
          auto ext = grid.extent();

          auto w = grid.cell_size();
          ExecPolicy::loop(
              Conf::begin(ext), Conf::end(ext),
              // [&] LAMBDA(auto idx, auto &j, auto &rho, const auto &grid_ptrs) {
              [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                value_t r_s = this_type::x1(grid.coord(0, pos[0], true));
                value_t r = this_type::x1(grid.coord(0, pos[0], false));
                value_t th_s = this_type::x2(grid.coord(1, pos[1], true));
                value_t th = this_type::x2(grid.coord(1, pos[1], false));
                // if (grid.is_in_bound(pos)) {

                // if (pos[0] == 40 && pos[1] == grid.guard[1]) {
                //     // && th_s < 0.1 * grid.delta[1]) {
                //   printf("at %d, j1 is %f, j0 is %f, rho is %f\n",
                //          pos[0], j[1][idx], j[0][idx], rho_total[idx] / dt);
                // }
                // if (pos[0] == 39 && pos[1] == grid.guard[1]) {
                //   printf("at %d, j0 is %f\n",
                //          pos[0], j[0][idx]);
                // }
                j[0][idx] *= w / grid_ptrs.Ad[0][idx];
                j[1][idx] *= w / grid_ptrs.Ad[1][idx];
                j[2][idx] *= w / grid_ptrs.Ad[2][idx];
                auto dV = grid_ptrs.Ad[2][idx];
                if constexpr (Conf::dim == 3) {
                  auto ph = grid_type::phi(grid.coord(2, pos[2], false));
                  auto dph = ph - grid_type::phi(grid.coord(2, pos[2] - 1, false));
                  dV *= dph;
                }
                // In 2D, A_phi is effectively dV; in 3D, dV = A_phi * dph
                rho_total[idx] *= w / dV;
                for (int n = 0; n < num_species; n++) {
                  rho[n][idx] *= w / dV;
                }
                // }
                if (th_s < 0.1 * grid.delta[1] ||
                    math::abs(th_s - M_PI) < 0.1 * grid.delta[1]) {
                  j[2][idx] = 0.0f;
                }
              });
              // j, rho, grid_ptrs);
        },
        J, Rho, rho_total, m_grid.get_grid_ptrs());
  }

  vec_t<bool, 2> polar_flux_boundary() const {
    return {math::abs(m_theta_min) < 0.1 * m_grid.delta[1],
            math::abs(m_theta_max - M_PI) < 0.1 * m_grid.delta[1]};
  }

  template <typename ExecPolicy>
  void filter_field(vector_field<Conf> &field,
                    typename Conf::multi_array_t &tmp,
                    const vec_t<bool, Conf::dim * 2> &is_boundary,
                    int extend = 0) const {
    filter_field_component<ExecPolicy>(field.at(0), tmp, m_grid.m_Ad[0],
                                       is_boundary, field.stagger(0), extend);
    filter_field_component<ExecPolicy>(field.at(1), tmp, m_grid.m_Ad[1],
                                       is_boundary, field.stagger(1), extend,
                                       polar_flux_boundary());
    filter_field_component<ExecPolicy>(field.at(2), tmp, m_grid.m_Ad[2],
                                       is_boundary, field.stagger(2), extend);
  }

  template <typename ExecPolicy>
  void filter_field(scalar_field<Conf> &field,
                    typename Conf::multi_array_t &tmp,
                    const vec_t<bool, Conf::dim * 2> &is_boundary,
                    int extend = 0) const {
    filter_field_component<ExecPolicy>(field.at(0), tmp, m_grid.m_Ad[2],
                                       is_boundary, field.stagger(), extend);
  }

  using filter_planes = ks_filter_planes<Conf>;
  template <typename ExecPolicy>
  void filter_current_pass(filter_planes ports, int count, typename Conf::multi_array_t& carry,
                           const vec_t<bool, 4>& boundary, int extend) const {
    ports.inner_excision = m_inner_excision && boundary[0];
    ports.polar_flux = polar_flux_boundary();
    filter_ks_batch(ExecPolicy{}, ports, count, carry, m_grid, boundary, extend);
  }

  // Only 3D has a half-cell absorbing polar buffer. In 2D, move_ptc
  // reflects trajectories at the true poles before current deposition.
  // SFINAE on the return type, not a defaulted template parameter: nvcc cannot
  // resolve the device lambda's auto parameters in the latter ('__T0').
  template <typename ExecPolicy, typename PtcType, int Dim = Conf::dim>
  std::enable_if_t<Dim == 3> clear_excluded_ptc(ExecPolicy, PtcType &ptc) const {
    value_t th_lo = m_theta_min + 0.5f * m_grid.delta[1];
    value_t th_hi = m_theta_max - 0.5f * m_grid.delta[1];
    auto num = ptc.number();
    ExecPolicy::launch(
        [num, th_lo, th_hi] LAMBDA(auto ptc) {
          auto &grid = ExecPolicy::grid();
          auto ext = grid.extent();
          ExecPolicy::loop(0, num, [&] LAMBDA(auto n) {
            auto cell = ptc.cell[n];
            if (cell == empty_cell) return;
            auto idx = Conf::idx(cell, ext);
            auto pos = get_pos(idx, ext);
            value_t th = grid_type::theta(
                grid.template coord<1>(pos[1], ptc.x2[n]));
            if (th < th_lo || th >= th_hi) {
              ptc.cell[n] = empty_cell;
            }
          });
        },
        ptc);
    // The updater completes both exclusion sweeps together.
  }

  // Position validator suitable for ptc_injector::inject_pairs. operator()
  // returns true iff the position lies inside the live simulation domain in
  // theta -- i.e. NOT inside the half-cell-wide buffer near theta_min /
  // theta_max. Passing this validator to inject_pairs prevents particles from
  // ever being placed in the buffer, regardless of which injector is used.
  //
  // Implemented as a named functor (rather than a captured lambda inside an
  // auto-returning factory) because CUDA nvcc rejects an extended __device__
  // lambda whose enclosing function has a deduced return type. The functor
  // pattern mirrors always_valid_pos in ptc_injector_new.h and is drop-in
  // compatible at every f_validate call site.
  struct inj_pos_validator_t {
    value_t th_lo;
    value_t th_hi;
    template <typename Pos, typename X>
    HD_INLINE bool operator()(const Pos&, const X& x_global) const {
      value_t th = grid_type::theta(x_global[1]);
      return th >= th_lo && th < th_hi;
    }
  };

  static inj_pos_validator_t make_inj_pos_validator() {
    vec_t<value_t, Conf::dim> sim_lower, sim_size;
    sim_env().params().get_vec_t("lower", sim_lower);
    sim_env().params().get_vec_t("size", sim_size);
    int ncells[Conf::dim];
    sim_env().params().get_array("N", ncells);
    value_t dtheta = sim_size[1] / static_cast<value_t>(ncells[1]);
    value_t th_lo = sim_lower[1] + 0.5f * dtheta;
    value_t th_hi = sim_lower[1] + sim_size[1] - 0.5f * dtheta;
    return inj_pos_validator_t{th_lo, th_hi};
  }

 private:
  const grid_type &m_grid;
  value_t m_a;
  bool m_inner_excision = false;
  value_t m_picard_tol = sizeof(value_t) == sizeof(float) ? 1.e-6 : 1.e-12;
  value_t m_theta_min = 0.0;
  value_t m_theta_max = M_PI;
  // vec_t<typename Conf::multi_array_t::cref_t, 3> m_E;
  // vec_t<typename Conf::multi_array_t::cref_t, 3> m_B;
  vec_t<ndptr_const<value_t, Conf::dim>, 3> m_E;
  vec_t<ndptr_const<value_t, Conf::dim>, 3> m_B;
};

}  // namespace Aperture
