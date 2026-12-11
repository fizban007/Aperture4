/*
 * Copyright (c) 2026 Nicholas Rackers.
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

#include "data/fields.h"
#include "data/rng_states.h"
#include "framework/environment.h"
#include "framework/system.h"
#include "systems/domain_comm.h"
#include "systems/grid_sph.hpp"
#include "systems/ptc_injector_new.h"
#include "utils/interpolation.hpp"
#include "utils/nonown_ptr.hpp"
#include "utils/util_functions.h"
#include <memory>

namespace Aperture {

/// Faux pair production: inject a net-neutral e± pair directly into every cell
/// where the force-free violation |E·B|/B² exceeds a threshold, capped so the
/// injected density cannot exceed what is needed to carry the local current.
///
/// This is a proxy for the full pair cascade (radiative_transfer) for
/// twist-dynamics runs: it supplies the screening + current-carrying plasma
/// without photon tracking. Energy is NOT conserved (pairs born in the volume).
///
/// See wiki/aperture4/faux-pair-production.md for the design.
template <typename Conf, template <class> class ExecPolicy>
class faux_pair_production : public system_t {
 public:
  typedef typename Conf::value_t value_t;

  static std::string name() { return "faux_pair_production"; }

  faux_pair_production(const grid_sph_t<Conf>& grid,
                       const domain_comm<Conf, ExecPolicy>* comm = nullptr)
      : m_grid(grid), m_comm(comm) {}

  void init() override {
    sim_env().get_data("E", E);         // Etotal, edge-centered
    sim_env().get_data("B", B);         // Btotal, face-centered
    sim_env().get_data("J", J);         // current, edge-centered
    sim_env().get_data("curlB", curlB);  // curl B, edge-centered
    sim_env().get_data("Rho_e", Rho_e);  // vert-centered, signed charge density
    sim_env().get_data("Rho_p", Rho_p);  // (electron = -q_e n_e)

    sim_env().params().get_value("faux_E_threshold", m_E_thr);
    sim_env().params().get_value("faux_density_factor", m_C);
    sim_env().params().get_value("faux_inject_N", m_inject_N);
    sim_env().params().get_value("faux_inject_weight", m_weight);
    sim_env().params().get_value("faux_inject_T", m_T);
    sim_env().params().get_value("faux_inject_prob", m_prob);
    // Resolution gate: require at least this many cells per plasma skin depth
    // (d_e = 1/(q_e sqrt(n)), rationalized units -- see
    // wiki/aperture4/resolution-estimate.md). Set <= 0 to disable the gate.
    sim_env().params().get_value("faux_min_cells_per_de", m_min_cells);
    sim_env().params().get_value("q_e", m_qe);
  }

  void update(double dt, uint32_t step) override {
    // Device-pointer views (ndptr) — safe to use inside __device__ lambdas;
    // nonown_ptr::operator* / field_t::operator[] are __host__-only.
    auto E_ptrs = E->get_ptrs();
    auto B_ptrs = B->get_ptrs();
    auto J_ptrs = J->get_ptrs();
    auto curlB_ptrs = curlB->get_ptrs();
    auto Rho_e_ptr = Rho_e->dev_ndptr();
    auto Rho_p_ptr = Rho_p->dev_ndptr();
    value_t E_thr = m_E_thr, C = m_C, w = m_weight, T = m_T, p = m_prob;
    value_t min_cells = m_min_cells, qe = m_qe;
    int N = m_inject_N;

    ptc_injector_dynamic<Conf> injector(m_grid);
    injector.inject_pairs(
        // criteria: trigger (|E·B|/B² > thr) AND cap (|ρ+|+|ρ-| < C|j∥|)
        [E_ptrs, B_ptrs, curlB_ptrs, Rho_e_ptr, Rho_p_ptr, E_thr, C, T, min_cells, qe] LAMBDA(auto &pos, auto &grid, auto &ext) {
          auto idx = Conf::idx(pos, ext);
          vec_t<value_t, 3> xc(0.5f, 0.5f, 0.5f);  // cell center
          auto interp = interpolator<typename Conf::spline_t, Conf::dim>{};
          value_t Er = interp(xc, E_ptrs[0], idx, ext, stagger_t(0b110));
          value_t Et = interp(xc, E_ptrs[1], idx, ext, stagger_t(0b101));
          value_t Ep = interp(xc, E_ptrs[2], idx, ext, stagger_t(0b011));
          value_t Br = interp(xc, B_ptrs[0], idx, ext, stagger_t(0b001));
          value_t Bt = interp(xc, B_ptrs[1], idx, ext, stagger_t(0b010));
          value_t Bp = interp(xc, B_ptrs[2], idx, ext, stagger_t(0b100));
          
          value_t B2 = Br * Br + Bt * Bt + Bp * Bp;
          if (B2 <= 0.0f) return false;
          if (math::abs(Er * Br + Et * Bt + Ep * Bp) / B2 <= E_thr)
            return false;
          value_t curlBr = interp(xc, curlB_ptrs[0], idx, ext, stagger_t(0b110));
          value_t curlBt = interp(xc, curlB_ptrs[1], idx, ext, stagger_t(0b101));
          value_t curlBp = interp(xc, curlB_ptrs[2], idx, ext, stagger_t(0b011));
          
          value_t jpar_req = math::abs(curlBr * Br + curlBt * Bt + curlBp * Bp) / math::sqrt(B2);
          value_t rho_tot =
              math::abs(Rho_e_ptr[idx]) + math::abs(Rho_p_ptr[idx]);
          if (rho_tot >= C * jpar_req) return false;

          // Resolution gate (2026-09-15, faux_pairs-4). The current-carrying cap above
          // scales with |curlB_par|, which the twist drive runs away (measured 1.7e9 at
          // r<1.4, 1e5-1e8 at r=2-7), so it permits densities 10^2-10^5 ABOVE what this
          // grid resolves -- 47% of the domain exceeded n_max ~ 1e4 and the run died at
          // 300M particles. So also require min_cells per skin depth:
          //     1 / (q_e sqrt(n) dx) >= min_cells   ->   n <= 1/(q_e^2 mc^2 dx^2)
          // with dx = r * min(delta) on the log-spherical grid. rho_tot is the pair sum
          // |Rho_e|+|Rho_p| ~ 2n, which is the right n for omega_pe^2 = sum n_s q_s^2.
          if (min_cells > 0.0) {
            value_t dxc = grid.delta[0] < grid.delta[1] ? grid.delta[0] : grid.delta[1];
            value_t rr = math::exp(grid.coord_global(pos)[0]);   // x1 = ln r
            value_t dx = rr * dxc;
            value_t n_cap = 1.0 / (qe * qe * min_cells * min_cells * dx * dx);
            if (rho_tot >= n_cap) return false;
          }
          return true;
        },
        [N, p, step] LAMBDA(auto &pos, auto &grid, auto &ext) {   // stochastic: inject with prob p
          auto idx = Conf::idx(pos, ext);
          uint32_t h = ((uint32_t)idx.linear * 2654435761u) ^
                       ((uint32_t)step * 2246822519u);
          h ^= h >> 13;
          h *= 0x5bd1e995u;
          h ^= h >> 15;
          return ((float)h / 4294967295.0f < p) ? 2 * N : 0;
        },
        [T] LAMBDA(auto &x_global, rand_state &state, PtcType type) {
          // GCA particles: p1 = u_par, p2 = mu (magnetic moment), p3 unused. A 3D Maxwell-Juttner vector put a random,
          // possibly negative number into mu, and Gamma = sqrt(1 + u^2 + 2 mu k B) went NaN near the surface (2026-12-11
          // review of PR #22; the same failure pulsed_pair_injection.hpp fixed on 2026-12-01). Draw u_par only, a
          // Gaussian of width sqrt(T) (Box-Muller, as pulsed_pair_injection), with mu = 0.
          if (T <= value_t(0)) return vec_t<value_t, 3>(0.0f, 0.0f, 0.0f);
          value_t u1 = rng_uniform<value_t>(state);
          value_t u2 = rng_uniform<value_t>(state);
          if (u1 < value_t(1e-12)) u1 = value_t(1e-12);
          value_t upar = math::sqrt(T) * math::sqrt(value_t(-2) * math::log(u1)) * math::cos(value_t(2.0 * M_PI) * u2);
          return vec_t<value_t, 3>(upar, 0.0f, 0.0f);
        },
        [E_ptrs, B_ptrs, w] LAMBDA(auto &x_global, PtcType type) -> value_t {  // weight ∝ |E·B|/B² (gap-proportional)
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          vec_t<value_t, 3> rel_x;
          index_t<Conf::dim> pos;
          grid.from_global(x_global, pos, rel_x);
          auto idx = Conf::idx(pos, ext);
          auto interp = interpolator<typename Conf::spline_t, Conf::dim>{};
          value_t Er = interp(rel_x, E_ptrs[0], idx, ext, stagger_t(0b110));
          value_t Et = interp(rel_x, E_ptrs[1], idx, ext, stagger_t(0b101));
          value_t Ep = interp(rel_x, E_ptrs[2], idx, ext, stagger_t(0b011));
          value_t Br = interp(rel_x, B_ptrs[0], idx, ext, stagger_t(0b001));
          value_t Bt = interp(rel_x, B_ptrs[1], idx, ext, stagger_t(0b010));
          value_t Bp = interp(rel_x, B_ptrs[2], idx, ext, stagger_t(0b100));
          value_t B2 = Br * Br + Bt * Bt + Bp * Bp;
          if (B2 <= value_t(0)) return value_t(0);   // explicit value_t: a 0.0f literal would
                                                      // deduce float and clash with the double return
          value_t gap = math::abs(Er * Br + Et * Bt + Ep * Bp) / B2;
          if (gap > value_t(1)) gap = value_t(1);   // clamp: |E.B|/B^2 is unbounded (51 measured
                                                    // at t=36), so an unclamped weight amplifies
                                                    // charge per particle where density is worst
          return w * gap;
        });                                                              // weight = C_w * min(|E.B|/B^2, 1)
  }

 private:
  const grid_sph_t<Conf>& m_grid;
  const domain_comm<Conf, ExecPolicy>* m_comm = nullptr;
  value_t m_E_thr = 1.0e-3, m_C = 5.0, m_weight = 1.0, m_T = 0.01, m_prob = 1.0;
  value_t m_min_cells = 3.0, m_qe = 1.0;
  int m_inject_N = 1;
  nonown_ptr<vector_field<Conf>> E, B, J,curlB;
  nonown_ptr<scalar_field<Conf>> Rho_e, Rho_p;
};

}  // namespace Aperture
