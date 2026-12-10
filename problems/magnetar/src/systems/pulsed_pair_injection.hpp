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
#include "utils/logger.h"
#include "utils/nonown_ptr.hpp"
#include "utils/util_functions.h"
#include <cmath>
#include <memory>

namespace Aperture {

/// Pulsed pair loading (2026-12-01, Claude Deep Research rig R2; code_changes/2026-12-01_pulsed-pair-injection;
/// design: wiki/projects/intermittent-discharge/claude-deep-research/analytics/forced-intermittency.md).
///
/// A RIG, not physics: once per pulse_period (one step, at pulse_t0 + k pulse_period), every cell on a twisted line
/// (apex r/sin^2(theta) in [pulse_apex_min, pulse_apex_max], pulse_r_min <= r <= pulse_r_max) whose e+- charge density
/// |Rho_e|+|Rho_p| is below pulse_mult x |j_par| (the charge density the local current needs, j/c with c = 1;
/// |j_par| = |curlB . b|) is filled ONCE with a neutral e+- load bringing it to that level (each species 0.5 x M |j_par|).
/// Momenta: Maxwell-Juttner at pulse_T. The fill density is capped by the skin-depth resolution gate
/// (pulse_min_cells_per_de, as faux_pair_production). Energy is NOT conserved: the pairs are free; their energy is
/// measured from the particle moments (stress_*00) before/after each pulse.
/// Weight: one macroparticle carries charge w q_e d0 d1 per radian of phi (boundary_condition_gca.hpp normalization),
/// so w = rho_s * V_cell / (q_e d0 d1 N), V_cell = (r_hi^3 - r_lo^3)/3 * (cos th_lo - cos th_hi).
/// Off by default (registered only with pulse_pairs = true).
template <typename Conf, template <class> class ExecPolicy>
class pulsed_pair_injection : public system_t {
 public:
  typedef typename Conf::value_t value_t;

  static std::string name() { return "pulsed_pair_injection"; }

  pulsed_pair_injection(const grid_sph_t<Conf>& grid,
                        const domain_comm<Conf, ExecPolicy>* comm = nullptr)
      : m_grid(grid), m_comm(comm) {}

  void init() override {
    sim_env().get_data("B", B);          // Btotal, face-centered
    sim_env().get_data("curlB", curlB);  // curl B, edge-centered (= J in code units, c = 1)
    sim_env().get_data("Rho_e", Rho_e);  // vert-centered, signed charge density
    sim_env().get_data("Rho_p", Rho_p);

    sim_env().params().get_value("pulse_t0", m_t0);
    sim_env().params().get_value("pulse_period", m_period);
    sim_env().params().get_value("pulse_mult", m_mult);
    sim_env().params().get_value("pulse_apex_min", m_apex_min);
    sim_env().params().get_value("pulse_apex_max", m_apex_max);
    sim_env().params().get_value("pulse_r_min", m_r_min);
    sim_env().params().get_value("pulse_r_max", m_r_max);
    sim_env().params().get_value("pulse_T", m_T);
    sim_env().params().get_value("pulse_N", m_N);
    sim_env().params().get_value("pulse_min_cells_per_de", m_min_cells);
    sim_env().params().get_value("q_e", m_qe);
    Logger::print_info("pulsed_pair_injection: t0 = {}, period = {}, mult = {}, apex [{}, {}], r [{}, {}], "
                       "T = {}, N = {}, min_cells_per_de = {}",
                       m_t0, m_period, m_mult, m_apex_min, m_apex_max, m_r_min, m_r_max, m_T, m_N, m_min_cells);
  }

  void update(double dt, uint32_t step) override {
    // One-shot fill on the first step of each pulse (t0, t0 + period, ...). Rho_e/Rho_p may only be refreshed every
    // rho_interval steps, so filling over a multi-step window could re-fill the same cells; one step avoids that.
    double t = double(step) * dt;
    if (t < m_t0 - 0.5 * dt || m_period <= 0.0) return;
    double ph = std::fmod(t - m_t0 + 0.5 * dt, m_period);
    if (ph >= dt) return;
    Logger::print_info("pulsed_pair_injection: pulse at t = {}", t);

    auto B_ptrs = B->get_ptrs();
    auto curlB_ptrs = curlB->get_ptrs();
    auto Rho_e_ptr = Rho_e->dev_ndptr();
    auto Rho_p_ptr = Rho_p->dev_ndptr();
    value_t M = m_mult, a_lo = m_apex_min, a_hi = m_apex_max, r_lo_c = m_r_min, r_hi_c = m_r_max;
    value_t T = m_T, min_cells = m_min_cells, qe = m_qe;
    int N = m_N;

    ptc_injector_dynamic<Conf> injector(m_grid);
    injector.inject_pairs(
        // criteria: on a twisted line, inside [r_min, r_max], and below half the target (so each cell is filled once per pulse)
        [B_ptrs, curlB_ptrs, Rho_e_ptr, Rho_p_ptr, M, a_lo, a_hi, r_lo_c, r_hi_c, min_cells, qe] LAMBDA(
            auto& pos, auto& grid, auto& ext) {
          auto idx = Conf::idx(pos, ext);
          value_t r = grid_sph_t<Conf>::radius(grid.coord_global(pos)[0]);
          value_t th = grid_sph_t<Conf>::theta(grid.coord_global(pos)[1]);
          value_t s = math::sin(th);
          if (s <= value_t(1e-6) || r < r_lo_c || r > r_hi_c) return false;
          value_t apex = r / (s * s);
          if (apex < a_lo || apex > a_hi) return false;
          vec_t<value_t, 3> xc(0.5f, 0.5f, 0.5f);
          auto interp = interpolator<typename Conf::spline_t, Conf::dim>{};
          value_t Br = interp(xc, B_ptrs[0], idx, ext, stagger_t(0b001));
          value_t Bt = interp(xc, B_ptrs[1], idx, ext, stagger_t(0b010));
          value_t Bp = interp(xc, B_ptrs[2], idx, ext, stagger_t(0b100));
          value_t B2 = Br * Br + Bt * Bt + Bp * Bp;
          if (B2 <= value_t(0)) return false;
          value_t cr = interp(xc, curlB_ptrs[0], idx, ext, stagger_t(0b110));
          value_t ct = interp(xc, curlB_ptrs[1], idx, ext, stagger_t(0b101));
          value_t cp = interp(xc, curlB_ptrs[2], idx, ext, stagger_t(0b011));
          value_t target = M * math::abs(cr * Br + ct * Bt + cp * Bp) / math::sqrt(B2);
          if (min_cells > value_t(0)) {   // skin-depth resolution cap (as faux_pair_production)
            value_t dxc = grid.delta[0] < grid.delta[1] ? grid.delta[0] : grid.delta[1];
            value_t n_cap = 1.0 / (qe * qe * min_cells * min_cells * r * r * dxc * dxc);
            if (target > n_cap) target = n_cap;
          }
          value_t rho_tot = math::abs(Rho_e_ptr[idx]) + math::abs(Rho_p_ptr[idx]);
          return target > value_t(0) && rho_tot < value_t(0.5) * target;
        },
        [N] LAMBDA(auto& pos, auto& grid, auto& ext) { return 2 * N; },   // N per species
        [T] LAMBDA(auto& x_global, rand_state& state, PtcType type) {
          // GCA particles carry momentum along B only (p1 = u_par, p2 = p3 = 0), as threshold_pair_scheme_gca.hpp sets
          // its pairs. 2026-12-01 fix: the first version returned the full 3D Maxwell-Juttner vector, and the first real
          // load (cdr-ix-p20m10, t 20) turned every field NaN within 1 R*/c. Keep the parallel component of the 3D draw.
          // v3 (2026-12-01): draw u_par directly. A Gaussian of width sqrt(T) (non-relativistic thermal spread along B), Box-Muller,
          // with rng_uniform as threshold_pair_scheme_gca.hpp uses. v1/v2 drew rng_maxwell_juttner_3d(state, T): diagnostics
          // cdr-ix-dbg / -r3 / -T0 showed every field NaN within 0.1 R*/c of a T = 0.1 load (also when loading only beyond r = 3),
          // while a cold load (T = 0) stayed healthy, so that draw is the trigger.
          if (T <= value_t(0)) return vec_t<value_t, 3>(0.0f, 0.0f, 0.0f);
          value_t u1 = rng_uniform<value_t>(state);
          value_t u2 = rng_uniform<value_t>(state);
          if (u1 < value_t(1e-12)) u1 = value_t(1e-12);
          value_t upar = math::sqrt(T) * math::sqrt(value_t(-2) * math::log(u1)) * math::cos(value_t(2.0 * M_PI) * u2);
          return vec_t<value_t, 3>(upar, 0.0f, 0.0f);
        },
        [B_ptrs, curlB_ptrs, M, N, min_cells, qe] LAMBDA(auto& x_global, PtcType type) -> value_t {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          vec_t<value_t, 3> rel_x;
          index_t<Conf::dim> pos;
          grid.from_global(x_global, pos, rel_x);
          auto idx = Conf::idx(pos, ext);
          auto interp = interpolator<typename Conf::spline_t, Conf::dim>{};
          value_t Br = interp(rel_x, B_ptrs[0], idx, ext, stagger_t(0b001));
          value_t Bt = interp(rel_x, B_ptrs[1], idx, ext, stagger_t(0b010));
          value_t Bp = interp(rel_x, B_ptrs[2], idx, ext, stagger_t(0b100));
          value_t B2 = Br * Br + Bt * Bt + Bp * Bp;
          if (B2 <= value_t(0)) return value_t(0);
          value_t cr = interp(rel_x, curlB_ptrs[0], idx, ext, stagger_t(0b110));
          value_t ct = interp(rel_x, curlB_ptrs[1], idx, ext, stagger_t(0b101));
          value_t cp = interp(rel_x, curlB_ptrs[2], idx, ext, stagger_t(0b011));
          value_t r = grid_sph_t<Conf>::radius(x_global[0]);
          value_t target = M * math::abs(cr * Br + ct * Bt + cp * Bp) / math::sqrt(B2);
          if (min_cells > value_t(0)) {
            value_t dxc = grid.delta[0] < grid.delta[1] ? grid.delta[0] : grid.delta[1];
            value_t n_cap = 1.0 / (qe * qe * min_cells * min_cells * r * r * dxc * dxc);
            if (target > n_cap) target = n_cap;
          }
          // cell volume per radian of phi around this cell
          value_t r_lo = grid_sph_t<Conf>::radius(grid.template coord<0>(pos[0], true));
          value_t r_hi = grid_sph_t<Conf>::radius(grid.template coord<0>(pos[0] + 1, true));
          value_t th_lo = grid_sph_t<Conf>::theta(grid.template coord<1>(pos[1], true));
          value_t th_hi = grid_sph_t<Conf>::theta(grid.template coord<1>(pos[1] + 1, true));
          value_t vol = (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo) / value_t(3) * (math::cos(th_lo) - math::cos(th_hi));
          // each species carries half the target charge density
          return value_t(0.5) * target * vol / (qe * grid.delta[0] * grid.delta[1] * value_t(N));
        });
  }

 private:
  const grid_sph_t<Conf>& m_grid;
  const domain_comm<Conf, ExecPolicy>* m_comm = nullptr;
  double m_t0 = 60.0, m_period = 20.0;
  value_t m_mult = 10.0, m_apex_min = 2.0, m_apex_max = 8.0, m_r_min = 1.05, m_r_max = 30.0;
  value_t m_T = 0.1, m_min_cells = 3.0, m_qe = 1.0;
  int m_N = 1;
  nonown_ptr<vector_field<Conf>> B, curlB;
  nonown_ptr<scalar_field<Conf>> Rho_e, Rho_p;
};

}  // namespace Aperture
