/*
 * Copyright (c) 2023 Alex Chen.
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
#include "data/particle_data.h"
#include "data/rng_states.h"
#include "framework/environment.h"
#include "framework/system.h"
#include "systems/domain_comm.h"
#include "systems/grid_sph.hpp"
#include "utils/index.hpp"
#include "utils/nonown_ptr.hpp"
#include "utils/util_functions.h"
#include <memory>

namespace Aperture {

// =========================================================================
// Particle-triggered faux pair production — mirrors the prismatic
// `pair_produce_single` (stage 1, instant pairs), NOT the field-triggered
// `faux_pair_production`.
//
//   trigger : any electron/positron whose BEAM (drift-frame) Lorentz factor
//             sqrt(1+u_par^2) >= gamma_thr emits — NOT the lab gamma, which
//             the drift factor inflates (see GCA consistency note below)
//   children: n_per_event pairs, each child at gamma_s in the drift/plasma
//             frame along the parent's direction (GCA: u_par = sign *
//             sqrt(gamma_s^2 - 1) is invariant under the perpendicular drift
//             boost; lab gamma = k * gamma_s), mu = 0, carrying the parent's
//             weight, born at the parent's position
//   recoil  : parent loses lab energy k * 2 * gamma_s * n_per_event,
//             direction kept (u_par re-inverted through the GCA relation)
//
// GCA consistency (fix, 2026-09-21): the GCA pusher maintains
// Gamma = k*sqrt(1+u_par^2) (mu = 0 in this code), k being the ExB
// drift-frame Lorentz factor. A purely Cartesian recoil (p = sqrt(Gamma^2-1))
// multiplies u_par by k on EVERY firing — harmless where k = 1, explosive
// (float32 overflow -> inf) inside drift-critical cells where k saturates at
// its clamp; this was the root cause of the faux_pairs-7 NaN (see
// wiki/debugging/pairs7-nan-event.md). k is recovered per particle as
// Gamma/sqrt(1+u_par^2) — no field interpolation, and exactly consistent with
// the pusher's own bookkeeping. At k = 1 every formula below reduces to the
// previous prismatic-style Cartesian form.
//
// Total gamma*w is conserved exactly — the children's rest mass comes out
// of the parent. No fields, no photons, no cascade generations, no density
// cap (the prismatic reference run retires pair_max_multiplicity = 0).
//
// Config keys (defaults = the prismatic reference):
//   faux_part_gamma_thr    = 10.0   (pair_gamma_thr)
//   faux_part_gamma_s      = 1.2    (pair_gamma_secondary)
//   faux_part_n_per_event  = 1
//   faux_part_apex_max     = 0      (region gate, 2026-09-29: only particles whose dipole
//                                    field line r/sin^2(theta) has apex <= this make pairs,
//                                    i.e. pairs only on the twisted band lines; 0 = off.
//                                    Our addition — prismatic has no region gate, it only
//                                    kills photons beyond ph_kill_r = 6.)
//   faux_part_photon_path  = 0      (photon free path, 2026-10-15, wiki debugging/changes/photon-path:
//                                    > 0 places the pair a straight-line distance
//                                    ell = path * (1 - jitter/2 + jitter * u), u uniform in [0, 1],
//                                    from the parent along its direction of motion (sign(u_par) b),
//                                    as prismatic's fixed_path photons (pair_photon_path); the
//                                    conversion is instant (no photon travel time). A photon that
//                                    lands at r < 1 (into the star) or outside this rank's domain
//                                    makes no pair; the parent still pays the recoil. 0 = off, the
//                                    pair is born at the parent (previous behaviour).)
//   faux_part_photon_jitter = 2.0   (pair_photon_path_jitter; path 0.1, jitter 2 -> ell in [0, 0.2])
//   faux_part_max_multiplicity = 0  (density cap, 2026-10-28, code_changes/2026-10-28_pair-cap: an event is
//                                    skipped, parent untouched, where the cell the pair would be born in
//                                    already holds |Rho_e| + |Rho_p| (+ |Rho_i|) > M |J.b|, i.e. more than M
//                                    times the charge density its current needs — the reference of the
//                                    surface injector's inj_max_multiplicity. Prismatic's
//                                    pair_max_multiplicity is the same idea with n_GJ = |2 Omega B_z| as the
//                                    reference, for instant pairs only; Omega = 0 here. Checked at the
//                                    landing cell when photon_path > 0. Needs rho_interval = 1 (Rho fresh
//                                    every step). 0 = off.)
// Buffer guard (2026-09-29): children are only written if they fit in the particle
// buffer (ptc->size()); otherwise the event is skipped and the parent is left untouched.
// =========================================================================
template <typename Conf, template <class> class ExecPolicy>
class faux_pair_production_part : public system_t {
 public:
  typedef typename Conf::value_t value_t;

  static std::string name() { return "faux_pair_production_part"; }

  faux_pair_production_part(const grid_sph_t<Conf>& grid,
                            const domain_comm<Conf, ExecPolicy>* comm = nullptr)
      : m_grid(grid), m_comm(comm) {}

  void init() override {
    sim_env().get_data("particles", ptc);
    sim_env().params().get_value("faux_part_gamma_thr", m_gamma_thr);
    sim_env().params().get_value("faux_part_gamma_s", m_gamma_s);
    sim_env().params().get_value("faux_part_n_per_event", m_n_per_event);
    sim_env().params().get_value("faux_part_apex_max", m_apex_max);
    sim_env().params().get_value("faux_part_photon_path", m_photon_path);
    sim_env().params().get_value("faux_part_photon_jitter", m_photon_jitter);
    sim_env().get_data("B", B);  // total field B0 + Bdelta (the pusher's "B")
    sim_env().get_data("rng_states", rng_states);
    // density cap (see header): charge densities and current at the birth cell
    sim_env().params().get_value("faux_part_max_multiplicity", m_max_mult);
    sim_env().get_data("J", J);
    sim_env().get_data("Rho_e", Rho_e);
    sim_env().get_data("Rho_p", Rho_p);
    int num_species = 2;
    sim_env().params().get_value("num_species", num_species);
    if (num_species >= 3) sim_env().get_data("Rho_i", Rho_i);
    if (m_max_mult > 0.0) {
      int rho_interval = -1;
      sim_env().params().get_value("rho_interval", rho_interval);
      if (rho_interval != 1)
        Logger::print_err("faux_pair_production_part: faux_part_max_multiplicity is set but rho_interval = {} "
                          "(not 1): the cap reads stale Rho", rho_interval);
    }
    Logger::print_info("faux_pair_production_part: gamma_thr = {}, gamma_s = {}, n_per_event = {}, "
                       "apex_max = {} (0 = no region gate), photon_path = {} (0 = pairs at the parent), "
                       "photon_jitter = {}, max_multiplicity = {} (0 = uncapped; counts Rho_i: {})",
                       m_gamma_thr, m_gamma_s, m_n_per_event, m_apex_max, m_photon_path,
                       m_photon_jitter, m_max_mult, Rho_i != nullptr);
  }

  void update(double dt, uint32_t step) override {
    auto num = ptc->number();
    if (num == 0) return;

    value_t gamma_thr = m_gamma_thr;
    value_t gamma_s = m_gamma_s;
    int n_ev = m_n_per_event > 1 ? m_n_per_event : 1;
    int n_child = 2 * n_ev;
    value_t apex_max = m_apex_max;
    size_t capacity = ptc->size();

    // Reserve-slot counter, seeded with the current count: children are
    // appended after the original `num` particles (same pattern as the
    // boundary_condition surface injector).
    buffer<unsigned long long int> pos(1, ExecPolicy<Conf>::data_mem_type());
    pos[0] = num;
    pos.copy_to_device();

    value_t photon_path = m_photon_path;
    value_t photon_jitter = m_photon_jitter;
    // photons that make no pair (into the star or out of this rank's domain), for the log
    buffer<unsigned long long int> lost(2, ExecPolicy<Conf>::data_mem_type());
    lost[0] = 0;  // photons lost
    lost[1] = 0;  // events skipped by the density cap
    lost.copy_to_device();

    value_t max_mult = m_max_mult;
    auto rho_e = Rho_e->dev_ndptr();
    auto rho_p = Rho_p->dev_ndptr();
    bool has_rho_i = (Rho_i != nullptr);
    auto rho_i = has_rho_i ? Rho_i->dev_ndptr() : rho_p;  // placeholder, never read then

    ExecPolicy<Conf>::launch(
        [num, gamma_thr, gamma_s, n_ev, n_child, apex_max, capacity, photon_path, photon_jitter,
         max_mult, rho_e, rho_p, rho_i, has_rho_i]
        LAMBDA(auto ptc, auto ptc_pos, auto ptc_id, auto b, auto j, auto states, auto n_lost) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);
          ExecPolicy<Conf>::loop(0, num, [&] LAMBDA(auto n) {
            if (ptc.cell[n] == empty_cell) return;
            const uint32_t sp = get_ptc_type(ptc.flag[n]);
            if (sp != (uint32_t)PtcType::electron &&
                sp != (uint32_t)PtcType::positron)
              return;

            const value_t gamma = ptc.E[n];
            const value_t u_par = ptc.p1[n];

            // GCA bookkeeping: the pusher maintains Gamma = k*sqrt(1+u_par^2)
            // (mu = 0), so k = Gamma/sqrt(1+u_par^2) is recovered from the
            // particle's own state — exactly consistent with the pusher, no
            // field interpolation needed. In normal cells k = 1 and every
            // formula below reduces to the Cartesian prismatic-style form.
            const value_t gpar = math::sqrt(1.0 + u_par * u_par);
            if (gpar < gamma_thr) return;  // trigger on BEAM (drift-frame) gamma

            // Region gate: pairs only on field lines whose dipole apex r/sin^2(theta) is
            // <= apex_max (the twisted band's lines). Checked after the cheap gamma test.
            if (apex_max > 0.0) {
              auto idx = Conf::idx(ptc.cell[n], ext);
              auto pos = get_pos(idx, ext);  // HD free function (idx.get_pos() is host-only)
              value_t r = grid_sph_t<Conf>::radius(grid.coord(0, pos[0], ptc.x1[n]));
              value_t th = grid_sph_t<Conf>::theta(grid.coord(1, pos[1], ptc.x2[n]));
              value_t s2 = math::sin(th) * math::sin(th);
              if (!(s2 > 0.0) || r > apex_max * s2) return;  // apex = r / sin^2 > apex_max
            }

            const value_t k = gamma / gpar;  // drift-frame Lorentz factor, >= 1

            // recoil: parent loses lab energy k * 2 * gamma_s * n_ev; each
            // child carries lab gamma = k * gamma_s (i.e. gamma_s in the
            // drift/plasma frame; u_par is invariant under the perpendicular
            // drift boost, so children keep p1 = sign * sqrt(gamma_s^2 - 1)).
            const value_t gamma_new = gamma - k * 2.0 * gamma_s * n_ev;
            if (!(gamma_new >= k)) return;  // parent cannot drop below drift-comoving

            // GCA (u_par, mu): invert Gamma = k*sqrt(1+u^2) -> u = sqrt((G/k)^2-1)
            const value_t sign = u_par >= 0.0 ? 1.0 : -1.0;
            const value_t us = math::sqrt(gamma_s * gamma_s - 1.0);
            const value_t gpar_new = gamma_new / k;
            const value_t pp1 = sign * math::sqrt(gpar_new * gpar_new - 1.0);

            // Where the pair is born. Default (photon_path = 0): at the parent, along its
            // direction. With a photon free path: a straight line from the parent along
            // sign(u_par) b (total B at the parent's cell), length ell; the children move
            // along the photon direction projected on the local b at the landing cell.
            uint32_t c_cell = ptc.cell[n];
            value_t c_x1 = ptc.x1[n], c_x2 = ptc.x2[n], c_x3 = ptc.x3[n];
            value_t c_sign = sign;
            if (photon_path > 0.0) {
              bool converts = true;
              auto idx = Conf::idx(ptc.cell[n], ext);
              auto pos = get_pos(idx, ext);
              vec_t<value_t, 3> xs(grid.coord(0, pos[0], ptc.x1[n]),
                                   grid.coord(1, pos[1], ptc.x2[n]), ptc.x3[n]);
              value_t b1 = b[0][idx], b2 = b[1][idx], b3 = b[2][idx];
              value_t bm = math::sqrt(b1 * b1 + b2 * b2 + b3 * b3);
              if (!(bm > 0.0)) return;  // no direction: skip the event, parent untouched
              value_t d1 = sign * b1 / bm, d2 = sign * b2 / bm, d3 = sign * b3 / bm;
              grid_sph_t<Conf>::vec_to_cart(d1, d2, d3, xs[0], xs[1], xs[2]);
              value_t ell = photon_path * (1.0 - 0.5 * photon_jitter +
                                           photon_jitter * rng.template uniform<value_t>());
              if (ell < 0.0) ell = 0.0;
              auto xc = grid_sph_t<Conf>::coord_to_cart(xs);
              xc[0] += ell * d1;
              xc[1] += ell * d2;
              xc[2] += ell * d3;
              auto xn = grid_sph_t<Conf>::coord_from_cart(xc);  // (ln r, theta, phi)
              index_t<Conf::dim> pn;
              vec_t<value_t, 3> rel;
              if (grid.is_in_bound(xn)) {
                grid.from_global(xn, pn, rel);
                if (!grid.is_in_bound(pn)) converts = false;
              } else {
                converts = false;  // r < 1 (into the star) or outside this rank's domain
              }
              if (!converts) {
                // the photon is emitted but makes no pair: the parent still pays the recoil
                ptc.p1[n] = pp1;
                ptc.E[n] = gamma_new;
                atomic_add(&n_lost[0], 1);
                return;
              }
              auto idn = Conf::idx(pn, ext);
              c_cell = idn.linear;
              c_x1 = rel[0];
              c_x2 = rel[1];
              c_x3 = xn[2];
              value_t e1 = b[0][idn], e2 = b[1][idn], e3 = b[2][idn];
              grid_sph_t<Conf>::vec_to_cart(e1, e2, e3, xn[0], xn[1], xn[2]);
              c_sign = (d1 * e1 + d2 * e2 + d3 * e3) >= 0.0 ? 1.0 : -1.0;
            }

            // Density cap (header): skip the event, parent untouched, where the birth cell already
            // holds more than max_mult times the charge density its current needs. Same cell-local
            // read as the surface injector's multiplicity gate (components at the cell index).
            if (max_mult > 0.0) {
              auto ic = Conf::idx(c_cell, ext);
              value_t rho_abs = math::abs(rho_e[ic]) + math::abs(rho_p[ic]);
              if (has_rho_i) rho_abs += math::abs(rho_i[ic]);
              value_t B1 = b[0][ic], B2 = b[1][ic], B3 = b[2][ic];
              value_t Bm2 = B1 * B1 + B2 * B2 + B3 * B3;
              value_t jpar = (Bm2 > 0.0)
                  ? math::abs(j[0][ic] * B1 + j[1][ic] * B2 + j[2][ic] * B3) / math::sqrt(Bm2)
                  : 0.0;
              if (rho_abs > max_mult * jpar) {
                atomic_add(&n_lost[1], 1);
                return;
              }
            }

            // reserve n_child slots; bail (parent untouched) if the slot
            // is not empty (overflow guard, matching the boundary_condition)
            const size_t ptc_offset = atomic_add(&ptc_pos[0], n_child);
            if (ptc_offset + n_child > capacity) return;  // buffer full: skip, parent untouched
            if (ptc.cell[ptc_offset] != empty_cell) return;

            // commit the parent only now that the slots are secured
            ptc.p1[n] = pp1;
            ptc.E[n] = gamma_new;
            // p2 (mu) and p3 are left untouched (mu = 0 in this code)

            const uint32_t base_flag = flag_or(PtcFlag::secondary);
            for (int c = 0; c < n_child; c++) {
              const size_t i = ptc_offset + c;
              ptc.x1[i] = c_x1;
              ptc.x2[i] = c_x2;
              ptc.x3[i] = c_x3;
              ptc.p1[i] = c_sign * us;
              ptc.p2[i] = 0.0;
              ptc.p3[i] = 0.0;
              ptc.E[i] = k * gamma_s;  // lab gamma; = gamma_s when k = 1
              ptc.weight[i] = ptc.weight[n];
              ptc.cell[i] = c_cell;
              ptc.flag[i] = set_ptc_type_flag(
                  base_flag,
                  (c % 2 == 0) ? PtcType::electron : PtcType::positron);
              ptc.id[i] = atomic_add(ptc_id, 1);
            }
          });
        },
        *ptc, pos, ptc->ptc_id(), B, J, rng_states, lost);

    pos.copy_to_host();
    ptc->set_num(pos[0]);
    if ((photon_path > 0.0 || max_mult > 0.0) && step % 1000 == 0) {
      lost.copy_to_host();
      Logger::print_info("faux_pair_production_part: {} pairs made, {} photons lost (star or domain), "
                         "{} events capped this step",
                         (pos[0] - num) / n_child, lost[0], lost[1]);
    }
  }

 private:
  const grid_sph_t<Conf>& m_grid;
  const domain_comm<Conf, ExecPolicy>* m_comm = nullptr;
  value_t m_gamma_thr = 10.0;
  value_t m_apex_max = 0.0;  // region gate (dipole apex of the parent's field line), 0 = off
  value_t m_gamma_s = 1.2;
  int m_n_per_event = 1;
  value_t m_photon_path = 0.0;    // photon free path (R_*), 0 = pairs at the parent
  value_t m_photon_jitter = 2.0;  // ell = path * (1 - jitter/2 + jitter * u)
  value_t m_max_mult = 0.0;       // density cap (birth cell |Rho| > M |J.b|), 0 = off
  nonown_ptr<particles_t> ptc;
  nonown_ptr<vector_field<Conf>> B, J;
  nonown_ptr<scalar_field<Conf>> Rho_e, Rho_p, Rho_i;
  nonown_ptr<rng_states_t<typename ExecPolicy<Conf>::exec_tag>> rng_states;
};

}  // namespace Aperture
