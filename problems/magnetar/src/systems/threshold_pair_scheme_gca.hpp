/*
 * threshold_pair_scheme_gca.hpp — Chen 2017 style threshold pair production as a RadiationPolicy of the
 * radiative_transfer module (2026-11-04, human: "USE THE RADIATIVE_TRANSFER MODULE"; change record
 * wiki debugging/changes/threshold-pairs-rt, code_changes/2026-11-04_threshold-pairs-rt/).
 *
 * Same physics as the old particle-triggered faux_pair_production_part.hpp (removed 2026-12-11), but the
 * pair goes through a photon, so radiative_transfer fills photon_produced / pair_produced (2w per pair) and the
 * photons are moved by the ptc_updater (path_left counts down at c):
 *
 *   emit_photon  : an e± whose BEAM gamma sqrt(1 + u_par^2) >= gamma_thr emits one photon of lab energy
 *                  Eph = k * 2 * gamma_s along the parent velocity (u_par / Gamma) b + v_E (b = total B at the particle,
 *                  spherical basis; 2026-12-11 review: was sign(u_par) b, without the drift), with
 *                  k = Gamma / sqrt(1 + u_par^2) the drift-frame Lorentz factor recovered from the particle's own
 *                  state (GCA, mu = 0). The parent loses Eph: Gamma_new = Gamma - Eph, u_par re-inverted through
 *                  Gamma = k sqrt(1 + u^2), direction kept. No emission if Gamma_new < k. Free path
 *                  ell = photon_path * (1 - jitter / 2 + jitter * u), u uniform [0, 1]; photon_path = 0 means
 *                  the pair is made in the same step at the parent (create_pairs runs right after emit_photons).
 *   produce_pair : a photon whose path_left <= 0 becomes an e- e+ pair at its position, each child with
 *                  u_par = sign(p.b) sqrt(gamma_s^2 - 1), mu = 0, lab Gamma = Eph / 2 = k gamma_s, the photon's
 *                  weight. Sum of gamma w is conserved.
 *   region gate  : apex_max > 0 keeps only parents on dipole lines with r / sin^2(theta) <= apex_max.
 *
 * Config keys are those of faux_pair_production_part, so a config switches by changing the scheme only:
 *   faux_part_gamma_thr (10), faux_part_gamma_s (1.2), faux_part_photon_path (0), faux_part_photon_jitter (2),
 *   faux_part_apex_max (0). Writes are bounded by the real photon / particle buffer sizes (buffer guards; 2026-12-11
 *   review: they used max_ph_num / max_ptc_num with a default of 100, below the buffers' default 10000).
 * Not ported: faux_part_n_per_event (one pair per event; radiative_transfer emits ph_per_scatter = 1 here) and
 * faux_part_max_multiplicity (the density cap, off in the Chen-replicate runs).
 * Differences from the old faux_pair_production_part: (1) a photon emitted at r < 1 or leaving the domain before it
 * converts is removed by the ptc_updater, so its pair is lost while the parent has paid (the old system did the
 * same for path > 0); (2) with path > 0 the photon flies straight at c instead of the pair being placed instantly.
 *
 * 2026-11-16 toy pair source (code_changes/2026-11-16_toy-pair-source; wiki debugging/changes/toy-pair-source;
 * human: "even if the literature suggests M~1 near star, lets make the toy model to see what COULD happen", energy
 * "Free pairs", spread "Log-uniform, forward"). New keys, all off by default (defaults = the code path above, bit
 * for bit: no extra random draws, child Gamma = Eph / 2, weight = photon weight):
 *   faux_part_pair_mult    (float, 1): each conversion makes M times the charge.
 *   faux_part_pair_samples (int, 1):   macro-pairs per conversion; each child weight = photon weight x M / samples.
 *                                      The particle-buffer guard reserves 2 x samples slots per conversion.
 *   faux_part_u_min, faux_part_u_max (float, both default sqrt(gamma_s^2 - 1)): when u_max > u_min, each child's
 *                                      |u_par| is drawn log-uniformly in [u_min, u_max], independently for e- and e+;
 *                                      sign = sign(p.b) (forward), Gamma = k sqrt(1 + u^2), k = Eph / (2 gamma_s).
 * Energy ("free pairs"): the parent still pays only Eph = 2 k gamma_s (emit_photon unchanged); the children's energy
 * is not charged to anything. When any toy key is on, a host_device tally sums, since the start of this job (a restart
 * starts at 0): the children's energy sum(w_child Gamma_child), the converted photons' energy sum(w_ph Eph), and the
 * pair charge made sum(2 w_ph M); begin_step prints it at every fld output. Injected excess = children - photons
 * (code units: weight x m_e c^2).
 * Side effects (radiative_transfer is not changed): (a) its pair_produced tally adds 2 x photon weight after
 * produce_pair returns; with M != 1 the photon's weight is scaled by M just before it is deleted, so pair_produced
 * counts the multiplied charge. (b) its tracking marks only slots offset and offset + 1, so with samples > 1 only
 * the first macro-pair of a conversion can be tracked.
 */
#pragma once

#include "core/buffer.hpp"
#include "core/particle_structs.h"
#include "core/random.h"
#include "data/fields.h"
#include "data/particle_data.h"
#include "framework/environment.h"
#include "systems/grid.h"
#include "systems/grid_sph.hpp"
#include "systems/policies/coord_policy_spherical_gca.hpp"
#include "utils/interpolation.hpp"
#include "utils/logger.h"
#include "utils/nonown_ptr.hpp"
#include "utils/util_functions.h"
#include <stdexcept>

namespace Aperture {

template <typename Conf>
struct threshold_pair_scheme_gca {
  using value_t = typename Conf::value_t;

  const grid_t<Conf>& m_grid;
  value_t gamma_thr = 10.0f;
  value_t gamma_s = 1.2f;
  value_t photon_path = 0.0f;
  value_t photon_jitter = 2.0f;
  value_t apex_max = 0.0f;
  size_t ph_capacity = 0;
  size_t ptc_capacity = 0;
  // 2026-11-16 toy pair source (see the header)
  value_t pair_mult = 1.0f;
  int pair_samples = 1;
  value_t u_min = -1.0f, u_max = -1.0f;  // < 0 = not set: both become sqrt(gamma_s^2 - 1)
  bool toy_on = false, spread_on = false;
  double* m_tally = nullptr;                // [children energy, photon energy, pair charge]; device ptr on GPU builds
  buffer<double>* m_tally_owner = nullptr;  // host-side owner, kept for the whole run (the struct is copied into launches)
  int64_t m_fld_interval = 1;
  vec_t<ndptr_const<value_t, Conf::dim>, 3> m_B, m_E;

  threshold_pair_scheme_gca(const grid_t<Conf>& grid) : m_grid(grid) {}

  void init() {
    sim_env().params().get_value("faux_part_gamma_thr", gamma_thr);
    sim_env().params().get_value("faux_part_gamma_s", gamma_s);
    sim_env().params().get_value("faux_part_photon_path", photon_path);
    sim_env().params().get_value("faux_part_photon_jitter", photon_jitter);
    sim_env().params().get_value("faux_part_apex_max", apex_max);
    // Buffer guards: the real capacities of the photon and particle buffers (registered before init)
    nonown_ptr<photon_data_t> phd;
    nonown_ptr<particle_data_t> ptcd;
    sim_env().get_data("photons", phd);
    sim_env().get_data("particles", ptcd);
    ph_capacity = phd->size();
    ptc_capacity = ptcd->size();
    nonown_ptr<vector_field<Conf>> B, E;
    sim_env().get_data("B", B);  // total field B0 + Bdelta
    sim_env().get_data("E", E);  // total field, for the E x B drift of the photon direction
#ifdef GPU_ENABLED
    for (int i = 0; i < 3; i++) m_B[i] = B->at(i).dev_ndptr_const();
    for (int i = 0; i < 3; i++) m_E[i] = E->at(i).dev_ndptr_const();
#else
    for (int i = 0; i < 3; i++) m_B[i] = B->at(i).host_ndptr_const();
    for (int i = 0; i < 3; i++) m_E[i] = E->at(i).host_ndptr_const();
#endif
    if (2.0f * gamma_s >= gamma_thr)
      throw std::runtime_error("threshold_pair_scheme_gca: 2 gamma_s must be below gamma_thr");
    Logger::print_info("threshold_pair_scheme_gca (radiative_transfer): gamma_thr = {}, gamma_s = {}, "
                       "photon_path = {} (0 = pair in the same step), photon_jitter = {}, apex_max = {} (0 = off)",
                       gamma_thr, gamma_s, photon_path, photon_jitter, apex_max);
    // 2026-11-16 toy pair source
    int64_t samples = 1;
    sim_env().params().get_value("faux_part_pair_mult", pair_mult);
    sim_env().params().get_value("faux_part_pair_samples", samples);
    sim_env().params().get_value("faux_part_u_min", u_min);
    sim_env().params().get_value("faux_part_u_max", u_max);
    sim_env().params().get_value("fld_output_interval", m_fld_interval);
    if (m_fld_interval < 1) m_fld_interval = 1;
    pair_samples = (int)samples;
    const value_t us = math::sqrt(gamma_s * gamma_s - 1.0f);
    if (u_min < 0.0f) u_min = us;
    if (u_max < 0.0f) u_max = us;
    if (!(pair_mult > 0.0f)) throw std::runtime_error("threshold_pair_scheme_gca: faux_part_pair_mult must be > 0");
    if (pair_samples < 1) throw std::runtime_error("threshold_pair_scheme_gca: faux_part_pair_samples must be >= 1");
    if (u_max < u_min)
      throw std::runtime_error("threshold_pair_scheme_gca: faux_part_u_max must be >= faux_part_u_min");
    spread_on = (u_max > u_min);
    if (spread_on && !(u_min > 0.0f))
      throw std::runtime_error("threshold_pair_scheme_gca: faux_part_u_min must be > 0 for the log-uniform spread");
    toy_on = (pair_mult != 1.0f) || (pair_samples != 1) || spread_on;
    Logger::print_info("threshold_pair_scheme_gca toy pair source: faux_part_pair_mult = {}, faux_part_pair_samples = {}, "
                       "faux_part_u_min = {}, faux_part_u_max = {} (default sqrt(gamma_s^2 - 1) = {}); spread {}; toy "
                       "source {}", pair_mult, pair_samples, u_min, u_max, us,
                       spread_on ? "log-uniform, forward" : "off",
                       toy_on ? "ON (free pairs: the children's energy is not charged; tally printed at fld outputs)"
                              : "off (the original code path)");
    if (toy_on) {
      m_tally_owner = new buffer<double>(3, MemType::host_device);
      m_tally_owner->assign_host(0.0);
#ifdef GPU_ENABLED
      m_tally_owner->assign_dev(0.0);
      m_tally = m_tally_owner->dev_ptr();
#else
      m_tally = m_tally_owner->host_ptr();
#endif
    }
  }

  // 2026-11-16 toy pair source: called by radiative_transfer::update at the start of every step (host side)
  void begin_step(double time, double dt, uint32_t step) {
    if (!toy_on || m_tally_owner == nullptr) return;
    if (step == 0 || step % (uint32_t)m_fld_interval != 0) return;
#ifdef GPU_ENABLED
    m_tally_owner->copy_to_host();
#endif
    const double* h = m_tally_owner->host_ptr();
    Logger::print_info("toy pairs (t = {}, step {}, sums since the start of this job): children energy {:.6e}, "
                       "converted photon energy {:.6e}, injected excess {:.6e}, pair charge made {:.6e}",
                       time, step, h[0], h[1], h[0] - h[1], h[2]);
  }

  HOST_DEVICE size_t emit_photon(const Grid<Conf::dim, value_t>& grid, const extent_t<Conf::dim>& ext,
                                 ptc_ptrs& ptc, size_t tid, ph_ptrs& ph, size_t ph_num,
                                 unsigned long long int* ph_pos, rand_state& state, value_t dt) {
    const value_t gamma = ptc.E[tid];
    const value_t u_par = ptc.p1[tid];
    const value_t gpar = math::sqrt(1.0f + u_par * u_par);
    if (gpar < gamma_thr) return 0;  // trigger on the BEAM (drift-frame) gamma
    auto idx = Conf::idx(ptc.cell[tid], ext);
    auto pos = get_pos(idx, ext);
    if (apex_max > 0.0f) {
      value_t r = grid_sph_t<Conf>::radius(grid.coord(0, pos[0], ptc.x1[tid]));
      value_t th = grid_sph_t<Conf>::theta(grid.coord(1, pos[1], ptc.x2[tid]));
      value_t s2 = math::sin(th) * math::sin(th);
      if (!(s2 > 0.0f) || r > apex_max * s2) return 0;
    }
    const value_t k = gamma / gpar;
    const value_t Eph = k * 2.0f * gamma_s;
    const value_t gamma_new = gamma - Eph;
    if (!(gamma_new >= k)) return 0;
    auto x = vec_t<value_t, 3>(ptc.x1[tid], ptc.x2[tid], ptc.x3[tid]);
    auto interp = interp_t<1, Conf::dim>{};
    value_t b1 = interp(x, m_B[0], idx, ext, stagger_t(0b001));
    value_t b2 = interp(x, m_B[1], idx, ext, stagger_t(0b010));
    value_t b3 = interp(x, m_B[2], idx, ext, stagger_t(0b100));
    value_t bm = math::sqrt(b1 * b1 + b2 * b2 + b3 * b3);
    if (!(bm > 0.0f)) return 0;
    const value_t sign = u_par >= 0.0f ? 1.0f : -1.0f;
    // Photon direction = the parent's velocity direction, (u_par / Gamma) b + v_E (GCA with mu = 0), so the photon
    // carries the E x B drift as well as the motion along B. v_E = 0 gives sign(u_par) b, as before.
    vec_t<value_t, 3> Bv(b1, b2, b3), Ev;
    Ev[0] = interp(x, m_E[0], idx, ext, stagger_t(0b110));
    Ev[1] = interp(x, m_E[1], idx, ext, stagger_t(0b101));
    Ev[2] = interp(x, m_E[2], idx, ext, stagger_t(0b011));
    const auto vE = coord_policy_spherical_gca<Conf>::f_v_E(Ev, Bv);
    const value_t vpar = u_par / gamma;
    vec_t<value_t, 3> n_ph(vpar * b1 / bm + vE[0], vpar * b2 / bm + vE[1], vpar * b3 / bm + vE[2]);
    value_t nm = math::sqrt(n_ph.dot(n_ph));
    if (nm > TINY) {
      n_ph *= (1.0f / nm);
    } else {
      n_ph = vec_t<value_t, 3>(sign * b1 / bm, sign * b2 / bm, sign * b3 / bm);
    }
    size_t offset = ph_num + atomic_add(ph_pos, 1);
    if (offset >= ph_capacity) return 0;  // photon buffer full: parent untouched (set_num clamps the count)
    const value_t gpar_new = gamma_new / k;
    ptc.p1[tid] = sign * math::sqrt(max(gpar_new * gpar_new - 1.0f, value_t(0)));
    ptc.E[tid] = gamma_new;
    value_t ell = photon_path * (1.0f - 0.5f * photon_jitter + photon_jitter * rng_uniform<value_t>(state));
    if (ell < 0.0f) ell = 0.0f;
    ph.x1[offset] = ptc.x1[tid];
    ph.x2[offset] = ptc.x2[tid];
    ph.x3[offset] = ptc.x3[tid];
    ph.p1[offset] = Eph * n_ph[0];
    ph.p2[offset] = Eph * n_ph[1];
    ph.p3[offset] = Eph * n_ph[2];
    ph.E[offset] = Eph;
    ph.weight[offset] = ptc.weight[tid];
    ph.path_left[offset] = ell;
    ph.cell[offset] = ptc.cell[tid];
    return offset;
  }

  HOST_DEVICE size_t produce_pair(const Grid<Conf::dim, value_t>& grid, const extent_t<Conf::dim>& ext,
                                  ph_ptrs& ph, size_t tid, ptc_ptrs& ptc, size_t ptc_num,
                                  unsigned long long int* ptc_pos, rand_state& state, value_t dt) {
    if (ph.path_left[tid] > 0.0f) return 0;
    const value_t eph = ph.E[tid];
    if (!(eph >= 2.0f * gamma_s)) return 0;
    auto cell = ph.cell[tid];
    auto idx = Conf::idx(cell, ext);
    auto x = vec_t<value_t, 3>(ph.x1[tid], ph.x2[tid], ph.x3[tid]);
    auto interp = interp_t<1, Conf::dim>{};
    value_t b1 = interp(x, m_B[0], idx, ext, stagger_t(0b001));
    value_t b2 = interp(x, m_B[1], idx, ext, stagger_t(0b010));
    value_t b3 = interp(x, m_B[2], idx, ext, stagger_t(0b100));
    const value_t pdotb = ph.p1[tid] * b1 + ph.p2[tid] * b2 + ph.p3[tid] * b3;
    if (toy_on) return produce_pair_toy(ph, tid, ptc, ptc_num, ptc_pos, state, x, cell, eph, pdotb);
    size_t offset = ptc_num + atomic_add(ptc_pos, 2);
    if (offset + 2 > ptc_capacity) {
      ph.cell[tid] = empty_cell;  // particle buffer full: the photon is dropped without a pair
      return 0;
    }
    const value_t sign = pdotb >= 0.0f ? 1.0f : -1.0f;
    const value_t us = math::sqrt(gamma_s * gamma_s - 1.0f);
    for (int c = 0; c < 2; c++) {
      const size_t i = offset + c;
      ptc.x1[i] = x[0];
      ptc.x2[i] = x[1];
      ptc.x3[i] = x[2];
      ptc.p1[i] = sign * us;
      ptc.p2[i] = 0.0f;
      ptc.p3[i] = 0.0f;
      ptc.E[i] = 0.5f * eph;  // = k gamma_s, the parent's drift factor carried by the photon
      ptc.aux1[i] = 0.0f;
      ptc.weight[i] = ph.weight[tid];
      ptc.cell[i] = cell;
      ptc.flag[i] = set_ptc_type_flag(flag_or(PtcFlag::secondary),
                                      c == 0 ? PtcType::electron : PtcType::positron);
    }
    return offset;
  }

  // 2026-11-16 toy pair source: M x the charge in `pair_samples` macro-pairs; each child's |u_par| log-uniform in
  // [u_min, u_max] (u_min = u_max = sqrt(gamma_s^2 - 1) without spread); Gamma = k sqrt(1 + u^2). Free pairs: the
  // children's energy is not charged to anything (tallied only).
  template <typename CellT>
  HOST_DEVICE size_t produce_pair_toy(ph_ptrs& ph, size_t tid, ptc_ptrs& ptc, size_t ptc_num,
                                      unsigned long long int* ptc_pos, rand_state& state,
                                      const vec_t<value_t, 3>& x, CellT cell, value_t eph, value_t pdotb) {
    const int n = pair_samples;
    size_t offset = ptc_num + atomic_add(ptc_pos, (unsigned long long int)(2 * n));
    if (offset + 2 * n > ptc_capacity) {
      ph.cell[tid] = empty_cell;  // particle buffer full: the photon is dropped without pairs
      return 0;
    }
    const value_t sign = pdotb >= 0.0f ? 1.0f : -1.0f;
    const value_t k = eph / (2.0f * gamma_s);
    const value_t wph = ph.weight[tid];
    const value_t wc = wph * pair_mult / value_t(n);
    const value_t lnr = spread_on ? math::log(u_max / u_min) : value_t(0);
    double e_children = 0.0;
    for (int c = 0; c < 2 * n; c++) {
      const size_t i = offset + c;
      value_t u = u_min;
      if (spread_on) u = u_min * math::exp(lnr * rng_uniform<value_t>(state));
      const value_t G = k * math::sqrt(1.0f + u * u);
      ptc.x1[i] = x[0];
      ptc.x2[i] = x[1];
      ptc.x3[i] = x[2];
      ptc.p1[i] = sign * u;
      ptc.p2[i] = 0.0f;
      ptc.p3[i] = 0.0f;
      ptc.E[i] = G;
      ptc.aux1[i] = 0.0f;
      ptc.weight[i] = wc;
      ptc.cell[i] = cell;
      ptc.flag[i] = set_ptc_type_flag(flag_or(PtcFlag::secondary),
                                      (c % 2 == 0) ? PtcType::electron : PtcType::positron);
      e_children += double(wc) * double(G);
    }
    if (m_tally != nullptr) {
      atomic_add(&m_tally[0], e_children);
      atomic_add(&m_tally[1], double(wph) * double(eph));
      atomic_add(&m_tally[2], 2.0 * double(wph) * double(pair_mult));
    }
    ph.weight[tid] = wph * pair_mult;  // radiative_transfer's pair_produced adds 2 x this weight; the photon is deleted next
    return offset;
  }
};

}  // namespace Aperture
