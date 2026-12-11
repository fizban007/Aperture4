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

#include "core/particle_structs.h"
#include "core/random.h"
#include "data/fields.h"
#include "data/phase_space.hpp"
#include "data/particle_data.h"   // 2026-11-09 (compression-switch): photon_data_t, to clear photons at the start
#include "framework/environment.h"
#include "systems/grid.h"
#include "utils/interpolation.hpp"
#include "utils/util_functions.h"
#include "utils/logger.h"   // 2026-11-05 (pair-mfp-scale): log pair_mfp_scale in init()
#include "systems/policies/coord_policy_spherical_gca.hpp"
// #include "systems/policies/coord_policy_spherical_gca_new.hpp"
// #include <cstdlib>


namespace Aperture {

template <typename T>
HD_INLINE bool isnan(T val) {
    return val != val;
}

template <typename T>
HD_INLINE bool isinf(T val) {
    return (val > std::numeric_limits<T>::max() || val < -std::numeric_limits<T>::max());
}

template <typename T>
static HD_INLINE T nonan(T val,T a, T epsilon = 1e-10) {// regularized_denominator
      // Ensures value stays at least epsilon away from 'a' to prevent numerical instabilities
    if (math::abs(val-a) < epsilon) {
        return a+ ((val>a)?epsilon:-epsilon);
    }
    return val;
}

// Stop on a fatal numerical error (NaN momentum or Lorentz factor). "trap;" is PTX, so it is used only in CUDA device
// code; HIP device code and host builds use __builtin_trap() (2026-12-11 review of PR #22: the bare asm broke the CPU build).
HD_INLINE void
rcs_fatal_error() {
#if defined(__CUDA_ARCH__)
  asm("trap;");
#else
  __builtin_trap();
#endif
}

template <typename Conf>
struct resonant_scattering_scheme{
  using value_t = typename Conf::value_t;
  HD_INLINE void check_nan(const char *name, value_t val) {
    //  unsigned int bits = *(unsigned int*)&val;
    unsigned int bits = *(unsigned int *)&val;

    if (isnan(val)) {
      printf("NaN detected in %s: %f (isnan=%d, isinf=%d)\n", name, val,
             (int)isnan(val), (int)isinf(val));
      // asm("trap;");
    }
    if (isinf(val)) {
      printf("Inf detected in %s: %f (isnan=%d, isinf=%d)\n", name, val,
             (int)isnan(val), (int)isinf(val));
      // asm("trap;");
    }
  }

  static HD_INLINE value_t max_a(value_t val, value_t a) {
    // Ensures value does not exceed magnitude 'a'
    if (val > a) return a;
    if (val < -a) return -a;
    return val;
  }

  const grid_t<Conf> &m_grid;
  value_t BQ = 1.0e7;
  value_t star_kT = 1.0e-3;
  value_t res_drag_coef = 4.72e13; // This is the default value from Beloborodov
                                   // 2013, normalized to time unit Rstar/c
                                   // I/e alpha *c/4/lambda_bar*(Rstar/c), alpha = 1/137
  value_t ph_path = 0.0f;
  value_t pair_prob_factor = 1.0f;
  // 2026-11-05 (code_changes/2026-11-05_pair-mfp-scale): photon mean free path to pair conversion, as a fraction of
  // the realistic one. 1 = realistic (Erber rate, unchanged); 0 < s < 1 = rate / s (path x s; the angle threshold
  // eps sin(th) >= 2 is kept); 0 = instant pairs as Mahlmann+2026 Sec. 3: a photon converts where it is emitted if its
  // drift-frame energy is >= 2 m_e c^2, with no angle threshold and no rate.
  value_t pair_mfp_scale = 1.0f;
  // 2026-11-11 (code_changes/2026-11-11_instant-escape): with instant pairs (pair_mfp_scale = 0), the fraction of
  // above-threshold photons that escape instead of converting (deleted and tallied in culled_ph_flux). 0 = all convert
  // (unchanged, no RNG draw); 0.42 converts 58 %, chen-1's post-drive conversion fraction.
  value_t pair_instant_escape = 0.0f;
  // 2026-11-06 (code_changes/2026-11-06_energy-compression): energy compression xi = gamma_sim / gamma_real. The low
  // B_p caps the voltage, so particles and their photons are xi times softer than in a real magnetar; the RCS and pair
  // rules read energies as eps / xi so that resonance and conversion happen where they would for the real energies.
  // 1 = off (old behaviour, identical code path). 2026-11-09: MOMENTUM compression (code_changes/2026-11-09_momentum-
  // compression) — emit_photon converts each particle to real units (p / xi) and uses the real star_kT and res_drag_coef;
  // the 2026-11-06 version instead set star_kT -> star_kT / xi and res_drag_coef -> xi^3, valid only for gamma >> 1. A photon's birth
  // eps sin(theta) (boost invariant, set by b) is kept in ph.path_left. Rest mass is not compressed: photons with
  // 2 xi <= eps < 2 make pairs that cost more than the photon carries (energy not conserved there; accepted by the
  // human 2026-11-06, see wiki debugging/changes/energy-compression).
  value_t energy_compression = 1.0f;
  // 2026-11-09 (code_changes/2026-11-09_compression-switch): the compression can start late. energy_compression above
  // is the value IN USE (1 until the start); the config value is the target m_xi_target. Keys:
  //   energy_compression_start (t_on, default 0 = from the start, as before) and energy_compression_ramp (default 0 =
  //   switch at once; > 0 = xi goes geometrically from 1 to the target over this time). begin_step() (called by
  //   radiative_transfer every step, host side) sets xi(t), star_kT = kT0 / xi, res_drag_coef = drag0 xi^3, and at the
  //   start deletes all photons in flight once (their path_left holds the uncompressed meaning).
  value_t m_xi_target = 1.0f, m_xi_start = 0.0f, m_xi_ramp = 0.0f;
  value_t m_kT0 = 1.0e-3f, m_drag0 = 4.72e13f;
  bool m_xi_photons_cleared = false, m_xi_reached_logged = false;
  // Variables describing the reflected photons
  // value_t reflect_fraction = 0.0f; // Fraction of interacting photons that are reflected vs simply thermal from the star
  // value_t reflect_R = 12.0f; // The emitting point of "reflected" photons 

  int downsample = 8;
  // int num_bins[Conf::dim];
  // value_t lower[Conf::dim];
  // value_t upper[Conf::dim];
  vec_t<int, 2> num_bins; // The two dimensions are energy and theta, in that order
  vec_t<value_t, 2> lower;
  vec_t<value_t, 2> upper;
  vec_t<ndptr_const<value_t, Conf::dim>, 3> m_B, m_E;
  ndptr<value_t, Conf::dim> m_ph_poisson_diag;
  ndptr<value_t, Conf::dim> m_ph_poisson_diag_eq1;
  ndptr<value_t, Conf::dim + 2> m_ph_flux;
  ndptr<value_t, Conf::dim + 2> m_ph_flux_counter;
  extent_t<Conf::dim + 2> m_ext_flux;

  bool m_delete_photons = false;
  // 2026-11-09 (photon-cleanup): count of "Warning Eph > Emax" events; only the first 20 are printed
  // (rcs-pairs-chen-ec025 wrote 2.2 GB of them in 5 minutes). One counter on the device, never freed (8 bytes).
  unsigned long long int *m_warn_count = nullptr;
  // 2026-11-09 (photon-cleanup): photon culls.
  // ph_cull_free_path: the escape cull (above threshold, outgoing) deletes a photon whose free path exceeds this (R*);
  //   default 100 = the old hard-coded value.
  // ph_cull_below_threshold (default false): also cull an outgoing photon BELOW threshold if even its best possible
  //   future gives a free path > ph_cull_free_path. Bound: eps_perp_eff <= eph / xi (sin th <= 1, xi <= 1) and the
  //   field it sees is <= ph_cull_margin (|B| + |E|) (an outgoing straight line moves to weaker field; margin covers
  //   the dipole's angular factor, default 2). Wiki projects/twist-structure/cooling.md (ec025, extended cull).
  // Every culled photon (either cull) is tallied into "culled_ph_flux": energy x direction (angle to the axis) on a
  //   coarse grid (culled_ph_flux_downsample, default 256 -> 4 x 4 cells for 1024^2), weight = photon weight.
  bool m_cull_below_threshold = false;
  value_t m_cull_free_path = 100.0f;
  value_t m_cull_margin = 2.0f;
  int m_cull_downsample = 256;
  vec_t<int, 2> m_cull_bins;
  vec_t<value_t, 2> m_cull_lower, m_cull_upper;
  ndptr<value_t, Conf::dim + 2> m_culled_flux;
  extent_t<Conf::dim + 2> m_ext_culled;
  // Buffer guards (2026-12-11 review): capacities of the photon and particle buffers. A photon or pair that would
  // land past the end is dropped instead of written out of bounds (set_num clamps the count, the write did not).
  size_t ph_capacity = 0;
  size_t ptc_capacity = 0;
  resonant_scattering_scheme(const grid_t<Conf> &grid) : m_grid(grid) {}

  void init() {
    sim_env().params().get_value("B_Q", BQ);
    sim_env().params().get_value("star_kT", star_kT);
    sim_env().params().get_value("res_drag_coef", res_drag_coef);
    sim_env().params().get_value("pair_prob_factor", pair_prob_factor);
    sim_env().params().get_value("pair_mfp_scale", pair_mfp_scale);
    if (pair_mfp_scale < 0.0f) pair_mfp_scale = 0.0f;
    sim_env().params().get_value("pair_instant_escape", pair_instant_escape);
    pair_instant_escape = std::min(std::max(pair_instant_escape, value_t(0)), value_t(1));
    Logger::print_info("resonant_scattering_scheme_gca: pair_mfp_scale = {} (1 = realistic photon mean free path, "
                       "0 = instant pairs at emission for eps_D >= 2), pair_prob_factor = {}, pair_instant_escape = {} "
                       "(instant pairs only: fraction of above-threshold photons that escape)", pair_mfp_scale,
                       pair_prob_factor, pair_instant_escape);
    sim_env().params().get_value("energy_compression", m_xi_target);
    if (!(m_xi_target > 0.0f)) m_xi_target = 1.0f;
    sim_env().params().get_value("energy_compression_start", m_xi_start);
    sim_env().params().get_value("energy_compression_ramp", m_xi_ramp);
    if (m_xi_ramp < 0.0f) m_xi_ramp = 0.0f;
    m_kT0 = star_kT;
    m_drag0 = res_drag_coef;
    if (m_xi_target != 1.0f) {
      // 2026-11-09 (momentum-compression): star_kT and res_drag_coef stay real; emit_photon works in real units
      Logger::print_info("resonant_scattering_scheme_gca: energy_compression xi = {} from t = {} (ramp {}), MOMENTUM "
                         "compression: p_real = p_sim / xi, RCS with the real star_kT {} and res_drag_coef {}",
                         m_xi_target, m_xi_start, m_xi_ramp, m_kT0, m_drag0);
      if (m_xi_start <= 0.0f && m_xi_ramp <= 0.0f) {
        set_xi(m_xi_target);           // from the start, as the 2026-11-06 code (no photons to clear yet)
        m_xi_photons_cleared = true;
        m_xi_reached_logged = true;
      }
    } else {
      Logger::print_info("resonant_scattering_scheme_gca: energy_compression = 1 (off)");
    }

    sim_env().params().get_value("delete_photons", m_delete_photons);
#ifdef GPU_ENABLED
    GpuSafeCall(gpuMalloc(&m_warn_count, sizeof(unsigned long long int)));
    unsigned long long int zero_count = 0;
    GpuSafeCall(gpuMemcpy(m_warn_count, &zero_count, sizeof(unsigned long long int), gpuMemcpyHostToDevice));
#else
    m_warn_count = new unsigned long long int(0);
#endif
    // sim_env().params().get_value("reflect_fraction", reflect_fraction);
    // sim_env().params().get_value("reflect_R", reflect_R);

    nonown_ptr<vector_field<Conf>> B;
    nonown_ptr<vector_field<Conf>> E;
    // This is total B field, i.e. B0 + Bdelta
    sim_env().get_data("B", B);
    sim_env().get_data("E", E);
    {
      nonown_ptr<photon_data_t> phd;
      nonown_ptr<particle_data_t> ptcd;
      sim_env().get_data("photons", phd);
      sim_env().get_data("particles", ptcd);
      ph_capacity = phd->size();
      ptc_capacity = ptcd->size();
    }
#ifdef GPU_ENABLED
    m_B[0] = B->at(0).dev_ndptr_const();
    m_B[1] = B->at(1).dev_ndptr_const();
    m_B[2] = B->at(2).dev_ndptr_const();
    m_E[0] = E->at(0).dev_ndptr_const();
    m_E[1] = E->at(1).dev_ndptr_const();
    m_E[2] = E->at(2).dev_ndptr_const();
#else
    m_B[0] = B->at(0).host_ndptr_const();
    m_B[1] = B->at(1).host_ndptr_const();
    m_B[2] = B->at(2).host_ndptr_const();
    m_E[0] = E->at(0).host_ndptr_const();
    m_E[1] = E->at(1).host_ndptr_const();
    m_E[2] = E->at(2).host_ndptr_const();
#endif

    sim_env().params().get_value("ph_flux_downsample", downsample);
    sim_env().params().get_vec_t("ph_flux_bins", num_bins);
    sim_env().params().get_vec_t("ph_flux_lower", lower);
    sim_env().params().get_vec_t("ph_flux_upper", upper);

    nonown_ptr<phase_space<Conf, 2>> ph_flux; // 2D for theta and energy
    ph_flux = sim_env().register_data<phase_space<Conf, 2>>(
        std::string("resonant_ph_flux"), m_grid, downsample, num_bins.data(),
        lower.data(), upper.data(), false, default_mem_type);
    ph_flux->reset_after_output(true);
    
    nonown_ptr<phase_space<Conf, 2>> ph_flux_counter; // 2D for theta and energy
    ph_flux_counter = sim_env().register_data<phase_space<Conf, 2>>(
        std::string("resonant_ph_flux_counter"), m_grid, downsample,
        num_bins.data(), lower.data(), upper.data(), false, default_mem_type);
    ph_flux_counter->reset_after_output(true);

#ifdef GPU_ENABLED
    m_ph_flux = ph_flux->data.dev_ndptr();
    m_ph_flux_counter = ph_flux_counter->data.dev_ndptr();
#else
    m_ph_flux = ph_flux->data.host_ndptr();
    m_ph_flux_counter = ph_flux_counter->data.host_ndptr();
#endif
    m_ext_flux = ph_flux->data.extent();

    // 2026-11-09 (photon-cleanup): culls and the culled-photon tally
    sim_env().params().get_value("ph_cull_below_threshold", m_cull_below_threshold);
    sim_env().params().get_value("ph_cull_free_path", m_cull_free_path);
    sim_env().params().get_value("ph_cull_margin", m_cull_margin);
    sim_env().params().get_value("culled_ph_flux_downsample", m_cull_downsample);
    m_cull_bins[0] = 128; m_cull_bins[1] = 64;
    m_cull_lower[0] = 1.0e-3; m_cull_lower[1] = 0.0;
    m_cull_upper[0] = 1.0e4; m_cull_upper[1] = M_PI;
    sim_env().params().get_vec_t("culled_ph_flux_bins", m_cull_bins);
    sim_env().params().get_vec_t("culled_ph_flux_lower", m_cull_lower);
    sim_env().params().get_vec_t("culled_ph_flux_upper", m_cull_upper);
    Logger::print_info("resonant_scattering_scheme_gca: escape cull free path > {}; below-threshold cull {} "
                       "(margin {}); culled photons tallied in culled_ph_flux (downsample {})", m_cull_free_path,
                       m_cull_below_threshold ? "ON" : "off", m_cull_margin, m_cull_downsample);
    nonown_ptr<phase_space<Conf, 2>> culled_flux;
    culled_flux = sim_env().register_data<phase_space<Conf, 2>>(
        std::string("culled_ph_flux"), m_grid, m_cull_downsample, m_cull_bins.data(),
        m_cull_lower.data(), m_cull_upper.data(), false, default_mem_type);
    culled_flux->reset_after_output(true);
#ifdef GPU_ENABLED
    m_culled_flux = culled_flux->data.dev_ndptr();
#else
    m_culled_flux = culled_flux->data.host_ndptr();
#endif
    m_ext_culled = culled_flux->data.extent();

    nonown_ptr<scalar_field<Conf>> ph_poisson;
    
    nonown_ptr<scalar_field<Conf>> ph_poisson_eq1;
    ph_poisson = sim_env().register_data<scalar_field<Conf>>(
      std::string("ph_poisson_diag"), m_grid, default_mem_type
    );
    ph_poisson_eq1 = sim_env().register_data<scalar_field<Conf>>(
      std::string("ph_poisson_diag_eq1"), m_grid, default_mem_type
    );
    ph_poisson->reset_after_output(true);
    ph_poisson_eq1->reset_after_output(true);

#ifdef GPU_ENABLED
    m_ph_poisson_diag = ph_poisson->dev_ndptr();
#else
    m_ph_poisson_diag = ph_poisson->host_ndptr();
#endif
#ifdef GPU_ENABLED
    m_ph_poisson_diag_eq1 = ph_poisson_eq1->dev_ndptr();  // 2026-10-30: was ph_poisson (eq1 diagnostic stayed 0)
#else
    m_ph_poisson_diag_eq1 = ph_poisson_eq1->host_ndptr();
#endif
  }

  // 2026-11-09 (compression-switch): put compression xi in use (host side; the scheme is copied into every launch)
  // 2026-11-09 (momentum-compression): only xi changes; star_kT / res_drag_coef stay at their real values, because
  // emit_photon now converts each particle to real units (p / xi) instead of rescaling kT and the drag coefficient.
  void set_xi(value_t xi) {
    energy_compression = xi;
  }

  // 2026-11-09 (compression-switch): called by radiative_transfer::update at the start of every step (host side)
  void begin_step(double time, double dt, uint32_t step) {
    if (m_xi_target == 1.0f) return;
    if (time < m_xi_start) return;                       // before the start: xi = 1 (set in init)
    value_t f = (m_xi_ramp > 0.0f) ? value_t(std::min((time - double(m_xi_start)) / double(m_xi_ramp), 1.0)) : value_t(1);
    if (!m_xi_photons_cleared && time >= double(m_xi_start) + 2.0 * dt) {
      // 2026-11-09 (code_changes/2026-11-09_restart-keep-photons): a restart from a snapshot taken after the switch
      // starts here with the flag false; its photons were made under compression already, so keep them.
      Logger::print_info("resonant_scattering_scheme_gca: restart after the compression switch (t = {} > start {}): "
                         "photons in flight kept", time, m_xi_start);
      m_xi_photons_cleared = true;
    }
    if (!m_xi_photons_cleared) {
      nonown_ptr<photon_data_t> phd;
      sim_env().get_data_optional("photons", phd);
      size_t n_old = (phd != nullptr) ? phd->number() : 0;
      if (phd != nullptr) phd->init();                   // empty every slot, number -> 0
      Logger::print_info("resonant_scattering_scheme_gca: energy compression starts at t = {} (step {}): {} photons "
                         "in flight deleted; xi ramps 1 -> {} over {}", time, step, n_old, m_xi_target, m_xi_ramp);
      m_xi_photons_cleared = true;
    }
    value_t xi = std::exp(f * std::log(m_xi_target));    // geometric ramp 1 -> target
    if (xi != energy_compression) set_xi(xi);
    if (f >= 1.0f && !m_xi_reached_logged) {
      Logger::print_info("resonant_scattering_scheme_gca: energy compression reached xi = {} at t = {} (momentum "
                         "compression; real star_kT {}, res_drag_coef {})", energy_compression, time, star_kT,
                         res_drag_coef);
      m_xi_reached_logged = true;
    }
  }

  value_t absorption_rate(value_t b, value_t eph, value_t sinth) {
    return 0.0f;
  }

  HOST_DEVICE size_t emit_photon(const Grid<Conf::dim, value_t> &grid,
                                 const extent_t<Conf::dim> &ext, ptc_ptrs &ptc,
                                 size_t tid, ph_ptrs &ph, size_t ph_num,
                                 unsigned long long int *ph_pos,
                                 rand_state &state, value_t dt) {
    auto flag = ptc.flag[tid];
    if (check_flag(flag, PtcFlag::ignore_radiation)) {
      return 0;
    }

    // get particle information
    auto cell = ptc.cell[tid];
    auto idx = Conf::idx(cell, ext);
    auto pos = get_pos(idx, ext);
    
    // 2026-10-30 (rics-drift-frame): the scattering is done in the drift frame D, the frame moving with v_E in which
    // the particle moves along B only. With the GCA's stored lab Gamma = k Gamma' (k = 1/sqrt(1 - v_E^2)) the old code
    // used the lab Gamma as the beam Lorentz factor. In D: Gamma' = sqrt(1 + u^2 + 2 mu k B), beta = |u|/Gamma', the
    // field is B_D (from the invariants B^2 - E^2 and E.B), and the star's radial photon has energy k (1 - v_E,r) eps and
    // cosine b_r / (k (1 - v_E,r)) with B (aberration; b is perpendicular to v_E). Emitted photons are boosted back to
    // the lab. With v_E = 0 everything reduces to the previous code.
    // Note with the GCA scheme p[0] is the magnitude of p_parallel to B and p[1] is the conserved magnetic moment mu (related to p_perp)
    value_t p_para = ptc.p1[tid];
    value_t moment_mu = ptc.p2[tid];
    vec_t<value_t, 3> rel_x(ptc.x1[tid], ptc.x2[tid], ptc.x3[tid]);
    // x_global gives the global coordinate of the particle
    auto x_global = grid.coord_global(pos, rel_x);
    value_t r = grid_sph_t<Conf>::radius(x_global[0]);
    value_t th = grid_sph_t<Conf>::theta(x_global[1]);

    // Get local B field
    vec_t<value_t, 3> B, E;
    auto interp = interp_t<1, Conf::dim>{};
    B[0] = interp(rel_x, m_B[0], idx, ext, stagger_t(0b001));
    B[1] = interp(rel_x, m_B[1], idx, ext, stagger_t(0b010));
    B[2] = interp(rel_x, m_B[2], idx, ext, stagger_t(0b100));
    E[0] = interp(rel_x, m_E[0], idx, ext, stagger_t(0b110));
    E[1] = interp(rel_x, m_E[1], idx, ext, stagger_t(0b101));
    E[2] = interp(rel_x, m_E[2], idx, ext, stagger_t(0b011));

    auto vE = coord_policy_spherical_gca<Conf>::f_v_E(E, B); // 3D vector like E, B
    value_t B_mag = math::sqrt(B.dot(B));
    if (B_mag <= 0.0f) return 0;
    value_t vE2 = vE.dot(vE);
    value_t vE_mag = math::sqrt(vE2);
    value_t k = 1.0f / math::sqrt(max(1.0f - vE2, TINY));  // as in f_Gamma
    // 2026-11-09 (code_changes/2026-11-09_momentum-compression): MOMENTUM compression. The real particle has momentum
    // p_sim / xi (parallel p / xi, perpendicular too: magnetic moment mu / xi^2); its Lorentz factor follows from
    // gamma^2 = 1 + p^2, so a particle at rest stays at rest (the 2026-11-06 gamma_real = gamma_sim / xi read a particle at
    // rest as gamma = 1/xi; slow pairs then resonated and fed a runaway in rcs-pairs-chen-ec025-late). Everything below
    // (resonance, rate, photon, kick, drag) is in REAL units with the real star_kT and res_drag_coef; momentum changes and
    // photon energies are converted back with x xi. xi = 1: identical to the previous code.
    value_t xi_c = energy_compression;
    value_t p_para_R = p_para / xi_c;
    // Drift-frame Lorentz factor and velocity along B (real particle)
    value_t gamma_para = math::sqrt(1.0f + p_para_R * p_para_R + 2.0f * moment_mu * k * B_mag / (xi_c * xi_c));
    value_t gamma = k * gamma_para;  // real lab Gamma (= ptc.E when xi = 1)
    value_t beta_para = math::abs(p_para_R) / gamma_para; // This is strictly positive
    // Field strength in D, where E is parallel to B
    value_t B2mE2 = B.dot(B) - E.dot(E);
    value_t EdB = E.dot(B);
    value_t B_D = math::sqrt(max(0.5f * (B2mE2 + math::sqrt(B2mE2 * B2mE2 + 4.0f * EdB * EdB)), value_t(0)));
    value_t b = B_D / BQ;
    value_t bhat_r = B[0] / B_mag;

    // Axis of the motion: +-B along the sign of p_para; outward along B for a particle at rest
    value_t s = (p_para != 0.0f) ? sgn<value_t>(p_para) : ((B[0] < 0.0f) ? -1.0f : 1.0f);
    value_t n1 = s * B[0] / B_mag;
    value_t n2 = s * B[1] / B_mag;
    value_t n3 = s * B[2] / B_mag;
    value_t np = math::sqrt(n1 * n1 + n2 * n2);
    if (np < TINY) np = TINY;

    // Star photon (radial) in D: Doppler factor and cosine with the motion
    value_t dop_E = k * (1.0f - vE[0]);
    value_t mu = max_a(n1 / dop_E, 1.0f);

    // Compute resonant cooling and emit photon if necessary
    // Resonant lab photon energy eps = b / (Gamma (1 - v.r)), with v = v_E + (u/Gamma) b; in D the same condition reads
    // eps dop_E Gamma' (1 - beta mu) = b
    value_t y = b / (star_kT * (gamma * (1.0f - vE[0]) - p_para_R * bhat_r));

    if (y > 30.0f || y <= 0.0f)
      return 0; // Way out of resonance, do not do anything
    // This is based on Beloborodov 2013, Eq. B4. The resonant drag coefficient
    // is the main rescaling parameter, res_drag_coef = alpha * c / 4 / lambda_bar
    value_t exp_term_y = math::exp(y)-1.0f;
    value_t coef = res_drag_coef * square(star_kT) * y * y /
        (r * r * exp_term_y);
    // Scatterings per lab time: c sigma n(eps_res) / Gamma with the lab Gamma (checked in D: dt_D = dt / k)
    value_t Nph = math::abs(coef) * dt / gamma;

    // Now we need to compute the outgoing photon energy. This has heavy dependence
    // on Angles, so I am very careful with naming things in appropriate frames (rest frame ', drift frame D, lab)
    // We start with generating a random nu' = cos phi' from -1 to 1
    float nu_prime = (2.0f * rng_uniform<float>(state) - 1.0f) * 0.999f; // setting for 0.9999 to avoid numerical issues
    value_t nu = (nu_prime + beta_para) / (1.0f + beta_para * nu_prime); // lorenz boost to D

    //We compute energy of photon in the rest frame when it depends on 1st Landau level, incoming mu' and outgoing u'
    value_t mu_prime = (mu-beta_para)/(1.0 - beta_para * mu); // lorenz transform of mu to rest frame
    if (math::abs(mu_prime) > 0.999f) { // Avoid numerical issues with 0/0
      mu_prime = sgn(mu_prime)*0.999f;
    }

    //Kun's derivation from Energy conservation and ONLY parallel momentum conservation, I believe it assumes p_perp is 0
    value_t Eph_incoming = 1 / (1-mu_prime * mu_prime) * (math::sqrt(1 + 2*b *(1-mu_prime * mu_prime)) -1); // incoming photon energy in rest frame for resonant scattering
    value_t sin_phi_primesqr = 1.0f - nu_prime * nu_prime;
    value_t Eph_prime = 1/ sin_phi_primesqr * ( 1 +Eph_incoming * (1 - mu_prime * nu_prime) - math::sqrt(1 + 2 * Eph_incoming * nu_prime * (nu_prime - mu_prime) + Eph_incoming * Eph_incoming * (nu_prime - mu_prime) * (nu_prime - mu_prime))); // outgoing photon energy in rest frame
    // From testing previous line it seems like there is a b/gamma dependence to the vlaue of nu' that maximizes. Roughly if b/gamma > 1 then nu' = -1 if b/gamma < 1 then nu' = 1. This breaks down at low gamma < 10
    // 2026-11-09 (momentum-compression): gamma_para is already the real particle's
    value_t nu_max_prime = (b / gamma_para > 1.0f)?-0.999f:0.999f;

    value_t Emax_prime = 1/ (1-nu_max_prime * nu_max_prime) * ( 1 +Eph_incoming * (1 - mu_prime * nu_max_prime) - math::sqrt(1 + 2 * Eph_incoming * nu_max_prime * (nu_max_prime - mu_prime) + Eph_incoming * Eph_incoming * (nu_max_prime - mu_prime) * (nu_max_prime - mu_prime))); // outgoing photon energy in rest frame
    // This blows up when mu' -> -1 and nu' -> 1 which is the condition near equator at rmax ~1.1 where I get issues, the true limit via l'hopitals is 0

    value_t Eph_D = gamma_para * (1.0f + beta_para * nu_prime) * Eph_prime; // Lorenz boost to D
    value_t Emax_D = gamma_para * (1.0f + beta_para * nu_max_prime) * Emax_prime; // Lorenz boost to D
    if ((Eph_D - Emax_D)/Emax_D > 1e-3 && gamma_para > 5.0f) {
      // 2026-11-09 (photon-cleanup): print only the first 20 of these, then one "suppressed" line
      unsigned long long int n_warn = atomic_add(m_warn_count, 1ull);
      if (n_warn < 20ull) {
        printf("Warning Eph > Emax, Eph = %e, Emax = %e, gamma = %e, b = %e, mu = %e, nu' = %e, nu_max' = %e, Eph_inc = %e, r = %e, th = %e\n", Eph_D, Emax_D, gamma_para, b, mu_prime, nu_prime, nu_max_prime,Eph_incoming,r,th);
      } else if (n_warn == 20ull) {
        printf("Warning Eph > Emax: printed 20 times, further warnings suppressed\n");
      }
    }

    // Photon direction in D
    float phi_p = 2.0f * M_PI * rng_uniform<float>(state);
    float cphi = math::cos(phi_p);
    float sphi = math::sin(phi_p);
    value_t sth = sqrt(1.0f - nu * nu);
  // {n2/np, -n1/np, 0} and {n3*n1/np, -n3*n2/np, np}
  // We use phi to access a specific direction in this plane
    value_t n_ph1 = n1 * nu + sth * (n2 * cphi + n1 * n3 * sphi) / np;
    value_t n_ph2 = n2 * nu + sth * (-n1 * cphi + n2 * n3 * sphi) / np;
    value_t n_ph3 = n3 * nu + sth * (-np * sphi);

    // Boost the photon from D back to the lab (D moves with v_E): energy factor k (1 + v_E.n_D), aberration
    value_t Eph = Eph_D;
    value_t Emax = Emax_D;
    if (vE_mag > TINY) {
      value_t e1 = vE[0] / vE_mag, e2 = vE[1] / vE_mag, e3 = vE[2] / vE_mag;
      value_t nv = n_ph1 * e1 + n_ph2 * e2 + n_ph3 * e3;
      value_t eL = k * (1.0f + vE_mag * nv);
      value_t a = (k - 1.0f) * nv + k * vE_mag;
      n_ph1 = (n_ph1 + a * e1) / eL;
      n_ph2 = (n_ph2 + a * e2) / eL;
      n_ph3 = (n_ph3 + a * e3) / eL;
      value_t nn = math::sqrt(n_ph1 * n_ph1 + n_ph2 * n_ph2 + n_ph3 * n_ph3);
      n_ph1 /= nn; n_ph2 /= nn; n_ph3 /= nn;
      Eph = eL * Eph_D;
      Emax = k * (1.0f + vE_mag) * Emax_D;  // upper bound over the azimuth
    }

    bool produce_photon = false;
    bool deposit_photon = false;
    // Need to take Nph < 1 and > 1 differently, since the photon production
    // may take a significant amount of energy from the emitting particle
    // 2026-11-09 (momentum-compression): Eph, Emax, Eph_D, Eph_inc are REAL energies here; the stored photon gets xi Eph
    if (Emax > 2.0f) {//>2m_ec^2 // max Photon energy larger than 1MeV, treat as discrete photon
      // Momentum along the motion axis, the same in D and the lab (the axis is perpendicular to v_E):
      // incoming photon in D (rest-frame resonant energy boosted with mu') minus the outgoing photon
      // (2026-10-30: the old incoming energy used (E1 - 1) instead of Eph_incoming)
      value_t Eph_inc = Eph_incoming * gamma_para * (1.0f + beta_para * mu_prime);
      value_t del_p_para = Eph_inc * mu - Eph_D * nu; // considering incoming

      if (!std::isfinite(del_p_para)) {
        printf("del_p_para is nan, Eph is %e, nu is %e, mu is %e, Eph_inc is %e\n", Eph_D, nu, mu, Eph_inc);
        printf("gamma is %e, gamma_para is %e, beta_para is %e, b is %e, p_para is %e, r is %e, th is %e\n", gamma, gamma_para, beta_para, b, p_para, r, th);
        rcs_fatal_error();
      }

        // Always produce a photon (we are assuming Nph is very close to 1)
        // Technically real number of photons is drawn from a poisson
        // But this code doesn't know how to deal with multiple photon creations
        int N_pois = rng_poisson<float>(state, Nph);
        if (N_pois >= 1) {
          p_para += s * xi_c * del_p_para; // change p_para appropriately (along the motion axis); real kick x xi
          ptc.p1[tid] = p_para; // Remember to not get confused by ptc.p1=p_para
          value_t new_E = coord_policy_spherical_gca<Conf>::f_Gamma(p_para, moment_mu, B_mag, vE);
          if (!std::isfinite(new_E)) {
            printf("new_E is nan, p_para is %e, moment_mu is %e, B_mag is %e\n", p_para, moment_mu, B_mag);
            printf("gamma is %e, gamma_para is %e, beta_para is %e, b is %e, r is %e, th is %e\n", gamma, gamma_para, beta_para, b, r, th);
            rcs_fatal_error();
          }
          ptc.E[tid] = new_E;
          if (Eph > 2.0f) {
            if (m_delete_photons) {
              produce_photon = false;
            }
            else {
              produce_photon = true;}
          } else {
            deposit_photon = true;
          }
          if (N_pois > 1) {
            atomic_add(&m_ph_poisson_diag[idx], 1);
          }
          else {
            atomic_add(&m_ph_poisson_diag_eq1[idx], 1);
          }
        }
    } else {
      // Just do drag and deposit the photon into an angle bin

      // Mean drag along +B (signed, lab time): rate coef / Gamma times the momentum per scattering, incoming
      // eps_res b_r minus outgoing b u (rest-frame emission symmetric). Equals Beloborodov 2013 Eq. B6
      // (coef kT y gamma (mu - beta) along the motion) when v_E = 0, and needs no special case for u = 0.
      // 2026-11-09 (momentum-compression): real force on the real particle, sim momentum change x xi. (The 2026-11-06
      // version used star_kT / xi here, so the absorbed star-photon term was 1/xi^2 too large in sim units.)
      value_t drag_force = coef / gamma * (star_kT * y * bhat_r - b * p_para_R);
      p_para += xi_c * drag_force * dt ; // change p_para appropriately

      ptc.p1[tid] = p_para;
      value_t new_E = coord_policy_spherical_gca<Conf>::f_Gamma(p_para, moment_mu, B_mag, vE);
          if (!std::isfinite(new_E)) {
            printf("new_E is nan, p_para is %e, moment_mu is %e, B_mag is %e\n", p_para, moment_mu, B_mag);
            printf("gamma is %e, gamma_para is %e, beta_para is %e, b is %e, r is %e, th is %e\n", gamma, gamma_para, beta_para, b, r, th);
            rcs_fatal_error();
          }
      ptc.E[tid] = new_E;
      deposit_photon = true;
    }

    if (produce_photon) {
      // return 0;
      // Actually produce the photons
      size_t offset = ph_num + atomic_add(ph_pos, 1);
      if (offset >= ph_capacity) return 0;  // photon buffer full: this photon is lost (the parent has recoiled)
      ph.x1[offset] = ptc.x1[tid];
      ph.x2[offset] = ptc.x2[tid];
      ph.x3[offset] = ptc.x3[tid];
      // 2026-11-09 (momentum-compression): stored (sim) photon energy = xi x real energy
      ph.p1[offset] = xi_c * Eph * n_ph1;
      ph.p2[offset] = xi_c * Eph * n_ph2;
      ph.p3[offset] = xi_c * Eph * n_ph3;
      ph.E[offset] = xi_c * Eph;
      ph.weight[offset] = ptc.weight[tid];
      // 2026-11-06 (energy-compression): with xi != 1, path_left holds the birth eps sin(theta) = E' sin(phi') (rest
      // frame, invariant along B). The pusher subtracts dt every step and produce_pair adds it back every step (it also
      // runs this step, after emission), hence the - dt here.
      ph.path_left[offset] = (energy_compression != 1.0f)
                                 ? Eph_prime * math::sqrt(max(sin_phi_primesqr, value_t(0))) - dt
                                 : ph_path;
      ph.cell[offset] = ptc.cell[tid];
      // TODO: Set polarization
      return offset;
    } else if (deposit_photon) {
      // This array is ph_flux, which is a 2D array of theta and energy
      // Start off with a simple c=inf case, i.e it gets deposited into the
      // edge of the simulation box immeditely
      value_t cos_ph = n_ph1 * math::cos(th) - n_ph2 * math::sin(th);
      value_t th_ph = math::acos(cos_ph);
      //value_t th_ph = math::acos(n_ph1 * math::sin(th) + n_ph2 * math::cos(th));
      // Figure out the spatial index in the ph_flux ve
      index_t<Conf::dim + 2> pos_flux;

      for (int i = 2; i < Conf::dim + 2; i++) {
        // pos_flux[i] = pos[i - 2] / downsample;// didn't include guard cells
        pos_flux[i] = (pos[i - 2] - grid.guard[i - 2]) / downsample;
      }

      // Figure out the theta, Eph index in the ph_flux array
      // 2026-11-09 (momentum-compression): binned by the sim energy xi Eph, as before
      int n_Eph = std::floor((math::log(xi_c * Eph) - math::log(lower[0])) /
                             (math::log(upper[0]) - math::log(lower[0])) * num_bins[0]);
      pos_flux[0] = clamp(n_Eph, 0, num_bins[0] - 1);
      pos_flux[1] = clamp(std::floor(th_ph / M_PI * num_bins[1]), 0, num_bins[1] - 1);
      // pos_flux[1] = clamp(std::floor((cos_ph + 1.0) * 0.5 * num_bins[1]), 0, num_bins[1] - 1);
      idx_col_major_t<Conf::dim + 2> idx_flux(pos_flux, m_ext_flux);
      if (p_para < 0.0f && th < M_PI/2.0f || p_para > 0.0f && th > M_PI/2.0f) {
      // if (p_para < 0.0f) {
        // If the photon is going in the -B direction we place it in the counter streaming ph_flux_counter array
        atomic_add(&m_ph_flux_counter[idx_flux], Nph * ptc.weight[tid]);
        return 0;
      }
      else {
      atomic_add(&m_ph_flux[idx_flux], Nph * ptc.weight[tid]);
      return 0;
      }
    }
    return 0;
  }

  // 2026-11-09 (photon-cleanup): add a culled photon to culled_ph_flux: bins = log energy (sim units) x angle of its
  // direction to the axis (as resonant_ph_flux), at its cell on the coarse grid; weight = photon weight.
  template <typename PosT, typename XT>
  HOST_DEVICE void tally_culled(const Grid<Conf::dim, value_t> &grid, const PosT &pos, const XT &x_global,
                                const vec_t<value_t, 3> &p, value_t eph, value_t w) {
    value_t th = grid_sph_t<Conf>::theta(x_global[1]);
    value_t cos_ph = (p[0] * math::cos(th) - p[1] * math::sin(th)) / eph;
    cos_ph = clamp(cos_ph, value_t(-1), value_t(1));
    value_t th_ph = math::acos(cos_ph);
    index_t<Conf::dim + 2> pos_flux;
    for (int i = 2; i < Conf::dim + 2; i++) {
      int ps = (int(pos[i - 2]) - int(grid.guard[i - 2])) / m_cull_downsample;
      pos_flux[i] = clamp(ps, 0, int(m_ext_culled[i]) - 1);
    }
    int n_E = std::floor((math::log(eph) - math::log(m_cull_lower[0])) /
                         (math::log(m_cull_upper[0]) - math::log(m_cull_lower[0])) * m_cull_bins[0]);
    pos_flux[0] = clamp(n_E, 0, m_cull_bins[0] - 1);
    int n_th = std::floor((th_ph - m_cull_lower[1]) / (m_cull_upper[1] - m_cull_lower[1]) * m_cull_bins[1]);
    pos_flux[1] = clamp(n_th, 0, m_cull_bins[1] - 1);
    idx_col_major_t<Conf::dim + 2> idx_flux(pos_flux, m_ext_culled);
    atomic_add(&m_culled_flux[idx_flux], w);
  }

  HOST_DEVICE size_t produce_pair(const Grid<Conf::dim, value_t> &grid,
                                  const extent_t<Conf::dim> &ext, ph_ptrs &ph,
                                  size_t tid, ptc_ptrs &ptc, size_t ptc_num,
                                  unsigned long long int *ptc_pos,
                                  rand_state &state, value_t dt) {
    // 2026-11-06 (energy-compression): undo the pusher's path_left -= dt, so path_left keeps the birth eps sin(theta)
    // (see emit_photon). Done first, before any early return.
    ph.path_left[tid] += dt;
    // Get the magnetic field vector at the particle location
    auto cell = ph.cell[tid];
    auto idx = Conf::idx(cell, ext);
    auto x = vec_t<value_t, 3>(ph.x1[tid], ph.x2[tid], ph.x3[tid]);
    auto p = vec_t<value_t, 3>(ph.p1[tid], ph.p2[tid], ph.p3[tid]);
    auto pos = get_pos(idx, ext);

    // x_global gives the cartesian coordinate of the photon.
    auto x_global = grid.coord_global(pos, x);

    vec_t<value_t, 3> B, E;
    auto interp = interp_t<1, Conf::dim>{};
    B[0] = interp(x, m_B[0], idx, ext, stagger_t(0b001));
    B[1] = interp(x, m_B[1], idx, ext, stagger_t(0b010));
    B[2] = interp(x, m_B[2], idx, ext, stagger_t(0b100));
    // 2026-10-30: E staggers as in emit_photon (were B's staggers)
    E[0] = interp(x, m_E[0], idx, ext, stagger_t(0b110));
    E[1] = interp(x, m_E[1], idx, ext, stagger_t(0b101));
    E[2] = interp(x, m_E[2], idx, ext, stagger_t(0b011));
    
    auto vE = coord_policy_spherical_gca<Conf>::f_v_E(E, B); // 3D vector like E, B

    // Compute the angle between photon and B field and compute the quantum
    // parameter chi value_t chi = quantum_chi(p, B, m_BQ);
    value_t B_mag = math::sqrt(B.dot(B));
    if (B_mag <= 0.0) 
      return 0;
    value_t eph = ph.E[tid];
    if (eph <= 0.0f)
      return 0;
    auto pdotB = p.dot(B);
    // 2026-10-30 (rics-drift-frame): the field the photon sees, from the invariant
    // F_eff^2 = (E + n x B)^2 - (n.E)^2 (= B^2 sin^2 th when E = 0), and the threshold in the drift frame D
    // (E parallel to B there): eps_D sin th_D = eph F_eff / sqrt(E_D^2 + B_D^2) >= 2
    auto n_ph = p / eph;
    auto Ent = E + cross(n_ph, B);
    value_t nE = n_ph.dot(E);
    value_t F_eff = math::sqrt(max(Ent.dot(Ent) - nE * nE, value_t(0)));
    value_t B2mE2 = B.dot(B) - E.dot(E);
    value_t EdB = E.dot(B);
    value_t EB_D = math::sqrt(math::sqrt(B2mE2 * B2mE2 + 4.0f * EdB * EdB));
    // 2026-11-05 (pair-mfp-scale): photon energy in the drift frame D, also used for the pair momenta below
    value_t kD = 1.0f / math::sqrt(max(1.0f - vE.dot(vE), TINY));
    value_t eps_D = kD * eph * (1.0f - vE.dot(n_ph));
    bool convert = false;
    if (pair_mfp_scale <= 0.0f) {
      // instant pairs: no angle threshold, no rate (Mahlmann+2026 Sec. 3); sub-threshold photons stay photons
      if (eps_D < 2.0f * energy_compression)   // 2026-11-06: real energy eps_D / xi >= 2
        return 0;
      // 2026-11-11 (instant-escape): a fraction pair_instant_escape of the above-threshold photons escapes. The photon
      // must be deleted, else it is tested again next step and converts anyway.
      if (pair_instant_escape > 0.0f) {
        value_t u_esc = rng_uniform<value_t>(state);
        if (u_esc < pair_instant_escape) {
          tally_culled(grid, pos, x_global, p, eph, ph.weight[tid]);
          ph.cell[tid] = empty_cell;
          return 0;
        }
      }
      convert = true;
    } else {
    if (F_eff <= 0.0f || EB_D <= 0.0f)
      return 0;

    // There are two requirements for pair production: 1. The photon energy
    // needs to exceed the threshold E_thr = 2me c^2 / sin th; 2. The absorption
    // rate is 4.3e7 (B sin th / B_Q) exp(-4/(3 chi)) per cm (Erber 1966; 2026-10-30: sin th added to the prefactor).
    // TODO: This threshold energy depends on polarization!
    // 2026-11-06 (energy-compression): eps_perp = eph F_eff / EB_D is eps sin(theta) in D. A real photon has energy
    // eph / xi and the same birth eps_perp0, so its eps_perp is eps_perp0 + (eps_perp - eps_perp0) / xi; the threshold,
    // chi and the rate use that real photon (eph_use F_use = eps_perp_eff EB_D). xi = 1: the old expressions exactly.
    // 2026-11-30 (code_changes/2026-11-30_f6-pair-threshold, Claude Deep Research F6): since 2026-11-09 (momentum
    // compression) the stored photon is xi x real IN FULL (p and E, emission code above), so its eps_perp is also
    // xi x real and the real eps_perp is simply eps_perp / xi. The old line (kept below) mixed in the birth value e0
    // from path_left and returned eps_perp_real - e0 (1/xi - 1): the threshold was raised by e0 (1/xi - 1)
    // (+1.5 m_e c^2 at xi 0.25, +4.5 at xi 0.1). xi = 1: unchanged. Revert: code_changes/2026-11-30_f6-pair-threshold/revert.sh
    //   old: eps_perp_eff = eps_perp0 + (eps_perp_eff - eps_perp0) / energy_compression;  F_use = eps_perp_eff * EB_D / eph_use;
    value_t eps_perp_eff = eph * F_eff / EB_D;
    value_t eph_use = eph, F_use = F_eff;
    if (energy_compression != 1.0f) {
      eps_perp_eff = eps_perp_eff / energy_compression;   // real eps_perp (F_eff is uncompressed)
      eph_use = eph / energy_compression;                 // real photon energy
      F_use = F_eff;                                      // = eps_perp_eff * EB_D / eph_use exactly
    }
    if (eps_perp_eff < 2.0f) {
      // 2026-11-09 (photon-cleanup): below-threshold cull. Best case for this outgoing photon: all its real energy
      // across the field (eps_perp_eff <= eph / xi) in a field up to F_max; if even that free path is > the cut,
      // it can never convert here: tally and delete. (dt > cut * prob_max is free path > cut without dividing.)
      if (m_cull_below_threshold && p[0] > energy_compression) {
        value_t F_max = m_cull_margin * (B_mag + math::sqrt(E.dot(E)));
        value_t chi_max = pair_prob_factor * 0.5f * (eph / energy_compression) * F_max / BQ;
        value_t prob_max = 4.3e7 * 1e6 * (F_max / BQ) * math::exp(-4.0 / 3.0 / chi_max) * dt / pair_mfp_scale;
        if (dt > m_cull_free_path * prob_max) {
          tally_culled(grid, pos, x_global, p, eph, ph.weight[tid]);
          ph.cell[tid] = empty_cell;
        }
      }
      return 0;
    }
    // pair_prob_factor basically scales the energy for the prob calculation
    value_t chi = pair_prob_factor * 0.5f * eph_use * F_use / BQ;
    // TODO: Is there any rescaling that we need to do? Also check units. The
    // actual prefactor doesn't seem to matter much, since the exponential dependence
    // on chi is so strong.
    // 2026-11-05 (pair-mfp-scale): rate / pair_mfp_scale, i.e. mean free path x pair_mfp_scale
    value_t prob =  4.3e7 * 1e6 * (F_use / BQ) * math::exp(-4.0 / 3.0 / chi) * dt / pair_mfp_scale;
    value_t free_path = dt / prob;
    // value_t prob = 1.0;
    // 2026-11-09 (photon-cleanup): cut from ph_cull_free_path (default 100, as before); culled photons tallied
    if (p[0] > energy_compression && free_path > m_cull_free_path) {   // 2026-11-06: real p_r = p[0] / xi > 1
      // basically zero chance of pair producing in our region so delete photon
      tally_culled(grid, pos, x_global, p, eph, ph.weight[tid]);
      ph.cell[tid] = empty_cell;
      // printf("eph is %f, sinth is %f, b is %f, chi is %f, prob is %f, path
      // is %f\n", eph, sinth, b, chi, prob, free_path);
      return 0;
    }
    value_t u = rng_uniform<value_t>(state);
    convert = (u < prob);
    }  // end of the pair_mfp_scale > 0 branch
    if (convert) {
      // Actually produce the electron-positron pair
      size_t offset = ptc_num + atomic_add(ptc_pos, 2);
      if (offset + 2 > ptc_capacity) {
        ph.cell[tid] = empty_cell;  // particle buffer full: the photon is dropped without a pair
        return 0;
      }
      size_t offset_e = offset;
      size_t offset_p = offset + 1;

      // Momentum along B per particle with the photon energy in the drift frame D, eps_D = k eph (1 - v_E.n);
      // the momentum along B is the same in D and the lab
      // (kD, eps_D computed above since 2026-11-05)
      // 2026-11-06 (energy-compression): the real photon has eps_D / xi; the pair momenta are compressed back by xi
      // (xi = 1: unchanged). Rest mass is not compressed, so for eps_D < 2 the pair costs more than the photon carries.
      value_t p_ptc =
          math::sqrt(max(0.25f - square(energy_compression) / square(eps_D), value_t(0))) * math::abs(pdotB) / B_mag;
      // printf("sinth is %f, path is %f, eph is %f, prob is %f, chi is %f,
      // p_ptc is %f\n", sinth, ph.path_left[tid], eph, prob,
      //        0.5f * eph * B_mag/m_BQ * sinth * m_zeta, p_ptc);

      // Immediately cool to zero magnetic moment and reduce Lorentz factor as
      // needed
      // value_t gamma = 0.5f * eph;
      // value_t gamma = math::sqrt(1.0f + p_ptc * p_ptc);
      // if (sinth > TINY && gamma > 1.0f / sinth) {
      //   gamma = 1.0f / sinth;
      //   if (gamma < 1.01f) gamma = 1.01;
      //   p_ptc = math::sqrt(gamma * gamma - 1.0f);
      // }

      ptc.x1[offset_e] = ptc.x1[offset_p] = x[0];
      ptc.x2[offset_e] = ptc.x2[offset_p] = x[1];
      ptc.x3[offset_e] = ptc.x3[offset_p] = x[2];

      // Particle momentum is along B, direction is inherited from initial
      // photon direction
      value_t sign = sgn(pdotB);
      // ptc.p1[offset_e] = ptc.p1[offset_p] = p_ptc * sign * B[0] / B_mag;
      // ptc.p2[offset_e] = ptc.p2[offset_p] = p_ptc * sign * B[1] / B_mag;
      // ptc.p3[offset_e] = ptc.p3[offset_p] = p_ptc * sign * B[2] / B_mag;
      ptc.p1[offset_e] = ptc.p1[offset_p] = p_ptc * sign;
      ptc.p2[offset_e] = ptc.p2[offset_p] = 0.0f;
      ptc.p3[offset_e] = ptc.p3[offset_p] = 0.0f;
      ptc.E[offset_e] = ptc.E[offset_p] = coord_policy_spherical_gca<Conf>::f_Gamma(p_ptc, 0, B_mag, vE);
      ptc.aux1[offset_e] = ptc.aux1[offset_p] = 0.0f;

      ptc.weight[offset_e] = ptc.weight[offset_p] = ph.weight[tid];
      ptc.cell[offset_e] = ptc.cell[offset_p] = cell;
      ptc.flag[offset_e] =
          set_ptc_type_flag(flag_or(PtcFlag::secondary), PtcType::electron);
      ptc.flag[offset_p] =
          set_ptc_type_flag(flag_or(PtcFlag::secondary), PtcType::positron);

      return offset;
    }

    return 0;
  }
};

}  // namespace Apertutr
