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
#include "utils/nonown_ptr.hpp"
#include "utils/util_functions.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace Aperture {

template <typename Conf, template <class> class ExecPolicy>
class boundary_condition : public system_t {
 public:
  typedef typename Conf::value_t value_t;

  static std::string name() { return "boundary_condition"; }

  boundary_condition(const grid_sph_t<Conf>& grid,
                     const domain_comm<Conf, ExecPolicy>* comm = nullptr)
      : m_grid(grid), m_comm(comm) {
    if (comm != nullptr) {
      m_track_rank = comm->rank();
      m_track_rank <<= 32;
    }
  }
  ~boundary_condition() = default;

  void init() override {
    sim_env().get_data("Edelta", E);
    sim_env().get_data("Bdelta", B);
    sim_env().get_data("E0", E0);
    sim_env().get_data("B0", B0);
    sim_env().get_data("particles", ptc);
    sim_env().get_data("rng_states", rng_states);
    sim_env().get_data("J", J);  // Current field for current-enforcing injection
    sim_env().get_data("Rho_e", Rho_e);  // signed species charge densities (vert-centered),
    sim_env().get_data("Rho_p", Rho_p);  // used by the multiplicity gate below

    // Ion injection (2026-10-23, wiki debugging/changes/inj-ions; revert:
    // code_changes/2026-10-23_inj-ions/revert.sh). inj_ions = true makes the positive particle of
    // each injected pair an ion (PtcType::ion, mass ion_mass x m_e, charge +q_e; ptc_updater) instead
    // of a positron. Its momentum is drawn exactly as the positron's was (u_par from the same
    // thermal parameter inj_kT, in units of its own m c), i.e. the same velocity distribution as
    // the electrons. Needs num_species >= 3 so that Rho_i exists; the multiplicity gate then counts
    // |Rho_i| too. Default false = electron-positron injection as before.
    int num_species = 2;
    sim_env().params().get_value("num_species", num_species);
    sim_env().params().get_value("inj_ions", m_inj_ions);
    if (m_inj_ions && num_species < 3) {
      Logger::print_err("inj_ions = true needs num_species >= 3 (electrons, positrons, ions)");
      throw std::runtime_error("inj_ions needs num_species >= 3");
    }
    if (num_species >= 3) sim_env().get_data("Rho_i", Rho_i);
    Logger::print_info("inj_ions = {} (positive injected species: {}), num_species = {}",
                       m_inj_ions, m_inj_ions ? "ion" : "positron", num_species);

    sim_env().params().get_value("atm_time", m_atm_time);
    
    // ramp_time (the key of the previous boundary_condition.hpp) still sets both ramps; ramp_up_time and
    // ramp_down_time, when given, override it (2026-12-11 review of PR #22).
    value_t ramp_time = -1.0;
    sim_env().params().get_value("ramp_time", ramp_time);
    if (ramp_time > 0.0) ramp_up_time = ramp_down_time = ramp_time;
    sim_env().params().get_value("ramp_down_time", ramp_down_time);
    sim_env().params().get_value("ramp_up_time", ramp_up_time);
    sim_env().params().get_value("twist_omega", m_twist_omega);
    sim_env().params().get_value("twist_time", m_twist_time);
    sim_env().params().get_value("twist_rmax_1", m_twist_rmax_1);
    sim_env().params().get_value("twist_rmax_2", m_twist_rmax_2);
    // Drive profile across the band (2026-10-14, wiki projects/twist-structure/profile-runs):
    //   0 = cos^2 in footpoint theta (original, default), 1 = cos^2 in ln r_max centred at
    //   sqrt(r_in r_out), 2 = flat top with cos^2 tapers of angular width twist_taper (rad).
    sim_env().params().get_value("twist_profile", m_twist_profile);
    sim_env().params().get_value("twist_taper", m_twist_taper);
    Logger::print_info("twist_profile = {} (0 cos2 theta, 1 cos2 ln r_max, 2 flat + taper), twist_taper = {}",
                       m_twist_profile, m_twist_taper);
    sim_env().params().get_value("q_e", m_qe);
    sim_env().params().get_value("tracked_fraction", m_tracked_fraction);
    sim_env().params().get_value("min_surface_E", m_min_surface_E);
    sim_env().params().get_value("inject_weight", m_inject_weight);
    sim_env().params().get_value("inject_N", m_inject_N);
    sim_env().params().get_value("inject_gamma", m_inject_gamma);
    sim_env().params().get_value("inj_kT", m_kT);
    sim_env().params().get_value("Bp", m_Bp);  
    
    // Current-enforcing injection mode: when enabled, the injection uses curl(B)
    // to determine the required current and sets species momenta accordingly
    sim_env().params().get_value("enforce_current", m_enforce_current);
    
    // Time at which to stop enforcing current (revert to normal injection)
    // If negative or not set, enforce current indefinitely
    sim_env().params().get_value("enforce_current_stop_time", m_enforce_current_stop_time);
    
    // Twist profile selection: true = Chen2017 exponential, false = flux-tube band-gated
    sim_env().params().get_value("use_chen2017_twist", m_use_chen2017_twist);
    Logger::print_info("use_chen2017_twist = {} (true = Chen 2017 Eq. 17 global drive, false = band drive)",
                       m_use_chen2017_twist);

    // inj_domain_only (2026-10-28): when true, the threshold injector skips the theta guard columns, where
    // sin(theta) < 0 makes the weight w*sin(theta) negative (wiki debugging/code-audit-2026-10-14 item 2).
    // The SCLF branch already checks this. Default false = the old behaviour.
    sim_env().params().get_value("inj_domain_only", m_inj_domain_only);
    Logger::print_info("inj_domain_only = {}", m_inj_domain_only);

    // Conductor surface outside the twist band (prismatic-style, 2026-09-25):
    // when true, the stellar surface OUTSIDE the band is a non-rotating perfect
    // conductor every step -- the same writes the band gets, with crust velocity
    // v = 0: E_r = 0 in the guard cells, E_theta = E_phi = 0 and delta B_r = 0 in
    // the guard cells + the r = 1 row. Radial E above the surface and tangential B
    // float (surface charge / current). Default false = legacy free surface.
    sim_env().params().get_value("conductor_surface", m_conductor_surface);
    Logger::print_info("conductor_surface (outside twist band) = {}", m_conductor_surface);

    // Prismatic-style injection gates (2026-09-28; prismatic_surface_injector.h:712-830).
    // Applied on top of the |E_par| > min_surface_E trigger, at every surface cell (no band mask):
    //   inj_eb_rel_threshold eps > 0: inject only if |E.B| > eps |B|^2 (total fields at the
    //       surface cell) -- prismatic inj_eb_threshold (reference 1e-3).
    //   inj_max_multiplicity M > 0: skip the cell if |Rho_e| + |Rho_p| > M |J.b| (prismatic
    //       inj_max_multiplicity with inj_mult_ref = "jpar", reference M = 5). Needs fresh
    //       Rho: set rho_interval = 1.
    // Defaults 0 = off (legacy behaviour).
    sim_env().params().get_value("inj_eb_rel_threshold", m_inj_eb_rel_threshold);
    sim_env().params().get_value("inj_max_multiplicity", m_inj_max_multiplicity);
    Logger::print_info("injection gates: inj_eb_rel_threshold = {}, inj_max_multiplicity = {}",
                       m_inj_eb_rel_threshold, m_inj_max_multiplicity);

    // Space-charge-limited (SCLF) injection weight, prismatic-style (2026-09-29;
    // prismatic_surface_injector.h, inj_sclf). When inj_sclf = true the weight is the charge
    // that screens the local unscreened radial field instead of inject_weight * |E_par|:
    //   demand D = |E_r - E_r^co| at the surface-cell centre, E_r^co = the moving crust's own
    //   radial field (the drive E_r; 0 outside the band and after drive-off);
    //   charge Q = inj_sclf_frac * D * r_c^2 (cos th_lo - cos th_hi)   (Gauss: div E = rho, checked);
    //   macro weight w = Q / (q_e dlnr dth inject_N)  (a macro carries charge q w dlnr dth,
    //   from rho = q sum(w)/dV and grid_sph dV);
    //   cap = Goldreich-Julian charge of the cell, 4 omega_cap Bp / r_c^3 * cell volume (same
    //   value as the legacy cap 4 twist_omega Bp sin(theta) when omega_cap = twist_omega);
    //   the cell injects only if w >= inj_sclf_floor * cap (replaces |E_par| > min_surface_E);
    //   injection happens every inj_interval time units (0 = every step).
    // The E.B pre-filter / multiplicity gates above still apply if set. Default off (legacy).
    sim_env().params().get_value("inj_sclf", m_inj_sclf);
    sim_env().params().get_value("inj_sclf_frac", m_inj_sclf_frac);
    sim_env().params().get_value("inj_sclf_floor", m_inj_sclf_floor);
    m_inj_sclf_cap_omega = m_twist_omega;
    sim_env().params().get_value("inj_sclf_cap_omega", m_inj_sclf_cap_omega);
    double inj_interval_time = 0.0, dt_run = 1.0e-3;
    sim_env().params().get_value("inj_interval", inj_interval_time);
    sim_env().params().get_value("dt", dt_run);
    m_inj_interval_steps = (inj_interval_time > 0.0)
        ? std::max(1, (int)std::lround(inj_interval_time / dt_run)) : 1;
    // Threshold injection per unit time (2026-10-26, code_changes/2026-10-26_inj-dt): the |E_par|-triggered
    // injector adds one pair per qualifying cell per STEP, weight min(inject_weight |E_par|, 4 omega Bp), so its
    // rate per unit time scales as 1/dt. With inj_dt_ref > 0 both terms are multiplied by dt / inj_dt_ref, which
    // gives the injection rate of a run at dt = inj_dt_ref for any dt. 0 (default) = per step, as before.
    // SCLF injection is not affected (it has inj_interval).
    double inj_dt_ref = 0.0;
    sim_env().params().get_value("inj_dt_ref", inj_dt_ref);
    m_inj_dt_scale = (inj_dt_ref > 0.0) ? dt_run / inj_dt_ref : 1.0;
    Logger::print_info("threshold injection: inj_dt_ref = {} (0 = per step), dt = {}, weight scale = {}",
                       inj_dt_ref, dt_run, m_inj_dt_scale);
    Logger::print_info("SCLF injection: inj_sclf = {}, frac = {}, floor = {}, cap_omega = {}, "
                       "inject every {} step(s), inject_N = {}",
                       m_inj_sclf, m_inj_sclf_frac, m_inj_sclf_floor, m_inj_sclf_cap_omega,
                       m_inj_interval_steps, m_inject_N);
    // Atmosphere injection (2026-10-29, code_changes/2026-10-29_atm-gravity; Chen et al. 2017 §3.2): with
    // inj_atm_flux > 0 every physical surface cell injects, every step and whatever E_par is, a neutral pair
    // (electron + the positive species) at r = 1 moving OUTWARD along B with |u_par| drawn from the thermal inj_kT
    // (Chen: Maxwellian, mean v0 ~ 0.1c). inj_atm_flux is the charge flux of EACH species through the surface per
    // unit area and time (code units), so the macroparticle weight is inj_atm_flux * r^2 dmu * dt / (q_e d0 d1
    // inject_N) (the SCLF normalization below: charge per radian of phi = w q_e d0 d1). The threshold trigger,
    // the cap and the E.B gate are bypassed. With gravity (main.cpp gravity_gca) the particles fall back and form
    // a bound layer of scale height ~ v0^2 / 2 g0. Default 0 = off (injection exactly as before).
    sim_env().params().get_value("inj_atm_flux", m_inj_atm_flux);
    m_dt_run = dt_run;
    Logger::print_info("atmosphere injection: inj_atm_flux = {} (0 = off), inj_kT = {}", m_inj_atm_flux, m_kT);

  }

  // Drive profile in [0, 1] at a footpoint colatitude folded into the north, th_f, inside the band
  // th1 <= th_f < th2 (th1 = outer edge = smaller theta = twist_rmax_1). Same value in both hemispheres.
  //   type 0: cos^2(pi (th_f - th_m) / (th2 - th1)), th_m the band centre in theta (original profile)
  //   type 1: cos^2 in ln r_max with r_max = 1/sin^2(th_f), centred at ln sqrt(r_in r_out)
  //   type 2: 1 on [th1 + taper, th2 - taper], cos^2 down to 0 at th1 and th2 (prismatic twist_profile)
  HD_INLINE static value_t drive_profile(value_t th_f, value_t th1, value_t th2, int type, value_t taper) {
    if (type == 1) {
      value_t l_out = -2.0f * math::log(math::sin(th1));   // ln r_max of the outer edge
      value_t l_in = -2.0f * math::log(math::sin(th2));    // ln r_max of the inner edge
      value_t l = -2.0f * math::log(math::sin(th_f));
      return square(math::cos(M_PI * (l - 0.5f * (l_in + l_out)) / (l_out - l_in)));
    }
    if (type == 2) {
      value_t tp = taper > value_t(1e-6) ? taper : value_t(1e-6);
      if (th_f < th1 + tp) return square(math::cos(0.5f * M_PI * (th1 + tp - th_f) / tp));
      if (th_f > th2 - tp) return square(math::cos(0.5f * M_PI * (th_f - (th2 - tp)) / tp));
      return value_t(1.0);
    }
    return square(math::cos(M_PI * (th_f - 0.5f * (th1 + th2)) / (th2 - th1)));
  }

  // Surface field BC (twist drive in the band, conductor elsewhere) applied to any (E, B) pair at `time`.
  // update() applies it to the solver's fields after each step; main.cpp also hands it to the field solver
  // (set_inner_bc) so it holds at every pass of the predictor-corrector (iterate_predictor). Before this
  // (2026-10-13) the surface E_theta was free inside the solver's passes and was only reset after the step,
  // letting the field slip at the surface: wiki debugging/surface-twist-sink.
  void apply_field_bc(vector_field<Conf>& e_f, vector_field<Conf>& b_f, value_t time) {
    if (m_comm != nullptr && !m_comm->domain_info().is_boundary[0]) {
      return;
    }
    auto ext = m_grid.extent();
    typedef typename Conf::idx_t idx_t;
    //quintic time profile for omega
    auto quintic = [](value_t s) -> value_t {
      return 6.0f * s*s*s*s*s - 15.0f * s*s*s*s + 10.0f * s*s*s;
    };
    value_t omega;
    if (time <= m_atm_time) {
      omega = 0.0;
    } else if (time <= m_atm_time + m_twist_time) {
      value_t  t_after_atm = time - m_atm_time;
      omega = m_twist_omega;
      if (t_after_atm < ramp_up_time) {
        value_t s = t_after_atm / ramp_up_time;
        // omega *= quintic(s);
        omega *= square(std::sin(0.5 * M_PI * t_after_atm / ramp_up_time)); //sin^2 form
      }
      if (m_twist_time - t_after_atm < ramp_down_time) {
        omega *= square(std::sin( 0.5 * M_PI * (m_twist_time - t_after_atm) / ramp_down_time));
        // value_t s = (m_twist_time - t_after_atm) / ramp_down_time;
        // omega *= quintic(s);
      }

      // omega = m_twist_omega *
      //         square(std::sin(M_PI * (time - m_atm_time) / m_twist_time));
      // omega = m_twist_omega * ((time - m_atm_time) / m_twist_time);
    } else {
      omega = 0.0;
    }

    // Impart twist on the stellar surface
    value_t twist_th1 = math::asin(math::sqrt(1.0 / m_twist_rmax_1));
    value_t twist_th2 = math::asin(math::sqrt(1.0 / m_twist_rmax_2));
    Logger::print_debug("time is {}, Omega is {}, th1 is {}, th2 is {}", time,
                        omega, twist_th1, twist_th2);

    // Wired to the config key 2026-10-28 (was a hard-coded false: wiki debugging/twist-profile-selector)
    bool use_chen2017_twist = m_use_chen2017_twist;

    if (use_chen2017_twist){
    ExecPolicy<Conf>::launch(
        [ext, time, omega, twist_th1, twist_th2] LAMBDA(auto e, auto b, auto e0,
                                                        auto b0) {
          auto& grid = ExecPolicy<Conf>::grid();
          value_t th_m = (twist_th1 + twist_th2) * 0.5f;
          // for (auto n1 : grid_stride_range(0, grid.dims[1])) {
          ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
            value_t theta =
                grid_sph_t<Conf>::theta(grid.template coord<1>(n1, false));
            value_t theta_s =
                grid_sph_t<Conf>::theta(grid.template coord<1>(n1, true));
            // value_t s = (theta > 0.5f * M_PI ? -1.0f : 1.0f); // enforcing sign of the twist to be hemisphere dependent
            value_t theta0 = M_PI / 2.0f;  // equator reference
                // if (theta > 0.5f * M_PI) { // removed if
                //   theta0 = 3.0f * M_PI / 2.0f; // southern center
                // }
            value_t Theta_val = - (theta_s - theta0) / (M_PI / 4.0f); // sign to theta_val to match cos^2 shape
              if (theta > 0.5f * M_PI) {
                th_m = M_PI - th_m;
              }
              // For quantities that are not continuous across the surface
              for (int n0 = 0; n0 < grid.guard[0]; n0++) {
                auto idx = idx_t(index_t<2>(n0, n1), ext);
                value_t r =
                    grid_sph_t<Conf>::radius(grid.template coord<0>(n0, false));
                e[0][idx] =  omega * r * b0[1][idx] *
                              // exp(-square(0.2f / theta_s)) * exp(-square(0.2f / (M_PI - theta_s))) * // this is polar cap to stop overdesnity?
                              Theta_val * exp((1.0f - std::pow(Theta_val, 4)) / 4.0f);
                b[1][idx] = 0.0;
                b[2][idx] = 0.0;
              }
              // For quantities that are continuous across the surface
              for (int n0 = 0; n0 < grid.guard[0] + 1; n0++) {
                auto idx = idx_t(index_t<2>(n0, n1), ext);
                value_t r_s =
                    grid_sph_t<Conf>::radius(grid.template coord<0>(n0, true));
                    
                value_t Theta_val_c = -(theta - theta0) / (M_PI / 4.0f);
                b[0][idx] = 0.0;
                e[1][idx] =  -omega * r_s * b0[0][idx] *
                            // exp(-square(0.2f / theta) - square(0.2f / (M_PI - theta))) *
                              Theta_val_c * exp((1.0f - std::pow(Theta_val_c, 4)) / 4.0f);
                e[2][idx] = 0.0;
              }
          });
        },
        e_f, b_f, E0, B0);
      } else{
    bool conductor_surface = m_conductor_surface;
    int prof = m_twist_profile;
    value_t taper = m_twist_taper;
    ExecPolicy<Conf>::launch(
        [ext, time, omega, twist_th1, twist_th2, conductor_surface, prof, taper] LAMBDA(auto e, auto b, auto e0,
                                                        auto b0) {
          auto& grid = ExecPolicy<Conf>::grid();
          // Band centre in the north. Each position below takes its own mirrored copy; the old
          // code overwrote one shared th_m inside the loop (th_m = M_PI - th_m), which breaks if a
          // thread handles two southern cells (fixed 2026-09-29).
          const value_t th_m_north = (twist_th1 + twist_th2) * 0.5f;
          const value_t dth = grid.delta[1];
          ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
            // Cell centre (E_theta, B_r live here) and lower face (E_r, E_phi live here).
            value_t theta =
                grid_sph_t<Conf>::theta(grid.template coord<1>(n1, false));
            value_t theta_s =
                grid_sph_t<Conf>::theta(grid.template coord<1>(n1, true));
            // Mirror-exact band test (2026-09-29). Each quantity's own position is folded into the
            // north (theta -> min(theta, pi - theta)) and tested with the north rule, so the south is
            // the exact mirror image. North writes are unchanged from the old rule
            // (theta_s >= th1 && theta < th2): centre quantities need lower face >= th1 and
            // centre < th2; face quantities need face >= th1 and face + dth/2 < th2. The old south
            // test mixed face/centre differently and dropped one band-edge cell.
            value_t c_f = (theta <= value_t(0.5 * M_PI)) ? theta : value_t(M_PI) - theta;
            value_t f_f = (theta_s <= value_t(0.5 * M_PI)) ? theta_s : value_t(M_PI) - theta_s;
            bool band_c = (c_f - 0.5f * dth >= twist_th1) && (c_f < twist_th2);
            bool band_f = (f_f >= twist_th1) && (f_f + 0.5f * dth < twist_th2);
            bool phys = n1 >= grid.guard[1] && n1 < grid.dims[1] - grid.guard[1];
            bool cond = conductor_surface && phys;  // conductor surface outside the band

            // Face quantities: E_r (guard cells only) and E_phi.
            if (band_f || cond) {
              value_t s = (theta_s > 0.5f * M_PI ? -1.0f : 1.0f);  // twist sign by hemisphere
              // For quantities that are not continuous across the surface
              for (int n0 = 0; n0 < grid.guard[0]; n0++) {
                auto idx = idx_t(index_t<2>(n0, n1), ext);
                value_t r =
                    grid_sph_t<Conf>::radius(grid.template coord<0>(n0, false));
                e[0][idx] = band_f ? s * omega * sin(theta_s) * r * b0[1][idx] *
                                         drive_profile(f_f, twist_th1, twist_th2, prof, taper)
                                   : 0.0;  // conductor outside the band: v = 0
                // b[1][idx] = 0.0; // commented out because "technically" shouldn't affect things
                // b[2][idx] = 0.0;
              }
              for (int n0 = 0; n0 < grid.guard[0] + 1; n0++) {
                auto idx = idx_t(index_t<2>(n0, n1), ext);
                e[2][idx] = 0.0;
              }
            }
            // Centre quantities: B_r and E_theta (continuous across the surface).
            if (band_c || cond) {
              value_t s = (theta > 0.5f * M_PI ? -1.0f : 1.0f);  // twist sign by hemisphere
              for (int n0 = 0; n0 < grid.guard[0] + 1; n0++) {
                auto idx = idx_t(index_t<2>(n0, n1), ext);
                value_t r_s =
                    grid_sph_t<Conf>::radius(grid.template coord<0>(n0, true));
                b[0][idx] = 0.0;
                e[1][idx] = band_c ? -s * omega * sin(theta) * r_s * b0[0][idx] *
                                         drive_profile(c_f, twist_th1, twist_th2, prof, taper)
                                   : 0.0;  // conductor outside the band: v = 0
              }
            }
          });
        },
        e_f, b_f, E0, B0);
      }
  }

  void update(double dt, uint32_t step) override {
    // Check for multi_rank and when we are at r=r_* boundary
    if (m_comm != nullptr && !m_comm->domain_info().is_boundary[0]) {
      return;
    }
    
    value_t E_ref = 0.0f;
    auto ext = m_grid.extent();
    typedef typename Conf::idx_t idx_t;
    //quintic time profile for omega
    auto quintic = [](value_t s) -> value_t {
      return 6.0f * s*s*s*s*s - 15.0f * s*s*s*s + 10.0f * s*s*s;
    };
    value_t time = sim_env().get_time();
    value_t omega;
    if (time <= m_atm_time) {
      omega = 0.0;
    } else if (time <= m_atm_time + m_twist_time) {
      value_t  t_after_atm = time - m_atm_time;
      omega = m_twist_omega;
      if (t_after_atm < ramp_up_time) {
        value_t s = t_after_atm / ramp_up_time;
        // omega *= quintic(s);
        omega *= square(std::sin(0.5 * M_PI * t_after_atm / ramp_up_time)); //sin^2 form
      }
      if (m_twist_time - t_after_atm < ramp_down_time) {
        omega *= square(std::sin( 0.5 * M_PI * (m_twist_time - t_after_atm) / ramp_down_time));
        // value_t s = (m_twist_time - t_after_atm) / ramp_down_time;
        // omega *= quintic(s);
      }

      // omega = m_twist_omega *
      //         square(std::sin(M_PI * (time - m_atm_time) / m_twist_time));
      // omega = m_twist_omega * ((time - m_atm_time) / m_twist_time);
    } else {
      omega = 0.0;
    }

    // Impart twist on the stellar surface (field BC; also applied inside the field solver's passes)
    value_t twist_th1 = math::asin(math::sqrt(1.0 / m_twist_rmax_1));
    value_t twist_th2 = math::asin(math::sqrt(1.0 / m_twist_rmax_2));
    apply_field_bc(*E, *B, time);
    // ExecPolicy<Conf>::sync();

    // SCLF cadence: inject only every m_inj_interval_steps steps (the field BC above always runs)
    if (m_inj_sclf && m_inj_interval_steps > 1 && (step % m_inj_interval_steps) != 0) return;

    // Inject particles at the surface according to surface electric field
    // Define a variable to hold the moving position in the ptc array where we
    // insert new particles
    buffer<unsigned long long int> pos(1, ExecPolicy<Conf>::data_mem_type());
    pos[0] = ptc->number();
    pos.copy_to_device();
    auto ptc_num_orig = pos[0];
    value_t qe = m_qe;
    value_t tracked_fraction = m_tracked_fraction;
    auto track_rank = m_track_rank;
    auto min_E = m_min_surface_E;
    size_t inject_N = m_inject_N;
    value_t inject_weight = m_inject_weight * m_inj_dt_scale;  // inj_dt_ref (see init); 1 = per step
    value_t inject_gamma = m_inject_gamma;
    value_t inj_kT = m_kT;
    value_t w_cap = 4.0 * m_twist_omega * m_Bp / m_inject_N * m_inj_dt_scale;

    // Flag to enable current-enforcing injection mode
    // Check if we're past the stop time (if specified)
    bool enforce_current = m_enforce_current;
    if (m_enforce_current_stop_time >= 0.0 && time > m_enforce_current_stop_time) {
      enforce_current = false;  // Revert to normal injection after stop time
    }

    value_t eb_rel_thr = m_inj_eb_rel_threshold;
    value_t max_mult = m_inj_max_multiplicity;
    auto rho_e = Rho_e->dev_ndptr();
    auto rho_p = Rho_p->dev_ndptr();
    bool has_rho_i = (Rho_i != nullptr);
    auto rho_i = has_rho_i ? Rho_i->dev_ndptr() : rho_p;  // rho_p is a placeholder, never read then
    bool inj_ions = m_inj_ions;
    bool domain_only = m_inj_domain_only;
    bool sclf = m_inj_sclf;
    value_t sclf_frac = m_inj_sclf_frac, sclf_floor = m_inj_sclf_floor;
    value_t cap_omega = m_inj_sclf_cap_omega, Bp = m_Bp;
    int prof = m_twist_profile;
    value_t taper = m_twist_taper;
    value_t atm_flux = m_inj_atm_flux;  // atmosphere injection (see init), 0 = off
    value_t dt_run = m_dt_run;
    size_t ptc_capacity = ptc->size();  // buffer guard (2026-12-11 review): no write past the particle buffer

    ExecPolicy<Conf>::launch(
        [ext, qe, ptc_capacity, tracked_fraction, track_rank, min_E, inject_weight, inject_N, atm_flux, dt_run,
         inject_gamma, inj_kT, w_cap, twist_th1, twist_th2, eb_rel_thr, max_mult,
         rho_e, rho_p, rho_i, has_rho_i, inj_ions, domain_only, sclf, sclf_frac, sclf_floor, cap_omega, Bp, omega, prof,
         taper] LAMBDA(
            auto e, auto b, auto b0, auto j, auto ptc, auto ptc_pos, auto ptc_id, auto states) {
          auto& grid = ExecPolicy<Conf>::grid();
          rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);
          ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {                                                                                                                                             
               value_t theta =                                                                                                                                                                                         
                   grid_sph_t<Conf>::theta(grid.template coord<1>(n1, false));                                                                                                                                         
               int n0 = grid.guard[0];  // surface                                                                                                                                                                     
               auto idx = idx_t(index_t<2>(n0, n1), ext);                                                                                                                                                              
                                                                                                                                                                                                                       
               // Finding E_parallel                                                                                                                                                                                   
               value_t Er = e[0][idx];                                                                                                                                                                                 
               value_t Etheta = e[1][idx];                                                                                                                                                                             
               value_t Br = 2.0 * cos(theta);                                                                                                                                                                          
               value_t Btheta = sin(theta);                                                                                                                                                                            
               value_t normB = math::sqrt(Br * Br + Btheta * Btheta);                                                                                                                                                  
               value_t E_para = (Er * Br + Etheta * Btheta) / normB;                                                                                                                                                   
               value_t E_surface = E_para;                                                                                                                                                                             
                                                                                                                                                                                                                       
               bool should_inject = (math::abs(E_surface) > min_E);

               // SCLF weight (see init). Replaces the |E_par| trigger when sclf = true.
               value_t w_sclf = 0.0, w_cap_cell = 0.0;
               if (sclf) {
                 should_inject = false;
                 bool phys = n1 >= grid.guard[1] && n1 < grid.dims[1] - grid.guard[1];
                 if (phys) {
                   value_t th_lo = grid_sph_t<Conf>::theta(grid.template coord<1>(n1, true));
                   value_t th_hi = grid_sph_t<Conf>::theta(grid.template coord<1>(n1 + 1, true));
                   value_t r_lo = grid_sph_t<Conf>::radius(grid.template coord<0>(n0, true));
                   value_t r_hi = grid_sph_t<Conf>::radius(grid.template coord<0>(n0 + 1, true));
                   value_t r_c = grid_sph_t<Conf>::radius(grid.template coord<0>(n0, false));
                   value_t dmu = math::cos(th_lo) - math::cos(th_hi);  // solid angle per radian of phi
                   value_t norm = qe * grid.delta[0] * grid.delta[1] * inject_N;
                   // E_r at the cell centre (E_r lives on the two theta faces of the cell)
                   value_t Er_c = 0.5f * (e[0][idx] + e[0][idx.inc_y()]);
                   // Corotation field of the moving crust = the drive E_r (same band test and
                   // profile as the field BC above; 0 outside the band and when omega = 0)
                   value_t dth = grid.delta[1];
                   value_t c_f = (theta <= value_t(0.5 * M_PI)) ? theta : value_t(M_PI) - theta;
                   value_t Er_co = 0.0;
                   if ((c_f - 0.5f * dth >= twist_th1) && (c_f < twist_th2)) {
                     value_t s = (theta > 0.5f * M_PI ? -1.0f : 1.0f);
                     Er_co = s * omega * math::sin(theta) * r_c * (Bp * math::sin(theta) / cube(r_c)) *
                             drive_profile(c_f, twist_th1, twist_th2, prof, taper);
                   }
                   value_t D = math::abs(Er_c - Er_co);
                   w_sclf = sclf_frac * D * r_c * r_c * dmu / norm;
                   w_cap_cell = 4.0f * cap_omega * Bp / cube(r_c) *
                                (cube(r_hi) - cube(r_lo)) / 3.0f * dmu / norm;
                   should_inject = (w_cap_cell > 0.0f) && (w_sclf >= sclf_floor * w_cap_cell);
                 }
               }

               // Atmosphere injection (inj_atm_flux > 0, see init): every physical surface cell, every step,
               // whatever E_par is; weight from the charge flux per species (SCLF normalization)
               bool atm = atm_flux > 0.0f;
               value_t w_atm = 0.0;
               if (atm) {
                 bool phys = n1 >= grid.guard[1] && n1 < grid.dims[1] - grid.guard[1];
                 should_inject = phys;
                 if (phys) {
                   value_t th_lo = grid_sph_t<Conf>::theta(grid.template coord<1>(n1, true));
                   value_t th_hi = grid_sph_t<Conf>::theta(grid.template coord<1>(n1 + 1, true));
                   value_t r_c = grid_sph_t<Conf>::radius(grid.template coord<0>(n0, false));
                   value_t dmu = math::cos(th_lo) - math::cos(th_hi);
                   w_atm = atm_flux * r_c * r_c * dmu * dt_run /
                           (qe * grid.delta[0] * grid.delta[1] * inject_N);
                 }
               }

               // inj_domain_only: no injection into the theta guard columns (see init)
               if (domain_only && !(n1 >= grid.guard[1] && n1 < grid.dims[1] - grid.guard[1]))
                 should_inject = false;

               // Prismatic-style gates (off when their parameters are 0), total fields
               // B = B0 + Bdelta at this surface cell.
               if (should_inject && !atm && (eb_rel_thr > 0.0f || max_mult > 0.0f)) {
                 value_t Btr = b0[0][idx] + b[0][idx];
                 value_t Btt = b0[1][idx] + b[1][idx];
                 value_t Btp = b0[2][idx] + b[2][idx];
                 value_t B2 = Btr * Btr + Btt * Btt + Btp * Btp;
                 if (eb_rel_thr > 0.0f) {
                   value_t EdotB = e[0][idx] * Btr + e[1][idx] * Btt + e[2][idx] * Btp;
                   if (math::abs(EdotB) <= eb_rel_thr * B2) should_inject = false;
                 }
                 if (max_mult > 0.0f && B2 > 0.0f) {
                   value_t rho_abs = math::abs(rho_e[idx]) + math::abs(rho_p[idx]);
                   if (has_rho_i) rho_abs += math::abs(rho_i[idx]);  // ions (inj_ions)
                   value_t jpar = math::abs(j[0][idx] * Btr + j[1][idx] * Btt +
                                            j[2][idx] * Btp) / math::sqrt(B2);
                   if (rho_abs > max_mult * jpar) should_inject = false;
                 }
               }
                                                                                                                                                                                                                       
               if (should_inject) {                                                                                                                                                                                    
                 for (size_t i = 0; i < inject_N; i++) {                                                                                                                                                               
                   value_t w_demanded = math::abs(E_surface) / qe * inject_weight / inject_N;  
                   // w_cap computed host-side (captured) 
                   value_t w = atm ? w_atm : (sclf ? min(w_sclf, w_cap_cell) : min(w_demanded, w_cap));
                   size_t ptc_offset = atomic_add(&ptc_pos[0], 2);
                   if (ptc_offset + 2 > ptc_capacity) return;  // particle buffer full (set_num clamps the count)                                                                                                                                                     
                   if (ptc.cell[ptc_offset] != empty_cell) return;                                                                                                                                                     
                                                                                                                                                                                                                       
                   float u = rng.template uniform<float>();                                                                                                                                                            
                                                                                                                                                                                                                       
                   // hemisphere sign (outward along B)                                                                                                                                                                
                   value_t sgn = 1.0f;                                                                                                                                                                                 
                   if (theta > 0.5f * M_PI) sgn = -1.0f;                                                                                                                                                               
                                                                                                                                                                                                                       
                   value_t gamma_electron, gamma_positron;                                                                                                                                                             
                   value_t p_electron, p_positron;                                                                                                                                                                     
                                                                                                                                                                                                                       
                   if (inj_kT > 0.0f) {                                                                                                                                                                                
                     // thermal (prismatic-style): u_par ~ MJ(kT), mu=0, random ± sign                                                                                                                                 
                     value_t u_e = rng.template maxwell_juttner<value_t>(inj_kT);                                                                                                                                      
                     if (rng.template uniform<value_t>() < 0.5f) u_e = -u_e;                                                                                                                                           
                     value_t u_p = rng.template maxwell_juttner<value_t>(inj_kT);                                                                                                                                      
                     if (rng.template uniform<value_t>() < 0.5f) u_p = -u_p;                                                                                                                                           
                     p_electron = u_e;                                                                                                                                                                                 
                     p_positron = u_p;                                                                                                                                                                                 
                     gamma_electron = math::sqrt(1.0f + u_e * u_e);                                                                                                                                                    
                     gamma_positron = math::sqrt(1.0f + u_p * u_p);                                                                                                                                                    
                   } else {                                                                                                                                                                                            
                     // directed (motionless at inject_gamma = 1)                                                                                                                                                      
                     value_t gamma = inject_gamma;                                                                                                                                                                     
                     gamma_electron = gamma_positron = gamma;                                                                                                                                                          
                     p_electron = p_positron = sgn * math::sqrt(gamma * gamma - 1.0f);                                                                                                                                 
                   }
                   if (atm) {  // atmosphere: moving outward along B (gamma unchanged by the sign)
                     p_electron = sgn * math::abs(p_electron);
                     p_positron = sgn * math::abs(p_positron);
                   }                                                                                                                                                                         
                                                                                                                                                                                                                       
                   ptc.x1[ptc_offset] = ptc.x1[ptc_offset + 1] = 0.0f;                                                                                                                                                 
                   ptc.x2[ptc_offset] = ptc.x2[ptc_offset + 1] = u;                                                                                                                                                    
                   ptc.x3[ptc_offset] = ptc.x3[ptc_offset + 1] = 0.0f;                                                                                                                                                 
                                                                                                                                                                                                                       
                   ptc.p1[ptc_offset] = p_electron;                                                                                                                                                                    
                   ptc.p1[ptc_offset + 1] = p_positron;                                                                                                                                                                
                   ptc.p2[ptc_offset] = ptc.p2[ptc_offset + 1] = 0.0f;                                                                                                                                                 
                   ptc.p3[ptc_offset] = ptc.p3[ptc_offset + 1] = 0.0f;                                                                                                                                                 
                   ptc.E[ptc_offset] = gamma_electron;                                                                                                                                                                 
                   ptc.E[ptc_offset + 1] = gamma_positron;                                                                                                                                                             
                                                                                                                                                                                                                       
                   ptc.weight[ptc_offset] = ptc.weight[ptc_offset + 1] =                                                                                                                                               
                       ((sclf || atm) ? w : w * math::sin(theta));  // SCLF/atmosphere weights include the cell area
                   ptc.cell[ptc_offset] = ptc.cell[ptc_offset + 1] = idx.linear;                                                                                                                                       
                   u = rng.template uniform<float>();                                                                                                                                                                  
                   uint32_t flag = 0;                                                                                                                                                                                  
                   if (u < tracked_fraction) {                                                                                                                                                                         
                     flag = flag_or(PtcFlag::tracked);                                                                                                                                                                 
                     ptc.id[ptc_offset] = track_rank + atomic_add(ptc_id, 1);                                                                                                                                          
                     ptc.id[ptc_offset + 1] = track_rank + atomic_add(ptc_id, 1);                                                                                                                                      
                   }                                                                                                                                                                                                   
                   ptc.flag[ptc_offset] = set_ptc_type_flag(flag, PtcType::electron);                                                                                                                                  
                   ptc.flag[ptc_offset + 1] =                                                                                                                                                                          
                       set_ptc_type_flag(flag, inj_ions ? PtcType::ion : PtcType::positron);                                                                                                                                                     
                 }                                                                                                                                                                                                     
               }                                                                                                                                                                                                       
             });   
        },
        E, B, B0, J, ptc, pos, ptc->ptc_id(), rng_states);
    ExecPolicy<Conf>::sync();

    pos.copy_to_host();
    ptc->set_num(pos[0]);
    Logger::print_info("{} particles are injected!", pos[0] - ptc_num_orig);
  }

 private:
  const grid_sph_t<Conf>& m_grid;
  const domain_comm<Conf, ExecPolicy>* m_comm = nullptr;
  // Defaults match main.cpp (twist_omega 0.01, Bp 100), so a config without these keys gets the same drive and a
  // nonzero injection cap w_cap (2026-12-11 review of PR #22: both were 0 here).
  value_t m_twist_omega = 0.01;
  value_t m_atm_time = 5.0;
  value_t m_twist_time = 20.0;
  value_t m_twist_rmax_1 = 3.0;
  value_t m_twist_rmax_2 = 5.0;
  int m_twist_profile = 0;       // see init: 0 cos2 theta, 1 cos2 ln r_max, 2 flat + taper
  value_t m_twist_taper = 0.06;  // profile 2: taper width in footpoint theta (rad), prismatic reference
  value_t m_qe = 1.0;
  int m_inject_N = 1;
  value_t m_inject_weight = 0.1;
  value_t m_inject_gamma = 1.0;
  value_t m_kT = 0.0;
  value_t m_Bp = 100.0;
  value_t m_tracked_fraction = 0.1;
  value_t m_min_surface_E = 0.01;
  uint64_t m_track_rank = 0;
  bool m_use_chen2017_twist = false;  // 2026-10-28: default false (= what every run so far ran)
  bool m_inj_domain_only = false;     // 2026-10-28: see init
  value_t m_inj_atm_flux = 0.0;       // 2026-10-29: atmosphere injection, see init (0 = off)
  double m_dt_run = 1.0e-3;           // 2026-10-29: run dt (for the atmosphere weight)
  bool m_conductor_surface = false;  // E_tan = 0 outside the twist band (see init)
  value_t m_inj_eb_rel_threshold = 0.0;  // prismatic inj_eb_threshold analogue (see init)
  value_t m_inj_max_multiplicity = 0.0;  // prismatic inj_max_multiplicity, jpar reference
  bool m_inj_sclf = false;               // SCLF (screening-charge) weight, see init
  value_t m_inj_sclf_frac = 1.0;
  value_t m_inj_sclf_floor = 0.1;
  value_t m_inj_sclf_cap_omega = 0.0;    // set to twist_omega in init unless given
  int m_inj_interval_steps = 1;
  value_t m_inj_dt_scale = 1.0;          // threshold-injection weight factor dt / inj_dt_ref (see init)

  value_t ramp_up_time = 1.0;
  value_t ramp_down_time = 1.0;
  
  // Current-enforcing injection mode:
  // When true, injection computes curl(B) to determine required current,
  // and sets electron/positron momenta differently to supply the deficit.
  // When false (default), both species are injected at inject_gamma.
  bool m_enforce_current = false;
  
  // Time at which to stop current-enforcing injection and revert to normal mode.
  // If negative (default), enforce current indefinitely.
  value_t m_enforce_current_stop_time = -1.0;

  nonown_ptr<vector_field<Conf>> E, B, E0, B0, J;
  nonown_ptr<scalar_field<Conf>> Rho_e, Rho_p, Rho_i;  // Rho_i only when num_species >= 3
  bool m_inj_ions = false;  // positive injected species: ion (true) or positron (false, default)
  nonown_ptr<particles_t> ptc;
  nonown_ptr<rng_states_t<typename ExecPolicy<Conf>::exec_tag>> rng_states;
};

}  // namespace Aperture
