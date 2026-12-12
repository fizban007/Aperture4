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

#include "core/math.hpp"
// #include "cxxopts.hpp"
#include "framework/config.h"
#include "framework/environment.h"
#include "systems/boundary_condition_gca.hpp"
#include "systems/compute_moments.h"
#include "systems/data_exporter.h"
#include "systems/faux_pair_production.hpp"
#include "systems/pulsed_pair_injection.hpp"  // 2026-12-01 rig R2 (code_changes/2026-12-01_pulsed-pair-injection), off by default
#include "systems/field_solver_sph.h"
#include "systems/gather_tracked_ptc.h"
#include "systems/grid_sph.hpp"
#include "systems/policies/coord_policy_spherical_gca.hpp"
#include "systems/ptc_physics_policy_gravity_gca.hpp"  // gravity_gca (2026-10-29), 0 = off
// #include "systems/policies/coord_policy_spherical_gca_new.hpp"
#include "systems/policies/coord_policy_spherical.hpp"
#include "systems/policies/coord_policy_spherical_sync_cooling.hpp"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_injector_new.h"
#include "systems/ptc_updater_impl.hpp"
// #include "systems/radiation/IC_radiation_scheme.hpp"
#include "systems/radiative_transfer_impl.hpp"
#include "systems/resonant_scattering_scheme_gca.hpp"
#include "systems/threshold_pair_scheme_gca.hpp"  // 2026-11-04: threshold pairs via radiative_transfer
#include "utils/hdf_wrapper.h"
#include "utils/logger.h"
#include "utils/vec.hpp"
#include <fstream>
#include <memory>
#include <vector>

namespace Aperture {

template <typename Conf>
class ptc_physics_policy_gravity_r {
 public:
  using value_t = typename Conf::value_t;

  void init() { sim_env().params().get_value("gravity", m_g); }

  template <typename PtcContext, typename IntT>
  HD_INLINE void operator()(const Grid<Conf::dim, value_t>& grid,
                            PtcContext& context,
                            const vec_t<IntT, Conf::dim>& pos,
                            value_t dt) const {
    auto r = grid_sph_t<Conf>::radius(grid.coord(0, pos[0], context.x[0]));
    context.p[0] -= m_g * dt;
    context.gamma = sqrt(1.0f + context.p.dot(context.p));
  }

 private:
  value_t m_g = 0.0f;
};

template class ptc_updater<Config<2>, exec_policy_dynamic,
                          //  coord_policy_spherical_sync_cooling,
                          coord_policy_spherical_gca,
                          ptc_physics_policy_gravity_gca>;  // 2026-10-29: gravity_gca (default 0 = no-op)
                           //ptc_physics_policy_gravity_r>;

template class radiative_transfer<Config<2>, exec_policy_dynamic,
                                  coord_policy_spherical_gca, resonant_scattering_scheme>;
// 2026-11-04 (code_changes/2026-11-04_threshold-pairs-rt): Chen-style threshold pairs as a radiative_transfer
// scheme, so photon_produced / pair_produced are written (rad_scheme = "threshold").
template class radiative_transfer<Config<2>, exec_policy_dynamic,
                                  coord_policy_spherical_gca, threshold_pair_scheme_gca>;

}

using namespace std;
using namespace Aperture;

int
main(int argc, char *argv[]) {
  typedef Config<2> Conf;
  using value_t = typename Conf::value_t;
  auto &env = sim_environment::instance(&argc, &argv);

  // The magnetar runs use the predictor-corrector spherical field solver (it applies the surface BC at every
  // corrector pass through set_inner_bc below). The library default is the double-curl semi-implicit solver, so
  // set the magnetar default here; a config can still choose sph_solver = "semi_implicit".
  if (!env.params().has("sph_solver"))
    env.params().add("sph_solver", std::string("predictor_corrector"));

  domain_comm<Conf, exec_policy_dynamic> comm;
  grid_sph_t<Conf> grid(comm);
  // auto &grid = *(env.register_system<grid_t<Conf>>(comm));
  auto solver =
      env.register_system<field_solver<Conf, exec_policy_dynamic,
                                       coord_policy_spherical>>(
          grid, &comm);
  auto pusher =
      env.register_system<ptc_updater<Conf, exec_policy_dynamic,
                                      // coord_policy_spherical_sync_cooling,
                                      coord_policy_spherical_gca,
                                      ptc_physics_policy_gravity_gca>>(  // 2026-10-29
                                      //ptc_physics_policy_gravity_r>>(
          // coord_policy_spherical>>(
          grid, &comm);
  auto tracker =
      env.register_system<gather_tracked_ptc<Conf, exec_policy_dynamic>>(grid);
  
  // Conditionally register radiative transfer (cooling) system
  bool include_cooling = true;
  env.params().get_value("include_cooling", include_cooling);
  // 2026-11-04 (code_changes/2026-11-04_threshold-pairs-rt): rad_scheme picks the radiative_transfer scheme.
  // "resonant" (default) = resonant_scattering_scheme (cooling + photon pairs, as before); "threshold" =
  // threshold_pair_scheme_gca (Chen 2017 gamma_thr pairs through photons, faux_part_* keys, no cooling).
  // Both need include_cooling = true (it registers radiative_transfer).
  std::string rad_scheme = "resonant";
  env.params().get_value("rad_scheme", rad_scheme);
  if (include_cooling && rad_scheme == "threshold") {
    auto rad = env.register_system<radiative_transfer<
        Conf, exec_policy_dynamic, coord_policy_spherical_gca,
        threshold_pair_scheme_gca>>(grid, &comm);
  } else if (include_cooling) {
    if (rad_scheme != "resonant")
      throw std::runtime_error("rad_scheme must be \"resonant\" or \"threshold\"");
    auto rad = env.register_system<radiative_transfer<
        Conf, exec_policy_dynamic, coord_policy_spherical_gca,
        resonant_scattering_scheme>>(grid, &comm);
  }

  // Conditionally register faux pair production (no-rebuild toggle)
  bool faux_pairs = false;
  env.params().get_value("faux_pairs", faux_pairs);
  if (faux_pairs) {
    env.register_system<faux_pair_production<Conf, exec_policy_dynamic>>(
        grid, &comm);
  }

  // The particle-triggered faux pair system (faux_pairs_part) was removed on 2026-12-11; its physics lives on as
  // rad_scheme = "threshold" (threshold_pair_scheme_gca, same faux_part_* keys). Refuse old configs that ask for it.
  bool faux_pairs_part = false;
  env.params().get_value("faux_pairs_part", faux_pairs_part);
  if (faux_pairs_part)
    throw std::runtime_error("faux_pairs_part was removed; use rad_scheme = \"threshold\" (same faux_part_* keys)");
  // 2026-12-01 (code_changes/2026-12-01_pulsed-pair-injection, Claude Deep Research rig R2): pulsed whole-line
  // pair loading, a RIG to test whether a strongly intermittent discharge changes the long-term twist decay.
  // Off by default (pulse_pairs = false): every existing config runs exactly as before.
  bool pulse_pairs = false;
  env.params().get_value("pulse_pairs", pulse_pairs);
  if (pulse_pairs) {
    env.register_system<pulsed_pair_injection<Conf, exec_policy_dynamic>>(
        grid, &comm);
  }
  
  auto moments =
      env.register_system<compute_moments<Conf, exec_policy_dynamic>>(grid);
  auto bc = env.register_system<boundary_condition<Conf, exec_policy_dynamic>>(
      grid, &comm);
  // Apply the surface field BC at every pass of the field solver's predictor-corrector, not only
  // after the step (2026-10-13, wiki debugging/surface-twist-sink; revert:
  // code_changes/2026-10-13_bc-in-predictor/revert.sh).
  solver->set_inner_bc([bc](vector_field<Conf>& e, vector_field<Conf>& b, double t) mutable {
    bc->apply_field_bc(e, b, t);
  });
  auto exporter = env.register_system<data_exporter<Conf, exec_policy_dynamic>>(
      grid, &comm);

  env.init();

  vector_field<Conf> *B0;
  particles_t *ptc;
  env.get_data("B0", &B0);
  env.get_data("particles", &ptc);

  // Read parameters
  float Bp = 1.0e2;
  float twist_omega = 0.01;
  float qe = 1.0;
  int ppc = 20;
  value_t m_twist_rmax_1 = 20.0;
 value_t  m_twist_rmax_2 = 2.0;
  env.params().get_value("Bp", Bp);
  env.params().get_value("ppc", ppc);
  env.params().get_value("twist_omega", twist_omega);
  env.params().get_value("qe", qe);
  env.params().get_value("twist_rmax_1", m_twist_rmax_1);
  env.params().get_value("twist_rmax_2", m_twist_rmax_2);
  float kT = 1.0e-3;
  float rho0 = 1.0e4;
  env.params().get_value("kT", kT);
  env.params().get_value("rho0", rho0);

  // Set dipole initial magnetic field
  B0->set_values(0, [Bp](Scalar x, Scalar theta, Scalar phi) {
    Scalar r = grid_sph_t<Conf>::radius(x);
    // return Bp / (r * r);
    return Bp * 2.0 * cos(theta) / cube(r);
  });
  B0->set_values(1, [Bp](Scalar x, Scalar theta, Scalar phi) {
    Scalar r = grid_sph_t<Conf>::radius(x);
    return Bp * sin(theta) / cube(r);
  });

  // Fill the magnetosphere with a cold neutral pair plasma OUTSIDE the twisted
  // bundle only (r > fill_r_min), so the j-bundle / gap stays charge-starved.
  // The fill makes the outer region opaque to the vacuum EM pulse the drive
  // radiates (see wiki claude_report_sep22 §5a). Off by default: old configs
  // (which still carry rho0/ppc) keep the vacuum start.
  bool fill_magnetosphere = false;
  env.params().get_value("fill_magnetosphere", fill_magnetosphere);
  if (fill_magnetosphere) {
    // Fill edge: fill_r_factor x the outermost twisted apex, unless fill_r_min > 0 is given.
    float fill_r_factor = 1.2f;
    float fill_r_min = -1.0f;
    float fill_n_edge = -1.0f;
    env.params().get_value("fill_r_factor", fill_r_factor);
    env.params().get_value("fill_r_min", fill_r_min);
    env.params().get_value("fill_n_edge", fill_n_edge);
    float r_apex_max = (m_twist_rmax_1 > m_twist_rmax_2) ? (float)m_twist_rmax_1
                                                         : (float)m_twist_rmax_2;
    if (fill_r_min <= 0.0f) fill_r_min = fill_r_factor * r_apex_max;
    // Measured (b9, dump 1): this fill gives n_e + n_p = 2 rho0 / r^3, isotropic,
    // independent of ppc. fill_n_edge > 0 sets that total density at r = fill_r_min.
    float rho0_fill = rho0;
    if (fill_n_edge > 0.0f)
      rho0_fill = 0.5f * fill_n_edge * fill_r_min * fill_r_min * fill_r_min;
    Logger::print_info(
        "Magnetosphere fill ON: r > {} (outermost twist apex {}), rho0 = {}, "
        "n_e+n_p at edge = {}, ppc = {}",
        fill_r_min, r_apex_max, rho0_fill,
        2.0f * rho0_fill / (fill_r_min * fill_r_min * fill_r_min), ppc);

    ptc_injector_dynamic<Conf> injector(grid);
    injector.inject_pairs(
        [fill_r_min] LAMBDA(auto &pos, auto &grid, auto &ext) {
          return grid_sph_t<Conf>::radius(grid.coord(0, pos[0], false)) > fill_r_min;
        },
        [ppc] LAMBDA(auto &pos, auto &grid, auto &ext) { return 2 * ppc; },
        [] LAMBDA(auto &x_global, rand_state &state, PtcType type) {
          return vec_t<value_t, 3>(0.0, 0.0, 0.0);  // cold, at rest
        },
        [rho0_fill, qe, ppc] LAMBDA(auto &x_global, PtcType type) {
          auto &grid = static_cast<const grid_sph_t<Conf> &>(
              exec_policy_dynamic<Conf>::grid());
          auto th = grid.theta(x_global[1]);
          // fixed ppc per cell on the log-r grid gives rho ~ 1/r^3
          return rho0_fill * math::sin(th) / qe / ppc;
        },
        flag_or(PtcFlag::ignore_radiation));
  } else {
    Logger::print_info("Magnetosphere fill OFF (vacuum start)");
  }

  env.run();
  return 0;
}
