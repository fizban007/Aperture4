/*
 * Gravity for the guiding-centre (GCA) pusher — magnetar problem (2026-10-29, code_changes/2026-10-29_atm-gravity;
 * wiki debugging/changes/atm-gravity).
 *
 * Chen et al. 2017 §3.2 (and A. Chen's thesis, "Stellar boundary condition") apply g = -r_hat m g0 / r^2 to every
 * particle, g0 = 0.5 R* c^2, to hold the injected atmosphere in a layer of scale height h ~ v0^2 / 2 g0. In the GCA
 * pusher (coord_policy_spherical_gca) p[0] is u_par (along b = B/|B|, per unit mass) and p[1] the magnetic moment,
 * so only the component along B acts:
 *     d u_par = - g0 (b . r_hat) / r^2 dt = - g0 (B_r / |B|) / r^2 dt,
 * the same for every species (the force is m g). The pusher's Lorentz factor Gamma = kappa sqrt(1 + u_par^2) (mu = 0)
 * is updated consistently: Gamma_new^2 = Gamma^2 + kappa^2 (u_new^2 - u^2), kappa^2 = Gamma^2 / (1 + u^2).
 * (ptc_physics_policy_gravity_r in main.cpp subtracts g dt from p[0] with no 1/r^2 and no projection — written for a
 * radial momentum, wrong for GCA; it was never registered.)
 * Config key gravity_gca (g0, code units; default 0 = no gravity, the policy returns at once).
 * Called by ptc_updater right after the coordinate-policy push (ptc_updater_impl.hpp, phys_policy(...)).
 */
#pragma once

#include "core/cuda_control.h"
#include "core/grid.hpp"
#include "core/math.hpp"
#include "framework/environment.h"
#include "systems/grid_sph.hpp"
#include "utils/logger.h"
#include "utils/vec.hpp"

namespace Aperture {

template <typename Conf>
class ptc_physics_policy_gravity_gca {
 public:
  using value_t = typename Conf::value_t;

  void init() {
    sim_env().params().get_value("gravity_gca", m_g);
    Logger::print_info("gravity_gca = {} (GCA gravity along B, g0/r^2; 0 = off)", m_g);
  }

  template <typename PtcContext, typename IntT>
  HD_INLINE void operator()(const Grid<Conf::dim, value_t>& grid,
                            PtcContext& context,
                            const vec_t<IntT, Conf::dim>& pos,
                            value_t dt) const {
    if (m_g == 0.0f) return;
    // Called after the push: pos is the NEW cell, so pair it with the new fractional position new_x (2026-12-11
    // review of PR #22: context.x is the old one, which put r off by up to a cell).
    value_t r = grid_sph_t<Conf>::radius(grid.coord(0, pos[0], context.new_x[0]));
    value_t Bm = math::sqrt(context.B[0] * context.B[0] + context.B[1] * context.B[1] +
                            context.B[2] * context.B[2]);
    if (!(Bm > 0.0f)) return;
    value_t u = context.p[0];
    value_t u_new = u - m_g * (context.B[0] / Bm) / (r * r) * dt;
    value_t k2 = context.gamma * context.gamma / (1.0f + u * u);
    value_t g2 = context.gamma * context.gamma + k2 * (u_new * u_new - u * u);
    context.p[0] = u_new;
    context.gamma = math::sqrt(g2 > 1.0f ? g2 : value_t(1.0f));
  }

 private:
  value_t m_g = 0.0f;
};

}  // namespace Aperture
