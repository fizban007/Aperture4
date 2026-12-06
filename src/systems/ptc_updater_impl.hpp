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

#include "systems/helpers/particle_params.hpp"
#include "systems/helpers/ks_subcycle.hpp"

#include "data/rng_states.h"
#include "framework/environment.h"
#include "systems/helpers/filter_field.hpp"
#include "systems/helpers/ptc_update_helper.hpp"
#include "systems/ptc_updater.h"
#include "utils/interpolation.hpp"
#include "utils/range.hpp"
#include "utils/timer.h"
#include "utils/type_traits.hpp"

namespace Aperture {

template <class Conf>
class coord_policy_gr_ks_sph;

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::ptc_updater(
    const grid_t<Conf> &grid)
    : m_grid(grid) {
  sim_env().params().get_value("fld_output_interval", m_data_interval);
  m_rho_interval = charge_deposit_interval(m_data_interval);

  sim_env().params().get_value("sort_interval", m_sort_interval);
  sim_env().params().get_value("current_smoothing", m_filter_times);
  init_charge_mass();

  // Allocate the tmp array for current filtering
  m_tmpj.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
  m_tmpj.resize(m_grid.extent());
  // Filtering copies the whole scratch array back, including exterior guard
  // cells outside every component's stencil. Checkpoints store those cells.
  m_tmpj.assign(typename ExecPolicy<Conf>::exec_tag{}, value_t(0));

  ExecPolicy<Conf>::set_grid(m_grid);

  m_coord_policy = std::make_unique<CoordPolicy<Conf>>(grid);
  m_phys_policy = std::make_unique<PhysicsPolicy<Conf>>();
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::ptc_updater(
    const grid_t<Conf> &grid, const domain_comm<Conf, ExecPolicy> *comm)
    : ptc_updater(grid) {
  m_comm = comm;
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::~ptc_updater() =
    default;

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::init_charge_mass() {
  init_species_charge_mass(m_charges, m_masses);
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::init() {
  sim_env().get_data_optional("photons", ph);
  sim_env().get_data_optional("Rho_ph", rho_ph);

  if constexpr (Conf::dim == 2 &&
                std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>) {
    bool coarse = false;
    sim_env().params().get_value("ks_subcycle_orbits", coarse);
    if (coarse) {
      if (!sim_env().params().get_as<bool>("ks_subcycle", false))
        throw std::invalid_argument("ks_subcycle_orbits requires ks_subcycle");
      if (ph != nullptr || !std::is_same_v<PhysicsPolicy<Conf>, ptc_physics_policy_empty<Conf>>)
        throw std::invalid_argument("coarse KS orbits require radiation off and empty particle physics");
#ifdef PARA_PERP
      throw std::invalid_argument("coarse KS orbits do not support PARA_PERP work diagnostics");
#endif
      auto schedule = ks_subcycle_grid(m_grid);
      m_orbit_face = schedule.face;
      m_orbit_ratio = schedule.ratio;
      // Bound the whole proposed orbit before its endpoint field gather.
      // Exterior KS causal speeds satisfy |dr/dt| < 2 and |dtheta/dt| < 1/r.
      const double h = sim_env().params().get_as<double>("dt", 0.01);
      if (m_orbit_ratio > 1 && (schedule.radius < 2 ||
          2*h*m_orbit_ratio >= schedule.radius * std::min(m_grid.delta[0], m_grid.delta[1])))
        throw std::invalid_argument("coarse KS particle step exceeds the one-cell orbit limit");
      m_endpoints.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
    }
  }

  m_coord_policy->init();
  m_phys_policy->init();
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy,
            PhysicsPolicy>::register_data_components() {
  size_t max_ptc_num = 10000;
  sim_env().params().get_value("max_ptc_num", max_ptc_num);
  int segment_size = max_ptc_num;
  sim_env().params().get_value("ptc_segment_size", segment_size);

  ptc = sim_env().register_data<particle_data_t>(
      "particles", max_ptc_num, ExecPolicy<Conf>::tmp_mem_type());
  ptc->include_in_snapshot(true);
  if (segment_size > max_ptc_num) segment_size = max_ptc_num;
  ptc->set_segment_size(segment_size);

  E = sim_env().register_data<vector_field<Conf>>(
      "E", m_grid, field_type::edge_centered,
      ExecPolicy<Conf>::data_mem_type());
  // E->include_in_snapshot(true);
  B = sim_env().register_data<vector_field<Conf>>(
      "B", m_grid, field_type::face_centered,
      ExecPolicy<Conf>::data_mem_type());
  // B->include_in_snapshot(true);
  J = sim_env().register_data<vector_field<Conf>>(
      "J", m_grid, field_type::edge_centered,
      ExecPolicy<Conf>::data_mem_type());
  J->include_in_snapshot(true);

  rho_total = sim_env().register_data<scalar_field<Conf>>(
    "Rho_total", m_grid, field_type::vert_centered,
    ExecPolicy<Conf>::data_mem_type());
  // rho_total->include_in_snapshot(true);

  sim_env().params().get_value("num_species", m_num_species);
  if (m_num_species > max_ptc_types) {
    Logger::print_err("Too many species of particles requested! Aborting");
    throw std::runtime_error("too many species");
  }

  Rho.resize(m_num_species);
  for (int i = 0; i < m_num_species; i++) {
    Rho.set(i,
            sim_env().register_data<scalar_field<Conf>>(
                std::string("Rho_") + ptc_type_name(i), m_grid,
                field_type::vert_centered, ExecPolicy<Conf>::data_mem_type()));
    Rho[i]->include_in_snapshot(true);
  }
  Rho.copy_to_device();

  size_t seed = default_random_seed;
  sim_env().params().get_value("random_seed", seed);
  rng_states =
      sim_env()
          .register_data<rng_states_t<typename ExecPolicy<Conf>::exec_tag>>(
              "rng_states", seed);
  rng_states->skip_output(true);
  rng_states->include_in_snapshot(true);

  extent_t<Conf::dim> domain_ext;
  domain_ext.set(1);
  if (m_comm != nullptr) {
    for (int i = 0; i < Conf::dim; i++) {
      domain_ext[i] = m_comm->domain_info().mpi_dims[i];
    }
  }
  ptc_number = sim_env().register_data<multi_array_data<uint32_t, Conf::dim>>(
      "ptc_number", domain_ext, MemType::host_only);
  ptc_number->gather_to_root = false;
}

CREATE_MEMBER_FUNC_CALL(update);
CREATE_MEMBER_FUNC_CALL(clear_excluded_ptc);

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
auto
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::deposited_fields(
    bool include_charge) ->
    typename domain_comm<Conf, ExecPolicy>::guard_fields {
  typename domain_comm<Conf, ExecPolicy>::guard_fields fields(*J);
  if (include_charge) {
    fields.append(*rho_total);
    for (int sp = 0; sp < Rho.size(); ++sp) fields.append(*Rho[sp]);
  }
  return fields;
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::update(
    double dt, uint32_t step) {
  Logger::print_detail("Updating {} particles", ptc->number());
  // timer::stamp();
  push_particles(dt, step, 0, ptc->number());
  // Optional host policy callbacks may inspect the completed push.
  if constexpr (traits::has_update<CoordPolicy<Conf>, void(ExecPolicy<Conf>)>::value ||
                traits::has_update<PhysicsPolicy<Conf>, void(ExecPolicy<Conf>)>::value)
    ExecPolicy<Conf>::sync_stream();
  // timer::show_duration_since_stamp("update", "ms");

  // if (traits::has_update<CoordPolicy<Conf>,
  //                        void(const ExecPolicy<Conf> &)>::value) {
  //   m_coord_policy->update(ExecPolicy<Conf>{});
  // }
  // if (traits::has_update<PhysicsPolicy<Conf>,
  //                        void(const ExecPolicy<Conf> &)>::value) {
  //   m_phys_policy->update(ExecPolicy<Conf>{});
  // }
  traits::call_update_if_exists(*m_coord_policy, ExecPolicy<Conf>{});
  traits::call_update_if_exists(*m_phys_policy, ExecPolicy<Conf>{});

  // timer::stamp();
  const bool deposit_rho = step % m_rho_interval == 0;
  // The KS photon geodesic reads only the metric and its own particles.
  // Its density can therefore travel with the freshly deposited charges.
  const bool group_photons =
      Conf::dim == 2 &&
      std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>> &&
      ph != nullptr && deposit_rho && m_comm && m_comm->size() > 1;
  if (group_photons) update_photons(dt, step);
  if (m_comm) {
    auto fields = deposited_fields(deposit_rho);
    if (group_photons) fields.append(*rho_ph);
    m_comm->send_add_guard_cells_on_stream(fields);
    m_comm->send_guard_cells_on_stream(fields);
  }
  // timer::show_duration_since_stamp("commJRho", "ms");

  // timer::stamp();
  filter_current(m_filter_times, step);
  // timer::show_duration_since_stamp("filter_current", "ms");
  Logger::print_detail("Finished filtering current");

  // Send particles
  // timer::stamp();
  if (m_comm != nullptr) {
    m_comm->send_particles(*ptc, m_grid);
  }
  // Incoming particles and the following kernels share the default stream.
  // timer::show_duration_since_stamp("send_particles", "ms");

  Logger::print_detail("Finished sending particles");

  // Also move photons if the data component exists
  if (ph != nullptr) {
    Logger::print_detail("Moving {} photons", ph->number());
    if (!group_photons) update_photons(dt, step);

    if (m_comm != nullptr) {
      m_comm->send_particles(*ph, m_grid);
    }
    if (m_comm && deposit_rho && !group_photons) {
      m_comm->send_add_guard_cells_on_stream(*rho_ph);
      m_comm->send_guard_cells_on_stream(*rho_ph);
    }
  }

  // Clear guard cells
  clear_guard_cells();

  Logger::print_detail("Finished clearing guard cells");

  // sort at the given interval. Turn off sorting if m_sort_interval is 0
  if (m_sort_interval > 0 && (step % m_sort_interval) == 0) {
    sort_particles();
    tally_ptc_number(*ptc);
    Logger::print_detail("Finished sorting");
    if (ph != nullptr) {
      tally_ptc_number(*ph);
    }
  }
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::push_particles(
    value_t dt, uint32_t step, size_t begin, size_t end) {
  if constexpr (Conf::dim == 2 &&
                std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>) {
    if (m_orbit_ratio > 1) {
      if (begin != 0 || end != ptc->number())
        throw std::invalid_argument("coarse KS orbits require a whole-pool update");
      if (step % m_orbit_ratio == 0) {
        // A sort permutes slot numbers. Use fine orbits throughout any macro
        // interval that has a sort before its final deposit.
        auto until_sort = m_sort_interval ? (m_sort_interval - step % m_sort_interval) %
                                               m_sort_interval : unsigned(m_orbit_ratio);
        m_endpoint_slots = until_sort < unsigned(m_orbit_ratio - 1) ? 0 : end;
        if (m_endpoint_slots > m_endpoints.size())
          m_endpoints.resize(std::min(ptc->size(), m_endpoint_slots + m_endpoint_slots/8));
      }
      if (m_endpoint_slots)
        return push_particles_impl<true>(dt, step, begin, end);
    }
  }
  push_particles_impl<false>(dt, step, begin, end);
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy, template <class> class PhysicsPolicy>
template <bool CoarseOrbits>
void ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::push_particles_impl(
    value_t dt, uint32_t step, size_t begin, size_t end) {
  J->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  rho_total->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  for (int i = 0; i < Rho.size(); i++) {
    Rho[i]->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  }

  if (begin >= end) return;
  int rho_interval = m_rho_interval;
  auto charges = m_charges;
  auto masses = m_masses;
  auto coord_policy = *m_coord_policy;
  auto phys_policy = *m_phys_policy;
  bool inner_excision = false;
  if constexpr (Conf::dim == 2 &&
                std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>)
    inner_excision = coord_policy.inner_excision() &&
                     (!m_comm || m_comm->domain_info().is_boundary[0]);
  bool deposit_rho = (step % rho_interval == 0);

  const int ratio = m_orbit_ratio, phase = CoarseOrbits ? step % ratio : 0;
  const int split = m_orbit_face;
  const size_t slots = m_endpoint_slots;
  auto paths = m_endpoints.data();

  // timer::stamp("ptc");
  // Main particle update loop
  ExecPolicy<Conf>::launch(
      [begin, end, dt, phase, ratio, split, slots, paths, deposit_rho, inner_excision, charges, masses, coord_policy,
       phys_policy] LAMBDA(auto ptc, auto E, auto B, auto J, auto Rho,
                           auto rho_total, auto states) {
        auto &grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);
        auto interp = interpolator<typename Conf::spline_t, Conf::dim>{};
        // auto interp = interp_t<1, Conf::dim>{};
        ExecPolicy<Conf>::loop(begin, end, [&] LAMBDA(auto n) {
          ptc_context<Conf::dim, int32_t, uint32_t, value_t> context;
          context.cell = ptc.cell[n];
          if constexpr (CoarseOrbits)
            if (n < slots && phase == 0) paths[n].cell = empty_cell;
          if (context.cell == empty_cell) return;

          typename Conf::idx_t idx = Conf::idx(context.cell, ext);

          context.x = vec_t<value_t, 3>(ptc.x1[n], ptc.x2[n], ptc.x3[n]);
          context.p = vec_t<value_t, 3>(ptc.p1[n], ptc.p2[n], ptc.p3[n]);
          context.gamma = ptc.E[n];

          context.flag = ptc.flag[n];
          context.sp = get_ptc_type(context.flag);
          context.weight = charges[context.sp] * ptc.weight[n];
          context.q = charges[context.sp];
          context.m = masses[context.sp];
          context.local_state = &rng.m_local_state;
          context.aux1 = ptc.aux1[n];  // Auxiliary variable, can be used for
                                       // different quantities

          auto pos = get_pos(idx, ext);
          auto advance = [&] LAMBDA(value_t interval) {
            context.E[0] = interp(context.x, E[0], idx, ext, stagger_t(0b110));
            context.E[1] = interp(context.x, E[1], idx, ext, stagger_t(0b101));
            context.E[2] = interp(context.x, E[2], idx, ext, stagger_t(0b011));
            context.B[0] = interp(context.x, B[0], idx, ext, stagger_t(0b001));
            context.B[1] = interp(context.x, B[1], idx, ext, stagger_t(0b010));
            context.B[2] = interp(context.x, B[2], idx, ext, stagger_t(0b100));
            coord_policy.update_ptc(grid, ext, context, pos, interval);
          };
          if constexpr (CoarseOrbits) {
            // The three-cell fine collar protects the split, both axes and
            // rank boundaries. Newly appended particles always move on h.
            if (n < slots && phase == 0) {
              if (pos[0] >= split + 3 && pos[0] >= int(grid.guard[0]) + 3 &&
                  pos[0] < int(grid.guard[0] + grid.N[0]) - 3 &&
                  pos[1] >= int(grid.guard[1]) + 3 &&
                  pos[1] < int(grid.guard[1] + grid.N[1]) - 3) {
                const auto p0 = context.p;
                advance(ratio * dt);
                paths[n] = {uint32_t(Conf::idx(pos, ext).linear), context.new_x, context.p};
                context.p = p0;
                pos = get_pos(idx, ext);
              }
            }
            if (n < slots && paths[n].cell != empty_cell) {
              auto goal = get_pos(Conf::idx(paths[n].cell, ext), ext);
              int ticks = ratio - phase;
              const auto& path = paths[n];
              for (int k = 0; k < 2; ++k) {
                int dc = goal[k] - pos[k];
                if (ticks == 1) {
                  context.new_x[k] = path.x[k];
                  context.dc[k] = dc;
                } else {
                  value_t x = context.x[k] + (dc + (path.x[k] - context.x[k])) / ticks;
                  context.dc[k] = int(std::floor(x));
                  context.new_x[k] = x - context.dc[k];
                }
                pos[k] += context.dc[k];
              }
              context.new_x[2] = ticks == 1 ? path.x[2] :
                  context.x[2] + (path.x[2] - context.x[2])/ticks;
              for (int k = 0; k < 3; ++k)
                context.p[k] = ticks == 1 ? path.p[k] :
                    context.p[k] + (path.p[k] - context.p[k])/ticks;
              context.gamma = coord_policy.orbit_energy(grid, context, pos);
            } else {
              advance(dt);
            }
          } else {
            advance(dt);
          }
          phys_policy(grid, context, pos, dt);

#ifdef PARA_PERP
          // Compute the parallel and perpendicular components of the EdotV work
          // done by the electric field
          value_t Emag = math::sqrt(context.E[0]*context.E[0] + context.E[1]*context.E[1] + context.E[2]*context.E[2]);
          value_t Bmag = math::sqrt(context.B[0]*context.B[0] + context.B[1]*context.B[1] + context.B[2]*context.B[2]);
          if (Bmag > 0.0f && Emag > 0.0f) {
            value_t EdotB = context.E[0]*context.B[0] + context.E[1]*context.B[1] + context.E[2]*context.B[2];
            value_t Epara1 = EdotB * context.B[0] / Bmag / Bmag;
            value_t Epara2 = EdotB * context.B[1] / Bmag / Bmag;
            value_t Epara3 = EdotB * context.B[2] / Bmag / Bmag;
            value_t Eperp1 = context.E[0] - Epara1;
            value_t Eperp2 = context.E[1] - Epara2;
            value_t Eperp3 = context.E[2] - Epara3;
            // value_t p1 = 0.5f * (context.p[0] + ptc.p1[n]);
            // value_t p2 = 0.5f * (context.p[1] + ptc.p2[n]);
            // value_t p3 = 0.5f * (context.p[2] + ptc.p3[n]);
            value_t p1 = ptc.p1[n];
            value_t p2 = ptc.p2[n];
            value_t p3 = ptc.p3[n];
            value_t gamma = ptc.E[n];
            // value_t gamma = math::sqrt(1.0 + p1*p1 + p2*p2 + p3*p3);

            ptc.work_para[n] += dt * context.q * (Epara1 * p1 +
                                                  Epara2 * p2 +
                                                  Epara3 * p3) / gamma;
            ptc.work_perp[n] += dt * context.q * (Eperp1 * p1 +
                                                  Eperp2 * p2 +
                                                  Eperp3 * p3) / gamma;

            // Need to compute curvature drift
            // value_t w_E_1 = (context.E[1] * context.B[2] - context.E[2] * context.B[1]) / (Emag*Emag + Bmag*Bmag);
            // value_t w_E_2 = (context.E[2] * context.B[0] - context.E[0] * context.B[2]) / (Emag*Emag + Bmag*Bmag);
            // value_t w_E_3 = (context.E[0] * context.B[1] - context.E[1] * context.B[0]) / (Emag*Emag + Bmag*Bmag);
            // value_t w_E_sqr = min(w_E_1*w_E_1 + w_E_2*w_E_2 + w_E_3*w_E_3, 0.25);
            // w_E_1 /= math::sqrt(w_E_sqr);
            // w_E_2 /= math::sqrt(w_E_sqr);
            // w_E_3 /= math::sqrt(w_E_sqr);
            // value_t w_E_factor = (1.0 - math::sqrt(1.0 - 4.0 * w_E_sqr)) / (2.0 * w_E_sqr);
            // w_E_sqr *= w_E_factor * w_E_factor;
            // value_t kappa_sqr = 1.0 / (1.0 - w_E_sqr);
            
            value_t delta = grid.delta[0] * 0.1;
            value_t b1 = context.B[0] / Bmag;
            value_t b2 = context.B[1] / Bmag;
            value_t b3 = context.B[2] / Bmag;
            value_t p_para = p1*b1 + p2*b2 + p3*b3;
            
            auto x_up = context.x;
            auto x_down = context.x;
            x_up[0] += delta * b1;
            x_up[1] += delta * b2;
            x_up[2] += delta * b3;
            x_down[0] -= delta * b1;
            x_down[1] -= delta * b2;
            x_down[2] -= delta * b3;
            value_t B1_up = interp(x_up, B[0], idx, ext, stagger_t(0b001));
            value_t B2_up = interp(x_up, B[1], idx, ext, stagger_t(0b010));
            value_t B3_up = interp(x_up, B[2], idx, ext, stagger_t(0b100));
            value_t B1_down = interp(x_down, B[0], idx, ext, stagger_t(0b001));
            value_t B2_down = interp(x_down, B[1], idx, ext, stagger_t(0b010));
            value_t B3_down = interp(x_down, B[2], idx, ext, stagger_t(0b100));
            value_t B_up = math::sqrt(B1_up*B1_up + B2_up*B2_up + B3_up*B3_up);
            value_t B_down = math::sqrt(B1_down*B1_down + B2_down*B2_down + B3_down*B3_down);
            
            value_t bDb1 = (B1_up/B_up - B1_down/B_down) / (2.0 * delta);
            value_t bDb2 = (B2_up/B_up - B2_down/B_down) / (2.0 * delta);
            value_t bDb3 = (B3_up/B_up - B3_down/B_down) / (2.0 * delta);
            value_t v_c1 = (b2 * bDb3 - b3 * bDb2);
            value_t v_c2 = (b3 * bDb1 - b1 * bDb3);
            value_t v_c3 = (b1 * bDb2 - b2 * bDb1);
            ptc.work_curv[n] += dt * context.q * (context.E[0] * v_c1 + context.E[1] * v_c2 + context.E[2] * v_c3)
                                * p_para * p_para / gamma / Bmag;

            // if (n == 0) {
            //   printf("Bmag is %f, Eperp is %f, Epara is %f, Emag is %f, EdotB is %f\n", Bmag, 
            //   math::sqrt(Eperp1*Eperp1 + Eperp2*Eperp2 + Eperp3*Eperp3),
            //   math::sqrt(Epara1*Epara1 + Epara2*Epara2 + Epara3*Epara3),
            //   Emag, EdotB);
            //   // ptc.work_perp[n], ptc.work_para[n]);
            // }
          }
#endif

          ptc.p1[n] = context.p[0];
          ptc.p2[n] = context.p[1];
          ptc.p3[n] = context.p[2];
          ptc.E[n] = context.gamma;

          const bool absorbed = inner_excision && pos[0] < int(grid.guard[0]);
          if (!check_flag(context.flag, PtcFlag::ignore_current) &&
              !check_flag(context.flag, PtcFlag::test_particle)) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__)
            constexpr bool skip_zero =
                Conf::dim == 2 && Conf::interp_order == 1 &&
                std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>;
#else
            constexpr bool skip_zero = false;
#endif
            deposit_t<Conf::dim, typename Conf::spline_t, skip_zero> deposit{};
            deposit(context, J, Rho, rho_total, idx, ext, dt, deposit_rho && !absorbed);
            if constexpr (Conf::dim == 2 &&
                          std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>) {
              if (absorbed)
                deposit.drain_inner_endpoint(context, J, Conf::idx(pos, ext),
                                             int(grid.guard[0]) - pos[0], dt);
            }
          }

          ptc.x1[n] = context.new_x[0];
          ptc.x2[n] = context.new_x[1];
          ptc.x3[n] = context.new_x[2];
          ptc.cell[n] = absorbed ? empty_cell : Conf::idx(pos, ext).linear;
          // ptc.cell[n] = context.cell + context.dc.dot(ext.strides());
        });
        // ptc, E, B, J, Rho, grid, phys_policy);
      },
      *ptc, *E, *B, *J, Rho, *rho_total, *rng_states);
  // timer::show_duration_since_stamp("ptc update loop", "ms", "ptc");

  // timer::stamp("process");
  coord_policy.template process_J_Rho<ExecPolicy<Conf>>(*J, Rho, *rho_total, dt,
                                                        deposit_rho);

  // timer::show_duration_since_stamp("ptc update process J rho", "ms",
  // "process");
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::update_particles(
    value_t dt, uint32_t step, size_t begin, size_t end) {
  push_particles(dt, step, begin, end);
  ExecPolicy<Conf>::sync_stream();  // Standalone timed API, including empty ranges.
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::update_particles(
    value_t dt, uint32_t step) {
  update_particles(dt, step, 0, ptc->number());
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::update_photons(
    value_t dt, uint32_t step) {
  auto num = ph->number();
  if (num == 0) return;
  int rho_interval = m_rho_interval;
  auto coord_policy = *m_coord_policy;
  bool deposit_rho = (step % rho_interval == 0);

  rho_ph->init_dev(typename ExecPolicy<Conf>::exec_tag{});

  // Photon movement loop
  ExecPolicy<Conf>::launch(
      [num, dt, rho_interval, deposit_rho, coord_policy] LAMBDA(auto ph,
                                                                auto Rho_ph) {
        auto &grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        ExecPolicy<Conf>::loop(0ul, num, [&] LAMBDA(auto n) {
          ph_context<Conf::dim, value_t> context;
          context.cell = ph.cell[n];
          if (context.cell == empty_cell) return;

          auto idx = Conf::idx(context.cell, ext);

          context.x = vec_t<value_t, 3>(ph.x1[n], ph.x2[n], ph.x3[n]);
          context.p = vec_t<value_t, 3>(ph.p1[n], ph.p2[n], ph.p3[n]);
          context.gamma = ph.E[n];

          context.flag = ph.flag[n];

          auto pos = get_pos(idx, ext);
          coord_policy.update_ph(grid, context, pos, dt);

          ph.p1[n] = context.p[0];
          ph.p2[n] = context.p[1];
          ph.p3[n] = context.p[2];
          // Photon enery should not change
          ph.E[n] = context.gamma;

          // auto idx_new = Conf::idx(pos + context.dc, ext);
          auto idx_new = Conf::idx(pos, ext);
          if (deposit_rho) {
            // Simple deposit, do not care about weight function
            atomic_add(&Rho_ph[idx_new], ph.weight[n]);
          }

          ph.x1[n] = context.new_x[0];
          ph.x2[n] = context.new_x[1];
          ph.x3[n] = context.new_x[2];
          ph.cell[n] = idx_new.linear;
          ph.path_left[n] -= dt;
        });
        // ph, Rho_ph, grid);
      },
      *ph, *rho_ph);
  ExecPolicy<Conf>::sync_stream();
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::clear_guard_cells() {
  auto num = ptc->number();
  ExecPolicy<Conf>::launch(
      [num] LAMBDA(auto ptc) {
        auto &grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        ExecPolicy<Conf>::loop(0, num, [&] LAMBDA(auto n) {
          auto cell = ptc.cell[n];
          if (cell == empty_cell) return;

          auto idx = Conf::idx(cell, ext);
          auto pos = get_pos(idx, ext);
          if (!grid.is_in_bound(pos)) ptc.cell[n] = empty_cell;
        });
        // grid, ptc);
      },
      *ptc);

  // Coord-policy-specific exclusion sweep (no-op unless the policy defines
  // clear_excluded_ptc). The 3D KS policy absorbs its half-cell theta buffer.
  traits::call_clear_excluded_ptc_if_exists(*m_coord_policy, ExecPolicy<Conf>{},
                                            *ptc);

  if (ph != nullptr && ph->number() > 0) {
    auto ph_num = ph->number();
    ExecPolicy<Conf>::launch(
        [ph_num] LAMBDA(auto ph) {
          auto &grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          ExecPolicy<Conf>::loop(0, ph_num, [&] LAMBDA(auto n) {
            auto cell = ph.cell[n];
            if (cell == empty_cell) return;

            auto idx = Conf::idx(cell, ext);
            auto pos = get_pos(idx, ext);
            if (!grid.is_in_bound(pos)) ph.cell[n] = empty_cell;
          });
          // grid, ph);
        },
        *ph);
    traits::call_clear_excluded_ptc_if_exists(*m_coord_policy,
                                              ExecPolicy<Conf>{}, *ph);
  }
  ExecPolicy<Conf>::sync_stream();  // Updater completion and standalone guard sweeps.
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::sort_particles() {
  // ptc->sort_by_cell(typename ExecPolicy<Conf>::exec_tag{},
  // m_grid.extent().size());
  ptc_sort_by_cell(typename ExecPolicy<Conf>::exec_tag{}, *ptc,
                   m_grid.extent().size());
  Logger::print_debug("Sorting complete, there are {} particles in the pool",
                     ptc->number());
  Logger::print_detail_all("There are {} particles in the pool", ptc->number());
  if (ph != nullptr) {
    // ph->sort_by_cell(typename ExecPolicy<Conf>::exec_tag{},
    // m_grid.extent().size());
    ptc_sort_by_cell(typename ExecPolicy<Conf>::exec_tag{}, *ph,
                     m_grid.extent().size());
    Logger::print_debug("Sorting complete, there are {} photons in the pool",
                       ph->number());
    Logger::print_detail_all("There are {} photons in the pool", ph->number());
  }
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
template <typename PtcType>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::tally_ptc_number(
    particles_base<PtcType> &ptc) {
  // Tally particle number of this rank and store it in ptc_number
  size_t total_num = 0, max_num = 0;
  if (m_comm != nullptr && m_comm->size() > 1) {
    extent_t<Conf::dim> domain_ext = ptc_number->extent();
    for (auto idx : range(Conf::begin(domain_ext), Conf::end(domain_ext))) {
      index_t<Conf::dim> pos = get_pos(idx, domain_ext);
      index_t<Conf::dim> mpi_coord(m_comm->domain_info().mpi_coord);
      if (mpi_coord == pos) {
        (*ptc_number)[idx] = ptc.number();
      } else {
        (*ptc_number)[idx] = 0;
      }
    }
    m_comm->gather_to_root(*ptc_number);
    for (auto idx : range(Conf::begin(domain_ext), Conf::end(domain_ext))) {
      if ((*ptc_number)[idx] > max_num) {
        max_num = (*ptc_number)[idx];
      }
      total_num += (*ptc_number)[idx];
    }
  } else {
    total_num = max_num = (*ptc_number)[0] = ptc.number();
  }
  if (std::is_same<PtcType, ptc_buffer>::value) {
    Logger::print_info("Total ptc number: {}, max ptc number on a rank: {}",
                        total_num, max_num);
  } else if (std::is_same<PtcType, ph_buffer>::value) {
    Logger::print_info("Total ph number: {}, max ph number on a rank: {}",
                        total_num, max_num);
  }
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::fill_multiplicity(
    int mult, value_t weight, value_t kT) {
  auto num = ptc->number();

  ExecPolicy<Conf>::launch(
      [num, mult, weight, kT] LAMBDA(auto ptc, auto states) {
        auto &grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);
        ExecPolicy<Conf>::loop(
            // 0, ext.size(),
            Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
              // auto idx = Conf::idx(n, ext);
              auto pos = get_pos(idx, ext);
              if (grid.is_in_bound(pos)) {
                for (int i = 0; i < mult; i++) {
                  uint32_t offset = num + idx.linear * mult * 2 + i * 2;

                  ptc.x1[offset] = ptc.x1[offset + 1] =
                      rng.template uniform<value_t>();
                  ptc.x2[offset] = ptc.x2[offset + 1] =
                      rng.template uniform<value_t>();
                  ptc.x3[offset] = ptc.x3[offset + 1] =
                      rng.template uniform<value_t>();
                  value_t x1 = CoordPolicy<Conf>::x1(
                      grid.template coord<0>(pos[0], ptc.x1[offset]));
                  value_t x2 = CoordPolicy<Conf>::x2(
                      grid.template coord<1>(pos[1], ptc.x2[offset]));
                  value_t x3 = CoordPolicy<Conf>::x3(
                      grid.template coord<2>(pos[2], ptc.x3[offset]));

                  auto p = rng.maxwell_juttner_3d(kT);
                  ptc.p1[offset] = p[0];
                  ptc.p2[offset] = p[1];
                  ptc.p3[offset] = p[2];
                  ptc.E[offset] = math::sqrt(1.0f + p.dot(p));
                  p = rng.maxwell_juttner_3d(kT);
                  ptc.p1[offset + 1] = p[0];
                  ptc.p2[offset + 1] = p[1];
                  ptc.p3[offset + 1] = p[2];
                  ptc.E[offset + 1] = math::sqrt(1.0f + p.dot(p));
                  ptc.cell[offset] = ptc.cell[offset + 1] = idx.linear;
                  ptc.weight[offset] = ptc.weight[offset + 1] =
                      weight * CoordPolicy<Conf>::weight_func(x1, x2, x3);
                  ptc.flag[offset] = set_ptc_type_flag(
                      flag_or(PtcFlag::primary), PtcType::electron);
                  ptc.flag[offset + 1] = set_ptc_type_flag(
                      flag_or(PtcFlag::primary), PtcType::positron);
                }
              }
            });
        // ptc, rng);
      },
      *ptc, *rng_states);
  ExecPolicy<Conf>::sync_stream();
  ptc->set_num(ptc->number() + 2 * mult * m_grid.extent().size());

  // ptc->sort_by_cell(typename ExecPolicy<Conf>::exec_tag{},
  // m_grid.extent().size());
  ptc_sort_by_cell(typename ExecPolicy<Conf>::exec_tag{}, *ptc,
                   m_grid.extent().size());
}

template <typename Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class PhysicsPolicy>
void
ptc_updater<Conf, ExecPolicy, CoordPolicy, PhysicsPolicy>::filter_current(
    int num_times, uint32_t step) {
  if (num_times <= 0) return;

  vec_t<bool, Conf::dim * 2> is_boundary;
  is_boundary.set(true);
  if (m_comm != nullptr) is_boundary = m_comm->domain_info().is_boundary;

  // rho fields are only deposited (and consumed) on rho_interval steps, so
  // they only need filtering then. J drives the field solver and is always
  // filtered.
  bool filter_rho = (step % m_rho_interval == 0);

  // With enough guard cells we can run two filter passes per guard-cell
  // exchange: the first pass of each pair uses extend = 1 to also fill one
  // guard ring on MPI-neighbor sides, giving the second pass valid stencil
  // inputs. Computing that ring reads one cell beyond it, and on the upper
  // side of a staggered dimension only guard - stagger rings exist past the
  // owned points, so batching requires guard >= extend + stagger + 1 = 3.
  int min_guard = m_grid.guard[0];
  for (int d = 1; d < Conf::dim; d++) {
    if ((int)m_grid.guard[d] < min_guard) min_guard = m_grid.guard[d];
  }
  int batch = (min_guard >= 3) ? 2 : 1;

  auto fields = deposited_fields(filter_rho);
  if constexpr (Conf::dim == 2 &&
                std::is_same_v<CoordPolicy<Conf>, coord_policy_gr_ks_sph<Conf>>) {
    const int count = filter_rho ? 4 + Rho.size() : 3;
    using exec_tag = typename ExecPolicy<Conf>::exec_tag;
    using planes_t = typename CoordPolicy<Conf>::filter_planes;
    planes_t ports{};
    std::array<typename Conf::multi_array_t*, planes_t::capacity> original{};
    while (m_filter_scratch.size() < count)
      m_filter_scratch.emplace_back(m_grid.extent(), ExecPolicy<Conf>::tmp_mem_type());
    for (int c = 0; c < count; ++c) {
      if (c < 3) {
        original[c] = &(*J)[c];
        ports.stagger[c] = J->stagger(c);
      } else {
        auto& field = c == 3 ? *rho_total : *Rho[c - 4];
        original[c] = &field[0];
        ports.stagger[c] = field.stagger();
      }
      ports.src[c] = adapt(exec_tag{}, *original[c]);
      ports.dst[c] = adapt(exec_tag{}, m_filter_scratch[c]);
    }

    typename domain_comm<Conf, ExecPolicy>::guard_fields scratch_guards(
        m_filter_scratch[0], m_grid);
    for (int c = 1; c < count; ++c) scratch_guards.append(m_filter_scratch[c]);
    for (int pass = 1; pass <= num_times; ++pass) {
      const bool exchange = pass % batch == 0 || pass == num_times;
      m_coord_policy->template filter_current_pass<ExecPolicy<Conf>>(
          ports, count, m_tmpj, is_boundary, exchange ? 0 : 1);
      if (m_comm && exchange)
        m_comm->send_guard_cells_on_stream(pass % 2 ? scratch_guards : fields);
      for (int c = 0; c < count; ++c) std::swap(ports.src[c], ports.dst[c]);
    }
    // Keep the public field allocations (and all cached pointers) stable.
    if (num_times % 2)
      for (int c = 0; c < count; ++c)
        original[c]->copy_from_on_stream(m_filter_scratch[c]);
    return;
  }
  for (int i = 0; i < num_times; i++) {
    bool do_exchange = ((i + 1) % batch == 0) || (i == num_times - 1);
    int extend = do_exchange ? 0 : 1;

    m_coord_policy->template filter_field<ExecPolicy<Conf>>(*J, m_tmpj,
                                                            is_boundary, extend);
    if (filter_rho) {
      m_coord_policy->template filter_field<ExecPolicy<Conf>>(
          *rho_total, m_tmpj, is_boundary, extend);
      for (int sp = 0; sp < m_num_species; sp++) {
        m_coord_policy->template filter_field<ExecPolicy<Conf>>(
            *Rho[sp], m_tmpj, is_boundary, extend);
      }
    }

    if (do_exchange && m_comm) m_comm->send_guard_cells_on_stream(fields);
  }
}

}  // namespace Aperture
