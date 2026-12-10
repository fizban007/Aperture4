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

#ifndef _RADIATIVE_TRANSFER_IMPL_H_
#define _RADIATIVE_TRANSFER_IMPL_H_

#include "radiative_transfer.h"

namespace Aperture {

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
radiative_transfer<Conf, ExecPolicy, CoordPolicy, RadiationPolicy>::
    radiative_transfer(const grid_t<Conf>& grid,
                       const domain_comm<Conf, ExecPolicy>* comm)
    : m_grid(grid), m_comm(comm) {
  if (comm != nullptr) {
    m_track_rank = comm->rank();
    m_track_rank <<= 32;
  }

  m_coord_policy = std::make_unique<CoordPolicy<Conf>>(grid);
  m_rad_policy = std::make_unique<RadiationPolicy<Conf>>(grid);
}

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
radiative_transfer<Conf, ExecPolicy, CoordPolicy,
                   RadiationPolicy>::~radiative_transfer() = default;

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
void
radiative_transfer<Conf, ExecPolicy, CoordPolicy, RadiationPolicy>::init() {
  sim_env().params().get_value("fld_output_interval", m_data_interval);
  sim_env().params().get_value("sort_interval", m_sort_interval);
  sim_env().params().get_value("ph_per_scatter", m_ph_per_scatter);
  sim_env().params().get_value("tracked_fraction", m_tracked_fraction);
  sim_env().params().get_value("emit_photons", m_emit_photons);
  sim_env().params().get_value("produce_pairs", m_produce_pairs);

  sim_env().get_data("particles", ptc);
  sim_env().get_data("rng_states", rng_states);

  m_rad_policy->init();
}

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
void
radiative_transfer<Conf, ExecPolicy, CoordPolicy,
                   RadiationPolicy>::register_data_components() {
  size_t max_ph_num = 10000;
  sim_env().params().get_value("max_ph_num", max_ph_num);
  int segment_size = max_ph_num;
  sim_env().params().get_value("ph_segment_size", segment_size);

  ph = sim_env().template register_data<photon_data_t>(
      "photons", max_ph_num, ExecPolicy<Conf>::data_mem_type());
  ph->include_in_snapshot(true);
  if (segment_size > max_ph_num) segment_size = max_ph_num;
  ph->set_segment_size(segment_size);

  rho_ph = sim_env().template register_data<scalar_field<Conf>>(
      "Rho_ph", this->m_grid, field_type::vert_centered,
      ExecPolicy<Conf>::data_mem_type());
  rho_ph->include_in_snapshot(true);
  photon_produced = sim_env().template register_data<scalar_field<Conf>>(
      "photon_produced", this->m_grid, field_type::vert_centered,
      ExecPolicy<Conf>::data_mem_type());
  pair_produced = sim_env().template register_data<scalar_field<Conf>>(
      "pair_produced", this->m_grid, field_type::vert_centered,
      ExecPolicy<Conf>::data_mem_type());
  photon_produced->reset_after_output(true);
  pair_produced->reset_after_output(true);

  extent_t<Conf::dim> domain_ext;
  domain_ext.set(1);
  if (m_comm != nullptr) {
    for (int i = 0; i < Conf::dim; i++) {
      domain_ext[i] = m_comm->domain_info().mpi_dims[i];
    }
  }
  ph_number = sim_env().register_data<multi_array_data<uint32_t, Conf::dim>>(
      "ph_number", domain_ext, MemType::host_only);
}

// 2026-11-09 (code_changes/2026-11-09_compression-switch): optional per-step host hook. A radiation scheme that has
// begin_step(double time, double dt, uint32_t step) gets it called at the start of every update; schemes without it
// are untouched (overload resolution picks the no-op).
namespace rt_detail {
template <typename P>
auto
call_begin_step(P& p, double time, double dt, uint32_t step, int)
    -> decltype(p.begin_step(time, dt, step), void()) {
  p.begin_step(time, dt, step);
}
template <typename P>
void
call_begin_step(P&, double, double, uint32_t, long) {}
}  // namespace rt_detail

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
void
radiative_transfer<Conf, ExecPolicy, CoordPolicy, RadiationPolicy>::update(
    double dt, uint32_t step) {
  rt_detail::call_begin_step(*m_rad_policy, sim_env().get_time(), dt, step, 0);
  if (m_emit_photons) {
    emit_photons(dt);
    Logger::print_detail("Emitted photons!");
  }
  if (m_produce_pairs) {
    create_pairs(dt);
    Logger::print_detail("Created Pairs!");
  }

  // The exporter gathers this sparse map only when it writes it. A gather
  // replaces the root's host buffer, so discard old remote entries before
  // contributing the next sample.
  if (m_comm != nullptr && m_comm->size() > 1) {
    if (m_comm->is_root()) ph_number->assign_host(0);
    const index_t<Conf::dim> pos(m_comm->domain_info().mpi_coord);
    ph_number->at(pos) = ph->number();
  } else {
    (*ph_number)[0] = ph->number();
  }
}

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
void
radiative_transfer<Conf, ExecPolicy, CoordPolicy,
                   RadiationPolicy>::emit_photons(value_t dt) {
  auto ptc_num = ptc->number();
  if (ptc_num == 0) return;
  // Have to define these variables in this scope in order to capture them in a
  // lambda function
  auto ph_num = ph->number();
  int ph_per_scatter = m_ph_per_scatter;
  auto tracked_fraction = m_tracked_fraction;
  auto track_rank = m_track_rank;

  // Define a variable to hold the moving position in the photon array where we
  // insert new photons
  auto& pos = m_created;
  pos[0] = 0;
  pos.copy_to_device();

  // Logger::print_info("Before photon emission");

  // Loop over the particle array to test photon emission and produce photons
  ExecPolicy<Conf>::launch(
      [ptc_num, ph_num, ph_per_scatter, tracked_fraction, track_rank,
       dt] LAMBDA(auto ptc, auto ph, auto ph_pos, auto ph_id, auto ph_produced,
                  auto states, auto rad_policy) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);

        ExecPolicy<Conf>::loop(0, ptc_num, [&] LAMBDA(auto n) {
          auto cell = ptc.cell[n];
          if (cell == empty_cell) return;

          auto idx = typename Conf::idx_t(cell, ext);
          auto pos = get_pos(idx, ext);

          if (!grid.is_in_bound(pos)) return;
          auto flag = ptc.flag[n];
          int sp = get_ptc_type(flag);
          if (sp == (int)PtcType::ion) return;

          size_t ph_offset = rad_policy.emit_photon(
              grid, ext, ptc, n, ph, ph_num, ph_pos, rng.m_local_state, dt);

          if (ph_offset != 0) {
            auto w = ptc.weight[n];

            atomic_add(&ph_produced[idx], w * ph_per_scatter);

            for (int i = 0; i < ph_per_scatter; i++) {
              // Set the photon to be tracked according to the given ratio
              float u = rng.template uniform<float>();
              if (u < tracked_fraction) {
                ph.flag[ph_offset + i] = flag_or(PhFlag::tracked);
                ph.id[ph_offset + i] = track_rank + atomic_add(ph_id, 1);
              }
            }
          }
        });
        // ptc, ph, ph_pos, ph_id, ph_produced, rad_policy);
      },
      ptc, ph, pos, ph->ptc_id(), photon_produced, rng_states, *m_rad_policy);
  pos.copy_to_host();  // Blocking readback on the producer stream (host policy is synchronous).
  ph->add_num(pos[0]);

  Logger::print_info("{} photons are produced!", pos[0]);
  Logger::print_detail_all("{} photons are produced!", pos[0]);
}

template <class Conf, template <class> class ExecPolicy,
          template <class> class CoordPolicy,
          template <class> class RadiationPolicy>
void
radiative_transfer<Conf, ExecPolicy, CoordPolicy,
                   RadiationPolicy>::create_pairs(value_t dt) {
  auto ph_num = ph->number();
  if (ph_num == 0) return;

  // Have to define these variables in this scope in order to capture them in a
  // lambda function
  auto ptc_num = ptc->number();
  auto tracked_fraction = m_tracked_fraction;
  auto track_rank = m_track_rank;

  // Define a variable to hold the moving position in the photon array where we
  // insert new photons. Using a 1-slot buffer for easy memory management
  auto& pos = m_created;
  pos[0] = 0;
  pos.copy_to_device();
  // Loop over the photons array to test pair production and create the pairs in
  // the particle array
  ExecPolicy<Conf>::launch(
      [ptc_num, ph_num, tracked_fraction, track_rank, dt] LAMBDA(
          auto ph, auto ptc, auto ptc_pos, auto ptc_id, auto pair_produced,
          auto states, auto rad_policy) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        rng_t<typename ExecPolicy<Conf>::exec_tag> rng(states);

        ExecPolicy<Conf>::loop(0, ph_num, [&] LAMBDA(auto n) {
          auto cell = ph.cell[n];
          if (cell == empty_cell) return;

          auto idx = typename Conf::idx_t(cell, ext);
          auto pos = get_pos(idx, ext);

          if (!grid.is_in_bound(pos)) return;

          size_t ptc_offset = rad_policy.produce_pair(
              grid, ext, ph, n, ptc, ptc_num, ptc_pos, rng.m_local_state, dt);

          // if (rad_policy.check_produce_pair(ph, n, rng)) {
          if (ptc_offset != 0) {
            auto w = ph.weight[n];

            atomic_add(&pair_produced[idx], 2.0f * w);

            // Set the photon cell to empty (delete the photon)
            ph.cell[n] = empty_cell;

            // Set the photon to be tracked according to the given ratio
            float u = rng.template uniform<float>();
            if (u < tracked_fraction) {
              set_flag(ptc.flag[ptc_offset], PtcFlag::tracked);
              set_flag(ptc.flag[ptc_offset + 1], PtcFlag::tracked);
              ptc.id[ptc_offset] = track_rank + atomic_add(ptc_id, 1);
              ptc.id[ptc_offset + 1] = track_rank + atomic_add(ptc_id, 1);
            }
          }
        });
        // ph, ptc, ptc_pos, ptc_id, pair_produced, rad_policy);
      },
      ph, ptc, pos, ptc->ptc_id(), pair_produced, rng_states, *m_rad_policy);
  pos.copy_to_host();  // Blocking readback on the producer stream (host policy is synchronous).
  ptc->add_num(pos[0]);

  Logger::print_info("{} particles are created!", pos[0]);
  Logger::print_detail_all("{} particles are created!", pos[0]);
}

}  // namespace Aperture

#endif  // _RADIATIVE_TRANSFER_IMPL_H_
