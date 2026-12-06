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

#pragma once

#include "data/fields.h"
#include "data/particle_data.h"
// #include "data/curand_states.h"
#include "data/data_array.hpp"
#include "data/rng_states.h"
#include "framework/system.h"
#include "systems/grid_ks.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "utils/nonown_ptr.hpp"

namespace Aperture {

template <typename Conf>
class bh_injector : public system_t {
 public:
  using value_t = typename Conf::value_t;
  static std::string name() { return "bh_injector"; }

  bh_injector(const grid_ks_t<Conf>& grid) : m_grid(grid) {}
  void set_radial_ownership(int first, int end) {
    m_first = first;
    m_end = end;
  }
  // The fine side samples the shared source footprint when the neighboring
  // coarse density is fresh. Account for its longer physical rate interval.
  void set_coarse_source_collar(int first, int cadence) {
    m_coarse_first = first;
    m_coarse_period = cadence;
  }
  virtual ~bh_injector() {}

  void init() override;
  void update(double dt, uint32_t step) override;
  void register_data_components() override;

 private:
  using policy = exec_policy_dynamic<Conf>;
  const grid_ks_t<Conf>& m_grid;
  int m_first = 0, m_end = std::numeric_limits<int>::max();
  int m_coarse_first = std::numeric_limits<int>::max(), m_coarse_period = 1;
  double m_inj_start_time = 250.0;
  value_t m_r_min_factor = 1.02, m_r_max = 3.5;
  value_t m_inj_thr = 0, m_sigma_thr = 20, m_density_floor = 0;
  value_t m_inj_rate = 0, m_inj_prob = 1, m_tracked_fraction = 0;
  double m_kT_par = 0;  // k_B T_parallel / (m_e c^2)
  int m_pairs_per_cell = 1;
  int64_t m_floor_pairs_per_cell = 0;  // Mass quanta per local target; 0 fills the deficit.
  uint32_t m_rho_interval = 1;
  value_t m_e, m_theta_lo, m_theta_hi;
  vec_t<value_t, max_ptc_types> m_mass_per_charge;

  multi_array<uint32_t, Conf::dim> m_num_per_cell, m_cum_num_per_cell;
  typename Conf::multi_array_t m_delta_n_per_cell;
#ifdef GPU_ENABLED
  buffer<unsigned char> m_scan_tmp;
#endif
  nonown_ptr<rng_states_t<typename policy::exec_tag>> m_rng_states;
  nonown_ptr<particle_data_t> ptc;
  nonown_ptr<vector_field<Conf>> B, D;
  nonown_ptr<scalar_field<Conf>> pair_injected;
  data_array<scalar_field<Conf>> Rho;

};

template <typename Conf>
class bh_density_floor_injector : public system_t {
 public:
  using value_t = typename Conf::value_t;
  static std::string name() { return "bh_density_floor_injector"; }

  bh_density_floor_injector(const grid_ks_t<Conf>& grid) : m_grid(grid) {}
  virtual ~bh_density_floor_injector() {}

  void init() override;
  void update(double dt, uint32_t step) override;
  void register_data_components() override;

 private:
  value_t m_target_dens, m_qe, m_sigma, m_bp;
  value_t m_r_pml, m_kT, m_ppc;
  const grid_ks_t<Conf>& m_grid;
  multi_array<int, Conf::dim> m_num_per_cell;
  // multi_array<int, Conf::dim> m_cum_num_per_cell;

  // curand_states_t* m_rand_states;
  using exec_tag = typename exec_policy_dynamic<Conf>::exec_tag;
  nonown_ptr<rng_states_t<exec_tag>> m_rng_states;
  nonown_ptr<particle_data_t> ptc;
  // nonown_ptr<vector_field<Conf>> B, D;
  // nonown_ptr<scalar_field<Conf>> DdotB, Bmag, pair_injected;
  nonown_ptr<scalar_field<Conf>> pair_injected;
  // std::vector<const scalar_field<Conf>*> Rho;
  data_array<scalar_field<Conf>> Rho;

  using rho_ptrs_t = buffer<typename Conf::ndptr_const_t>;
  rho_ptrs_t m_rho_ptrs;
};

}  // namespace Aperture
