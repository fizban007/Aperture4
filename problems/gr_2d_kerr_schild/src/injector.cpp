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

#include "injector.h"
#include "framework/config.h"
#include "systems/helpers/particle_params.hpp"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include <numeric>
#if defined(HIP_ENABLED)
#include <hipcub/device/device_scan.hpp>
#elif defined(CUDA_ENABLED)
#include <cub/device/device_scan.cuh>
#endif

namespace Aperture {

#if defined(HIP_ENABLED)
using DeviceScan = hipcub::DeviceScan;
#elif defined(CUDA_ENABLED)
using DeviceScan = cub::DeviceScan;
#endif

template <typename Conf>
void
bh_injector<Conf>::register_data_components() {
  pair_injected = sim_env().register_data<scalar_field<Conf>>(
      "pair_injected", m_grid, field_type::cell_centered,
      policy::data_mem_type());
  pair_injected->reset_after_output(true);
}

template <typename Conf>
void
bh_injector<Conf>::init() {
  sim_env().get_data("E", D);  // Total contravariant D in the KS solver.
  sim_env().get_data("B", B);
  sim_env().get_data("particles", ptc);
  sim_env().get_data("rng_states", m_rng_states);

  auto& params = sim_env().params();
  params.get_value("fld_output_interval", m_rho_interval);
  m_rho_interval = charge_deposit_interval(m_rho_interval);
  params.get_value("inj_start_time", m_inj_start_time);
  params.get_value("inj_r_min_factor", m_r_min_factor);
  params.get_value("inj_r_max", m_r_max);
  params.get_value("inj_threshold", m_inj_thr);
  params.get_value("sigma_threshold", m_sigma_thr);
  params.get_value("inj_density_floor", m_density_floor);
  params.get_value("inj_rate", m_inj_rate);
  params.get_value("inj_prob", m_inj_prob);
  params.get_value("inj_pairs_per_cell", m_pairs_per_cell);
  params.get_value("tracked_fraction", m_tracked_fraction);
  if (!(m_inj_prob > 0 && m_inj_prob <= 1) || m_pairs_per_cell < 1)
    throw std::invalid_argument(
        "require 0 < inj_prob <= 1 and inj_pairs_per_cell >= 1");

  int species = 2;
  params.get_value("num_species", species);
  if (species < 2 || species > max_ptc_types)
    throw std::invalid_argument("bh_injector requires lepton species");
  vec_t<value_t, max_ptc_types> charges, masses;
  init_species_charge_mass(charges, masses);
  const auto qe = charges[int(PtcType::positron)];
  if (!(qe > 0))
    throw std::invalid_argument("bh_injector requires positive q_e");
  m_e = masses[int(PtcType::electron)];
  Rho.resize(species);
  for (int sp = 0; sp < species; ++sp) {
    m_mass_per_charge[sp] = masses[sp] / qe;
    sim_env().get_data("Rho_" + ptc_type_name(sp), Rho[sp]);
  }
  Rho.copy_to_device();

  const auto live = coord_policy_gr_ks_sph<Conf>::make_inj_pos_validator();
  m_theta_lo = live.th_lo;
  m_theta_hi = live.th_hi;
  auto ext = m_grid.extent();
  m_num_per_cell.set_memtype(policy::tmp_mem_type());
  m_cum_num_per_cell.set_memtype(policy::tmp_mem_type());
  m_delta_n_per_cell.set_memtype(policy::tmp_mem_type());
  m_num_per_cell.resize(ext);
  m_cum_num_per_cell.resize(ext);
  m_delta_n_per_cell.resize(ext);
#ifdef GPU_ENABLED
  size_t bytes = 0;
  GpuSafeCall(DeviceScan::ExclusiveSum(nullptr, bytes, m_num_per_cell.dev_ptr(),
                                       m_cum_num_per_cell.dev_ptr(),
                                       m_num_per_cell.size()));
  m_scan_tmp.set_memtype(MemType::device_only);
  m_scan_tmp.resize(bytes);
#endif
}

template <typename Conf>
void
bh_injector<Conf>::update(double dt, uint32_t step) {
  if (step % m_rho_interval || sim_env().get_time() < m_inj_start_time) return;
  if (m_sigma_thr <= 0 && m_density_floor <= 0) return;

  auto a = m_grid.a, r_min = m_r_min_factor * Metric_KS::rH(a), r_max = m_r_max;
  auto sigma_thr = m_sigma_thr, density_floor = m_density_floor,
       threshold = m_inj_thr;
  auto me = m_e;
  auto mass_per_charge = m_mass_per_charge;
  auto prob = m_inj_prob;
  const bool rate_limited = m_inj_rate > 0;
  value_t rate_cap = m_inj_rate * (dt * m_rho_interval);
  auto species = Rho.size();
  auto theta_lo = m_theta_lo, theta_hi = m_theta_hi;

  // One count per eligible cell keeps the scan independent of macro-pair count.
  m_num_per_cell.assign(typename policy::exec_tag{}, 0);
  policy::launch(
      [=] LAMBDA(auto b, auto d, auto rho, auto counts, auto delta,
                 auto states) {
        auto& grid = policy::grid();
        auto ext = grid.extent();
        rng_t<typename policy::exec_tag> rng(states);
        policy::loop(Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
          auto pos = get_pos(idx, ext);
          if (!grid.is_in_bound(pos)) return;
          auto r =
              grid_ks_t<Conf>::radius(grid.template coord<0>(pos[0], true));
          auto th =
              grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], true));
          // At r == r_max the admissible part of this cell has zero width.
          if (r <= r_min || r >= r_max || th >= theta_hi ||
              grid.template coord<1>(pos[1] + 1, true) <= theta_lo)
            return;
          // E and B are total Yee fields. Collocate their components at the
          // charge-density vertex before taking the KS spatial inner product.
          value_t b2 = 0;
          if (sigma_thr > 0 || threshold > 0) {
            lerp<Conf::dim> interp;
            stagger_t vertex(0b111);
            vec_t<value_t, 3> bv(interp(b[0], idx, stagger_t(0b001), vertex),
                                 interp(b[1], idx, stagger_t(0b010), vertex),
                                 interp(b[2], idx, stagger_t(0b100), vertex));
            auto sth = math::sin(th), cth = math::cos(th);
            b2 = Metric_KS::dot_product_u(bv, bv, a, r, sth, cth);
            if (threshold > 0) {
              vec_t<value_t, 3> dv(interp(d[0], idx, stagger_t(0b110), vertex),
                                   interp(d[1], idx, stagger_t(0b101), vertex),
                                   interp(d[2], idx, stagger_t(0b011), vertex));
              if (!(b2 > 0 && math::abs(Metric_KS::dot_product_u(
                                  dv, bv, a, r, sth, cth)) > threshold * b2))
                return;
            }
          }
          value_t mass = 0;
          for (int sp = 0; sp < species; ++sp)
            mass += mass_per_charge[sp] * math::abs(rho[sp][idx]);
          auto target = std::max(density_floor,
                                 sigma_thr > 0 ? b2 / sigma_thr : value_t(0));
          if (!(target > mass)) return;
          auto need = (target - mass) / (2 * me);
          auto amount = rate_limited ? std::min(need, rate_cap) : need;
          auto p = rate_limited
                       ? std::min(value_t(1), std::max(prob, amount / need))
                       : prob;
          if (p < 1 && rng.template uniform<value_t>() >= p) return;
          counts[idx] = 1;
          delta[idx] = rate_limited ? std::min(need, amount / p) : need;
        });
      },
      B, D, Rho, m_num_per_cell, m_delta_n_per_cell, m_rng_states);

  auto size = m_num_per_cell.size();
  uint32_t count;
#ifdef GPU_ENABLED
  auto bytes = m_scan_tmp.size();
  GpuSafeCall(DeviceScan::ExclusiveSum(m_scan_tmp.dev_ptr(), bytes,
                                       m_num_per_cell.dev_ptr(),
                                       m_cum_num_per_cell.dev_ptr(), size));
  uint32_t last;
  GpuSafeCall(gpuMemcpy(&last, m_num_per_cell.dev_ptr() + size - 1,
                        sizeof(last), gpuMemcpyDeviceToHost));
  GpuSafeCall(gpuMemcpy(&count, m_cum_num_per_cell.dev_ptr() + size - 1,
                        sizeof(count), gpuMemcpyDeviceToHost));
  count += last;
#else
  auto first = m_num_per_cell.host_ptr();
  auto offsets = m_cum_num_per_cell.host_ptr();
  std::exclusive_scan(first, first + size, offsets, uint32_t(0));
  count = offsets[size - 1] + first[size - 1];
#endif
  if (!count) return;
  auto start = ptc->number();
  size_t group = 2 * size_t(m_pairs_per_cell);
  auto cells = std::min<size_t>(count, (ptc->size() - start) / group);
  if (cells < count)
    Logger::print_err("bh_injector: particle capacity permits {} of {} cells",
                      cells, count);
  if (!cells) return;
  auto tracked = m_tracked_fraction;
  auto log_r_max = math::log(r_max);
  uint64_t rank_prefix = uint64_t(sim_env().get_rank()) << 32;
  policy::launch(
      [=] LAMBDA(auto particles, auto counts, auto offsets, auto delta,
                 auto injected, auto states, auto ids) {
        auto& grid = policy::grid();
        auto ext = grid.extent();
        rng_t<typename policy::exec_tag> rng(states);
        policy::loop(Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
          if (!counts[idx] || offsets[idx] >= cells) return;
          auto pos = get_pos(idx, ext);
          auto begin = start + group * offsets[idx];
          // Sample uniformly in the admitted part of the log-r/theta cell.
          auto xr_max = std::min(
              value_t(1), (log_r_max - grid.template coord<0>(pos[0], true)) *
                              grid.inv_delta[0]);
          auto th0 = grid.template coord<1>(pos[1], true);
          auto xt_min =
              std::max(value_t(0), (theta_lo - th0) * grid.inv_delta[1]);
          auto xt_max =
              std::min(value_t(1), (theta_hi - th0) * grid.inv_delta[1]);
          for (size_t j = 0; j < group; j += 2) {
            value_t x1, x2, r, th;
            do {
              x1 = rng.template uniform<value_t>() * xr_max;
              x2 = xt_min + rng.template uniform<value_t>() * (xt_max - xt_min);
              r = grid_ks_t<Conf>::radius(grid.template coord<0>(pos[0], x1));
              th = grid_ks_t<Conf>::theta(grid.template coord<1>(pos[1], x2));
            } while (x1 >= 1 || x2 >= 1 || r > r_max || th < theta_lo ||
                     th >= theta_hi);
            auto sth = math::sin(th), cth = math::cos(th);
            auto weight = (delta[idx] / (group / 2)) * r *
                          Metric_KS::sqrt_gamma(a, r, sth, cth);
            // Cold in the local FIDO frame: covariant u_i = 0, u^0 = 1/alpha.
            auto u0 = value_t(1) / Metric_KS::alpha(a, r, sth, cth);
            auto phi = rng.template uniform<value_t>();
            auto flag = flag_or(PtcFlag::secondary);
            if (tracked > 0 && rng.template uniform<value_t>() < tracked)
              set_flag(flag, PtcFlag::tracked);
            for (int sp = 0; sp < 2; ++sp) {
              auto i = begin + j + sp;
              particles.cell[i] = idx.linear;
              particles.x1[i] = x1;
              particles.x2[i] = x2;
              particles.x3[i] = phi;
              particles.p1[i] = particles.p2[i] = particles.p3[i] = 0;
              particles.E[i] = u0;
              particles.weight[i] = weight;
              particles.aux1[i] = 0;
#ifdef PARA_PERP
              particles.work_para[i] = particles.work_perp[i] =
                  particles.work_curv[i] = 0;
#endif
              particles.flag[i] =
                  set_ptc_type_flag(flag, static_cast<PtcType>(sp));
              particles.id[i] = rank_prefix + atomic_add(ids, 1);
            }
          }
          injected[idx] += 2 * delta[idx];
        });
      },
      ptc, m_num_per_cell, m_cum_num_per_cell, m_delta_n_per_cell,
      pair_injected, m_rng_states, ptc->ptc_id());
  ptc->add_num(cells * group);
}

template class bh_injector<Config<2>>;
}  // namespace Aperture
