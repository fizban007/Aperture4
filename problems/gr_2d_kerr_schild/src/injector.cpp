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
#include <cmath>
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

namespace {
// Sample exp[-(sqrt(1+u^2)-1)/theta] du with a flat core and a tangent
// exponential tail. Express both proposal areas in units of the core width.
struct parallel_juttner {
  double theta, width, tail_scale, core_probability;

  explicit parallel_juttner(double temperature)
      : theta(temperature),
        width(std::sqrt(theta) * std::sqrt(theta + 2)),
        tail_scale((theta + 1) / (theta + 2)),
        core_probability(1 / (1 + std::exp(-1.) * tail_scale)) {}

  HD_INLINE double sample(rand_state& rng, double& gamma) const {
    for (;;) {
      double u, log_envelope = 0;
      if (rng_uniform<double>(rng) < core_probability) {
        u = width * rng_uniform<double>(rng);
      } else {
        double v;
        do {
          v = rng_uniform<double>(rng);
        } while (v == 0);
        double t = -math::log(v);
        u = width * (1 + tail_scale * t);
        log_envelope = -1 - t;
      }
      // Rationalize gamma-1 so a cold distribution retains its width.
      gamma = ::hypot(1., u);
      double kinetic_over_kT = (u / (gamma + 1)) * (u / theta);
      if (rng_uniform<double>(rng) < math::exp(-kinetic_over_kT - log_envelope))
        return rng_uniform<double>(rng) < 0.5 ? -u : u;
    }
  }
};

// Interpolate total B on its native Yee faces, then lower and normalize it
// in the spatial metric at this pair's sampled position.
template <typename T, typename Field, typename Idx>
HD_INLINE bool
magnetic_direction(const Field& b, const Idx& idx, const extent_t<2>& ext,
                   const vec_t<T, 3>& x, T a, T r, T sth, T cth,
                   vec_t<T, 3>& direction) {
  interpolator<bspline<1>, 2> gather;
  vec_t<T, 3> bv(gather(x, b[0], idx, ext, stagger_t(0b001)),
                 gather(x, b[1], idx, ext, stagger_t(0b010)),
                 gather(x, b[2], idx, ext, stagger_t(0b100)));
  // Scaling before squaring also handles fields near the 1e-20 cutoff on
  // devices that flush fp32 subnormals to zero.
  T scale =
      std::max(math::abs(bv[0]), std::max(math::abs(bv[1]), math::abs(bv[2])));
  if (scale == 0) return false;
  bv /= scale;
  using metric = Metric_KS::spatial<T>;
  T g13 = metric::g_13(a, r, sth, cth);
  vec_t<T, 3> lower(metric::g_11(a, r, sth, cth) * bv[0] + g13 * bv[2],
                    metric::g_22(a, r, sth, cth) * bv[1],
                    metric::g_33(a, r, sth, cth) * bv[2] + g13 * bv[0]);
  T norm = math::sqrt(bv.dot(lower));
  if (!(scale * norm > T(1e-20))) return false;
  direction = lower / norm;
  return true;
}
}  // namespace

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
  params.get_value("inj_floor_pairs_per_cell", m_floor_pairs_per_cell);
  if (m_floor_pairs_per_cell < 0)
    throw std::invalid_argument("inj_floor_pairs_per_cell must be nonnegative");
  params.get_value("inj_kT_par", m_kT_par);
  if (!(m_kT_par >= 0) || !std::isfinite(m_kT_par))
    throw std::invalid_argument("inj_kT_par must be finite and nonnegative");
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
  const value_t floor_pairs = m_floor_pairs_per_cell;
  const bool rate_limited = m_inj_rate > 0;
  value_t rate_cap = m_inj_rate * (dt * m_rho_interval);
  auto species = Rho.size();
  auto theta_lo = m_theta_lo, theta_hi = m_theta_hi;

  const int first_owned = m_first, end_owned = m_end;
  const int coarse_first = m_coarse_first, coarse_period = m_coarse_period;
  const bool coarse_ready = (step / m_rho_interval) % coarse_period == 0;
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
          if (!grid.is_in_bound(pos) || pos[0] < first_owned ||
              pos[0] >= end_owned)
            return;
          const bool coarse_source = pos[0] >= coarse_first;
          if (coarse_source && !coarse_ready) return;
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
          auto event_mass = target - mass;
          if (floor_pairs > 0) {
            const auto quantum = target / floor_pairs;
            if (event_mass < quantum) return;
            event_mass = quantum;
          }
          auto pairs = event_mass / (2 * me);
          if (floor_pairs > 0 && !(pairs > 0)) return;
          auto p = prob;
          if (rate_limited) {
            const auto capped = std::min(
                pairs, coarse_source ? coarse_period * rate_cap : rate_cap);
            if (floor_pairs > 0) {
              // A whole quantum per success: throttle the event frequency.
              p = capped / pairs;
            } else {
              p = std::min(value_t(1), std::max(prob, capped / pairs));
              pairs = std::min(pairs, capped / p);
            }
          }
          if (p < 1 && rng.template uniform<value_t>() >= p) return;
          counts[idx] = 1;
          delta[idx] = pairs;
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
  const parallel_juttner thermal(m_kT_par);
  auto log_r_max = math::log(r_max);
  uint64_t rank_prefix = uint64_t(sim_env().get_rank()) << 32;
  policy::launch(
      [=] LAMBDA(auto particles, auto counts, auto offsets, auto delta,
                 auto injected, auto states, auto ids, auto b) {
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
            // The KS pusher and moments use coordinate u^0 = gamma_FIDO/alpha.
            auto inv_alpha = value_t(1) / Metric_KS::alpha(a, r, sth, cth);
            auto phi = rng.template uniform<value_t>();
            auto flag = flag_or(PtcFlag::secondary);
            if (tracked > 0 && rng.template uniform<value_t>() < tracked)
              set_flag(flag, PtcFlag::tracked);
            vec_t<value_t, 3> direction;
            bool aligned =
                thermal.theta > 0 &&
                magnetic_direction(b, idx, ext, vec_t<value_t, 3>(x1, x2, phi),
                                   a, r, sth, cth, direction);
            for (int sp = 0; sp < 2; ++sp) {
              auto i = begin + j + sp;
              particles.cell[i] = idx.linear;
              particles.x1[i] = x1;
              particles.x2[i] = x2;
              particles.x3[i] = phi;
              if (aligned) {
                double gamma;
                double u = thermal.sample(rng.m_local_state, gamma);
                particles.p1[i] = u * direction[0];
                particles.p2[i] = u * direction[1];
                particles.p3[i] = u * direction[2];
                particles.E[i] = gamma * inv_alpha;
              } else {
                particles.p1[i] = particles.p2[i] = particles.p3[i] = 0;
                particles.E[i] = inv_alpha;
              }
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
      pair_injected, m_rng_states, ptc->ptc_id(), B);
  ptc->add_num(cells * group);
}

template class bh_injector<Config<2>>;
}  // namespace Aperture
