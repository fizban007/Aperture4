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

#include "core/gpu_translation_layer.h"
#include "core/multi_array_exp.hpp"
#include "core/ndsubset.hpp"
#include "core/ndsubset_dev.hpp"
#include "field_solver_base_impl.hpp"
#include "field_solver_gr_ks_mod.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "systems/helpers/ks_subcycle.hpp"
#include "systems/helpers/finite_diff_helper.hpp"
#include "systems/physics/metric_kerr_schild.hpp"
#include "utils/kernel_helper.hpp"
#include "utils/timer.h"
#include <asm-generic/errno.h>
#include <type_traits>

namespace Aperture {

namespace {

template <int Dim>
using fd = finite_diff<Dim, 2>;

// SFINAE on the return type (rather than a defaulted non-type template
// parameter) so the enclosing function template carries only <Conf,
// ExecPolicy>. CUDA nvcc 12.x cannot resolve the auto-typed parameter
// placeholders of an extended __device__ lambda when its enclosing function
// has an additional anonymous SFINAE template argument -- it emits errors of
// the form "'__T0' was not declared in this scope". Pushing the dim
// discriminator into the return type avoids that case.
template <typename Conf, template <class> class ExecPolicy>
std::enable_if_t<Conf::dim == 2>
damping_boundary(vector_field<Conf>& e, vector_field<Conf>& b,
                 vector_field<Conf>& e0, vector_field<Conf>& b0,
                 int damping_length, typename Conf::value_t damping_coef,
                 bool damp_to_background = true, int fine_ticks = 1) {
  typedef typename Conf::idx_t idx_t;
  typedef typename Conf::value_t value_t;
  if (damping_length <= 1) return;
  ExecPolicy<Conf>::launch(
      [damping_length, damping_coef, damp_to_background, fine_ticks] LAMBDA(
          auto e, auto e0, auto b, auto b0) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        const int width = damping_length - 1;
        ExecPolicy<Conf>::loop(size_t(0), size_t(width) * grid.dims[1], [&] LAMBDA(auto n) {
          const int i = n % width;
          const int n1 = n / width;
          int n0 = grid.dims[0] - damping_length + i;
          auto idx = idx_t(index_t<2>(n0, n1), ext);
          value_t lambda =
              1.0f - damping_coef * cube((value_t)i / (damping_length - 1));
          for (int ticks = fine_ticks; ticks > 1; ticks /= 2) lambda *= lambda;
          if (damp_to_background) {
            e[0][idx] *= lambda;
            e[1][idx] *= lambda;
            e[2][idx] *= lambda;
            b[0][idx] *= lambda;
            b[1][idx] *= lambda;
            b[2][idx] *= lambda;
          } else {
            e[0][idx] = lambda * (e[0][idx] + e0[0][idx]) - e0[0][idx];
            e[1][idx] = lambda * (e[1][idx] + e0[1][idx]) - e0[1][idx];
            e[2][idx] = lambda * (e[2][idx] + e0[2][idx]) - e0[2][idx];
            b[0][idx] = lambda * (b[0][idx] + b0[0][idx]) - b0[0][idx];
            b[1][idx] = lambda * (b[1][idx] + b0[1][idx]) - b0[1][idx];
            b[2][idx] = lambda * (b[2][idx] + b0[2][idx]) - b0[2][idx];
          }
        });
      },
      e, e0, b, b0);
}

template <typename Conf, template <class> class ExecPolicy>
std::enable_if_t<Conf::dim == 3>
damping_boundary(vector_field<Conf>& e, vector_field<Conf>& b,
                 vector_field<Conf>& e0, vector_field<Conf>& b0,
                 int damping_length, typename Conf::value_t damping_coef,
                 bool damp_to_background = true) {
  typedef typename Conf::idx_t idx_t;
  typedef typename Conf::value_t value_t;
  // kernel_launch(
  ExecPolicy<Conf>::launch(
      [damping_length, damping_coef, damp_to_background] LAMBDA(
          auto e, auto e0, auto b, auto b0) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        // for (auto n1 : grid_stride_range(0, grid.dims[1])) {
        ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
          for (int n2 = 0; n2 < grid.dims[2]; n2++) {
            for (int i = 0; i < damping_length - 1; i++) {
              int n0 = grid.dims[0] - damping_length + i;
              auto idx = idx_t(index_t<3>(n0, n1, n2), ext);
              value_t lambda =
                  1.0f - damping_coef * cube((value_t)i / (damping_length - 1));
              if (damp_to_background) {
                e[0][idx] *= lambda;
                e[1][idx] *= lambda;
                e[2][idx] *= lambda;
                b[0][idx] *= lambda;
                b[1][idx] *= lambda;
                b[2][idx] *= lambda;
              } else {
                e[0][idx] = lambda * (e[0][idx] + e0[0][idx]) - e0[0][idx];
                e[1][idx] = lambda * (e[1][idx] + e0[1][idx]) - e0[1][idx];
                e[2][idx] = lambda * (e[2][idx] + e0[2][idx]) - e0[2][idx];
                b[0][idx] = lambda * (b[0][idx] + b0[0][idx]) - b0[0][idx];
                b[1][idx] = lambda * (b[1][idx] + b0[1][idx]) - b0[1][idx];
                b[2][idx] = lambda * (b[2][idx] + b0[2][idx]) - b0[2][idx];
              }
            }
          }
        });
      },
      e, e0, b, b0);
}

}  // namespace

template <typename Conf, template <class> class ExecPolicy>
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::field_solver_mod(
    const grid_ks_t<Conf>& grid, const domain_comm<Conf, ExecPolicy>* comm)
    : field_solver_base<Conf>(grid), m_ks_grid(grid), m_comm(comm) {
  ExecPolicy<Conf>::set_grid(this->m_grid);
}

template <typename Conf, template <class> class ExecPolicy>
field_solver_mod<Conf, ExecPolicy,
                 coord_policy_gr_ks_sph>::~field_solver_mod() {}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::init() {
  field_solver_base<Conf>::init();

  sim_env().params().get_value("bh_spin", m_a);
  Logger::print_info("bh_spin in field solver is {}", m_a);
  sim_env().params().get_value("implicit_beta", this->m_beta);
  sim_env().params().get_value("damping_length", m_damping_length);
  sim_env().params().get_value("damping_length_horizon",
                               m_damping_length_horizon);
  sim_env().params().get_value("damping_coef", m_damping_coef);
  sim_env().params().get_value("damping_coef_horizon", m_damping_coef_horizon);
  sim_env().params().get_value("damp_to_background", m_damp_to_background);
  if constexpr (Conf::dim == 2)
    sim_env().params().get_value("ks_inner_excision", m_inner_excision);

  sim_env().params().get_value("ks_subcycle", m_subcycle);
  if (m_subcycle) {
    if (Conf::dim != 2)
      throw std::invalid_argument("ks_subcycle requires a 2D KS grid");
    // The exporter restores fields after the first system update. A restart
    // would also need the two preceding edge samples and the held coarse rate.
    if (sim_env().is_restart())
      throw std::invalid_argument("the KS subcycling prototype requires a fresh start");
    const auto schedule = ks_subcycle_grid(this->m_grid);
    m_split = schedule.face;
    m_ratio = schedule.ratio;
    this->m_alpha = 1.0 - this->m_beta;
    m_edge_history.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
    const int first = std::clamp(m_split, 0, int(this->m_grid.dims[0]));
    m_edge_history.resize(size_t(this->m_grid.dims[0] - first) * this->m_grid.dims[1]);
    Logger::print_info("KS subcycling {}:1 at r={}, inner Picard / outer explicit",
                       m_ratio, schedule.radius);
  }

  auto type = ExecPolicy<Conf>::data_mem_type();
  if constexpr (Conf::dim == 2) {
    m_radius.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
    m_polar.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
    m_radius.resize(this->m_grid.dims[0]);
    m_polar.resize(this->m_grid.dims[1]);
    ExecPolicy<Conf>::launch([] LAMBDA(auto radius, auto polar) {
      const auto& grid = ExecPolicy<Conf>::grid();
      ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(int i) {
        auto c = grid.coord(0, i, false), s = grid.coord(0, i, true);
        auto h = 0.5f * grid.delta[0];
        radius[i] = {grid_ks_t<Conf>::radius(c), grid_ks_t<Conf>::radius(s),
                     grid_ks_t<Conf>::radius(c - h), grid_ks_t<Conf>::radius(c + h),
                     grid_ks_t<Conf>::radius(s - h), grid_ks_t<Conf>::radius(s + h)};
      });
      ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(int j) {
        auto c = grid_ks_t<Conf>::theta(grid.coord(1, j, false));
        auto s = grid_ks_t<Conf>::theta(grid.coord(1, j, true));
        polar[j] = {math::sin(c), math::cos(c), math::sin(s), math::cos(s)};
      });
    }, m_radius, m_polar);
  }

  m_dD_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::edge_centered, type);
  m_dB_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::face_centered, type);

  m_tmpD = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::edge_centered, type);
  m_tmpB = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::face_centered, type);

  m_tmpdD_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::edge_centered, type);

  m_tmpdB_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::face_centered, type);

  // m_auxE = std::make_unique<vector_field<Conf>>(
  //     this->m_grid, field_type::edge_centered, type);
  // m_auxH = std::make_unique<vector_field<Conf>>(
  //     this->m_grid, field_type::face_centered, type);
  m_auxE = sim_env().register_data<vector_field<Conf>>(
      "auxE", this->m_grid, field_type::edge_centered, type);
  m_auxH = sim_env().register_data<vector_field<Conf>>(
      "auxH", this->m_grid, field_type::face_centered, type);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy,
                 coord_policy_gr_ks_sph>::register_data_components() {
  auto type = ExecPolicy<Conf>::data_mem_type();
  field_solver_base<Conf>::register_data_components_impl(type);

  // compute_EB_sqr() is a no-op for this solver, so E_sqr / B_sqr would be
  // written as all-zero fields.  Keep them out of the output instead.
  this->E_sqr->skip_output(true);
  this->B_sqr->skip_output(true);

  DdotB = sim_env().register_data<scalar_field<Conf>>(
      "DdotB", this->m_grid, field_type::cell_centered, type);
  Bmag = sim_env().register_data<scalar_field<Conf>>(
      "Bmag", this->m_grid, field_type::cell_centered, type);
  Jmag = sim_env().register_data<scalar_field<Conf>>(
      "Jmag", this->m_grid, field_type::vert_centered, type);
  // Sigma = sim_env().register_data<scalar_field<Conf>>(
  //     "sigma", this->m_grid, field_type::cell_centered, type);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_aux_E(
    const vector_field<Conf>& B, const vector_field<Conf>& D) {
  auto a = m_a;
  using value_t = typename Conf::value_t;

  if constexpr (Conf::dim == 2) {  // 2D implementation
    const int begin = m_aux_begin, end = m_aux_end;
    ExecPolicy<Conf>::launch(
        [a, begin, end] LAMBDA(auto B, auto D, auto auxE, auto radius, auto polar) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (pos[0] < begin || pos[0] >= end) return;
                if (pos[0] > 0 && pos[0] < grid.dims[0] - 1) {
                  const auto& angles = polar[pos[1]];
                  value_t sth = angles.sin_stagger, cth = angles.cos_stagger;
                  value_t r = radius[pos[0]].center;
                  value_t r_plus = radius[pos[0]].center_hi;
                  value_t r_minus = radius[pos[0]].center_lo;
                  const value_t th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));
                  value_t w_minus;
                  value_t w_plus;
                  value_t g13_minus;
                  value_t g13_plus;
                  value_t gb1_minus;
                  value_t gb1_plus;

                  // E_1 = alpha D_1 = alpha (gamma_11 D^1 + gamma_13 D^3)
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxE[0][idx] = r * grid.delta[0] *
                                   Metric_KS::ag_11(a, r, sth, cth) * D[0][idx];
                  } else {
                    w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                    w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                    g13_minus = Metric_KS::g_13(a, r_minus, sth, cth);
                    g13_plus = Metric_KS::g_13(a, r_plus, sth, cth);
                    auxE[0][idx] = r * grid.delta[0] *
                                   Metric_KS::alpha(a, r, sth, cth) *
                                   (Metric_KS::g_11(a, r, sth, cth) * (D[0][idx]) +
                                    ((w_minus * g13_minus * D[2][idx] +
                                      w_plus * g13_plus * D[2][idx.inc_x()]) /
                                     (w_minus + w_plus)));
                  }

                  r_plus = r;
                  r = r_minus;
                  r_minus = radius[pos[0]].stagger_lo;

                  // E_2 = alpha D_2          - sqrt(gam) beta^1 B^3
                  //     = alpha gamma_22 D^2 - sqrt(gam) beta^1 B^3
                  sth = angles.sin_center;
                  cth = angles.cos_center;
                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, sth, cth);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, sth, cth);
                  auxE[1][idx] = grid.delta[1] *
                                 (Metric_KS::alpha(a, r, sth, cth) *
                                      Metric_KS::g_22(a, r, sth, cth) * (D[1][idx]) -
                                  ((w_minus * gb1_minus * B[2][idx.dec_x()] +
                                    w_plus * gb1_plus * B[2][idx]) /
                                   (w_minus + w_plus)));

                  sth = angles.sin_stagger;
                  cth = angles.cos_stagger;
                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, sth, cth);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, sth, cth);
                  g13_minus = Metric_KS::g_13(a, r_minus, sth, cth);
                  g13_plus = Metric_KS::g_13(a, r_plus, sth, cth);
                  // E_3 = alpha D_3                   + sqrt(gam) beta^1 B^2
                  //     = alpha (g_33 D^3 + g_31 D^1) + sqrt(gam) beta^1 B^2
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxE[2][idx] = Metric_KS::alpha(a, r, sth, cth) *
                                   ((w_minus * g13_minus * D[0][idx.dec_x()] +
                                     w_plus * g13_plus * D[0][idx]) /
                                    (w_minus + w_plus));
                  } else {
                    auxE[2][idx] =
                        Metric_KS::alpha(a, r, sth, cth) *
                            (Metric_KS::g_33(a, r, sth, cth) * (D[2][idx]) +
                             ((w_minus * g13_minus * D[0][idx.dec_x()] +
                               w_plus * g13_plus * D[0][idx]) /
                              (w_minus + w_plus))) +
                        ((w_minus * gb1_minus * B[1][idx.dec_x()] +
                          w_plus * gb1_plus * B[1][idx]) /
                         (w_minus + w_plus));
                  }
                } else {
                  for (int c = 0; c < 3; ++c) auxE[c][idx] = 0;
                }
              });
        },
        B, D, *(m_auxE), m_radius, m_polar);
  } else if constexpr (Conf::dim == 3) {  // 3D implementation
    m_auxE->init_dev(typename ExecPolicy<Conf>::exec_tag{});
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto B, auto D, auto auxE, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                // if (grid.is_in_bound(pos)) {
                if (pos[0] > 0 && pos[0] < grid.dims[0] - 1 &&
                    pos[2] > 0 && pos[2] < grid.dims[2] - 1) {
                  value_t r =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], false));
                  value_t r_plus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], false) + 0.5f * grid.delta[0]);
                  value_t r_minus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], false) - 0.5f * grid.delta[0]);
                  value_t th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));
                  value_t w_minus;
                  value_t w_plus;
                  value_t g13_minus;
                  value_t g13_plus;
                  value_t gb1_minus;
                  value_t gb1_plus;

                  // E_1 = alpha D_1 = alpha (gamma_11 D^1 + gamma_13 D^3)
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxE[0][idx] = r * grid.delta[0] *
                                   Metric_KS::ag_11(a, r, th) * D[0][idx];
                  } else {
                    w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                    w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                    g13_minus = Metric_KS::g_13(a, r_minus, th);
                    g13_plus = Metric_KS::g_13(a, r_plus, th);
                    auxE[0][idx] = r * grid.delta[0] *
                                   Metric_KS::alpha(a, r, th) *
                                   (Metric_KS::g_11(a, r, th) * D[0][idx] +
                                    ((w_minus * g13_minus *
                                          (D[2][idx] + D[2][idx.dec_z()]) +
                                      w_plus * g13_plus *
                                          (D[2][idx.inc_x()] +
                                           D[2][idx.inc_x().dec_z()])) /
                                     (2.0f * (w_minus + w_plus))));
                  }

                  r_plus = r;
                  r = r_minus;
                  r_minus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], true) - 0.5f * grid.delta[0]);
                  th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));

                  // E_2 = alpha D_2          - sqrt(gam) beta^1 B^3
                  //     = alpha gamma_22 D^2 - sqrt(gam) beta^1 B^3
                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, th);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, th);
                  auxE[1][idx] = grid.delta[1] *
                                 (Metric_KS::alpha(a, r, th) *
                                      (Metric_KS::g_22(a, r, th) * D[1][idx]) -
                                  ((w_minus * gb1_minus * B[2][idx.dec_x()] +
                                    w_plus * gb1_plus * B[2][idx]) /
                                   (w_minus + w_plus)));

                  th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));

                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, th);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, th);
                  g13_minus = Metric_KS::g_13(a, r_minus, th);
                  g13_plus = Metric_KS::g_13(a, r_plus, th);
                  // E_3 = alpha D_3                   + sqrt(gam) beta^1 B^2
                  //     = alpha (g_33 D^3 + g_31 D^1) + sqrt(gam) beta^1 B^2
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxE[2][idx] =
                        grid.delta[2] * (Metric_KS::alpha(a, r, th) *
                        ((w_minus * g13_minus *
                              (D[0][idx.dec_x()] + D[0][idx.dec_x().inc_z()]) +
                          w_plus * g13_plus * (D[0][idx] + D[0][idx.inc_z()])) /
                         (2.0f * (w_minus + w_plus))));
                  } else {
                    auxE[2][idx] = grid.delta[2] * (Metric_KS::alpha(a, r, th) *
                                       (Metric_KS::g_33(a, r, th) * D[2][idx] +
                                        ((w_minus * g13_minus *
                                              (D[0][idx.dec_x()] +
                                               D[0][idx.dec_x().inc_z()]) +
                                          w_plus * g13_plus *
                                              (D[0][idx] + D[0][idx.inc_z()])) /
                                         (2.0f * (w_minus + w_plus)))) +
                                   ((w_minus * gb1_minus * B[1][idx.dec_x()] +
                                     w_plus * gb1_plus * B[1][idx]) /
                                    (w_minus + w_plus)));
                  }
                }
              });
        },
        B, D, *(m_auxE), m_ks_grid.get_grid_ptrs());
  }
  aux_boundary_condition_E(*m_auxE);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_aux_H(
    const vector_field<Conf>& B, const vector_field<Conf>& D) {
  auto a = m_a;

  if constexpr (Conf::dim == 2) {  // 2D implementation
    const int begin = m_aux_begin, end = m_aux_end;
    ExecPolicy<Conf>::launch(
        [a, begin, end] LAMBDA(auto B, auto D, auto auxH, auto radius, auto polar) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (pos[0] < begin || pos[0] >= end) return;
                if (pos[0] > 0 && pos[0] < grid.dims[0] - 1) {
                  const auto& angles = polar[pos[1]];
                  value_t sth = angles.sin_center, cth = angles.cos_center;
                  value_t r = radius[pos[0]].stagger;
                  value_t r_plus = radius[pos[0]].stagger_hi;
                  value_t r_minus = radius[pos[0]].stagger_lo;

                  value_t w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                  value_t w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                  value_t g13_minus = Metric_KS::g_13(a, r_minus, sth, cth);
                  value_t g13_plus = Metric_KS::g_13(a, r_plus, sth, cth);
                  value_t gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, sth, cth);
                  value_t gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, sth, cth);

                  // H_1 = alpha B_1 = alpha (gamma_11 B^1 + gamma_13 B^3)
                  auxH[0][idx] = r * grid.delta[0] *
                                 Metric_KS::alpha(a, r, sth, cth) *
                                 (Metric_KS::g_11(a, r, sth, cth) * (B[0][idx]) +
                                  ((w_minus * g13_minus * B[2][idx.dec_x()] +
                                    w_plus * g13_plus * B[2][idx]) /
                                   (w_minus + w_plus)));

                  r_minus = r;
                  r = r_plus;
                  r_plus = radius[pos[0]].center_hi;
                  const value_t th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));

                  sth = angles.sin_stagger;
                  cth = angles.cos_stagger;
                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, sth, cth);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, sth, cth);

                  // H_2 = alpha B_2          + sqrt(gam) beta^1 D^3
                  //     = alpha gamma_22 B^2 + sqrt(gam) beta^1 D^3
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxH[1][idx] = 0.0f;
                  } else {
                    auxH[1][idx] =
                        grid.delta[1] *
                        (Metric_KS::alpha(a, r, sth, cth) *
                             Metric_KS::g_22(a, r, sth, cth) * (B[1][idx]) +
                         ((w_minus * gb1_minus * D[2][idx] +
                           w_plus * gb1_plus * D[2][idx.inc_x()]) /
                          (w_minus + w_plus)));
                  }

                  sth = angles.sin_center;
                  cth = angles.cos_center;
                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, sth, cth);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, sth, cth);
                  g13_minus = Metric_KS::g_13(a, r_minus, sth, cth);
                  g13_plus = Metric_KS::g_13(a, r_plus, sth, cth);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, sth, cth);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, sth, cth);

                  // H_3 = alpha B_3                           - sqrt(gam)
                  // beta^1 D^2
                  //     = alpha (gamma_31 B^1 + gamma_33 B^3) - sqrt(gam)
                  //     beta^1 D^2
                  auxH[2][idx] = Metric_KS::alpha(a, r, sth, cth) *
                                     (Metric_KS::g_33(a, r, sth, cth) * (B[2][idx]) +
                                      ((w_minus * g13_minus * B[0][idx] +
                                        w_plus * g13_plus * B[0][idx.inc_x()]) /
                                       (w_minus + w_plus))) -
                                 ((w_minus * gb1_minus * D[1][idx] +
                                   w_plus * gb1_plus * D[1][idx.inc_x()]) /
                                  (w_minus + w_plus));
                } else {
                  for (int c = 0; c < 3; ++c) auxH[c][idx] = 0;
                }
              });
        },
        B, D, *(m_auxH), m_radius, m_polar);
  } else if constexpr (Conf::dim == 3) {  // 3D implementation
    m_auxH->init_dev(typename ExecPolicy<Conf>::exec_tag{});
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto B, auto D, auto auxH, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                // if (grid.is_in_bound(pos)) {
                if (pos[0] > 0 && pos[0] < grid.dims[0] - 1 &&
                    pos[2] > 0 && pos[2] < grid.dims[2] - 1) {
                  value_t r =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], true));
                  value_t r_plus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], true) + 0.5f * grid.delta[0]);
                  value_t r_minus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], true) - 0.5f * grid.delta[0]);
                  value_t th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));
                  value_t w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                  value_t w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                  value_t g13_minus = Metric_KS::g_13(a, r_minus, th);
                  value_t g13_plus = Metric_KS::g_13(a, r_plus, th);
                  value_t gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, th);
                  value_t gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, th);

                  // H_1 = alpha B_1 = alpha (gamma_11 B^1 + gamma_13 B^3)
                  auxH[0][idx] =
                      r * grid.delta[0] * Metric_KS::alpha(a, r, th) *
                      (Metric_KS::g_11(a, r, th) * B[0][idx] +
                       ((w_minus * g13_minus *
                             (B[2][idx.dec_x()] + B[2][idx.dec_x().inc_z()]) +
                         w_plus * g13_plus * (B[2][idx] + B[2][idx.inc_z()])) /
                        (2.0f * (w_minus + w_plus))));

                  r_minus = r;
                  r = r_plus;
                  r_plus = grid_ks_t<Conf>::radius(
                      grid.coord(0, pos[0], false) + 0.5f * grid.delta[0]);
                  th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));

                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, th);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, th);

                  // H_2 = alpha B_2          + sqrt(gam) beta^1 D^3
                  //     = alpha gamma_22 B^2 + sqrt(gam) beta^1 D^3
                  // Handle coordinate axis
                  if (math::abs(th) < 0.1f * grid.delta[1] ||
                      math::abs(th - M_PI) < 0.1f * grid.delta[1]) {
                    auxH[1][idx] = 0.0f;
                  } else {
                    auxH[1][idx] =
                        grid.delta[1] *
                        (Metric_KS::alpha(a, r, th) *
                             (Metric_KS::g_22(a, r, th) * B[1][idx]) +
                         ((w_minus * gb1_minus * D[2][idx] +
                           w_plus * gb1_plus * D[2][idx.inc_x()]) /
                          (w_minus + w_plus)));
                  }

                  th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));

                  w_minus = Metric_KS::sqrt_gamma_tild(a, r_minus, th);
                  w_plus = Metric_KS::sqrt_gamma_tild(a, r_plus, th);
                  g13_minus = Metric_KS::g_13(a, r_minus, th);
                  g13_plus = Metric_KS::g_13(a, r_plus, th);
                  gb1_minus = Metric_KS::sq_gamma_beta(a, r_minus, th);
                  gb1_plus = Metric_KS::sq_gamma_beta(a, r_plus, th);

                  // H_3 = alpha B_3                           - sqrt(gam)
                  // beta^1 D^2
                  //     = alpha (gamma_31 B^1 + gamma_33 B^3) - sqrt(gam)
                  //     beta^1 D^2
                  auxH[2][idx] = grid.delta[2] * (Metric_KS::alpha(a, r, th) *
                                     (Metric_KS::g_33(a, r, th) * B[2][idx] +
                                      ((w_minus * g13_minus *
                                            (B[0][idx] + B[0][idx.dec_z()]) +
                                        w_plus * g13_plus *
                                            (B[0][idx.inc_x()] +
                                             B[0][idx.inc_x().dec_z()])) /
                                       (2.0f * (w_minus + w_plus)))) -
                                 ((w_minus * gb1_minus * D[1][idx] +
                                   w_plus * gb1_plus * D[1][idx.inc_x()]) /
                                  (w_minus + w_plus)));
                }
              });
        },
        B, D, *(m_auxH), m_ks_grid.get_grid_ptrs());
  }
  aux_boundary_condition_H(*m_auxH);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_dB_dt(
    vector_field<Conf>& dB_dt, const vector_field<Conf>& B,
    const vector_field<Conf>& D) {
  vec_t<bool, Conf::dim * 2> is_boundary = true;
  if (this->m_comm != nullptr) {
    is_boundary = this->m_comm->domain_info().is_boundary;
  }
  dB_dt.init_dev(typename ExecPolicy<Conf>::exec_tag{});
  compute_aux_E(B, D);

  using namespace Metric_KS;

  if constexpr (Conf::dim == 2) {
    ExecPolicy<Conf>::launch(
        [is_boundary] LAMBDA(auto auxE, auto dB_dt, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  // dB_r / dt. dphi is taken to be 1
                  dB_dt[0][idx] = -(auxE[2][idx.inc_y()] - auxE[2][idx]) /
                                  grid_ptrs.Ab[0][idx];

                  // dB_th / dt. dphi is taken to be 1
                  dB_dt[1][idx] = -(auxE[2][idx] - auxE[2][idx.inc_x()]) /
                                  grid_ptrs.Ab[1][idx];

                  // dB_phi / dt
                  dB_dt[2][idx] = -((auxE[1][idx.inc_x()] - auxE[1][idx]) +
                                    (auxE[0][idx] - auxE[0][idx.inc_y()])) /
                                  grid_ptrs.Ab[2][idx];

                  // if (pos[0] == 100 && pos[1] == grid.N[1] + grid.guard[1] -
                  // 1)
                  // {
                  //   printf("dBphi/dt is %f, auxE0 are %f and %f\n",
                  //   dB_dt[2][idx],
                  //          auxE[0][idx], auxE[0][idx.inc_y()]);
                  // }

                  // Boundary conditions
                  if (pos[1] == grid.guard[1] && is_boundary[2]) {
                    // theta = 0 axis
                    dB_dt[1][idx] = 0.0f;
                  }

                  if (pos[1] == grid.dims[1] - grid.guard[1] - 1 &&
                      is_boundary[3]) {
                    // theta = pi axis
                    dB_dt[1][idx.inc_y()] = 0.0f;
                  }
                }
              });
        },
        *(m_auxE), dB_dt, m_ks_grid.get_grid_ptrs());
  } else if constexpr (Conf::dim == 3) {
    ExecPolicy<Conf>::launch(
        [is_boundary] LAMBDA(auto auxE, auto dB_dt, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();

          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  // dB_r / dt
                  dB_dt[0][idx] = -((auxE[2][idx.inc_y()] - auxE[2][idx]) -
                                    (auxE[1][idx.inc_z()] - auxE[1][idx])) /
                                  grid_ptrs.Ab[0][idx];

                  // dB_th / dt
                  dB_dt[1][idx] = -(-(auxE[2][idx.inc_x()] - auxE[2][idx]) +
                                    (auxE[0][idx.inc_z()] - auxE[0][idx])) /
                                  grid_ptrs.Ab[1][idx];

                  // dB_phi / dt
                  dB_dt[2][idx] = -((auxE[1][idx.inc_x()] - auxE[1][idx]) +
                                    (auxE[0][idx] - auxE[0][idx.inc_y()])) /
                                  grid_ptrs.Ab[2][idx];

                  // Boundary conditions
                  if (pos[1] == grid.guard[1] && is_boundary[2]) {
                    // theta = 0 axis
                    dB_dt[1][idx] = 0.0f;
                  }

                  if (pos[1] == grid.dims[1] - grid.guard[1] - 1 &&
                      is_boundary[3]) {
                    // theta = pi axis
                    dB_dt[1][idx.inc_y()] = 0.0f;
                  }
                }
              });
        },
        *(m_auxE), dB_dt, m_ks_grid.get_grid_ptrs());
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_dD_dt(
    vector_field<Conf>& dD_dt, const vector_field<Conf>& B,
    const vector_field<Conf>& D, const vector_field<Conf>& J) {
  vec_t<bool, Conf::dim * 2> is_boundary = true;
  if (this->m_comm != nullptr) {
    is_boundary = this->m_comm->domain_info().is_boundary;
  }
  // for (int i = 0; i < Conf::dim * 2; i++) {
  //   printf("is_boundary[%d] is %d, expected %d\n", i, is_boundary[i],
  //          this->m_comm->domain_info().is_boundary[i]);
  // }
  dD_dt.init_dev(typename ExecPolicy<Conf>::exec_tag{});
  compute_aux_H(B, D);

  using namespace Metric_KS;

  if constexpr (Conf::dim == 2) {
    const bool evolve_wall = m_inner_excision && is_boundary[0];
    ExecPolicy<Conf>::launch(
        [is_boundary, evolve_wall] LAMBDA(auto auxH, auto J, auto dD_dt, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  value_t th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));
                  auto radial_ampere = [&] LAMBDA(auto face) {
                    auto lower = (pos[1] == grid.guard[1] &&
                                  math::abs(th) < 0.1 * grid.delta[1])
                                     ? value_t(0) : auxH[2][face.dec_y()];
                    dD_dt[0][face] = (auxH[2][face] - lower) /
                                         grid_ptrs.Ad[0][face] - J[0][face];
                    if (pos[1] == grid.N[1] + grid.guard[1] - 1 &&
                        math::abs(th + grid.delta[1] - M_PI) < 0.1 * grid.delta[1]) {
                      auto south = face.inc_y();
                      dD_dt[0][south] = -auxH[2][face] / grid_ptrs.Ad[0][south] - J[0][south];
                    }
                  };
                  radial_ampere(idx);
                  // The first active charge vertex also owns its inner dual
                  // face. Share its H_phi edge with the theta Ampere stencil
                  // below, so div(curl H) cancels at every predictor stage.
                  if (evolve_wall && pos[0] == grid.guard[0])
                    radial_ampere(idx.dec_x());

                  dD_dt[1][idx] = (auxH[2][idx.dec_x()] - auxH[2][idx]) /
                                      grid_ptrs.Ad[1][idx] -
                                  J[1][idx];

                  if (pos[1] == grid.guard[1] && is_boundary[2]) {
                    dD_dt[2][idx] = 0.0f;
                  } else {
                    dD_dt[2][idx] = ((auxH[1][idx] - auxH[1][idx.dec_x()]) +
                                     (auxH[0][idx.dec_y()] - auxH[0][idx])) /
                                        grid_ptrs.Ad[2][idx] -
                                    J[2][idx];
                  }
                  // At theta = pi boundary, do an additional update
                  if (pos[1] == grid.dims[1] - grid.guard[1] - 1 &&
                      is_boundary[3]) {
                    dD_dt[2][idx.inc_y()] = 0.0f;
                  }
                }
              });
        },
        *(m_auxH), J, dD_dt, m_ks_grid.get_grid_ptrs());
  } else if constexpr (Conf::dim == 3) {
    ExecPolicy<Conf>::launch(
        [is_boundary] LAMBDA(auto auxH, auto J, auto dD_dt, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  value_t th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));
                  // JM: TODO: Verify that this naive extension of the 2D
                  // boundary case to 3D is correct.
                  if (pos[1] == grid.guard[1] &&
                      math::abs(th) < 0.1 * grid.delta[1]) {
                    // Here's what's done in the 2D case
                    // dD_dt[0][idx] =
                    //    (auxH[2][idx]) / grid_ptrs.Ad[0][idx] - J[0][idx];
                    dD_dt[0][idx] = ((auxH[2][idx] - 0.0f) -
                                     (auxH[1][idx] - auxH[1][idx.dec_z()])) /
                                        grid_ptrs.Ad[0][idx] -
                                    J[0][idx];

                  } else {
                    dD_dt[0][idx] = ((auxH[2][idx] - auxH[2][idx.dec_y()]) -
                                     (auxH[1][idx] - auxH[1][idx.dec_z()])) /
                                        grid_ptrs.Ad[0][idx] -
                                    J[0][idx];
                  }
                  // At theta = pi boundary, do an additional update
                  if (pos[1] == grid.N[1] + grid.guard[1] - 1 &&
                      math::abs(th + grid.delta[1] - M_PI) <
                          0.1 * grid.delta[1]) {
                    // Here's what's done in the 2D case
                    // dD_dt[0][idx.inc_y()] =
                    //    (-auxH[2][idx]) / grid_ptrs.Ad[0][idx.inc_y()] -
                    //    J[0][idx.inc_y()];
                    dD_dt[0][idx.inc_y()] = ((0.0f - auxH[2][idx]) -
                                             (auxH[1][idx.inc_y()] -
                                              auxH[1][idx.inc_y().dec_z()])) /
                                                grid_ptrs.Ad[0][idx.inc_y()] -
                                            J[0][idx.inc_y()];
                  }

                  dD_dt[1][idx] = -((auxH[2][idx] - auxH[2][idx.dec_x()]) -
                                    (auxH[0][idx] - auxH[0][idx.dec_z()])) /
                                      grid_ptrs.Ad[1][idx] -
                                  J[1][idx];

                  if (pos[1] == grid.guard[1] && is_boundary[2]) {
                    dD_dt[2][idx] = 0.0f;
                  } else {
                    dD_dt[2][idx] = ((auxH[1][idx] - auxH[1][idx.dec_x()]) +
                                     (auxH[0][idx.dec_y()] - auxH[0][idx])) /
                                        grid_ptrs.Ad[2][idx] -
                                    J[2][idx];
                  }
                  // At theta = pi boundary, do an additional update
                  if (pos[1] == grid.dims[1] - grid.guard[1] - 1 &&
                      is_boundary[3]) {
                    dD_dt[2][idx.inc_y()] = 0.0f;
                  }
                }
              });
        },
        *(m_auxH), J, dD_dt, m_ks_grid.get_grid_ptrs());
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::assemble_total_fields() {
  ExecPolicy<Conf>::launch([] LAMBDA(auto et, auto bt, auto e0, auto b0, auto e, auto b) {
    auto ext = ExecPolicy<Conf>::grid().extent();
    ExecPolicy<Conf>::loop(Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto i) {
      for (int c = 0; c < 3; ++c) {
        et[c][i] = e0[c][i] + e[c][i];
        bt[c][i] = b0[c][i] + b[c][i];
      }
    });
  }, *this->Etotal, *this->Btotal, *this->E0, *this->B0, *this->E, *this->B);
  ExecPolicy<Conf>::sync_stream();  // Complete the timed field update.
}

// Integrate the line EMFs before taking either discrete curl. One stored
// macro-average belongs to each coarse edge, including its fine-side incidence.
// Applying h times this rate at every fine tick distributes the coarse flux
// register in time. Ampere subtracts the fresh Esirkepov J on *every* tick:
// its macro contribution is exactly the sum of the fine face transfers.
template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::iterate_subcycled(double dt) {
  if (m_phase == 0 && m_split < int(this->m_grid.dims[0])) {
    const int first = std::max(0, m_split);
    m_aux_begin = first;
    compute_aux_E(*this->B, *this->E);
    compute_aux_H(*this->B, *this->E);
    const int history = m_coarse_history;
    ExecPolicy<Conf>::launch(
        [first, history] LAMBDA(auto e, auto h, auto past) {
          const auto& grid = ExecPolicy<Conf>::grid();
          const int width = grid.dims[0] - first;
          const auto ext = grid.extent();
          ExecPolicy<Conf>::loop(size_t(0), size_t(width) * grid.dims[1], [&] LAMBDA(auto n) {
            const auto idx = Conf::idx(index_t<Conf::dim>(first + n % width, n / width), ext);
            auto& old = past[n];
            for (int c = 0; c < 3; ++c) {
              auto average = [history] LAMBDA(value_t& rate, value_t& prev, value_t& prev2) {
                const value_t now = rate;
                // Adams-Bashforth interval average in difference form. A
                // constant EMF passes unchanged at all three startup orders.
                if (history == 2)
                  rate += (value_t(11)*(now-prev) - value_t(5)*(prev-prev2))/value_t(12);
                else if (history == 1)
                  rate += value_t(0.5)*(now-prev);
                prev2 = history ? prev : now;
                prev = now;
              };
              average(e[c][idx], old.e[c], old.older_e[c]);
              average(h[c][idx], old.h[c], old.older_h[c]);
            }
          });
        }, *m_auxE, *m_auxH, m_edge_history);
    m_coarse_history = std::min(2, m_coarse_history + 1);
  }
  // All predictor stages use the same exterior edge register; the inner
  // edges use the ordinary semi-implicit theta-method iterations. MPI guard
  // exchanges therefore retain their normal stage ordering across the split.
  m_aux_begin = 0;
  m_aux_end = m_split;
  iterate_predictor(dt);
  m_aux_end = std::numeric_limits<int>::max();
  m_phase = (m_phase + 1) % m_ratio;
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::iterate_predictor(
    double dt) {
  iterate_predictor(dt, {});
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::iterate_predictor(
    double dt, const std::function<void(value_t)>& record_flux) {
  // The following implements the 2nd order predictor-corrector scheme, aka Heun
  // method

  using value_t = typename Conf::value_t;

  // Compute the RHS at the current time step n
  compute_dB_dt(*m_dB_dt, *(this->B), *(this->E));
  compute_dD_dt(*m_dD_dt, *(this->B), *(this->E), *(this->J));

  if (record_flux) record_flux(dt * this->m_alpha);

  // Construct the Euler estimate for the next time step n+1 as a single fused
  // kernel over all 6 components: tmp = U^n + dt * dU_dt. Same arithmetic
  // order as the previous copy_from + add_by chain.
  value_t dt_v = dt;
  ExecPolicy<Conf>::launch(
      [dt_v] LAMBDA(auto tmpB, auto tmpD, auto B, auto E, auto dB, auto dD) {
        auto &grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        using idx_t = typename Conf::idx_t;
        ExecPolicy<Conf>::loop(idx_t(0, ext), idx_t(ext.size(), ext),
                               [&] LAMBDA(auto idx) {
                                 for (int c = 0; c < 3; c++) {
                                   tmpB[c][idx] = B[c][idx] + dB[c][idx] * dt_v;
                                   tmpD[c][idx] = E[c][idx] + dD[c][idx] * dt_v;
                                 }
                               });
      },
      *m_tmpB, *m_tmpD, *(this->B), *(this->E), *m_dB_dt, *m_dD_dt);

  // Communicate if necessary. B and D are fused into a single message per
  // direction to halve the exchange count.
  if (this->m_comm != nullptr) {
    typename domain_comm<Conf, ExecPolicy>::guard_fields fields(*m_tmpB);
    fields.append(*m_tmpD);
    this->m_comm->send_guard_cells_on_stream(fields);
  }

  boundary_conditions(*m_tmpD, *m_tmpB);

  // Iterate EC several times
  for (int i = 0; i < 2; i++) {
    // Compute the RHS using new values at n+1
    compute_dB_dt(*m_tmpdB_dt, *m_tmpB, *m_tmpD);
    compute_dD_dt(*m_tmpdD_dt, *m_tmpB, *m_tmpD, *(this->J));

    if (i == 1 && record_flux) record_flux(dt * this->m_beta);

    // Set new B and D at n+1: tmp = U^n + dt*beta*dU_dt(guess) +
    // dt*alpha*dU_dt(n), fused into one kernel with the same left-to-right
    // arithmetic order as the previous copy_from + add_by chain.
    auto& nextB = (i == 1 ? *this->B : *m_tmpB);
    auto& nextD = (i == 1 ? *this->E : *m_tmpD);
    value_t sb = dt * this->m_beta;
    value_t sa = dt * this->m_alpha;
    ExecPolicy<Conf>::launch(
        [sb, sa] LAMBDA(auto tmpB, auto tmpD, auto B, auto E, auto tdB,
                        auto tdD, auto dB, auto dD) {
          auto &grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          using idx_t = typename Conf::idx_t;
          ExecPolicy<Conf>::loop(
              idx_t(0, ext), idx_t(ext.size(), ext), [&] LAMBDA(auto idx) {
                for (int c = 0; c < 3; c++) {
                  tmpB[c][idx] =
                      B[c][idx] + tdB[c][idx] * sb + dB[c][idx] * sa;
                  tmpD[c][idx] =
                      E[c][idx] + tdD[c][idx] * sb + dD[c][idx] * sa;
                }
              });
        },
        nextB, nextD, *(this->B), *(this->E), *m_tmpdB_dt, *m_tmpdD_dt,
        *m_dB_dt, *m_dD_dt);

    // Communicate the result (B and D fused into one message per direction)
    if (this->m_comm != nullptr) {
      typename domain_comm<Conf, ExecPolicy>::guard_fields fields(nextB);
      fields.append(nextD);
      this->m_comm->send_guard_cells_on_stream(fields);
    }

    boundary_conditions(nextD, nextB);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::boundary_conditions(
    vector_field<Conf>& D, vector_field<Conf>& B) {
  if constexpr (Conf::dim == 2) {  // 2D implementation
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[0]) {
      const bool evolve_wall = m_inner_excision;
      typedef typename Conf::idx_t idx_t;
      typedef typename Conf::value_t value_t;
      // Inner boundary inside horizon
      ExecPolicy<Conf>::launch(
          [evolve_wall] LAMBDA(
              auto D, auto B, auto D0, auto B0) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
              auto pos = index_t<Conf::dim>(grid.guard[0], n1);
              auto idx = typename Conf::idx_t(pos, ext);
              auto ghost = idx.dec_x();
              if (evolve_wall) {
                // The solver advances perturbations about the prescribed
                // background. Extend them downwind so the stationary Wald
                // solution remains exact, including at a curved boundary.
                for (int c = 0; c < 3; ++c) {
                  if (c != 0) D[c][ghost] = D[c][idx];
                  B[c][ghost] = B[c][idx];
                }
              } else {
                for (int c = 0; c < 3; ++c) {
                  D[c][ghost] = D[c][idx] + D0[c][idx] - D0[c][ghost];
                  B[c][ghost] = B[c][idx] + B0[c][idx] - B0[c][ghost];
                }
              }
              // B[0][idx.dec_x()] = -B0[0][idx.dec_x()];
              // B[1][idx.dec_x()] = -B0[1][idx.dec_x()];
              // B[2][idx.dec_x()] = -B0[2][idx.dec_x()];
              // D[0][idx.dec_x()] = -D0[0][idx.dec_x()];
              // D[1][idx.dec_x()] = -D0[1][idx.dec_x()];
              // D[2][idx.dec_x()] = -D0[2][idx.dec_x()];
              // B[1][idx] = -B0[1][idx];
              // B[2][idx] = -B0[2][idx];
            });

            // ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
            //   for (int i = 0; i < damping_length; i++) {
            //     int n0 = grid.guard[0] + damping_length - 2 - i;
            //     auto idx = idx_t(index_t<2>(n0, n1), ext);
            //     value_t lambda =
            //         1.0f - damping_coef * cube((value_t)i / (damping_length -
            //         1));
            //     if (damp_to_background) {
            //       D[0][idx] *= lambda;
            //       D[1][idx] *= lambda;
            //       D[2][idx] *= lambda;
            //       B[0][idx] *= lambda;
            //       B[1][idx] *= lambda;
            //       B[2][idx] *= lambda;
            //     } else {
            //       D[0][idx] = lambda * (D[0][idx] + D0[0][idx]) - D0[0][idx];
            //       D[1][idx] = lambda * (D[1][idx] + D0[1][idx]) - D0[1][idx];
            //       D[2][idx] = lambda * (D[2][idx] + D0[2][idx]) - D0[2][idx];
            //       B[0][idx] = lambda * (B[0][idx] + B0[0][idx]) - B0[0][idx];
            //       B[1][idx] = lambda * (B[1][idx] + B0[1][idx]) - B0[1][idx];
            //       B[2][idx] = lambda * (B[2][idx] + B0[2][idx]) - B0[2][idx];
            //     }
            //   }
            // });
          },
          D, B, this->E0, this->B0);
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[2]) {
      // Axis at theta = 0
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto D, auto B) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              auto pos = index_t<Conf::dim>(n0, grid.guard[1]);
              auto idx = typename Conf::idx_t(pos, ext);
              // D[0][idx.dec_y()] = D[0][idx.inc_y()];
              // D[1][idx.dec_x()] = D[1][idx];
              D[2][idx] = 0.0f;
              B[2][idx.dec_y()] = -B[2][idx];
              // B[2][idx] = 0.0f;
              B[1][idx] = 0.0f;
              // B[2][idx.dec_x()] = B[2][idx];
            });
          },
          D, B);
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[3]) {
      // Axis at theta = pi
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto D, auto B) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              auto pos =
                  index_t<Conf::dim>(n0, grid.dims[1] - grid.guard[1] - 1);
              auto idx = typename Conf::idx_t(pos, ext);
              // D[0][idx.inc_y(2)] = D[0][idx];
              // D[1][idx.dec_x()] = D[1][idx];
              D[2][idx.inc_y()] = 0.0f;
              B[2][idx.inc_y()] = -B[2][idx];
              // B[2][idx] = 0.0f;
              B[1][idx.inc_y()] = 0.0f;
              // B[2][idx.dec_x()] = B[2][idx];
            });
          },
          D, B);
    }
  } else if constexpr (Conf::dim == 3) {  // 3D implementation
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[0]) {
      // if (false) {
      int damping_length = m_damping_length_horizon;
      typename Conf::value_t damping_coef = m_damping_coef_horizon;
      // bool damp_to_background = m_damp_to_background;
      bool damp_to_background =
          false;  // always damp to zero inside the horizon
      typedef typename Conf::idx_t idx_t;
      typedef typename Conf::value_t value_t;
      // Inner boundary inside horizon
      ExecPolicy<Conf>::launch(
          [damping_length, damping_coef, damp_to_background] LAMBDA(
              auto D, auto B, auto D0, auto B0) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(grid.guard[0], n1, n2);
                auto idx = typename Conf::idx_t(pos, ext);
                D[0][idx.dec_x()] = D[0][idx] + D0[0][idx] - D0[0][idx.dec_x()];
                D[1][idx.dec_x()] = D[1][idx] + D0[1][idx] - D0[1][idx.dec_x()];
                D[2][idx.dec_x()] = D[2][idx] + D0[2][idx] - D0[2][idx.dec_x()];
                B[0][idx.dec_x()] = B[0][idx] + B0[0][idx] - B0[0][idx.dec_x()];
                B[1][idx.dec_x()] = B[1][idx] + B0[1][idx] - B0[1][idx.dec_x()];
                B[2][idx.dec_x()] = B[2][idx] + B0[2][idx] - B0[2][idx.dec_x()];
              }
            });
          },
          D, B, this->E0, this->B0);
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[2]) {
      // Axis at theta = 0
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto D, auto B, auto D0, auto B0, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(n0, grid.guard[1], n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // D[2][idx] = 0.0f;          // 0.0f;
                // B[2][idx.dec_y()] = 0.0f;  // -B[2][idx];
                // B[1][idx] = 0.0f;          // 0.0f;
                // // Added 4-15-26
                // // In 3D, the near-axis checks in compute_aux_H and compute_aux_E
                // // do not activate all the time; the theta boundaries are typically
                // // too far removed from the axis to trigger them.
                // // This means that the stencil for the Maxwell update can reach into
                // // the guard cells at the theta boundaries, ingesting stale values
                // // of auxiliary fields (which themselves stem from stale values of
                // // the FIDO fields, D and B). To fix this, make sure to set all 6
                // // components of D and B at the theta boundaries.
                // D[0][idx.dec_y()] = 0.0f;  // -D[0][idx]; D[0][idx]; D[0][idx];
                // D[1][idx.dec_y()] = 0.0f;        // 0.0f;      D[1][idx];
                // B[0][idx.dec_y()] = 0.0f;  // -B[0][idx]; B[0][idx]; B[0][idx];

                // // Trying a zero-derivative boundary condition on the total field
                // D[0][idx] = grid_ptrs.Ad[0][idx.inc_y()] * (D[0][idx.inc_y()] + D0[0][idx.inc_y()]) / grid_ptrs.Ad[0][idx] - D0[0][idx];
                // D[2][idx] = grid_ptrs.Ad[2][idx.inc_y()] * (D[2][idx.inc_y()] + D0[2][idx.inc_y()]) / grid_ptrs.Ad[2][idx] - D0[2][idx];
                // B[1][idx] = grid_ptrs.Ab[1][idx.inc_y()] * (B[1][idx.inc_y()] + B0[1][idx.inc_y()]) / grid_ptrs.Ab[1][idx] - B0[1][idx];

                // D[1][idx.dec_y()] = grid_ptrs.Ad[1][idx] * (D[1][idx] + D0[1][idx]) / grid_ptrs.Ad[1][idx.dec_y()] - D0[1][idx.dec_y()];
                // B[0][idx.dec_y()] = grid_ptrs.Ab[0][idx] * (B[0][idx] + B0[0][idx]) / grid_ptrs.Ab[0][idx.dec_y()] - B0[0][idx.dec_y()];
                // B[2][idx.dec_y()] = grid_ptrs.Ab[2][idx] * (B[2][idx] + B0[2][idx]) / grid_ptrs.Ab[2][idx.dec_y()] - B0[2][idx.dec_y()];                

                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // D^r, D^phi, and B^theta lie on the surface of the theta=theta_min boundary
                // D[0][idx] = 0.0f;
                // D[2][idx] = 0.0f;
                // B[1][idx] = 0.0f;
                // D[0][idx.inc_y()] = 0.0f;
                // D[2][idx.inc_y()] = 0.0f;
                // B[1][idx.inc_y()] = 0.0f;
                // // D^theta, B^r, and B^phi lie inside the theta=theta_min boundary
                // D[1][idx.dec_y()] = 0.0f;
                // B[0][idx.dec_y()] = 0.0f;
                // B[2][idx.dec_y()] = 0.0f;
                // D[1][idx] = 0.0f;
                // B[0][idx] = 0.0f;
                // B[2][idx] = 0.0f;

                // D^r, D^phi, and B^theta lie on the surface of the theta=theta_min boundary
                D[0][idx] = 0.0f;
                D[2][idx] = 0.0f;
                B[1][idx] = 0.0f;
                // D^theta, B^r, and B^phi lie on the simulation side of the theta=theta_min boundary
                D[1][idx] = 0.0f;
                B[0][idx] = 0.0f;
                B[2][idx] = 0.0f;
              }
            });
          },
          D, B, this->E0, this->B0, m_ks_grid.get_grid_ptrs());
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[3]) {
      // Axis at theta = pi
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto D, auto B, auto D0, auto B0, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(
                    n0, grid.dims[1] - grid.guard[1] - 1, n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // D[2][idx.inc_y()] = 0.0f;  // 0.0f;
                // B[2][idx.inc_y()] = 0.0f;  // -B[2][idx];
                // B[1][idx.inc_y()] = 0.0f;  // 0.0f;
                // // Added 4-15-26, see comment above on the same date.
                // D[0][idx.inc_y()] = 0.0f;  // -D[0][idx]; D[0][idx]; D[0][idx];
                // D[1][idx.inc_y()] = 0.0f;  // 0.0f;       0.0f;      D[1][idx];
                // B[0][idx.inc_y()] = 0.0f;  // -B[0][idx]; B[0][idx]; B[0][idx];

                // // Trying a zero-derivative boundary condition on the total field
                // D[0][idx.inc_y()] = grid_ptrs.Ad[0][idx] * (D[0][idx] + D0[0][idx]) / grid_ptrs.Ad[0][idx.inc_y()] - D0[0][idx.inc_y()];
                // D[2][idx.inc_y()] = grid_ptrs.Ad[2][idx] * (D[2][idx] + D0[2][idx]) / grid_ptrs.Ad[2][idx.inc_y()] - D0[2][idx.inc_y()];
                // B[1][idx.inc_y()] = grid_ptrs.Ab[1][idx] * (B[1][idx] + B0[1][idx]) / grid_ptrs.Ab[1][idx.inc_y()] - B0[1][idx.inc_y()];

                // D[1][idx.inc_y()] = grid_ptrs.Ad[1][idx] * (D[1][idx] + D0[1][idx]) / grid_ptrs.Ad[1][idx.inc_y()] - D0[1][idx.inc_y()];
                // B[0][idx.inc_y()] = grid_ptrs.Ab[0][idx] * (B[0][idx] + B0[0][idx]) / grid_ptrs.Ab[0][idx.inc_y()] - B0[0][idx.inc_y()];
                // B[2][idx.inc_y()] = grid_ptrs.Ab[2][idx] * (B[2][idx] + B0[2][idx]) / grid_ptrs.Ab[2][idx.inc_y()] - B0[2][idx.inc_y()];

                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // D^r, D^phi, and B^theta lie on the surface of the theta=theta_max boundary
                // D[0][idx.inc_y()] = 0.0f;
                // D[2][idx.inc_y()] = 0.0f;
                // B[1][idx.inc_y()] = 0.0f;
                // D[0][idx] = 0.0f;
                // D[2][idx] = 0.0f;
                // B[1][idx] = 0.0f;
                // // D^theta, B^r, and B^phi lie inside the theta=theta_max boundary
                // D[1][idx.inc_y()] = 0.0f;
                // B[0][idx.inc_y()] = 0.0f;
                // B[2][idx.inc_y()] = 0.0f;
                // D[1][idx] = 0.0f;
                // B[0][idx] = 0.0f;
                // B[2][idx] = 0.0f;

                // D^r, D^phi, and B^theta lie on the surface of the theta=theta_max boundary
                D[0][idx.inc_y()] = 0.0f;
                D[2][idx.inc_y()] = 0.0f;
                B[1][idx.inc_y()] = 0.0f;
                // D^theta, B^r, and B^phi lie on the simulation side of the theta=theta_max boundary
                D[1][idx] = 0.0f;
                B[0][idx] = 0.0f;
                B[2][idx] = 0.0f;
              }
            });
          },
          D, B, this->E0, this->B0, m_ks_grid.get_grid_ptrs());
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy,
                 coord_policy_gr_ks_sph>::aux_boundary_condition_E(
    vector_field<Conf>& auxE) {
  if constexpr (Conf::dim == 3) {
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[2]) {
      // Axis at theta = theta_min
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto auxE, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(n0, grid.guard[1], n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // E_r and E_phi lie on the surface of the theta=theta_min boundary
                // auxE[0][idx] = 0.0f;
                // auxE[2][idx] = 0.0f;
                // auxE[0][idx.inc_y()] = 0.0f;
                // auxE[2][idx.inc_y()] = 0.0f;
                // // E_theta lies inside the theta=theta_min boundary
                // auxE[1][idx.dec_y()] = 0.0f;
                // auxE[1][idx] = 0.0f;

                // E_r and E_phi lie on the surface of the theta=theta_min boundary
                auxE[0][idx] = 0.0f;
                auxE[2][idx] = 0.0f;
                // E_theta lies on the simulation side of the theta=theta_min boundary
                auxE[1][idx] = 0.0f;
              }
            });
          },
          auxE, m_ks_grid.get_grid_ptrs());
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[3]) {
      // Axis at theta = theta_max
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto auxE, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(
                    n0, grid.dims[1] - grid.guard[1] - 1, n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // E_r and E_phi lie on the surface of the theta=theta_max boundary
                // auxE[0][idx.inc_y()] = 0.0f;
                // auxE[2][idx.inc_y()] = 0.0f;
                // auxE[0][idx] = 0.0f;
                // auxE[2][idx] = 0.0f;
                // // E_theta lies inside the theta=theta_max boundary
                // auxE[1][idx.inc_y()] = 0.0f;
                // auxE[1][idx] = 0.0f;

                // E_r and E_phi lie on the surface of the theta=theta_min boundary
                auxE[0][idx.inc_y()] = 0.0f;
                auxE[2][idx.inc_y()] = 0.0f;
                // E_theta lies on the simulation side of the theta=theta_max boundary
                auxE[1][idx] = 0.0f;
              }
            });
          },
          auxE, m_ks_grid.get_grid_ptrs());
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy,
                 coord_policy_gr_ks_sph>::aux_boundary_condition_H(
    vector_field<Conf>& auxH) {
  if constexpr (Conf::dim == 3) {
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[2]) {
      // Axis at theta = theta_min
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto auxH, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(n0, grid.guard[1], n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // H_theta lies on the surface of the theta=theta_min boundary
                // auxH[1][idx] = 0.0f;
                // auxH[1][idx.inc_y()] = 0.0f;
                // // H_r and H_phi lie inside the theta=theta_min boundary
                // auxH[0][idx.dec_y()] = 0.0f;
                // auxH[2][idx.dec_y()] = 0.0f;
                // auxH[0][idx] = 0.0f;
                // auxH[2][idx] = 0.0f;

                // H_theta lies on the surface of the theta=theta_min boundary
                auxH[1][idx] = 0.0f;
                // H_r and H_phi lie on the simulation side of the theta=theta_min boundary
                auxH[0][idx] = 0.0f;
                auxH[2][idx] = 0.0f;
              }
            });
          },
          auxH, m_ks_grid.get_grid_ptrs());
    }
    if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[3]) {
      // Axis at theta = theta_max
      ExecPolicy<Conf>::launch(
          [] LAMBDA(auto auxH, auto grid_ptrs) {
            auto& grid = ExecPolicy<Conf>::grid();
            auto ext = grid.extent();

            ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
              for (int n2 = 0; n2 < grid.dims[2]; n2++) {
                auto pos = index_t<Conf::dim>(
                    n0, grid.dims[1] - grid.guard[1] - 1, n2);
                auto idx = typename Conf::idx_t(pos, ext);
                // // View axis as a perfect conductor: zero all fields on its surface and inside it
                // // Paranoia: touch all the field components
                // //   ...both at the boundary and one cell into the domain
                // // H_theta lies on the surface of the theta=theta_max boundary
                // auxH[1][idx.inc_y()] = 0.0f;
                // auxH[1][idx] = 0.0f;
                // // H_r and H_phi lie inside the theta=theta_max boundary
                // auxH[0][idx.inc_y()] = 0.0f;
                // auxH[2][idx.inc_y()] = 0.0f;
                // auxH[0][idx] = 0.0f;
                // auxH[2][idx] = 0.0f;

                // H_theta lies on the surface of the theta=theta_max boundary
                auxH[1][idx.inc_y()] = 0.0f;
                // H_r and H_phi lie on the simulation side of the theta=theta_max boundary
                auxH[0][idx] = 0.0f;
                auxH[2][idx] = 0.0f;
              }
            });
          },
          auxH, m_ks_grid.get_grid_ptrs());
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy,
                 coord_policy_gr_ks_sph>::update_semi_implicit(double dt,
                                                               double alpha,
                                                               double beta,
                                                               double time) {
  if (m_subcycle)
    iterate_subcycled(dt);
  else
    iterate_predictor(dt);

  if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[1])
    apply_outer_sponge();
  compute_DdotB_J_B();
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::apply_outer_sponge(
    int fine_ticks) {
  if (m_damping_length <= 1) return;
  if constexpr (Conf::dim == 2)
    damping_boundary<Conf, ExecPolicy>(
        *(this->E), *(this->B), *(this->E0), *(this->B0), m_damping_length,
        m_damping_coef, m_damp_to_background, fine_ticks);
  else
    damping_boundary<Conf, ExecPolicy>(*(this->E), *(this->B), *(this->E0),
                                       *(this->B0), m_damping_length,
                                       m_damping_coef, m_damp_to_background);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::update_explicit(
    double dt, double time) {
  update_semi_implicit(dt, 1.0 - this->m_beta, this->m_beta, time);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_divs_e_b() {
  this->divE->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  this->divB->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  auto a = m_a;
  // if (this->m_comm != nullptr) {
  //   this->m_comm->send_guard_cells(*(this->B));
  //   this->m_comm->send_guard_cells(*(this->E));
  // }

  if constexpr (Conf::dim == 2) {  // 2D implementation
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto d, auto b, auto divD, auto divB, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto r =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], false));
                  auto r_s =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], true));
                  auto th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));
                  auto th_s =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));

                  divB[idx] =
                      (b[0][idx.inc_x()] * grid_ptrs.Ab[0][idx.inc_x()] -
                       b[0][idx] * grid_ptrs.Ab[0][idx] +
                       b[1][idx.inc_y()] * grid_ptrs.Ab[1][idx.inc_y()] -
                       b[1][idx] * grid_ptrs.Ab[1][idx]) /
                      grid_ptrs.Ab[2][idx];
                  divD[idx] =
                      (d[0][idx] * grid_ptrs.Ad[0][idx] -
                       d[0][idx.dec_x()] * grid_ptrs.Ad[0][idx.dec_x()] +
                       d[1][idx] * grid_ptrs.Ad[1][idx] -
                       d[1][idx.dec_y()] * grid_ptrs.Ad[1][idx.dec_y()]) /
                      grid_ptrs.Ad[2][idx];
                  if (pos[1] == grid.guard[1] &&
                      math::abs(th_s) < 0.1 * grid.delta[1]) {
                    divD[idx] =
                        (d[0][idx] * grid_ptrs.Ad[0][idx] -
                         d[0][idx.dec_x()] * grid_ptrs.Ad[0][idx.dec_x()] +
                         d[1][idx] * grid_ptrs.Ad[1][idx]) /
                        grid_ptrs.Ad[2][idx];
                  }
                  if (pos[1] == grid.N[1] + grid.guard[1] - 1 &&
                      math::abs(th_s + grid.delta[1] - M_PI) <
                          0.1 * grid.delta[1]) {
                    divD[idx.inc_y()] =
                        (d[0][idx.inc_y()] * grid_ptrs.Ad[0][idx.inc_y()] -
                         d[0][idx.inc_y().dec_x()] *
                             grid_ptrs.Ad[0][idx.inc_y().dec_x()] -
                         d[1][idx] * grid_ptrs.Ad[1][idx]) /
                        grid_ptrs.Ad[2][idx.inc_y()];
                  }
                }
              });
        },
        this->E, this->B, this->divE, this->divB, m_ks_grid.get_grid_ptrs());
  } else if constexpr (Conf::dim == 3) {  // 3D implementation
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto d, auto b, auto divD, auto divB, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto r =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], false));
                  auto r_s =
                      grid_ks_t<Conf>::radius(grid.coord(0, pos[0], true));
                  auto th =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));
                  auto th_s =
                      grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));
                  auto ph = grid_ks_t<Conf>::phi(grid.coord(2, pos[2], false));
                  auto ph_s = grid_ks_t<Conf>::phi(grid.coord(2, pos[2], true));

                  auto dph =
                      grid_ks_t<Conf>::phi(grid.coord(2, pos[2] + 1, true)) -
                      ph_s;

                  // Volume element for divB: at center of cell (i+1/2, j+1/2,
                  // k+1/2)
                  auto dVB = grid_ptrs.Ab[2][idx] * dph;

                  dph = ph -
                        grid_ks_t<Conf>::phi(grid.coord(2, pos[2] - 1, false));
                  // Volume element for divD: at node of cell (i, j, k)
                  auto dVD = grid_ptrs.Ad[2][idx] * dph;

                  divB[idx] =
                      (b[0][idx.inc_x()] * grid_ptrs.Ab[0][idx.inc_x()] -
                       b[0][idx] * grid_ptrs.Ab[0][idx] +
                       b[1][idx.inc_y()] * grid_ptrs.Ab[1][idx.inc_y()] -
                       b[1][idx] * grid_ptrs.Ab[1][idx] +
                       b[2][idx.inc_z()] * grid_ptrs.Ab[2][idx.inc_z()] -
                       b[2][idx] * grid_ptrs.Ab[2][idx]) /
                      dVB;
                  divD[idx] =
                      (d[0][idx] * grid_ptrs.Ad[0][idx] -
                       d[0][idx.dec_x()] * grid_ptrs.Ad[0][idx.dec_x()] +
                       d[1][idx] * grid_ptrs.Ad[1][idx] -
                       d[1][idx.dec_y()] * grid_ptrs.Ad[1][idx.dec_y()] +
                       d[2][idx] * grid_ptrs.Ad[2][idx] -
                       d[2][idx.dec_z()] * grid_ptrs.Ad[2][idx.dec_z()]) /
                      dVD;
                  if (pos[1] == grid.guard[1] &&
                      math::abs(th_s) < 0.1 * grid.delta[1]) {
                    divD[idx] =
                        (d[0][idx] * grid_ptrs.Ad[0][idx] -
                         d[0][idx.dec_x()] * grid_ptrs.Ad[0][idx.dec_x()] +
                         d[1][idx] * grid_ptrs.Ad[1][idx] +
                         d[2][idx] * grid_ptrs.Ad[2][idx] -
                         d[2][idx.dec_z()] * grid_ptrs.Ad[2][idx.dec_z()]) /
                        dVD;
                  }
                  if (pos[1] == grid.N[1] + grid.guard[1] - 1 &&
                      math::abs(th_s + grid.delta[1] - M_PI) <
                          0.1 * grid.delta[1]) {
                    dVD = grid_ptrs.Ad[2][idx.inc_y()] *
                          dph;  // dph doesn't change in theta direction
                    divD[idx.inc_y()] =
                        (d[0][idx.inc_y()] * grid_ptrs.Ad[0][idx.inc_y()] -
                         d[0][idx.inc_y().dec_x()] *
                             grid_ptrs.Ad[0][idx.inc_y().dec_x()] -
                         d[1][idx] * grid_ptrs.Ad[1][idx] +
                         d[2][idx.inc_y()] * grid_ptrs.Ad[2][idx.inc_y()] -
                         d[2][idx.inc_y().dec_z()] *
                             grid_ptrs.Ad[2][idx.inc_y().dec_z()]) /
                        dVD;
                  }
                }
              });
        },
        this->E, this->B, this->divE, this->divB, m_ks_grid.get_grid_ptrs());
  }
  ExecPolicy<Conf>::sync_stream();
  if (this->m_comm != nullptr) {
    typename domain_comm<Conf, ExecPolicy>::guard_fields fields(*this->divB);
    fields.append(*this->divE);
    this->m_comm->send_guard_cells(fields);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_flux() {
  this->flux->init_dev(typename ExecPolicy<Conf>::exec_tag{});
  auto a = m_a;
  if constexpr (Conf::dim == 2) {
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto flux, auto b, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
          ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
            auto r = grid_ks_t<Conf>::radius(grid.template coord<0>(n0, true));

            for (int n1 = grid.guard[1]; n1 < grid.dims[1] - grid.guard[1];
                 n1++) {
              Scalar th =
                  grid_ks_t<Conf>::theta(grid.template coord<1>(n1, false));
              Scalar th_p =
                  grid_ks_t<Conf>::theta(grid.template coord<1>(n1 + 1, true));
              Scalar th_m =
                  grid_ks_t<Conf>::theta(grid.template coord<1>(n1, true));
              // auto dth = th_p - th_m;

              auto pos = index_t<Conf::dim>(n0, n1);
              auto idx = typename Conf::idx_t(pos, ext);

              flux[idx] = flux[idx.dec_y()] +
                          // b[0][idx] * Metric_KS::sqrt_gamma(a, r, th) * dth;
                          b[0][idx] * grid_ptrs.Ab[0][idx];
            }
          });
        },
        this->flux, this->Btotal, m_ks_grid.get_grid_ptrs());
  } else if constexpr (Conf::dim == 3) {
    ExecPolicy<Conf>::launch(
        [a] LAMBDA(auto flux, auto b, auto grid_ptrs) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
          ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
            auto r = grid_ks_t<Conf>::radius(grid.template coord<0>(n0, true));

            for (int n1 = grid.guard[1]; n1 < grid.dims[1] - grid.guard[1];
                 n1++) {
              for (int n2 = grid.guard[2]; n2 < grid.dims[2] - grid.guard[2];
                   n2++) {
                Scalar th =
                    grid_ks_t<Conf>::theta(grid.template coord<1>(n1, false));
                Scalar th_p = grid_ks_t<Conf>::theta(
                    grid.template coord<1>(n1 + 1, true));
                Scalar th_m =
                    grid_ks_t<Conf>::theta(grid.template coord<1>(n1, true));
                // auto dth = th_p - th_m;

                auto pos = index_t<Conf::dim>(n0, n1, n2);
                auto idx = typename Conf::idx_t(pos, ext);

                flux[idx] =
                    flux[idx.dec_y()] +
                    // b[0][idx] * Metric_KS::sqrt_gamma(a, r, th) * dth;
                    b[0][idx] * grid_ptrs.Ab[0][idx];
              }
            }
          });
        },
        this->flux, this->Btotal, m_ks_grid.get_grid_ptrs());
  }
  ExecPolicy<Conf>::sync_stream();
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_EB_sqr() {}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>::compute_DdotB_J_B(
    bool guard_underflow) {
  auto a = m_a;
  ExecPolicy<Conf>::launch(
      [a, guard_underflow] LAMBDA(auto DdotB, auto Bmag, auto Jmag, auto e,
                                  auto b, auto j, auto grid_ptrs) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
        ExecPolicy<Conf>::loop(
            Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
              auto pos = get_pos(idx, ext);
              auto r = grid_ks_t<Conf>::radius(grid.coord(0, pos[0], false));
              auto r_s = grid_ks_t<Conf>::radius(grid.coord(0, pos[0], true));
              auto th = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], false));
              auto th_s = grid_ks_t<Conf>::theta(grid.coord(1, pos[1], true));

              auto sth = std::sin(th_s);
              auto cth = std::cos(th_s);

              vec_t<value_t, 3> e_vec{e[0][idx], e[1][idx], e[2][idx]};
              vec_t<value_t, 3> b_vec{b[0][idx], b[1][idx], b[2][idx]};
              vec_t<value_t, 3> j_vec{j[0][idx], j[1][idx], j[2][idx]};

              DdotB[idx] =
                  Metric_KS::dot_product_u(e_vec, b_vec, a, r, sth, cth);
              // The spatial norm is positive semidefinite. Near underflow,
              // the mixed r-phi product can outlive the squared terms.
              auto b2 = Metric_KS::dot_product_u(b_vec, b_vec, a, r, sth, cth);
              auto j2 = Metric_KS::dot_product_u(j_vec, j_vec, a, r, sth, cth);
              Bmag[idx] =
                  math::sqrt(guard_underflow ? std::max(b2, value_t(0)) : b2);
              Jmag[idx] =
                  math::sqrt(guard_underflow ? std::max(j2, value_t(0)) : j2);
            });
      },
      DdotB, Bmag, Jmag, this->Etotal, this->Btotal, this->J,
      m_ks_grid.get_grid_ptrs());
  ExecPolicy<Conf>::sync_stream();
}

}  // namespace Aperture
