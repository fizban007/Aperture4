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

#include "core/multi_array_exp.hpp"
#include "core/ndsubset.hpp"
#include "core/ndsubset_dev.hpp"
#include "field_solver_sph.h"
#include "systems/helpers/finite_diff_helper.hpp"
#include "utils/double_buffer.h"
#include "utils/logger.h"
#include <stdexcept>
#include <string>

namespace Aperture {

namespace {

const int diff_order = 2;

template <int Dim>
using fd = finite_diff<Dim, diff_order>;

template <typename Conf, template <class> class ExecPolicy>
void
compute_double_circ(vector_field<Conf>& result, const vector_field<Conf>& b,
                    const grid_sph_t<Conf>& grid, typename Conf::value_t coef) {
  if CONST_EXPR (Conf::dim == 2) {
    // kernel_launch(
    ExecPolicy<Conf>::launch(
        [coef] LAMBDA(auto result, auto b, auto gp) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n : grid_stride_range(0, ext.size())) {
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                // auto idx = typename Conf::idx_t(n, ext);
                // auto pos = idx.get_pos();
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto idx_mx = idx.dec_x();
                  auto idx_my = idx.dec_y();
                  auto idx_px = idx.inc_x();
                  auto idx_py = idx.inc_y();
                  auto idx_pymx = idx.inc_y().dec_x();
                  auto idx_pxmy = idx.inc_x().dec_y();
                  result[0][idx] =
                      coef *
                      (gp.le[2][idx_py] *
                           fd<Conf::dim>::circ2(b, gp.lb, idx_pymx, idx, idx_py,
                                                idx_py) /
                           gp.Ae[2][idx_py] -
                       gp.le[2][idx] *
                           fd<Conf::dim>::circ2(b, gp.lb, idx_mx, idx_my, idx,
                                                idx) /
                           gp.Ae[2][idx]) /
                      gp.Ab[0][idx];

                  result[1][idx] =
                      coef *
                      (gp.le[2][idx] *
                           fd<Conf::dim>::circ2(b, gp.lb, idx_mx, idx_my, idx,
                                                idx) /
                           gp.Ae[2][idx] -
                       gp.le[2][idx_px] *
                           fd<Conf::dim>::circ2(b, gp.lb, idx, idx_pxmy, idx_px,
                                                idx_px) /
                           gp.Ae[2][idx_px]) /
                      gp.Ab[1][idx];
                  // Take care of axis boundary
                  Scalar theta = grid.template coord<1>(pos[1], true);
                  if (abs(theta) < 0.1 * grid.delta[1]) {
                    result[1][idx] = 0.0f;
                  }

                  result[2][idx] =
                      coef *
                      (gp.le[0][idx] *
                           fd<Conf::dim>::circ0(b, gp.lb, idx_my, idx) /
                           gp.Ae[0][idx_py] -
                       gp.le[0][idx_py] *
                           fd<Conf::dim>::circ0(b, gp.lb, idx, idx_py) /
                           gp.Ae[0][idx] +
                       gp.le[1][idx_px] *
                           fd<Conf::dim>::circ1(b, gp.lb, idx, idx_px) /
                           gp.Ae[1][idx_px] -
                       gp.le[1][idx] *
                           fd<Conf::dim>::circ1(b, gp.lb, idx_mx, idx) /
                           gp.Ae[1][idx]) /
                      gp.Ab[2][idx];
                }
              });
        },
        result, b, grid.get_grid_ptrs());
    ExecPolicy<Conf>::sync();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
compute_implicit_rhs(vector_field<Conf>& result, const vector_field<Conf>& e,
                     const vector_field<Conf>& j, const grid_sph_t<Conf>& grid,
                     typename Conf::value_t alpha, typename Conf::value_t beta,
                     typename Conf::value_t dt) {
  if constexpr (Conf::dim == 2) {
    auto ext = grid.extent();
    // kernel_launch(
    ExecPolicy<Conf>::launch(
        [alpha, beta, dt, ext] LAMBDA(auto result, auto e, auto j, auto gp) {
          auto& grid = ExecPolicy<Conf>::grid();
          // gp is short for grid_ptrs
          // for (auto n : grid_stride_range(0, ext.size())) {
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                // auto idx = result[0].idx_at(n, ext);
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto idx_py = idx.inc_y();
                  result[0][idx] +=
                      -dt *
                      (fd<Conf::dim>::circ0(e, gp.le, idx, idx_py) -
                       dt * beta *
                           fd<Conf::dim>::circ0(j, gp.le, idx, idx_py)) /
                      gp.Ab[0][idx];

                  auto idx_px = idx.inc_x();
                  result[1][idx] +=
                      -dt *
                      (fd<Conf::dim>::circ1(e, gp.le, idx, idx_px) -
                       dt * beta *
                           fd<Conf::dim>::circ1(j, gp.le, idx, idx_px)) /
                      gp.Ab[1][idx];

                  // Take care of axis boundary
                  Scalar theta = grid.template coord<1>(pos[1], true);
                  if (math::abs(theta) < 0.1 * grid.delta[1]) {
                    result[1][idx] = 0.0f;
                  }

                  result[2][idx] +=
                      -dt *
                      (fd<Conf::dim>::circ2(e, gp.le, idx, idx, idx_px,
                                            idx_py) -
                       dt * beta *
                           fd<Conf::dim>::circ2(j, gp.le, idx, idx, idx_px,
                                                idx_py)) /
                      gp.Ab[2][idx];
                }
              });
        },
        result, e, j, grid.get_grid_ptrs());
    ExecPolicy<Conf>::sync();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
axis_boundary_e(vector_field<Conf>& e, const grid_sph_t<Conf>& grid) {
  auto ext = grid.extent();
  // kernel_launch(
  ExecPolicy<Conf>::launch(
      [ext] LAMBDA(auto e) {
        auto& grid = ExecPolicy<Conf>::grid();
        // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
        ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
          auto n1_0 = grid.guard[1];
          auto n1_pi = grid.dims[1] - grid.guard[1];
          if (math::abs(grid.template coord<1>(n1_0, true)) <
              0.1f * grid.delta[1]) {
            // At the theta = 0 axis
            // Set E_phi and B_theta to zero
            auto idx = Conf::idx(index_t<Conf::dim>(n0, n1_0), ext);
            e[2][idx] = 0.0f;
            // e[1][idx] = 0.0;
            e[1][idx.dec_y()] = e[1][idx];
            // e[0][idx] = 0.0f;
          }
          // printf("boundary pi at %f\n", grid.template coord<1>(n1_pi, true));
          if (math::abs(grid.template coord<1>(n1_pi, true) - M_PI) <
              0.1f * grid.delta[1]) {
            // At the theta = pi axis
            auto idx = Conf::idx(index_t<Conf::dim>(n0, n1_pi), ext);
            e[2][idx] = 0.0f;
            // e[1][idx] = 0.0;
            e[1][idx] = e[1][idx.dec_y()];
            // e[0][idx] = 0.0f;
          }
        });
      },
      e);
  ExecPolicy<Conf>::sync();
}

template <typename Conf, template <class> class ExecPolicy>
void
axis_boundary_b(vector_field<Conf>& b, const grid_sph_t<Conf>& grid) {
  auto ext = grid.extent();
  ExecPolicy<Conf>::launch(
      // kernel_launch(
      [ext] LAMBDA(auto b) {
        auto& grid = ExecPolicy<Conf>::grid();
        // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
        ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
          auto n1_0 = grid.guard[1];
          auto n1_pi = grid.dims[1] - grid.guard[1];
          if (math::abs(grid.template coord<1>(n1_0, true)) <
              0.1f * grid.delta[1]) {
            // At the theta = 0 axis

            // Set E_phi and B_theta to zero
            auto idx = Conf::idx(index_t<Conf::dim>(n0, n1_0), ext);
            b[1][idx] = 0.0;
            b[2][idx.dec_y()] = b[2][idx];
            // b[2][idx.dec_y()] = 0.0;
            b[0][idx.dec_y()] = b[0][idx];
          }
          // printf("boundary pi at %f\n", grid.template coord<1>(n1_pi, true));
          if (math::abs(grid.template coord<1>(n1_pi, true) - M_PI) <
              0.1f * grid.delta[1]) {
            // At the theta = pi axis
            auto idx = Conf::idx(index_t<Conf::dim>(n0, n1_pi), ext);
            b[1][idx] = 0.0;
            b[2][idx] = b[2][idx.dec_y()];
            // b[2][idx] = 0.0;
            b[0][idx] = b[0][idx.dec_y()];
          }
        });
      },
      b);
  ExecPolicy<Conf>::sync();
}

template <typename Conf, template <class> class ExecPolicy>
void
damping_boundary(vector_field<Conf>& e, vector_field<Conf>& b,
                 int damping_length, typename Conf::value_t damping_coef) {
  typedef typename Conf::idx_t idx_t;
  typedef typename Conf::value_t value_t;
  // kernel_launch(
  ExecPolicy<Conf>::launch(
      [damping_length, damping_coef] LAMBDA(auto e, auto b) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();
        // for (auto n1 : grid_stride_range(0, grid.dims[1])) {
        ExecPolicy<Conf>::loop(0, grid.dims[1], [&] LAMBDA(auto n1) {
          for (int i = 0; i < damping_length - 1; i++) {
            int n0 = grid.dims[0] - damping_length + i;
            auto idx = idx_t(index_t<2>(n0, n1), ext);
            value_t lambda =
                1.0f - damping_coef * cube((value_t)i / (damping_length - 1));
            e[0][idx] *= lambda;
            e[1][idx] *= lambda;
            e[2][idx] *= lambda;
            b[1][idx] *= lambda;
            b[2][idx] *= lambda;
          }
        });
      },
      e, b);
  ExecPolicy<Conf>::sync();
}

}  // namespace

template <typename Conf, template <class> class ExecPolicy>
field_solver<Conf, ExecPolicy, coord_policy_spherical>::field_solver(
    const grid_sph_t<Conf>& grid, const domain_comm<Conf, ExecPolicy>* comm)
    : field_solver_base<Conf>(grid), m_grid_sph(grid), m_comm(comm) {
  ExecPolicy<Conf>::set_grid(this->m_grid);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::init() {
  field_solver_base<Conf>::init();

  sim_env().params().get_value("damping_length", m_damping_length);
  sim_env().params().get_value("damping_coef", m_damping_coef);

  // sph_solver picks the update used when use_implicit = true:
  //   "semi_implicit" (default): the double-curl semi-implicit scheme (alpha, beta); can step past the CFL limit.
  //   "predictor_corrector": iterative Heun predictor-corrector (iterate_predictor), 7 corrector passes, which
  //   converge only for beta dt |curl curl| below about 1 (i.e. near the CFL limit); calls the problem's
  //   set_inner_bc hook at every pass.
  std::string sph_solver = "semi_implicit";
  sim_env().params().get_value("sph_solver", sph_solver);
  if (sph_solver == "predictor_corrector") {
    m_predictor_corrector = true;
  } else if (sph_solver != "semi_implicit") {
    throw std::runtime_error("sph_solver must be \"semi_implicit\" or \"predictor_corrector\"");
  }
  if (this->m_use_implicit)
    Logger::print_info("Spherical field solver: implicit update = {}", sph_solver);

  auto type = ExecPolicy<Conf>::data_mem_type();
  // Time derivatives: used by the explicit update and the predictor-corrector
  m_dB_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::face_centered, type);
  m_dE_dt = std::make_unique<vector_field<Conf>>(
      this->m_grid, field_type::edge_centered, type);

  if (this->m_use_implicit && m_predictor_corrector) {
    m_tmpB = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::face_centered, type);
    m_tmpE = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::edge_centered, type);
    m_tmpdB_dt = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::face_centered, type);
    m_tmpdE_dt = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::edge_centered, type);
  } else if (this->m_use_implicit) {
    m_tmp_b1 = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::face_centered, type);
    m_tmp_b2 = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::face_centered, type);
    m_bnew = std::make_unique<vector_field<Conf>>(
        this->m_grid, field_type::face_centered, type);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy,
             coord_policy_spherical>::register_data_components() {
  auto type = ExecPolicy<Conf>::data_mem_type();

  field_solver_base<Conf>::register_data_components_impl(type);
  // curl B (edge-centered), written by compute_dE_dt; output and readable by other systems through "curlB".
  // Registered here, not in field_solver_base, so other solvers do not carry an all-zero field.
  curlB = sim_env().register_data<vector_field<Conf>>(
      "curlB", this->m_grid, field_type::edge_centered, type);

  // compute_EB_sqr() is a no-op for this solver, so E_sqr / B_sqr would be
  // written as all-zero fields.  Keep them out of the output instead.
  this->E_sqr->skip_output(true);
  this->B_sqr->skip_output(true);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::update_explicit(
    double dt, double time) {
  if (time < TINY)
    compute_b_update_explicit(*(this->B), *(this->E), 0.5 * dt);
  else
    compute_b_update_explicit(*(this->B), *(this->E), dt);

  // Communicate B guard cells
  if (this->m_comm != nullptr) this->m_comm->send_guard_cells(*(this->B));
  axis_boundary_b<Conf, ExecPolicy>(*(this->B), m_grid_sph);

  compute_e_update_explicit(*(this->E), *(this->B), *(this->J), dt);
  axis_boundary_e<Conf, ExecPolicy>(*(this->E), m_grid_sph);

  // Communicate E guard cells
  if (this->m_comm != nullptr) this->m_comm->send_guard_cells(*(this->E));

  // apply coordinate boundary condition
  if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[1]) {
    damping_boundary<Conf, ExecPolicy>(*(this->E), *(this->B), m_damping_length,
                                       m_damping_coef);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::update_double_curl(
    double dt, double alpha, double beta) {
  // The double-curl semi-implicit update (the develop version of update_semi_implicit, kept as the default)
  // set m_tmp_b1 to B
  m_tmp_b1->copy_from(*(this->B));

  // Assemble the RHS
  compute_double_circ<Conf, ExecPolicy>(*m_tmp_b2, *m_tmp_b1, m_grid_sph,
                                        -alpha * beta * dt * dt);
  m_tmp_b1->add_by(*m_tmp_b2);

  // Send guard cells for m_tmp_b1
  if (this->m_comm != nullptr) this->m_comm->send_guard_cells(*m_tmp_b1);

  compute_implicit_rhs<Conf, ExecPolicy>(*m_tmp_b1, *(this->E), *(this->J),
                                         m_grid_sph, alpha, beta, dt);
  axis_boundary_b<Conf, ExecPolicy>(*m_tmp_b1, m_grid_sph);
  // m_tmp_b1->add_by(*(this->B0), -1.0);

  // Since we need to iterate, define a double buffer to switch quickly between
  // operand and result.
  m_bnew->copy_from(*m_tmp_b1);
  // m_tmp_b1->add_by(*(this->B0), -1.0);
  auto buf = make_double_buffer(*m_tmp_b1, *m_tmp_b2);
  for (int i = 0; i < 5; i++) {
    // Double curl of main -> alt
    compute_double_circ<Conf, ExecPolicy>(buf.alt(), buf.main(), m_grid_sph,
                                          -beta * beta * dt * dt);

    if (this->m_comm != nullptr) this->m_comm->send_guard_cells(buf.alt());
    axis_boundary_b<Conf, ExecPolicy>(buf.alt(), m_grid_sph);
    this->m_bnew->add_by(buf.alt());

    buf.swap();
  }
  // Communicate B new
  if (this->m_comm != nullptr) this->m_comm->send_guard_cells(*m_bnew);

  // m_bnew now holds B^{n+1}
  // add_alpha_beta_cu(buffer.main(), *(this->B), *(this->m_bnew), alpha, beta);
  select(typename ExecPolicy<Conf>::exec_tag{}, buf.main()[0]) =
      alpha * this->B->at(0) + beta * m_bnew->at(0);
  select(typename ExecPolicy<Conf>::exec_tag{}, buf.main()[1]) =
      alpha * this->B->at(1) + beta * m_bnew->at(1);
  select(typename ExecPolicy<Conf>::exec_tag{}, buf.main()[2]) =
      alpha * this->B->at(2) + beta * m_bnew->at(2);

  // buf.main() now holds alpha*B^n + beta*B^{n+1}. Compute E explicitly from
  // this
  compute_e_update_explicit(*(this->E), buf.main(), *(this->J), dt);
  axis_boundary_e<Conf, ExecPolicy>(*(this->E), m_grid_sph);

  // Communicate E
  if (this->m_comm != nullptr) this->m_comm->send_guard_cells(*(this->E));

  // this->B->copy_from(*m_bnew);
  this->B->copy_from(buf.main());
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::update_semi_implicit(
    double dt, double alpha, double beta, double time) {
  if (m_predictor_corrector)
    iterate_predictor(dt, time);
  else
    update_double_curl(dt, alpha, beta);

  // apply damping boundary condition at outer boundary
  if (this->m_comm == nullptr || this->m_comm->domain_info().is_boundary[1]) {
    damping_boundary<Conf, ExecPolicy>(*(this->E), *(this->B), m_damping_length,
                                       m_damping_coef);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::compute_divs_e_b() {
  vec_t<bool, Conf::dim * 2> is_boundary;
  is_boundary.set(true);
  if (m_comm != nullptr) {
    is_boundary = m_comm->domain_info().is_boundary;
  }
  ExecPolicy<Conf>::launch(
      [is_boundary] LAMBDA(auto divE, auto divB, auto e, auto b, auto gp) {
        auto& grid = ExecPolicy<Conf>::grid();
        auto ext = grid.extent();

        ExecPolicy<Conf>::loop(
            Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
              auto pos = get_pos(idx, ext);
              if (grid.is_in_bound(pos)) {
                auto idx_mx = idx.dec_x();
                auto idx_my = idx.dec_y();

                divE[idx] = (e[0][idx] * gp.Ae[0][idx] -
                             e[0][idx_mx] * gp.Ae[0][idx_mx] +
                             e[1][idx] * gp.Ae[1][idx] -
                             e[1][idx_my] * gp.Ae[1][idx_my]) /
                            (gp.dV[idx] * grid.delta[0] * grid.delta[1]);
                auto idx_px = idx.inc_x();
                auto idx_py = idx.inc_y();

                divB[idx] = (b[0][idx_px] * gp.Ab[0][idx_px] -
                             b[0][idx] * gp.Ab[0][idx] +
                             b[1][idx_py] * gp.Ab[1][idx_py] -
                             b[1][idx] * gp.Ab[1][idx]) /
                            (gp.dV[idx] * grid.delta[0] * grid.delta[1]);

                if (is_boundary[0] && pos[0] == grid.guard[0])
                  divE[idx] = divB[idx] = 0.0f;
                if (is_boundary[1] &&
                    pos[0] == grid.dims[0] - grid.guard[0] - 1)
                  divE[idx] = divB[idx] = 0.0f;
                if (is_boundary[2] && pos[1] == grid.guard[1])
                  divE[idx] = divB[idx] = 0.0f;
                if (is_boundary[3] &&
                    pos[1] == grid.dims[1] - grid.guard[1] - 1)
                  divE[idx] = divB[idx] = 0.0f;
              }
            });
      },
      this->divE, this->divB, this->E, this->B, m_grid_sph.get_grid_ptrs());
  ExecPolicy<Conf>::sync();
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::compute_flux() {
  if (Conf::dim == 2) {
    this->flux->init();

    ExecPolicy<Conf>::launch(
        [] LAMBDA(auto flux, auto b, auto gp) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          // for (auto n0 : grid_stride_range(0, grid.dims[0])) {
          ExecPolicy<Conf>::loop(0, grid.dims[0], [&] LAMBDA(auto n0) {
            for (int n1 = grid.guard[1]; n1 < grid.dims[1] - grid.guard[1];
                 n1++) {
              auto pos = index_t<Conf::dim>(n0, n1);
              auto idx = typename Conf::idx_t(pos, ext);
              flux[idx] = flux[idx.dec_y()] + b[0][idx] * gp.Ab[0][idx];
            }
          });
        },
        this->flux, this->B, m_grid_sph.get_grid_ptrs());
    ExecPolicy<Conf>::sync();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::compute_EB_sqr() {}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::compute_dB_dt(
    vector_field<Conf>& dB_dt, const vector_field<Conf>& E) {
  if constexpr (Conf::dim == 2) {
    dB_dt.init();
    ExecPolicy<Conf>::launch(
        [] LAMBDA(auto dB_dt, auto e, auto gp) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto idx_py = idx.inc_y();
                  dB_dt[0][idx] =
                      -fd<Conf::dim>::circ0(e, gp.le, idx, idx_py) /
                      gp.Ab[0][idx];

                  auto idx_px = idx.inc_x();
                  dB_dt[1][idx] =
                      -fd<Conf::dim>::circ1(e, gp.le, idx, idx_px) /
                      gp.Ab[1][idx];
                  // Take care of axis boundary, B_th = 0
                  Scalar theta = grid.template coord<1>(pos[1], true);
                  if (math::abs(theta) < 0.1f * grid.delta[1]) {
                    dB_dt[1][idx] = 0.0f;
                  }

                  dB_dt[2][idx] =
                      -fd<Conf::dim>::circ2(e, gp.le, idx, idx, idx_px,
                                            idx_py) /
                      gp.Ab[2][idx];
                }
              });
        },
        dB_dt, E, m_grid_sph.get_grid_ptrs());
    ExecPolicy<Conf>::sync();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::compute_dE_dt(
    vector_field<Conf>& dE_dt, vector_field<Conf>& curlB,
    const vector_field<Conf>& B,
    const vector_field<Conf>& J) {
  if constexpr (Conf::dim == 2) {
    dE_dt.init();
    ExecPolicy<Conf>::launch(
        [] LAMBDA(auto dE_dt, auto cb, auto b, auto j, auto gp) {
          auto& grid = ExecPolicy<Conf>::grid();
          auto ext = grid.extent();
          ExecPolicy<Conf>::loop(
              Conf::begin(ext), Conf::end(ext), [&] LAMBDA(auto idx) {
                auto pos = get_pos(idx, ext);
                if (grid.is_in_bound(pos)) {
                  auto idx_my = idx.dec_y();
                  auto cB0 = fd<Conf::dim>::circ0(b,gp.lb,idx_my,idx) /
                                gp.Ae[0][idx];
                  cb[0][idx] = cB0;
                  dE_dt[0][idx] = cB0 - j[0][idx];
                      // fd<Conf::dim>::circ0(b, gp.lb, idx_my, idx) /
                      //     gp.Ae[0][idx] -
                      // j[0][idx];

                  auto idx_mx = idx.dec_x();
                  auto cB1 = fd<Conf::dim>::circ1(b, gp.lb, idx_mx, idx) /
                                gp.Ae[1][idx];
                  cb[1][idx] = cB1;
                  dE_dt[1][idx] = cB1 - j[1][idx];
                  // dE_dt[1][idx] =
                  //     fd<Conf::dim>::circ1(b, gp.lb, idx_mx, idx) /
                  //         gp.Ae[1][idx] -
                  //     j[1][idx];
                  auto cB2 = fd<Conf::dim>::circ2(b, gp.lb, idx_mx, idx_my, idx, idx) /
                                gp.Ae[2][idx];
                  cb[2][idx] = cB2;
                  dE_dt[2][idx] = cB2 - j[2][idx];
                  // dE_dt[2][idx] =
                  //     fd<Conf::dim>::circ2(b, gp.lb, idx_mx, idx_my, idx,
                  //                          idx) /
                  //         gp.Ae[2][idx] -
                  //     j[2][idx];
                  // Take care of axis boundary, setting dE_phi to zero
                  Scalar theta = grid.coord(1, pos[1], true);
                  if (math::abs(theta) < 0.1f * grid.delta[1]) {
                    dE_dt[2][idx] = 0.0f;
                  }
                }
                // extra work for the theta = pi axis
                Scalar theta = grid.coord(1, pos[1], true);
                if (math::abs(theta - M_PI) < 0.1f * grid.delta[1]) {
                  auto idx_my = idx.dec_y();
                  dE_dt[0][idx] =
                      fd<Conf::dim>::circ0(b, gp.lb, idx_my, idx) /
                          gp.Ae[0][idx] -
                      j[0][idx];
                }
              });
        },
        dE_dt, curlB, B, J, m_grid_sph.get_grid_ptrs());
    ExecPolicy<Conf>::sync();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::iterate_predictor(
    double dt, double time) {
  // The following implements the 2nd order predictor-corrector scheme, aka Heun
  // method, mirroring the GR Kerr-Schild iterative technique.

  // Compute the RHS at the current time step n
  compute_dB_dt(*m_dB_dt, *(this->E));
  compute_dE_dt(*m_dE_dt, *curlB, *(this->B), *(this->J));

  // Construct the Euler estimate for the next time step n+1
  m_tmpB->copy_from(*(this->B));
  m_tmpE->copy_from(*(this->E));
  m_tmpB->add_by(*m_dB_dt, dt);
  m_tmpE->add_by(*m_dE_dt, dt);

  // Communicate if necessary
  if (this->m_comm != nullptr) {
    this->m_comm->send_guard_cells(*m_tmpB);
    this->m_comm->send_guard_cells(*m_tmpE);
  }

  axis_boundary_b<Conf, ExecPolicy>(*m_tmpB, m_grid_sph);
  axis_boundary_e<Conf, ExecPolicy>(*m_tmpE, m_grid_sph);
  // problem's surface BC on the predicted fields (2026-10-13; empty hook = old behaviour)
  if (this->m_inner_bc) this->m_inner_bc(*m_tmpE, *m_tmpB, time);

  // Iterate EC several times
  for (int i = 0; i < 7; i++) {
    // Compute the RHS using new values at n+1
    compute_dB_dt(*m_tmpdB_dt, *m_tmpE);
    compute_dE_dt(*m_tmpdE_dt, *curlB, *m_tmpB, *(this->J));

    // Set new B and E at n+1
    m_tmpB->copy_from(*(this->B));
    m_tmpE->copy_from(*(this->E));
    m_tmpB->add_by(*m_tmpdB_dt, dt * this->m_beta);
    m_tmpB->add_by(*m_dB_dt, dt * this->m_alpha);
    m_tmpE->add_by(*m_tmpdE_dt, dt * this->m_beta);
    m_tmpE->add_by(*m_dE_dt, dt * this->m_alpha);

    // Communicate the result
    if (this->m_comm != nullptr) {
      this->m_comm->send_guard_cells(*m_tmpB);
      this->m_comm->send_guard_cells(*m_tmpE);
    }

    axis_boundary_b<Conf, ExecPolicy>(*m_tmpB, m_grid_sph);
    axis_boundary_e<Conf, ExecPolicy>(*m_tmpE, m_grid_sph);
    // problem's surface BC after every corrector pass (2026-10-13)
    if (this->m_inner_bc) this->m_inner_bc(*m_tmpE, *m_tmpB, time);
  }

  this->E->copy_from(*m_tmpE);
  this->B->copy_from(*m_tmpB);
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::
    compute_b_update_explicit(vector_field<Conf>& B,
                              const vector_field<Conf>& E, double dt) {
  if constexpr (Conf::dim == 2) {
    // Reuse compute_dB_dt and then add in place
    compute_dB_dt(*m_dB_dt, E);
    B.add_by(*m_dB_dt, dt);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
field_solver<Conf, ExecPolicy, coord_policy_spherical>::
    compute_e_update_explicit(vector_field<Conf>& E,
                              const vector_field<Conf>& B,
                              const vector_field<Conf>& J, double dt) {
  if constexpr (Conf::dim == 2) {
    // Reuse compute_dE_dt and then add in place
    compute_dE_dt(*m_dE_dt, *curlB, B, J);
    E.add_by(*m_dE_dt, dt);
  }
}

}  // namespace Aperture
