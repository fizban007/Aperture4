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

#include <limits>
#include <functional>

#include "data/fields.h"
#include "framework/environment.h"
#include "framework/system.h"
#include "systems/field_solver_mod.h"
#include "systems/grid_ks.h"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include "utils/nonown_ptr.hpp"

namespace Aperture {

/// System that solves curved spacetime Maxwell equations in spherical
/// Kerr-Schild coordinates
// template <typename Conf>
// class field_solver_gr_ks_cu : public field_solver_cu<Conf> {
template <typename Conf, template <class> class ExecPolicy>
class field_solver_mod<Conf, ExecPolicy, coord_policy_gr_ks_sph>
    : public field_solver_base<Conf> {
 public:
  static std::string name() { return "field_solver"; }
  using value_t = typename Conf::value_t;

  // field_solver_gr_ks_cu(sim_environment& env, const grid_ks_t<Conf>& grid,
  field_solver_mod(const grid_ks_t<Conf>& grid,
               const domain_comm<Conf, ExecPolicy>* comm = nullptr);

  virtual ~field_solver_mod();

  virtual void init() override;
  // virtual void update(double dt, uint32_t step) override;
  virtual void register_data_components() override;

  // void solve_tridiagonal();
  virtual void update_semi_implicit(double dt, double alpha, double beta, double time) override;
  virtual void update_explicit(double dt, double time) override;

  void assemble_total_fields() override;
  virtual void compute_divs_e_b() override;
  virtual void compute_flux() override;
  virtual void compute_EB_sqr() override;
  void compute_DdotB_J_B(bool guard_underflow = false);
  void apply_outer_sponge(int fine_ticks = 1);

  void iterate_predictor(double dt);
  // The two accepted Picard quadrature weights multiply the live Yee line EMFs.
  void iterate_predictor(double dt, const std::function<void(value_t)>& record_flux);
  void compute_aux_E(const vector_field<Conf>& B, const vector_field<Conf>& D);
  void compute_aux_H(const vector_field<Conf>& B, const vector_field<Conf>& D);
  void compute_dD_dt(vector_field<Conf>& dD_dt, const vector_field<Conf>& B,
                     const vector_field<Conf>& D, const vector_field<Conf>& J);
  void compute_dB_dt(vector_field<Conf>& dB_dt, const vector_field<Conf>& B,
                     const vector_field<Conf>& D);
  void boundary_conditions(vector_field<Conf>& D, vector_field<Conf>& B);
  void aux_boundary_condition_E(vector_field<Conf>& auxE);
  void aux_boundary_condition_H(vector_field<Conf>& auxH);

  // void horizon_boundary(vector_field<Conf>& D, vector_field<Conf>& B);
  // Public only because nvcc does not allow an extended __device__ lambda in a
  // private or protected member function.
  void iterate_subcycled(double dt);

  // Public only because nvcc does not allow a private or protected nested type
  // in the template arguments of a __global__ kernel.
  struct edge_history {
    value_t e[3], h[3], older_e[3], older_h[3];
  };
  // Half steps are evaluated from the original cell coordinate. Rounding a
  // neighboring center/stagger instead changes the metric in single precision.
  struct radial_samples {
    value_t center, stagger, center_lo, center_hi, stagger_lo, stagger_hi;
  };
  struct polar_samples {
    value_t sin_center, cos_center, sin_stagger, cos_stagger;
  };

 private:
  bool m_subcycle = false;
  int m_ratio = 2, m_split = 0;
  int m_phase = 0, m_coarse_history = 0;
  int m_aux_begin = 0;
  buffer<edge_history> m_edge_history;
  int m_aux_end = std::numeric_limits<int>::max();

  float m_a = 0.99;  // BH spin parameter a
  float m_damping_coef = 0.001;
  int m_damping_length = 20;
  int m_damping_length_horizon = 20;
  float m_damping_coef_horizon = 0.001;
  bool m_damp_to_background = true;
  bool m_inner_excision = false;
  const grid_ks_t<Conf>& m_ks_grid;
  const domain_comm<Conf, ExecPolicy>* m_comm = nullptr;

  nonown_ptr<scalar_field<Conf>> DdotB, Bmag, Jmag;

  // typename Conf::multi_array_t m_tmp_th_field, m_tmp_prev_field, m_tmp_predictor;
  // buffer<typename Conf::value_t> m_tri_dl, m_tri_d, m_tri_du, sp_buffer;
  // std::unique_ptr<vector_field<Conf>> m_prev_D, m_prev_B, m_new_D, m_new_B;
  std::unique_ptr<vector_field<Conf>> m_dD_dt, m_dB_dt;
  std::unique_ptr<vector_field<Conf>> m_tmpD, m_tmpB;
  std::unique_ptr<vector_field<Conf>> m_tmpdD_dt, m_tmpdB_dt;
  // Auxiliary fields E and H
  // std::unique_ptr<vector_field<Conf>> m_auxE, m_auxH;
  nonown_ptr<vector_field<Conf>> m_auxE, m_auxH;
  buffer<radial_samples> m_radius;
  buffer<polar_samples> m_polar;
};

}  // namespace Aperture
