/*
 * Copyright (c) 2022 Alex Chen.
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
#include "framework/environment.h"
#include "framework/system.h"
#include "systems/domain_comm.h"
// #include "systems/helpers/pml_data.hpp"
#include "systems/grid.h"
#include "utils/nonown_ptr.hpp"
#include <functional>
#include <memory>

namespace Aperture {

// Base class for system that updates Maxwell equations
template <typename Conf>
class field_solver_base : public system_t {
 public:
  static std::string name() { return "field_solver"; }

  field_solver_base(const grid_t<Conf>& grid) : m_grid(grid) {}
  virtual ~field_solver_base() {}

  virtual void init() override;
  virtual void update(double dt, uint32_t step) override;
  // virtual void register_data_components() override;
  void register_data_components_impl(MemType type);

  virtual void update_explicit(double dt, double time);
  virtual void update_semi_implicit(double dt, double alpha, double beta,
                                    double time);
  virtual void assemble_total_fields();
  virtual void compute_divs_e_b();
  virtual void compute_flux();
  virtual void compute_EB_sqr();

  // Optional field boundary condition applied to the solver's intermediate (E, B) inside multi-pass
  // updates (iterate_predictor), so a surface BC holds at every pass, not only after the step.
  // Empty by default (no effect); set by a problem's main.cpp. 2026-10-13, wiki debugging/surface-twist-sink.
  using inner_bc_t = std::function<void(vector_field<Conf>&, vector_field<Conf>&, double)>;
  void set_inner_bc(inner_bc_t f) { m_inner_bc = std::move(f); }

 protected:
  const grid_t<Conf>& m_grid;

  nonown_ptr<vector_field<Conf>> E, B, Etotal, Btotal, E0, B0, J;
  // The field J0 is supposed to encapsulate -curl B0
  nonown_ptr<vector_field<Conf>> J0;
  nonown_ptr<vector_field<Conf>> curlB;
  nonown_ptr<scalar_field<Conf>> divE, divB, EdotB, flux, E_sqr, B_sqr;

  bool m_use_implicit = false;
  double m_alpha = 0.45;
  double m_beta = 0.55;
  int m_data_interval = 100;
  bool m_update_e = true;
  bool m_update_b = true;
  bool m_compute_divs = true;
  bool m_compute_energies = true;
  inner_bc_t m_inner_bc;
};

}  // namespace Aperture
