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

#ifndef _GRID_IMPL_H_
#define _GRID_IMPL_H_

#include "core/constant_mem_func.h"
#include "core/domain_info.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "grid.h"
#include "systems/domain_comm.h"
#include "systems/radial_rebalance.h"
#include <exception>

namespace Aperture {

template <typename Conf>
// grid_t<Conf>::grid_t(sim_environment& env,
grid_t<Conf>::grid_t(const domain_info_t<Conf::dim>& domain_info) {
  // Start with some sane defaults so that it doesn't blow up when no parameter
  // is provided
  uint32_t vec_N[Conf::dim];
  for (int i = 0; i < Conf::dim; i++) {
    vec_N[i] = 1;
    this->guard[i] = 1;
    this->sizes[i] = 1.0;
    this->lower[i] = 1.0;
  }

  // Obtain grid parameters from the params store
  sim_env().params().get_array("N", vec_N);
  sim_env().params().get_array("guard", this->guard);
  sim_env().params().get_array("size", this->sizes);
  sim_env().params().get_array("lower", this->lower);
  typename Conf::value_t dt = 0.0f;
  sim_env().params().get_value("dt", dt);

  // Initialize the grid parameters
  for (int i = 0; i < Conf::dim; i++) {
    this->delta[i] = this->sizes[i] / vec_N[i];
    this->inv_delta[i] = 1.0 / this->delta[i];
    this->guard[i] = this->guard[i];
    this->dims[i] = vec_N[i] + 2 * this->guard[i];
    this->N[i] = vec_N[i];
    Logger::print_debug("Dim {} has size {}", i, this->dims[i]);
    if (dt > this->delta[i]) {
      Logger::print_err(
          "dt is larger than the grid spacing in direction {}, which is {}", i,
          this->delta[i]);
      exit(1);
    }
  }

  auto& params = sim_env().params();
  std::vector<int64_t> cuts;
  if (sim_env().is_restart() && params.has("auto_rebalance_radial_cuts") &&
      params.template get_as<bool>("auto_rebalance_radial_cuts", false)) {
    if constexpr (Conf::dim == 2 && !Conf::is_zorder) {
      if (vec_N[0] > INT32_MAX || vec_N[1] > INT32_MAX)
        throw std::invalid_argument("Radial mesh exceeds signed index range");
      detail::radial_layout mesh{{}, int(vec_N[0]), int(vec_N[1]), this->guard[0],
                                 this->guard[1], domain_info.mpi_dims[1]};
      auto selected = detail::rebalance_snapshot(
          sim_env().restart_file(), mesh, domain_info.mpi_dims[0],
          std::is_same_v<typename Conf::idx_t, idx_col_major_t<2>>);
      cuts.assign(selected.begin(), selected.end());
    } else {
      throw std::invalid_argument("Automatic radial cuts require an unpadded 2D grid");
    }
  } else if (params.has("radial_cuts")) {
    cuts = params.template get_as<std::vector<int64_t>>("radial_cuts");
  }
  if (!cuts.empty()) {
    const int ranks = domain_info.mpi_dims[0];
    auto option = [&](const char* key, int fallback) {
      return params.template get_as<int64_t>(key, fallback);
    };
    const auto ds = option("downsample", 1);
    if (Conf::dim != 2 || Conf::is_zorder || int(cuts.size()) != ranks + 1 ||
        cuts.front() != 0 || cuts.back() != vec_N[0] || ds <= 0 ||
        this->guard[0] < 0 || this->guard[1] < 0 ||
        vec_N[1] / domain_info.mpi_dims[1] < this->guard[1] ||
        vec_N[1] % domain_info.mpi_dims[1] ||
        (vec_N[1] / domain_info.mpi_dims[1]) % ds)
      throw std::invalid_argument(
          "radial_cuts needs a 2D unpadded mesh and downsample-aligned slabs "
          "spanning N[0]");
    for (int i = 0; i < ranks; ++i) {
      auto min_width = int64_t(std::max(1, this->guard[0]));
      if (i == 0)
        min_width = std::max(min_width, option("damping_length_horizon", 20));
      if (i == ranks - 1)
        min_width = std::max(min_width, option("damping_length", 20));
      if (cuts[i] < 0 || cuts[i + 1] <= cuts[i] || cuts[i + 1] > INT32_MAX ||
          cuts[i + 1] - cuts[i] < min_width || cuts[i + 1] % ds ||
          uint64_t(cuts[i + 1] - cuts[i] + 2LL * this->guard[0]) *
                  (vec_N[1] / domain_info.mpi_dims[1] +
                   2LL * this->guard[1]) >
              UINT32_MAX)
        throw std::invalid_argument(
            "radial cut violates guard, sponge or downsample bound");
    }
    m_radial_cuts.assign(cuts.begin(), cuts.end());
  }

  // Adjust the grid according to domain decomposition
  for (int d = 0; d < Conf::dim; d++) {
    if (d == 0 && !m_radial_cuts.empty()) {
      const int ir = domain_info.mpi_coord[0], ranks = domain_info.mpi_dims[0];
      this->radial_frames = vec_N[0] % ranks ? 1 : ranks;
      this->radial_frame_width = vec_N[0] / this->radial_frames;
      this->radial_frame_size = this->sizes[0] / this->radial_frames;
      this->radial_origin = this->lower[0];
      this->offset[0] = m_radial_cuts[ir];
      this->N[0] = m_radial_cuts[ir + 1] - m_radial_cuts[ir];
      this->dims[0] = this->N[0] + 2 * this->guard[0];
      this->lower[0] += this->delta[0] * this->offset[0];
      this->sizes[0] = this->delta[0] * this->N[0];
      for (int side = 0; side < 2; ++side) {
        int peer = (ir + (side ? 1 : -1) + ranks) % ranks;
        this->radial_neighbor_width[side] =
            m_radial_cuts[peer + 1] - m_radial_cuts[peer];
      }
      continue;
    }
    this->N[d] /= domain_info.mpi_dims[d];
    this->dims[d] = this->N[d] + 2 * this->guard[d];
    this->sizes[d] /= domain_info.mpi_dims[d];
    this->lower[d] += domain_info.mpi_coord[d] * this->sizes[d];
    this->offset[d] = domain_info.mpi_coord[d] * this->reduced_dim(d);
    // TODO: the z-order case is very ad-hoc. Is there any special
    // repercussions?
    if (Conf::is_zorder) {
      this->dims[d] = next_power_of_two(this->dims[d]);
    }
  }

  // Copy the grid parameters to gpu
// #if defined(GPU_ENABLED) && (defined(__CUDACC__) || defined(__HIPCC__))
#if defined(GPU_ENABLED)
  init_dev_grid<Conf::dim, typename Conf::value_t>(*this);
#endif

  m_ext = this->extent();
}

template <typename Conf>
grid_t<Conf>::grid_t() : grid_t(domain_info_t<Conf::dim>{}) {}

// template <typename Conf>
// grid_t<Conf>::grid_t(const domain_comm<Conf>& comm)
//     : grid_t(comm.domain_info()) {
//   comm.resize_buffers(*this);
// }

template <typename Conf>
grid_t<Conf>::~grid_t() {}

}  // namespace Aperture

#endif  // _GRID_IMPL_H_
