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

#include "core/constant_mem_func.h"
#include "core/detail/multi_array_helpers.h"
#include "domain_comm.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "framework/params_store.h"
#include "utils/logger.h"
#include "utils/timer.h"

#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>  // Needed for CUDA-aware check
#endif

// GPU-aware transport is the existing HIP default. Builds without device MPI
// can stage the same wire format through pinned host buffers.
#ifndef USE_GPU_AWARE_MPI
#define USE_GPU_AWARE_MPI true
#endif

#if (CUDA_ENABLED && USE_GPU_AWARE_MPI && defined(MPIX_CUDA_AWARE_SUPPORT) && \
    MPIX_CUDA_AWARE_SUPPORT) || (HIP_ENABLED && USE_GPU_AWARE_MPI)
#pragma message "CUDA-aware MPI found!"
constexpr bool use_cuda_mpi = true;
#else
constexpr bool use_cuda_mpi = false;
#endif

namespace Aperture {

namespace detail {

// The wire layout is component-major, with each slab in column-major order.
// Fields themselves retain Conf::idx_t (including non-column-major layouts).
enum class slab_op { pack, unpack, local };
template <slab_op Op, typename Conf, template <class> class ExecPolicy>
void
guard_slab(typename domain_comm<Conf, ExecPolicy>::component_ptrs fields,
           int components, typename Conf::value_t *wire,
           extent_t<Conf::dim> ext, extent_t<Conf::dim> slab,
           index_t<Conf::dim> src, index_t<Conf::dim> dst, bool add) {
  ExecPolicy<Conf>::launch([=] LAMBDA() {
    const size_t cells = slab.size();
    ExecPolicy<Conf>::loop(size_t(0), components * cells, [&] LAMBDA(size_t n) {
      auto *field = fields.ptr[n / cells];
      auto pos = get_pos(idx_col_major_t<Conf::dim>(n % cells, slab), slab);
      using idx_t = typename Conf::idx_t;
      // nvcc does not allow an extended __device__ lambda to capture a variable
      // for the first time inside `if constexpr`, so take local copies here.
      auto *w = wire;
      const auto e = ext;
      const auto s = src;
      const auto d = dst;
      const bool a = add;
      (void)d;
      (void)a;
      if constexpr (Op == slab_op::pack) {
        w[n] = field[idx_t(s + pos, e).linear];
      } else {
        auto &out = field[idx_t(d + pos, e).linear];
        auto value = (Op == slab_op::local ? field[idx_t(s + pos, e).linear]
                                           : w[n]);
        if (a)
          out += value;
        else
          out = value;
      }
    });
  });
}

}  // namespace detail

template <typename Conf, template <class> class ExecPolicy>
// domain_comm<Conf>::domain_comm(sim_environment &env) : system_t(env) {
domain_comm<Conf, ExecPolicy>::domain_comm(int *argc, char ***argv) {
  int is_initialized = 0;
  MPI_Initialized(&is_initialized);

  if (!is_initialized) {
    if (argc == nullptr && argv == nullptr) {
      MPI_Init(NULL, NULL);
    } else {
      MPI_Init(argc, argv);
    }
  }
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int log_level = (int)LogLevel::debug;
  sim_env().params().get_value("log_level", log_level);
  Logger::init(rank, (LogLevel)log_level);

  setup_domain();
  MPI_Helper::register_particle_type(single_ptc_t{}, &MPI_PARTICLES);
  MPI_Helper::register_particle_type(single_ph_t{}, &MPI_PHOTONS);
  // Logger::print_debug("m_is_device is {}", m_is_device);
}

template <typename Conf, template <class> class ExecPolicy>
domain_comm<Conf, ExecPolicy>::~domain_comm() {
  finish_guards();
  MPI_Type_free(&MPI_PARTICLES);
  MPI_Type_free(&MPI_PHOTONS);

  int is_finalized = 0;
  MPI_Finalized(&is_finalized);

  if (!is_finalized) MPI_Finalize();
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::setup_domain() {
  m_world = MPI_COMM_WORLD;
  MPI_Comm_rank(m_world, &m_rank);
  MPI_Comm_size(m_world, &m_size);

  m_scalar_type = MPI_Helper::get_mpi_datatype(typename Conf::value_t{});

  auto dims = sim_env().params().template get_as<std::vector<int64_t>>("ranks");
  if (dims.size() < Conf::dim) dims.resize(Conf::dim, 1);

  int64_t total_dim = 1;
  for (int i = 0; i < Conf::dim; i++) {
    total_dim *= dims[i];
  }

  if (total_dim != m_size) {
    // Given node configuration is not correct, create one on our own
    Logger::print_err(
        "Domain decomp in config file does not make sense, generating "
        "our own.");
    for (int i = 0; i < Conf::dim; i++) dims[i] = 0;

    MPI_Dims_create(m_size, Conf::dim, m_domain_info.mpi_dims);
    Logger::err("Created domain decomp as");
    for (int i = 0; i < Conf::dim; i++) {
      Logger::err("{}", m_domain_info.mpi_dims[i]);
      if (i != Conf::dim - 1) Logger::err(" x ");
    }
    Logger::err("\n");
  } else {
    for (int i = 0; i < Conf::dim; i++) m_domain_info.mpi_dims[i] = dims[i];
  }

  auto periodic = sim_env().params().template get_as<std::vector<bool>>(
      "periodic_boundary");
  if (periodic.size() < Conf::dim) {
    periodic.resize(Conf::dim, false);
  }
  for (int i = 0; i < Conf::dim; i++) {
    m_domain_info.is_periodic[i] = periodic[i];
    // Logger::print_detail_all("is_periodic[{}] = {}", i, periodic[i]);
  }

  // Create a cartesian MPI group for communication.  reorder = false keeps
  // cart rank == world rank: the data exporter places field blocks by cart
  // coordinate but particle / rng-state blocks by world rank, so a mapping
  // that changed between a run and its restart would reload particles into
  // another rank's domain.
  MPI_Cart_create(m_world, Conf::dim, m_domain_info.mpi_dims,
                  m_domain_info.is_periodic, false, &m_cart);

  MPI_Comm_rank(m_cart, &m_cart_rank);

  // Obtain the mpi coordinate of the current rank
  MPI_Cart_coords(m_cart, m_cart_rank, Conf::dim, m_domain_info.mpi_coord);
  // std::cout << "Rank " << m_rank << " has mpi coord " <<
  // m_domain_info.mpi_coord[0] << ", "
  //   << m_domain_info.mpi_coord[1] << ", " << m_domain_info.mpi_coord[2];

  // Figure out if the current rank is at any boundary
  int left = 0, right = 0;
  int rank = 0;
  for (int n = 0; n < Conf::dim; n++) {
    MPI_Cart_shift(m_cart, n, -1, &rank, &left);
    MPI_Cart_shift(m_cart, n, 1, &rank, &right);
    m_domain_info.neighbor_left[n] = left;
    m_domain_info.neighbor_right[n] = right;
    Logger::print_detail_all(
        "Rank {} has neighbors in {} direction: left {}, right {}", m_rank, n,
        left, right);
    if (left < 0) m_domain_info.is_boundary[2 * n] = true;
    if (right < 0) m_domain_info.is_boundary[2 * n + 1] = true;
  }

  setup_devices();
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::resize_buffers(
    const typename Conf::grid_t &grid) const {
  Logger::print_debug("Resizing comm buffers");
  if (m_buffers_ready) return;
  size_t largest_slab = 0;
  for (int dim = 0; dim < Conf::dim; ++dim) {
    if (m_domain_info.neighbor_left[dim] == MPI_PROC_NULL &&
        m_domain_info.neighbor_right[dim] == MPI_PROC_NULL)
      continue;
    auto slab = grid.extent();
    slab[dim] = grid.guard[dim];
    largest_slab = std::max(largest_slab, size_t(slab.size()));
  }
  const size_t capacity = 2 * max_guard_components * largest_slab;
  m_guard_send.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
  m_guard_recv.set_memtype(ExecPolicy<Conf>::tmp_mem_type());
  m_guard_send.resize(capacity);
  m_guard_recv.resize(capacity);
#ifdef GPU_ENABLED
  if constexpr (m_is_device && !use_cuda_mpi) {
    if (capacity > 0) {
      value_t* staging = nullptr;
      GpuSafeCall(gpuMallocHost(reinterpret_cast<void**>(&staging),
                                2 * capacity * sizeof(value_t)));
      m_guard_staging = decltype(m_guard_staging)(staging, [](value_t* ptr) {
        GpuSafeCall(gpuFreeHost(ptr));
      });
    }
  }
#endif

  size_t ptc_buffer_size =
      sim_env().params().template get_as<int64_t>("ptc_buffer_size", 100000l);
  size_t ph_buffer_size =
      sim_env().params().template get_as<int64_t>("ph_buffer_size", 100000l);
  int num_ptc_buffers = std::pow(3, Conf::dim);
  for (int i = 0; i < num_ptc_buffers; i++) {
    m_ptc_buffers.emplace_back(ptc_buffer_size,
                               ExecPolicy<Conf>::data_mem_type());
    m_ph_buffers.emplace_back(ph_buffer_size,
                              ExecPolicy<Conf>::data_mem_type());
  }
  m_ptc_buffer_ptrs.resize(num_ptc_buffers);
  m_ph_buffer_ptrs.resize(num_ptc_buffers);
  m_ptc_buffer_num.resize(num_ptc_buffers);
  m_ph_buffer_num.resize(num_ptc_buffers);
  for (int i = 0; i < num_ptc_buffers; i++) {
    m_ptc_buffer_ptrs[i] = m_ptc_buffers[i].dev_ptr();
    m_ph_buffer_ptrs[i] = m_ph_buffers[i].dev_ptr();
  }
  m_ptc_buffer_ptrs.copy_to_device();
  m_ph_buffer_ptrs.copy_to_device();
  m_ptc_buffer_num.assign(0);
  m_ph_buffer_num.assign(0);

  // Logger::print_debug("m_ptc_buffers has size {}", m_ptc_buffers.size());
  m_buffers_ready = true;
}

template <typename Conf, template <class> class ExecPolicy>
template <int Dim_P>
void
domain_comm<Conf, ExecPolicy>::resize_phase_space_buffers(
    const typename Conf::grid_t &grid,
    const extent_t<Dim_P> &momentum_ext) const {
  Logger::print_debug("Resizing phase space buffers");
  if (m_phase_buffers_ready) return;

  // Only resize the 1 momentum dimensional buffer, since that is the only case we implement
  // for (int i = 0; i < Conf::dim; i++) {
  extent_t<Conf::dim + Dim_P> ext_total;
  for (int i = 0; i < Dim_P; i++) {
    ext_total[i] = momentum_ext[i];
  }
  for (int i = Dim_P; i < Dim_P + Conf::dim; i++) {
    ext_total[i] = grid.dims[i - Dim_P];
  }
  for (int i = 0; i < Conf::dim; i++) {
    if (Dim_P == 1) {
      ext_total[Dim_P + i] = grid.guard[i];
      m_phase_space_send_buffers1d.emplace_back(
          ext_total, ExecPolicy<Conf>::data_mem_type());
      m_phase_space_recv_buffers1d.emplace_back(
          ext_total, ExecPolicy<Conf>::data_mem_type());
      ext_total[Dim_P + i] = grid.dims[i];
    }
  }

  Logger::print_debug("ext_total is {}x{}", ext_total[0], ext_total[1]);
  m_phase_buffers_ready = true;
}

// template <typename Conf, template <class> class ExecPolicy>
// void
// domain_comm<Conf, ExecPolicy>::resize_phase_space_buffers(
//     const typename Conf::grid_t &grid) const {
//   Logger::print_debug("Resizing phase space buffers");
//   if (m_phase_buffers_ready) return;
//   // TODO: implement this function

//   m_phase_buffers_ready = true;
// }

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::finish_guards() const {
  if (m_guard_pending) {
    ExecPolicy<Conf>::sync_stream();
    m_guard_pending = false;
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::exchange_guards(const guard_fields &fields,
                                               bool add) const {
  const auto &grid = fields.grid;
  if (!m_buffers_ready) resize_buffers(grid);
  const auto ext = grid.extent();
  for (int dim = 0; dim < Conf::dim; ++dim) {
    const int peer[2] = {m_domain_info.neighbor_left[dim],
                         m_domain_info.neighbor_right[dim]};
    if ((peer[0] == MPI_PROC_NULL && peer[1] == MPI_PROC_NULL) ||
        !grid.guard[dim])
      continue;

    const int width = grid.guard[dim], high = grid.dims[dim] - width;
    auto slab = ext;
    slab[dim] = width;
    slab.get_strides();
    const size_t count = size_t(fields.count) * slab.size();
    if (count > m_guard_send.size() / 2)
      throw std::length_error(
          "Guard slab exceeds the configured grid workspace");
    if (count > std::numeric_limits<int>::max())
      throw std::length_error("Guard message exceeds MPI count range");
    auto *send = m_is_device ? m_guard_send.dev_ptr() : m_guard_send.host_ptr();
    auto *recv = m_is_device ? m_guard_recv.dev_ptr() : m_guard_recv.host_ptr();
    auto *mpi_send = send;
    auto *mpi_recv = recv;
    if constexpr (m_is_device && !use_cuda_mpi) {
      mpi_send = m_guard_staging.get();
      mpi_recv = mpi_send + m_guard_send.size();
    }
    index_t<Conf::dim> src[2]{}, dst[2]{};
    src[0][dim] = add ? 0 : width;
    src[1][dim] = add ? high : high - width;
    dst[0][dim] = add ? high - width : high;
    dst[1][dim] = add ? width : 0;

    if (peer[0] == m_cart_rank && peer[1] == m_cart_rank) {
      for (int di = 0; di < 2; ++di)
        detail::guard_slab<detail::slab_op::local, Conf, ExecPolicy>(
            fields.components, fields.count, nullptr, ext, slab, src[di],
            dst[di], add);
      m_guard_pending = m_is_device;
      continue;
    }

    for (int di = 0; di < 2; ++di) {
      if (peer[di] == MPI_PROC_NULL) continue;
      const size_t offset = di * count;
      detail::guard_slab<detail::slab_op::pack, Conf, ExecPolicy>(
          fields.components, fields.count, send + offset, ext, slab, src[di],
          {}, false);
#ifdef GPU_ENABLED
      if constexpr (m_is_device && !use_cuda_mpi)
        GpuSafeCall(gpuMemcpyAsync(mpi_send + offset, send + offset,
                                   count * sizeof(value_t),
                                   gpuMemcpyDeviceToHost, 0));
#endif
    }
    // This fence orders BOTH outgoing packs and the previous axis/call's
    // unpack (or pinned H2D copy) before MPI can reuse the receive buffer.
    ExecPolicy<Conf>::sync_stream();
    MPI_Request requests[4];
    int nreq = 0;
    for (int di = 0; di < 2; ++di)
      if (peer[1 - di] != MPI_PROC_NULL)
        MPI_Irecv(mpi_recv + di * count, int(count), m_scalar_type,
                  peer[1 - di], di, m_cart, &requests[nreq++]);
    for (int di = 0; di < 2; ++di)
      if (peer[di] != MPI_PROC_NULL)
        MPI_Isend(mpi_send + di * count, int(count), m_scalar_type, peer[di],
                  di, m_cart, &requests[nreq++]);
    MPI_Waitall(nreq, requests, MPI_STATUSES_IGNORE);
    for (int di = 0; di < 2; ++di) {
      if (peer[1 - di] == MPI_PROC_NULL) continue;
      const size_t offset = di * count;
#ifdef GPU_ENABLED
      if constexpr (m_is_device && !use_cuda_mpi)
        GpuSafeCall(gpuMemcpyAsync(recv + offset, mpi_recv + offset,
                                   count * sizeof(value_t),
                                   gpuMemcpyHostToDevice, 0));
#endif
      detail::guard_slab<detail::slab_op::unpack, Conf, ExecPolicy>(
          fields.components, fields.count, recv + offset, ext, slab, {},
          dst[di], add);
    }
    m_guard_pending = m_is_device;
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(
    phase_space_vlasov<Conf, 1> &data, const grid_t<Conf> &grid) const {
  if (!m_phase_buffers_ready) resize_phase_space_buffers(grid, data.m_momentum_ext);

  // Send to left
  send_phase_space_single_direction(data, grid, 0, -1);
  // Send to right
  send_phase_space_single_direction(data, grid, 0, 1);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_phase_space_single_direction(
    phase_space_vlasov<Conf, 1> &data, const grid_t<Conf> &grid, int dim, int dir) const {
  if (dim < 0 || dim >= Conf::dim) return;
  constexpr int dimP = 1;

  int dest, origin;

  dest = (dir == -1 ? m_domain_info.neighbor_left[dim]
                    : m_domain_info.neighbor_right[dim]);
  origin = (dir == -1 ? m_domain_info.neighbor_right[dim]
                      : m_domain_info.neighbor_left[dim]);

  MPI_Status status;
  auto& send_buffers = m_phase_space_send_buffers1d;
  auto& recv_buffers = m_phase_space_recv_buffers1d;

  // Index send_idx(0, 0, 0);
  auto send_idx = index_t<Conf::dim + dimP>{};
  send_idx[dim + dimP] =
      (dir == -1 ? grid.guard[dim] : grid.dims[dim] - 2 * grid.guard[dim]);
  auto recv_idx = index_t<Conf::dim + dimP>{};
  recv_idx[dim + dimP] = (dir == -1 ? grid.dims[dim] - grid.guard[dim] : 0);

  if (dest == m_cart_rank && origin == m_cart_rank) {
    auto &array = data.data;
    copy(typename ExecPolicy<Conf>::exec_tag{}, array, array, recv_idx,
         send_idx, send_buffers[dim].extent());
  } else {
  // if (true) {
    auto &array = data.data;
    copy(typename ExecPolicy<Conf>::exec_tag{}, send_buffers[dim], array,
         index_t<Conf::dim + dimP>{}, send_idx, send_buffers[dim].extent());

    auto send_ptr = send_buffers[dim].host_ptr();
    auto recv_ptr = recv_buffers[dim].host_ptr();
    if CONST_EXPR (m_is_device && use_cuda_mpi) {
      send_ptr = send_buffers[dim].dev_ptr();
      recv_ptr = recv_buffers[dim].dev_ptr();
    } else {
      send_buffers[dim].copy_to_host();
    }

    MPI_Sendrecv(send_ptr, send_buffers[dim].size(), m_scalar_type, dest, 0,
                 recv_ptr, recv_buffers[dim].size(), m_scalar_type, origin, 0,
                 m_cart, &status);

    if (origin != MPI_PROC_NULL) {
      if CONST_EXPR (m_is_device && !use_cuda_mpi) {
        recv_buffers[dim].copy_to_device();
      }
      copy(typename ExecPolicy<Conf>::exec_tag{}, array, recv_buffers[dim],
          recv_idx, index_t<Conf::dim + dimP>{}, recv_buffers[dim].extent());
    }
  }

}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells_on_stream(
    const guard_fields &group) const {
  exchange_guards(group, false);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(
    const guard_fields &group) const {
  exchange_guards(group, false);
  finish_guards();
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(
    scalar_field<Conf> &field) const {
  send_guard_cells(field[0], field.grid());
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(
    vector_field<Conf> &field) const {
  send_guard_cells(guard_fields(field));
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(
    typename Conf::multi_array_t &a, const typename Conf::grid_t &grid) const {
  send_guard_cells(guard_fields(a, grid));
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_guard_cells(vector_field<Conf> &a,
                                                vector_field<Conf> &b) const {
  guard_fields fields(a);
  fields.append(b);
  send_guard_cells(fields);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_add_guard_cells_on_stream(
    const guard_fields &group) const {
  exchange_guards(group, true);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_add_guard_cells(
    const guard_fields &group) const {
  exchange_guards(group, true);
  finish_guards();
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_add_guard_cells(
    scalar_field<Conf> &field) const {
  send_add_guard_cells(field[0], field.grid());
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_add_guard_cells(
    vector_field<Conf> &field) const {
  send_add_guard_cells(guard_fields(field));
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_add_guard_cells(
    typename Conf::multi_array_t &a, const typename Conf::grid_t &grid) const {
  send_add_guard_cells(guard_fields(a, grid));
}

// At each axis, distinct transverse zones append into distinct receive
// buffers. Post them together; finish one side before appending the other
// so the original particle order and the next axis's forwarding are exact.
template <typename Conf, template <class> class ExecPolicy>
template <typename SingleType>
bool
domain_comm<Conf, ExecPolicy>::exchange_particle_slabs(
    std::vector<buffer<SingleType>> &buffers, buffer<int> &counts, int stride,
    int lanes, int side, int source, int dest) const {
  MPI_Request requests[18];  // At most 9 transverse zones in 3D.
  MPI_Status statuses[18];
  int nrecv = 0, nsent = 0;
  bool copied_on_stream = false;
  auto middle = [=](int lane) {
    return lane * 3 * stride + (3 * stride - 1) / 2;
  };
  auto ptr = [](buffer<SingleType> &buf) {
    if constexpr (m_is_device && use_cuda_mpi)
      return buf.dev_ptr();
    else
      return buf.host_ptr();
  };
  auto bytes = [](size_t n) {
    if (n > size_t(std::numeric_limits<int>::max()) / sizeof(SingleType))
      throw std::length_error("Particle message exceeds MPI count range");
    return int(n * sizeof(SingleType));
  };
  if (source == m_cart_rank && dest == m_cart_rank) {
    for (int i = 0; i < lanes; ++i) {
      int to = middle(i), from = to + side * stride;
      if (counts[from] == 0) continue;
      if (size_t(counts[to]) + counts[from] > buffers[to].size())
        throw std::length_error("Particle receive buffer too small");
      if constexpr (m_is_device && use_cuda_mpi) {
#ifdef GPU_ENABLED
        GpuSafeCall(gpuMemcpyAsync(ptr(buffers[to]) + counts[to],
                                   ptr(buffers[from]), bytes(counts[from]),
                                   gpuMemcpyDeviceToDevice, 0));
        copied_on_stream = true;
#endif
      } else {
        std::copy_n(ptr(buffers[from]), counts[from],
                    ptr(buffers[to]) + counts[to]);
      }
      counts[to] += counts[from];
    }
  } else {
    if (source != MPI_PROC_NULL) {
      for (int i = 0; i < lanes; ++i) {
        int to = middle(i);
        MPI_Irecv(ptr(buffers[to]) + counts[to],
                  bytes(buffers[to].size() - counts[to]), MPI_BYTE, source, i,
                  m_cart, &requests[nrecv++]);
      }
    }
    if (dest != MPI_PROC_NULL) {
      for (int i = 0; i < lanes; ++i) {
        int from = middle(i) + side * stride;
        MPI_Isend(ptr(buffers[from]), bytes(counts[from]), MPI_BYTE, dest, i,
                  m_cart, &requests[nrecv + nsent++]);
      }
    }
    if (nrecv + nsent) MPI_Waitall(nrecv + nsent, requests, statuses);
    for (int i = 0; i < nrecv; ++i) {
      int received;
      MPI_Get_count(&statuses[i], MPI_BYTE, &received);
      counts[middle(i)] += received / sizeof(SingleType);
    }
  }
  for (int i = 0; i < lanes; ++i) counts[middle(i) + side * stride] = 0;
  return copied_on_stream;
}

template <typename Conf, template <class> class ExecPolicy>
template <typename PtcType>
void
domain_comm<Conf, ExecPolicy>::send_particles_impl(
    PtcType &ptc, const grid_t<Conf> &grid) const {
  Logger::print_detail("Sending paticles");
  // timer::stamp("send_ptc");
  if (!m_buffers_ready) resize_buffers(grid);
  auto &buffers = ptc_buffers(ptc);
  auto &buf_ptrs = ptc_buffer_ptrs(ptc);
  auto &buf_nums = ptc_buffer_nums(ptc);
  buf_nums.assign_host(0);
  // timer::stamp("copy_comm");
  // Logger::print_detail("Copying to comm buffers");
  // ptc.copy_to_comm_buffers(exec_tag{}, buffers, buf_ptrs, buf_nums, grid);
  ptc_copy_to_comm_buffers(exec_tag{}, ptc, buffers, buf_ptrs, buf_nums, grid);
  // Logger::print_detail("Finished copying to comm buffers");
  // timer::show_duration_since_stamp("Coping to comm buffers", "ms",
  // "copy_comm");

  const int zones = static_cast<int>(buffers.size());
  const int central = zones / 2;
  // After packing, all forwarding is on the MPI side. In staged mode,
  // copying a transverse zone back from the device between axes would
  // overwrite particles just received from the preceding axis.
  if constexpr (m_is_device && !use_cuda_mpi) {
    for (int i = 0; i < zones; ++i)
      if (buf_nums[i]) buffers[i].copy_to_host(0, buf_nums[i]);
  }
  int stride = 1;
  bool copied_on_stream = false;
  for (int dim = 0; dim < Conf::dim; ++dim, stride *= 3) {
    const int lanes = zones / (3 * stride);
    const auto left = m_domain_info.neighbor_left[dim];
    const auto right = m_domain_info.neighbor_right[dim];
    // A singleton periodic axis forwards locally on stream zero. Complete
    // those copies before MPI reads the forwarded particles on a later axis.
    if (copied_on_stream && (left != m_cart_rank || right != m_cart_rank)) {
      ExecPolicy<Conf>::sync_stream();
      copied_on_stream = false;
    }
    copied_on_stream |= exchange_particle_slabs(buffers, buf_nums, stride,
                                                lanes, -1, right, left);
    copied_on_stream |= exchange_particle_slabs(buffers, buf_nums, stride,
                                                lanes, 1, left, right);
  }
  if constexpr (m_is_device && !use_cuda_mpi) {
    if (buf_nums[central])
      buffers[central].copy_to_device(0, buf_nums[central]);
  }
  // ptc.copy_from(buffers[central], buffers[central].number(), 0,
  // ptc.number());
  // ptc.copy_from_buffer(exec_tag{}, buffers[central], buf_nums[central],
  // ptc.number());
  ptc_copy_from_buffer(exec_tag{}, ptc, buffers[central], buf_nums[central],
                       ptc.number());
  // Logger::print_debug_all(
  //     "Communication resulted in {} ptc in total, ptc has {} particles "
  //     "now",
  //     buf_nums[central], ptc.number());
  // for (unsigned int i = ptc.number() - 4; i < ptc.number(); i++) {
  //   auto c = ptc.cell[i];
  //   Logger::print_debug_all("c {}, cell {}, {}", c, c % grid.dims[0], c /
  //   grid.dims[0]);
  // }
  // buffers[central].set_num(0);
  buf_nums[central] = 0;
  // timer::show_duration_since_stamp("Send particles", "ms", "send_ptc");
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_particles(photons_t &ptc,
                                              const grid_t<Conf> &grid) const {
  send_particles_impl(ptc, grid);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::send_particles(particles_t &ptc,
                                              const grid_t<Conf> &grid) const {
  send_particles_impl(ptc, grid);
}

template <typename Conf, template <class> class ExecPolicy>
void
domain_comm<Conf, ExecPolicy>::get_total_num_offset(const uint64_t &num,
                                                    uint64_t &total,
                                                    uint64_t &offset) const {
  // Carry out an MPI scan to get the total number and local offset,
  // used for particle output into a file
  uint64_t result = 0;
  auto status =
      MPI_Scan(&num, &result, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  offset = result - num;
  total = 0;
  status =
      MPI_Allreduce(&num, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Helper::handle_mpi_error(status, m_rank);
}

// template <typename Conf>
// template <typename T>
// void
// domain_comm<Conf>::gather_to_root(buffer<T> &buf) const {
//   buffer<T> tmp_buf(buf.size(), buf.mem_type());
//   // #if CUDA_ENABLED && (MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
//   //   auto result =
//   //       MPI_Reduce(buf.dev_ptr(), tmp_buf.dev_ptr(), buf.size(),
//   //                  MPI_Helper::get_mpi_datatype(T{}), MPI_SUM, 0,
//   //                  MPI_COMM_WORLD);
//   // #else
//   buf.copy_to_host();
//   auto result =
//       MPI_Reduce(buf.host_ptr(), tmp_buf.host_ptr(), buf.size(),
//                  MPI_Helper::get_mpi_datatype(T{}), MPI_SUM, 0,
//                  MPI_COMM_WORLD);
//   // buf.copy_to_device();
//   // #endif
//   if (is_root()) {
//     buf.host_copy_from(tmp_buf, buf.size());
//     // buf.copy_to_host();
//   }
// }

template <typename Conf, template <class> class ExecPolicy>
std::vector<buffer<single_ptc_t>> &
domain_comm<Conf, ExecPolicy>::ptc_buffers(const particles_t &ptc) const {
  return m_ptc_buffers;
}

template <typename Conf, template <class> class ExecPolicy>
std::vector<buffer<single_ph_t>> &
domain_comm<Conf, ExecPolicy>::ptc_buffers(const photons_t &ptc) const {
  return m_ph_buffers;
}

template <typename Conf, template <class> class ExecPolicy>
buffer<single_ptc_t *> &
domain_comm<Conf, ExecPolicy>::ptc_buffer_ptrs(const particles_t &ptc) const {
  return m_ptc_buffer_ptrs;
}

template <typename Conf, template <class> class ExecPolicy>
buffer<single_ph_t *> &
domain_comm<Conf, ExecPolicy>::ptc_buffer_ptrs(const photons_t &ph) const {
  return m_ph_buffer_ptrs;
}

// Explicitly instantiate some of the configurations that may occur
// template class domain_comm<Config<1>>;
// INSTANTIATE_WITH_CONFIG(domain_comm);
// template void domain_comm<Config<1, float>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<1, float>>::gather_to_root(
//     buffer<double> &buf) const;
// template void domain_comm<Config<1, double>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<1, double>>::gather_to_root(
//     buffer<double> &buf) const;
// // template class domain_comm<Config<2>>;
// template void domain_comm<Config<2, float>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<2, float>>::gather_to_root(
//     buffer<double> &buf) const;
// template void domain_comm<Config<2, double>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<2, double>>::gather_to_root(
//     buffer<double> &buf) const;
// // template class domain_comm<Config<3>>;
// template void domain_comm<Config<3, float>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<3, float>>::gather_to_root(
//     buffer<double> &buf) const;
// template void domain_comm<Config<3, double>>::gather_to_root(
//     buffer<float> &buf) const;
// template void domain_comm<Config<3, double>>::gather_to_root(
//     buffer<double> &buf) const;

}  // namespace Aperture
