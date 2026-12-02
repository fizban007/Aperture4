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

#include "core/buffer.hpp"
#include "core/domain_info.h"
#include "core/particles.h"
#include "data/fields.h"
#include <memory>
#include <limits>
#include <stdexcept>

#include "data/phase_space_vlasov.hpp"

#include "framework/system.h"
#include "utils/mpi_helper.h"
#include <mpi.h>
#include <vector>

namespace Aperture {

template <int Dim, typename value_t>
struct Grid;

template <typename Conf, template <class> class ExecPolicy>
class domain_comm : public system_t {
 public:
  static std::string name() { return "domain_comm"; }
  using exec_tag = typename ExecPolicy<Conf>::exec_tag;

  using multi_array_t = typename Conf::multi_array_t;
  using value_t = typename Conf::value_t;
  // J, total charge, all charged species, and photon density.
  static constexpr int max_guard_components = 5 + max_ptc_types;
  struct component_ptrs {
    value_t* ptr[max_guard_components]{};
  };

  class guard_fields {
   public:
    template <int N>
    guard_fields(field_t<N, Conf>& f) : grid(f.grid()) {
      append(f);
    }
    guard_fields(multi_array_t& a, const typename Conf::grid_t& g) : grid(g) {
      append_array(a);
    }
    template <int N>
    void append(field_t<N, Conf>& f) {
      for (int d = 0; d < Conf::dim; ++d)
        if (f.grid().guard[d] != grid.guard[d] ||
            f.grid().dims[d] != grid.dims[d])
          throw std::invalid_argument("Incompatible grids in guard exchange");
      for (int c = 0; c < N; ++c) append_array(f[c]);
    }

    void append(multi_array_t& a) {
      if (a.extent() != grid.extent())
        throw std::invalid_argument("Incompatible guard array extent");
      append_array(a);
    }

   private:
    friend class domain_comm;
    const typename Conf::grid_t& grid;
    component_ptrs components;
    int count = 0;
    void append_array(multi_array_t& a) {
      if (count == max_guard_components)
        throw std::length_error("Too many components in guard exchange");
      if constexpr (std::is_same_v<exec_tag, exec_tags::device>)
        components.ptr[count++] = a.dev_ptr();
      else
        components.ptr[count++] = a.host_ptr();
    }
  };

  // MPI is complete on return. Device unpack is ordered on the execution
  // stream; a host reader or another stream must synchronize before use.
  void send_guard_cells_on_stream(const guard_fields& fields) const;
  void send_add_guard_cells_on_stream(const guard_fields& fields) const;
  void send_guard_cells(const guard_fields& fields) const;
  void send_add_guard_cells(const guard_fields& fields) const;

  // domain_comm(sim_environment& env);
  domain_comm(int* argc = nullptr, char*** argv = nullptr);
  virtual ~domain_comm();

  void barrier() const { MPI_Barrier(m_world); }

  bool is_root() const { return m_rank == 0; }
  int rank() const { return m_rank; }
  int size() const { return m_size; }
  void resize_buffers(const typename Conf::grid_t& grid) const;

  template <int Dim_P>
  void resize_phase_space_buffers(const typename Conf::grid_t& grid,
                                  const extent_t<Dim_P>& momentum_ext) const;

  void send_guard_cells(phase_space_vlasov<Conf, 1>& data, const grid_t<Conf>& grid) const;
  void send_guard_cells(vector_field<Conf>& field) const;
  // Fused exchange of two vector fields sharing the same grid: both fields'
  // guard cells travel in a single message per direction, halving the message
  // count compared to two separate exchanges.
  void send_guard_cells(vector_field<Conf>& field_a,
                        vector_field<Conf>& field_b) const;
  void send_guard_cells(scalar_field<Conf>& field) const;
  virtual void send_guard_cells(typename Conf::multi_array_t& array,
                                const typename Conf::grid_t& grid) const;
  void send_add_guard_cells(vector_field<Conf>& field) const;
  void send_add_guard_cells(scalar_field<Conf>& field) const;
  virtual void send_add_guard_cells(typename Conf::multi_array_t& array,
                                    const typename Conf::grid_t& grid) const;
  virtual void send_particles(particles_t& ptc, const grid_t<Conf>& grid) const;
  virtual void send_particles(photons_t& ptc, const grid_t<Conf>& grid) const;

  void send_phase_space_single_direction(phase_space_vlasov<Conf, 1>& data, const grid_t<Conf>& grid,
                                         int dim, int dir) const;
  void get_total_num_offset(const uint64_t& num, uint64_t& total,
                            uint64_t& offset) const;

  template <typename T>
  void gather_to_root(buffer<T>& buf) const {
    buffer<T> tmp_buf(buf.size(), MemType::host_only);
    buf.copy_to_host();
    auto result =
        MPI_Reduce(buf.host_ptr(), tmp_buf.host_ptr(), buf.size(),
                   MPI_Helper::get_mpi_datatype(T{}), MPI_SUM, 0, m_world);
    if (is_root()) {
      buf.host_copy_from(tmp_buf, buf.size());
    }
  }

  const domain_info_t<Conf::dim>& domain_info() const { return m_domain_info; }

 protected:
  MPI_Comm m_world;
  MPI_Comm m_cart;
  MPI_Datatype m_scalar_type;

  int m_rank = 0;       ///< Rank of current process (in MPI_COMM_WORLD)
  int m_cart_rank = 0;  ///< Rank of current process in the cart communicator
  int m_size = 1;       ///< Size of MPI_COMM_WORLD
  domain_info_t<Conf::dim> m_domain_info;
  mutable bool m_buffers_ready = false;
  mutable bool m_phase_buffers_ready = false;
  static constexpr bool m_is_device =
      std::is_same<typename ExecPolicy<Conf>::exec_tag, exec_tags::device>::value;

  // Communication buffers. These buffers are declared mutable because we want
  // to use a const domain_comm reference to invoke communications, but
  // communication will necessarily need to modify these buffers.
  mutable buffer<value_t> m_guard_send, m_guard_recv;
  // Send and receive slabs occupy consecutive halves of one pinned allocation.
  mutable std::unique_ptr<value_t, void (*)(value_t*)> m_guard_staging{nullptr, nullptr};
  mutable bool m_guard_pending = false;
  mutable std::vector<multi_array<value_t, Conf::dim + 1>> m_phase_space_send_buffers1d;
  mutable std::vector<multi_array<value_t, Conf::dim + 1>> m_phase_space_recv_buffers1d;
  mutable std::vector<multi_array<value_t, Conf::dim + 2>> m_phase_space_send_buffers2d;
  mutable std::vector<multi_array<value_t, Conf::dim + 2>> m_phase_space_recv_buffers2d;

  // mutable std::vector<multi_array_t> m_send_phase_space_buffers;
  // mutable std::vector<multi_array_t> m_recv_phase_space_buffers;
  // mutable std::vector<particles_t> m_ptc_buffers;
  // mutable std::vector<photons_t> m_ph_buffers;
  mutable std::vector<buffer<single_ptc_t>> m_ptc_buffers;
  mutable std::vector<buffer<single_ph_t>> m_ph_buffers;
  mutable buffer<int> m_ptc_buffer_num;
  mutable buffer<int> m_ph_buffer_num;
  mutable buffer<single_ptc_t*> m_ptc_buffer_ptrs;
  mutable buffer<single_ph_t*> m_ph_buffer_ptrs;

  void setup_domain();
  void setup_devices();
  void exchange_guards(const guard_fields& fields, bool add) const;
  void finish_guards() const;
  template <typename PtcType>
  void send_particles_impl(PtcType& ptc, const grid_t<Conf>& grid) const;

  template <typename SingleType>
  bool exchange_particle_slabs(std::vector<buffer<SingleType>>& buffers,
                               buffer<int>& counts, int stride, int lanes,
                               int side, int source, int dest) const;
  // std::vector<particles_t>& ptc_buffers(const particles_t& ptc) const;
  // std::vector<photons_t>& ptc_buffers(const photons_t& ptc) const;
  std::vector<buffer<single_ptc_t>>& ptc_buffers(const particles_t& ptc) const;
  std::vector<buffer<single_ph_t>>& ptc_buffers(const photons_t& ptc) const;
  buffer<single_ptc_t*>& ptc_buffer_ptrs(const particles_t& ptc) const;
  buffer<single_ph_t*>& ptc_buffer_ptrs(const photons_t& ph) const;
  buffer<int>& ptc_buffer_nums(const particles_t& ptc) const {
    return m_ptc_buffer_num;
  }
  buffer<int>& ptc_buffer_nums(const photons_t& ph) const {
    return m_ph_buffer_num;
  }

};

}  // namespace Aperture
