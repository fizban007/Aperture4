#include "catch2/catch_test_macros.hpp"
#include "framework/config.h"
#include "systems/domain_comm.h"
#include "systems/grid_ks.h"
#include "systems/policies/coord_policy_gr_ks_sph.hpp"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_updater.h"
#include <cstring>
#include <memory>

using namespace Aperture;
namespace {
template <class C>
using Policy = exec_policy_dynamic<C>;
template <class C>
using Comm = domain_comm<C, exec_policy_dynamic>;

// Independent scalar reference: blocking MPI, host buffers, signed coordinate
// offsets and one field at a time. Include the entire transverse guard in each
// slab, so later axes forward the preceding axis's corners.
template <class C>
void
scalar_exchange(typename C::multi_array_t& a, const grid_t<C>& grid,
                const domain_info_t<C::dim>& info, bool add) {
  a.copy_to_host();
  auto ext = grid.extent();
  for (int d = 0; d < C::dim; ++d) {
    auto slab = ext;
    slab[d] = grid.guard[d];
    slab.get_strides();
    std::vector<Scalar> send(slab.size()), recv(slab.size());
    for (int side : {-1, 1}) {
      const int dest =
          side < 0 ? info.neighbor_left[d] : info.neighbor_right[d];
      const int src = side < 0 ? info.neighbor_right[d] : info.neighbor_left[d];
      auto first = side < 0 ? grid.guard[d] : grid.dims[d] - 2 * grid.guard[d];
      auto last = side < 0 ? grid.dims[d] - grid.guard[d] : 0u;
      if (add) {
        first = side < 0 ? 0u : grid.dims[d] - grid.guard[d];
        last = side < 0 ? grid.dims[d] - 2 * grid.guard[d] : grid.guard[d];
      }
      for (size_t i = 0; i < send.size(); ++i) {
        auto pos = get_pos(idx_col_major_t<C::dim>(i, slab), slab);
        pos[d] += first;
        send[i] = a[typename C::idx_t(pos, ext)];
      }
      MPI_Sendrecv(send.data(), send.size(),
                   MPI_Helper::get_mpi_datatype(Scalar{}), dest, 37,
                   recv.data(), recv.size(),
                   MPI_Helper::get_mpi_datatype(Scalar{}), src, 37,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      if (src == MPI_PROC_NULL) continue;
      for (size_t i = 0; i < recv.size(); ++i) {
        auto pos = get_pos(idx_col_major_t<C::dim>(i, slab), slab);
        pos[d] += last;
        auto& v = a[typename C::idx_t(pos, ext)];
        if (add)
          v += recv[i];
        else
          v = recv[i];
      }
    }
  }
  a.copy_to_device();
}

template <class C>
void
seed(typename C::multi_array_t& a, int component, int rank) {
  for (auto idx : a.indices())
    a[idx] = Scalar(
        std::sin(0.19 * idx.linear + 0.65 * rank) * (component + 1) + 0.17);
  a.copy_to_device();
}

template <class C>
void
equal(typename C::multi_array_t& a, typename C::multi_array_t& b) {
  a.copy_to_host();
  b.copy_to_host();
  CHECK(std::memcmp(a.host_ptr(), b.host_ptr(), a.size() * sizeof(Scalar)) ==
        0);
}

template <class C>
void
compare_filter(const grid_ks_t<C>& grid, Comm<C>& comm, int guards) {
  using Updater = ptc_updater<C, exec_policy_dynamic, coord_policy_gr_ks_sph>;
  auto& env = sim_env();
  // Exercise the runtime component count as well as J-only and pair plasma.
  const bool has_ions = guards == 3 && comm.size() == 8;
  env.params().add("num_species", int64_t(has_ions ? 3 : 2));
  auto updater = env.register_system<Updater>(grid, &comm);
  auto photons = env.register_data<photon_data_t>("photons", 64,
                                                  Policy<C>::data_mem_type());
  auto density = env.register_data<scalar_field<C>>(
      "Rho_ph", grid, field_type::vert_centered, Policy<C>::data_mem_type());
  env.init();
  vector_field<C>* j;
  env.get_data("J", &j);
  vector_field<C> ref_j(grid, j->stagger_vec(), Policy<C>::data_mem_type());
  std::vector<scalar_field<C>*> rho;
  std::vector<std::unique_ptr<scalar_field<C>>> ref_rho;
  std::vector<std::string> names{"Rho_total", "Rho_e", "Rho_p"};
  if (has_ions) names.push_back("Rho_i");
  for (const auto& name : names) {
    scalar_field<C>* r;
    env.get_data(name, &r);
    rho.push_back(r);
    ref_rho.emplace_back(std::make_unique<scalar_field<C>>(
        grid, r->stagger_vec(), Policy<C>::data_mem_type()));
  }
  typename C::multi_array_t tmp(grid.extent(), Policy<C>::tmp_mem_type());
  tmp.assign(typename Policy<C>::exec_tag{}, Scalar(0));
  vec_t<bool, 2 * C::dim> boundary;
  for (int i = 0; i < 2 * C::dim; ++i)
    boundary[i] = comm.domain_info().is_boundary[i];
  coord_policy_gr_ks_sph<C> policy(grid);
  // Exercise successive inactive and active rho steps with the same scratch.
  for (int step : {1, 2, 3, 4}) {
    const int passes = step <= 2 ? 5 : 2;
    const bool filter_rho = step % 2 == 0;
    for (int c = 0; c < 3; ++c) {
      seed<C>((*j)[c], c, comm.rank());
      seed<C>(ref_j[c], c, comm.rank());
    }
    for (size_t c = 0; c < rho.size(); ++c) {
      seed<C>((*rho[c])[0], c + 3, comm.rank());
      seed<C>((*ref_rho[c])[0], c + 3, comm.rank());
    }
    updater->filter_current(passes, step);
    Policy<C>::sync_stream();
    for (int i = 0; i < passes; ++i) {
      const bool exchange = guards == 2 || i % 2 == 1 || i + 1 == passes;
      policy.template filter_field<Policy<C>>(ref_j, tmp, boundary, !exchange);
      if (filter_rho)
        for (auto& r : ref_rho)
          policy.template filter_field<Policy<C>>(*r, tmp, boundary, !exchange);
      if (exchange) {
        Policy<C>::sync_stream();
        for (int c = 0; c < 3; ++c)
          scalar_exchange<C>(ref_j[c], grid, comm.domain_info(), false);
        if (filter_rho)
          for (auto& r : ref_rho)
            scalar_exchange<C>((*r)[0], grid, comm.domain_info(), false);
      }
    }
    for (int c = 0; c < 3; ++c) equal<C>((*j)[c], ref_j[c]);
    for (size_t c = 0; c < rho.size(); ++c)
      equal<C>((*rho[c])[0], (*ref_rho[c])[0]);
  }
  // One live photon in the upper corner guard. Check the grouped photon
  // deposit against the former push, add, fill sequence using the scalar
  // oracle.
  auto init_photon = [&] {
    index_t<2> pos(grid.dims[0] - grid.guard[0], grid.dims[1] - grid.guard[1]);
    photons->set_num(1);
    photons->cell[0] = typename C::idx_t(pos, grid.extent()).linear;
    photons->id[0] = comm.rank() + 1;
    photons->x1[0] = photons->x2[0] = Scalar(0.5);
    photons->x3[0] = 0;
    photons->p1[0] = 1;
    photons->p2[0] = 0;
    photons->p3[0] = 0;
    photons->E[0] = 1;
    photons->weight[0] = comm.rank() + 1;
    photons->path_left[0] = 1;
    photons->copy_to_device();
  };
  init_photon();
  updater->update_photons(1.e-5, 2);
  scalar_field<C> ref_ph(grid, Policy<C>::data_mem_type());
  ref_ph.copy_from(*density);
  scalar_exchange<C>(ref_ph[0], grid, comm.domain_info(), true);
  scalar_exchange<C>(ref_ph[0], grid, comm.domain_info(), false);
  init_photon();
  updater->update(1.e-5, 2);
  Policy<C>::sync_stream();
  equal<C>((*density)[0], ref_ph[0]);
}

template <class C, class Particles>
void
compare_migration(const grid_t<C>& grid, Comm<C>& comm) {
  int zones = 1;
  for (int d = 0; d < C::dim; ++d) zones *= 3;
  Particles p(2 * zones, Policy<C>::data_mem_type());
  const auto ext = grid.extent();
  const auto& info = comm.domain_info();
  for (int zone = 0; zone < zones; ++zone) {
    index_t<C::dim> pos;
    int digits = zone;
    for (int d = 0; d < C::dim; ++d, digits /= 3) {
      const int offset = digits % 3 - 1;
      pos[d] = offset < 0   ? grid.guard[d] - 1
               : offset > 0 ? grid.dims[d] - grid.guard[d]
                            : grid.guard[d] + 3;
    }
    p.cell[zone] = typename C::idx_t(pos, ext).linear;
    p.id[zone] = 1 + 100 * comm.rank() + zone;
    p.p1[zone] = -Scalar(p.id[zone]);
  }
  p.set_num(zones);
  p.copy_to_device();
  comm.send_particles(p, grid);
  Policy<C>::sync_stream();
  p.copy_to_host();
  size_t next = zones;
  for (int code = 1; code < zones; ++code) {
    // Original middle lane, incoming negative-going lane, then positive-going
    // lane, with x contributions already present when y (then z) arrives.
    int digits = code, zone = 0, stride = 1, sender = 0;
    bool present = true;
    index_t<C::dim> pos;
    for (int d = 0; d < C::dim; ++d, digits /= 3, stride *= 3) {
      const int digit = digits % 3, shift = digit == 1   ? -1
                                            : digit == 2 ? 1
                                                         : 0;
      zone += (shift + 1) * stride;
      int coord = info.mpi_coord[d] - shift, n = info.mpi_dims[d];
      if (info.is_periodic[d]) coord = (coord + n) % n;
      if (coord < 0 || coord >= n) present = false;
      sender = sender * n + coord;
      pos[d] = shift < 0   ? grid.dims[d] - grid.guard[d] - 1
               : shift > 0 ? grid.guard[d]
                           : grid.guard[d] + 3;
    }
    if (!present) continue;
    REQUIRE(next < p.number());
    CHECK(p.id[next] == uint64_t(1 + 100 * sender + zone));
    CHECK(p.p1[next] == -Scalar(1 + 100 * sender + zone));
    CHECK(p.cell[next] == typename C::idx_t(pos, ext).linear);
    ++next;
  }
  CHECK(p.number() == next);
}

template <int Dim>
void
exercise(bool periodic, std::vector<int64_t> ranks, int guards) {
  using C = Config<Dim>;
  auto& env = sim_env();
  env.reset();
  auto cells = ranks;
  for (auto& n : cells) n *= 10;
  env.params().add("ranks", ranks);
  env.params().add("periodic_boundary", std::vector<bool>(Dim, periodic));
  env.params().add("N", cells);
  env.params().add("guard", std::vector<int64_t>(Dim, guards));
  env.params().add("size", std::vector<double>(Dim, 0.75));
  env.params().add("lower", std::vector<double>(Dim, 0.40));
  env.params().add("rho_interval", int64_t(2));
  env.params().add("ptc_buffer_size", int64_t(64));
  env.params().add("ph_buffer_size", int64_t(64));
  env.params().add("max_ptc_num", int64_t(64));
  Comm<C> comm;
  grid_ks_t<C> grid(comm);
  auto type = Policy<C>::data_mem_type();
  vector_field<C> a(grid, type), b(grid, type);
  scalar_field<C> q(grid, type);
  typename Comm<C>::guard_fields group(a);
  group.append(b);
  group.append(q);
  std::vector<typename C::multi_array_t> ref;
  std::vector<typename C::multi_array_t*> components{&a[0], &a[1], &a[2], &b[0],
                                                     &b[1], &b[2], &q[0]};
  for (size_t c = 0; c < components.size(); ++c) {
    ref.emplace_back(grid.extent(), type);
    seed<C>(ref.back(), c, comm.rank());
    seed<C>(*components[c], c, comm.rank());
  }
  // Back-to-back additive and overwrite rounds reuse the same receive buffer
  // at different offsets. In 3D the z slab includes the x-y edge and corner.
  for (bool add : {true, false, true}) {
    if (add)
      comm.send_add_guard_cells_on_stream(group);
    else
      comm.send_guard_cells_on_stream(group);
    for (auto& a_ref : ref)
      scalar_exchange<C>(a_ref, grid, comm.domain_info(), add);
    Policy<C>::sync_stream();
    for (size_t c = 0; c < ref.size(); ++c) equal<C>(*components[c], ref[c]);
  }
  compare_migration<C, particles_t>(grid, comm);
  compare_migration<C, photons_t>(grid, comm);
  if constexpr (Dim == 2) compare_filter(grid, comm, guards);
}
}  // namespace

TEST_CASE("Mixed guard fields on an open 2D patch", "[.guard_open]") {
  sim_env();
  int n = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  REQUIRE((n == 4 || n == 8));
  exercise<2>(false, {2, n / 2}, 2);
}
TEST_CASE("Mixed guard fields on a periodic 2D patch", "[.guard_periodic]") {
  sim_env();
  int n = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  REQUIRE((n == 4 || n == 8));
  exercise<2>(true, {2, n / 2}, 3);
}
TEST_CASE("Three-axis periodic corner propagation", "[.guard_xyz]") {
  sim_env();
  int n = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  REQUIRE((n == 4 || n == 8));
  exercise<3>(true, {2, n / 4, 2}, 2);
}
