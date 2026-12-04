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

#include "catch2/catch_all.hpp"
#include "data/particle_data.h"
#include "data/fields.h"
#include "data/rng_states.h"
#include "framework/config.h"
#include "framework/data.h"
#include "framework/environment.h"
#include "systems/data_exporter.h"
#include "systems/gather_tracked_ptc.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "utils/hdf_wrapper.h"

using namespace Aperture;

int
main(int argc, char* argv[]) {
  auto& env = sim_env();
  int result = Catch::Session().run(argc, argv);
  // REQUIRE(time == Catch::Approx(0.0));

  return result;
}

namespace {
template <class Exporter>
void check_snapshot_prefixes(Exporter& exporter, particle_data_t& ptc,
                             photon_data_t& ph, size_t rank, size_t ranks) {
  constexpr size_t capacity = 32;
  // Check every scalar, flag, cell and 64-bit ID, including an empty rank
  // alongside populated peers and an entirely empty global dataset.
  for (bool empty : {false, true}) {
    const size_t np = empty || (ranks > 1 && rank == 0) ? 0 : 3 + rank % 5;
    const size_t ng = empty || (ranks > 1 && rank == 1) ? 0 : 2 + rank % 5;
    auto fill = [&](auto& pool, size_t number, bool poison) {
      int field = 0;
      using pool_t = std::decay_t<decltype(pool)>;
      visit_struct::for_each(static_cast<typename pool_t::base_type&>(pool),
          [&](const char*, auto& column) {
            using T = std::remove_pointer_t<decltype(column.host_ptr())>;
            T values[capacity];
            for (size_t i = 0; i < capacity; ++i)
              values[i] = poison ? T(1) : T(256 * rank + 32 * field + i + 2);
            if constexpr (std::is_same_v<T, uint64_t>)
              if (!poison) for (auto& v : values) v += uint64_t(1) << 42;
            column.copy_prefix_from_host(values, capacity);
            ++field;
          });
      pool.set_num(number);
    };
    fill(ptc, np, false);
    fill(ph, ng, false);
    const std::string path = "Data/snapshot_prefix.h5";
    REQUIRE(exporter.write_snapshot(path, 17, 0.5));
    fill(ptc, capacity, true);
    fill(ph, capacity, true);
    uint32_t step = 0;
    double time = 0;
    exporter.load_snapshot(path, step, time);
    CHECK(step == 17);
    CHECK(time == 0.5);
    auto check = [&](auto& pool, size_t number) {
      CHECK(pool.number() == number);
      int field = 0;
      using pool_t = std::decay_t<decltype(pool)>;
      visit_struct::for_each(static_cast<typename pool_t::base_type&>(pool),
          [&](const char*, auto& column) {
            using T = std::remove_pointer_t<decltype(column.host_ptr())>;
            T values[capacity];
            column.copy_prefix_to_host(values, capacity);
            for (size_t i = 0; i < capacity; ++i) {
              T expected = T(256 * rank + 32 * field + i + 2);
              if constexpr (std::is_same_v<T, uint64_t>) expected += uint64_t(1) << 42;
              REQUIRE(values[i] == (i < number ? expected : T(1)));
            }
            ++field;
          });
    };
    check(ptc, np);
    check(ph, ng);
  }

  // Only the final rank has an undersized pool. All ranks must reject the
  // restart together, before the particle-column collective.
  ptc.set_num(rank + 1 == ranks ? 2 : 0);
  const std::string oversize = "Data/undersized_pool.h5";
  REQUIRE(exporter.write_snapshot(oversize, 18, 1.0));
  if (rank + 1 == ranks) ptc.resize(1);
  uint32_t step = 0;
  double time = 0;
  REQUIRE_THROWS_AS(exporter.load_snapshot(oversize, step, time), std::length_error);
}
}  // namespace

TEST_CASE("Writing and reading snapshot", "[snapshot][snapshot_prefix]") {
  using Conf = Config<3>;
  auto& env = sim_env();

  env.params().add("log_level", (int64_t)LogLevel::detail);
  env.params().add("N", std::vector<int64_t>({64, 64, 128}));
  env.params().add("ranks", std::vector<int64_t>({2, 2, 2}));
  env.params().add("guard", std::vector<int64_t>({2, 2, 2}));
  env.params().add("size", std::vector<double>({1.0, 1.0, 2.0}));
  env.params().add("lower", std::vector<double>({0.0, 0.0, 0.0}));
  env.params().add("max_tracked_num", 1000l);
  // env.params().add("ptc_output_interval", 0l);
  env.params().add<int64_t>("downsample", 2);

  domain_comm<Conf, exec_policy_dynamic> comm;
  grid_t<Conf> grid(comm);
  using exec_tag = typename exec_policy_dynamic<Conf>::exec_tag;
  auto mem_type = exec_policy_dynamic<Conf>::debug_mem_type();
  // scalar_field<Conf> fs(grid, MemType::device_managed);
  auto fs = env.register_data<scalar_field<Conf>>("scalar", grid, mem_type);
  fs->include_in_snapshot(true);
  // vector_field<Conf> fv(grid, MemType::device_managed);
  auto fv = env.register_data<vector_field<Conf>>("vector", grid, mem_type);
  fv->include_in_snapshot(true);
  auto E = env.register_data<vector_field<Conf>>("E", grid, mem_type);
  auto B = env.register_data<vector_field<Conf>>("B", grid, mem_type);
  auto ptc = env.register_data<particle_data_t>("particles", 1000, mem_type);
  ptc->include_in_snapshot(true);
  auto ph = env.register_data<photon_data_t>("photons", 32,
                                             exec_policy_dynamic<Conf>::tmp_mem_type());
  ph->include_in_snapshot(true);
  auto states = env.register_data<rng_states_t<exec_tag>>("rng_states");
  states->include_in_snapshot(true);
  auto tracker = env.register_system<gather_tracked_ptc<Conf, exec_policy_dynamic>>(grid);
  auto exporter = env.register_system<data_exporter<Conf, exec_policy_dynamic>>(grid, &comm);

  env.init();

  // Check the writer of shared metadata and a subset read on a serial handle.
  const std::string metadata_path = "Data/root_metadata.h5";
  {
    auto file = hdf_create(metadata_path, H5CreateMode::trunc_parallel);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const int bounds[] = {rank + 7, rank + 13};
    file.write(rank + 5, "step");
    file.write(bounds, 2, "bounds");
  }
  {
    H5File file(metadata_path, H5OpenMode::read_only);
    CHECK(file.read_scalar<int>("step") == 5);
    int values[] = {-1, -1, -1};
    file.read_subset(values, 3, "bounds", 0, 2, 1);
    CHECK(values[0] == -1);
    CHECK(values[1] == 7);
    CHECK(values[2] == 13);
  }

  fs->set_values(0, [](auto x1, auto x2, auto x3) { return 3.0f; });
  fv->set_values(0, [](auto x1, auto x2, auto x3) {
    return 1.0f;
  });
  fv->set_values(1, [](auto x1, auto x2, auto x3) {
    return 2.0f;
  });
  fv->set_values(2, [](auto x1, auto x2, auto x3) {
    return 3.0f;
  });

  Logger::print_info("Before append");
  // particle_data_t ptc(1000, MemType::device_managed);
  for (int i = 0; i < 100; i++) {
    ptc_append(exec_tags::host{}, *ptc, {0.1, 0.2, 0.3}, {1.0, 2.0, 3.0},
                16 + 16 * 36 + 32 * 36 * 36, 1.0, flag_or(PtcFlag::tracked));
  }

  Logger::print_info_all("Before writing snapshot");
  exporter->write_snapshot("Data/snapshot_mpi.h5", 0, 0.0);
  // Advance a rank-local stream on both mirrors after the checkpoint. A
  // device readback after restart must recover the original stream as well.
  auto& streams = states->states();
  const auto last = states->size() - 1;
  streams.copy_to_host(last, 1);
  auto saved_stream = streams[last];
  streams[last].next();
  streams.copy_to_device(last, 1);
  tracker->update(0.0, 0);
  Logger::print_info_all("Before writing output");
  // exporter->update(0.0, 0);
  ptc->init();
  fs->init();
  fv->init();
  for (int i = 0; i < 100; i++) {
    REQUIRE(ptc->cell[i] == empty_cell);
  }

  uint32_t step = 1;
  double time = 1.0;
  exporter->load_snapshot("Data/snapshot_mpi.h5", step, time);
  streams.copy_to_host(last, 1);
  for (int word = 0; word < 4; ++word)
    CHECK(streams[last].s[word] == saved_stream.s[word]);

  Logger::print_info_all("number is {}", ptc->number());
  CHECK(step == 0);
  CHECK(time == 0.0);

  REQUIRE(ptc->number() == 100);
  for (int i = 0; i < 100; i++) {
    REQUIRE(ptc->x1[i] == Catch::Approx(0.1));
    REQUIRE(ptc->x2[i] == Catch::Approx(0.2));
    REQUIRE(ptc->x3[i] == Catch::Approx(0.3));

    REQUIRE(ptc->cell[i] ==
                  16 + 16 * 36 + 32 * 36 * 36);
  }
  check_snapshot_prefixes(*exporter, *ptc, *ph, comm.rank(), comm.size());
}

TEST_CASE("Writing tracked particles") {

}
