#include "framework/config.h"
// Dry run of the production e-i torus system order from an existing snapshot.
// The two diagnostics and HDF5 samples are outside the timed interval.
#include "../problems/gr_2d_kerr_schild/src/injector.h"
#include "framework/environment.h"
#include "systems/compute_moments_gr_ks.h"
#include "systems/data_exporter.h"
#include "systems/field_solver_gr_ks_mod.h"
#include "systems/gather_tracked_ptc.h"
#include "systems/policies/exec_policy_dynamic.hpp"
#include "systems/ptc_updater.h"
#include <cmath>
#include <cstdio>

using namespace Aperture;
int
main(int argc, char** argv) {
  using Conf = Config<2>;
  using Exec = exec_policy_dynamic<Conf>;
  auto& env = sim_environment::instance(&argc, &argv, true);
  domain_comm<Conf, exec_policy_dynamic> comm;
  comm.barrier();
  const double before_grid = MPI_Wtime();
  grid_ks_t<Conf> grid(comm);
  const double grid_seconds = MPI_Wtime() - before_grid;
  env.register_system<
      ptc_updater<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(grid,
                                                                      &comm);
  env.register_system<compute_moments_gr_ks<Conf, exec_policy_dynamic>>(grid);
  env.register_system<gather_tracked_ptc<Conf, exec_policy_dynamic>>(grid);
  if (env.params().get_as<bool>("use_radiation", true))
    throw std::invalid_argument("Restart benchmark uses radiation-off torus");
  auto solver = env.register_system<
      field_solver_mod<Conf, exec_policy_dynamic, coord_policy_gr_ks_sph>>(
      grid, &comm);
  if (env.params().get_as<bool>("use_bh_injector", false))
    env.register_system<bh_injector<Conf>>(grid);
  auto io = env.register_system<data_exporter<Conf, exec_policy_dynamic>>(
      grid, &comm);
  env.init();
  uint32_t step = 0;
  double time = 0;
  if (!env.is_restart())
    throw std::invalid_argument("A read-only restart file is required");
  comm.barrier();
  const double before_load = MPI_Wtime();
  io->load_snapshot(env.restart_file(), step, time);
  Exec::sync();
  const double ready = MPI_Wtime();
  double setup_ms[] = {1000 * grid_seconds, 1000 * (ready - before_load),
                       1000 * (ready - before_grid)};
  MPI_Allreduce(MPI_IN_PLACE, setup_ms, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (!comm.rank())
    std::printf("RESTART grid_ms=%.3f load_ms=%.3f ready_ms=%.3f\n",
                setup_ms[0], setup_ms[1], setup_ms[2]);
  env.finish_restart();
  env.set_step(step + 1);
  env.set_time(time + env.params().get_as<double>("dt", 0.01));
  auto diagnose = [&](int elapsed) {
    solver->compute_divs_e_b();
    scalar_field<Conf>* f[5];
    const char* names[] = {"divB", "divE", "Rho_e", "Rho_p", "Rho_i"};
    for (int i = 0; i < 5; ++i) {
      env.get_data(names[i], &f[i]);
      f[i]->copy_to_host();
    }
    double sum[2] = {}, mx[2] = {};
    int nan = 0;
    for (auto idx : (*f[0])[0].indices()) {
      if (!grid.is_in_bound(idx.get_pos())) continue;
      double v[2] = {(*f[0])[0][idx], double((*f[1])[0][idx]) -
                                          (*f[2])[0][idx] - (*f[3])[0][idx] -
                                          (*f[4])[0][idx]};
      for (int i = 0; i < 2; ++i) {
        nan += !std::isfinite(v[i]);
        sum[i] += v[i] * v[i];
        mx[i] = std::max(mx[i], std::abs(v[i]));
      }
    }
    particle_data_t* ptc;
    env.get_data("particles", &ptc);
    std::vector<uint32_t> cells(ptc->number());
    ptc->cell.copy_prefix_to_host(cells.data(), cells.size());
    size_t live = std::count_if(cells.begin(), cells.end(),
                                [](uint32_t c) { return c != empty_cell; });
    size_t max_live = live, max_slots = ptc->number();
    unsigned long long nodes = grid.extent_less().size();
    MPI_Allreduce(MPI_IN_PLACE, &nodes, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &live, 1, MPI_UNSIGNED_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &max_live, 1, MPI_UNSIGNED_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &max_slots, 1, MPI_UNSIGNED_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, sum, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, mx, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &nan, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (!comm.rank())
      std::printf(
          "METRIC ticks=%d nodes=%llu live=%zu max_live=%zu max_slots=%zu "
          "divB_rms=%.12g divB_max=%.12g G_rms=%.12g G_max=%.12g "
          "nonfinite=%d\n",
          elapsed, nodes, live, max_live, max_slots, std::sqrt(sum[0] / nodes),
          mx[0], std::sqrt(sum[1] / nodes), mx[1], nan);
    if (nan) throw std::runtime_error("Nonfinite constraint");
    H5File sample = hdf_create("fields_" + std::to_string(elapsed) + ".h5",
                               H5CreateMode::trunc_parallel);
    for (const char* key :
         {"B", "E", "J", "Rho_e", "Rho_p", "Rho_i", "divB", "divE"})
      io->write_field_data(env.data_map().at(key).get(), key, sample);
  };
  diagnose(0);
  constexpr int warm = 20, timed = 100;
  for (int i = 0; i < warm; ++i) env.update();
  Exec::sync();
  comm.barrier();
  double start = MPI_Wtime();
  for (int i = 0; i < timed; ++i) env.update();
  Exec::sync();
  double ms = (MPI_Wtime() - start) * 1000 / timed;
  MPI_Allreduce(MPI_IN_PLACE, &ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (!comm.rank())
    std::printf("TIMING warm=%d ticks=%d maxrank_ms_per_step=%.9f\n", warm,
                timed, ms);
  diagnose(warm + timed);
}
