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

#include "core/detail/multi_array_helpers.h"
#include "data/multi_array_data.hpp"
#include "data/particle_data.h"
#include "data_exporter.h"
#include "framework/config.h"
#include "framework/environment.h"
#include "framework/params_store.h"
#include "systems/radial_restart.hpp"
#include "utils/for_each_dual.hpp"
#include "utils/timer.h"
#include <mpi.h>
#if (__GNUC__ >= 8 || __clang_major__ >= 7) && \
    !defined(__USE_BOOST_FILESYSTEM__)
#include <filesystem>
#else
#define USE_BOOST_FILESYSTEM
#include <boost/filesystem.hpp>
#endif
// #include <fmt/ostream.h>
#include <fmt/core.h>

#ifndef USE_BOOST_FILESYSTEM
namespace fs = std::filesystem;
#else
namespace fs = boost::filesystem;
#endif

namespace Aperture {

template <typename Conf, template <class> class ExecPolicy>
// data_exporter<Conf>::data_exporter(sim_environment& env,
data_exporter<Conf, ExecPolicy>::data_exporter(
    const grid_t<Conf>& grid, const domain_comm<Conf, ExecPolicy>* comm)
    : m_grid(grid), m_comm(comm), m_output_grid(grid) {
  sim_env().params().get_value("ptc_output_interval", m_ptc_output_interval);
  sim_env().params().get_value("fld_output_interval", m_fld_output_interval);
  sim_env().params().get_value("output_on_initial_step", m_output_on_initial_step);
  sim_env().params().get_value("snapshot_interval", m_snapshot_interval);
  sim_env().params().get_value("output_dir", m_output_dir);
  sim_env().params().get_value("downsample", m_downsample);
  sim_env().params().get_value("num_snapshots", m_num_snapshots);
  sim_env().params().get_value("fld_output_resample", m_resample);
  sim_env().params().get_value("special_snapshot_interval", m_special_snapshot_interval);

  // Obtain the output grid
  for (int i = 0; i < Conf::dim; i++) {
    m_output_grid.N[i] = m_grid.reduced_dim(i) / m_downsample;
    m_output_grid.dims[i] =
        m_grid.reduced_dim(i) / m_downsample + 2 * m_grid.guard[i];
    m_output_grid.offset[i] = m_grid.offset[i] / m_downsample;
  }
  tmp_grid_data.resize(m_output_grid.extent_less());

  // Obtain the global extent of the grid
  sim_env().params().get_vec_t("N", m_global_ext);
  m_global_ext /= m_downsample;
  m_global_ext.get_strides();
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::set_radial_output_slab(
    const std::vector<int>& cuts, int rank, int fine_ticks) {
  m_endpoint_ticks = fine_ticks;
  const int lo = cuts.at(rank), hi = cuts.at(rank + 1);
  if (lo < m_grid.offset[0] || hi > m_grid.offset[0] + m_grid.N[0] ||
      lo % m_downsample || hi % m_downsample)
    throw std::invalid_argument("Output slab outside patch or misaligned");
  m_source_offset[0] = lo - m_grid.offset[0];
  m_slab_cuts = cuts;
  m_global_ext[0] = cuts.back() / m_downsample;
  m_global_ext.get_strides();
  m_output_grid.offset[0] = lo / m_downsample;
  m_output_grid.N[0] = (hi - lo) / m_downsample;
  m_output_grid.dims[0] = m_output_grid.N[0] + 2 * m_grid.guard[0];
  tmp_grid_data.resize(m_output_grid.extent_less());
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::resume_output_series(
    const std::string& filename, H5File& snapshot) {
  m_fld_num = snapshot.read_scalar<int>("output_fld_num");
  m_ptc_num = snapshot.read_scalar<int>("output_ptc_num");
  m_current_snapshot =
      (snapshot.read_scalar<int>("current_snapshot") + 1) % m_num_snapshots;
  if (is_root()) {
    auto source = fs::canonical(filename).replace_extension(".xmf");
    if (fs::exists(source) &&
        fs::equivalent(source.parent_path(), m_output_dir))
      fs::copy_file(source, fs::path(m_output_dir) / "data.xmf",
                    fs::copy_options::overwrite_existing);
  }
}

template <typename Conf, template <class> class ExecPolicy>
data_exporter<Conf, ExecPolicy>::~data_exporter() {
  if (m_xmf.is_open()) {
    m_xmf.close();
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::init() {
  // make sure output directory is a directory
  if (m_output_dir.back() != '/') m_output_dir.push_back('/');
  fs::path outPath(m_output_dir);

  // Directory creation and config-file copy are filesystem metadata
  // operations on the same path; at large rank counts having every rank
  // do them hammers the Lustre MDS (metadata server), with observed
  // startup ~O(N^2). Do them on rank 0 only, then barrier before
  // write_grid() opens grid.h5 inside the directory.
  if (is_root()) {
#ifndef USE_BOOST_FILESYSTEM
    std::error_code returnedError;
    fs::create_directories(outPath, returnedError);
#else
    fs::create_directories(outPath);
#endif
    copy_config_file();
  }
  if (m_comm != nullptr) m_comm->barrier();

  // Write the grid in the simulation to the output directory. Bracketed
  // with a barrier-clamped timer so we can localize startup cost.
  timer::stamp("write_grid");
  write_grid();
  if (m_comm != nullptr) m_comm->barrier();
  timer::show_duration_since_stamp("write_grid", "ms", "write_grid");

  // Register the graceful-stop checkpoint callback with the environment.
  sim_env().register_force_snapshot([this](uint32_t step, double time) {
    return this->force_snapshot(step, time);
  });
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::register_data_components() {
  // tmp_E = m_env.register_data<vector_field<Conf>>("E_output", m_output_grid,
  //                                                 field_type::vert_centered);
  // tmp_B = m_env.register_data<vector_field<Conf>>("B_output", m_output_grid,
  //                                                 field_type::vert_centered);
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_field_data(data_t* data,
                                                  const std::string& name,
                                                  H5File& datafile,
                                                  bool snapshot) {
  using value_t = typename Conf::value_t;
  if (auto* ptr = dynamic_cast<vector_field<Conf>*>(data)) {
    Logger::print_detail("Writing vector field {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<scalar_field<Conf>*>(data)) {
    Logger::print_detail("Writing scalar field {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<field_t<4, Conf>*>(data)) {
    Logger::print_detail("Writing 4-vector field {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<field_t<6, Conf>*>(data)) {
    Logger::print_detail("Writing antisymmetric 4-tensor field {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<field_t<10, Conf>*>(data)) {
    Logger::print_detail("Writing symmetric 4-tensor field {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<scalar_data<value_t>*>(data)) {
    Logger::print_detail("Writing scalar data {}", name);
    write(*ptr, name, datafile, false);
    // } else if (auto* ptr = dynamic_cast<momentum_space<Conf>*>(data)) {
    //   Logger::print_detail("Writing momentum space data");
    //   write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<phase_space<Conf, 1>*>(data)) {
    Logger::print_detail("Writing 1D phase space data {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<phase_space<Conf, 2>*>(data)) {
    Logger::print_detail("Writing 2D phase space data {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<phase_space<Conf, 3>*>(data)) {
    Logger::print_detail("Writing 3D phase space data {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<phase_space_vlasov<Conf, 1>*>(data)) {
    Logger::print_detail("Writing 1D phase space data {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<multi_array_data<float, 1>*>(data)) {
    Logger::print_detail("Writing 1D array {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<multi_array_data<float, 2>*>(data)) {
    Logger::print_detail("Writing 2D array {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<multi_array_data<float, 3>*>(data)) {
    Logger::print_detail("Writing 3D array {}", name);
    write(*ptr, name, datafile, false);
  } else if (auto* ptr = dynamic_cast<multi_array_data<uint32_t, 3>*>(data)) {
    Logger::print_detail("Writing 3D array {}", name);
    write(*ptr, name, datafile, false);
  } else {
    Logger::print_detail("Data exporter doesn't know how to write {}", name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::update(double dt, uint32_t step) {
  double time = sim_env().get_time();
  using value_t = typename Conf::value_t;

  // Load snapshot if it is a restart
  if (sim_env().is_restart()) {
    double time = 0.0;
    load_snapshot(sim_env().restart_file(), step, time);
    sim_env().set_step(step);
    sim_env().set_time(time);
    sim_env().finish_restart();
    return;
  }

  // Enter the existing I/O barrier once, just before the first write.
  bool wrote_output = false;
  auto begin_output = [&] {
    if (!wrote_output) {
      if (m_comm != nullptr) m_comm->barrier();
      sim_env().mark_output_step();
      wrote_output = true;
    }
  };
  // When output_on_initial_step=false, suppress the file output that would
  // otherwise fire at step 0 (the initial dump). Snapshots already require
  // step > 0, so they need no guard.
  auto due = [&](uint32_t interval) {
    return interval &&
           (step == 0 || step % interval < uint32_t(m_endpoint_ticks));
  };
  bool skip_initial = (step == 0 && !m_output_on_initial_step);
  if (!skip_initial && due(m_fld_output_interval)) {
    begin_output();
    // timer::stamp("write_field");
    // Output downsampled fields!
    std::string filename =
        fmt::format("{}fld.{:05d}.h5", m_output_dir, m_fld_num);
    auto create_mode = H5CreateMode::trunc_parallel;
    // if (!is_multi_rank()) create_mode = H5CreateMode::trunc;
    if (sim_env().use_mpi() == false) create_mode = H5CreateMode::trunc;
    H5File datafile = hdf_create(filename, create_mode);

    datafile.write(step, "step");
    datafile.write(time, "time");

    if (!m_xmf.is_open() && is_root()) {
      if (m_fld_num && fs::exists(m_output_dir + "data.xmf"))
        m_xmf.open(m_output_dir + "data.xmf",
                   std::ios::in | std::ios::out | std::ios::ate);
      else
        m_xmf.open(m_output_dir + "data.xmf");
    }
    write_xmf_step_header(m_xmf_buffer, time);

    // Loop over all data components and output according to their type
    for (auto& it : sim_env().data_map()) {
      // Do not output the skipped components
      if (it.second->skip_output()) continue;
      if (it.second->m_special_output_interval != 0) continue;

      // Logger::print_info("Working on {}", it.first);
      auto data = it.second.get();
      write_field_data(data, it.first, datafile, false);

      if (data->reset_after_output()) {
        data->init();
      }
    }

    datafile.close();

    // Only write the xmf file on the root rank
    if (is_root()) {
      write_xmf_step_close(m_xmf_buffer);
      write_xmf_tail(m_xmf_buffer);

      if (m_xmf.tellp() == std::streampos(0)) {
        write_xmf_head(m_xmf);
      } else {
        m_xmf.seekp(-26, std::ios_base::end);
      }
      m_xmf << m_xmf_buffer << std::flush;
      m_xmf_buffer = "";
    }

    // Increment the output number
    m_fld_num += 1;
    // timer::show_duration_since_stamp("write_field", "ms",
    //                                  "write_field");
  }

  if (!skip_initial && m_ptc_output_interval > 0 &&
      due(m_ptc_output_interval)) {
    begin_output();
    // Output tracked particles!
    std::string filename =
        fmt::format("{}ptc.{:05d}.h5", m_output_dir, m_ptc_num);
    auto create_mode = H5CreateMode::trunc_parallel;
    if (sim_env().use_mpi() == false) create_mode = H5CreateMode::trunc;
    H5File datafile = hdf_create(filename, create_mode);

    datafile.write(step, "step");
    datafile.write(time, "time");

    for (auto& it : sim_env().data_map()) {
      auto data = it.second.get();
      if (auto* ptr = dynamic_cast<tracked_particles_t*>(data)) {
        Logger::print_detail("Writing tracked particles");
        write(*ptr, it.first, datafile, false);
      } else if (auto* ptr = dynamic_cast<tracked_photons_t*>(data)) {
        Logger::print_detail("Writing tracked photons");
        write(*ptr, it.first, datafile, false);
      }
    }
    m_ptc_num += 1;
    datafile.close();
  }

  // Loop over the data map again to find special output cases
  for (auto& it : sim_env().data_map()) {
    // m_special_output_interval == 0 means it follows the standard output
    // interval rule
    if (it.second->m_special_output_interval == 0) continue;

    if (!skip_initial && due(it.second->m_special_output_interval)) {
      begin_output();
      // Specifically write output file for this data component

      auto data = it.second.get();
      std::string filename = fmt::format("{}data_{}.{:05d}.h5", m_output_dir,
                                         it.first, data->m_special_output_num);
      auto create_mode = H5CreateMode::trunc_parallel;
      if (sim_env().use_mpi() == false) create_mode = H5CreateMode::trunc;
      H5File datafile = hdf_create(filename, create_mode);

      datafile.write(step, "step");
      datafile.write(time, "time");

      write_field_data(data, it.first, datafile, false);

      if (data->reset_after_output()) {
        data->init();
      }

      datafile.close();
      data->m_special_output_num += 1;
    }
  }

  if (!m_slab_cuts.empty() && step && due(m_special_snapshot_interval) &&
      !due(m_snapshot_interval)) {
    begin_output();
    auto name = fmt::format("snapshot{}.h5", step);
    if (!write_snapshot((fs::path(m_output_dir) / name).string(), step, time))
      throw std::runtime_error("Permanent patch checkpoint failed");
  }
  // Save snapshot
  if (m_snapshot_interval > 0 && due(m_snapshot_interval) && step > 0) {
    begin_output();
    std::string snapshot_name("snapshot");
    snapshot_name += std::to_string(m_current_snapshot) + ".h5";
    bool snapshot_ok = write_snapshot(
        (fs::path(m_output_dir) / snapshot_name).string(), step, time);
    if (!snapshot_ok && !m_slab_cuts.empty())
      throw std::runtime_error("Patch checkpoint failed");
    if (snapshot_ok) {
      update_latest_symlink(snapshot_name);
    }
    // On failure keep the symlink and the rotation slot where they are, so the
    // last good snapshot stays reachable and the next attempt retries this
    // slot rather than consuming the one holding the last good state.
    if (m_special_snapshot_interval > 0 && due(m_special_snapshot_interval) &&
        step > 0) {
      // Permanent named snapshot -- do NOT update the rotating "latest" symlink.
      std::string special_name = std::string("snapshot") + std::to_string(step) + ".h5";
      if (!write_snapshot((fs::path(m_output_dir) / special_name).string(),
                          step, time) &&
          !m_slab_cuts.empty())
        throw std::runtime_error("Permanent patch checkpoint failed");
    }
    // Both copies describe the same resume point and rotation slot.
    if (snapshot_ok) {
      m_current_snapshot += 1;
      m_current_snapshot = m_current_snapshot % m_num_snapshots;
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
bool
data_exporter<Conf, ExecPolicy>::write_snapshot(const std::string& filename,
                                                uint32_t step, double time) {
  auto create_mode = H5CreateMode::trunc_parallel;
  if (sim_env().use_mpi() == false) create_mode = H5CreateMode::trunc;
  // if (!is_multi_rank()) create_mode = H5CreateMode::trunc;
  H5File snapfile = hdf_create(filename, create_mode);

  // Bail out before any collective write if the file could not be created.
  // The reduction is essential, not just informative: the writes below are
  // collective, so if some ranks returned early and others did not, the run
  // would deadlock instead of failing. Every rank must reach the same verdict.
  int local_ok = snapfile.is_valid() ? 1 : 0;
  int global_ok = local_ok;
  if (sim_env().use_mpi()) {
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  }
  if (!global_ok) {
    Logger::print_err(
        "Failed to write snapshot {} at step {} -- leaving previous snapshots "
        "untouched",
        filename, step);
    return false;
  }

  // Walk over all data components and write them to the snapshot file according
  // to their `include_in_snapshot`
  for (auto& it : sim_env().data_map()) {
    auto data = it.second.get();
    if (!data->include_in_snapshot()) {
      continue;
    }
    Logger::print_detail("Writing {} to snapshot", it.first);
    if (auto* ptr = dynamic_cast<vector_field<Conf>*>(data)) {
      write(*ptr, it.first, snapfile, true);
    } else if (auto* ptr = dynamic_cast<scalar_field<Conf>*>(data)) {
      write(*ptr, it.first, snapfile, true);
    } else if (auto* ptr = dynamic_cast<particle_data_t*>(data)) {
      // write(*ptr, it.first, snapfile, true);
      write_ptc_snapshot(*ptr, it.first, snapfile);
      // Also write particle numbers of each rank
      size_t ptc_num = ptr->number();
      if (!m_slab_cuts.empty()) {
        uint32_t next = 0;
        ptr->ptc_id().copy_prefix_to_host(&next, 1);
        snapfile.write_parallel(&next, 1, m_comm->size(), m_comm->rank(), 1, 0,
                                "ks_next_ptc_id");
      }
      int num_ranks = 1;
      int rank = 0;
      if (is_multi_rank()) {
        num_ranks = m_comm->size();
        rank = m_comm->rank();
        snapfile.write_parallel(&ptc_num, 1, num_ranks, rank, 1, 0, "ptc_num");
      } else {
        snapfile.write(&ptc_num, 1, "ptc_num");
      }
    } else if (auto* ptr = dynamic_cast<photon_data_t*>(data)) {
      // write(*ptr, it.first, snapfile, true);
      write_ptc_snapshot(*ptr, it.first, snapfile);
      // Also write photon numbers of each rank
      size_t ph_num = ptr->number();
      int num_ranks = 1;
      int rank = 0;
      if (is_multi_rank()) {
        num_ranks = m_comm->size();
        rank = m_comm->rank();
        snapfile.write_parallel(&ph_num, 1, num_ranks, rank, 1, 0, "ph_num");
      } else {
        snapfile.write(&ph_num, 1, "ph_num");
      }
    } else if (auto* ptr = dynamic_cast<rng_states_t<exec_tag>*>(data)) {
      write(*ptr, it.first, snapfile, true);
    }
  }

  // Write simulation stats
  snapfile.write(step, "step");
  snapfile.write(time, "time");
  snapfile.write(m_fld_num, "output_fld_num");
  snapfile.write(m_ptc_num, "output_ptc_num");
  snapfile.write(m_fld_output_interval, "output_fld_interval");
  snapfile.write(m_ptc_output_interval, "output_ptc_interval");
  snapfile.write(m_current_snapshot, "current_snapshot");
  if constexpr (Conf::dim == 2) {
    const auto& cuts = m_slab_cuts.empty() ? m_grid.radial_cuts() : m_slab_cuts;
    if (!cuts.empty()) {
      detail::radial_layout layout{
          cuts,
          int(m_global_ext[0] * m_downsample),
          int(m_global_ext[1] * m_downsample),
          m_grid.guard[0],
          m_grid.guard[1],
          m_comm ? m_comm->domain_info().mpi_dims[1] : 1};
      auto write_metadata = [&](const char* name,
                                const std::vector<int>& values) {
        if (is_multi_rank())
          snapfile.write_parallel(values.data(), values.size(), values.size(),
                                  0, is_root() ? values.size() : 0, 0, name);
        else
          snapfile.write(values.data(), values.size(), name);
      };
      write_metadata("radial_layout", layout.metadata());
      write_metadata("radial_cuts", layout.cuts);
    }
  }

  snapfile.close();

  // Copy the current data.xmf file to a snapshot one.  There is none yet
  // if no field output has been written (a snapshot before the first
  // output step); copy_file would throw after the snapshot itself is good.
  std::string xmf_file = m_output_dir + "data.xmf";
  auto xmf_snapshot_file =
      fs::path(filename).replace_extension(".xmf").string();
  if (is_root() && fs::exists(xmf_file)) {
    Logger::print_detail("Copying xmf file from {} to {}", xmf_file,
                         xmf_snapshot_file);
#ifndef USE_BOOST_FILESYSTEM
    fs::copy_file(xmf_file, xmf_snapshot_file,
                  fs::copy_options::overwrite_existing);
#else
    fs::copy_file(xmf_file, xmf_snapshot_file,
                  fs::copy_option::overwrite_if_exists);
#endif
  }

  Logger::print_info("Finished writing snapshot at time {}, step {}",
                     time, step);
  return true;
}

template <typename Conf, template <class> class ExecPolicy>
bool
data_exporter<Conf, ExecPolicy>::force_snapshot(uint32_t step, double time) {
  std::string snapshot_name("snapshot");
  snapshot_name += std::to_string(m_current_snapshot) + ".h5";
  if (!write_snapshot((fs::path(m_output_dir) / snapshot_name).string(), step,
                      time)) {
    // Do NOT move the symlink or advance the rotation. Repointing
    // snapshot_latest.h5 at a file we just failed to write silently rewinds
    // the run to whatever stale state that file still holds.
    return false;
  }
  update_latest_symlink(snapshot_name);
  m_current_snapshot = (m_current_snapshot + 1) % m_num_snapshots;
  return true;
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::update_latest_symlink(
    const std::string& target_basename) {
  if (!is_root()) return;
  fs::path latest = fs::path(m_output_dir) / "snapshot_latest.h5";
  fs::path latest_tmp = fs::path(m_output_dir) / "snapshot_latest.h5.tmp";
  std::error_code ec;
  fs::remove(latest_tmp, ec);
  // Use a relative target so the symlink survives directory moves.
  fs::create_symlink(target_basename, latest_tmp, ec);
  if (ec) {
    if (!m_slab_cuts.empty())
      throw std::runtime_error("Cannot create snapshot_latest: " +
                               ec.message());
    Logger::print_err("Failed to create snapshot_latest symlink: {}",
                      ec.message());
    return;
  }
  fs::rename(latest_tmp, latest, ec);
  if (ec) {
    if (!m_slab_cuts.empty())
      throw std::runtime_error("Cannot publish snapshot_latest: " +
                               ec.message());
    Logger::print_err("Failed to rename snapshot_latest symlink: {}",
                      ec.message());
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::load_snapshot(const std::string& filename,
                                               uint32_t& step, double& time) {
  H5File snapfile(filename, H5OpenMode::read_parallel);
  // If `filename` is a symlink (e.g. snapshot_latest.h5 -> snapshot0.h5),
  // resolve it so the derived xmf basename matches the actual on-disk file.
  fs::path snap_path(filename);
  std::error_code symlink_ec;
  if (fs::is_symlink(snap_path, symlink_ec)) {
    fs::path tgt = fs::read_symlink(snap_path, symlink_ec);
    if (!symlink_ec) {
      snap_path = tgt.is_absolute() ? tgt : (snap_path.parent_path() / tgt);
    }
  }
  std::string xmf_stem = snap_path.stem().string();
  std::string xmf_filename = xmf_stem + ".xmf";

  // Read simulation stats
  step = snapfile.read_scalar<uint32_t>("step");
  Logger::print_info("Snapshot step is {}", step);
  time = snapfile.read_scalar<double>("time");
  Logger::print_info("Snapshot time is {}", time);
  m_fld_num = snapfile.read_scalar<int>("output_fld_num");
  m_ptc_num = snapfile.read_scalar<int>("output_ptc_num");
  m_current_snapshot = snapfile.read_scalar<int>("current_snapshot") + 1;
  m_current_snapshot = m_current_snapshot % m_num_snapshots;

  detail::radial_layout writer{}, reader{};
  bool repartition = false;
  if constexpr (Conf::dim == 2) {
    if (!m_grid.radial_cuts().empty() || snapfile.exists("radial_cuts")) {
      const int rr = m_comm ? m_comm->domain_info().mpi_dims[0] : 1;
      const int rt = m_comm ? m_comm->domain_info().mpi_dims[1] : 1;
      reader = {m_grid.radial_cuts(),
                int(m_global_ext[0] * m_downsample),
                int(m_global_ext[1] * m_downsample),
                m_grid.guard[0],
                m_grid.guard[1],
                rt};
      if (reader.cuts.empty()) reader.set_uniform(rr);
      writer = detail::snapshot_radial_layout(snapfile, reader, rr);
      // Legacy field slabs include both exterior guards. Verify the physical
      // mesh before decoding rank-local particle cells or entering field I/O.
      const std::vector<hsize_t> field_shape{
          hsize_t(reader.nth + 2 * reader.gt),
          hsize_t(reader.nr + 2 * reader.gr)};
      for (const auto& item : sim_env().data_map()) {
        if (!item.second->include_in_snapshot()) continue;
        if (dynamic_cast<scalar_field<Conf>*>(item.second.get()) ||
            dynamic_cast<vector_field<Conf>*>(item.second.get())) {
          auto key =
              item.first +
              (dynamic_cast<vector_field<Conf>*>(item.second.get()) ? "1" : "");
          if (snapfile.shape(key) != field_shape)
            throw std::runtime_error("Incompatible snapshot field geometry: " +
                                     key);
        }
        if (auto* rng =
                dynamic_cast<rng_states_t<exec_tag>*>(item.second.get())) {
          if (snapfile.shape(item.first) !=
              std::vector<hsize_t>{hsize_t(rng->size()) * 4 * rr * rt})
            throw std::runtime_error(
                "Incompatible snapshot RNG rank/lane count");
        }
      }
      repartition = writer.cuts != reader.cuts ||
                    writer.polar_ranks != reader.polar_ranks;
    }
  }
  auto restore_pool = [&](auto& pool, const std::string& key, size_t count,
                          size_t offset) {
    if constexpr (Conf::dim == 2) {
      if (repartition) {
        detail::read_radial_particles<Conf>(snapfile, key, pool, count, offset,
                                            m_comm ? m_comm->rank() : 0, writer,
                                            reader);
        return;
      }
    }
    read_ptc_snapshot(pool, key, snapfile, count, offset);
  };

  // Walk over all data components and read them from the snapshot file
  // according to their `include_in_snapshot`
  for (auto& it : sim_env().data_map()) {
    auto data = it.second.get();
    if (!data->include_in_snapshot()) {
      continue;
    }
    Logger::print_detail("Loading {} from snapshot", it.first);
    if (auto* ptr = dynamic_cast<vector_field<Conf>*>(data)) {
      read(*ptr, it.first, snapfile, true);
      if (m_comm != nullptr) {
        m_comm->send_guard_cells(*ptr);
      }
    } else if (auto* ptr = dynamic_cast<scalar_field<Conf>*>(data)) {
      read(*ptr, it.first, snapfile, true);
      if (m_comm != nullptr) {
        m_comm->send_guard_cells(*ptr);
      }
    } else if (auto* ptr = dynamic_cast<particle_data_t*>(data)) {
      size_t ptc_num;
      int rank = 0;
      if (is_multi_rank()) {
        rank = m_comm->rank();
        snapfile.read_subset(&ptc_num, 1, "ptc_num", rank, 1, 0);
      } else {
        snapfile.read_array(&ptc_num, 1, "ptc_num");
      }
      Logger::print_info_all("rank {} has ptc_num {}", rank, ptc_num);
      uint64_t total = ptc_num, offset = 0;
      if (is_multi_rank()) {
        m_comm->get_total_num_offset(ptc_num, total, offset);
      }
      restore_pool(*ptr, it.first, ptc_num, offset);
      if (snapfile.exists("ks_next_ptc_id")) {
        uint32_t next = 0;
        snapfile.read_subset(&next, 1, "ks_next_ptc_id", rank, 1, 0);
        ptr->ptc_id().copy_prefix_from_host(&next, 1);
      }
    } else if (auto* ptr = dynamic_cast<photon_data_t*>(data)) {
      size_t ph_num;
      int rank = 0;
      if (is_multi_rank()) {
        rank = m_comm->rank();
        snapfile.read_subset(&ph_num, 1, "ph_num", rank, 1, 0);
      } else {
        snapfile.read_array(&ph_num, 1, "ph_num");
      }
      Logger::print_info_all("rank {} has ph_num {}", rank, ph_num);
      uint64_t total = ph_num, offset = 0;
      if (is_multi_rank()) {
        m_comm->get_total_num_offset(ph_num, total, offset);
      }
      restore_pool(*ptr, it.first, ph_num, offset);
    } else if (auto* ptr = dynamic_cast<rng_states_t<exec_tag>*>(data)) {
      read(*ptr, it.first, snapfile, true);
    }
  }

  // read field output interval to sort out the xmf file
  auto fld_interval = snapfile.read_scalar<int>("output_fld_interval");

  // Copy snapshot.xmf back to data.xmf (absent if the snapshot predates
  // the first field output).
  std::string xmf_file = m_output_dir + "data.xmf";
  std::string xmf_snapshot_file = m_output_dir + xmf_filename;
  if (fs::exists(xmf_snapshot_file)) {
    Logger::print_detail("Copying xmf file from {} to {}", xmf_snapshot_file,
                         xmf_file);
#ifndef USE_BOOST_FILESYSTEM
    fs::copy_file(xmf_snapshot_file, xmf_file,
                  fs::copy_options::overwrite_existing);
#else
    fs::copy_file(xmf_snapshot_file, xmf_file,
                  fs::copy_option::overwrite_if_exists);
#endif
  }

  snapfile.close();
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::copy_config_file() {
  std::string path = m_output_dir + "config.toml";
  std::string conf_file =
      sim_env().params().template get_as<std::string>("config_file");
  Logger::print_detail("Copying config file from {} to {}", conf_file, path);
  fs::path conf_path(conf_file);
  if (fs::exists(conf_path)) {
#ifndef USE_BOOST_FILESYSTEM
    fs::copy_file(conf_file, path, fs::copy_options::overwrite_existing);
#else
    fs::copy_file(conf_file, path, fs::copy_option::overwrite_if_exists);
#endif
  } else {
    sim_env().params().write(path);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_grid() {
  std::string meshfilename = m_output_dir + "grid.h5";
  Logger::print_info("Writing to grid file {}", meshfilename);
  auto create_mode = H5CreateMode::trunc_parallel;
  if (sim_env().use_mpi() == false) create_mode = H5CreateMode::trunc;
  H5File meshfile = hdf_create(meshfilename, create_mode);

  // std::vector<float> x1_array(out_ext.x);
  multi_array<output_type, Conf::dim> x1_array(m_output_grid.extent_less(),
                                         MemType::host_only);
  multi_array<output_type, Conf::dim> x2_array(m_output_grid.extent_less(),
                                         MemType::host_only);
  multi_array<output_type, Conf::dim> x3_array(m_output_grid.extent_less(),
                                         MemType::host_only);

  // All data output points are cell centers
  for (auto idx : x1_array.indices()) {
    auto p = idx.get_pos() * m_downsample + m_grid.guards() + m_source_offset;
    auto x = m_grid.cart_coord(p);

    x1_array[idx] = x[0];
    if CONST_EXPR (Conf::dim > 1) x2_array[idx] = x[1];
    if CONST_EXPR (Conf::dim > 2) x3_array[idx] = x[2];
  }

  write_multi_array_helper("x1", x1_array, m_global_ext,
                           m_output_grid.offsets(), meshfile);
  if CONST_EXPR (Conf::dim > 1)
    write_multi_array_helper("x2", x2_array, m_global_ext,
                             m_output_grid.offsets(), meshfile);
  if CONST_EXPR (Conf::dim > 2)
    write_multi_array_helper("x3", x3_array, m_global_ext,
                             m_output_grid.offsets(), meshfile);

  meshfile.close();
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_xmf_head(std::ofstream& fs) {
  if (!is_root()) return;
  fs << "<?xml version=\"1.0\" ?>" << std::endl;
  fs << "<!DOCTYPE Xdmf SYSTEM \"Xdmf.dtd\" []>" << std::endl;
  fs << "<Xdmf>" << std::endl;
  fs << "<Domain>" << std::endl;
  fs << "<Grid Name=\"Aperture\" GridType=\"Collection\" "
        "CollectionType=\"Temporal\" >"
     << std::endl;
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_xmf_step_header(std::string& buffer,
                                                       double time) {
  if (!is_root()) return;

  if (Conf::dim == 3) {
    m_dim_str = fmt::format("{} {} {}", m_global_ext[2], m_global_ext[1],
                            m_global_ext[0]);
  } else if (Conf::dim == 2) {
    m_dim_str = fmt::format("{} {}", m_global_ext[1], m_global_ext[0]);
  } else if (Conf::dim == 1) {
    m_dim_str = fmt::format("{} 1", m_global_ext[0]);
  }

  buffer += "<Grid Name=\"quadmesh\" Type=\"Uniform\">\n";
  buffer += fmt::format("  <Time Type=\"Single\" Value=\"{}\"/>\n", time);
  if (Conf::dim == 3) {
    buffer += fmt::format(
        "  <Topology Type=\"3DSMesh\" NumberOfElements=\"{}\"/>\n", m_dim_str);
    buffer += "  <Geometry GeometryType=\"X_Y_Z\">\n";
  } else if (Conf::dim == 2) {
    buffer += fmt::format(
        "  <Topology Type=\"2DSMesh\" NumberOfElements=\"{}\"/>\n", m_dim_str);
    buffer += "  <Geometry GeometryType=\"X_Y\">\n";
  } else if (Conf::dim == 1) {
    buffer += fmt::format(
        "  <Topology Type=\"2DSMesh\" NumberOfElements=\"{}\"/>\n", m_dim_str);
    buffer += "  <Geometry GeometryType=\"X_Y\">\n";
  }
  buffer += fmt::format(
      "    <DataItem Dimensions=\"{}\" NumberType=\"Float\" "
      "Precision=\"4\" Format=\"HDF\">\n",
      m_dim_str);
  buffer += "      grid.h5:x1\n";
  buffer += "    </DataItem>\n";
  if (Conf::dim >= 2) {
    buffer += fmt::format(
        "    <DataItem Dimensions=\"{}\" NumberType=\"Float\" "
        "Precision=\"4\" Format=\"HDF\">\n",
        m_dim_str);
    buffer += "      grid.h5:x2\n";
    buffer += "    </DataItem>\n";
  }
  if (Conf::dim >= 3) {
    buffer += fmt::format(
        "    <DataItem Dimensions=\"{}\" NumberType=\"Float\" "
        "Precision=\"4\" Format=\"HDF\">\n",
        m_dim_str);
    buffer += "      grid.h5:x3\n";
    buffer += "    </DataItem>\n";
  }

  buffer += "  </Geometry>\n";
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_xmf_step_close(std::string& buffer) {
  if (!is_root()) return;
  buffer += "</Grid>\n";
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_xmf_tail(std::string& buffer) {
  if (!is_root()) return;
  buffer += "</Grid>\n";
  buffer += "</Domain>\n";
  buffer += "</Xdmf>\n";
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_grid_multiarray(
    const std::string& name, const typename Conf::multi_array_t& array,
    stagger_t stagger, H5File& file) {
  // if (m_downsample != 1) {
  // if (array.dev_allocated() && tmp_grid_data.dev_allocated()) {
  //   resample(exec_tags::device{}, array, tmp_grid_data, m_grid.guards() +
  //   m_source_offset, index_t<Conf::dim>{},
  //                stagger, m_output_stagger, m_downsample);
  //   tmp_grid_data.copy_to_host();
  // } else {
  //   resample(exec_tags::host{}, array, tmp_grid_data, m_grid.guards() +
  //   m_source_offset, index_t<Conf::dim>{},
  //            stagger, m_output_stagger, m_downsample);
  // }
  const index_t<Conf::dim> first = m_grid.guards() + m_source_offset;
  if (m_resample || m_downsample != 1) {
    resample(exec_tag{}, array, tmp_grid_data, first, index_t<Conf::dim>{},
             stagger, m_output_stagger, m_downsample);
  } else {
    copy(exec_tag{}, tmp_grid_data, array, index_t<Conf::dim>{}, first,
         tmp_grid_data.extent());
  }
  tmp_grid_data.copy_to_host();
  // } else {
  //   tmp_grid_data.copy_from(array);
  //   tmp_grid_data.copy_to_host();
  // }

  // Logger::print_debug("writing global_ext {}x{}", m_global_ext[0],
  // m_global_ext[1]);

  write_multi_array_helper(name, tmp_grid_data, m_global_ext,
                           m_output_grid.offsets(), file);
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_multi_array_helper(
    const std::string& name,
    const multi_array<output_type, Conf::dim, typename Conf::idx_t>& array,
    const extent_t<Conf::dim>& global_ext, const index_t<Conf::dim>& offsets,
    H5File& file) {
  if (is_multi_rank()) {
    file.write_parallel(array, global_ext, offsets, array.extent(),
                        index_t<Conf::dim>{}, name);
  } else {
    file.write(array, name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write_xmf_field_entry(
    std::string& buffer, int num, const std::string& name) {
  if (is_root()) {
    m_xmf_buffer += fmt::format(
        "  <Attribute Name=\"{}\" Center=\"Node\" "
        "AttributeType=\"Scalar\">\n",
        name);
    m_xmf_buffer += fmt::format(
        "    <DataItem Dimensions=\"{}\" NumberType=\"Float\" "
        "Precision=\"4\" Format=\"HDF\">\n",
        m_dim_str);
    m_xmf_buffer += fmt::format("      fld.{:05d}.h5:{}\n", num, name);
    m_xmf_buffer += "    </DataItem>\n";
    m_xmf_buffer += "  </Attribute>\n";
  }
}

namespace detail {
// Visit datasets in their original order. CPU HDF5 can use the particle
// column directly. Device columns need at most one occupied column in host
// memory, and no device scratch. Empty ranks still join collective HDF5 I/O.
template <bool Reading, typename ExecTag, typename PtcData, typename IO>
void visit_snapshot_columns(PtcData& data, size_t count, IO io) {
  visit_struct::for_each(static_cast<typename PtcData::base_type&>(data),
      [&](const char* entry, auto& column) {
        using T = std::remove_pointer_t<decltype(column.host_ptr())>;
        if (count == 0) {
          T dummy{};
          io(entry, &dummy);
        } else if constexpr (std::is_same_v<ExecTag, exec_tags::device>) {
          std::unique_ptr<T[]> host(new T[count]);
          if constexpr (!Reading) column.copy_prefix_to_host(host.get(), count);
          io(entry, host.get());
          if constexpr (Reading) column.copy_prefix_from_host(host.get(), count);
        } else {
          io(entry, column.host_ptr());
        }
      });
}
}  // namespace detail

template <typename Conf, template <class> class ExecPolicy>
template <typename PtcData>
void
data_exporter<Conf, ExecPolicy>::write_ptc_snapshot(PtcData& data,
                                                    const std::string& name,
                                                    H5File& datafile) {
  const size_t number = data.number();
  size_t total = number, offset = 0;
  if (is_multi_rank()) m_comm->get_total_num_offset(number, total, offset);
  detail::visit_snapshot_columns<false, exec_tag>(data, number,
      [&](const char* entry, auto* host) {
        if (is_multi_rank())
          datafile.write_parallel(host, number, total, offset, number, 0, name + "_" + entry);
        else
          datafile.write(host, number, name + "_" + entry);
      });
}

template <typename Conf, template <class> class ExecPolicy>
template <typename PtcData>
void
data_exporter<Conf, ExecPolicy>::read_ptc_snapshot(PtcData& data,
                                                   const std::string& name,
                                                   H5File& datafile,
                                                   size_t number, size_t offset) {
  // Agree before entering a collective read, even when only one pool is too small.
  int fits = number <= data.size();
  if (is_multi_rank())
    MPI_Allreduce(MPI_IN_PLACE, &fits, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!fits)
    throw std::length_error("Snapshot exceeds local pool capacity for " + name);
  detail::visit_snapshot_columns<true, exec_tag>(data, number,
      [&](const char* entry, auto* host) {
        datafile.read_subset(host, number, name + "_" + entry, offset, number, 0);
      });
  data.set_num(number);
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write(particle_data_t& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  if (snapshot) {
    write_ptc_snapshot(data, name, datafile);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write(photon_data_t& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  if (snapshot) {
    write_ptc_snapshot(data, name, datafile);
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <int N>
void
data_exporter<Conf, ExecPolicy>::write(field_t<N, Conf>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // Loop over all components, downsample them, then write them to the file
  for (int i = 0; i < N; i++) {
    std::string namestr;
    if (N == 1) {
      namestr = name;
    } else {
      namestr = name + std::to_string(i + 1);
    }

    auto write_fullres_output = [&] () {
      extent_t<Conf::dim> ext_total, ext;
      index_t<Conf::dim> pos_src, pos_dst;
      compute_snapshot_ext_offset(ext_total, ext, pos_src, pos_dst);
      // Logger::print_info_all(
      //     "ext_total[0] is {}, ext[0] is {}, pos_src[0] is {}, pos_dst[0] is "
      //     "{}",
      //     ext_total[0], ext[0], pos_src[0], pos_dst[0]);

      data[i].copy_to_host();
      if (is_multi_rank()) {
        datafile.write_parallel(data[i], ext_total, pos_dst, ext, pos_src,
                                namestr);
      } else {
        datafile.write(data[i], namestr);
      }
    };

    if (!snapshot) {
      write_grid_multiarray(namestr, data[i], data.stagger(i), datafile);
      write_xmf_field_entry(m_xmf_buffer, m_fld_num, namestr);

      if (data.fullres_output(i)) {
        namestr += "_fullres";
        write_fullres_output();
      }
    } else {
      write_fullres_output();
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write(rng_states_t<exec_tag>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // No point writing rng states for regular data output
  if (!snapshot) {
    return;
  }
  int n_ranks = 1;
  int rank = 0;
  if (is_multi_rank()) {
    n_ranks = m_comm->size();
    rank = m_comm->rank();
  }
  // The number 4 is due to our rand_state having 4 uint64_t numbers as state
  // variables
  size_t len_total = data.size() * 4 * n_ranks;
  size_t len = data.size() * 4;
  size_t pos_src = 0;
  size_t pos_dst = data.size() * 4 * rank;

  data.copy_to_host();
  // Writing everything as a 1D plain array
  if (is_multi_rank()) {
    datafile.write_parallel(
        reinterpret_cast<uint64_t*>(data.states().host_ptr()), data.size() * 4,
        len_total, pos_dst, len, pos_src, name);
  } else {
    datafile.write(reinterpret_cast<uint64_t*>(data.states().host_ptr()),
                   data.size() * 4, name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::write(momentum_space<Conf>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // No point including this in the snapshot
  if (snapshot) {
    return;
  }

  data.copy_to_host();

  // First figure out the extent and offset of each node
  extent_t<Conf::dim + 1> ext_total(
      data.m_num_bins[0], m_global_ext * m_downsample / data.m_downsample);
  extent_t<Conf::dim + 1> ext(data.m_num_bins[0], data.m_grid_ext);
  // ext.get_strides();
  // ext_total.get_strides();
  index_t<Conf::dim + 1> idx_src(0);
  index_t<Conf::dim + 1> idx_dst(0);
  if (is_multi_rank()) {
    for (int i = 0; i < Conf::dim + 1; i++) {
      if (i > 0)
        idx_dst[i] = m_grid.offset[i - 1] / data.m_downsample;
      else
        idx_dst[i] = 0;
    }
    // Logger::print_info_all("idx_dst is {}, {}, {}, {}; ext_total is {}, {},
    // {}, {}",
    //                    idx_dst[0], idx_dst[1], idx_dst[2], idx_dst[3],
    //                    ext_total[0], ext_total[1], ext_total[2],
    //                    ext_total[3]);

    datafile.write_parallel(data.e_p1, ext_total, idx_dst, ext, idx_src,
                            name + "_p1_e");
    datafile.write_parallel(data.p_p1, ext_total, idx_dst, ext, idx_src,
                            name + "_p1_p");
    ext[0] = ext_total[0] = data.m_num_bins[1];
    ext.get_strides();
    ext_total.get_strides();
    datafile.write_parallel(data.e_p2, ext_total, idx_dst, ext, idx_src,
                            name + "_p2_e");
    datafile.write_parallel(data.p_p2, ext_total, idx_dst, ext, idx_src,
                            name + "_p2_p");
    ext[0] = ext_total[0] = data.m_num_bins[2];
    ext.get_strides();
    ext_total.get_strides();
    datafile.write_parallel(data.e_p3, ext_total, idx_dst, ext, idx_src,
                            name + "_p3_e");
    datafile.write_parallel(data.p_p3, ext_total, idx_dst, ext, idx_src,
                            name + "_p3_p");
    ext[0] = ext_total[0] = data.m_num_bins[3];
    ext.get_strides();
    ext_total.get_strides();
    datafile.write_parallel(data.e_E, ext_total, idx_dst, ext, idx_src,
                            name + "_E_e");
    datafile.write_parallel(data.p_E, ext_total, idx_dst, ext, idx_src,
                            name + "_E_p");
  } else {
    datafile.write(data.e_p1, name + "_p1_e");
    datafile.write(data.p_p1, name + "_p1_p");
    ext[0] = ext_total[0] = data.m_num_bins[1];
    datafile.write(data.e_p2, name + "_p2_e");
    datafile.write(data.p_p2, name + "_p2_p");
    ext[0] = ext_total[0] = data.m_num_bins[2];
    datafile.write(data.e_p3, name + "_p3_e");
    datafile.write(data.p_p3, name + "_p3_p");
    ext[0] = ext_total[0] = data.m_num_bins[3];
    datafile.write(data.e_E, name + "_E_e");
    datafile.write(data.p_E, name + "_E_p");
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <int N>
void
data_exporter<Conf, ExecPolicy>::write(phase_space<Conf, N>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // Should not include this in the snapshot either
  if (snapshot) {
    return;
  }

  data.copy_to_host();

  // First figure out the extent and offset of each node
  // extent_t<Conf::dim + N> ext_total(
  //     data.m_num_bins[0], m_global_ext * m_downsample / data.m_downsample);
  // extent_t<Conf::dim + N> ext(data.m_num_bins[0], data.m_grid_ext);
  extent_t<Conf::dim + N> ext_total;
  extent_t<Conf::dim + N> ext;
  for (int i = 0; i < Conf::dim + N; i++) {
    if (i < N) {
      ext_total[i] = data.m_num_bins[i];
      ext[i] = data.m_num_bins[i];
    } else {
      ext_total[i] = m_global_ext[i - N] * m_downsample / data.m_downsample;
      ext[i] = data.m_grid_ext[i - N];
    }
  }
  ext.get_strides();
  ext_total.get_strides();

  index_t<Conf::dim + N> idx_src(0);
  index_t<Conf::dim + N> idx_dst(0);
  if (is_multi_rank()) {
    for (int i = 0; i < Conf::dim + N; i++) {
      if (i < N) {
        idx_dst[i] = 0;
      } else {
        idx_dst[i] = m_grid.offset[i - N] / data.m_downsample;
      }
    }
    // Logger::print_info_all("idx_dst is {}, {}, {}, {}; ext_total is {}, {},
    // {}, {}",
    //                    idx_dst[0], idx_dst[1], idx_dst[2], idx_dst[3],
    //                    ext_total[0], ext_total[1], ext_total[2],
    //                    ext_total[3]);

    datafile.write_parallel(data.data, ext_total, idx_dst, ext, idx_src, name);
  } else {
    datafile.write(data.data, name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <int N>
void
data_exporter<Conf, ExecPolicy>::write(phase_space_vlasov<Conf, N>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // Should not include this in the snapshot either
  if (snapshot) {
    return;
  }

  data.copy_to_host();

  // First figure out the extent and offset of each node
  extent_t<Conf::dim + N> ext_total;
  extent_t<Conf::dim + N> ext;
  for (int i = 0; i < Conf::dim + N; i++) {
    if (i < N) {
      ext_total[i] = data.m_num_bins[i];
      ext[i] = data.m_num_bins[i];
    } else {
      ext_total[i] = m_grid.radial_cuts().empty()
                         ? m_global_ext[i - N]
                         : m_global_ext[i - N] * m_downsample;
      ext[i] = data.m_grid_ext[i - N] - 2 * m_grid.guard[i - N];
    }
  }
  ext.get_strides();
  ext_total.get_strides();

  index_t<Conf::dim + N> idx_src{};
  for (int i = 0; i < Conf::dim; i++) {
    idx_src[i + N] = m_grid.guard[i];
  }
  index_t<Conf::dim + N> idx_dst{};
  if (is_multi_rank()) {
    for (int i = 0; i < Conf::dim + N; i++) {
      if (i < N) {
        idx_dst[i] = 0;
      } else {
        idx_dst[i] = m_grid.offset[i - N];
      }
    }
    // Logger::print_info_all("idx_dst is {}, {}; ext_total is {}, {}", idx_dst[0],
    //                        idx_dst[1], idx_dst[2], idx_dst[3], ext_total[0],
    //                        ext_total[1], ext_total[2], ext_total[3]);

    datafile.write_parallel(data.data, ext_total, idx_dst, ext, idx_src, name);
  } else {
    datafile.write(data.data, name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <typename T>
void
data_exporter<Conf, ExecPolicy>::write(scalar_data<T>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // The same behavior for snapshot or not
  if (is_multi_rank() && data.do_gather()) {
    m_comm->gather_to_root(data.data());
  } else {
    data.copy_to_host();
  }
  if (is_root()) {
    datafile.write(data.data(), name);
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <typename T, int Rank>
void
data_exporter<Conf, ExecPolicy>::write(multi_array_data<T, Rank>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // This makes most sense when not doing snapshot
  if (!snapshot) {
    if (is_multi_rank()) {
      if (data.gather_to_root) {
        // gather_to_root automatically takes care of copying to host
        m_comm->gather_to_root(static_cast<buffer<T>&>(data));
      }
    } else {
      data.copy_to_host();
    }
    // if (is_root()) {
    //   extent_t<Rank> domain_ext = data.extent();
    //   Logger::print_info("{}", data[2]);
    //   for (auto idx : range(default_idx_t(0, domain_ext),
    //                         default_idx_t(domain_ext.size(), domain_ext))) {
    //     index_t<Rank> pos = get_pos(idx, domain_ext);
    //     Logger::print_info("Coord ({}, {}, {}) has number {}",
    //                        pos[0], pos[1], pos[2], data[idx]);
    //   }
    // }

    // gather_to_root only touches host memory, so we can directly use it to
    // write output
    datafile.write(static_cast<multi_array<T, Rank>&>(data), name);
  } else {
    int ranks = 1;
    if (is_multi_rank()) {
      ranks = m_comm->size();
    }
    extent_t<Rank + 1> ext_total, ext;
    index_t<Rank + 1> pos_src, pos_dst;
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <typename BufferType>
void
data_exporter<Conf, ExecPolicy>::write(tracked_ptc<BufferType>& data,
                                       const std::string& name,
                                       H5File& datafile, bool snapshot) {
  // No need to specifically write tracked_ptc into snapshot
  if (!snapshot) {
    // timer::stamp();
    size_t number = data.number();
    size_t total = number;
    size_t offset = 0;
    bool multi_rank = is_multi_rank();
    if (multi_rank) {
      m_comm->get_total_num_offset(number, total, offset);
      if (total == 0) return;
      datafile.write_parallel(data.x1.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_x1");
      datafile.write_parallel(data.x2.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_x2");
      datafile.write_parallel(data.x3.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_x3");
      datafile.write_parallel(data.p1.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_p1");
      datafile.write_parallel(data.p2.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_p2");
      datafile.write_parallel(data.p3.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_p3");
      datafile.write_parallel(data.E.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_E");
      datafile.write_parallel(data.flag.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_flag");
      datafile.write_parallel(data.weight.host_ptr(), data.size(), total,
                              offset, number, 0, name + "_weight");
      datafile.write_parallel(data.id.host_ptr(), data.size(), total, offset,
                              number, 0, name + "_id");
#ifdef PARA_PERP
      if (std::is_same_v<BufferType, ptc_buffer>) {
        datafile.write_parallel(data.work_para.host_ptr(), data.size(), total,
                                offset, number, 0, name + "_work_para");
        datafile.write_parallel(data.work_perp.host_ptr(), data.size(), total,
                                offset, number, 0, name + "_work_perp");
        datafile.write_parallel(data.work_curv.host_ptr(), data.size(), total,
                                offset, number, 0, name + "_work_curv");
      }
#endif
    } else {
      if (total == 0) return;
      datafile.write(data.x1.host_ptr(), number, name + "_x1");
      datafile.write(data.x2.host_ptr(), number, name + "_x2");
      datafile.write(data.x3.host_ptr(), number, name + "_x3");
      datafile.write(data.p1.host_ptr(), number, name + "_p1");
      datafile.write(data.p2.host_ptr(), number, name + "_p2");
      datafile.write(data.p3.host_ptr(), number, name + "_p3");
      datafile.write(data.E.host_ptr(), number, name + "_E");
      datafile.write(data.flag.host_ptr(), number, name + "_flag");
      datafile.write(data.weight.host_ptr(), number, name + "_weight");
      datafile.write(data.id.host_ptr(), number, name + "_id");
#ifdef PARA_PERP
      if (std::is_same_v<BufferType, ptc_buffer>) {
        datafile.write(data.work_para.host_ptr(), number, name + "_work_para");
        datafile.write(data.work_perp.host_ptr(), number, name + "_work_perp");
        datafile.write(data.work_curv.host_ptr(), number, name + "_work_curv");
      }
#endif
    }
    // timer::show_duration_since_stamp("write_tracked_ptc", "ms");
  }
}

template <typename Conf, template <class> class ExecPolicy>
template <int N>
void
data_exporter<Conf, ExecPolicy>::read(field_t<N, Conf>& data,
                                      const std::string& name, H5File& datafile,
                                      bool snapshot) {
  // Loop over all components, reading them from file
  for (int i = 0; i < N; i++) {
    std::string namestr;
    if (N == 1) {
      namestr = name;
    } else {
      namestr = name + std::to_string(i + 1);
    }

    if (snapshot) {
      extent_t<Conf::dim> ext_total, ext;
      index_t<Conf::dim> pos_src, pos_dst;
      compute_snapshot_ext_offset(ext_total, ext, pos_dst, pos_src);

      if (is_multi_rank()) {
        datafile.read_subset(data[i], namestr, pos_src, ext, pos_dst);
      } else {
        auto array =
            datafile.read_multi_array<typename Conf::value_t, Conf::dim>(
                namestr);
        data[i].host_copy_from(array);
      }
      data[i].copy_to_device();
    }
  }
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::read(rng_states_t<exec_tag>& data,
                                      const std::string& name, H5File& datafile,
                                      bool snapshot) {
  // No point reading rng states for regular data output
  if (!snapshot) {
    return;
  }
  int n_ranks = 1;
  int rank = 0;
  if (is_multi_rank()) {
    n_ranks = m_comm->size();
    rank = m_comm->rank();
  }
  // The number 4 is due to our rand_state having 4 uint64_t numbers as state
  // variables
  size_t len_total = data.size() * 4 * n_ranks;
  size_t len = data.size() * 4;
  size_t pos_src = data.size() * 4 * rank;
  size_t pos_dst = 0;

  if (is_multi_rank()) {
    datafile.read_subset(reinterpret_cast<uint64_t*>(data.states().host_ptr()),
                         data.size() * 4, name, pos_src, len, pos_dst);
  } else {
    datafile.read_array(reinterpret_cast<uint64_t*>(data.states().host_ptr()),
                        data.size() * 4, name);
  }
  // The states were read into host memory; push them to the device, where
  // the generators actually run.
  data.copy_to_device();
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::compute_snapshot_ext_offset(
    extent_t<Conf::dim>& ext_total, extent_t<Conf::dim>& ext,
    index_t<Conf::dim>& pos_array, index_t<Conf::dim>& pos_file) {
  // Figure out the total ext and individual ext, and individual offsets for
  // snaphsot output
  ext_total = m_global_ext * m_downsample;
  ext = m_grid.extent_less();
  pos_file = m_grid.offsets();
  pos_array = m_source_offset;
  if (!m_slab_cuts.empty()) {
    ext[0] = m_output_grid.N[0] * m_downsample;
    pos_file[0] = m_output_grid.offset[0] * m_downsample;
  }
  for (int n = 0; n < Conf::dim; n++) {
    if (pos_file[n] > 0) {
      pos_array[n] += m_grid.guard[n];
      pos_file[n] += m_grid.guard[n];
    }
    if (m_comm != nullptr &&
        // m_comm->domain_info().neighbor_left[n] == MPI_PROC_NULL) {
        m_comm->domain_info().mpi_coord[n] == 0) {
      ext[n] += m_grid.guard[n];
    }
    if (m_comm != nullptr &&
        // m_comm->domain_info().neighbor_right[n] == MPI_PROC_NULL) {
        m_comm->domain_info().mpi_coord[n] == m_comm->domain_info().mpi_dims[n] - 1) {
      ext[n] += m_grid.guard[n];
    }
    ext_total[n] += 2 * m_grid.guard[n];
  }
  // Logger::print_info_all("ext_total: {}x{}x{}", ext_total[0], ext_total[1],
  // ext_total[2]); Logger::print_info_all("ext: {}x{}x{}", ext[0], ext[1],
  // ext[2]); Logger::print_info_all("pos_file: {}x{}x{}", pos_file[0],
  // pos_file[1], pos_file[2]); Logger::print_info_all("pos_array: {}x{}x{}",
  // pos_array[0], pos_array[1], pos_array[2]);
  ext.get_strides();
  ext_total.get_strides();
}

template <typename Conf, template <class> class ExecPolicy>
void
data_exporter<Conf, ExecPolicy>::compute_ext_offset(
    const extent_t<Conf::dim>& ext_total, const extent_t<Conf::dim>& ext,
    int downsample, index_t<Conf::dim>& offsets) const {}

// INSTANTIATE_WITH_CONFIG(data_exporter);

}  // namespace Aperture
