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

#include "environment.h"
#include "cxxopts.hpp"
#include "utils/logger.h"
#include "utils/timer.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <mpi.h>

namespace Aperture {

volatile std::sig_atomic_t sim_environment_impl::s_stop_requested = 0;

extern "C" {
static void aperture_sigusr1_handler(int) {
  // Async-signal-safe: only set the flag.
  sim_environment_impl::s_stop_requested = 1;
}
}

sim_environment_impl::sim_environment_impl(bool use_mpi)
    : sim_environment_impl(nullptr, nullptr, use_mpi) {}

sim_environment_impl::sim_environment_impl(int* argc, char*** argv,
                                           bool use_mpi) {
  m_use_mpi = use_mpi;

  if (m_use_mpi) {
    int is_initialized = 0;
    MPI_Initialized(&is_initialized);

    if (!is_initialized) {
      if (argc == nullptr && argv == nullptr) {
        MPI_Init(NULL, NULL);
      } else {
        MPI_Init(argc, argv);
      }
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);
  }
  // Default log level is debug
  Logger::init(m_rank, LogLevel::info);

  reset(argc, argv);
}

sim_environment_impl::~sim_environment_impl() {
  // MPI_Barrier(MPI_COMM_WORLD);
  // end();
  int is_finalized = 0;
  MPI_Finalized(&is_finalized);

  if (!is_finalized) MPI_Finalize();
}

void
sim_environment_impl::reset(int* argc, char*** argv) {
  // Reset the systems and data
  m_system_map.clear();
  m_system_order.clear();
  m_data_map.clear();
  m_data_order.clear();
  m_params.clear();

  // Parse options
  m_options = std::unique_ptr<cxxopts::Options>(
      new cxxopts::Options("aperture", "Aperture PIC code"));
  m_options->add_options()("h,help", "Prints this help message.")(
      "c,config", "Configuration file for the simulation.",
      cxxopts::value<std::string>()->default_value("config.toml"))(
      "d,dry-run",
      "Only initialize, do not actualy run the simulation. Useful for looking "
      "at initialization stage problems.")(
      "r,restart", "Restart from the given snapshot file.",
      cxxopts::value<std::string>()->default_value(""));

  // Parse options and store the results
  if (argc != nullptr && argv != nullptr) {
    parse_options(*argc, *argv);
  } else {
    m_commandline_args = nullptr;
  }
  std::string conf_filename =
      m_params.get_as<std::string>("config_file", "config.toml");
  Logger::print_info("config file is {}", conf_filename);
  m_params.parse(conf_filename);
}

void
sim_environment_impl::parse_options(int argc, char** argv) {
  // Read command line arguments
  try {
    m_commandline_args.reset(
        new cxxopts::ParseResult(m_options->parse(argc, argv)));
    auto& result = *m_commandline_args;

    if (result["help"].as<bool>()) {
      std::cout << m_options->help() << std::endl;
      exit(0);
    }
    if (result["dry-run"].as<bool>()) {
      is_dry_run = true;
    }
    auto conf_file = result["config"].as<std::string>();
    m_params.add("config_file", conf_file);

    m_restart_file = result["restart"].as<std::string>();
    if (m_restart_file != "") {
      m_is_restart = true;
    }
  } catch (std::exception& e) {
    Logger::print_err("Error: {}", e.what());
    std::cout << m_options->help() << std::endl;
    exit(1);
  }
}

void
sim_environment_impl::install_signal_handlers() {
  std::signal(SIGUSR1, aperture_sigusr1_handler);
  Logger::print_info(
      "Installed SIGUSR1 handler for graceful checkpoint-and-exit");
}

void
sim_environment_impl::init() {
  install_signal_handlers();

  // Set log level independent of domain comm
  int log_level = (int)LogLevel::info;
  m_params.get_value("log_level", log_level);
  Logger::set_log_level((LogLevel)log_level);

  step = 0;
  time = 0.0;
  max_steps = m_params.get_as<int64_t>("max_steps", 1l);
  dt = m_params.get_as<double>("dt", 0.01);
  perf_interval = m_params.get_as<int64_t>("perf_interval", 10);

  // Initialize systems following declaration order
  for (auto& name : m_system_order) {
    auto& s = m_system_map[name];
    Logger::print_info("Initializing system '{}'", name);
    s->init();
    m_system_time.insert({name, 0.0f});
  }

  // Initialize all data
  for (auto name : m_data_order) {
    auto& c = m_data_map[name];
    Logger::print_info("Initializing data '{}'", name);
    c->init();
  }

#ifdef GPU_ENABLED
  size_t free_mem, total_mem;
  GpuSafeCall(gpuMemGetInfo( &free_mem, &total_mem ));
  Logger::print_info("GPU memory: free={:.3f}GiB/{:.3f}GiB", free_mem/1.0e9, total_mem/1.0e9);
#endif
  // m_system_time.assign(m_data_order.size(), 0.0f);
}

void
sim_environment_impl::update() {
  m_output_this_step = false;
  if (step % perf_interval == 0 && step > 0) {
    Logger::print_info("=== Time step {}, Time is {:.5f} ===", step, time);
  }
  // Call the update() method of each system in order
  timer::stamp("step");
  for (auto& name : m_system_order) {
    if (m_system_map[name]->is_paused()) continue;

    timer::stamp(name);

    m_system_map[name]->update(dt, step);

    float time_spent = timer::get_duration_since_stamp("us", name);
    m_system_time[name] += time_spent;

    // Display the time elapsed during the system update on given interval
    if (step % perf_interval == 0 &&
        m_system_time[name] / perf_interval > 10.0f) {
      Logger::print_info(">>> Time for {} is {:.2f}ms", name,
                         m_system_time[name] / perf_interval / 1000.0);
      m_system_time[name] = 0.0f;
    }
  }
  step_time += timer::get_duration_since_stamp("ms", "step");
  if (step % perf_interval == 0 && step > 0) {
    Logger::print_info(">>>>>>>>>>> Time for a step is {:.2f}ms",
                       step_time / perf_interval);
    step_time = 0.0f;
  }
  time += dt;
  step += 1;
}

void
sim_environment_impl::run() {
  if (is_dry_run) {
    Logger::print_info("This is a dry-run, exiting...");
    return;
  }

  Logger::print_debug("Max steps is: {}", max_steps);
  int ranks = 1;
  if (m_use_mpi) MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  while (step <= max_steps) {
    update();

    // update() advanced step to the resume point. Every rank makes the same
    // polling decision, even when only one rank received the signal.
    if (ranks > 1 && step % 100 != 0 && !m_output_this_step && step <= max_steps)
      continue;
    int local_stop = (s_stop_requested != 0) ? 1 : 0;
    int global_stop = local_stop;
    if (ranks > 1) {
      MPI_Allreduce(&local_stop, &global_stop, 1, MPI_INT, MPI_LOR,
                    MPI_COMM_WORLD);
    }
    if (global_stop) {
      Logger::print_info(
          "Graceful stop requested at step {}, time {} -- writing checkpoint.",
          step, time);
      // A checkpoint we failed to write must not look like a clean stop. If
      // this process exited 0 here, an --dependency=afterok chain would launch
      // the next job, which would restart from a stale snapshot and silently
      // redo the work this job just did.
      bool checkpoint_ok = false;
      if (m_force_snapshot) {
        checkpoint_ok = m_force_snapshot(step, time);
      } else {
        Logger::print_err(
            "No force_snapshot callback registered -- exiting without "
            "checkpoint!");
      }
      if (!checkpoint_ok) {
        Logger::print_err(
            "Graceful-stop checkpoint FAILED at step {} -- aborting with a "
            "non-zero status so any job chain halts instead of restarting "
            "from a stale snapshot.",
            step);
        if (m_use_mpi) {
          MPI_Abort(MPI_COMM_WORLD, 1);
        }
        std::exit(1);
      }
      break;
    }
  }
}

void
sim_environment_impl::end() {
  // if (m_use_mpi) {
  //   int is_finalized = 0;
  //   MPI_Finalized(&is_finalized);

  //   if (!is_finalized) MPI_Finalize();
  // }
}

}  // namespace Aperture
