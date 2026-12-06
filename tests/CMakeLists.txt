
# add_executable(tests "test.cpp")
set(test_src
  "test_util_functions.cpp"
  "test_vec.cpp"
  "test_stagger.cpp"
  "test_index.cpp"
  "test_nonown_ptr.cpp"
  "test_range.cpp"
  "test_util_functions_extra.cpp"
  "test_rng_correctness.cpp"
  "test_buffer.cpp"
  "test_particles.cpp"
  "test_multi_array.cpp"
  "test_params.cpp"
  "test_fields.cpp"
  "test_interp.cpp"
  # "test_ptc_updater.cpp"
  "test_exporter.cpp"
  "test_config.cpp"
  "test_gaussian_quadrature.cpp"
  "test_singleton.cpp"
  "test_mem_layout.cpp"
  "test_lorentz.cpp"
  "test_rng.cpp"
  "test_gr_ks_sph.cpp"
  )
add_executable(tests ${test_src})
# target_link_libraries(tests Aperture Aperture_dev Catch2::Catch2WithMain)
target_link_libraries(tests PUBLIC
  Aperture
  $<TARGET_NAME_IF_EXISTS:Aperture_dev>
  Catch2::Catch2WithMain)

# add_executable(tests_dev "test.cpp")
if (use_cuda OR use_hip)
if (use_cuda AND CMAKE_CUDA_COMPILER)
  # target_sources(tests PUBLIC
  set(test_dev_src
    "test_multi_array.cu"
    "test_vec.cu"
    "test_params.cu"
    "test_grid.cu"
    "test_math.cu"
    "test_cusparse.cu"
    "test_rng.cu"
    "test_ks_field_cache.cpp"
    # "compare_new_pusher_sph.cpp"
    )
  set_source_files_properties(${test_dev_src} PROPERTIES LANGUAGE CUDA)
elseif(use_hip)
  set(test_dev_src
    "test_multi_array.cu"
    "test_vec.cu"
    "test_params.cu"
    "test_grid.cu"
    "test_math.cu"
    "test_rng.cu"
    "test_ks_field_cache.cpp"
    # "compare_new_pusher_sph.cpp"
    )
  set_source_files_properties(${test_dev_src} PROPERTIES
    LANGUAGE HIP
    # COMPILE_FLAGS "-save-temps"
    )
  # target_sources(tests_dev PUBLIC
endif()
  add_executable(tests_dev
    ${test_dev_src})
  # target_link_libraries(tests_dev Aperture_dev Catch2::Catch2WithMain)
  target_link_libraries(tests_dev PUBLIC
    Aperture
    $<TARGET_NAME_IF_EXISTS:Aperture_dev>
    Catch2::Catch2WithMain)
endif()

if (use_hip AND on_frontier)
  add_aperture_executable(test_frontier_mpi "test_frontier_mpi.hip.cpp")
endif()

if (use_cuda AND CMAKE_CUDA_COMPILER)
  # add_executable(test_summit_mpi "test_summit_mpi.cu")
  # target_link_libraries(test_summit_mpi Aperture_dev)

  # add_executable(test_mpi3d "test_mpi3d.cpp")
  # target_link_libraries(test_mpi3d Aperture)

  # add_executable(perf_ptc_update "perf_ptc_update.cpp")
  # target_link_libraries(perf_ptc_update Aperture)

  # add_executable(perf_pusher "perf_pusher.cpp")
  # target_link_libraries(perf_pusher Aperture_dev)
  # add_executable(perf_pusher3d "perf_pusher3d.cpp")
  # target_link_libraries(perf_pusher3d Aperture_dev)
  # add_executable(perf_deposit "perf_deposit.cpp")
  # target_link_libraries(perf_deposit Aperture_dev)
  # add_executable(perf_deposit3d "perf_deposit3d.cpp")
  # target_link_libraries(perf_deposit3d Aperture_dev)
  # add_executable(perf_gr_update "perf_gr_update.cpp")
  # target_link_libraries(perf_gr_update Aperture_dev)

  # add_executable(mock_loop "mock_loop.cu")
  # target_link_libraries(mock_loop Aperture_dev)

  # add_executable(test_IC_cooling "test_IC_cooling.cu")
  # target_link_libraries(test_IC_cooling Aperture_dev)

  # add_executable(test_cyclotron_cooling "test_cyclotron_cooling.cu")
  # target_link_libraries(test_cyclotron_cooling Aperture_dev)

  # add_executable(test_gca_pusher "test_gca_pusher.cu")
  # target_link_libraries(test_gca_pusher Aperture Aperture_dev)

else()
  # add_executable(perf_ptc_update_cpu "perf_ptc_update_cpu.cpp")
  # target_link_libraries(perf_ptc_update_cpu Aperture_dev)

  # add_executable(perf_ptc_update_mpi "perf_ptc_update_mpi.cpp")
  # target_link_libraries(perf_ptc_update_mpi Aperture_dev)

endif()

# if (use_cuda OR use_hip)

# if (use_cuda AND CMAKE_CUDA_COMPILER)
#   set_source_files_properties("test_exporter_snapshot.hip.cpp" PROPERTIES LANGUAGE CUDA)
# elseif(use_hip)
#   set_source_files_properties("test_exporter_snapshot.hip.cpp" PROPERTIES LANGUAGE HIP)
# endif()

# add_executable(test_exporter_snapshot "test_exporter_snapshot.hip.cpp")
# # target_link_libraries(test_exporter_snapshot Aperture_dev Catch2::Catch2)
# target_link_libraries(test_exporter_snapshot
#   PUBLIC
#   Aperture
#   $<TARGET_NAME_IF_EXISTS:Aperture_dev>
#   Catch2::Catch2)

# endif()

add_aperture_executable(test_exporter_snapshot "test_exporter_snapshot.cpp")
target_link_libraries(test_exporter_snapshot Catch2::Catch2)


add_executable(test_exporter_mpi "test_exporter_mpi.cpp")
# target_link_libraries(test_exporter_mpi Aperture Aperture_dev)
target_link_libraries(test_exporter_mpi
  PUBLIC
  Aperture
  $<TARGET_NAME_IF_EXISTS:Aperture_dev>
  )

if(use_cuda OR use_hip)
  add_executable(test_mpi2d "test_mpi2d_gpu.cpp")
else()
  add_executable(test_mpi2d "test_mpi2d.cpp")
endif()
# target_link_libraries(test_mpi2d Aperture Aperture_dev)
target_link_libraries(test_mpi2d
  PUBLIC
  Aperture
  $<TARGET_NAME_IF_EXISTS:Aperture_dev>
  )

add_aperture_executable(test_sync_ic "test_sync_ic.hip.cpp")
add_aperture_executable(test_sync_sph "test_spherical_synchrotron.hip.cpp")
# add_aperture_executable(test_cam_network "test_cam_network.cpp")
add_aperture_executable(test_sync_polarization "test_sync_polarization.cpp")
# target_link_libraries(test_mpi2d Aperture Aperture_dev)

# add_executable(gr_pusher "test_gr_pusher.cpp")
# target_link_libraries(gr_pusher Aperture_dev)

# add_executable(test_sync_cooling "test_sync_cooling.cpp")
# target_link_libraries(test_sync_cooling Aperture_dev)

# add_executable(test_sync_emission "test_sync_emission.cpp")
# target_link_libraries(test_sync_emission Aperture_dev)

# # add_executable(test_omp "test_omp.cpp")

add_aperture_executable(test_inverse_compton "test_inverse_compton.cpp")
# target_link_libraries(test_inverse_compton Aperture)

if (use_cuda OR use_hip)
add_aperture_executable(test_ic_gpu "test_inverse_compton.hip.cpp")
endif()

set(_aperture_default_mpi_preflags "")
if(MPIEXEC_EXECUTABLE)
  execute_process(COMMAND "${MPIEXEC_EXECUTABLE}" --version
                  OUTPUT_VARIABLE _mpiexec_version ERROR_QUIET)
  if(_mpiexec_version MATCHES "Open MPI|OpenRTE")
    set(_aperture_default_mpi_preflags "--oversubscribe")
  endif()
endif()
set(APERTURE_TEST_MPIEXEC_PREFLAGS "${_aperture_default_mpi_preflags}"
    CACHE STRING "Extra launcher flags for the multirank ctest entries")
separate_arguments(_aperture_mpi_preflags UNIX_COMMAND
                   "${APERTURE_TEST_MPIEXEC_PREFLAGS} ${MPIEXEC_PREFLAGS}")

set(ctest_work_dir "${CMAKE_CURRENT_BINARY_DIR}/ctest")

# `make check` = build the binaries the unit tests need, then run them via
# ctest.  aperture_add_test adds each unit test's TARGET as a dependency, so
# registering a unit test is all it takes to put it in `make check`.
add_custom_target(check
  COMMAND "${CMAKE_CTEST_COMMAND}" -L "^unit$" --output-on-failure
          --no-tests=error
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  USES_TERMINAL VERBATIM)

# aperture_add_test(<name> TARGET <target> LABEL <label> TIMEOUT <s>
#                   [COMMAND <cmd>...])
# Runs in its own scratch directory (with a Data/ subdirectory).  COMMAND
# defaults to the target's binary.
function(aperture_add_test name)
  cmake_parse_arguments(T "" "TARGET;LABEL;TIMEOUT" "COMMAND" ${ARGN})
  if(NOT T_COMMAND)
    set(T_COMMAND $<TARGET_FILE:${T_TARGET}>)
  endif()
  file(MAKE_DIRECTORY "${ctest_work_dir}/${name}/Data")
  add_test(NAME ${name} COMMAND ${T_COMMAND}
           WORKING_DIRECTORY "${ctest_work_dir}/${name}")
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABEL}"
                       TIMEOUT "${T_TIMEOUT}")
  if(T_LABEL STREQUAL "unit")
    add_dependencies(check ${T_TARGET})
  endif()
endfunction()

function(aperture_add_mpi_test name nranks target)
  aperture_add_test(${name} TARGET ${target} LABEL mpi TIMEOUT 300
    COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${nranks}
            ${_aperture_mpi_preflags} $<TARGET_FILE:${target}>
            ${MPIEXEC_POSTFLAGS} ${ARGN})
endfunction()

if(MPIEXEC_EXECUTABLE)
  if(use_hip)
    set_source_files_properties(test_guard_batch_mpi.cpp PROPERTIES LANGUAGE HIP)
  elseif(use_cuda)
    set_source_files_properties(test_guard_batch_mpi.cpp PROPERTIES LANGUAGE CUDA)
  endif()
  add_executable(test_guard_batch_mpi test_guard_batch_mpi.cpp)
  target_link_libraries(test_guard_batch_mpi PRIVATE Aperture $<TARGET_NAME_IF_EXISTS:Aperture_dev> Catch2::Catch2WithMain)
  foreach(n 4 8)
    foreach(topology open periodic xyz)
      aperture_add_mpi_test(guard_batch_${topology}_mpi${n} ${n} test_guard_batch_mpi "[guard_${topology}]")
    endforeach()
  endforeach()
endif()

if(TARGET gr_2d_kerr_schild)
  add_aperture_executable(gr2d_radial_restart_bench gr2d_radial_restart_bench.cpp)
  target_link_libraries(gr2d_radial_restart_bench gr_2d_kerr_schild)
  if(MPIEXEC_EXECUTABLE)
    add_aperture_executable(test_radial_restart test_radial_restart.cpp)
    target_link_libraries(test_radial_restart Aperture $<TARGET_NAME_IF_EXISTS:Aperture_dev>)
    aperture_add_test(radial_restart_mpi8 TARGET test_radial_restart LABEL mpi TIMEOUT 300
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/check_radial_restart.py"
              $<TARGET_FILE:test_radial_restart> "${MPIEXEC_EXECUTABLE}"
              "${MPIEXEC_NUMPROC_FLAG}" ${_aperture_mpi_preflags})
  endif()
  add_aperture_executable(gr2d_stage23 gr2d_stage23.cpp)
  target_link_libraries(gr2d_stage23 gr_2d_kerr_schild)
  if(use_hip)
    find_library(STAGE23_ROCTX rocprofiler-sdk-roctx HINTS "${ROCM_PATH}/lib" "$ENV{ROCM_PATH}/lib")
    if(STAGE23_ROCTX)
      target_link_libraries(gr2d_stage23 ${STAGE23_ROCTX})
      target_compile_definitions(gr2d_stage23 PRIVATE KS_STAGE23_ROCTX)
    endif()
  endif()
  add_aperture_executable(gr2d_stage1 gr2d_stage1.cpp)
  target_link_libraries(gr2d_stage1 gr_2d_kerr_schild)
  aperture_add_test(gr2d_stage1_modes TARGET gr2d_stage1 LABEL unit TIMEOUT 120
    COMMAND $<TARGET_FILE:gr2d_stage1> modes)
  if(NOT (use_cuda OR use_hip))
    aperture_add_test(gr2d_stage1_cold TARGET gr2d_stage1 LABEL unit TIMEOUT 120
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/check_gr2d_stage1.py" $<TARGET_FILE:gr2d_stage1>)
  endif()
  add_aperture_executable(test_gr2d_subcycle test_gr2d_subcycle.cpp)
  target_link_libraries(test_gr2d_subcycle gr_2d_kerr_schild Catch2::Catch2WithMain)
  aperture_add_test(gr2d_subcycle TARGET test_gr2d_subcycle LABEL unit TIMEOUT 120)
  if(MPIEXEC_EXECUTABLE)
    foreach(sm 0 5)
      aperture_add_mpi_test(gr2d_stage23_crossing_sm${sm} 2 gr2d_stage23 split crossing 192 48 16 ${sm} crossing)
    endforeach()
    aperture_add_mpi_test(gr2d_subcycle_mpi2 2 test_gr2d_subcycle "[crossing]")
  endif()
  add_aperture_executable(test_gr2d_sane test_gr2d_sane.cpp)
  target_link_libraries(test_gr2d_sane gr_2d_kerr_schild Catch2::Catch2WithMain)
  aperture_add_test(gr2d_sane TARGET test_gr2d_sane LABEL unit TIMEOUT 120)
endif()

aperture_add_test(unit_tests TARGET tests LABEL unit TIMEOUT 1800)
if(NOT (use_cuda OR use_hip))
  if(TARGET gr_2d_kerr_schild)
    add_executable(test_gr2d_ion_floor test_gr2d_ion_floor.cpp)
    target_link_libraries(test_gr2d_ion_floor PRIVATE gr_2d_kerr_schild Catch2::Catch2WithMain)
    aperture_add_test(gr2d_ion_floor TARGET test_gr2d_ion_floor LABEL unit TIMEOUT 120)
    aperture_add_test(gr2d_ion_torus TARGET torus_ei_vertB LABEL unit TIMEOUT 120
      COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/check_gr2d_ion_torus.py" $<TARGET_FILE:torus_ei_vertB>)
  endif()
  add_executable(test_gr2d_step test_gr2d_step.cpp test_ks_field_cache.cpp)
  target_link_libraries(test_gr2d_step PRIVATE Aperture Catch2::Catch2)
  aperture_add_test(gr2d_step TARGET test_gr2d_step LABEL unit TIMEOUT 120)
  if(MPIEXEC_EXECUTABLE)
    aperture_add_mpi_test(gr2d_guard_open_mpi2 2 test_gr2d_step "[gr2d_halo_open]")
    aperture_add_mpi_test(gr2d_guard_periodic_mpi2 2 test_gr2d_step "[gr2d_halo_periodic]")
    aperture_add_mpi_test(photon_map_mpi2 2 test_gr2d_step "[photon_map]")
    aperture_add_mpi_test(gr2d_stop_poll_mpi2 2 test_gr2d_step "[stop_poll]")
  endif()
endif()
configure_file("${PROJECT_SOURCE_DIR}/bin/test_parsing.toml"
               "${ctest_work_dir}/unit_tests/test_parsing.toml" COPYONLY)
if(use_cuda OR use_hip)
  aperture_add_test(unit_tests_dev TARGET tests_dev LABEL unit TIMEOUT 1800)
endif()
aperture_add_test(exporter_snapshot TARGET test_exporter_snapshot LABEL unit TIMEOUT 300)
if(MPIEXEC_EXECUTABLE)
  aperture_add_mpi_test(exporter_snapshot_mpi8 8 test_exporter_snapshot)
endif()

add_custom_target(run_tests DEPENDS check)
