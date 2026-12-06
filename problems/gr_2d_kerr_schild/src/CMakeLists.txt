# if (use_cuda AND CMAKE_CUDA_COMPILER)
#   add_library(gr_2d_kerr_schild
#     "injector.cu"
#     "initial_condition.cu"
#     # "systems/radiation/gr_inverse_compton.cu"
#     )
#   target_link_libraries(gr_2d_kerr_schild Aperture Aperture_dev)

#   add_executable(grpic "main.hip.cpp")
#   set_target_properties(grpic PROPERTIES
#     OUTPUT_NAME "aperture")
#   target_link_libraries(grpic gr_2d_kerr_schild)
#   add_dependencies(problems grpic)

#   add_executable(gr_vacuum "vacuum.cpp")
#   target_link_libraries(gr_vacuum gr_2d_kerr_schild)
#   add_dependencies(problems gr_vacuum)

#   add_executable(gr_monopole "monopole_vacuum.cpp")
#   target_link_libraries(gr_monopole gr_2d_kerr_schild)
#   add_dependencies(problems gr_monopole)

#   add_executable(gr_discharge "monopole_discharge.cpp")
#   target_link_libraries(gr_discharge gr_2d_kerr_schild)
#   add_dependencies(problems gr_discharge)

#   add_executable(gr_single_ptc "test_particle.cpp")
#   target_link_libraries(gr_single_ptc gr_2d_kerr_schild)
#   add_dependencies(problems gr_single_ptc)
# endif()

add_aperture_library(gr_2d_kerr_schild
  "injector.cpp"
  "torus_sane.cpp"
  "density_floor_injector.cpp"
  "initial_condition.cpp")

add_aperture_executable(grpic "main.cpp")
target_link_libraries(grpic gr_2d_kerr_schild)
add_dependencies(problems grpic)

add_aperture_executable(monopole_discharge "monopole_discharge.cpp")
target_link_libraries(monopole_discharge gr_2d_kerr_schild)
add_dependencies(problems monopole_discharge)

add_aperture_executable(monopole "main_monopole.cpp")
target_link_libraries(monopole gr_2d_kerr_schild)
add_dependencies(problems monopole)

add_aperture_executable(gap "main_gap.cpp")
target_link_libraries(gap gr_2d_kerr_schild)
add_dependencies(problems gap)

#add_aperture_executable(fluxhold "main_fluxhold.cpp")
#target_link_libraries(fluxhold gr_2d_kerr_schild)
#add_dependencies(problems fluxhold)

add_aperture_executable(vacuum_wald "vacuum.cpp")
target_link_libraries(vacuum_wald gr_2d_kerr_schild)
add_dependencies(problems vacuum_wald)

add_aperture_executable(gr_single_ptc "test_particle.cpp")
target_link_libraries(gr_single_ptc gr_2d_kerr_schild)
add_dependencies(problems gr_single_ptc)


add_aperture_executable(torus "main_torus.cpp")
target_link_libraries(torus gr_2d_kerr_schild)
add_dependencies(problems torus)

add_aperture_executable(torus_ei "main_torus_ei.cpp")
target_link_libraries(torus_ei gr_2d_kerr_schild)
add_dependencies(problems torus_ei)

add_aperture_executable(torus_vertB "main_torus_vertB.cpp")
target_link_libraries(torus_vertB gr_2d_kerr_schild)
add_dependencies(problems torus_vertB)

add_aperture_executable(torus_ei_vertB "main_torus_ei_vertB.cpp")
target_link_libraries(torus_ei_vertB gr_2d_kerr_schild)
add_dependencies(problems torus_ei_vertB)

add_aperture_executable(bondi "main_bondi.cpp")
target_link_libraries(bondi gr_2d_kerr_schild)
add_dependencies(problems bondi)

# Independent radial clocks for the deterministic, radiation-free SANE study.
add_aperture_library(ks_patch_integrator ks_patch.cpp)
target_link_libraries(ks_patch_integrator gr_2d_kerr_schild)
if(use_hip)
  find_library(KS_PATCH_ROCTX rocprofiler-sdk-roctx HINTS "${ROCM_PATH}/lib" "$ENV{ROCM_PATH}/lib")
  if(KS_PATCH_ROCTX)
    target_link_libraries(ks_patch_integrator ${KS_PATCH_ROCTX})
    target_compile_definitions(ks_patch_integrator PRIVATE KS_STAGE23_ROCTX)
  endif()
endif()
add_aperture_executable(torus_multioctave main_torus_multioctave.cpp)
target_link_libraries(torus_multioctave ks_patch_integrator)
add_dependencies(problems torus_multioctave)
target_link_libraries(torus_ei_vertB ks_patch_integrator)
