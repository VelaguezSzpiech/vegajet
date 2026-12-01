# SPDX-License-Identifier: AGPL-3.0-only
# Fixed-slot CPU backend: no GPU/HIP dependencies in the backend itself.
find_package(Threads REQUIRED)
target_sources(vegajet_core PRIVATE core/offload/cpu_ring_backend.cpp)
target_include_directories(vegajet_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(vegajet_core PUBLIC Threads::Threads)
add_executable(test_cpu_ring_backend tests/test_cpu_ring_backend.cpp)
target_link_libraries(test_cpu_ring_backend PRIVATE vegajet_core)
target_compile_options(test_cpu_ring_backend PRIVATE -UNDEBUG -ffp-contract=off -Wall -Wextra -Werror)
set_source_files_properties(core/offload/cpu_ring_backend.cpp PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Werror;-ffp-contract=off")
add_test(NAME cpu_ring_backend COMMAND test_cpu_ring_backend)
set_tests_properties(cpu_ring_backend PROPERTIES TIMEOUT 60)

if(Python3_FOUND)
  add_test(NAME test_vj208_qualify_harness
           COMMAND Python3::Interpreter -B -m unittest discover
                   -s tests -p "test_vj208_qualify_harness*.py" -v
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

# vj208_offload_bench is the --bench-bin of tools/vj208_qualify_harness.py: it drives
# the cold ring with a GPU in the return path and checks returned vectors against the
# CPU reference. It needs a device, so it is compiled in the gfx906 build only, like
# the *_gpu tests. It talks to the GPU through core/kfd_device.hpp only: no HIP/ROCm
# runtime is linked (the hard check confirms that). Where it cannot run it exits 77
# and prints why, and MANUAL_RUN records that as a SKIP with the reason, never a pass.
if(NOT VEGAJET_CPU_ONLY)
  add_executable(vj208_offload_bench tools/vj208_offload_bench.cpp)
  target_include_directories(vj208_offload_bench PRIVATE
      "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
  target_compile_options(vj208_offload_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
  target_link_libraries(vj208_offload_bench PRIVATE vegajet_core Threads::Threads)
  # The bench must not pull in a GPU runtime other than VegaJet's own KFD runtime.
  add_custom_command(TARGET vj208_offload_bench POST_BUILD
      COMMAND sh -c "readelf -d \"\$0\" > \"\$1\"" "$<TARGET_FILE:vj208_offload_bench>" "${CMAKE_CURRENT_BINARY_DIR}/vj208_offload_bench.dyn"
      COMMAND ${CMAKE_COMMAND} "-DVJ208_DYN=${CMAKE_CURRENT_BINARY_DIR}/vj208_offload_bench.dyn"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_no_hip_runtime.cmake"
      VERBATIM
      COMMAND_EXPAND_LISTS)
endif()
