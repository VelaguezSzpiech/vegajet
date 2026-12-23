# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately standalone CPU slice: reuse source implementations, not the full
# runtime/GPU graph. No duplicate io_uring implementation or new dependency.
# The upload adapter (core/upload_device_sdma.cpp) is compiled into this slice in every build: on a device build it
# drives kfd::Device::sdma_upload; in the CPU-only build the same code path is compiled against the runtime's stubs,
# which is what tests/test_vj400_upload_sdma.cpp checks (every device leg refused, nothing claimed).
option(VJ400_TSAN "Build the VJ-400 CPU slice and tests with ThreadSanitizer" OFF)
add_library(vj400_cpu STATIC
    core/row_source.cpp core/weight_loader.cpp core/capacity_plan.cpp
    core/load_upload.cpp core/upload_device_sdma.cpp core/offload/ddr_backend.cpp
    core/async_table_prefetch.cpp core/offload/host.cpp)
# The upload adapter drives the KFD runtime itself (kfd::Device::sdma_upload); the CPU-only build links the
# runtime's stubs, so the same adapter source has no device legs there. Source, not vegajet_core: the slice stays
# standalone. hsaco_gate/host_preflight come along because the runtime's load path references them in device builds;
# vegajet_core compiles the same two files into every other target, so the slice is not a second definition.
target_sources(vj400_cpu PRIVATE core/kfd_runtime.cpp core/gpu_select.cpp core/hsaco_gate.cpp core/host_preflight.cpp
    core/vram_planner.cpp core/grid_planner.cpp core/hsaco_bundle.cpp)
# core/hsaco_gate.cpp includes the generated gate table top-level CMakeLists writes (hsaco_gates.inc). Include that
# directory and depend on the file; never generate a second, differently-populated copy here: it is one path for
# vegajet_core and this slice, and tests/test_hsaco_gate.cpp reads it through the gate.
set(VJ400_GEN_DIR "${CMAKE_BINARY_DIR}/generated")
target_include_directories(vj400_cpu PRIVATE "${VJ400_GEN_DIR}")
set_source_files_properties(core/hsaco_gate.cpp PROPERTIES OBJECT_DEPENDS "${VJ400_GEN_DIR}/hsaco_gates.inc")
target_include_directories(vj400_cpu PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj400_cpu PUBLIC cxx_std_17)
target_compile_options(vj400_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
target_link_libraries(vj400_cpu PUBLIC vj_planner Threads::Threads)
if(VJ400_TSAN)
    target_compile_options(vj400_cpu PUBLIC -fsanitize=thread -fno-omit-frame-pointer -g)
    target_link_options(vj400_cpu PUBLIC -fsanitize=thread)
endif()
add_executable(test_vj400_loader tests/test_vj400_loader.cpp)
add_executable(test_vj400_capacity tests/test_vj400_capacity.cpp)
add_executable(test_vj400_upload tests/test_vj400_upload.cpp)
add_executable(test_vj400_upload_sdma tests/test_vj400_upload_sdma.cpp)
add_executable(test_vj400_ddr tests/test_vj400_ddr.cpp)
add_executable(vj_loader_bench tools/vj_loader_bench.cpp)
foreach(target IN ITEMS test_vj400_loader test_vj400_capacity test_vj400_upload test_vj400_upload_sdma test_vj400_ddr
        vj_loader_bench)
    target_link_libraries(${target} PRIVATE vj400_cpu)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
endforeach()
add_test(NAME test_vj400_loader COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME test_vj400_uring COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR} --uring)
add_test(NAME test_vj400_capacity COMMAND test_vj400_capacity)
add_test(NAME test_vj400_upload COMMAND test_vj400_upload ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME test_vj400_upload_sdma COMMAND test_vj400_upload_sdma)
add_test(NAME test_vj400_ddr COMMAND test_vj400_ddr ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_vj400_uring PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test_vj400_loader test_vj400_uring test_vj400_capacity test_vj400_upload test_vj400_upload_sdma
    test_vj400_ddr PROPERTIES TIMEOUT 60)

# Pins the MANUAL_RUN step VJ-400-upload-h2d to this bench and its PASS criterion (no skip, engine sdma on both legs,
# byte-exact) so a later edit cannot turn the hardware check back into a no-op. Host-only, runs in every build.
if(Python3_FOUND)
    add_test(NAME test_vj400_manual_step
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_SOURCE_DIR}/tools/check_vj400_manual_step.py"
                     --repo-root "${CMAKE_SOURCE_DIR}"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_vj400_manual_step PROPERTIES TIMEOUT 60)
endif()

# VJ-400 H2D upload check on the rig (MANUAL_RUN step VJ-400-upload-h2d): uploads N MiB of a known pattern through
# the SDMA adapter, downloads it back through the device and compares bytes. Device-only, like the *_gpu tests; it
# talks to the GPU through core/kfd_device.hpp only and must not link a GPU runtime (checked below). Without a device
# it exits 77 with the reason, and MANUAL_RUN records a SKIP, never a pass.
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj400_upload_bench tools/vj400_upload_bench.cpp)
    target_include_directories(vj400_upload_bench PRIVATE
        "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/include")
    target_compile_options(vj400_upload_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
    target_link_libraries(vj400_upload_bench PRIVATE vj400_cpu)
    add_custom_command(TARGET vj400_upload_bench POST_BUILD
        COMMAND sh -c "readelf -d \"\$0\" > \"\$1\"" "$<TARGET_FILE:vj400_upload_bench>"
                "${CMAKE_CURRENT_BINARY_DIR}/vj400_upload_bench.dyn"
        COMMAND ${CMAKE_COMMAND} "-DVJ208_DYN=${CMAKE_CURRENT_BINARY_DIR}/vj400_upload_bench.dyn"
                -P "${CMAKE_SOURCE_DIR}/cmake/check_no_hip_runtime.cmake"
        VERBATIM
        COMMAND_EXPAND_LISTS)
endif()
