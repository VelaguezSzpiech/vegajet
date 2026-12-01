# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately standalone CPU slice: reuse source implementations, not the full
# runtime/GPU graph. No duplicate io_uring implementation or new dependency.
# VJ-400 upload leases and the DDR offload backend are CPU-only; the GPU upload
# adapter and the KFD device path are rig jobs, not build dependencies.
option(VJ400_TSAN "Build the VJ-400 CPU slice and tests with ThreadSanitizer" OFF)
add_library(vj400_cpu STATIC
    core/row_source.cpp core/weight_loader.cpp core/capacity_plan.cpp
    core/load_upload.cpp core/offload/ddr_backend.cpp
    core/async_table_prefetch.cpp core/offload/host.cpp)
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
add_executable(test_vj400_ddr tests/test_vj400_ddr.cpp)
add_executable(vj_loader_bench tools/vj_loader_bench.cpp)
foreach(target IN ITEMS test_vj400_loader test_vj400_capacity test_vj400_upload test_vj400_ddr vj_loader_bench)
    target_link_libraries(${target} PRIVATE vj400_cpu)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
endforeach()
add_test(NAME test_vj400_loader COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME test_vj400_uring COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR} --uring)
add_test(NAME test_vj400_capacity COMMAND test_vj400_capacity)
add_test(NAME test_vj400_upload COMMAND test_vj400_upload ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME test_vj400_ddr COMMAND test_vj400_ddr ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_vj400_uring PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test_vj400_loader test_vj400_uring test_vj400_capacity test_vj400_upload test_vj400_ddr
    PROPERTIES TIMEOUT 60)
