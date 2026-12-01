# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately standalone CPU slice: reuse source implementations, not the full
# runtime/GPU graph. No duplicate io_uring implementation or new dependency.
add_library(vj400_cpu STATIC
    core/row_source.cpp core/weight_loader.cpp core/capacity_plan.cpp
    core/async_table_prefetch.cpp core/offload/host.cpp)
target_include_directories(vj400_cpu PUBLIC ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_compile_features(vj400_cpu PUBLIC cxx_std_17)
target_compile_options(vj400_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
target_link_libraries(vj400_cpu PUBLIC vj_planner Threads::Threads)
add_executable(test_vj400_loader tests/test_vj400_loader.cpp)
add_executable(test_vj400_capacity tests/test_vj400_capacity.cpp)
add_executable(vj_loader_bench tools/vj_loader_bench.cpp)
foreach(target IN ITEMS test_vj400_loader test_vj400_capacity vj_loader_bench)
    target_link_libraries(${target} PRIVATE vj400_cpu)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()
add_test(NAME test_vj400_loader COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME test_vj400_uring COMMAND test_vj400_loader ${CMAKE_CURRENT_BINARY_DIR} --uring)
add_test(NAME test_vj400_capacity COMMAND test_vj400_capacity)
set_tests_properties(test_vj400_uring PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test_vj400_loader test_vj400_uring test_vj400_capacity PROPERTIES TIMEOUT 60)
