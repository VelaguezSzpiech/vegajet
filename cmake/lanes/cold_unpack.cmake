# SPDX-License-Identifier: AGPL-3.0-only
# Cold expert CPU-only lane; never requires a GPU or HIP compiler.
target_sources(vegajet_core PRIVATE core/offload/cold_executor.cpp)
# The cold helper accepts the public bias/activation views.
target_include_directories(vegajet_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_source_files_properties(core/offload/cold_executor.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
foreach(t cold_unpack cold_spill)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE vegajet_core)
    target_compile_options(test_${t} PRIVATE -UNDEBUG -ffp-contract=off)
    add_test(NAME ${t} COMMAND test_${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 30)
endforeach()
add_executable(vj_cold_bench tools/vj_cold_bench.cpp)
target_link_libraries(vj_cold_bench PRIVATE vegajet_core)
