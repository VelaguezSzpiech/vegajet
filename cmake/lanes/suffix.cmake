# SPDX-License-Identifier: AGPL-3.0-only
# VJ-302 SuffixDecoding core (CPU only). vj_suffix deliberately does not link vegajet_core: the pool, governor
# and drafter adapter are host logic with no device, model or IR types.
add_library(vj_suffix STATIC
    ${PROJECT_SOURCE_DIR}/core/suffix_pool.cpp
    ${PROJECT_SOURCE_DIR}/core/suffix_governor.cpp
    ${PROJECT_SOURCE_DIR}/core/spec_suffix_wire.cpp)
target_include_directories(vj_suffix PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(vj_suffix PUBLIC cxx_std_17)
target_compile_options(vj_suffix PRIVATE ${VJ_WARN})

# `vegajet serve` installs the adapter on its speculation seam when --spec is not off.
target_link_libraries(vegajet_cli PRIVATE vj_suffix)

add_executable(test_suffix_pool ${PROJECT_SOURCE_DIR}/tests/test_suffix_pool.cpp)
target_link_libraries(test_suffix_pool PRIVATE vj_suffix)
target_compile_options(test_suffix_pool PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_suffix_pool COMMAND test_suffix_pool)
set_tests_properties(test_suffix_pool PROPERTIES TIMEOUT 120)

add_executable(test_suffix_governor ${PROJECT_SOURCE_DIR}/tests/test_suffix_governor.cpp)
target_link_libraries(test_suffix_governor PRIVATE vj_suffix)
target_compile_options(test_suffix_governor PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_suffix_governor COMMAND test_suffix_governor)
set_tests_properties(test_suffix_governor PROPERTIES TIMEOUT 120)

# C302-4/C302-5 CPU wiring: the adapter driven through the real request scheduler with a deterministic CPU
# target (no GPU). Proves losslessness (spec on vs off), acceptance on repetitive prompts, the governor gating
# random text, the shared cross-request pool, and the --spec/VJ_SPEC configuration precedence.
add_executable(test_spec_suffix_wire ${PROJECT_SOURCE_DIR}/tests/test_spec_suffix_wire.cpp)
target_link_libraries(test_spec_suffix_wire PRIVATE vj_suffix vegajet_core Threads::Threads)
target_compile_options(test_spec_suffix_wire PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_spec_suffix_wire COMMAND test_spec_suffix_wire)
set_tests_properties(test_spec_suffix_wire PROPERTIES TIMEOUT 180)

add_executable(vj_suffix_bench ${PROJECT_SOURCE_DIR}/tools/suffix_decoding_bench.cpp)
target_link_libraries(vj_suffix_bench PRIVATE vj_suffix)
target_compile_options(vj_suffix_bench PRIVATE ${VJ_WARN})
