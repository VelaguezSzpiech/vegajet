# SPDX-License-Identifier: AGPL-3.0-only
# VJ-302 SuffixDecoding core (CPU only). vj_suffix deliberately does not link vegajet_core: the pool, governor
# and drafter adapter are host logic with no device, model or IR types.
add_library(vj_suffix STATIC
    ${PROJECT_SOURCE_DIR}/core/suffix_pool.cpp
    ${PROJECT_SOURCE_DIR}/core/suffix_governor.cpp)
target_include_directories(vj_suffix PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(vj_suffix PUBLIC cxx_std_17)
target_compile_options(vj_suffix PRIVATE ${VJ_WARN})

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

add_executable(vj_suffix_bench ${PROJECT_SOURCE_DIR}/tools/suffix_decoding_bench.cpp)
target_link_libraries(vj_suffix_bench PRIVATE vj_suffix)
target_compile_options(vj_suffix_bench PRIVATE ${VJ_WARN})
