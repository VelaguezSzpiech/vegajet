# SPDX-License-Identifier: AGPL-3.0-only
# Slice 5: the TreeWY parallel GDN verify reference (core/gdn_tree_verify.*) and the per-expert verify
# cache policy (core/verify_cache_policy.*). Both are CPU-only host references with no device dependency,
# so they join vegajet_core and get one test executable each.
target_sources(vegajet_core PRIVATE
    ${PROJECT_SOURCE_DIR}/core/gdn_tree_verify.cpp
    ${PROJECT_SOURCE_DIR}/core/verify_cache_policy.cpp)

add_executable(test_gdn_tree_verify ${PROJECT_SOURCE_DIR}/tests/test_gdn_tree_verify.cpp)
target_include_directories(test_gdn_tree_verify PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gdn_tree_verify PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_gdn_tree_verify PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_gdn_tree_verify COMMAND test_gdn_tree_verify)
set_tests_properties(test_gdn_tree_verify PROPERTIES TIMEOUT 120)

add_executable(test_verify_cache_policy ${PROJECT_SOURCE_DIR}/tests/test_verify_cache_policy.cpp)
target_include_directories(test_verify_cache_policy PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_verify_cache_policy PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_verify_cache_policy PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_verify_cache_policy COMMAND test_verify_cache_policy)
set_tests_properties(test_verify_cache_policy PROPERTIES TIMEOUT 120)
