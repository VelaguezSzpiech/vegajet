# SPDX-License-Identifier: AGPL-3.0-only
# Bandwidth-proportional TP planner (core/tp_shares.cpp): measured per-card bandwidth -> normalized weights, a
# row vs split-K plan from the row budget, and whole-head / GQA-integral head splits. CPU only: it reads a
# hw::Profile value and never opens a device node.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/tp_shares.cpp)
add_executable(test_tp_shares
    ${PROJECT_SOURCE_DIR}/tests/test_tp_shares.cpp)
target_include_directories(test_tp_shares PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_tp_shares PRIVATE vegajet_core)
target_compile_options(test_tp_shares PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_tp_shares COMMAND test_tp_shares)
set_tests_properties(test_tp_shares PROPERTIES TIMEOUT 120)
