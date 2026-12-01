# SPDX-License-Identifier: AGPL-3.0-only
# VJ-303 SlimSpec draft head + DSpark/D-Loop policy + opt-in AcceptMoE (CPU only).
# The head runs on the IR CPU interpreter (vj_ir), so this slice links the interpreter and
# the scheduler but never the device/model code. `vegajet serve` gets the CLI wiring.
add_library(vj_slimspec STATIC
    ${PROJECT_SOURCE_DIR}/core/draft_sidecar.cpp
    ${PROJECT_SOURCE_DIR}/core/slim_head.cpp
    ${PROJECT_SOURCE_DIR}/core/draft_schedule.cpp
    ${PROJECT_SOURCE_DIR}/core/slim_drafter.cpp
    ${PROJECT_SOURCE_DIR}/core/slim_spec_config.cpp)
target_include_directories(vj_slimspec PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(vj_slimspec PUBLIC cxx_std_17)
target_compile_options(vj_slimspec PRIVATE ${VJ_WARN} -ffp-contract=off)
target_link_libraries(vj_slimspec PUBLIC vj_ir)

# `vegajet serve --spec slimspec` resolves and validates the head file.
target_link_libraries(vegajet_cli PRIVATE vj_slimspec)

# C303-1: sidecar codec, IR graph == reference math, hand-set copy head predicts the cycle.
add_executable(test_slim_head ${PROJECT_SOURCE_DIR}/tests/test_slim_head.cpp)
target_link_libraries(test_slim_head PRIVATE vj_slimspec)
target_compile_options(test_slim_head PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_slim_head COMMAND test_slim_head)
set_tests_properties(test_slim_head PROPERTIES TIMEOUT 120)

# C303-3: DSpark/D-Loop width-depth policy is a pure function of the acceptance window.
add_executable(test_draft_schedule ${PROJECT_SOURCE_DIR}/tests/test_draft_schedule.cpp)
target_link_libraries(test_draft_schedule PRIVATE vj_slimspec)
target_compile_options(test_draft_schedule PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_draft_schedule COMMAND test_draft_schedule)
set_tests_properties(test_draft_schedule PROPERTIES TIMEOUT 60)

# C303-4: opt-in AcceptMoE draft budget — default off is plain-equivalent routing.
add_executable(test_acceptmoe_budget ${PROJECT_SOURCE_DIR}/tests/test_acceptmoe_budget.cpp)
target_link_libraries(test_acceptmoe_budget PRIVATE vj_slimspec)
target_compile_options(test_acceptmoe_budget PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_acceptmoe_budget COMMAND test_acceptmoe_budget)
set_tests_properties(test_acceptmoe_budget PROPERTIES TIMEOUT 60)

# C303-2/C303-5: the drafter driven through the real sched::Drafter seam with a deterministic CPU target.
# Proves losslessness (spec on vs off), acceptance > 0 with hand-set copy weights, and the flag>env>file
# resolution of the head file.
add_executable(test_slim_drafter ${PROJECT_SOURCE_DIR}/tests/test_slim_drafter.cpp)
target_link_libraries(test_slim_drafter PRIVATE vj_slimspec vegajet_core Threads::Threads)
target_compile_options(test_slim_drafter PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_slim_drafter COMMAND test_slim_drafter)
set_tests_properties(test_slim_drafter PROPERTIES TIMEOUT 300)
