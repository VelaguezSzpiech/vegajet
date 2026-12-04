# SPDX-License-Identifier: AGPL-3.0-only
# Qwen4Exp (Qwen4-35B-A3B) native port, milestone 1: CPU reference forward pass + greedy-decode tool for token
# parity against llama.cpp (tools/qwen4exp_parity.py). GPU kernels follow in later milestones.
target_sources(vegajet_models PRIVATE models/qwen4exp/qwen4exp_ref.cpp)

add_executable(vj_qwen4exp_ref models/qwen4exp/qwen4exp_ref_main.cpp)
target_link_libraries(vj_qwen4exp_ref PRIVATE vegajet_models Threads::Threads)
target_compile_options(vj_qwen4exp_ref PRIVATE ${VJ_WARN})

add_executable(test_qwen4exp_ref_ops ${PROJECT_SOURCE_DIR}/tests/test_qwen4exp_ref_ops.cpp)
target_link_libraries(test_qwen4exp_ref_ops PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_qwen4exp_ref_ops PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_qwen4exp_ref_ops COMMAND test_qwen4exp_ref_ops)
set_tests_properties(test_qwen4exp_ref_ops PROPERTIES TIMEOUT 60)
