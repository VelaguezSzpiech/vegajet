# SPDX-License-Identifier: AGPL-3.0-only
# qwen4exp end to end on the CPU: the VM engine (core/vm_lower_qwen4exp plan) through InterpBackend against the
# independent reference forward models/qwen4exp/qwen4exp_ref.cpp on a synthetic GGUF, TP=1/2/3. CPU only.
add_executable(test_interp_qwen4exp_e2e
    ${PROJECT_SOURCE_DIR}/tests/test_interp_qwen4exp_e2e.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_backend.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_interp_qwen4exp_e2e PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_interp_qwen4exp_e2e PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_interp_qwen4exp_e2e PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_interp_qwen4exp_e2e COMMAND test_interp_qwen4exp_e2e)
set_tests_properties(test_interp_qwen4exp_e2e PROPERTIES TIMEOUT 600)
