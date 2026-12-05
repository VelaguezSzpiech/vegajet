# SPDX-License-Identifier: AGPL-3.0-only
# The qwen4exp opcodes as dispatched by vminterp::run_op (run_op / unsupported() table, HcPost raw-inject contract).
add_executable(test_interp_qwen4exp
    ${PROJECT_SOURCE_DIR}/tests/test_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_backend.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_interp_qwen4exp PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_interp_qwen4exp PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_interp_qwen4exp PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_interp_qwen4exp COMMAND test_interp_qwen4exp)
