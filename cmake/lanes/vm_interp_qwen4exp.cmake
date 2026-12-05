# SPDX-License-Identifier: AGPL-3.0-only
add_executable(test_vm_interp_qwen4exp
    ${PROJECT_SOURCE_DIR}/tests/test_vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_vm_interp_qwen4exp PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_vm_interp_qwen4exp PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_vm_interp_qwen4exp COMMAND test_vm_interp_qwen4exp)
set_tests_properties(test_vm_interp_qwen4exp PROPERTIES TIMEOUT 120)
