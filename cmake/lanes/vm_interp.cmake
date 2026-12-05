# SPDX-License-Identifier: AGPL-3.0-only
# CPU interpreter for the universal VM op stream (core/vm_interp.hpp/.cpp): every supported opcode against a naive
# reference written in the test. CPU only, header-only dependencies, so this lane adds no source to vegajet_core.
add_executable(test_vm_interp
    ${PROJECT_SOURCE_DIR}/tests/test_vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_vm_interp PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_vm_interp PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_vm_interp COMMAND test_vm_interp)
set_tests_properties(test_vm_interp PROPERTIES TIMEOUT 120)
