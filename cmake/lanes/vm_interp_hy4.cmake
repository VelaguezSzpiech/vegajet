# SPDX-License-Identifier: AGPL-3.0-only
# Independent CPU references for the Hy4 VM opcodes.
add_executable(test_vm_interp_hy4
    tests/test_vm_interp_hy4.cpp
    core/vm_interp_hy4.cpp
    core/vm_interp.cpp
    core/vm_interp_qwen4exp.cpp)
target_include_directories(test_vm_interp_hy4 PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_interp_hy4 PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vm_interp_hy4 PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_vm_interp_hy4 COMMAND test_vm_interp_hy4)
set_tests_properties(test_vm_interp_hy4 PROPERTIES TIMEOUT 120)

# ActMulF32 + SwigluClamp and PagedKvStore + F32Cache (the hy_v4_flash flags) on the CPU interpreter.
add_executable(test_vm_flags_hy4 ${PROJECT_SOURCE_DIR}/tests/test_vm_flags_hy4.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
               ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_vm_flags_hy4 PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_flags_hy4 PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vm_flags_hy4 PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_flags_hy4 COMMAND test_vm_flags_hy4)
