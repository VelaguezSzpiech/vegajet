# SPDX-License-Identifier: AGPL-3.0-only
# This lane sorts after ir.cmake. CMake resolves vj_ir_lower after all lane includes.
add_library(vj_ir_gpu_bind STATIC ir/gpu/bind.cpp)
target_link_libraries(vj_ir_gpu_bind PUBLIC vj_ir vegajet_universal)
target_compile_options(vj_ir_gpu_bind PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_executable(test_ir_gpu_bind_cpu tests/test_ir_gpu_bind_cpu.cpp)
target_link_libraries(test_ir_gpu_bind_cpu PRIVATE vj_ir_gpu_bind vj_ir_lower)
target_compile_options(test_ir_gpu_bind_cpu PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_test(NAME ir_gpu_bind_cpu COMMAND test_ir_gpu_bind_cpu "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref")
set_tests_properties(ir_gpu_bind_cpu PROPERTIES TIMEOUT 120)
add_test(NAME ir_gpu_bind_host_syntax COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ir_gpu_host_syntax.py"
    "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(ir_gpu_bind_host_syntax PROPERTIES TIMEOUT 120)
if(NOT VEGAJET_CPU_ONLY)
    target_sources(vj_ir_gpu_bind PRIVATE ir/gpu/exec.cpp)
    add_executable(test_ir_gpu_bind tests/test_ir_gpu_bind.cpp)
    target_link_libraries(test_ir_gpu_bind PRIVATE vj_ir_gpu_bind vj_ir_lower)
    target_compile_options(test_ir_gpu_bind PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
    add_test(NAME ir_gpu_bind COMMAND test_ir_gpu_bind
        "${VEGAJET_HSACO_DIR}/vj_universal_vm.hsaco" "${VEGAJET_HSACO_DIR}/vj_kfd_base.hsaco")
    # Queue wrapper is mandatory on the rig. Ordinary no-device runs may skip.
    set_tests_properties(ir_gpu_bind PROPERTIES SKIP_RETURN_CODE 77 LABELS GPU)
endif()
