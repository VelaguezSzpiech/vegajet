# SPDX-License-Identifier: AGPL-3.0-only
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_router_f32.cpp)
add_executable(test_vm_router_f32 ${PROJECT_SOURCE_DIR}/tests/test_vm_router_f32.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_vm_router_f32 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_router_f32 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_router_f32 PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_vm_router_f32 COMMAND test_vm_router_f32)
set_tests_properties(test_vm_router_f32 PROPERTIES TIMEOUT 60)
