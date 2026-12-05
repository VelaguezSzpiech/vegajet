# SPDX-License-Identifier: AGPL-3.0-only
# qwen4exp token-plan lowering (core/vm_lower_qwen4exp.hpp): joins vegajet_core (build_token_plan dispatches to it),
# plus its CPU test (dataflow invariants of the lowered plan at TP=1/2/3, PLE n-gram rows against the reference hash).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_lower_qwen4exp.cpp)
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test_vm_lower_qwen4exp.cpp)
    add_executable(test_vm_lower_qwen4exp ${PROJECT_SOURCE_DIR}/tests/test_vm_lower_qwen4exp.cpp)
    target_include_directories(test_vm_lower_qwen4exp PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(test_vm_lower_qwen4exp PRIVATE vegajet_models vegajet_core Threads::Threads)
    target_compile_options(test_vm_lower_qwen4exp PRIVATE ${VJ_WARN} -UNDEBUG)
    target_compile_definitions(test_vm_lower_qwen4exp PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    add_test(NAME test_vm_lower_qwen4exp COMMAND test_vm_lower_qwen4exp)
    set_tests_properties(test_vm_lower_qwen4exp PROPERTIES TIMEOUT 120)
endif()
