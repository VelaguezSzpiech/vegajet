# SPDX-License-Identifier: AGPL-3.0-only
# The real universal VM engine on the CPU: InterpBackend (core/vm_interp_backend.cpp) executes the engine's per-token
# kernarg programs with the CPU interpreter, and the greedy tokens / final logits are checked against an independent
# forward written in the test (dense qwen3 GQA and qwen3moe, TP=1/2/3). CPU only; neither file joins vegajet_core.
add_executable(test_interp_dense_qwen3
    ${PROJECT_SOURCE_DIR}/tests/test_interp_dense_qwen3.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_backend.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp
    ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_interp_dense_qwen3 PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_interp_dense_qwen3 PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_interp_dense_qwen3 PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
target_compile_definitions(test_interp_dense_qwen3 PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_interp_dense_qwen3 COMMAND test_interp_dense_qwen3)
set_tests_properties(test_interp_dense_qwen3 PROPERTIES TIMEOUT 900)

foreach(capture_target IN ITEMS test_vm_capture test_vm_capture_io)
    add_executable(${capture_target} ${PROJECT_SOURCE_DIR}/tests/${capture_target}.cpp
        ${PROJECT_SOURCE_DIR}/core/vm_interp_backend.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
        ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
    target_include_directories(${capture_target} PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
    target_link_libraries(${capture_target} PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
    target_compile_options(${capture_target} PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
endforeach()
add_test(NAME test_vm_capture COMMAND test_vm_capture)
