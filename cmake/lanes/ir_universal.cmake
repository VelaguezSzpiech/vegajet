# SPDX-License-Identifier: AGPL-3.0-only
# Universal IR fusion planner: capability-driven super-kernel planning over a schema-2 graph.
# Pure data + std algorithms, CPU only. It reads the IR graph types and the host-side
# descriptor ABI, never device code, the runtime or a GPU.
add_library(vj_ir_fusion STATIC core/ir_fusion_planner.cpp)
target_include_directories(vj_ir_fusion PUBLIC ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(vj_ir_fusion PUBLIC vj_ir)
target_compile_options(vj_ir_fusion PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)

add_executable(test_ir_fusion_planner ${PROJECT_SOURCE_DIR}/tests/test_ir_fusion_planner.cpp)
target_link_libraries(test_ir_fusion_planner PRIVATE vj_ir_fusion)
target_compile_options(test_ir_fusion_planner PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_test(NAME test_ir_fusion_planner COMMAND test_ir_fusion_planner)
set_tests_properties(test_ir_fusion_planner PROPERTIES TIMEOUT 60)
