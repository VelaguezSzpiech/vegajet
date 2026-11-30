# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately independent of vegajet_core, the descriptor VM and all device code.
add_library(vj_ir STATIC ir/graph.cpp ir/cpu.cpp)
target_include_directories(vj_ir PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(vj_ir PRIVATE ${VJ_WARN} -ffp-contract=off)
add_executable(vj_ir_graph_test ir/tests/test_graph.cpp)
target_link_libraries(vj_ir_graph_test PRIVATE vj_ir)
target_compile_options(vj_ir_graph_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME vj_ir_graph COMMAND vj_ir_graph_test)
add_executable(vj_ir_cpu_test ir/tests/test_cpu.cpp)
target_link_libraries(vj_ir_cpu_test PRIVATE vj_ir)
target_compile_options(vj_ir_cpu_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME vj_ir_cpu COMMAND vj_ir_cpu_test)
