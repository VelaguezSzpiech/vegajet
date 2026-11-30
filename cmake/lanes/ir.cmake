# SPDX-License-Identifier: AGPL-3.0-only
# Deliberately independent of vegajet_core, the descriptor VM and all device code.
add_library(vj_ir STATIC ir/graph.cpp ir/cpu.cpp ir/replay.cpp)
target_include_directories(vj_ir PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(vj_ir PRIVATE ${VJ_WARN} -ffp-contract=off)
add_executable(vj_ir_graph_test ir/tests/test_graph.cpp)
target_link_libraries(vj_ir_graph_test PRIVATE vj_ir)
target_compile_options(vj_ir_graph_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME vj_ir_graph COMMAND vj_ir_graph_test)
add_executable(vj_ir_cpu_test ir/tests/test_cpu.cpp)
target_link_libraries(vj_ir_cpu_test PRIVATE vj_ir)
target_compile_options(vj_ir_cpu_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME vj_ir_cpu COMMAND vj_ir_cpu_test)
add_executable(vj_ir_replay ir/replay_main.cpp)
target_link_libraries(vj_ir_replay PRIVATE vj_ir)
target_compile_options(vj_ir_replay PRIVATE ${VJ_WARN} -ffp-contract=off)
add_executable(vj_ir_replay_test ir/tests/test_replay.cpp)
target_link_libraries(vj_ir_replay_test PRIVATE vj_ir)
target_compile_options(vj_ir_replay_test PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME vj_ir_replay_io COMMAND vj_ir_replay_test "${CMAKE_CURRENT_BINARY_DIR}/ir-replay-io")
add_test(NAME vj_ir_replay_cli COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ir/tests/test_replay_cli.py"
    "$<TARGET_FILE:vj_ir_replay>" "${CMAKE_CURRENT_BINARY_DIR}/ir-replay-cli")
set_tests_properties(vj_ir_graph vj_ir_cpu vj_ir_replay_io vj_ir_replay_cli PROPERTIES TIMEOUT 60)
