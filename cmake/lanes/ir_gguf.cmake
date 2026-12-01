# SPDX-License-Identifier: AGPL-3.0-only
# Target references resolve after all lane fragments have been included.
add_executable(vj_ir_rope_scaling_test ir/tests/test_rope_scaling.cpp)
target_link_libraries(vj_ir_rope_scaling_test PRIVATE vj_ir_lower)
target_compile_options(vj_ir_rope_scaling_test PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_test(NAME vj_ir_rope_scaling COMMAND vj_ir_rope_scaling_test
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref")

add_library(vj_ir_gguf STATIC ir/lower/gguf_adapter.cpp core/gguf_reader.cpp)
target_include_directories(vj_ir_gguf PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(vj_ir_gguf PUBLIC vj_ir_lower)
target_compile_options(vj_ir_gguf PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_executable(vj_ir_run tools/vj_ir_run.cpp)
target_link_libraries(vj_ir_run PRIVATE vj_ir_gguf)
target_compile_options(vj_ir_run PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME vj_ir_gguf_cli COMMAND ${Python3_EXECUTABLE}
    "${CMAKE_CURRENT_SOURCE_DIR}/ir/tests/test_gguf_cli.py"
    --runner $<TARGET_FILE:vj_ir_run>
    --fixtures "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref"
    --work "${CMAKE_CURRENT_BINARY_DIR}/gguf-fixtures")
set_tests_properties(vj_ir_gguf_cli PROPERTIES SKIP_RETURN_CODE 77)
