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
