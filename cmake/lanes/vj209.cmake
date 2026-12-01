# SPDX-License-Identifier: AGPL-3.0-only
target_sources(vj_ir PRIVATE ir/autocut.cpp)
add_executable(vj_ir_autocut_test ir/tests/test_autocut.cpp)
target_link_libraries(vj_ir_autocut_test PRIVATE vj_ir_lower vj_planner)
target_compile_options(vj_ir_autocut_test PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
foreach(family IN ITEMS qwen3moe mixtral gptoss)
    add_test(NAME vj_ir_autocut_${family} COMMAND vj_ir_autocut_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref/${family}")
    set_tests_properties(vj_ir_autocut_${family} PROPERTIES TIMEOUT 60)
endforeach()
add_test(NAME vj_ir_reference_reproducibility COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/ir_ref_gen.py" --check
    --output "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref")
set_tests_properties(vj_ir_reference_reproducibility PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
