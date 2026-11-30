# SPDX-License-Identifier: AGPL-3.0-only
# Sorted after ir.cmake. No runtime, device libraries, or network dependencies.
add_library(vj_ir_lower STATIC ir/lower/model.cpp ir/lower/quant.cpp
    core/quant_unpackers.cpp core/quant_repacker.cpp)
target_link_libraries(vj_ir_lower PUBLIC vj_ir)
target_compile_options(vj_ir_lower PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_executable(vj_ir_lower_families_test ir/tests/test_lower_families.cpp)
target_link_libraries(vj_ir_lower_families_test PRIVATE vj_ir_lower)
target_compile_options(vj_ir_lower_families_test PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
foreach(family IN ITEMS dense qwen qwen3moe mixtral gptoss)
    add_test(NAME vj_ir_lower_${family} COMMAND vj_ir_lower_families_test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/ir_ref/${family}")
    set_tests_properties(vj_ir_lower_${family} PROPERTIES TIMEOUT 60)
endforeach()
add_executable(vj_ir_lower_quant_test ir/tests/test_lower_quant.cpp)
target_link_libraries(vj_ir_lower_quant_test PRIVATE vj_ir_lower)
target_compile_options(vj_ir_lower_quant_test PRIVATE ${VJ_WARN} -Werror -ffp-contract=off)
add_test(NAME vj_ir_lower_quant COMMAND vj_ir_lower_quant_test)
set_tests_properties(vj_ir_lower_quant PROPERTIES TIMEOUT 60)
