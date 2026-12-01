# SPDX-License-Identifier: AGPL-3.0-only
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME vj_ir_reference_comparison_contract COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ir/tests/test_reference_compare.py")
set_tests_properties(vj_ir_reference_comparison_contract PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
