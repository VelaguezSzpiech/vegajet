# SPDX-License-Identifier: AGPL-3.0-only
# Sub-4-bit routed-expert formats (VJ_Q2_DOT8 2.5 bpw, VJ_Q3_DOT8 3.5 bpw): the OpKind -> kernel binding and
# the CPU layout oracle the gfx906 kernels in ops/kernels/vj_sub4_dot8.hip must match. CPU only.

add_executable(test_op_kernel_symbols ${PROJECT_SOURCE_DIR}/tests/test_op_kernel_symbols.cpp)
target_include_directories(test_op_kernel_symbols PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_op_kernel_symbols PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_op_kernel_symbols PRIVATE ${VJ_WARN} -UNDEBUG)
target_compile_definitions(test_op_kernel_symbols PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_op_kernel_symbols COMMAND test_op_kernel_symbols)
set_tests_properties(test_op_kernel_symbols PROPERTIES TIMEOUT 120)

# The routed-expert fallback chain Q4 -> Q3 -> Q2 -> IQ_PACKED in ops::choose_formats.
add_executable(test_universal_sub4_tiers ${PROJECT_SOURCE_DIR}/tests/test_universal_sub4_tiers.cpp)
target_include_directories(test_universal_sub4_tiers PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_sub4_tiers PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_universal_sub4_tiers PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_sub4_tiers COMMAND test_universal_sub4_tiers)
set_tests_properties(test_universal_sub4_tiers PROPERTIES TIMEOUT 120)
