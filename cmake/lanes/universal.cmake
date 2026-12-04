# SPDX-License-Identifier: AGPL-3.0-only
# Universal engine contract freeze: the pre-allocation support gate (format decision by tensor role
# plus refusal with the exact tensor / op / shape). CPU only; the loader and both front ends call
# choose_formats before any device allocation.
add_executable(test_universal_support
    ${PROJECT_SOURCE_DIR}/tests/test_universal_support.cpp
    ${PROJECT_SOURCE_DIR}/ops/universal_support.cpp)
target_include_directories(test_universal_support PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_support PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_universal_support PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_universal_support COMMAND test_universal_support)
set_tests_properties(test_universal_support PROPERTIES TIMEOUT 120)
