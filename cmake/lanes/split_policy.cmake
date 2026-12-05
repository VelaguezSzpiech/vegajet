# SPDX-License-Identifier: AGPL-3.0-only
# TP split policy (core/vm_split_policy.cpp, in vegajet_core via sub4_universal.cmake): role-driven head / FF / K
# splits on the real attention and FF geometries. CPU only.
add_executable(test_vm_split_policy ${PROJECT_SOURCE_DIR}/tests/test_vm_split_policy.cpp)
target_include_directories(test_vm_split_policy PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_split_policy PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_split_policy PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_split_policy COMMAND test_vm_split_policy)
set_tests_properties(test_vm_split_policy PROPERTIES TIMEOUT 60)
