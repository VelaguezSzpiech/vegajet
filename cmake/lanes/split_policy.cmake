# SPDX-License-Identifier: AGPL-3.0-only
# TP split policy (core/vm_split_policy.cpp, in vegajet_core via sub4_universal.cmake): role-driven head / FF / K
# splits on the real attention and FF geometries. CPU only.
add_executable(test_vm_split_policy ${PROJECT_SOURCE_DIR}/tests/test_vm_split_policy.cpp)
target_include_directories(test_vm_split_policy PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_split_policy PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_split_policy PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_split_policy COMMAND test_vm_split_policy)
set_tests_properties(test_vm_split_policy PROPERTIES TIMEOUT 60)

# One native K unit (quant::native_k_unit) for the K partition, the upload slice check and the sub4 group:
# uneven splits, FF companions, fail-closed slices and byte-identical split-vs-unsplit sub4 images. CPU only.
add_executable(test_vm_k_unit ${PROJECT_SOURCE_DIR}/tests/test_vm_k_unit.cpp)
target_include_directories(test_vm_k_unit PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_k_unit PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_k_unit PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_k_unit COMMAND test_vm_k_unit)
set_tests_properties(test_vm_k_unit PROPERTIES TIMEOUT 60)
