# SPDX-License-Identifier: AGPL-3.0-only
# vj_vm_plan_probe: the universal VM engine's format choice, token plan, TP split and per-rank bytes for a real model,
# on the CPU (MockBackend, no uploads, never /dev/kfd).
add_executable(vj_vm_plan_probe ${PROJECT_SOURCE_DIR}/tools/vm_plan_probe.cpp)
target_include_directories(vj_vm_plan_probe PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(vj_vm_plan_probe PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(vj_vm_plan_probe PRIVATE ${VJ_WARN})
