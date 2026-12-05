# SPDX-License-Identifier: AGPL-3.0-only
# Expert-indexed GemvIqPacked kernels (one per GGML IQ type) for routed experts kept lossless at their disk bits.
# A separate gated code object next to vj_universal_vm_nolicm: the FFN super-kernels have no code budget for it.
if(NOT VEGAJET_CPU_ONLY)
    vj_add_hsaco(vj_vm_moe_iq ops/kernels/vj_vm_moe_iq.hip -mllvm -disable-machine-licm)
endif()

# GemvIqPacked (dense + expert-indexed) on the CPU interpreter against the ggml-exact decoders, all six types.
add_executable(test_vm_interp_iq ${PROJECT_SOURCE_DIR}/tests/test_vm_interp_iq.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp
               ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp)
target_include_directories(test_vm_interp_iq PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_interp_iq PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vm_interp_iq PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_interp_iq COMMAND test_vm_interp_iq)
set_tests_properties(test_vm_interp_iq PROPERTIES TIMEOUT 120)
