# SPDX-License-Identifier: AGPL-3.0-only
# Annotated bailingmoe3 (Ling-3.2, KDA + MLA hybrid) token-plan lowering (core/vm_lower_bailingmoe3.hpp).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_lower_bailingmoe3.cpp)
# its standalone dispatches (KDA, grouped router, K-quant experts): kernarg packing (core/vm_ling_dispatch.hpp)
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_ling_dispatch.cpp)

# bailingmoe3 parity (KDA / group router / clamp math vs transcribed llama.cpp ops) and plan checks, CPU only.
# Opt-in real-header check: VJ_REAL_GGUF_LING=<first shard>.
add_executable(test_vm_lower_bailingmoe3 ${PROJECT_SOURCE_DIR}/tests/test_vm_lower_bailingmoe3.cpp)
target_include_directories(test_vm_lower_bailingmoe3 PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_lower_bailingmoe3 PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vm_lower_bailingmoe3 PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_lower_bailingmoe3 COMMAND test_vm_lower_bailingmoe3)
set_tests_properties(test_vm_lower_bailingmoe3 PROPERTIES TIMEOUT 600)

# CPU parity fixture for the opt-in W4 straight-line MLA path (VJ_LING_W4_MLA_STRAIGHT): Q4 XOR-8 dot layout,
# FP16 attn_k_b / attn_v_b, and a multi-token repetitive-input MLA sequence against an FP32 reference.
add_executable(test_ling_mla_w4_parity ${PROJECT_SOURCE_DIR}/tests/test_ling_mla_w4_parity.cpp)
target_compile_options(test_ling_mla_w4_parity PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_ling_mla_w4_parity COMMAND test_ling_mla_w4_parity)
set_tests_properties(test_ling_mla_w4_parity PROPERTIES TIMEOUT 300)
