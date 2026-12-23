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

# CPU layout oracle for VJ_Q2_DOT8 / VJ_Q3_DOT8: bit masks from real packer output, the per-64 metadata word,
# the three reference arithmetics, Split-A8, and the XOR swizzle. kSub4ExpertTiersAdmitted depends on it.
add_executable(test_sub4_dot8 ${PROJECT_SOURCE_DIR}/tests/test_sub4_dot8.cpp)
target_include_directories(test_sub4_dot8 PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_sub4_dot8 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_sub4_dot8 PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_sub4_dot8 COMMAND test_sub4_dot8)
set_tests_properties(test_sub4_dot8 PROPERTIES TIMEOUT 120)

# Five-family end-to-end: GGUF bytes -> open_executor -> formats -> TP/DP/N=1 placement -> spec policy.
add_executable(test_universal_e2e ${PROJECT_SOURCE_DIR}/tests/test_universal_e2e.cpp)
target_include_directories(test_universal_e2e PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_universal_e2e PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_universal_e2e PRIVATE ${VJ_WARN} -UNDEBUG)
target_compile_definitions(test_universal_e2e PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_universal_e2e COMMAND test_universal_e2e)
set_tests_properties(test_universal_e2e PROPERTIES TIMEOUT 300)

# Real-file header validation: paths come from VJ_REAL_GGUF_* (never committed); skips when none is set.
add_executable(test_real_gguf_headers ${PROJECT_SOURCE_DIR}/tests/test_real_gguf_headers.cpp)
target_include_directories(test_real_gguf_headers PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_real_gguf_headers PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_real_gguf_headers PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_real_gguf_headers COMMAND test_real_gguf_headers)
set_tests_properties(test_real_gguf_headers PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)

# Per-token launch plan of the universal VM: 2 super-kernel launches per layer, gaps named; opcode sets pinned to
# ops/kernels/vj_universal_vm.hip.
target_sources(vegajet_models PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_layer_program.cpp)
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_dataflow.cpp)
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_split_policy.cpp)
add_executable(test_vm_layer_program ${PROJECT_SOURCE_DIR}/tests/test_vm_layer_program.cpp)
target_include_directories(test_vm_layer_program PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_layer_program PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_vm_layer_program PRIVATE ${VJ_WARN} -UNDEBUG)
target_compile_definitions(test_vm_layer_program PRIVATE VEGAJET_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME test_vm_layer_program COMMAND test_vm_layer_program)
set_tests_properties(test_vm_layer_program PROPERTIES TIMEOUT 120)

# Zero-config speculation discovery: suffix trie, embedded MTP, companion dflash, FR-Spec rows, rollback kind.
target_sources(vegajet_models PRIVATE ${PROJECT_SOURCE_DIR}/core/spec_discovery.cpp)
add_executable(test_spec_discovery ${PROJECT_SOURCE_DIR}/tests/test_spec_discovery.cpp)
target_include_directories(test_spec_discovery PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tests ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_spec_discovery PRIVATE vegajet_models vegajet_core Threads::Threads)
target_compile_options(test_spec_discovery PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_spec_discovery COMMAND test_spec_discovery)
set_tests_properties(test_spec_discovery PROPERTIES TIMEOUT 120)

# The universal VM super-kernels are registered by the top-level CMakeLists as vj_universal_vm, with the same
# -mllvm -disable-machine-licm the loader's variant uses: both builds are 0 SGPR spill, because the LICM build spills
# 10-16 SGPRs into VGPR lanes and vj_hsaco_gate now refuses that. This target keeps the file name vm_engine.cpp
# opens (vj_universal_vm_nolicm.hsaco); both objects must pass vj_hsaco_gate (tiled: VGPR <= 64, 0 B spill, 0 SGPR
# spills) and vj_isa_scan (lds_dword == 0).
# vj_universal_vm_nolicm is registered in cmake/hsaco_manifest.cmake (lane sub4_universal, GPU builds only).

# CPU oracle for the VM model-family math (ops/kernels/vj_vm_math.hpp, shared with the gfx906 kernel).
add_executable(test_vm_ops ${PROJECT_SOURCE_DIR}/tests/test_vm_ops.cpp)
target_include_directories(test_vm_ops PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(test_vm_ops PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_ops PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_ops COMMAND test_vm_ops)
set_tests_properties(test_vm_ops PROPERTIES TIMEOUT 120)

# Tile-pipelined push-only AllReduce protocol (ops/kernels/vj_vm_ar.hpp), one thread per emulated card.
add_executable(test_vm_ar ${PROJECT_SOURCE_DIR}/tests/test_vm_ar.cpp)
target_include_directories(test_vm_ar PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_ar PRIVATE Threads::Threads)
target_compile_options(test_vm_ar PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_ar COMMAND test_vm_ar)
set_tests_properties(test_vm_ar PROPERTIES TIMEOUT 120)

# Zero-flag hot-tensor VA clustering into KfdArena's HOT tier.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/hot_cluster.cpp)
add_executable(test_hot_cluster ${PROJECT_SOURCE_DIR}/tests/test_hot_cluster.cpp)
target_include_directories(test_hot_cluster PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_hot_cluster PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_hot_cluster PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_hot_cluster COMMAND test_hot_cluster)
set_tests_properties(test_hot_cluster PROPERTIES TIMEOUT 120)

# Single-submit AQL token ring (core/vm_aql.hpp) against a host-memory queue.
add_executable(test_vm_aql ${PROJECT_SOURCE_DIR}/tests/test_vm_aql.cpp)
target_include_directories(test_vm_aql PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_vm_aql PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_vm_aql PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_vm_aql COMMAND test_vm_aql)
set_tests_properties(test_vm_aql PROPERTIES TIMEOUT 60)

# Live speculative cascade: draft / verify / commit / rollback with auto-disable (core/spec_runtime).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/spec_runtime.cpp)
add_executable(test_spec_runtime ${PROJECT_SOURCE_DIR}/tests/test_spec_runtime.cpp)
target_include_directories(test_spec_runtime PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_spec_runtime PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_spec_runtime PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_spec_runtime COMMAND test_spec_runtime)
set_tests_properties(test_spec_runtime PROPERTIES TIMEOUT 120)

# Universal VM engine behind open_executor (KFD backend in GPU builds, guarded by VJ_ALLOW_GPU=1; mock in ctest).
# VJ_HY4_FAST_BATCH=1: the Opus AC M = 2..8 Hy4 verify batch (host descriptors + dispatch emission).
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/vm_engine.cpp ${PROJECT_SOURCE_DIR}/core/vm_weight_upload.cpp
               ${PROJECT_SOURCE_DIR}/core/hy4_fast_batch.cpp)

# hy_v4_flash: Engram host hash + gated-softmax kpool / Engram VM math vs a literal port of hy-v4-flash.cpp.
target_sources(vegajet_core PRIVATE ${PROJECT_SOURCE_DIR}/core/engram_hash.cpp)
add_executable(test_hy4_ops ${PROJECT_SOURCE_DIR}/tests/test_hy4_ops.cpp)
target_include_directories(test_hy4_ops PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_hy4_ops PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_hy4_ops PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_hy4_ops COMMAND test_hy4_ops)
set_tests_properties(test_hy4_ops PROPERTIES TIMEOUT 120)
