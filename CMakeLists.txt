# SPDX-License-Identifier: AGPL-3.0-only
cmake_minimum_required(VERSION 3.18)  # find_program(... REQUIRED), file(CONFIGURE)
project(VegaJet VERSION 0.1.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_program(VEGAJET_CCACHE ccache)
if(VEGAJET_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${VEGAJET_CCACHE}")
endif()

option(VEGAJET_CPU_ONLY "Build CPU-only host tools; no ROCm/HIP headers, no /dev/kfd access" ON)
set(VEGAJET_ROCM_PATH "/opt/rocm" CACHE PATH "ROCm / TheRock installation prefix containing bin/hipcc and llvm/bin tools")
set(VEGAJET_GFX_ARCH "gfx906" CACHE STRING "Target AMDGPU ISA architecture (default: gfx906 Vega 20)")
set(VEGAJET_HSACO_DIR "${CMAKE_BINARY_DIR}/hsaco" CACHE PATH "Output/default directory for unbundled .hsaco code objects")

find_package(Threads REQUIRED)
find_package(OpenMP)

set(VJ_WARN -Wall -Wextra -Wpedantic)

# ---- gfx906 code-object gate table (generated from ops/kernels/hsaco_gates.txt) -----------------
set(VJ_GATE_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/hsaco_gates.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${VJ_GATE_MANIFEST}")
file(STRINGS "${VJ_GATE_MANIFEST}" VJ_GATE_LINES)
set(VJ_GATE_INC "")
set(VJ_GATE_NAMES "")
foreach(line IN LISTS VJ_GATE_LINES)
    string(STRIP "${line}" line)
    if(line STREQUAL "" OR line MATCHES "^#")
        continue()
    endif()
    if(line MATCHES "^([A-Za-z0-9_]+)[ \t]+(stream|tiled)([ \t]+([0-9]+))?$")
        if("${CMAKE_MATCH_1}" IN_LIST VJ_GATE_NAMES)
            message(FATAL_ERROR "ops/kernels/hsaco_gates.txt: duplicate kernel: ${CMAKE_MATCH_1}")
        endif()
        list(APPEND VJ_GATE_NAMES "${CMAKE_MATCH_1}")
        set(vj_gate_waiver 0)
        if(CMAKE_MATCH_4)
            set(vj_gate_waiver "${CMAKE_MATCH_4}")
        endif()
        if(CMAKE_MATCH_2 STREQUAL "stream")
            set(vj_gate_class "KernelClass::Stream")
        else()
            set(vj_gate_class "KernelClass::Tiled")
        endif()
        string(APPEND VJ_GATE_INC "    {\"${CMAKE_MATCH_1}\", ${vj_gate_class}, ${vj_gate_waiver}u},\n")
    else()
        message(FATAL_ERROR "ops/kernels/hsaco_gates.txt: malformed line: ${line}")
    endif()
endforeach()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/generated")
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/hsaco_gates.inc" CONTENT "${VJ_GATE_INC}" @ONLY)

add_library(vegajet_core STATIC
    core/doctor.cpp
    core/ds41_q2_routed.cpp
    core/host_preflight.cpp
    core/hw_preflight.cpp
    core/hsaco_gate.cpp
    core/hsaco_bundle.cpp
    core/hsaco_launch_verify.cpp
    core/gguf_arch_detect.cpp
    core/fr_spec.cpp
    core/spec_policy.cpp
    core/q4_dot8_repack.cpp
    core/moe_route_group.cpp
    core/prefill_planner.cpp
    core/tokenizer.cpp
    core/gguf_reader.cpp
    core/ds41_iq1m_loader.cpp
    core/ds41_iq1m_plan.cpp
    core/ds41_iq1m_runtime.cpp
    core/ds41_iq1m_kfd_backend.cpp
    core/safetensors_reader.cpp
    core/vjpack_manifest.cpp
    core/model_desc_from_source.cpp
    core/kfd_runtime.cpp
    core/quant_repacker.cpp
    core/quant_unpackers.cpp
    core/sharder.cpp
    core/gdn_vshard.cpp
    core/topology_planner.cpp
    core/hw_profile.cpp
    core/kv_cache.cpp
    core/dflash_host.cpp
    core/ssm_state.cpp
    core/spec_engine.cpp
    core/gdn_treewy_engine.cpp
    core/grid_planner.cpp
    core/launch_planner.cpp
    core/sampler.cpp
    core/server.cpp
    core/bench_socket.cpp
    core/bpe_tokenizer.cpp
    core/pack_tokenizer.cpp
    core/ds41_chat.cpp
    core/hsaco_isa_scan.cpp
    core/vram_planner.cpp
    core/moe_lru_cache.cpp
    core/moe_offload.cpp
    core/suffix_trie.cpp
    core/spec_cascade.cpp
    core/spec_tree.cpp
    core/paged_kv.cpp
    core/ple_pregather.cpp
    core/doctor_rules.cpp
    core/kv_quant_oracle.cpp
    core/evict_controller.cpp
    core/evict_depth.cpp
    core/route_union.cpp
    core/eq2_moe_union.cpp
    core/eq2_union_planner.cpp
    core/eq2_quant_repack.cpp
    core/eq2_moe_dispatch.cpp
    core/tp3_plan.cpp
    core/async_table_prefetch.cpp
    core/warm_bench.cpp
    core/tool_call_parser.cpp
    core/request_scheduler.cpp
    core/gpu_select.cpp
    core/engine_factory.cpp
    core/fast_prefill_suite.cpp
    core/fast_prefill_engine.cpp
    core/ds41_dispatch_hot.cpp
    ops/op_desc.cpp
    ops/layer_plan.cpp
)
target_link_libraries(vegajet_core PUBLIC Threads::Threads)
# VJ_DS41_Q2_REPACK_AT_LOAD / vj_q2_overlay: bit-exact mirror of tools/repack_t3_to_q2.py (no FMA contraction).
set_source_files_properties(core/ds41_q2_routed.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(vegajet_core PRIVATE "${CMAKE_BINARY_DIR}/generated")
# `vegajet doctor` checks the ROCm toolchain this build was configured with (core/host_preflight).
target_compile_definitions(vegajet_core PRIVATE VEGAJET_BUILD_ROCM_PATH="${VEGAJET_ROCM_PATH}")

# Build-time gate tools (also usable by hand: vj_hsaco_gate / vj_isa_scan <file.hsaco>...)
# Decoupled from vegajet_core so C++ engine edits do not relink gate tools and trigger a 246-HSACO rebuild cascade!
add_executable(vj_hsaco_gate tools/hsaco_gate_main.cpp core/hsaco_gate.cpp core/grid_planner.cpp)
target_include_directories(vj_hsaco_gate PRIVATE "${CMAKE_BINARY_DIR}/generated" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(vj_hsaco_gate PRIVATE Threads::Threads)

add_executable(vj_isa_scan tools/vj_isa_scan_main.cpp core/hsaco_isa_scan.cpp)
target_include_directories(vj_isa_scan PRIVATE "${CMAKE_BINARY_DIR}/generated" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(vj_isa_scan PRIVATE Threads::Threads)

add_executable(vj_mock_serve tools/vj_mock_serve_main.cpp)
target_include_directories(vj_mock_serve PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vj_mock_serve PRIVATE vegajet_core Threads::Threads)
target_include_directories(vegajet_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(vegajet_core PRIVATE ${VJ_WARN})
if(OpenMP_CXX_FOUND)
    target_link_libraries(vegajet_core PUBLIC OpenMP::OpenMP_CXX)
endif()
if(VEGAJET_CPU_ONLY)
    target_compile_definitions(vegajet_core PUBLIC VEGAJET_CPU_ONLY=1)
else()
    target_compile_definitions(vegajet_core PUBLIC
        VEGAJET_DEFAULT_HSACO_DIR="${VEGAJET_HSACO_DIR}"
    )
endif()

# ---- GPU code objects (.hsaco) when VEGAJET_CPU_ONLY=OFF ---------------------------------------
if(NOT VEGAJET_CPU_ONLY)
    find_program(VEGAJET_HIPCC hipcc HINTS "${VEGAJET_ROCM_PATH}/bin" REQUIRED)
    find_program(VEGAJET_OFFLOAD_BUNDLER clang-offload-bundler HINTS "${VEGAJET_ROCM_PATH}/llvm/bin" "${VEGAJET_ROCM_PATH}/lib/llvm/bin" "${VEGAJET_ROCM_PATH}/bin" REQUIRED)
    find_program(VEGAJET_LLVM_OBJDUMP llvm-objdump HINTS "${VEGAJET_ROCM_PATH}/llvm/bin" "${VEGAJET_ROCM_PATH}/lib/llvm/bin" "${VEGAJET_ROCM_PATH}/bin" REQUIRED)

    file(MAKE_DIRECTORY "${VEGAJET_HSACO_DIR}")

    set(VEGAJET_HSACO_COMMON_DEPS
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ar_fused.hiph"
        "${CMAKE_CURRENT_SOURCE_DIR}/core/ggml_iq_tables.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_moe_dot8.hiph"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/verify_routes.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_moe_down_grouped.hiph"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ornith_super_desc.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_kvq_device.hiph"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/ornith_gqa_kvq_launch.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/wire_normal_launch.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/sub4_launch.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/milo_launch.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/core/acceptmoe.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_router_math.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_router_r3k6.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ds41_hc_math.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ds41_fused_math.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_bar0_direct_push.hiph"
    )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ornith_common.hiph")
        list(APPEND VEGAJET_HSACO_COMMON_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ornith_common.hiph")
    endif()

    set(VEGAJET_HSACO_TARGETS "")
    function(vj_add_hsaco name src_file)
        # Only manifest entries may become code objects: the upstream-clang job enumerates the same manifest,
        # so a call from anywhere else would be a native-only kernel that CI never compiles.
        vj_hsaco_is_registered(${name} vj_hsaco_known)
        if(NOT vj_hsaco_known)
            message(FATAL_ERROR "vj_add_hsaco(${name}): '${name}' is not registered in cmake/hsaco_manifest.cmake "
                                "(add one vj_hsaco_register() entry there instead of calling vj_add_hsaco directly)")
        endif()
        if(TARGET hsaco_${name})
            message(FATAL_ERROR "vj_add_hsaco(${name}): duplicate code object, target hsaco_${name} already exists")
        endif()
        set(bundle_out "${VEGAJET_HSACO_DIR}/${name}.bundle")
        set(hsaco_out  "${VEGAJET_HSACO_DIR}/${name}.hsaco")
        set(extra_flags ${ARGN})
        set(extra_gates)
        set(extra_deps)
        # Source-local device modules are included rather than compiled as
        # separate objects; declare them for every variant of the source.
        get_filename_component(src_stem "${src_file}" NAME_WE)
        set(module_dir "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels")
        if(src_stem MATCHES "^(vj_ornith_gqa_kvq|vj_ornith_super_x|vj_universal_vm)$")
            list(APPEND extra_deps "${module_dir}/${src_stem}_gemv.hiph")
        elseif(src_stem STREQUAL "vj_vm_straight")
            list(APPEND extra_deps "${module_dir}/vj_vm_straight_hc.hiph" "${module_dir}/vj_vm_straight_moe.hiph"
                                   "${module_dir}/vj_vm_straight_head.hiph")
        elseif(src_stem STREQUAL "vj_ornith_mega")
            list(APPEND extra_deps "${module_dir}/vj_ornith_mega_moe.hiph")
        elseif(name STREQUAL "vj_ds41_router_logits_r3k6")
            list(APPEND extra_deps "${module_dir}/vj_ds41_router_gemv.hip" "${module_dir}/vj_ds41_spec_abi.hpp")
        elseif(src_stem STREQUAL "vj_prefill_gemm_q8")
            list(APPEND extra_deps "${module_dir}/vj_prefill_gemm_abi.hpp")
        elseif(src_stem STREQUAL "vj_mla_flash_prefill")
            list(APPEND extra_deps "${module_dir}/vj_mla_attn_abi.hpp" "${module_dir}/vj_mla_attn_common.hpp")
        elseif(src_stem STREQUAL "vj_prefill_moe_q3_turbo")
            list(APPEND extra_deps "${module_dir}/vj_moe_q3_grouped_abi.hpp" "${module_dir}/vj_prefill_moe_q3_grouped.hip")
        elseif(src_stem STREQUAL "vj_prefill_moe_q3_grouped")
            list(APPEND extra_deps "${module_dir}/vj_moe_q3_grouped_abi.hpp")
        elseif(src_stem STREQUAL "vj_vm_moe_iq_16_22_batch")
            # The Hy4 M = 2..8 batch family shares the host+device ABI header and the device helper module.
            list(APPEND extra_deps "${module_dir}/vj_hy4_batch_abi.hpp" "${module_dir}/vj_hy4_batch_dev.hiph")
        elseif(src_stem MATCHES "^(vj_vm_kda|vj_vm_group_router|vj_ling_kq_moe)$")
            # bailingmoe3 kernels: the host + device kernarg ABI header (and the KDA / router common module).
            list(APPEND extra_deps "${module_dir}/vj_ling_abi.hpp" "${module_dir}/vj_ling_common.hiph")
            if(name MATCHES "^vj_ling_ffn_post_kq(_w4)?$")  # vj_ling_kq_moe.hip built with the FFN tail folded in
                list(APPEND extra_deps "${module_dir}/vj_ling_straight_abi.hpp" "${module_dir}/vj_ling_straight_common.hiph"
                                       "${module_dir}/vj_ling_straight_ar.hiph" "${module_dir}/vj_vm_ar.hpp"
                                       "${module_dir}/vj_ling_w4.hiph")
            endif()
        elseif(src_stem STREQUAL "vj_ling_ffn_pre_gu")
            # The FFN pre phase and the routed gate / up in one launch: includes both sources (and the VJ_Q4_DOT8 twins).
            list(APPEND extra_deps "${module_dir}/vj_ling_straight.hip" "${module_dir}/vj_ling_ffn_pre_body.hiph"
                                   "${module_dir}/vj_ling_kq_moe.hip" "${module_dir}/vj_ling_abi.hpp"
                                   "${module_dir}/vj_ling_common.hiph" "${module_dir}/vj_ling_straight_abi.hpp"
                                   "${module_dir}/vj_ling_straight_common.hiph" "${module_dir}/vj_ling_straight_ar.hiph"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_ling_w4.hiph")
        elseif(src_stem STREQUAL "vj_ling_mla_w4")
            # Straight-line W4 MLA phases: the kernarg ABI plus the shared Q8_1 / XOR-8 Q4 primitives.
            list(APPEND extra_deps "${module_dir}/vj_ling_mla_w4_abi.hpp" "${module_dir}/vj_ling_straight_abi.hpp"
                                   "${module_dir}/vj_ling_straight_common.hiph" "${module_dir}/vj_ling_w4.hiph"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_ling_abi.hpp")
        elseif(src_stem MATCHES "^(vj_ling_straight|vj_ling_dense_w4)$")
            # Straight-line bailingmoe3 phases: the kernarg ABI (host + device), the quantizer / GEMV primitives and
            # the AllReduce tile protocol they push through.
            list(APPEND extra_deps "${module_dir}/vj_ling_straight_abi.hpp" "${module_dir}/vj_ling_straight_common.hiph"
                                   "${module_dir}/vj_ling_straight_ar.hiph" "${module_dir}/vj_vm_ar.hpp"
                                   "${module_dir}/vj_ling_abi.hpp" "${module_dir}/vj_ling_common.hiph"
                                   "${module_dir}/vj_ling_recur_post.hiph" "${module_dir}/vj_ling_w4.hiph"
                                   "${module_dir}/vj_ling_ffn_pre_body.hiph")
        elseif(src_stem STREQUAL "vj_ling_verify_m")
            # M-token verify forms: they include the M = 1 sources for their helpers.
            list(APPEND extra_deps "${module_dir}/vj_ling_verify_abi.hpp" "${module_dir}/vj_ling_straight.hip"
                                   "${module_dir}/vj_ling_ffn_pre_body.hiph"
                                   "${module_dir}/vj_ling_kq_moe.hip" "${module_dir}/vj_ling_mla_w4.hip"
                                   "${module_dir}/vj_ling_mla_w4_abi.hpp"
                                   "${module_dir}/vj_ling_abi.hpp"
                                   "${module_dir}/vj_ling_common.hiph" "${module_dir}/vj_ling_straight_abi.hpp"
                                   "${module_dir}/vj_ling_straight_common.hiph" "${module_dir}/vj_ling_straight_ar.hiph"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_ling_w4.hiph")
        elseif(src_stem STREQUAL "vj_ds41_k7_ultra")
            list(APPEND extra_deps "${module_dir}/vj_ds41_k7_moe.hip" "${module_dir}/vj_ds41_k7_ultra.hiph"
                                   "${module_dir}/vj_ds41_k7_ultra.hpp" "${module_dir}/vj_vm_ar.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph")
        elseif(src_stem STREQUAL "vj_ds41_k7_v3" AND NOT name STREQUAL "vj_ds41_k7_q2_moe")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(k7_v3_abi "${module_dir}/vj_ds41_k7_v3.hpp")
            list(APPEND extra_deps "${strict_gate}" "${k7_v3_abi}" "${module_dir}/vj_ds41_k7_moe.hip"
                                   "${module_dir}/vj_ds41_k7_v3_math.hpp" "${module_dir}/vj_vm_ar.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph")
            if(name STREQUAL "vj_ds41_raw_k7")
                list(APPEND extra_deps "${module_dir}/vj_ds41_raw_k7.hiph")
            endif()
            set(k7_gate_limits --max-vgpr 40)
            if(name STREQUAL "vj_ds41_k7_v2")
                list(APPEND k7_gate_limits --max-lds 16384 --no-atomics)
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${k7_gate_limits}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${k7_v3_abi}"
                 --src "${module_dir}/vj_ds41_k7_moe.hip" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_ds41_engram_batch_gather")
            list(APPEND extra_deps "${module_dir}/vj_ds41_engram_batch_gather.hpp" "${module_dir}/vj_ds41_engram_gather.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
        elseif(src_stem STREQUAL "vj_ds41_engram")
            list(APPEND extra_deps "${module_dir}/vj_ds41_engram_gather.hpp" "${module_dir}/vj_bar0_direct_push.hiph"
                                   "${module_dir}/vj_ds41_engram_math.hpp" "${module_dir}/vj_vm_ar.hpp")
        elseif(src_stem STREQUAL "vj_ds41_hc_boundary_fused")
            list(APPEND extra_deps "${module_dir}/vj_ds41_hc_mega.hpp" "${module_dir}/vj_ds41_spec_abi.hpp"
                                   "${module_dir}/vj_vm_ar.hpp")
        elseif(src_stem STREQUAL "vj_ds41_hc_boundary_mega_v2")
            list(APPEND extra_deps "${module_dir}/vj_ds41_hc_mega_v2.hpp" "${module_dir}/vj_ds41_hc_mega.hpp"
                                   "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp")
        elseif(src_stem STREQUAL "vj_vm_bar0_ar_batch")
            # Header of the 192 B ArBatchDesc; the kernel object is the only consumer.
            list(APPEND extra_deps "${module_dir}/vj_vm_bar0_ar_batch.hpp" "${module_dir}/vj_vm_ar.hpp")
        elseif(src_stem STREQUAL "vj_m5n_gdp")
            list(APPEND extra_deps "${module_dir}/vj_m5n_gdp_abi.hpp")
        elseif(src_stem STREQUAL "vj_mla_splitkv")
            # Deterministic 7-WG Split-KV sparse MLA: host/device ABI + shared decode leaves.
            list(APPEND extra_deps "${module_dir}/vj_mla_attn_abi.hpp" "${module_dir}/vj_mla_attn_common.hpp")
        elseif(src_stem STREQUAL "vj_ds41_attn_chain")
            list(APPEND extra_deps "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_ds41_csa_common.hpp"
                                   "${module_dir}/vj_ds41_rope_ring_device.hpp" "${module_dir}/vj_ds41_trunk_gemv_b.hip"
                                   "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
        elseif(src_stem STREQUAL "vj_ds41_tail_fused")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(tail_abi "${module_dir}/vj_ds41_tail_abi.hpp")
            set(trunk_body "${module_dir}/vj_ds41_trunk_gemv_b.hip")
            set(rms_body "${module_dir}/vj_ds41_rms_quant.hip")
            set(csa_common "${module_dir}/vj_ds41_csa_common.hpp")
            list(APPEND extra_deps "${strict_gate}" "${tail_abi}" "${trunk_body}" "${rms_body}"
                                   "${csa_common}" "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_ds41_trunk_gemv_b")
            list(APPEND extra_deps "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
        elseif(src_stem STREQUAL "vj_ds41_dual_qkv_rms")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dual_abi "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
            set(dual_body "${module_dir}/vj_ds41_trunk_gemv_b.hip")
            set(rms_body "${module_dir}/vj_ds41_rms_quant.hip")
            list(APPEND extra_deps "${strict_gate}" "${dual_abi}" "${dual_body}" "${rms_body}"
                                   "${module_dir}/vj_ds41_rms_quant_fast.hip" "${module_dir}/vj_ds41_spec_abi.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${dual_abi}"
                 --src "${dual_body}" --src "${rms_body}" --src "${module_dir}/vj_ds41_rms_quant_fast.hip"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem MATCHES "^vj_ds41_verify_dense_v[234]$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dense_abi "${module_dir}/${src_stem}.hpp")
            set(dense_vgpr 48)
            if(src_stem STREQUAL "vj_ds41_verify_dense_v4")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_dense_v2.hpp"
                     "${module_dir}/vj_ds41_verify_dense_v3.hpp" "${module_dir}/vj_ds41_verify_dense_v3.hip")
            endif()
            if(src_stem STREQUAL "vj_ds41_verify_dense_v3")
                set(dense_vgpr 40)
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_dense_v2.hpp")
            endif()
            set(trunk_body "${module_dir}/vj_ds41_trunk_gemv_b.hip")
            list(APPEND extra_deps "${strict_gate}" "${dense_abi}" "${trunk_body}"
                                   "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${dense_vgpr}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${dense_abi}"
                 --src "${trunk_body}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_ds41_verify_m")
            list(APPEND extra_deps "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_coprune.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph")
            if(name STREQUAL "vj_ds41_verify_m4_v2" OR name STREQUAL "vj_ds41_verify_m6_v2")
                find_program(VEGAJET_PYTHON3 python3 REQUIRED)
                set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
                list(APPEND extra_deps "${strict_gate}")
                if(name STREQUAL "vj_ds41_verify_m4_v2")
                    set(v2_max_vgpr 40)
                else()
                    set(v2_max_vgpr 48)
                endif()
                list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}"
                     --max-vgpr ${v2_max_vgpr} --target-vgpr 40
                     --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                     --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
            endif()
        elseif(src_stem MATCHES "^(vj_ds41_head|vj_ds41_head_q2)$")
            list(APPEND extra_deps "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph")
        elseif(src_stem STREQUAL "vj_ds41_driftguard")
            list(APPEND extra_deps "${module_dir}/vj_ds41_driftguard_abi.hpp")
        elseif(src_stem STREQUAL "vj_dspark_ultra_v2")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(dspark_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dspark_abi "${module_dir}/vj_dspark_ultra_v2.kernargs")
            list(APPEND extra_deps "${module_dir}/vj_dspark_ultra_v2.hpp" "${module_dir}/vj_dspark_woa.hpp"
                 "${module_dir}/vj_dspark_straight_abi.hpp" "${module_dir}/vj_mla_olora_sliding_delta.hip"
                 "${module_dir}/vj_ds41_head.hip" "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp"
                 "${module_dir}/vj_bar0_direct_push.hiph" "${dspark_gate}" "${dspark_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --max-vgpr 40 --max-lds 9600
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${dspark_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_dspark_ultra_v3" OR src_stem STREQUAL "vj_dspark_markov_conf" OR
               src_stem STREQUAL "vj_dspark_markov_tree" OR src_stem MATCHES "^vj_dspark_v([45]_|6$)")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(dspark_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dspark_abi "${module_dir}/${src_stem}.kernargs")
            set(dspark_vgpr 64)
            set(dspark_audit_flags)
            if(src_stem STREQUAL "vj_dspark_v5_moe" OR src_stem STREQUAL "vj_dspark_v6" OR
               src_stem STREQUAL "vj_dspark_markov_tree")
                set(dspark_audit_flags --require-audit-pass)
            endif()
            if(src_stem MATCHES "^vj_dspark_v([45]_|6$)")
                set(dspark_vgpr 40)
                list(APPEND extra_deps "${module_dir}/vj_dspark_v4.hpp" "${module_dir}/vj_dspark_v4.hiph"
                    "${module_dir}/vj_dspark_v4_finish.hiph" "${module_dir}/vj_dspark_ultra_v3.hip"
                    "${module_dir}/vj_dspark_straight.hip" "${module_dir}/vj_ds41_hc_pre_fused.hip"
                    "${module_dir}/vj_router_sqrtsoftplus_topp.hip" "${module_dir}/vj_vm_desc.hpp")
            elseif(src_stem STREQUAL "vj_dspark_markov_conf" OR src_stem STREQUAL "vj_dspark_markov_tree")
                set(dspark_vgpr 40)
                list(APPEND extra_deps "${module_dir}/vj_dspark_ultra_v3.hip" "${module_dir}/vj_dspark_markov_tree.hiph")
            endif()
            list(APPEND extra_deps "${module_dir}/vj_dspark_ultra_v3.hpp" "${module_dir}/vj_dspark_ultra_v2.hpp"
                 "${module_dir}/vj_dspark_woa.hpp" "${module_dir}/vj_dspark_straight_abi.hpp"
                 "${module_dir}/vj_dspark_attention_abi.hpp" "${module_dir}/vj_dspark_straight_math.hpp"
                 "${module_dir}/vj_mla_olora_sliding_delta.hip" "${module_dir}/vj_ds41_head.hip"
                 "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp"
                 "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_ds41_rope_ring_device.hpp"
                 "${module_dir}/vj_ds41_csa_common.hpp" "${dspark_gate}" "${dspark_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --max-vgpr ${dspark_vgpr} --max-lds 9600
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${dspark_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --audit ${dspark_audit_flags} --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_dspark_woa")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(dspark_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dspark_abi "${module_dir}/vj_dspark_woa.kernargs")
            list(APPEND extra_deps "${module_dir}/vj_dspark_woa.hpp" "${module_dir}/vj_mla_olora_sliding_delta.hip"
                                   "${dspark_gate}" "${dspark_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --max-vgpr 40 --max-lds 12800
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${dspark_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_dspark_straight")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(dspark_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dspark_abi "${module_dir}/vj_dspark_straight.kernargs")
            list(APPEND extra_deps "${module_dir}/vj_dspark_straight_abi.hpp" "${module_dir}/vj_dspark_straight_math.hpp"
                                   "${module_dir}/vj_dspark_batch.hiph" "${module_dir}/vj_ds41_hc_pre_fused.hip"
                                   "${module_dir}/vj_dspark_boundary.hiph" "${module_dir}/vj_dspark_lookup.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp"
                                   "${module_dir}/vj_router_sqrtsoftplus_topp.hip" "${module_dir}/vj_ds41_fused_math.hpp"
                                   "${module_dir}/vj_ds41_hc_math.hpp"
                                   "${dspark_gate}" "${dspark_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --max-vgpr 48 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${dspark_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem STREQUAL "vj_ds41_dspark")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(dspark_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dspark_abi "${module_dir}/vj_ds41_dspark.kernargs")
            list(APPEND extra_deps "${module_dir}/vj_ds41_head.hip" "${module_dir}/vj_dspark_lookup.hpp"
                                   "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_bar0_direct_push.hiph"
                                   "${module_dir}/vj_dspark_attention_abi.hpp" "${module_dir}/vj_ds41_rope_ring_device.hpp"
                                   "${module_dir}/vj_ds41_csa_common.hpp" "${dspark_gate}" "${dspark_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${dspark_gate}" --max-vgpr 48
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${dspark_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem MATCHES "^vj_ds41_head_rescore(_list)?$")
            if(src_stem STREQUAL "vj_ds41_head_rescore_list")
                find_program(VEGAJET_PYTHON3 python3 REQUIRED)
                set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
                set(list_abi "${module_dir}/vj_ds41_head_rescore_list.hpp")
                list(APPEND extra_deps "${strict_gate}" "${list_abi}")
                list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}"
                     --max-vgpr 40 --max-lds 10922 --no-atomics --abi-header "${list_abi}"
                     --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --src "${module_dir}/vj_ds41_head.hip"
                     --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
            endif()
            list(APPEND extra_deps "${module_dir}/vj_ds41_head.hip" "${module_dir}/vj_ds41_spec_abi.hpp"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_bar0_direct_push.hiph")
        elseif(src_stem STREQUAL "vj_ds41_router_136_ultra")
            list(APPEND extra_deps "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_router_r3k6.h"
                                   "${module_dir}/vj_router_math.h")
        endif()
        if(src_stem MATCHES "^vj_ds41_verify_gu_v[3456]$")
            list(APPEND extra_deps "${module_dir}/vj_ds41_verify_gu_prep.hiph" "${module_dir}/vj_bar0_direct_push.hiph")
        endif()
        if(name MATCHES "^vj_ds41_verify_(gu_m[46]|woa)_v3$|^vj_ds41_verify_gu_m[46]_v[456]$" OR
           name STREQUAL "vj_ds41_verify_woa_pair12")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(staged_abi "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp")
            set(staged_limits --max-vgpr 40 --max-lds 12288)
            set(staged_audit --audit)
            if(name MATCHES "^vj_ds41_verify_gu_m6_v[34]$")
                set(staged_limits --max-vgpr 48 --max-lds 16099)
            endif()
            if(name STREQUAL "vj_ds41_verify_woa_pair12")
                list(APPEND extra_deps "${staged_abi}")
                set(staged_abi "${module_dir}/vj_ds41_verify_woa_pair12.hpp")
                list(APPEND staged_limits --no-atomics)
                list(APPEND staged_audit --require-audit-pass)
            elseif(name MATCHES "_v4$")
                list(APPEND extra_deps "${staged_abi}")
                set(staged_abi "${module_dir}/vj_ds41_verify_gu_v4.hpp")
                list(APPEND staged_limits --no-atomics)
            elseif(name MATCHES "_v6$")
                list(APPEND extra_deps "${staged_abi}" "${module_dir}/vj_ds41_verify_gu_v5.hpp")
                set(staged_abi "${module_dir}/vj_ds41_verify_gu_v6.hpp")
                set(staged_limits --max-vgpr 48 --max-lds 12288 --no-atomics)
                list(APPEND staged_audit --require-audit-pass)
            elseif(name MATCHES "_v5$")
                list(APPEND extra_deps "${staged_abi}")
                set(staged_abi "${module_dir}/vj_ds41_verify_gu_v5.hpp")
                set(staged_limits --max-vgpr 40 --max-lds 2048 --no-atomics)
                list(APPEND staged_audit --require-audit-pass)
            endif()
            list(APPEND extra_deps "${strict_gate}" "${staged_abi}" "${module_dir}/vj_ds41_verify_m.hip"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_coprune.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${staged_limits}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${staged_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${staged_audit} "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_hc_pre_v2")
            list(APPEND extra_deps "${module_dir}/vj_ds41_hc_pre_v2.hpp")
        endif()
        if(name MATCHES "^vj_ds41_(sol_|raw_(wob_bar0|mega_recv|ar_hc_recv)$)")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            list(APPEND extra_deps "${strict_gate}" "${module_dir}/vj_bar0_direct_push.hiph"
                 "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_mla_attn_abi.hpp" "${module_dir}/vj_mla_attn_common.hpp")
            foreach(dep IN ITEMS raw_sol.hpp sol.kernargs sol_dot.hiph raw_wob.hiph raw_wob_ar_overlap.hpp trunk_gemv_b.hip
                    spec_abi.hpp hc_boundary_fused.hip hc_boundary_v3.hpp hc_mega.hpp hc_pre_v2.hpp hc_pre_v2.hip
                    fused_math.hpp hc_math.hpp router_super.hip router_super.hpp router_onepass.hpp
                    router_gemv.hip router_dpp.hip dual_qkv_rms.hpp rms_quant_fast.hip attn_chain.hip
                    rope_ring_device.hpp csa.hip csa_common.hpp csa_attn_ultra_wave.hiph)
                list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}")
            endforeach()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${module_dir}/vj_ds41_sol.kernargs"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" --src "${module_dir}/vj_ds41_sol_dot.hiph"
                 --src "${module_dir}/vj_ds41_raw_wob.hiph" --src "${module_dir}/vj_ds41_hc_boundary_fused.hip" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_fitq_shared")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(shared_abi "${module_dir}/${name}.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${shared_abi}" "${module_dir}/vj_ds41_k7_moe.hip"
                 "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_bar0_direct_push.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48
                 --max-lds 16384 --kernarg-map "${shared_abi}" --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" --src "${module_dir}/vj_ds41_k7_moe.hip" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_fitq_shared_gu_v2")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(shared_abi "${module_dir}/${name}.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${shared_abi}" "${module_dir}/vj_ds41_k7_moe.hip"
                 "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_bar0_direct_push.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --max-lds 16384 --kernarg-map "${shared_abi}" --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" --src "${module_dir}/vj_ds41_k7_moe.hip" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_fitq_act_bridge")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(bridge_abi "${module_dir}/vj_ds41_fitq_act_bridge.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${bridge_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --max-lds 10922 --no-atomics --kernarg-map "${bridge_abi}" --require-abi-set
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_raw_(strip|mega)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(raw_abi "${module_dir}/vj_ds41_raw.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${raw_abi}" "${module_dir}/vj_ds41_raw_wob.hiph"
                 "${module_dir}/vj_ds41_trunk_gemv_b.hip")
            if(name STREQUAL "vj_ds41_raw_mega")
                foreach(dep IN ITEMS hc_boundary_fused.hip hc_boundary_v3.hpp hc_mega.hpp spec_abi.hpp
                        fused_math.hpp hc_math.hpp router_super.hip router_super.hpp router_onepass.hpp
                        router_gemv.hip router_dpp.hip)
                    list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}")
                endforeach()
                list(APPEND extra_deps "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${raw_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" --src "${module_dir}/vj_ds41_raw_wob.hiph" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_(fitq_gu_shared|raw_wob_stage0)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(fold_abi "${module_dir}/${name}.kernargs")
            set(fold_src --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            if(name STREQUAL "vj_ds41_fitq_gu_shared")
                set(fold_deps fitq_gu fitq_dot4_hdr k7_moe)
            else()
                set(fold_deps raw_wob_bar0 raw_mega_recv hc_boundary_fused router_super fitq_act_bridge)
                list(APPEND extra_deps "${module_dir}/vj_ds41_raw_wob_pair.hiph" "${module_dir}/vj_ds41_raw_wob.hiph"
                     "${module_dir}/vj_ds41_raw_wob_ar_overlap.hpp")
            endif()
            foreach(dep IN LISTS fold_deps)
                list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}.hip")
                list(APPEND fold_src --src "${module_dir}/vj_ds41_${dep}.hip")
            endforeach()
            list(APPEND extra_deps "${strict_gate}" "${fold_abi}" "${module_dir}/vj_bar0_direct_push.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 10922
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${fold_abi}" --require-abi-set
                 ${fold_src} "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_fitq_(dot4_hdr|gu|gu_r|raw_gu|raw_down|raw_down_h128|down_h128|down_h128_m|t3_verify_m|t3_gu_m|t3_gu_m_g37|verify_shared|shared_gu_retile|shared_gu_lo|shared_gu_hi|shared_combine|ep3)$")
            if(name MATCHES "^vj_ds41_fitq_(t3_gu_m|t3_gu_m_g37|ep3)$")
                list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_act_bridge.hip")
            endif()
            if(name STREQUAL "vj_ds41_fitq_gu")
                list(APPEND extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ds41_fitq_dot4_hdr.hip")
            endif()
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(fitq_abi "${module_dir}/${name}.kernargs")
            if(name STREQUAL "vj_ds41_fitq_gu_r")
                set(fitq_abi "${module_dir}/vj_ds41_fitq_gu.kernargs")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${fitq_abi}")
            set(fitq_lds 10922)
            if(name STREQUAL "vj_ds41_fitq_t3_gu_m_g37")
                set(fitq_lds 10368)
            elseif(name STREQUAL "vj_ds41_fitq_shared_gu_lo")
                set(fitq_lds 32768)
            elseif(name STREQUAL "vj_ds41_fitq_shared_gu_hi")
                set(fitq_lds 49152)
            elseif(name STREQUAL "vj_ds41_fitq_shared_combine")
                set(fitq_lds 16384)
            endif()
            if(name MATCHES "^vj_ds41_fitq_raw_")
                list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_act_bridge.hip")
                if(name STREQUAL "vj_ds41_fitq_raw_gu")
                    set(fitq_lds 14400)
                endif()
            endif()
            set(fitq_vgpr 40)
            if(name MATCHES "^vj_ds41_fitq_shared_(gu_lo|gu_hi|combine)$")
                set(fitq_vgpr 48)
            endif()
            if(name STREQUAL "vj_ds41_fitq_gu_r")
                set(fitq_vgpr 36)
                set(fitq_lds 4608)
            elseif(name STREQUAL "vj_ds41_fitq_shared_gu_retile")
                set(fitq_vgpr 48)
            endif()
            set(fitq_checks --max-vgpr ${fitq_vgpr} --max-lds ${fitq_lds} --kernarg-map "${fitq_abi}"
                --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            if(name MATCHES "^vj_ds41_fitq_(verify_shared|shared_gu_retile|shared_gu_lo|shared_gu_hi|shared_combine)$")
                # Only W33 combine and the fused shared combine can atomically set the sticky status.
                if(name STREQUAL "vj_ds41_fitq_shared_gu_retile" OR name MATCHES "^vj_ds41_fitq_shared_gu_(lo|hi)$")
                    list(APPEND fitq_checks --no-atomics)
                endif()
                list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_verify.hpp" "${module_dir}/vj_ds41_k7_moe.hip" "${module_dir}/vj_vm_ar.hpp"
                     "${module_dir}/vj_bar0_direct_push.hiph")
                list(APPEND fitq_checks --src "${module_dir}/vj_ds41_k7_moe.hip")
                if(name MATCHES "^vj_ds41_fitq_shared_(gu_lo|gu_hi|combine)$")
                    list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_shared_fused_abi.hpp")
                    list(APPEND fitq_checks --src "${module_dir}/vj_ds41_fitq_shared_fused_abi.hpp")
                endif()
            else()
                list(APPEND fitq_checks --no-atomics)
                list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_dot4_hdr.hip" "${module_dir}/vj_ds41_fitq_verify.hpp")
            endif()
            set(fitq_exact)
            if(name MATCHES "^vj_ds41_fitq_(gu_r|verify_shared|shared_gu_retile|shared_gu_lo|shared_gu_hi|shared_combine|raw_down_h128|t3_gu_m_g37)$")
                set(fitq_exact --require-abi-set)
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${fitq_checks} ${fitq_exact} "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${fitq_checks} --audit --require-audit-pass "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_fitq_dynk_(gu|bridge|down|raw_down)$" OR
           name MATCHES "^vj_(ds41_q2_dp4a_streamer|moonshot_g1_streamer)$" OR
           name MATCHES "^vj_ds41_q2_(gu|down)$")
            # Rung 1/2a objects: strict + audit, exact ABI, 40 VGPR (6 waves/SIMD), no atomics,
            # <= 16 KiB .text, 0 scratch and the kernarg segment are checked by tests/test_rung12_objects.py.
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(r12_abi "${module_dir}/${name}.kernargs")
            set(r12_lds 10240)
            set(r12_src --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            list(APPEND extra_deps "${strict_gate}" "${r12_abi}")
            if(name MATCHES "^vj_ds41_fitq_dynk_")
                list(APPEND extra_deps "${module_dir}/vj_ds41_fitq_dynk.hpp" "${module_dir}/vj_ds41_fitq_dot4_hdr.hip"
                     "${module_dir}/vj_ds41_fitq_verify.hpp" "${module_dir}/vj_ds41_fitq_gu.hip"
                     "${module_dir}/vj_ds41_fitq_act_bridge.hip")
                list(APPEND r12_src --src "${module_dir}/vj_ds41_fitq_dynk.hpp")
            elseif(name STREQUAL "vj_ds41_q2_dp4a_streamer")
                list(APPEND extra_deps "${module_dir}/vj_ds41_q2.hpp")
                list(APPEND r12_src --src "${module_dir}/vj_ds41_q2.hpp")
            elseif(name MATCHES "^vj_ds41_q2_(gu|down)$")
                # Production Q2 routed FFN (VJ_DS41_Q2_ROUTED_OVERLAY / VJ_DS41_Q2_REPACK_AT_LOAD).
                list(APPEND extra_deps "${module_dir}/vj_ds41_q2_ffn.hpp" "${module_dir}/vj_ds41_fitq_dot4_hdr.hip")
                list(APPEND r12_src --src "${module_dir}/vj_ds41_q2_ffn.hpp")
            else()
                list(APPEND extra_deps "${module_dir}/vj_moonshot.hpp" "${module_dir}/vj_ds41_fitq_dot4_hdr.hip")
                list(APPEND r12_src --src "${module_dir}/vj_moonshot.hpp")
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds ${r12_lds}
                 --no-atomics --require-abi-set --kernarg-map "${r12_abi}" --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 ${r12_src} "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_prefill_moe_fitq_t3")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(prefill_abi "${module_dir}/${name}.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${prefill_abi}" "${module_dir}/${name}.hpp"
                 "${module_dir}/vj_ds41_fitq_act_bridge.hip" "${module_dir}/vj_ds41_fitq_dot4_hdr.hip"
                 "${module_dir}/vj_ds41_fitq_verify.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${prefill_abi}" --require-abi-set
                 --no-atomics --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_prefill_moe_fitq_t3_v2")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(prefill_abi "${module_dir}/${name}.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${prefill_abi}" "${module_dir}/${name}.hpp"
                 "${module_dir}/vj_ds41_fitq_act_bridge.hip" "${module_dir}/vj_ds41_fitq_dot4_hdr.hip"
                 "${module_dir}/vj_ds41_fitq_verify.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 64 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${prefill_abi}" --require-abi-set
                 --no-atomics --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_router_super")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(router_abi "${module_dir}/vj_ds41_router_super.kernargs")
            set(router_gemv "${module_dir}/vj_ds41_router_gemv.hip")
            set(router_dpp "${module_dir}/vj_ds41_router_dpp.hip")
            list(APPEND extra_deps "${strict_gate}" "${router_abi}" "${router_gemv}" "${router_dpp}"
                 "${module_dir}/vj_ds41_router_super.hpp" "${module_dir}/vj_ds41_router_onepass.hpp"
                 "${module_dir}/vj_ds41_spec_abi.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 0
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${router_abi}"
                 --src "${router_gemv}" --src "${router_dpp}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_hc_boundary_v3")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(boundary_abi "${module_dir}/vj_ds41_hc_boundary_v3.kernargs")
            set(boundary_body "${module_dir}/vj_ds41_hc_boundary_fused.hip")
            list(APPEND extra_deps "${strict_gate}" "${boundary_abi}" "${boundary_body}"
                 "${module_dir}/vj_ds41_hc_boundary_v3.hpp" "${module_dir}/vj_ds41_hc_mega.hpp"
                 "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp"
                 "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_ds41_fused_math.hpp"
                 "${module_dir}/vj_ds41_hc_math.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${boundary_abi}"
                 --src "${boundary_body}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_router_onepass")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(router_abi "${module_dir}/vj_ds41_router_onepass.hpp")
            set(router_gemv "${module_dir}/vj_ds41_router_gemv.hip")
            set(router_dpp "${module_dir}/vj_ds41_router_dpp.hip")
            list(APPEND extra_deps "${strict_gate}" "${router_abi}" "${router_gemv}" "${router_dpp}"
                                   "${module_dir}/vj_ds41_spec_abi.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 38 --max-lds 0
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${router_abi}"
                 --src "${router_gemv}" --src "${router_dpp}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_hc_attn_boundary_fused")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(boundary_abi "${module_dir}/vj_ds41_hc_attn_boundary_fused.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${boundary_abi}" "${module_dir}/vj_ds41_k7_moe.hip"
                 "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp"
                 "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_ds41_fused_math.hpp"
                 "${module_dir}/vj_ds41_hc_math.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${boundary_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_(raw_router_136_v2|trunk_gemv_b_v2)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(raw_abi "${module_dir}/${name}.hpp")
            if(name STREQUAL "vj_ds41_raw_router_136_v2")
                set(raw_body "${module_dir}/vj_ds41_router_dpp.hip")
            else()
                set(raw_body "${module_dir}/vj_ds41_trunk_gemv_b.hip")
                list(APPEND extra_deps "${module_dir}/vj_ds41_dual_qkv_rms.hpp")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${raw_abi}" "${raw_body}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}"
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${raw_abi}"
                 --src "${raw_body}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_moe_prep_")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(prep_abi "${module_dir}/vj_ds41_verify_moe_prep_fused.abi")
            list(APPEND extra_deps "${strict_gate}" "${prep_abi}" "${module_dir}/vj_ds41_verify_macro_router.hip"
                 "${module_dir}/vj_ds41_verify_router_onepass.hip" "${module_dir}/vj_ds41_verify_gu_compact.hip"
                 "${module_dir}/vj_ds41_verify_macro.hpp" "${module_dir}/vj_ds41_verify_hc_split_m.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_gu_prep.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --kernarg-map "${prep_abi}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(name MATCHES "^vj_ds41_verify_macro_")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(macro_abi "${module_dir}/vj_ds41_verify_macro.abi")
            if(name MATCHES "^vj_ds41_verify_macro_router_(m1|pipe)$")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_macro_router.hip")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${macro_abi}" "${module_dir}/vj_ds41_verify_macro.hpp"
                 "${module_dir}/vj_ds41_verify_router_onepass.hip" "${module_dir}/vj_ds41_verify_gu_compact.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_m.hip" "${module_dir}/vj_ds41_verify_macro_woa.hiph"
                 "${module_dir}/vj_ds41_verify_csa_attn_m.hiph" "${module_dir}/vj_ds41_csa.hip"
                 "${module_dir}/vj_ds41_verify_rope_ring_m.hiph" "${module_dir}/vj_ds41_rope_ring_device.hpp"
                 "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp" "${module_dir}/vj_ds41_verify_dense_v3.hip"
                 "${module_dir}/vj_ds41_verify_m12.hpp" "${module_dir}/vj_ds41_verify_m.hip")
            set(macro_vgpr 48)
            set(macro_audit_flags)
            if(name STREQUAL "vj_ds41_verify_macro_router_pipe")
                set(macro_vgpr 40)
                set(macro_audit_flags --require-audit-pass)
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_gu_prep.hiph" "${module_dir}/vj_ds41_router_dpp.hip")
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${macro_vgpr} --max-lds 12288
                 --kernarg-map "${macro_abi}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${macro_vgpr} --max-lds 16099 --audit ${macro_audit_flags}
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(name MATCHES "^vj_ds41_verify_mla_fused_(short|long)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(mla_abi "${module_dir}/vj_ds41_verify_mla_fused.abi")
            set(mla_body "${module_dir}/vj_ds41_verify_mla_fused.hpp")
            list(APPEND extra_deps "${strict_gate}" "${mla_abi}" "${mla_body}"
                 "${module_dir}/vj_ds41_csa_common.hpp" "${module_dir}/vj_ds41_spec_abi.hpp"
                 "${module_dir}/vj_ds41_verify_attn_abi.hpp" "${module_dir}/vj_ds41_verify_m.hip"
                 "${module_dir}/vj_ds41_verify_macro.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --kernarg-map "${mla_abi}" --src "${mla_body}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --audit --require-audit-pass --kernarg-map "${mla_abi}" --src "${mla_body}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(name MATCHES "^vj_ds41_verify_pmc_")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(pmc_abi "${module_dir}/vj_ds41_verify_pmc.abi")
            set(pmc_lds 12288)
            set(pmc_vgpr 48)
            if(name MATCHES "(12|gu6)$")
                set(pmc_lds 16099)
            endif()
            if(name MATCHES "_down")
                set(pmc_vgpr 44)
            endif()
            if(name MATCHES "_(gu2|down2)$")
                set(pmc_vgpr 40)
                set(pmc_lds 8192)
            endif()
            set(pmc_audit_flags)
            set(pmc_body_src)
            if(name MATCHES "^vj_ds41_verify_pmc_(gu|down)[2346]$")
                set(pmc_body "${module_dir}/vj_ds41_verify_pmc_${CMAKE_MATCH_1}.hiph")
                list(APPEND extra_deps "${pmc_body}")
                set(pmc_body_src --src "${pmc_body}")
                set(pmc_vgpr 40)
                set(pmc_audit_flags --require-audit-pass)
                if(name MATCHES "3$")
                    set(pmc_abi "${module_dir}/vj_ds41_verify_ultra.abi")
                endif()
            endif()
            list(APPEND extra_deps "${strict_gate}" "${pmc_abi}" "${module_dir}/vj_ds41_verify_pmc.hpp"
                 "${module_dir}/vj_ds41_verify_pmc_gu12.hiph" "${module_dir}/vj_ds41_verify_pmc_routes.hiph"
                 "${module_dir}/vj_ds41_verify_m12.hpp" "${module_dir}/vj_ds41_verify_sol_v2.hpp"
                 "${module_dir}/vj_ds41_verify_m.hip" "${module_dir}/vj_ds41_verify_down_v3.hpp"
                 "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp" "${module_dir}/vj_ds41_verify_gu_prep.hiph"
                 "${module_dir}/vj_ds41_verify_gu_compact.hpp" "${module_dir}/vj_ds41_q2_moe.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_hc_split_m.hip"
                 "${module_dir}/vj_ds41_fused_math.hpp" "${module_dir}/vj_coprune.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${pmc_vgpr} --max-lds ${pmc_lds}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${pmc_abi}"
                 --src "${module_dir}/vj_ds41_verify_pmc_gu12.hiph" --src "${module_dir}/vj_ds41_verify_pmc_routes.hiph"
                 ${pmc_body_src} --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${pmc_vgpr} --max-lds ${pmc_lds} --audit ${pmc_audit_flags}
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(name MATCHES "^vj_ds41_(verify_.*|head_batch)_m12(_compact)?$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(burst_abi "${module_dir}/vj_ds41_verify_m12.abi")
            if(name STREQUAL "vj_ds41_verify_router_onepass_m12")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_router_tiled.hip" "${module_dir}/vj_ds41_router_dpp.hip"
                     "${module_dir}/vj_ds41_router_groups.hpp" "${module_dir}/vj_ds41_fitq_verify.hpp")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${burst_abi}" "${module_dir}/vj_ds41_verify_m12.hpp"
                 "${module_dir}/vj_ds41_verify_sol_v2.hpp" "${module_dir}/vj_ds41_verify_m.hip"
                 "${module_dir}/vj_ds41_verify_gu_prep.hiph" "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_hc_split_m.hip"
                 "${module_dir}/vj_ds41_verify_dense_v3.hip" "${module_dir}/vj_ds41_verify_router_onepass.hpp"
                 "${module_dir}/vj_ds41_head_batch.hpp" "${module_dir}/vj_ds41_head.hip"
                 "${module_dir}/vj_ds41_verify_idx.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 16099
                 --kernarg-map "${burst_abi}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 16099 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(name MATCHES "^vj_ds41_(verify_gu_m[46]_compact|verify_down_m[46]_q2|k7_q2_moe)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(moe_map "${module_dir}/vj_ds41_q2_moe.kernargs")
            set(moe_limits --max-vgpr 40 --max-lds 12288)
            if(name MATCHES "_m6_")
                set(moe_limits --max-vgpr 48 --max-lds 16099)
            endif()
            list(APPEND extra_deps "${strict_gate}" "${moe_map}" "${module_dir}/vj_ds41_q2_moe.hpp"
                 "${module_dir}/vj_ds41_k7_v3.hpp" "${module_dir}/vj_ds41_k7_v3_math.hpp"
                 "${module_dir}/vj_ds41_k7_moe.hip" "${module_dir}/vj_ds41_k7_q2_moe.hiph"
                 "${module_dir}/vj_ds41_verify_gu_compact.hpp" "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp"
                 "${module_dir}/vj_ds41_verify_gu_prep.hiph" "${module_dir}/vj_ds41_verify_down_v3.hpp"
                 "${module_dir}/vj_ds41_verify_down_v4.hpp" "${module_dir}/vj_ds41_verify_m.hip"
                 "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_coprune.hpp" "${module_dir}/vj_bar0_direct_push.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${moe_limits}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${moe_map}"
                 --src "${module_dir}/vj_ds41_q2_moe.hpp" --src "${module_dir}/vj_ds41_k7_q2_moe.hiph"
                 --src "${module_dir}/vj_ds41_verify_gu_prep.hiph" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
        elseif(src_stem MATCHES "^vj_ds41_verify_(dense_pair|dense_v5|dense_v5_m[12]|dense_v5_fx|down_v5|hc_collapse_v2)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(sol_abi "${module_dir}/vj_ds41_verify_sol_v2.abi")
            set(sol_vgpr 40)
            set(sol_lds 12288)
            if(src_stem MATCHES "hc_collapse_v2$")
                set(sol_vgpr 32)
            endif()
            if(src_stem MATCHES "dense_v5_m[12]$")
                set(sol_lds 8192)
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_dense_v5.hip")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${sol_abi}" "${module_dir}/vj_ds41_verify_sol_v2.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v2.hpp" "${module_dir}/vj_ds41_verify_dense_v3.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v3.hip" "${module_dir}/vj_ds41_trunk_gemv_b.hip"
                 "${module_dir}/vj_ds41_verify_m.hip" "${module_dir}/vj_ds41_verify_down_v3.hpp"
                 "${module_dir}/vj_coprune.hpp" "${module_dir}/vj_ds41_verify_hc_split_m.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_fused_math.hpp")
            if(src_stem MATCHES "dense_v5_fx$")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_dense_fx.hpp"
                     "${module_dir}/vj_ds41_verify_phase.hpp" "${module_dir}/vj_ds41_verify_woa_v3.hip"
                     "${module_dir}/vj_ds41_rms_quant.hip" "${module_dir}/vj_ds41_verify_micro_batch.hpp")
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${sol_vgpr}
                 --max-lds ${sol_lds} --kernarg-map "${sol_abi}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        elseif(src_stem MATCHES "^vj_ds41_verify_down_v[34]$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(down_abi "${module_dir}/${src_stem}.hpp")
            if(name MATCHES "_v4$")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_down_v3.hpp")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${down_abi}" "${module_dir}/vj_ds41_verify_m.hip"
                                   "${module_dir}/vj_vm_ar.hpp" "${module_dir}/vj_coprune.hpp"
                                   "${module_dir}/vj_bar0_direct_push.hiph")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}"
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${down_abi}"
                 --src "${module_dir}/vj_ds41_verify_m.hip" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_(hc_boundary_m|router_logits|router_top6_136)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(verify_abi "${module_dir}/vj_ds41_verify_batch_boundary.hpp")
            set(verify_gate_args --max-vgpr 40)
            if(name STREQUAL "vj_ds41_verify_router_top6_136")
                set(verify_gate_args --max-vgpr 28 --max-lds 0 --no-barriers-or-atomics)
            elseif(name STREQUAL "vj_ds41_verify_hc_boundary_m")
                # One ELF for M=2..6 must meet the stricter M<=4 LDS limit.
                list(APPEND verify_gate_args --max-lds 12288)
            endif()
            list(APPEND extra_deps "${strict_gate}" "${verify_abi}" "${module_dir}/vj_ds41_hc_mega.hpp"
                                   "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${verify_gate_args}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${verify_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_flat_(hc|chain|rms)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(flat_map "${module_dir}/vj_ds41_verify_flat.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${flat_map}" "${module_dir}/vj_ds41_verify_flat.hpp"
                 "${module_dir}/vj_ds41_verify_macro_chain6_flat.hpp" "${module_dir}/vj_ds41_verify_pmc.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${flat_map}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --audit
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_micro_batch")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(micro_abi "${module_dir}/vj_ds41_verify_micro_batch.hpp")
            list(APPEND extra_deps "${strict_gate}" "${micro_abi}" "${module_dir}/vj_ds41_rms_quant.hip"
                                   "${module_dir}/vj_ds41_spec_abi.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --no-atomics
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${micro_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_router_(logits|top6)_v2$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(router_abi "${module_dir}/vj_ds41_verify_router_v2.hpp")
            list(APPEND extra_deps "${strict_gate}" "${router_abi}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --no-atomics
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${router_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_router_(logits|top6)_v3$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(router_abi "${module_dir}/vj_ds41_verify_router_v3.hpp")
            list(APPEND extra_deps "${strict_gate}" "${router_abi}" "${module_dir}/vj_ds41_verify_router_v2.hpp"
                 "${module_dir}/vj_router_math.h")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --no-atomics
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${router_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_head_batch_m[46]$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(head_abi "${module_dir}/vj_ds41_head_batch.hpp")
            set(head_lds 15872)
            if(name STREQUAL "vj_ds41_head_batch_m4")
                set(head_lds 12288)
            endif()
            list(APPEND extra_deps "${strict_gate}" "${head_abi}" "${module_dir}/vj_ds41_head.hip"
                 "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 44 --max-lds ${head_lds}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${head_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_head_sl_m(1|4|6|12)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(head_sl_abi "${module_dir}/vj_ds41_head_shortlist.abi")
            list(APPEND extra_deps "${strict_gate}" "${head_sl_abi}" "${module_dir}/vj_ds41_head_shortlist.hpp"
                 "${module_dir}/vj_ds41_head_shortlist.hip" "${module_dir}/vj_ds41_head_batch.hpp"
                 "${module_dir}/vj_ds41_head.hip" "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 8192
                 --kernarg-map "${head_sl_abi}" --src "${module_dir}/vj_ds41_head_shortlist.hip" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --audit --require-audit-pass
                 --src "${module_dir}/vj_ds41_head_shortlist.hip" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_router_onepass")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(onepass_abi "${module_dir}/vj_ds41_verify_router_onepass.hpp")
            set(router_dpp "${module_dir}/vj_ds41_router_dpp.hip")
            list(APPEND extra_deps "${strict_gate}" "${onepass_abi}" "${router_dpp}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${onepass_abi}"
                 --src "${router_dpp}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_(hc_mix_collapse_m|hc_pre_stream|hc_mix_super|hc_pre_super|seed|idx_m)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(idx_abi "${module_dir}/vj_ds41_verify_hc_idx.abi")
            set(idx_limits --max-vgpr 40 --max-lds 24576)
            if(name STREQUAL "vj_ds41_verify_hc_pre_stream")
                set(idx_limits --max-vgpr 32 --max-lds 12287)
            elseif(name STREQUAL "vj_ds41_verify_hc_mix_collapse_m")
                set(idx_limits --max-vgpr 40 --max-lds 12287)
            elseif(name MATCHES "_super$")
                set(idx_limits --max-vgpr 48 --max-lds 12287 --src "${module_dir}/vj_ds41_verify_hc_combined.hiph")
            elseif(name STREQUAL "vj_ds41_verify_seed")
                set(idx_limits --max-vgpr 40 --max-lds 0 --no-atomics --src "${module_dir}/vj_ds41_verify_seed.hip")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${idx_abi}" "${module_dir}/vj_ds41_verify_idx.hpp"
                 "${module_dir}/vj_ds41_verify_seed.hpp"
                 "${module_dir}/vj_ds41_verify_hc_combined.hiph" "${module_dir}/vj_ds41_verify_ar_post_split.hpp"
                 "${module_dir}/vj_ds41_verify_batch_boundary.hpp" "${module_dir}/vj_ds41_hc_math.hpp" "${module_dir}/vj_ds41_fused_math.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" ${idx_limits}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${idx_abi}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_compact")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(compact_abi "${module_dir}/vj_ds41_verify_compact.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${compact_abi}" "${module_dir}/vj_ds41_verify_compact.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_v5.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_batch_boundary.hpp"
                 "${module_dir}/vj_ds41_fused_math.hpp" "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --only-global-atomic-or --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${compact_abi}"
                 --src "${module_dir}/vj_ds41_verify_ar_post_v5.hip" --src "${module_dir}/vj_ds41_verify_ar_post_v5.hpp"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_trunk_sol(4|12)?$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(trunk_abi "${module_dir}/vj_ds41_verify_trunk_sol.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${trunk_abi}" "${module_dir}/vj_ds41_verify_short.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_dense_v5_m12.hip"
                 "${module_dir}/vj_ds41_verify_dense_v3.hip" "${module_dir}/vj_ds41_rms_quant.hip"
                 "${module_dir}/vj_ds41_verify_micro_batch.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${trunk_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_dense_trunk_fused")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(dt_abi "${module_dir}/vj_ds41_verify_dense_trunk_fused.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${dt_abi}" "${module_dir}/vj_ds41_verify_dense_trunk_fused.hpp"
                 "${module_dir}/vj_ds41_verify_woa_quant_m12.hiph" "${module_dir}/vj_ds41_verify_short.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_dense_v3.hip"
                 "${module_dir}/vj_ds41_rms_quant.hip" "${module_dir}/vj_ds41_verify_micro_batch.hpp"
                 "${module_dir}/vj_ds41_verify_sol_v2.hpp" "${module_dir}/vj_ds41_trunk_gemv_b.hip"
                 "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp" "${module_dir}/vj_ds41_verify_m.hip")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 26112
                 --kernarg-map "${dt_abi}" --require-abi-set
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>"
                 --src "${module_dir}/vj_ds41_verify_dense_trunk_fused.hpp"
                 --src "${module_dir}/vj_ds41_verify_woa_quant_m12.hiph"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_trunk_mega_(pre|post)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(tm_abi "${module_dir}/${name}.kernargs")
            set(tm_size "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_mega_text.py")
            set(tm_sources)
            foreach(dep IN ITEMS verify_trunk_mega.hpp verify_short.hpp verify_sol_v2.hpp verify_down_v3.hpp
                    verify_dense_v3.hip verify_dense_v3.hpp verify_dense_v2.hpp verify_micro_batch.hpp
                    spec_abi.hpp trunk_gemv_b.hip dual_qkv_rms.hpp rms_quant.hip)
                list(APPEND tm_sources --src "${module_dir}/vj_ds41_${dep}")
                list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}")
            endforeach()
            if(name STREQUAL "vj_ds41_verify_trunk_mega_pre")
                list(APPEND tm_sources --src "${module_dir}/vj_ds41_verify_dense_pair.hip")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_dense_pair.hip")
            else()
                # The post tile now includes the V5 release/poll/acquire body.
                foreach(dep IN ITEMS verify_ar_post_v5.hip verify_ar_post_v5.hpp verify_ar_post_split.hpp verify_batch_boundary.hpp
                        hc_mega.hpp fused_math.hpp router_dpp.hip verify_router_v2.hpp verify_wob_ar_v6.hpp)
                    list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}")
                endforeach()
                list(APPEND extra_deps "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${tm_abi}" "${tm_size}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${tm_abi}" --require-abi-set
                 ${tm_sources} --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${tm_size}" "${hsaco_out}" "${name}")
        endif()
        if(name STREQUAL "vj_ds41_verify_bar0_ar_overlap")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(ov_abi "${module_dir}/vj_ds41_verify_bar0_ar_overlap.kernargs")
            set(ov_sources)
            foreach(dep IN ITEMS verify_trunk_mega.hpp verify_short.hpp verify_sol_v2.hpp verify_down_v3.hpp
                    verify_dense_v3.hip verify_dense_v3.hpp verify_dense_v2.hpp verify_micro_batch.hpp
                    spec_abi.hpp trunk_gemv_b.hip verify_wob_ar_v6.hpp verify_ar_post_v5.hip
                    verify_ar_post_v5.hpp verify_ar_post_split.hpp verify_batch_boundary.hpp hc_mega.hpp
                    fused_math.hpp bar0_ar_overlap_abi.hpp bar0_ar_overlap.hpp)
                list(APPEND extra_deps "${module_dir}/vj_ds41_${dep}")
                list(APPEND ov_sources --src "${module_dir}/vj_ds41_${dep}")
            endforeach()
            list(APPEND extra_deps "${strict_gate}" "${ov_abi}" "${module_dir}/vj_bar0_direct_push.hiph"
                 "${module_dir}/vj_vm_ar.hpp")
            # The audit is diagnostic here: like the stock vj_ds41_verify_ar_post_v5 (x4/wait 0.46) and
            # vj_ds41_fitq_w4_combine (1.00) collectives, the epilogue kernels are latency-bound and below
            # the 2.5 streaming x4/vmcnt(0) MLP floor; DRAIN=OK and HAZ=0 are required and verified.
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --only-global-atomic-or --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${ov_abi}"
                 --require-abi-set ${ov_sources} --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_ep3_alltoall")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(ep3_abi "${module_dir}/vj_ds41_ep3_alltoall.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${ep3_abi}" "${CMAKE_CURRENT_SOURCE_DIR}/core/ds41_ep3_moe.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 4096
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${ep3_abi}" --require-abi-set
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_kapatch")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(kp_abi "${module_dir}/vj_ds41_kapatch.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${kp_abi}" "${module_dir}/vj_ds41_kapatch_abi.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 0
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${kp_abi}" --require-abi-set
                 --no-atomics --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_m2_sol")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(sol_abi "${module_dir}/${name}.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${sol_abi}" "${module_dir}/vj_ds41_verify_short.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v3.hip" "${module_dir}/vj_ds41_rms_quant.hip"
                 "${module_dir}/vj_ds41_verify_micro_batch.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${sol_abi}" --src "${module_dir}/${name}.hip" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_short(_rq)?$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(short_abi "${module_dir}/vj_ds41_verify_short.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${short_abi}" "${module_dir}/vj_ds41_verify_short.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_rms_quant.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_v5.hip" "${module_dir}/vj_ds41_verify_micro_batch.hpp"
                 "${module_dir}/vj_ds41_verify_hc_collapse_v2.hip" "${module_dir}/vj_ds41_verify_combine_rq.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${short_abi}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_combine_rq")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(rq_abi "${module_dir}/vj_ds41_verify_combine_rq.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${rq_abi}" "${module_dir}/vj_ds41_verify_combine_rq.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_v5.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hpp"
                 "${module_dir}/vj_ds41_verify_hc_collapse_v2.hip" "${module_dir}/vj_ds41_verify_hc_split_m.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_batch_boundary.hpp"
                 "${module_dir}/vj_ds41_fused_math.hpp" "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${rq_abi}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_(wob_ar_v6|woa_quant)_m1$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(m1_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(m1_abi "${module_dir}/vj_ds41_verify_m1_fusions.abi")
            list(APPEND extra_deps "${m1_gate}" "${m1_abi}" "${module_dir}/vj_ds41_verify_ultra_wob_ar.hip"
                 "${module_dir}/vj_ds41_verify_wob_ar_v6.hpp" "${module_dir}/vj_ds41_verify_woa_quant.hip"
                 "${module_dir}/vj_ds41_verify_woa_quant.hpp" "${module_dir}/vj_ds41_verify_woa_v3.hip"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hip")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${m1_gate}" --max-vgpr 40 --max-lds 12288
                 --kernarg-map "${m1_abi}" --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_wob_ar_(v6(_i8)?|v7_m(4|6|12))$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(war_audit)
            set(war_abi "${module_dir}/vj_ds41_verify_wob_ar_v6.kernargs")
            set(war_lds 12288)
            set(war_require)
            set(war_srcs)
            if(name MATCHES "_v7_m")
                set(war_abi "${module_dir}/vj_ds41_verify_wob_ar_v7.kernargs")
                set(war_audit --require-audit-pass)
            elseif(name STREQUAL "vj_ds41_verify_wob_ar_v6_i8")
                set(war_abi "${module_dir}/vj_ds41_verify_wob_ar_v6_i8.kernargs")
                set(war_lds 8192)
                set(war_require --require-abi-set)
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_wob_ar_v6_i8.hip"
                     "${module_dir}/vj_ds41_verify_wob_ar_v6_i8.hpp" "${module_dir}/vj_ds41_verify_ar_post_v5_i8.hpp")
                set(war_srcs --src "${module_dir}/vj_ds41_verify_wob_ar_v6_i8.hpp"
                     --src "${module_dir}/vj_ds41_verify_ar_post_v5_i8.hpp")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${war_abi}" "${module_dir}/vj_ds41_verify_wob_ar_v6.hpp"
                 "${module_dir}/vj_ds41_verify_ar_post_v5.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_dense_v3.hip"
                 "${module_dir}/vj_ds41_verify_sol_v2.hpp" "${module_dir}/vj_ds41_trunk_gemv_b.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_batch_boundary.hpp"
                 "${module_dir}/vj_ds41_fused_math.hpp" "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds ${war_lds}
                 --only-global-atomic-or --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" ${war_require} --kernarg-map "${war_abi}"
                 --src "${module_dir}/vj_ds41_verify_wob_ar_v6.hpp" --src "${module_dir}/vj_ds41_verify_ar_post_v5.hip"
                 --src "${module_dir}/vj_ds41_verify_ar_post_v5.hpp" ${war_srcs}
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit ${war_audit} "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_wob_moe_m(4|6|12)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(wmo_abi "${module_dir}/vj_ds41_verify_wob_moe.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${wmo_abi}" "${module_dir}/vj_ds41_verify_wob_moe.hpp"
                 "${module_dir}/vj_ds41_verify_wob_ar_v6.hip" "${module_dir}/vj_ds41_verify_wob_ar_v6.hpp"
                 "${module_dir}/vj_ds41_verify_hc_split_m.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hip"
                 "${module_dir}/vj_ds41_verify_ar_post_v5.hpp" "${module_dir}/vj_ds41_verify_ar_post_split.hpp"
                 "${module_dir}/vj_ds41_verify_dense_v5.hip" "${module_dir}/vj_ds41_verify_dense_v3.hip"
                 "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --max-lds 12288
                 --only-global-atomic-or --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${wmo_abi}"
                 --src "${module_dir}/vj_ds41_verify_wob_ar_v6.hip" --src "${module_dir}/vj_ds41_verify_ar_post_v5.hip"
                 --src "${module_dir}/vj_ds41_verify_hc_split_m.hip" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_verify_woa_quant")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(mega_abi "${module_dir}/vj_ds41_verify_woa_quant.kernargs")
            list(APPEND extra_deps "${strict_gate}" "${mega_abi}" "${module_dir}/vj_ds41_verify_woa_quant.hpp"
                 "${module_dir}/vj_ds41_verify_woa_v3.hip" "${module_dir}/vj_ds41_verify_gu_woa_v3.hpp"
                 "${module_dir}/vj_ds41_verify_m.hip" "${module_dir}/vj_ds41_verify_dense_v5.hip"
                 "${module_dir}/vj_ds41_verify_dense_v3.hip" "${module_dir}/vj_ds41_verify_sol_v2.hpp"
                 "${module_dir}/vj_ds41_trunk_gemv_b.hip")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds 12288
                 --no-atomics --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${mega_abi}"
                 --src "${module_dir}/vj_ds41_verify_woa_quant.hpp" --src "${module_dir}/vj_ds41_verify_woa_v3.hip"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_(ar_post_m(_v[234])?|ar_post_v5(_i8)?|hc_mix_m|hc_collapse_m)$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(split_abi "${module_dir}/vj_ds41_verify_ar_post_split.hpp")
            set(split_lds 12288)
            set(split_vgpr 40)
            set(split_sources --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            if(name STREQUAL "vj_ds41_verify_ar_post_m_v3" OR name STREQUAL "vj_ds41_verify_ar_post_m_v4")
                set(split_vgpr 32)
            endif()
            if(name MATCHES "^vj_ds41_verify_ar_post_m")
                set(split_lds 256)
            elseif(name STREQUAL "vj_ds41_verify_ar_post_v5")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_ar_post_v5.hpp")
                list(APPEND split_sources --src "${module_dir}/vj_ds41_verify_ar_post_v5.hpp")
            elseif(name STREQUAL "vj_ds41_verify_ar_post_v5_i8")
                set(split_vgpr 48)
                set(split_abi "${module_dir}/vj_ds41_verify_ar_post_v5_i8.kernargs")
                list(APPEND extra_deps "${module_dir}/vj_ds41_verify_ar_post_split.hpp" "${module_dir}/vj_ds41_verify_ar_post_v5.hip" "${module_dir}/vj_ds41_verify_ar_post_v5.hpp" "${module_dir}/vj_ds41_verify_ar_post_v5_i8.hpp")
                list(APPEND split_sources --src "${module_dir}/vj_ds41_verify_ar_post_v5.hip" --src "${module_dir}/vj_ds41_verify_ar_post_v5.hpp" --src "${module_dir}/vj_ds41_verify_ar_post_v5_i8.hpp")
            endif()

            list(APPEND extra_deps "${strict_gate}" "${split_abi}" "${module_dir}/vj_ds41_verify_batch_boundary.hpp"
                 "${module_dir}/vj_ds41_hc_mega.hpp" "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_ds41_hc_math.hpp"
                 "${module_dir}/vj_ds41_fused_math.hpp" "${module_dir}/vj_bar0_direct_push.hiph" "${module_dir}/vj_vm_ar.hpp")
            set(split_atomics --no-atomics)
            if(name MATCHES "^vj_ds41_verify_ar_post_v5(_i8)?$")
                set(split_atomics --only-global-atomic-or)
            endif()
            set(split_abi_flag --abi-header "${split_abi}")
            if(name STREQUAL "vj_ds41_verify_ar_post_v5_i8")
                set(split_abi_flag --kernarg-map "${split_abi}" --require-abi-set)
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr ${split_vgpr} --max-lds ${split_lds}
                 ${split_atomics} --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" ${split_abi_flag}
                 ${split_sources} "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_csa_mshared_m[46]$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(attn_abi "${module_dir}/vj_ds41_verify_attn_abi.hpp")
            set(csa_common "${module_dir}/vj_ds41_csa_common.hpp")
            set(csa_mshared "${module_dir}/vj_ds41_verify_csa_mshared.hpp")
            set(mshared_lds 16099)
            if(name STREQUAL "vj_ds41_verify_csa_mshared_m4")
                set(mshared_lds 12288)
            endif()
            list(APPEND extra_deps "${strict_gate}" "${attn_abi}" "${csa_common}" "${csa_mshared}"
                 "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_ds41_fused_math.hpp")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40 --max-lds ${mshared_lds}
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${attn_abi}"
                 --src "${csa_common}" --src "${csa_mshared}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_csa_attn_ultra" OR name STREQUAL "vj_mla_olora_w4_ultra" OR name STREQUAL "vj_mla_olora_w4_v2")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(ultra_body "${module_dir}/${name}.hiph")
            list(APPEND extra_deps "${strict_gate}" "${ultra_body}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --src "${ultra_body}"
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ds41_csa_fast")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(csa_body "${module_dir}/vj_ds41_csa_attn_ultra.hiph")
            set(csa_abi "${module_dir}/vj_ds41_spec_abi.hpp")
            list(APPEND extra_deps "${strict_gate}" "${csa_body}")
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 48 --no-atomics
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${csa_abi}"
                 --src "${csa_body}" --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(src_stem STREQUAL "vj_ds41_csa")
            set(attn_abi "${module_dir}/vj_ds41_verify_attn_abi.hpp")
            set(csa_wave "${module_dir}/vj_ds41_csa_attn_ultra_wave.hiph")
            list(APPEND extra_deps "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_ds41_csa_common.hpp"
                                   "${module_dir}/vj_mla_attn_abi.hpp" "${module_dir}/vj_mla_attn_common.hpp" "${csa_wave}")
            list(APPEND extra_deps "${module_dir}/vj_ds41_verify_csa_reduce_body.hiph" "${module_dir}/vj_ds41_verify_tree.hpp")
            if(name MATCHES "^vj_ds41_verify_(rope_ring|csa_attn|csa_splitkv)_m$")
                find_program(VEGAJET_PYTHON3 python3 REQUIRED)
                set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
                set(rope_body "${module_dir}/vj_ds41_verify_rope_ring_m.hiph")
                set(ring_body "${module_dir}/vj_ds41_rope_ring_device.hpp")
                set(csa_body "${module_dir}/vj_ds41_verify_csa_attn_m.hiph")
                list(APPEND extra_deps "${strict_gate}" "${attn_abi}" "${rope_body}" "${ring_body}" "${csa_body}")
                list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                     --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${attn_abi}" --no-atomics
                     --src "${rope_body}" --src "${ring_body}" --src "${csa_body}" --src "${csa_wave}"
                     --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
            endif()
        endif()
        if(name MATCHES "^vj_ds41_verify_slot_(attn|rope|idx|idx_select)_m$")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(slot_abi "${module_dir}/${name}.abi")
            set(slot_common "${module_dir}/vj_ds41_csa.hip" "${module_dir}/vj_ds41_csa_common.hpp"
                            "${module_dir}/vj_ds41_spec_abi.hpp" "${module_dir}/vj_mla_attn_abi.hpp"
                            "${module_dir}/vj_mla_attn_common.hpp" "${module_dir}/vj_ds41_slot_batch.hpp"
                            "${module_dir}/vj_ds41_verify_attn_abi.hpp" "${module_dir}/vj_ds41_verify_idx.hpp")
            if(name STREQUAL "vj_ds41_verify_slot_attn_m")
                list(APPEND slot_common "${module_dir}/vj_ds41_csa_attn_ultra_wave.hiph"
                                        "${module_dir}/vj_ds41_verify_csa_attn_m.hiph"
                                        "${module_dir}/vj_ds41_verify_csa_reduce_body.hiph"
                                        "${module_dir}/vj_ds41_verify_tree.hpp")
            else()
                list(APPEND slot_common "${module_dir}/vj_ds41_ikey_mx4.hip")
            endif()
            list(APPEND extra_deps "${strict_gate}" "${slot_abi}" ${slot_common})
            set(slot_srcs --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            foreach(f IN LISTS slot_common)
                if(f MATCHES "\\.hip(h)?$")
                    list(APPEND slot_srcs --src "${f}")
                endif()
            endforeach()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --kernarg-map "${slot_abi}" --require-abi-set
                 ${slot_srcs} "${hsaco_out}"
                 COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" "${hsaco_out}")
        endif()
        if(name MATCHES "^vj_ds41_verify_tree(_idx|_select|_mx4)?_m$")
            # W87 lane 4 tree twins: same sources as vj_ds41_csa.hip parts 6/7 plus the tree addressing.
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            set(strict_gate "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py")
            set(tree_abi "${module_dir}/vj_ds41_verify_tree.hpp")
            set(tree_srcs "${module_dir}/vj_ds41_csa.hip" "${module_dir}/vj_ds41_verify_csa_attn_m.hiph"
                          "${module_dir}/vj_ds41_csa_common.hpp" "${module_dir}/vj_ds41_spec_abi.hpp"
                          "${module_dir}/vj_mla_attn_abi.hpp"
                          "${module_dir}/vj_ds41_verify_csa_reduce_body.hiph" "${module_dir}/vj_ds41_verify_rope_ring_m.hiph"
                          "${module_dir}/vj_ds41_rope_ring_device.hpp" "${module_dir}/vj_ds41_verify_tree_idx.hiph"
                          "${module_dir}/vj_ds41_csa_attn_ultra_wave.hiph" "${module_dir}/vj_ds41_verify_attn_abi.hpp"
                          "${module_dir}/vj_ds41_verify_idx.hpp" "${tree_abi}")
            if(name STREQUAL "vj_ds41_verify_tree_mx4_m")
                set(tree_srcs "${module_dir}/vj_ds41_ikey_mx4.hip" "${module_dir}/vj_ds41_csa_common.hpp"
                              "${module_dir}/vj_ds41_verify_idx.hpp" "${module_dir}/vj_ds41_verify_attn_abi.hpp" "${tree_abi}")
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --audit --require-audit-pass "${hsaco_out}")
            # Part 6 defines VJMLA_NO_LEGACY_ASM before including the MLA helpers.
            # Track the dependency separately from the unpreprocessed source scan.
            list(APPEND extra_deps "${strict_gate}" "${module_dir}/vj_mla_attn_common.hpp" ${tree_srcs})
            set(tree_src_args "")
            foreach(f IN LISTS tree_srcs)
                list(APPEND tree_src_args --src "${f}")
            endforeach()
            # The select twin is the unchanged scalar radix-select body: same class as vj_ds41_idx_select_fast_m.
            if(name STREQUAL "vj_ds41_verify_tree_select_m")
                set(tree_atomics "")
            else()
                set(tree_atomics --no-atomics)
            endif()
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}" "${strict_gate}" --max-vgpr 40
                 --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --abi-header "${tree_abi}"
                 --abi-header "${module_dir}/vj_ds41_verify_attn_abi.hpp" ${tree_atomics} ${tree_src_args}
                 --src "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" "${hsaco_out}")
        endif()
        if(name STREQUAL "vj_ornith_mega")
            find_program(VEGAJET_PYTHON3 python3 REQUIRED)
            list(APPEND extra_gates COMMAND "${VEGAJET_PYTHON3}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_mega_text.py" "${hsaco_out}")
            list(APPEND extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_mega_text.py")
        endif()
        set(receipt "${CMAKE_BINARY_DIR}/hsaco-receipts/${name}.txt")
        set(receipt_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hsaco_receipt.cmake")
        add_custom_command(
            OUTPUT "${hsaco_out}" "${receipt}"
            COMMAND "${CMAKE_COMMAND}" -E rm -f "${receipt}"
            # -fuse-cuid=none: no per-path __hip_cuid_<hash> symbol, so identical sources give byte-identical code
            # objects in every worktree (reproducible artifacts; code-object diffs show only real changes).
            COMMAND "${VEGAJET_HIPCC}" --genco --offload-arch=${VEGAJET_GFX_ARCH} -O3 -fuse-cuid=none
                    -I "${CMAKE_CURRENT_SOURCE_DIR}"
                    ${extra_flags}
                    -o "${bundle_out}" "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}"
            COMMAND "${VEGAJET_OFFLOAD_BUNDLER}" --type=o
                    "--targets=hipv4-amdgcn-amd-amdhsa--${VEGAJET_GFX_ARCH}"
                    "--input=${bundle_out}" "--output=${hsaco_out}" --unbundle
            COMMAND vj_hsaco_gate "${hsaco_out}"
            COMMAND vj_isa_scan "${hsaco_out}"
            ${extra_gates}
            COMMAND "${CMAKE_COMMAND}" "-DOBJECT=${hsaco_out}" "-DRECEIPT=${receipt}" -P "${receipt_script}"
            DEPENDS "${receipt_script}" ${extra_deps} "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" ${VEGAJET_HSACO_COMMON_DEPS} vj_hsaco_gate vj_isa_scan
            COMMENT "Building gated (0 B spill, VGPR, code size, ISA scan) ${VEGAJET_GFX_ARCH} code object ${name}.hsaco"
            VERBATIM
        )
        add_custom_target(hsaco_${name} ALL DEPENDS "${hsaco_out}" "${receipt}")
        add_custom_target(${name}_hsaco DEPENDS "${hsaco_out}")
        list(APPEND VEGAJET_HSACO_TARGETS hsaco_${name})
        set(VEGAJET_HSACO_TARGETS "${VEGAJET_HSACO_TARGETS}" PARENT_SCOPE)
    endfunction()

    # Every code object is registered once, in cmake/hsaco_manifest.cmake (names, order, sources, flags, optional
    # families); the upstream-clang job (cmake/lanes/vj212.cmake) reads the same manifest. Lane files no longer call
    # vj_add_hsaco(), so the aggregate below is created after the complete set exists and depends on all of it.
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/hsaco_manifest.cmake")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/hsaco-receipts")
    set(vj_registered_outputs "")
    vj_hsaco_names(VEGAJET_HSACO_MANIFEST_NAMES)
    foreach(vj_hsaco_name IN LISTS VEGAJET_HSACO_MANIFEST_NAMES)
        vj_hsaco_load(${vj_hsaco_name} vj_hsaco)
        vj_hsaco_present(${vj_hsaco_name} "${CMAKE_CURRENT_SOURCE_DIR}" vj_hsaco_present_ok)
        if(vj_hsaco_present_ok)
            vj_add_hsaco(${vj_hsaco_name} ${vj_hsaco_SRC} ${vj_hsaco_FLAGS})
            string(APPEND vj_registered_outputs "${vj_hsaco_name}.hsaco\n")
        elseif(vj_hsaco_MISSING_MESSAGE)
            message(WARNING "${vj_hsaco_MISSING_MESSAGE}")
        endif()
    endforeach()
    # Check the whole rescue ABI even on an incremental build with externally
    # restored HSACOs. One matching sibling per file doesn't certify the bundle.
    set(rescue_objects "")
    set(rescue_targets "")
    foreach(obj IN ITEMS vj_ds41_verify_tree_m vj_ds41_verify_tree_idx_m vj_ds41_verify_tree_select_m
                         vj_ds41_verify_tree_mx4_m vj_dspark_markov_tree)
        list(APPEND rescue_objects "${VEGAJET_HSACO_DIR}/${obj}.hsaco")
        list(APPEND rescue_targets hsaco_${obj})
    endforeach()
    add_custom_target(vj_ds41_prose_rescue
        COMMAND "${VEGAJET_PYTHON3}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_strict_gate.py"
                --gate-bin-dir "$<TARGET_FILE_DIR:vj_isa_scan>" --max-vgpr 40 --require-abi-set
                --abi-header "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_ds41_verify_tree.hpp"
                --kernarg-map "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels/vj_dspark_markov_tree.kernargs"
                ${rescue_objects}
        DEPENDS ${rescue_targets} VERBATIM)
    add_custom_target(vegajet_hsacos DEPENDS ${VEGAJET_HSACO_TARGETS} vj_ds41_prose_rescue)
    # The VEGAJET_DENSE_W4=1 entry points (vj_ling_ffn_pre_gu_w4_*) ship inside vj_ling_ffn_pre_gu.hsaco;
    # keep an explicit hsaco_vj_ling_ffn_pre_gu_w4 target that also emits the same object under the _w4 name.
    if(TARGET hsaco_vj_ling_ffn_pre_gu AND NOT TARGET hsaco_vj_ling_ffn_pre_gu_w4)
        set(vj_ffn_pre_gu_hsaco "${VEGAJET_HSACO_DIR}/vj_ling_ffn_pre_gu.hsaco")
        set(vj_ffn_pre_gu_w4_hsaco "${VEGAJET_HSACO_DIR}/vj_ling_ffn_pre_gu_w4.hsaco")
        string(APPEND vj_registered_outputs "vj_ling_ffn_pre_gu_w4.hsaco\n")
        set(w4_receipt "${CMAKE_BINARY_DIR}/hsaco-receipts/vj_ling_ffn_pre_gu_w4.txt")
        add_custom_command(OUTPUT "${vj_ffn_pre_gu_w4_hsaco}" "${w4_receipt}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${vj_ffn_pre_gu_hsaco}" "${vj_ffn_pre_gu_w4_hsaco}"
            COMMAND ${CMAKE_COMMAND} "-DOBJECT=${vj_ffn_pre_gu_w4_hsaco}" "-DRECEIPT=${w4_receipt}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hsaco_receipt.cmake"
            DEPENDS "${vj_ffn_pre_gu_hsaco}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hsaco_receipt.cmake"
            COMMENT "Emitting the vj_ling_ffn_pre_gu_w4.hsaco alias of vj_ling_ffn_pre_gu.hsaco"
            VERBATIM)
        add_custom_target(hsaco_vj_ling_ffn_pre_gu_w4 DEPENDS "${vj_ffn_pre_gu_w4_hsaco}" "${w4_receipt}")
    endif()
    file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/hsaco-registry.txt" CONTENT "${vj_registered_outputs}" @ONLY)
endif()

set(VEGAJET_MODEL_SOURCES
    models/registry.cpp
    models/builtin_models.cpp
    models/qwen4exp/qwen4exp_model.cpp
    models/ornith/ornith_loader.cpp
    models/ornith/ornith_runner.cpp
    models/ornith/ornith_gpu.cpp
    models/ornith/ornith_treewy.cpp
    models/model_blueprints.cpp
)

add_library(vegajet_models STATIC ${VEGAJET_MODEL_SOURCES})
target_sources(vegajet_models PRIVATE agent/MODEL_TEMPLATE/declarative_model.cpp)
target_include_directories(vegajet_models PUBLIC agent/MODEL_TEMPLATE)
target_link_libraries(vegajet_models PUBLIC vegajet_core)
target_compile_options(vegajet_models PRIVATE ${VJ_WARN})

# `vegajet serve` (+ the CLI-wide --gpu option) as a library so tests can link it.
add_library(vegajet_cli STATIC cli/serve_cmd.cpp)
target_link_libraries(vegajet_cli PUBLIC vegajet_core vegajet_models Threads::Threads)
target_compile_options(vegajet_cli PRIVATE ${VJ_WARN})

add_executable(vegajet
    cli/main.cpp
    cli/inspect.cpp
    cli/bench.cpp
    cli/soak.cpp
)
target_link_libraries(vegajet PRIVATE vegajet_cli vegajet_models Threads::Threads)
target_compile_options(vegajet PRIVATE ${VJ_WARN})
if(NOT VEGAJET_CPU_ONLY)
    # hsaco_* targets already have ALL, so `cmake --build` builds all code objects while
    # `--target vegajet` links C++ edits in seconds without cascading 246 HSACO rebuilds.
endif()

# ---- tests -------------------------------------------------------------------------------------
enable_testing()

function(vj_test name)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE vegajet_models vegajet_core vegajet_models Threads::Threads)
    target_compile_options(${name} PRIVATE ${VJ_WARN})
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 600)
endfunction()

vj_test(test_m5n_spec)
vj_test(test_m5n_request)
vj_test(test_m5n_lanes)
vj_test(test_m5n_heat)
set_target_properties(test_m5n_spec test_m5n_lanes PROPERTIES CXX_STANDARD 20)
vj_test(test_rig_safety_armor_cpu)
vj_test(test_ds41_engram_overlay_cpu)
vj_test(test_m5n_gdp_reference)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Isolated real HIP-source CPU regressions (no ROCm or device needed).
    foreach(test_name IN ITEMS test_q4_tg_index test_q4_tg_conv test_q4_prompt_readout test_card_memory)
        add_executable(${test_name} tests/${test_name}.cpp)
        target_include_directories(${test_name} PRIVATE ${PROJECT_SOURCE_DIR})
        set_target_properties(${test_name} PROPERTIES CXX_STANDARD 20)
        target_compile_options(${test_name} PRIVATE -ffp-contract=off)
        add_test(NAME ${test_name} COMMAND ${test_name})
        set_tests_properties(${test_name} PROPERTIES TIMEOUT 240)
    endforeach()
    # libcrypto is a dependency of the standalone synthetic tool only.
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if(TARGET OpenSSL::Crypto)
        add_executable(test_q4_tg_synthetic tests/test_q4_tg_synthetic.cpp
                       core/bpe_tokenizer.cpp core/pretok_families.cpp core/tool_call_parser.cpp)
        target_include_directories(test_q4_tg_synthetic PRIVATE ${PROJECT_SOURCE_DIR})
        set_target_properties(test_q4_tg_synthetic PROPERTIES CXX_STANDARD 20)
        target_link_libraries(test_q4_tg_synthetic PRIVATE OpenSSL::Crypto)
        add_test(NAME test_q4_tg_synthetic COMMAND test_q4_tg_synthetic)
    endif()
    # Runs the device source on ucontext fibers; needs _Float16 (GCC >= 13, Clang >= 15).
    vj_test(test_m5n_gdp_kernel_emu)
    target_compile_options(test_m5n_gdp_kernel_emu PRIVATE -w)
    set_target_properties(test_m5n_gdp_kernel_emu PROPERTIES CXX_STANDARD 23)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Exercise real wait/rollback logic with host rings, not VEGAJET_CPU_ONLY stubs.
    add_executable(test_forensic_timeout_snapshot_cpu tests/test_forensic_timeout_snapshot_cpu.cpp
                   core/kfd_runtime.cpp core/hsaco_bundle.cpp core/vj_engram_iouring.cpp
                   core/vj_engram_t0_prefetch.cpp core/vj_engram_prefill_cache.cpp)
    target_include_directories(test_forensic_timeout_snapshot_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(test_forensic_timeout_snapshot_cpu PRIVATE VJ_FORENSIC_HOST_RINGS=1)
    target_compile_options(test_forensic_timeout_snapshot_cpu PRIVATE ${VJ_WARN} -ffunction-sections -fdata-sections)
    target_link_options(test_forensic_timeout_snapshot_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_forensic_timeout_snapshot_cpu PRIVATE Threads::Threads)
    add_test(NAME test_forensic_timeout_snapshot_cpu COMMAND test_forensic_timeout_snapshot_cpu)
else()
    vj_test(test_forensic_timeout_snapshot_cpu)
endif()
vj_test(test_fast_prefill_suite)
vj_test(test_ds41_prefill_m256_oracle)
vj_test(test_ds41_ep3_moe_cpu)
vj_test(test_ds41_ep3_fitq_packets)
vj_test(test_ds41_kapatch_contract)
# The host oracle uses standard assert; retain every check in Release builds.
target_compile_options(test_ds41_kapatch_contract PRIVATE -UNDEBUG)
set_tests_properties(test_ds41_kapatch_contract PROPERTIES ENVIRONMENT "VJ_DS41_GPU_KAPATCH=0")
add_test(NAME test_ds41_kapatch_contract_enabled COMMAND test_ds41_kapatch_contract)
set_tests_properties(test_ds41_kapatch_contract_enabled PROPERTIES TIMEOUT 600 ENVIRONMENT "VJ_DS41_GPU_KAPATCH=1")
vj_test(test_ds41_fitq_gu_cpu)
vj_test(test_ds41_fitq_down_h128_cpu)
vj_test(test_ds41_raw_down_h128_cpu)
target_compile_options(test_ds41_raw_down_h128_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_fitq_down_h128_m_cpu)
target_compile_options(test_ds41_fitq_down_h128_m_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_raw_dynk_cpu)
vj_test(test_ds41_fitq_dynk_pack)
target_compile_options(test_ds41_raw_dynk_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_prefill_score_tiles)
target_include_directories(test_ds41_prefill_score_tiles SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels)
target_link_libraries(test_ds41_prefill_score_tiles PRIVATE vegajet_core vegajet_models Threads::Threads)
vj_test(test_ds41_prefill_trunk)
target_link_libraries(test_ds41_prefill_trunk PRIVATE vegajet_core vegajet_models Threads::Threads)
vj_test(test_ornith_mega)
vj_test(test_ornith_mega_math)
set_source_files_properties(tests/test_ornith_mega_math.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
vj_test(test_tokenizer)
vj_test(test_gguf_reader)
vj_test(test_ds41_iq1m_loader)
vj_test(test_ds41_iq1m_kernels_cpu)
vj_test(test_ds41_iq1m_dense_cpu)
vj_test(test_ds41_iq1m_runtime)
# v1.2 parser hardening (AUDIT-parsers.md): malformed GGUF / tokenizer / template inputs.
vj_test(test_parser_gguf_overflow)
vj_test(test_parser_gguf_ne)
vj_test(test_parser_gguf_tensor_count)
vj_test(test_parser_ornith_nextn)
vj_test(test_parser_ornith_div0)
vj_test(test_parser_tok_count)
vj_test(test_parser_tok_nested)
vj_test(test_parser_tpl_depth)
vj_test(test_parser_tpl_loops)
vj_test(test_quant_repacker)
# Keep synthetic fixture rounding identical to the golden inputs on FMA-capable hosts.
target_compile_options(test_quant_repacker PRIVATE -ffp-contract=off)
# ---- Universal unpacker registry + `vegajet plan --gpus N --vram G` rig estimator (core_quant_registry_plan) ----
target_sources(vegajet_core PRIVATE core/quant_registry.cpp core/rig_planner.cpp)
target_sources(vegajet PRIVATE cli/plan_rig.cpp cli/model_source.cpp)
vj_test(test_quant_registry_plan)
add_test(NAME test_quant_registry_plan_g1 COMMAND test_quant_registry_plan g1)
vj_test(test_kfd_arena_tiers)
vj_test(test_kfd_aql_fences)
target_compile_options(test_kfd_aql_fences PRIVATE -UNDEBUG)
vj_test(test_kfd_fast_replay_cpu)
target_compile_options(test_kfd_fast_replay_cpu PRIVATE -UNDEBUG)
vj_test(test_aql_ring_deadlock)
# Exercise the real queue lifecycle with host memory and mocked syscalls only.
# Isolate from vegajet_core: its CPU-only build would substitute no-op stubs.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_executable(test_kfd_queue_startup tests/test_kfd_queue_startup.cpp core/kfd_runtime.cpp core/hsaco_bundle.cpp)
    target_include_directories(test_kfd_queue_startup PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_options(test_kfd_queue_startup PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_kfd_queue_startup PRIVATE -Wl,--gc-sections,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=open)
    target_link_libraries(test_kfd_queue_startup PRIVATE Threads::Threads)
    add_test(NAME test_kfd_queue_startup COMMAND test_kfd_queue_startup)
    set_tests_properties(test_kfd_queue_startup PROPERTIES TIMEOUT 30)
    # Offline VRAM AQL ring / NC kernarg unit test: mocked KFD + wrapped syscalls only, no device node.
    add_executable(test_kfd_vram_aql_ring_cpu tests/test_kfd_vram_aql_ring_cpu.cpp core/kfd_runtime.cpp core/hsaco_bundle.cpp)
    target_include_directories(test_kfd_vram_aql_ring_cpu PRIVATE ${PROJECT_SOURCE_DIR})
    target_compile_options(test_kfd_vram_aql_ring_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_kfd_vram_aql_ring_cpu PRIVATE -Wl,--gc-sections,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=open)
    target_link_libraries(test_kfd_vram_aql_ring_cpu PRIVATE Threads::Threads)
    add_test(NAME test_kfd_vram_aql_ring_cpu COMMAND test_kfd_vram_aql_ring_cpu)
    set_tests_properties(test_kfd_vram_aql_ring_cpu PROPERTIES TIMEOUT 30)
    # Raw seed parity + real host replay on an in-memory AQL ring (no device discovery).
    add_executable(test_ds41_raw_zero_host_cpu tests/test_ds41_raw_zero_host_cpu.cpp core/kfd_runtime.cpp
                   core/hsaco_bundle.cpp core/quant_repacker.cpp core/quant_unpackers.cpp)
    target_include_directories(test_ds41_raw_zero_host_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_ds41_raw_zero_host_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off
                           -ffunction-sections -fdata-sections)
    target_link_options(test_ds41_raw_zero_host_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_ds41_raw_zero_host_cpu PRIVATE Threads::Threads)
    add_test(NAME test_ds41_raw_zero_host_cpu COMMAND test_ds41_raw_zero_host_cpu)
    set_tests_properties(test_ds41_raw_zero_host_cpu PROPERTIES TIMEOUT 30)
    # Raw M=1 fast replay: cache reuse, coalesced upload accounting, bit-exact kernargs and BAR0-only SYSTEM fences.
    add_executable(test_ds41_raw_fast_replay_cpu tests/test_ds41_raw_fast_replay_cpu.cpp core/kfd_runtime.cpp
                   core/hsaco_bundle.cpp core/quant_repacker.cpp core/quant_unpackers.cpp)
    target_include_directories(test_ds41_raw_fast_replay_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_ds41_raw_fast_replay_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off
                           -ffunction-sections -fdata-sections)
    target_link_options(test_ds41_raw_fast_replay_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_ds41_raw_fast_replay_cpu PRIVATE Threads::Threads)
    add_test(NAME test_ds41_raw_fast_replay_cpu COMMAND test_ds41_raw_fast_replay_cpu)
    set_tests_properties(test_ds41_raw_fast_replay_cpu PROPERTIES TIMEOUT 30)
    # In-memory TP3 queues exercise real group staging without opening a device.
    add_executable(test_ds41_seeded_replay_cpu tests/test_ds41_seeded_replay_cpu.cpp core/kfd_runtime.cpp
                   core/hsaco_bundle.cpp)
    target_include_directories(test_ds41_seeded_replay_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_ds41_seeded_replay_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_ds41_seeded_replay_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_ds41_seeded_replay_cpu PRIVATE Threads::Threads)
    add_test(NAME test_ds41_seeded_replay_cpu COMMAND test_ds41_seeded_replay_cpu)
    set_tests_properties(test_ds41_seeded_replay_cpu PROPERTIES TIMEOUT 30)
    add_test(NAME test_ds41_raw_dirty_words_cpu COMMAND test_ds41_raw_fast_replay_cpu)
    set_tests_properties(test_ds41_raw_dirty_words_cpu PROPERTIES TIMEOUT 30 ENVIRONMENT "VJ_AQL_DIRTY_WORD_PATCH=1")
    add_test(NAME test_ds41_verify_fast_submit_cpu COMMAND bash -o pipefail -c
             "\"$1\" --reference | \"$1\" --check" _ $<TARGET_FILE:test_ds41_raw_fast_replay_cpu>)
    set_tests_properties(test_ds41_verify_fast_submit_cpu PROPERTIES TIMEOUT 30)
    add_test(NAME test_ds41_verify_socket_submit_cpu COMMAND bash -o pipefail -c
             "\"$1\" --reference --socket | \"$1\" --check --socket" _ $<TARGET_FILE:test_ds41_raw_fast_replay_cpu>)
    set_tests_properties(test_ds41_verify_socket_submit_cpu PROPERTIES TIMEOUT 30)
    # Caching trifecta hardening: prefix KV cache (multi-turn partial hits, persistent checksummed NVMe spill across
    # restart, MTP/DSpark rollback parity after a cached restore), Engram joint host-RAM budget + zero-sync LRU-hit
    # path, AQL template region (DSpark proposal reuse=1, verify M=2..6 resident). Isolated from vegajet_core: its
    # CPU-only build substitutes no-op KFD stubs.
    add_executable(test_caching_trifecta_cpu tests/test_caching_trifecta_cpu.cpp core/kfd_runtime.cpp
                   core/hsaco_bundle.cpp core/quant_repacker.cpp core/quant_unpackers.cpp core/prefix_cache_12g.cpp
                   core/vj_engram_iouring.cpp core/vj_engram_t0_prefetch.cpp core/vj_engram_prefill_cache.cpp
                   core/vj_engram_deep_prefetch.cpp core/engram_dma.cpp
                   core/vm_ds41_engram_host.cpp core/safetensors_reader.cpp)
    target_include_directories(test_caching_trifecta_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_caching_trifecta_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_caching_trifecta_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_caching_trifecta_cpu PRIVATE Threads::Threads)
    add_test(NAME test_caching_trifecta_cpu COMMAND test_caching_trifecta_cpu)
    set_tests_properties(test_caching_trifecta_cpu PROPERTIES TIMEOUT 120)
    # W81: per-layer Engram io_uring readiness (Layer 1 await returns while Layer 14 CQEs are in
    # flight), smart ONE_SUBMIT vs staged overlap on verify, and bit-exact raw row bytes.
    add_executable(test_ds41_engram_async_split_cpu tests/test_ds41_engram_async_split.cpp
                   core/vj_engram_iouring.cpp core/vj_engram_t0_prefetch.cpp core/vj_engram_prefill_cache.cpp
                   core/vj_engram_deep_prefetch.cpp core/engram_dma.cpp
                   core/vm_ds41_engram_host.cpp core/safetensors_reader.cpp)
    target_include_directories(test_ds41_engram_async_split_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_ds41_engram_async_split_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_ds41_engram_async_split_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_ds41_engram_async_split_cpu PRIVATE Threads::Threads)
    add_test(NAME test_ds41_engram_async_split_cpu COMMAND test_ds41_engram_async_split_cpu)
    set_tests_properties(test_ds41_engram_async_split_cpu PROPERTIES TIMEOUT 60)
    # Deep multi-ticket Engram prefetch (VJ_DS41_ENGRAM_DEEP_PREFETCH=1): 4 concurrent tickets,
    # single-enter layer isolation, cross-ticket dedup, hot L1 ring, pread parity, host stock parity
    # and the double-buffered DMA pump.
    add_executable(test_ds41_engram_deep_prefetch_cpu tests/test_ds41_engram_deep_prefetch.cpp
                   core/vj_engram_iouring.cpp core/vj_engram_t0_prefetch.cpp core/vj_engram_deep_prefetch.cpp
                   core/vj_engram_prefill_cache.cpp core/engram_dma.cpp core/vm_ds41_engram_host.cpp
                   core/safetensors_reader.cpp)
    target_include_directories(test_ds41_engram_deep_prefetch_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_ds41_engram_deep_prefetch_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_ds41_engram_deep_prefetch_cpu PRIVATE -Wl,--gc-sections)
    target_link_libraries(test_ds41_engram_deep_prefetch_cpu PRIVATE Threads::Threads)
    add_test(NAME test_ds41_engram_deep_prefetch_cpu COMMAND test_ds41_engram_deep_prefetch_cpu)
    set_tests_properties(test_ds41_engram_deep_prefetch_cpu PROPERTIES TIMEOUT 120)
    # W70: VJ_AQL_RAW_BAR0_AGENT header policy (default identical, audited UC-mailbox collectives -> AGENT, fail closed).
    add_executable(test_w70_raw_bar0_agent_cpu tests/test_w70_raw_bar0_agent_cpu.cpp)
    target_include_directories(test_w70_raw_bar0_agent_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_w70_raw_bar0_agent_cpu PRIVATE ${VJ_WARN} -UNDEBUG)
    target_link_libraries(test_w70_raw_bar0_agent_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w70_raw_bar0_agent_cpu COMMAND test_w70_raw_bar0_agent_cpu)
    set_tests_properties(test_w70_raw_bar0_agent_cpu PROPERTIES TIMEOUT 30)
    # W71/W72: VJ_AQL_VERIFY_BAR0_AGENT (strict verify fence policy), BF16 zero-host seed, SKIP_IDX_SHORT verify skip.
    add_executable(test_w71_verify_bar0_agent_cpu tests/test_w71_verify_bar0_agent_cpu.cpp)
    target_include_directories(test_w71_verify_bar0_agent_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_w71_verify_bar0_agent_cpu PRIVATE ${VJ_WARN} -UNDEBUG)
    target_link_libraries(test_w71_verify_bar0_agent_cpu PRIVATE Threads::Threads)
    add_test(NAME test_w71_verify_bar0_agent_cpu COMMAND test_w71_verify_bar0_agent_cpu)
    set_tests_properties(test_w71_verify_bar0_agent_cpu PROPERTIES TIMEOUT 30)
    add_executable(test_w71_verify_seed_bf16_cpu tests/test_w71_verify_seed_bf16_cpu.cpp core/quant_repacker.cpp)
    target_include_directories(test_w71_verify_seed_bf16_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_w71_verify_seed_bf16_cpu PRIVATE ${VJ_WARN} -UNDEBUG)
    add_test(NAME test_w71_verify_seed_bf16_cpu COMMAND test_w71_verify_seed_bf16_cpu)
    set_tests_properties(test_w71_verify_seed_bf16_cpu PROPERTIES TIMEOUT 30)
    add_executable(test_w72_verify_wins_cpu tests/test_w72_verify_wins_cpu.cpp)
    target_include_directories(test_w72_verify_wins_cpu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_w72_verify_wins_cpu PRIVATE ${VJ_WARN} -UNDEBUG)
    target_link_libraries(test_w72_verify_wins_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
    add_test(NAME test_w72_verify_wins_cpu COMMAND test_w72_verify_wins_cpu)
    set_tests_properties(test_w72_verify_wins_cpu PROPERTIES TIMEOUT 30)
    # A02 Q9-v2: BO ownership registry, verified-progress UNMAP/MAP, uncertain-ownership quarantine, Q7 drain kept.
    # The test includes core/kfd_runtime.cpp itself (private state, drain flag), so no runtime source is listed here.
    add_executable(test_kfd_buffer_ownership tests/test_kfd_buffer_ownership.cpp core/offload/cpu_ring_backend.cpp
                   core/offload/cold_executor.cpp core/quant_unpackers.cpp core/quant_repacker.cpp core/hsaco_bundle.cpp)
    target_include_directories(test_kfd_buffer_ownership PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_options(test_kfd_buffer_ownership PRIVATE ${VJ_WARN} -UNDEBUG -ffunction-sections -fdata-sections)
    target_link_options(test_kfd_buffer_ownership PRIVATE
        -Wl,--gc-sections,--wrap=ioctl,--wrap=close,--wrap=mmap,--wrap=open,--wrap=munmap,--wrap=munlock)
    target_link_libraries(test_kfd_buffer_ownership PRIVATE Threads::Threads)
    add_test(NAME test_kfd_buffer_ownership COMMAND test_kfd_buffer_ownership)
    set_tests_properties(test_kfd_buffer_ownership PROPERTIES TIMEOUT 120)
endif()
vj_test(test_quant_unpackers)
vj_test(test_iq_load_cost)
vj_test(test_ornith_loader)
vj_test(test_sharder)
vj_test(test_rmsnorm_absorb)
vj_test(test_rmsnorm_absorb_tiled)
vj_test(test_rmsnorm_absorb_component)
vj_test(test_rmsnorm_absorb_engine)
set_tests_properties(test_rmsnorm_absorb_engine PROPERTIES SKIP_RETURN_CODE 77)
vj_test(test_rmsnorm_absorb_sub4_tp3)
set_tests_properties(test_rmsnorm_absorb_sub4_tp3 PROPERTIES SKIP_RETURN_CODE 77)
# Eq1 minimax bandwidth partitioning (the water-filling split, its proof and the planner wiring) and the tropical
# (max, +) argmax reduce over the 8-byte ArgmaxPair wire ABI. Both CPU only.
vj_test(test_minimax_sharder)
vj_test(test_tropical_argmax)
# Eq3 differential GDN tree: Mode B 0 ULP vs the sequential FP32 chain, Mode A < 1e-6, and the FP32-tape rollback
# negative control (CPU reference only; no device).
vj_test(test_gdn_tree_diff)
target_sources(test_gdn_tree_diff PRIVATE core/fp_oracles.cpp)
vj_test(test_gdn_vshard)
vj_test(test_raw_token_reference)
vj_test(test_top8_wg0)
vj_test(test_topology_planner)
vj_test(test_grid_planner)
vj_test(test_hsaco_gate)
# Sealed tree-WY host launch/scratch/selection reference (CPU only; no device).
vj_test(test_gdn_treewy_launch)
# Normal-engine tree-WY caller: S0 slots, conv cursor, reused norm stage, fallbacks and the
# 36-layer x 2-shard deterministic driver (CPU only; no device).
vj_test(test_gdn_treewy_engine)
# Producer part of the same pair: conv-layout -> sealed q/k/v/decay/beta/parent planes, host
# reference and the sealed WY vs sequential verifier state/output equivalence (CPU only).
vj_test(test_gdn_wire_pack)
# ---- Pre-tokenizer families + SPM, Jinja-subset chat templates, full sampler stack (core_tokenizer_samplers) ----
target_sources(vegajet_core PRIVATE core/pretok_families.cpp core/chat_template.cpp core/sampler_stack.cpp)
vj_test(test_tokenizer_samplers)
# Its 248K-vocabulary latency gate (< 150 us per token) must not share the CPU with other tests.
set_tests_properties(test_tokenizer_samplers PROPERTIES RUN_SERIAL TRUE)
vj_test(test_spec_engine)
vj_test(test_fr_spec)
vj_test(test_spec_policy)
vj_test(test_spec_governor)
vj_test(test_spec_flash_ref)
vj_test(test_hsaco_bundle)
vj_test(test_hsaco_launch_verify)
target_compile_options(test_hsaco_launch_verify PRIVATE -UNDEBUG)
vj_test(test_n09_layout_contract)
vj_test(test_dflash_host)
vj_test(test_spec_gdn_ref)
vj_test(test_gdn_batch_order)
vj_test(test_spec_gate)
target_compile_options(test_gdn_batch_order PRIVATE -ffp-contract=off)
vj_test(test_q4_dot8)
vj_test(test_ds41_verify_m)
add_executable(test_ds41_verify_dense_v2 tests/test_ds41_verify_dense_v2.cpp)
target_link_libraries(test_ds41_verify_dense_v2 PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_dense_v2 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_dense_v2 COMMAND test_ds41_verify_dense_v2)
add_test(NAME test_ds41_verify_dense_v3_schedule COMMAND test_ds41_verify_dense_v2 --v3)
add_test(NAME test_ds41_verify_dense_v4_schedule COMMAND test_ds41_verify_dense_v2 --v4)
add_executable(test_ds41_verify_dense_v3 tests/test_ds41_verify_dense_v3.cpp)
target_include_directories(test_ds41_verify_dense_v3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_dense_v3 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_dense_v3 COMMAND test_ds41_verify_dense_v3)
set_tests_properties(test_ds41_verify_dense_v3 PROPERTIES TIMEOUT 600)
vj_test(test_ds41_verify_moe_v2)
vj_test(test_ds41_verify_moe_trunc_cpu)
target_compile_options(test_ds41_verify_moe_trunc_cpu PRIVATE -ffp-contract=off)
target_compile_options(test_ds41_verify_moe_v2 PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_gu_woa_v3)
target_compile_options(test_ds41_verify_gu_woa_v3 PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_gu_v4)
target_compile_options(test_ds41_verify_gu_v4 PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_gu_v6)
vj_test(test_ds41_verify_gu_compact_cpu)
vj_test(test_ds41_q2_moe_verify_cpu)
target_compile_options(test_ds41_verify_gu_compact_cpu PRIVATE -ffp-contract=off)
target_compile_options(test_ds41_q2_moe_verify_cpu PRIVATE -ffp-contract=off)
target_compile_options(test_ds41_verify_gu_v6 PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_pmc_kill_cpu)
target_compile_options(test_ds41_verify_pmc_kill_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_lean_m2_cpu)
target_compile_options(test_ds41_verify_lean_m2_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_ultra_cpu)
target_compile_options(test_ds41_verify_ultra_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_verify_m12_cpu tests/test_ds41_verify_m12_cpu.cpp)
target_include_directories(test_ds41_verify_m12_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_m12_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_m12_cpu COMMAND test_ds41_verify_m12_cpu)
add_executable(test_ds41_verify_moe_prep_cpu tests/test_ds41_verify_moe_prep_cpu.cpp)
target_include_directories(test_ds41_verify_moe_prep_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_moe_prep_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_moe_prep_cpu COMMAND test_ds41_verify_moe_prep_cpu)
vj_test(test_ds41_verify_macro_fuse_cpu)
target_compile_options(test_ds41_verify_macro_fuse_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_verify_sol_v2_cpu tests/test_ds41_verify_sol_v2_cpu.cpp)
target_include_directories(test_ds41_verify_sol_v2_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_sol_v2_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_sol_v2_cpu COMMAND test_ds41_verify_sol_v2_cpu)
add_executable(test_ds41_verify_dense_v6_cpu tests/test_ds41_verify_dense_v6_cpu.cpp)
target_include_directories(test_ds41_verify_dense_v6_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_dense_v6_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_dense_v6_cpu COMMAND test_ds41_verify_dense_v6_cpu)
add_executable(test_ds41_flat_fuse_cpu tests/test_ds41_flat_fuse_cpu.cpp)
target_include_directories(test_ds41_flat_fuse_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_flat_fuse_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_flat_fuse_cpu COMMAND test_ds41_flat_fuse_cpu)
add_executable(test_ds41_mla_fused_fold_cpu tests/test_ds41_mla_fused_fold_cpu.cpp)
target_include_directories(test_ds41_mla_fused_fold_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_mla_fused_fold_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_mla_fused_fold_cpu COMMAND test_ds41_mla_fused_fold_cpu)
add_executable(test_ds41_mla_decode_fused_cpu tests/test_ds41_mla_decode_fused_cpu.cpp)
target_include_directories(test_ds41_mla_decode_fused_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_mla_decode_fused_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_mla_decode_fused_cpu COMMAND test_ds41_mla_decode_fused_cpu)
add_executable(test_ds41_verify_macro_chain6_cpu tests/test_ds41_verify_macro_chain6_cpu.cpp)
target_include_directories(test_ds41_verify_macro_chain6_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_macro_chain6_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_macro_chain6_cpu COMMAND test_ds41_verify_macro_chain6_cpu)
add_executable(test_ds41_verify_woa_v3_fast_cpu tests/test_ds41_verify_woa_v3_fast_cpu.cpp)
target_include_directories(test_ds41_verify_woa_v3_fast_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_woa_v3_fast_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_woa_v3_fast_cpu COMMAND test_ds41_verify_woa_v3_fast_cpu)
add_executable(test_ds41_dense_trunk_fused_cpu tests/test_ds41_dense_trunk_fused_cpu.cpp)
target_include_directories(test_ds41_dense_trunk_fused_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_dense_trunk_fused_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_dense_trunk_fused_cpu COMMAND test_ds41_dense_trunk_fused_cpu)
add_executable(test_ds41_woa_quant_m12_emu_cpu tests/test_ds41_woa_quant_m12_emu_cpu.cpp)
target_include_directories(test_ds41_woa_quant_m12_emu_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_woa_quant_m12_emu_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_woa_quant_m12_emu_cpu COMMAND test_ds41_woa_quant_m12_emu_cpu)
add_executable(test_ds41_verify_woa_pair12_cpu tests/test_ds41_verify_woa_pair12_cpu.cpp)
target_include_directories(test_ds41_verify_woa_pair12_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_woa_pair12_cpu PRIVATE ${VJ_WARN} -ffp-contract=off -Wno-unknown-pragmas)
add_test(NAME test_ds41_verify_woa_pair12_cpu COMMAND test_ds41_verify_woa_pair12_cpu)
add_executable(test_ds41_verify_woa_v4_cpu tests/test_ds41_verify_woa_v4_cpu.cpp)
target_include_directories(test_ds41_verify_woa_v4_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_woa_v4_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_woa_v4_cpu COMMAND test_ds41_verify_woa_v4_cpu)
# W87 lane 4: bit-exact top-2 tree verify vs serial M=1 (tree kernels under the CPU launch emulation).
add_executable(test_ds41_verify_tree_cpu tests/test_ds41_verify_tree_cpu.cpp)
target_include_directories(test_ds41_verify_tree_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_verify_tree_cpu PRIVATE Threads::Threads)
target_compile_options(test_ds41_verify_tree_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_verify_tree_cpu COMMAND test_ds41_verify_tree_cpu)
set_tests_properties(test_ds41_verify_tree_cpu PROPERTIES TIMEOUT 1800)
add_executable(test_ds41_verify_tree_host_cpu tests/test_ds41_verify_tree_host_cpu.cpp)
target_include_directories(test_ds41_verify_tree_host_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME test_ds41_verify_tree_host_cpu COMMAND test_ds41_verify_tree_host_cpu)
add_executable(test_engram_plan_tree_cpu tests/test_engram_plan_tree_cpu.cpp core/vj_engram_iouring.cpp)
target_include_directories(test_engram_plan_tree_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(test_engram_plan_tree_cpu PRIVATE Threads::Threads)
add_test(NAME test_engram_plan_tree_cpu COMMAND test_engram_plan_tree_cpu WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(test_ds41_verify_csa_ar_sol_cpu tests/test_ds41_verify_csa_ar_sol_cpu.cpp)
target_include_directories(test_ds41_verify_csa_ar_sol_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_verify_csa_ar_sol_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_csa_ar_sol_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_csa_ar_sol_cpu COMMAND test_ds41_verify_csa_ar_sol_cpu)
add_executable(vj_bench_verify_csa_and_ar EXCLUDE_FROM_ALL tools/vj_bench_verify_csa_and_ar.cpp)
target_include_directories(vj_bench_verify_csa_and_ar PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_csa_and_ar PRIVATE __HIP_PLATFORM_AMD__)
target_link_directories(vj_bench_verify_csa_and_ar PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_csa_and_ar PRIVATE amdhip64)
if(TARGET hsaco_vj_ds41_verify_ar_post_m_v4)
    add_dependencies(vj_bench_verify_csa_and_ar hsaco_vj_ds41_verify_ar_post_m
                     hsaco_vj_ds41_verify_ar_post_m_v4 hsaco_vj_ds41_verify_csa_splitkv_m
                     hsaco_vj_ds41_verify_csa_mshared_m4 hsaco_vj_ds41_verify_csa_mshared_m6)
endif()
add_executable(test_ds41_verify_dense_v4_cpu tests/test_ds41_verify_dense_v4_cpu.cpp)
target_include_directories(test_ds41_verify_dense_v4_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_dense_v4_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_dense_v4_cpu COMMAND test_ds41_verify_dense_v4_cpu)
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj_bench_dspark_hotspots EXCLUDE_FROM_ALL tools/vj_bench_dspark_hotspots.cpp)
    target_include_directories(vj_bench_dspark_hotspots PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_dspark_hotspots PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
    target_link_directories(vj_bench_dspark_hotspots PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_dspark_hotspots PRIVATE amdhip64)
    add_dependencies(vj_bench_dspark_hotspots hsaco_vj_dspark_ultra_v2 hsaco_vj_dspark_woa hsaco_vj_dspark_straight hsaco_vj_ds41_dspark)
endif()
if(TARGET hsaco_vj_ds41_verify_dense_v5_m12)
    add_executable(vj_bench_verify_pmc_kill EXCLUDE_FROM_ALL tools/vj_bench_verify_pmc_kill.cpp)
    target_include_directories(vj_bench_verify_pmc_kill PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_verify_pmc_kill PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
    target_link_directories(vj_bench_verify_pmc_kill PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_verify_pmc_kill PRIVATE amdhip64)
    foreach(kernel IN ITEMS gu4 gu6 gu12 down6 down12 hc6 hc12)
        add_dependencies(vj_bench_verify_pmc_kill hsaco_vj_ds41_verify_pmc_${kernel})
    endforeach()
    add_dependencies(vj_bench_verify_pmc_kill hsaco_vj_ds41_verify_gu_m4_compact hsaco_vj_ds41_verify_gu_m6_compact
        hsaco_vj_ds41_verify_down_v5 hsaco_vj_ds41_verify_hc_collapse_v2 hsaco_vj_ds41_verify_down_v5_m12
        hsaco_vj_ds41_verify_gu_m12_compact hsaco_vj_ds41_verify_hc_collapse_v2_m12)
    add_executable(vj_bench_verify_m12 EXCLUDE_FROM_ALL tools/vj_bench_verify_m12.cpp)
    target_include_directories(vj_bench_verify_m12 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_verify_m12 PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
    target_link_directories(vj_bench_verify_m12 PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_verify_m12 PRIVATE amdhip64)
    add_dependencies(vj_bench_verify_m12 hsaco_vj_ds41_verify_dense_v5 hsaco_vj_ds41_verify_down_v5
        hsaco_vj_ds41_verify_gu_m6_compact hsaco_vj_ds41_verify_hc_collapse_v2 hsaco_vj_ds41_verify_dense_v5_m12
        hsaco_vj_ds41_verify_down_v5_m12 hsaco_vj_ds41_verify_gu_m12_compact hsaco_vj_ds41_verify_hc_collapse_v2_m12)
endif()
add_executable(vj_bench_verify_macro_fuse EXCLUDE_FROM_ALL tools/vj_bench_verify_macro_fuse.cpp)
target_include_directories(vj_bench_verify_macro_fuse PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_macro_fuse PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
target_link_directories(vj_bench_verify_macro_fuse PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_macro_fuse PRIVATE amdhip64)
if(TARGET hsaco_vj_ds41_verify_macro_ar)
    foreach(part IN ITEMS macro_ar macro_router macro_dense macro_attn macro_reduce macro_chain macro_select rope_ring_m ar_post_m down_v5
            dense_v5 dense_v5_m12 router_onepass_m12 gu_m4_compact gu_m6_compact gu_m12_compact
            csa_attn_m csa_splitkv_m woa_v3 woa_v3_m12)
        add_dependencies(vj_bench_verify_macro_fuse hsaco_vj_ds41_verify_${part})
    endforeach()
endif()
add_executable(vj_bench_verify_sol_v2 EXCLUDE_FROM_ALL tools/vj_bench_verify_sol_v2.cpp)
target_include_directories(vj_bench_verify_sol_v2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_sol_v2 PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
target_link_directories(vj_bench_verify_sol_v2 PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_sol_v2 PRIVATE amdhip64)
if(TARGET hsaco_vj_ds41_verify_dense_v5)
    add_dependencies(vj_bench_verify_sol_v2 hsaco_vj_ds41_verify_dense_v5 hsaco_vj_ds41_verify_down_v5
        hsaco_vj_ds41_verify_hc_collapse_v2 hsaco_vj_ds41_verify_dense_v4 hsaco_vj_ds41_verify_down_m4_v3
        hsaco_vj_ds41_verify_down_m6_v3 hsaco_vj_ds41_verify_hc_mix_m hsaco_vj_ds41_verify_hc_collapse_m)
endif()
add_executable(vj_bench_verify_dense_v4 EXCLUDE_FROM_ALL tools/vj_bench_verify_dense_v4.cpp)
target_include_directories(vj_bench_verify_dense_v4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_dense_v4 PRIVATE __HIP_PLATFORM_AMD__ VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
target_link_directories(vj_bench_verify_dense_v4 PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_dense_v4 PRIVATE amdhip64)
if(TARGET hsaco_vj_ds41_verify_dense_v4)
    add_dependencies(vj_bench_verify_dense_v4 hsaco_vj_ds41_verify_dense_v3 hsaco_vj_ds41_verify_dense_v4)
endif()
add_executable(vj_bench_raw_trunk_woa EXCLUDE_FROM_ALL tools/vj_bench_raw_trunk_woa.cpp)
target_include_directories(vj_bench_raw_trunk_woa PRIVATE "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_raw_trunk_woa PRIVATE __HIP_PLATFORM_AMD__)
target_link_directories(vj_bench_raw_trunk_woa PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_raw_trunk_woa PRIVATE vegajet_core amdhip64)
add_executable(vj_bench_verify_gu EXCLUDE_FROM_ALL tools/vj_bench_verify_gu.cpp)
target_include_directories(vj_bench_verify_gu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_gu PRIVATE __HIP_PLATFORM_AMD__)
target_link_directories(vj_bench_verify_gu PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_gu PRIVATE amdhip64)
add_executable(vj_bench_q2_moe EXCLUDE_FROM_ALL tools/vj_bench_q2_moe.cpp)
target_include_directories(vj_bench_q2_moe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_q2_moe PRIVATE __HIP_PLATFORM_AMD__)
target_compile_options(vj_bench_q2_moe PRIVATE -ffp-contract=off)
target_link_directories(vj_bench_q2_moe PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_q2_moe PRIVATE amdhip64)
if(NOT VEGAJET_CPU_ONLY)
    foreach(m IN ITEMS 4 6)
        add_dependencies(vj_bench_verify_gu hsaco_vj_ds41_verify_gu_m${m}_v3 hsaco_vj_ds41_verify_gu_m${m}_v5
                         hsaco_vj_ds41_verify_gu_m${m}_v6 hsaco_vj_ds41_verify_gu_m${m}_compact)
        add_dependencies(vj_bench_q2_moe hsaco_vj_ds41_verify_gu_m${m}_compact
                         hsaco_vj_ds41_verify_down_m${m}_v4 hsaco_vj_ds41_verify_down_m${m}_q2)
    endforeach()
    add_dependencies(vj_bench_q2_moe hsaco_vj_ds41_k7_v2 hsaco_vj_ds41_k7_compute_bench hsaco_vj_ds41_k7_q2_moe)
endif()
add_executable(vj_bench_verify_down EXCLUDE_FROM_ALL tools/vj_bench_verify_down.cpp)
target_include_directories(vj_bench_verify_down PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
target_compile_definitions(vj_bench_verify_down PRIVATE __HIP_PLATFORM_AMD__)
target_link_directories(vj_bench_verify_down PRIVATE "${VEGAJET_ROCM_PATH}/lib")
target_link_libraries(vj_bench_verify_down PRIVATE amdhip64)
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj_bench_kfd_vs_hip_gap EXCLUDE_FROM_ALL tools/vj_bench_kfd_vs_hip_gap.cpp)
    target_include_directories(vj_bench_kfd_vs_hip_gap PRIVATE "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_kfd_vs_hip_gap PRIVATE __HIP_PLATFORM_AMD__)
    target_link_directories(vj_bench_kfd_vs_hip_gap PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_kfd_vs_hip_gap PRIVATE vegajet_core amdhip64)
    add_dependencies(vj_bench_kfd_vs_hip_gap hsaco_vj_kfd_base hsaco_vj_ds41_router_gemv hsaco_vj_router_r3k6
        hsaco_vj_ds41_trunk_gemv_b hsaco_vj_ds41_rms_quant_fast hsaco_vj_ds41_csa_attn_ultra)
    add_dependencies(vj_bench_verify_down hsaco_vj_ds41_verify_down_m4_v3 hsaco_vj_ds41_verify_down_m6_v3
                                         hsaco_vj_ds41_verify_down_m4_v4 hsaco_vj_ds41_verify_down_m6_v4)
    foreach(bench IN ITEMS vj_bench_raw_k7 vj_bench_raw_attn vj_bench_raw_sol_v2 vj_bench_verify_ar_v5 vj_bench_raw_wob_ar_overlap)
        add_executable(${bench} EXCLUDE_FROM_ALL tools/${bench}.cpp)
        target_include_directories(${bench} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
        target_compile_definitions(${bench} PRIVATE __HIP_PLATFORM_AMD__)
        target_link_directories(${bench} PRIVATE "${VEGAJET_ROCM_PATH}/lib")
        target_link_libraries(${bench} PRIVATE amdhip64)
    endforeach()
    target_compile_definitions(vj_bench_verify_ar_v5 PRIVATE VJ_HSACO_DIR="${VEGAJET_HSACO_DIR}")
    add_dependencies(vj_bench_verify_ar_v5 hsaco_vj_ds41_verify_ar_post_m hsaco_vj_ds41_verify_ar_post_v5)
    add_dependencies(vj_bench_raw_wob_ar_overlap hsaco_vj_ds41_raw_strip hsaco_vj_ds41_sol_mega
        hsaco_vj_ds41_raw_wob_bar0 hsaco_vj_ds41_raw_mega_recv hsaco_vj_ds41_raw_ar_hc_recv)
    add_dependencies(vj_bench_raw_trunk_woa hsaco_vj_ds41_raw_strip hsaco_vj_mla_olora_w4_v2 hsaco_vj_ds41_trunk_gemv_b)
    add_dependencies(vj_bench_raw_sol_v2 hsaco_vj_ds41_sol_mega hsaco_vj_ds41_sol_chain hsaco_vj_ds41_sol_dual
        hsaco_vj_ds41_sol_csa hsaco_vj_ds41_raw_mega hsaco_vj_ds41_attn_chain hsaco_vj_ds41_dual_qkv_rms_v2
        hsaco_vj_ds41_hc_pre_v2 hsaco_vj_ds41_csa_fast hsaco_vj_ds41_raw_k7 hsaco_vj_ds41_raw_strip
        hsaco_vj_ds41_k7_compute_bench)
    add_dependencies(vj_bench_raw_k7 hsaco_vj_ds41_raw_k7 hsaco_vj_ds41_k7_compute_bench hsaco_vj_ds41_k7_moe hsaco_vj_ds41_k7_v2)
    add_dependencies(vj_bench_raw_attn hsaco_vj_ds41_trunk_gemv_b hsaco_vj_ds41_rms_quant_fast
        hsaco_vj_ds41_dual_qkv_rms_v2 hsaco_vj_ds41_csa_attn_ultra hsaco_vj_ds41_csa_attn hsaco_vj_ds41_csa_fast)
    add_executable(vj_bench_raw_tail EXCLUDE_FROM_ALL tools/vj_bench_raw_tail.cpp)
    target_include_directories(vj_bench_raw_tail PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_raw_tail PRIVATE __HIP_PLATFORM_AMD__)
    target_link_directories(vj_bench_raw_tail PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_raw_tail PRIVATE vegajet_core amdhip64)
    add_dependencies(vj_bench_raw_tail hsaco_vj_ds41_tail_fused hsaco_vj_ds41_trunk_gemv_b
        hsaco_vj_ds41_csa hsaco_vj_ds41_rms_quant)
    foreach(bench IN ITEMS router boundary)
        add_executable(vj_bench_raw_${bench} EXCLUDE_FROM_ALL tools/vj_bench_raw_${bench}.cpp)
        target_include_directories(vj_bench_raw_${bench} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${VEGAJET_ROCM_PATH}/include")
        target_compile_definitions(vj_bench_raw_${bench} PRIVATE __HIP_PLATFORM_AMD__)
        target_link_directories(vj_bench_raw_${bench} PRIVATE "${VEGAJET_ROCM_PATH}/lib")
        target_link_libraries(vj_bench_raw_${bench} PRIVATE amdhip64)
    endforeach()
endif()
vj_test(test_ds41_raw_wob_ar_overlap_cpu)
target_compile_options(test_ds41_raw_wob_ar_overlap_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_gu_v5)
target_compile_options(test_ds41_verify_gu_v5 PRIVATE -ffp-contract=off)
vj_test(test_ds41_csa_olora_ultra)
target_compile_options(test_ds41_csa_olora_ultra PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_vs_m1_parity)
target_link_libraries(test_ds41_verify_vs_m1_parity PRIVATE vegajet_core vegajet_models)
vj_test(test_ds41_verify_micro_batch)
target_sources(test_ds41_verify_micro_batch PRIVATE tests/test_ds41_fast_verify.cpp)
target_compile_definitions(test_ds41_verify_micro_batch PRIVATE VJ_VERIFY_MICRO_TEST)
target_link_libraries(test_ds41_verify_micro_batch PRIVATE vegajet_core vegajet_models Threads::Threads)
vj_test(test_ds41_verify_batch_attn)
target_link_libraries(test_ds41_verify_batch_attn PRIVATE vegajet_core vegajet_models Threads::Threads)
add_test(NAME test_ds41_verify_prewarm COMMAND test_ds41_verify_batch_attn --prewarm)
vj_test(test_ds41_verify_coprune)
vj_test(test_ds41_verify_driftguard)
add_executable(test_ds41_fast_verify tests/test_ds41_fast_verify.cpp)
target_link_libraries(test_ds41_fast_verify PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_fast_verify PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_fast_verify COMMAND test_ds41_fast_verify)
add_executable(test_ds41_verify_router_v3 tests/test_ds41_verify_router_v3.cpp)
target_include_directories(test_ds41_verify_router_v3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_router_v3 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_router_v3 COMMAND test_ds41_verify_router_v3)
add_test(NAME test_ds41_verify_schedule_collision COMMAND test_ds41_fast_verify --collision)
add_test(NAME test_ds41_verify_prebaked_272b COMMAND test_ds41_fast_verify --prebaked)
add_test(NAME test_ds41_verify_padded_router COMMAND test_ds41_fast_verify --padded-router)
add_test(NAME test_ds41_verify_gu_woa_v3_schedule COMMAND test_ds41_fast_verify --gu-woa-v3)
add_test(NAME test_ds41_verify_gu_v4_schedule COMMAND test_ds41_fast_verify --gu-v4)
add_test(NAME test_ds41_verify_gu_v5_schedule COMMAND test_ds41_fast_verify --gu-v5)
add_test(NAME test_ds41_verify_gu_v6_schedule COMMAND test_ds41_fast_verify --gu-v6)
add_test(NAME test_ds41_verify_gu_compact_schedule COMMAND test_ds41_fast_verify --gu-compact)
add_executable(test_ds41_fast_verify_tp3 tests/test_ds41_fast_verify.cpp tests/test_ds41_fast_verify_tp3.cpp)
target_compile_definitions(test_ds41_fast_verify_tp3 PRIVATE VJ_FAST_VERIFY_TP3)
target_link_libraries(test_ds41_fast_verify_tp3 PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_fast_verify_tp3 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_fast_verify_tp3 COMMAND test_ds41_fast_verify_tp3)
add_executable(test_ds41_verify_batch_boundary tests/test_ds41_verify_batch_boundary.cpp)
target_link_libraries(test_ds41_verify_batch_boundary PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_batch_boundary PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_batch_boundary COMMAND test_ds41_verify_batch_boundary)
add_executable(test_ds41_verify_hc_idx_batch tests/test_ds41_verify_hc_idx_batch.cpp tests/test_ds41_verify_ar_post_split.cpp)
target_compile_definitions(test_ds41_verify_hc_idx_batch PRIVATE VJ_TEST_HC_IDX)
target_link_libraries(test_ds41_verify_hc_idx_batch PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_hc_idx_batch PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_hc_idx_batch COMMAND test_ds41_verify_hc_idx_batch)
vj_test(test_ds41_verify_compact_cpu)
target_compile_options(test_ds41_verify_compact_cpu PRIVATE -ffp-contract=off)
target_link_libraries(test_ds41_verify_compact_cpu PRIVATE vegajet_core vegajet_models)
vj_test(test_ds41_verify_ar_v5_cpu)
target_link_libraries(test_ds41_verify_ar_v5_cpu PRIVATE vegajet_core vegajet_models)
target_compile_options(test_ds41_verify_ar_v5_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_verify_m2_sol_cpu tests/test_ds41_verify_m2_sol_cpu.cpp)
target_include_directories(test_ds41_verify_m2_sol_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(test_ds41_verify_m2_sol_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_m2_sol_cpu COMMAND test_ds41_verify_m2_sol_cpu)
vj_test(test_ds41_mega_dispatch_cpu)
target_compile_definitions(test_ds41_mega_dispatch_cpu PRIVATE VJ_REAL_EMITTER=1)
vj_test(test_ds41_mega_math_cpu)
target_compile_options(test_ds41_mega_math_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_combine_rq_cpu)
target_compile_options(test_ds41_verify_combine_rq_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_int8_wire_cpu)
vj_test(test_ds41_verify_wob_ar_v6_cpu)
target_link_libraries(test_ds41_verify_wob_ar_v6_cpu PRIVATE vegajet_core vegajet_models)
target_compile_options(test_ds41_verify_wob_ar_v6_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_wob_ar_v7_cpu)
target_compile_options(test_ds41_verify_wob_ar_v7_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_verify_mega_fuse_cpu)
target_link_libraries(test_ds41_verify_mega_fuse_cpu PRIVATE vegajet_core vegajet_models)
target_compile_options(test_ds41_verify_mega_fuse_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_verify_ar_post_split tests/test_ds41_verify_ar_post_split.cpp)
target_link_libraries(test_ds41_verify_ar_post_split PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_ar_post_split PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_ar_post_split COMMAND test_ds41_verify_ar_post_split)
add_test(NAME test_ds41_verify_template_cache COMMAND test_ds41_verify_ar_post_split --cache)
add_test(NAME test_ds41_verify_hc_super_cpu COMMAND test_ds41_verify_ar_post_split --hc-super)
add_executable(test_ds41_verify_down_v3 tests/test_ds41_verify_down_v3.cpp)
target_link_libraries(test_ds41_verify_down_v3 PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_down_v3 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_down_v3 COMMAND test_ds41_verify_down_v3)
vj_test(test_ds41_verify_down_v4_cpu)
target_compile_options(test_ds41_verify_down_v4_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_verify_host_fast tests/test_ds41_verify_host_fast.cpp tests/test_ds41_fast_verify.cpp)
target_compile_definitions(test_ds41_verify_host_fast PRIVATE VJ_VERIFY_HOST_FAST_TEST)
target_link_libraries(test_ds41_verify_host_fast PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_host_fast PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_verify_host_fast COMMAND test_ds41_verify_host_fast)
add_executable(test_ds41_verify_host_zero tests/test_ds41_verify_host_zero.cpp tests/test_ds41_fast_verify.cpp)
target_compile_definitions(test_ds41_verify_host_zero PRIVATE VJ_VERIFY_HOST_ZERO_TEST)
target_link_libraries(test_ds41_verify_host_zero PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_host_zero PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_verify_host_zero COMMAND test_ds41_verify_host_zero)
vj_test(test_ds41_verify_host_zero_cpu)
target_link_libraries(test_ds41_verify_host_zero_cpu PRIVATE vegajet_core)
add_executable(test_ds41_verify_zero_host_cpu tests/test_ds41_verify_zero_host_cpu.cpp tests/test_ds41_verify_ar_post_split.cpp)
target_compile_definitions(test_ds41_verify_zero_host_cpu PRIVATE VJ_VERIFY_ZERO_HOST_FIXTURE)
target_link_libraries(test_ds41_verify_zero_host_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_zero_host_cpu PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_verify_zero_host_cpu COMMAND test_ds41_verify_zero_host_cpu)
add_executable(vj_verify_zero_host_vectors tools/vj_bench_verify_zero_host.cpp)
target_link_libraries(vj_verify_zero_host_vectors PRIVATE vegajet_core)
add_test(NAME test_ds41_verify_zero_host_vectors COMMAND vj_verify_zero_host_vectors)
if(NOT VEGAJET_CPU_ONLY)
    add_executable(vj_bench_verify_zero_host EXCLUDE_FROM_ALL tools/vj_bench_verify_zero_host.cpp)
    target_include_directories(vj_bench_verify_zero_host PRIVATE "${VEGAJET_ROCM_PATH}/include")
    target_compile_definitions(vj_bench_verify_zero_host PRIVATE __HIP_PLATFORM_AMD__ VJ_ZERO_HOST_HIP)
    target_link_directories(vj_bench_verify_zero_host PRIVATE "${VEGAJET_ROCM_PATH}/lib")
    target_link_libraries(vj_bench_verify_zero_host PRIVATE vegajet_core amdhip64)
    add_dependencies(vj_bench_verify_zero_host hsaco_vj_ds41_verify_seed)
endif()
vj_test(test_ds41_zero_vm_cpu)
target_compile_options(test_ds41_zero_vm_cpu PRIVATE -ffp-contract=off)
vj_test(test_ds41_dspark_lowering)
vj_test(test_ds41_dspark_batch)
vj_test(test_ds41_dspark_e2e)
target_link_libraries(test_ds41_dspark_e2e PRIVATE vegajet_core vegajet_models Threads::Threads)
vj_test(test_ds41_dspark_ultra_v2_cpu)
vj_test(test_ds41_dspark_ultra_v3_cpu)
vj_test(test_ds41_dspark_v4_replay)
target_compile_options(test_ds41_dspark_v4_replay PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_dspark_ultra_v2_bind COMMAND test_ds41_dspark_e2e --ultra-v2
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
add_test(NAME test_ds41_dspark_ultra_v3_bind COMMAND test_ds41_dspark_e2e --ultra-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
add_test(NAME test_ds41_dspark_markov_conf COMMAND test_ds41_dspark_e2e --ultra-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_markov_conf PROPERTIES TIMEOUT 600 ENVIRONMENT "VJ_DS41_DSPARK_MARKOV_CONF=1")
add_test(NAME test_ds41_dspark_v4_full COMMAND test_ds41_dspark_e2e --full-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_v4_full PROPERTIES TIMEOUT 600
    ENVIRONMENT "VJ_DS41_DSPARK_MARKOV_CONF=1;VJ_DS41_DSPARK_V4=1;VJ_DSPARK_AUDIT_SCHEDULE=1")
add_test(NAME test_ds41_dspark_v5_full COMMAND test_ds41_dspark_e2e --full-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_v5_full PROPERTIES TIMEOUT 600
    ENVIRONMENT "VJ_DS41_DSPARK_MARKOV_CONF=1;VJ_DS41_DSPARK_ULTRA_V5=1;VJ_DSPARK_AUDIT_SCHEDULE=1")
add_test(NAME test_ds41_dspark_v6_full COMMAND test_ds41_dspark_e2e --full-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_v6_full PROPERTIES TIMEOUT 600
    ENVIRONMENT "VJ_DS41_DSPARK_MARKOV_CONF=1;VJ_DS41_DSPARK_ULTRA_V5=1;VJ_DS41_DSPARK_ULTRA_V6=1;VJ_DSPARK_AUDIT_SCHEDULE=1")
add_test(NAME test_ds41_dspark_shard_v3 COMMAND test_ds41_dspark_e2e --shard-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_ultra_v2_bind test_ds41_dspark_ultra_v3_bind test_ds41_dspark_shard_v3 PROPERTIES TIMEOUT 600)
add_test(NAME test_ds41_dspark_shortlist_e2e COMMAND test_ds41_dspark_e2e
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_shortlist_e2e PROPERTIES TIMEOUT 600)
add_test(NAME test_ds41_dspark_dloop_cpu COMMAND test_ds41_dspark_e2e --dloop
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
# VmEngine::setup_dual_raw needs a models archive rescan after core on static builds.
get_target_property(_dspark_e2e_libs test_ds41_dspark_e2e LINK_LIBRARIES)
if(NOT "vegajet_core" IN_LIST _dspark_e2e_libs)
    target_link_libraries(test_ds41_dspark_e2e PRIVATE vegajet_core vegajet_models)
endif()
# Real generate() / step_batch / prefill_chunk with an oracle target: linear, W88 and adaptive.
add_test(NAME test_ds41_dspark_tree_e2e COMMAND test_ds41_dspark_e2e --tree
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_tree_e2e PROPERTIES TIMEOUT 600 FAIL_REGULAR_EXPRESSION "line [0-9]+ "
    PASS_REGULAR_EXPRESSION "W88 tree e2e parity: 150 tokens bit-identical")
add_test(NAME test_ds41_dspark_mri_mock COMMAND test_ds41_dspark_e2e --mri
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_mri_mock PROPERTIES
    FAIL_REGULAR_EXPRESSION "line [0-9]+ "
    PASS_REGULAR_EXPRESSION "\\[vj-dspark-mri\\] rank0 submission=2 packets=68 pos=[0-9]+ total=0.680ms.*vj_dspark_attention_batch\\(3x\\) = 0.030ms \\(10.0 us/call")
vj_test(test_ds41_q2_fastload_parity)
add_executable(test_ds41_k7_v3 tests/test_ds41_k7_v3.cpp)
target_include_directories(test_ds41_k7_v3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_k7_v3 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_k7_v3 COMMAND test_ds41_k7_v3)
add_executable(test_ds41_raw_strip tests/test_ds41_raw_strip.cpp)
target_include_directories(test_ds41_raw_strip PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_raw_strip PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_raw_strip COMMAND test_ds41_raw_strip)
add_executable(test_ds41_k7_v2_cpu tests/test_ds41_k7_v3.cpp)
target_include_directories(test_ds41_k7_v2_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(test_ds41_k7_v2_cpu PRIVATE VJ_TEST_K7_V2)
target_compile_options(test_ds41_k7_v2_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_k7_v2_cpu COMMAND test_ds41_k7_v2_cpu)
add_executable(test_ds41_qkv_rms_csa_cpu tests/test_ds41_csa_olora_ultra.cpp tests/test_ds41_dual_qkv_rms.cpp)
target_link_libraries(test_ds41_qkv_rms_csa_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_definitions(test_ds41_qkv_rms_csa_cpu PRIVATE VJ_TEST_CSA_FAST)
target_compile_options(test_ds41_qkv_rms_csa_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_qkv_rms_csa_cpu COMMAND test_ds41_qkv_rms_csa_cpu)
# Equation 2: expert-union planning, the split-plane repacker, and the end-to-end MoE parity oracle. The parity
# test compiles with -ffp-contract=off so its rounding matches the golden inputs on FMA-capable hosts.
vj_test(test_eq2_union_planner)
vj_test(test_eq2_quant_repack)
vj_test(test_eq2_e2e_parity)
set_source_files_properties(tests/test_eq2_e2e_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
vj_test(test_verify_path)
# ---- Radix prefix cache (KV blocks + recurrent-state snapshots) and B=1..8 continuous batching (serving_prefix_batching) ----
target_sources(vegajet_core PRIVATE core/prefix_cache.cpp core/cont_batch.cpp core/prefix_cache_12g.cpp)
vj_test(test_prefix_batching)
vj_test(test_prefix_cache_12g)
vj_test(test_ds41_restore_coalesce_cpu)
vj_test(test_ds41_prefix_exact_cpu)
vj_test(test_ds41_prefix_rows)
vj_test(test_ds41_ttft_zero_copy_cpu)
add_executable(test_ds41_shared_fuse_cpu tests/test_ds41_shared_fuse_cpu.cpp)
target_link_libraries(test_ds41_shared_fuse_cpu PRIVATE vegajet_models vegajet_core Threads::Threads)
target_include_directories(test_ds41_shared_fuse_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_shared_fuse_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_shared_fuse_cpu COMMAND test_ds41_shared_fuse_cpu)
vj_test(test_ds41_bar0_ar_overlap_cpu)
vj_test(test_ds41_phrase_slots_cpu)
vj_test(test_ds41_rc2_composition_cpu)
vj_test(test_ds41_anchor_admission_cpu)
set_tests_properties(test_ds41_anchor_admission_cpu PROPERTIES TIMEOUT 30)
vj_test(test_decode_vocab_mubuf_argmax)
vj_test(test_moe_route_group)
vj_test(test_prefill_planner)
vj_test(test_ds41_prompt_seed_batch_cpu)
vj_test(test_ds41_fitq_prefill_cpu)
add_executable(test_ds41_fitq_coprune tests/test_ds41_fitq_coprune.cpp)
target_include_directories(test_ds41_fitq_coprune PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_fitq_coprune PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_ds41_fitq_coprune COMMAND test_ds41_fitq_coprune)
vj_test(test_prefill_ref)
vj_test(test_prefill_w4a8)
vj_test(test_prefill_dual_splitk)
vj_test(test_prefill_toggles)
vj_test(test_prefill_dot8_kld)
vj_test(test_prefill_dot8_fwht_kld)
vj_test(test_prefill_moe_iq_lds)
vj_test(test_audit_invariants)
vj_test(test_tcc_anti_camping)
vj_test(test_router_s240)
vj_test(test_super_critical_down)
vj_test(test_grid_planner_splitk)
vj_test(test_asymmetric_sharder)
vj_test(test_opgraph_multi_arch)
vj_test(test_sampler)
vj_test(test_presence_loop_guard)
vj_test(test_ds41_head_rescan_engine_cpu)
target_link_libraries(test_ds41_head_rescan_engine_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
vj_test(test_certified_head_rescan)
target_compile_options(test_certified_head_rescan PRIVATE -ffp-contract=off)
vj_test(test_ds41_trained_router)
vj_test(test_host_preflight)
vj_test(test_server_sse)
vj_test(test_declarative_template)
vj_test(test_hsaco_isa_scan)
vj_test(test_vram_planner)
vj_test(test_moe_lru_cache)
vj_test(test_moe_offload)
# ---- M3: hot-expert DOT8 cache allocation budget (single 2.70 GiB TOTAL headroom policy, 1.1 GiB draft
#          reserve inside it) + launch interfaces for the active vj_moe_dot8.hip path and the sealed
#          vj_moe_lru_refill_dot8.hiph path (separate cache layouts) ----
target_sources(vegajet_core PRIVATE core/moe_slot_budget.cpp core/moe_slot_launch.cpp core/moe_lru_sealed.cpp)
vj_test(test_moe_slot_budget)
vj_test(test_moe_slot_launch)
vj_test(test_moe_lru_sealed)
# Sealed refill + hit_dot4/hit_dot8 vs the pristine IQ decode, one layer, both hit kinds (CPU model).
vj_test(test_moe_lru_sealed_hit_parity)
# Deployed DFlash2 footprint + active/sealed hot-expert cache budget in one per-card plan (CPU only).
vj_test(test_moe_slot_budget_draft)
# Production measured draft accounting: no double charge, conservative 21-slot upper bound.
vj_test(test_moe_slot_budget_production)
# The CPU model replays the device float chain: fused multiply-adds must stay exactly where they are spelled.
set_source_files_properties(tests/test_moe_lru_sealed_hit_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
vj_test(test_suffix_trie)
vj_test(test_spec_cascade)
vj_test(test_ds41_dspark_smart_exit)
target_compile_options(test_ds41_dspark_smart_exit PRIVATE -UNDEBUG)
add_test(NAME test_ds41_smart_exit_v2_mock COMMAND test_ds41_dspark_e2e --smart-v2
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_smart_exit_v2_mock PROPERTIES TIMEOUT 600)
add_test(NAME test_ds41_recovery_linear_mock COMMAND test_ds41_dspark_e2e --recovery-linear
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_recovery_linear_mock PROPERTIES TIMEOUT 600)
vj_test(test_ds41_prose_tree)
vj_test(test_ds41_round_policy_cpu)
add_test(NAME test_ds41_round_policy_mock COMMAND test_ds41_dspark_e2e --round-v2
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_round_policy_mock PROPERTIES TIMEOUT 600)
vj_test(test_spec_sampled_verify)
target_compile_options(test_spec_sampled_verify PRIVATE -UNDEBUG)
vj_test(test_spec_sampled_verify_dspark)
target_compile_options(test_spec_sampled_verify_dspark PRIVATE -UNDEBUG)
add_test(NAME test_spec_sampled_verify_dspark_bind COMMAND test_ds41_dspark_e2e --ultra-v3
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_spec_sampled_verify_dspark_bind PROPERTIES TIMEOUT 600
    ENVIRONMENT "VJ_DS41_SPEC_SAMPLED=1;VJ_DS41_SPEC_SAMPLED_DSPARK=1" FAIL_REGULAR_EXPRESSION "line [0-9]+ ")
vj_test(test_depth_gov_raw_floor)
vj_test(test_acceptmoe)
vj_test(test_fr_spec_lossless)
vj_test(test_fwht_kld_oracle)
vj_test(test_gdn_verify_oracle)
vj_test(test_gdn_conv_splitv8_ref)
vj_test(test_bpe_tokenizer)
vj_test(test_paged_kv)
# ---- v0.1.1 DFlash2 draft -> verify -> commit replay, drafter KV plan, > 32K source policy (v011_spec_replay) ----
target_sources(vegajet_core PRIVATE core/spec_replay.cpp)
vj_test(test_spec_replay)
# ---- v0.1.1 blk.48 MTP chained draft descriptors, MTP cache ledger, suffix bypass, spec stats (v011_mtp_draft) ----
target_sources(vegajet_core PRIVATE core/mtp_draft.cpp)
vj_test(test_mtp_draft)
# ---- ds-mtp-verify-pipeline: adaptive block planning + per-slot confidence early exit (MTP / spec verify) ----
# Inert by default: nothing here cuts a block until VJ_SPEC_EXIT_BELOW is set (core/spec_decode.hpp), so the
# staged orchestrator ships without moving a single token of the live verify path.
target_sources(vegajet_core PRIVATE core/spec_decode.cpp)
# ---- v0.1.1 C2 macro-batch prefill scheduler: M = 256/512 dense + MoE, ordered GDN sub-chunks C = 16/32 (v011_prefill_c2) ----
target_sources(vegajet_core PRIVATE core/prefill_sched.cpp)
vj_test(test_prefill_sched)
vj_test(test_ple_pregather)
vj_test(test_doctor_mock_sysfs)
vj_test(test_doctor_dispatch)
vj_test(test_hw_preflight)
vj_test(test_platform_doctor)
vj_test(test_kv_quant_oracle)
vj_test(test_evict_controller)
vj_test(test_evict_depth)
vj_test(test_route_union)
vj_test(test_tp3_plan)
# ---- GBNF / JSON Schema constrained decoding, multi-format tool-call parser, /v1/messages, swarm router (serving_grammar_api_swarm) ----
target_sources(vegajet_core PRIVATE core/grammar.cpp core/tool_parser.cpp core/anthropic_shim.cpp core/swarm_router.cpp)
vj_test(test_grammar_api_swarm)
vj_test(test_async_table_prefetch)
vj_test(test_model_blueprints)
vj_test(test_tool_call_parser)
vj_test(test_ds41_dsml_stream_parser)
vj_test(test_ds41_defaults)
vj_test(test_ds41_slot_runtime_cpu)
vj_test(test_ds41_slot_worker_cpu)
vj_test(test_ds41_multislot_spec_cpu)
vj_test(test_ds41_multislot_batch_opt_cpu)
vj_test(test_server_tools)
vj_test(test_request_scheduler)
vj_test(test_gpu_select)
vj_test(test_serve_cli)
target_link_libraries(test_serve_cli PRIVATE vegajet_cli)
target_link_libraries(test_gpu_select PRIVATE vegajet_cli)
# ---- Prometheus /metrics + JSONL request log, `vegajet top`, `vegajet chat` (cli_observability_chat) ----
target_sources(vegajet_core PRIVATE core/metrics.cpp)
target_sources(vegajet_cli PRIVATE cli/http_mini.cpp cli/tui_top.cpp cli/chat_repl.cpp)
vj_test(test_observability_chat)
target_link_libraries(test_observability_chat PRIVATE vegajet_cli)
# Writes a miniature qwen35moe GGUF (with a tokenizer) for the CLI end-to-end tests.
add_executable(vj_mini_gguf tests/vj_mini_gguf_main.cpp)
target_link_libraries(vj_mini_gguf PRIVATE vegajet_core)
target_compile_options(vj_mini_gguf PRIVATE ${VJ_WARN})
vj_test(test_warm_bench_protocol)

add_executable(vegajet_layer_test tests/vegajet_layer_test.cpp)
target_link_libraries(vegajet_layer_test PRIVATE vegajet_models Threads::Threads)
target_compile_options(vegajet_layer_test PRIVATE ${VJ_WARN})
if(NOT VEGAJET_CPU_ONLY)
    add_dependencies(vegajet_layer_test vegajet_hsacos)
endif()
add_test(NAME vegajet_layer_test COMMAND vegajet_layer_test --stage all --m 1,16,128)
set_tests_properties(vegajet_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
target_compile_definitions(test_opgraph_multi_arch PRIVATE
    VJ_LAYER_PLAN_SRC="${CMAKE_SOURCE_DIR}/ops/layer_plan.cpp")
target_include_directories(test_hsaco_isa_scan PRIVATE "${CMAKE_BINARY_DIR}/generated")
# The CPU model replays the device float chain: fused multiply-adds must stay exactly where the code spells them.
set_source_files_properties(tests/test_moe_route_group.cpp core/moe_route_group.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# The 64x64x64 IQ-LDS MoE model replays the device fma chain in K order: no contraction.
set_source_files_properties(tests/test_prefill_moe_iq_lds.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    if(NOT CMAKE_CROSSCOMPILING AND NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_test(NAME test_ds41_hc_abort COMMAND ${Python3_EXECUTABLE} -B
                 ${PROJECT_SOURCE_DIR}/tests/test_ds41_hc_abort.py ${CMAKE_CXX_COMPILER})
    endif()
    add_test(NAME test_offline_divergence COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/ir/tests/test_offline_divergence.py)
    add_test(NAME test_vm_capture_roundtrip COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/run_vm_capture.py
        $<TARGET_FILE:test_vm_capture_io> $<TARGET_FILE:test_interp_dense_qwen3>)
    set_tests_properties(test_vm_capture_roundtrip PROPERTIES TIMEOUT 180)
    add_test(NAME test_tools
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_tools*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME test_swarm_router
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_swarm_router*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_swarm_router PROPERTIES ENVIRONMENT "VJ_MOCK_SERVE=$<TARGET_FILE:vj_mock_serve>")
    if(UNIX)
        add_test(NAME test_swarm_plan COMMAND ${Python3_EXECUTABLE} -B -m unittest tests.test_vj_swarm_plan
                 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    endif()
    add_test(NAME test_regression_gate
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_regression_gate*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME test_cli_e2e
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_cli_e2e*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_cli_e2e PROPERTIES
             ENVIRONMENT "VEGAJET_BIN=$<TARGET_FILE:vegajet>;VJ_MINI_GGUF=$<TARGET_FILE:vj_mini_gguf>")
    # Also run public handoff/KB interoperability in the standard offline CTest path.
    add_test(NAME test_vj_handoff
             COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tests -p test_vj_handoff.py
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_vj_handoff PROPERTIES LABELS "offline;tooling")
    add_test(NAME test_cli_reference
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_cli_reference*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_cli_reference PROPERTIES ENVIRONMENT "VEGAJET_BIN=$<TARGET_FILE:vegajet>")
    add_test(NAME api_stress_test
             COMMAND ${Python3_EXECUTABLE} tools/api_stress_test.py --spawn $<TARGET_FILE:vj_mock_serve>
                     --clients 24 --rounds 3 --spawn-arg=--max-queue --spawn-arg=2 --expect-backpressure
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # v0.1.1 reproducible comparison matrix (raw / speculative code+prose / prefill W4A8+W4A4 / parity / super) from bench logs.
    add_test(NAME test_v011_bench_matrix_selftest
             COMMAND ${Python3_EXECUTABLE} tools/v011_bench_matrix.py --self-test
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # JSON-only diff/regression gate for two `vegajet bench --json-out` scorecards (stdlib, no log parsing).
    add_test(NAME test_bench_compare_selftest
             COMMAND ${Python3_EXECUTABLE} tools/bench_compare.py --self-test
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/run_ab_matrix.sh")
    add_test(NAME test_guard_latch COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_guard_latch.sh")
endif()
add_test(NAME test_contrib_hardware
         COMMAND bash tests/test_contrib_hardware.sh
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Offline 3x MI50 bring-up planner (tools/vj_tp3_preflight.py): reads GGUF headers only, never a device.
if(Python3_FOUND)
    add_test(NAME test_tp3_preflight
             COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tests -p "test_tp3_preflight*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
add_test(NAME test_vj_dev_selftest
         COMMAND bash tools/vj_dev.sh --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME test_vj_bench_warm_selftest
         COMMAND bash tools/vj_bench_warm.sh --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME test_vj_commit_gate_selftest
         COMMAND bash tools/vj_commit_gate.sh --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME test_apply_handoff_selftest
         COMMAND bash tools/apply_handoff.sh --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# ---- Alpha portability (core/portability): relaxed rig-specific doctor checks, device-access probe, fit check ----
target_sources(vegajet_core PRIVATE core/portability.cpp)
vj_test(test_portability)
vj_test(test_kfd_swap_guard)
vj_test(test_warm_checkpoint)
# MockBackend pulls vm_engine from core, which calls tensor_bytes in models.
target_link_libraries(test_warm_checkpoint PRIVATE vegajet_core vegajet_models)

add_test(NAME vegajet_cli_help COMMAND vegajet --help)
# Use an empty synthetic host; a CPU-only build must never probe the test runner's GPUs.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/empty-doctor-root")
add_test(NAME vegajet_doctor_dry_run COMMAND vegajet doctor --os --dry-run --root "${CMAKE_CURRENT_BINARY_DIR}/empty-doctor-root")
set_tests_properties(vegajet_doctor_dry_run PROPERTIES WILL_FAIL TRUE)

# ---- `vegajet bench --json-out` (core/bench_json, schema vegajet.bench.v1) ----------------------
target_sources(vegajet_core PRIVATE core/bench_json.cpp)
# -DVEGAJET_GIT_COMMIT=<sha> overrides (builds from a `git archive` export have no repository to ask).
set(VEGAJET_GIT_COMMIT "" CACHE STRING "commit recorded in bench JSON (default: git rev-parse at configure time)")
set(VJ_GIT_COMMIT "${VEGAJET_GIT_COMMIT}")
if(NOT VJ_GIT_COMMIT)
    execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                    OUTPUT_VARIABLE VJ_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT VJ_GIT_COMMIT)
    set(VJ_GIT_COMMIT "unknown")
endif()
# Captured at configure time: re-run cmake after a commit to refresh it.
target_compile_definitions(vegajet PRIVATE VEGAJET_GIT_COMMIT="${VJ_GIT_COMMIT}")
# Persistent prefix KV cache namespace (core/vm_engine.cpp): records written by another build are never reused.
set_source_files_properties(core/vm_engine.cpp PROPERTIES COMPILE_DEFINITIONS "VEGAJET_PREFIX_CACHE_BUILD_TAG=\"${VJ_GIT_COMMIT}\"")
vj_test(test_bench_json)
vj_test(test_power_telemetry)
# Fast-loop piece 1: lease-scoped hot-.hsaco Unix socket protocol (thermal guard, framing, idle timeout).
# Linked only against its own core source so the targeted CPU test builds without the full core archive.
add_executable(test_bench_socket_protocol tests/test_bench_socket_protocol.cpp core/bench_socket.cpp)
target_include_directories(test_bench_socket_protocol PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_bench_socket_protocol PRIVATE Threads::Threads)
target_compile_options(test_bench_socket_protocol PRIVATE ${VJ_WARN})
add_test(NAME test_bench_socket_protocol COMMAND test_bench_socket_protocol)
# M6: `vegajet bench --dump-tokens` writer + the token_compare.py gate that run.sh uses.
vj_test(test_token_dump)
if(Python3_FOUND)
    add_test(NAME test_token_compare
             COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s tests -p "test_token_compare*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
if(Python3_FOUND)
    add_test(NAME test_bench_json_roundtrip
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_bench_json_roundtrip*.py"
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(test_bench_json_roundtrip PROPERTIES ENVIRONMENT "BENCH_JSON_EMIT=$<TARGET_FILE:test_bench_json>")
endif()

# ---- Phase 2C: Codex 3-kernel zero-spill universal engine (universal_draft/) --------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/universal_draft/ops/vj_vm_cpu.cpp")
    add_library(vegajet_universal STATIC
        universal_draft/core/emit_bytecode.cpp
        universal_draft/core/fusion_pass.cpp
        universal_draft/core/onboard_shard.cpp
        universal_draft/core/tiny_execution.cpp
        universal_draft/core/universal_ir.cpp
        universal_draft/core/universal_quant.cpp
        universal_draft/core/workspace_packer.cpp
        universal_draft/ops/vj_vm_cpu.cpp
    )
    target_include_directories(vegajet_universal PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/universal_draft"
        "${CMAKE_CURRENT_SOURCE_DIR}/universal_draft/core"
        "${CMAKE_CURRENT_SOURCE_DIR}/universal_draft/ops"
    )
    target_link_libraries(vegajet_universal PUBLIC vegajet_core)
    target_compile_options(vegajet_universal PRIVATE ${VJ_WARN} -ffp-contract=off)
    foreach(_utest IN ITEMS universal_compiler universal_quant universal_vm plug_and_play_e2e)
        add_executable(test_${_utest} "universal_draft/tests/test_${_utest}.cpp")
        target_link_libraries(test_${_utest} PRIVATE vegajet_universal)
        target_compile_options(test_${_utest} PRIVATE ${VJ_WARN} -ffp-contract=off)
        add_test(NAME test_${_utest} COMMAND test_${_utest})
    endforeach()
    if(NOT VEGAJET_CPU_ONLY AND Python3_FOUND)
        add_test(NAME test_vj_onboard_audit
                 COMMAND ${Python3_EXECUTABLE} -B universal_draft/tools/vj_onboard_audit.py
                         --self-test --reader tools/hsaco_audit.py
                         --hsaco "${VEGAJET_HSACO_DIR}/vj_universal_vm.hsaco"
                 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(test_vj_onboard_audit PROPERTIES
                             ENVIRONMENT "PATH=${VEGAJET_ROCM_PATH}/lib/llvm/bin:$ENV{PATH}")
    endif()
    if(NOT VEGAJET_CPU_ONLY)
        add_executable(test_universal_vm_gpu tests/test_universal_vm_gpu.cpp)
        target_link_libraries(test_universal_vm_gpu PRIVATE vegajet_universal)
        target_compile_options(test_universal_vm_gpu PRIVATE ${VJ_WARN})
        add_test(NAME test_universal_vm_gpu
                 COMMAND test_universal_vm_gpu "${VEGAJET_HSACO_DIR}/vj_universal_vm.hsaco" "${VEGAJET_HSACO_DIR}/vj_kfd_base.hsaco")
        set_tests_properties(test_universal_vm_gpu PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# Normal-engine sealed-wire Q/KV producer + adapter (host-only; no device access).
target_sources(vegajet_core PRIVATE core/wire_normal_adapter.cpp)

# ---- Sealed alpha ISA forge deliverables (CPU contract tests) -----------------------------------
foreach(_isa_test IN ITEMS flash_decode_splitkv flash_decode_splitkv_launch gdn_treewy_verify moe_lru_refill_dot8 ar_tp3_alltoall)
    add_executable(test_${_isa_test} "tests/test_${_isa_test}.cpp")
    target_include_directories(test_${_isa_test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_${_isa_test} PRIVATE Threads::Threads)
    target_compile_options(test_${_isa_test} PRIVATE ${VJ_WARN} -UNDEBUG)
    add_test(NAME test_${_isa_test} COMMAND test_${_isa_test})
endforeach()

# Normal-engine Q/KV sealed-wire producer + causal consumer reference (CPU only).
add_executable(test_wire_normal tests/test_wire_normal.cpp)
target_include_directories(test_wire_normal PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_wire_normal PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_wire_normal COMMAND test_wire_normal)

vj_test(test_sub4)
add_executable(vj_aql_fence_bench tools/vj_aql_fence_bench.cpp)
target_link_libraries(vj_aql_fence_bench PRIVATE vegajet_core Threads::Threads)
if(TARGET hsaco_vj_kfd_base)
    add_dependencies(vj_aql_fence_bench hsaco_vj_kfd_base)
endif()

# Card-0 KFD packet-ring / kernarg placement diagnostic (explicit --run under the rig queue, not a ctest).
add_executable(vj_bench_vram_aql_ring tools/vj_bench_vram_aql_ring.cpp)
target_include_directories(vj_bench_vram_aql_ring PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vj_bench_vram_aql_ring PRIVATE vegajet_core Threads::Threads)
if(TARGET hsaco_vj_kfd_base)
    add_dependencies(vj_bench_vram_aql_ring hsaco_vj_kfd_base)
endif()
if(TARGET hsaco_vj_ds41_router_gemv)
    add_dependencies(vj_bench_vram_aql_ring hsaco_vj_ds41_router_gemv)
endif()

add_executable(vj_sub4_bench tools/vj_sub4_bench.cpp)
target_link_libraries(vj_sub4_bench PRIVATE vegajet_core Threads::Threads)
target_include_directories(vj_sub4_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT VEGAJET_CPU_ONLY)
    add_dependencies(vj_sub4_bench hsaco_vj_sub4_dot8 hsaco_vj_quant_ops hsaco_vj_kfd_base)
    add_test(NAME test_sub4_isa COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sub4_isa.py"
        "${VEGAJET_LLVM_OBJDUMP}" "${VEGAJET_HSACO_DIR}/vj_sub4_dot8.hsaco")
endif()
# Deliberately not a ctest: requires an explicit --run-gpu invocation.
add_executable(vj_kvq_bench tools/vj_kvq_bench.cpp)
target_link_libraries(vj_kvq_bench PRIVATE vegajet_core)
vj_test(test_kvq)
# Lever 6: model-agnostic host offload and optional dlopen CUDA worker.
target_sources(vegajet_core PRIVATE core/offload/host.cpp core/offload/engram.cpp
    core/offload/policies.cpp core/offload/cuda.cpp)
target_link_libraries(vegajet_core PUBLIC ${CMAKE_DL_LIBS})
set_source_files_properties(core/offload/host.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set(VEGAJET_ENABLE_CUDA_OFFLOAD "AUTO" CACHE STRING "CUDA offload: AUTO, ON, OFF")
set_property(CACHE VEGAJET_ENABLE_CUDA_OFFLOAD PROPERTY STRINGS AUTO ON OFF)
find_program(VJ_OFFLOAD_NVCC nvcc HINTS /usr/local/cuda/bin)
if(NOT VEGAJET_ENABLE_CUDA_OFFLOAD MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "VEGAJET_ENABLE_CUDA_OFFLOAD must be AUTO, ON, or OFF")
endif()
if(VEGAJET_ENABLE_CUDA_OFFLOAD STREQUAL "ON" AND NOT VJ_OFFLOAD_NVCC)
    message(FATAL_ERROR "CUDA offload requested but nvcc unavailable")
endif()
if(NOT VEGAJET_ENABLE_CUDA_OFFLOAD STREQUAL "OFF" AND VJ_OFFLOAD_NVCC)
    set(VJ_OFFLOAD_PTX "${CMAKE_BINARY_DIR}/offload_worker.ptx")
    add_custom_command(OUTPUT "${VJ_OFFLOAD_PTX}"
        COMMAND "${VJ_OFFLOAD_NVCC}" --ptx -std=c++17 -arch=compute_70 --fmad=false
                -I${CMAKE_SOURCE_DIR} "${CMAKE_SOURCE_DIR}/core/offload/cuda_worker.cu" -o "${VJ_OFFLOAD_PTX}"
        DEPENDS core/offload/cuda_worker.cu core/offload/cuda_wire.hpp VERBATIM)
    add_custom_target(vj_offload_cuda DEPENDS "${VJ_OFFLOAD_PTX}")
    add_dependencies(vegajet_core vj_offload_cuda)
    target_compile_definitions(vegajet_core PRIVATE VJ_OFFLOAD_PTX="${VJ_OFFLOAD_PTX}")
endif()
foreach(t IN ITEMS host engram policies cuda_ring)
    add_executable(test_offload_${t} tests/test_offload_${t}.cpp)
    target_link_libraries(test_offload_${t} PRIVATE vegajet_core)
    target_compile_options(test_offload_${t} PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
    add_test(NAME test_offload_${t} COMMAND test_offload_${t})
    set_tests_properties(test_offload_${t} PROPERTIES TIMEOUT 30)
endforeach()
add_executable(vj_offload_bench tools/vj_offload_bench.cpp)
target_link_libraries(vj_offload_bench PRIVATE vegajet_core)

find_path(VJ_LIBURING_INCLUDE liburing.h)
find_library(VJ_LIBURING_LIBRARY uring)
if(VJ_LIBURING_INCLUDE AND VJ_LIBURING_LIBRARY)
    target_include_directories(vegajet_core PRIVATE "${VJ_LIBURING_INCLUDE}")
    target_link_libraries(vegajet_core PUBLIC "${VJ_LIBURING_LIBRARY}")
    target_compile_definitions(vegajet_core PRIVATE VJ_OFFLOAD_LIBURING=1)
endif()

vj_test(test_ornith_l4)
# CPU-only sampled quality analysis: never initializes the KFD runtime.
add_executable(vj_sub4_quality tools/vj_sub4_quality.cpp)
target_link_libraries(vj_sub4_quality PRIVATE vegajet_core)
target_include_directories(vj_sub4_quality PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(vj_sub4_quality PRIVATE ${VJ_WARN})
vj_test(test_sub4_integration)
add_test(NAME test_sub4_quality COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sub4_quality.py" "$<TARGET_FILE:vj_sub4_quality>")
# L6 physical sequence slots and injectable offload executor (CPU only tests).
vj_test(test_slot_batch_engine)
target_sources(vegajet_core PRIVATE core/offload/executor.cpp)
vj_test(test_offload_executor)
vj_test(test_batch_layout)
foreach(t test_slot_batch_engine test_batch_layout test_offload_executor)
    target_compile_options(${t} PRIVATE -UNDEBUG)
endforeach()
vj_test(test_ornith_down_offload)
target_compile_options(test_ornith_down_offload PRIVATE -UNDEBUG)

add_test(NAME test_ar_fused COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ar_fused.py")

# Sprint lanes: each lane adds its targets and tests in cmake/lanes/<lane>.cmake, so parallel lanes do not edit this file.
file(GLOB VJ_LANE_CMAKE CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/lanes/*.cmake")
foreach(vj_lane IN LISTS VJ_LANE_CMAKE)
    include("${vj_lane}")
endforeach()
