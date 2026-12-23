# DS41-1214 Step 0 (ported from w16): safetensors/pack tooling for the 1214 checkpoint. CPU only, no device opened.
vj_test(test_safetensors_reader)
vj_test(test_layer_plan_latent)
vj_test(test_vjpack_index)
add_executable(vj_scale_audit tools/vj_scale_audit.cpp)
target_link_libraries(vj_scale_audit PRIVATE vegajet_core)
add_executable(vj_fp8_pack tools/vj_fp8_pack.cpp tools/fitq_t3.cpp)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set_source_files_properties(tools/fitq_t3.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c;-ffp-contract=off")
endif()
target_link_libraries(vj_fp8_pack PRIVATE vegajet_core)
target_compile_options(vj_fp8_pack PRIVATE ${VJ_WARN})

# Exercise the integer search and ordered VJH1 phases without linking HIP.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_executable(fitq_gpu_emulate EXCLUDE_FROM_ALL tools/bench_fitq_gpu.cpp tools/fitq_t3.cpp
                   tools/vj_fitq_gpu_accel.hip)
    set_source_files_properties(tools/vj_fitq_gpu_accel.hip PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
    target_compile_definitions(fitq_gpu_emulate PRIVATE VJ_FITQ_GPU FITQ_EMULATE)
    target_compile_options(fitq_gpu_emulate PRIVATE -ffp-contract=off)
    target_include_directories(fitq_gpu_emulate PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()

# Opt in independently of the inference runtime. Specify the architecture even
# on the host-only build machine; never probe for GPUs during configuration.
option(VEGAJET_FITQ_GPU "Build the gfx906 HIP FITQ packer and Card-0 test" OFF)
if(VEGAJET_FITQ_GPU)
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        message(FATAL_ERROR "FITQ GPU staging requires x86-64 AVX2/F16C")
    endif()
    set(fitq_obj "${CMAKE_CURRENT_BINARY_DIR}/vj_fitq_gpu_accel.o")
    add_custom_command(OUTPUT "${fitq_obj}"
        COMMAND "${VEGAJET_ROCM_PATH}/bin/hipcc" --offload-arch=gfx906 -O3 -std=c++17
                -ffp-contract=off -fno-gpu-flush-denormals-to-zero -DVJ_FITQ_GPU
                -c "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_fitq_gpu_accel.hip" -o "${fitq_obj}"
        DEPENDS tools/vj_fitq_gpu_accel.hip tools/fitq_gpu.hpp tools/fitq_t3.hpp VERBATIM)
    add_library(fitq_accel STATIC "${fitq_obj}")
    set_target_properties(fitq_accel PROPERTIES LINKER_LANGUAGE CXX)
    target_compile_definitions(fitq_accel INTERFACE VJ_FITQ_GPU)
    target_link_libraries(fitq_accel PUBLIC "${VEGAJET_ROCM_PATH}/lib/libamdhip64.so" Threads::Threads)
    target_link_libraries(vj_fp8_pack PRIVATE fitq_accel)
    foreach(tool bench_fitq_gpu fitq_gpu_reference)
        add_executable(${tool} tools/bench_fitq_gpu.cpp tools/fitq_t3.cpp)
        target_include_directories(${tool} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endforeach()
    target_link_libraries(bench_fitq_gpu PRIVATE fitq_accel)
    target_compile_definitions(fitq_gpu_reference PRIVATE FITQ_WRITE_REFERENCE)
endif()
add_test(NAME test_trunk_w4_pack
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_trunk_w4_pack.py"
                 "$<TARGET_FILE:vj_fp8_pack>" "${CMAKE_CURRENT_SOURCE_DIR}/tools/vj_tiny_struct_gen.py")
set_tests_properties(test_trunk_w4_pack PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME test_i8_packed_fp4
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_i8_packed_fp4.py" "$<TARGET_FILE:vj_fp8_pack>")
add_test(NAME test_vj_fp8_pack_overlay
         COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vj_fp8_pack_overlay.py"
                 "$<TARGET_FILE:vj_fp8_pack>")
add_test(NAME test_vj_fp8_pack_resume
         COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vj_fp8_pack_resume.py"
                 "$<TARGET_FILE:vj_fp8_pack>")
set_tests_properties(test_vj_fp8_pack_resume PROPERTIES SKIP_RETURN_CODE 77)
add_executable(qronos_decode tests/qronos_decode.cpp)
target_link_libraries(qronos_decode PRIVATE vegajet_core)
add_test(NAME test_q3_qronos
         COMMAND Python3::Interpreter -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_q3_qronos.py"
                 "$<TARGET_FILE:vj_fp8_pack>" "$<TARGET_FILE:qronos_decode>")
# w33: the expert-prune rule must leave a 24-float mHC base alone (24 experts in the block is not a reason to slice it)
add_test(NAME test_hc_base_no_truncate
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hc_base_no_truncate.py" "$<TARGET_FILE:vj_fp8_pack>")
# FP4 (E2M1) under UE8M0 block scales, and the deterministic blockwise Hadamard rotation the pack tool records.
vj_test(test_fp4_ue8m0)
vj_test(test_block_rotation)

# DS41 lowering + loader name map (model-specific lives in models/ds41_names and core/vm_lower_ds41*).
target_sources(vegajet_core PRIVATE models/ds41_names.cpp core/vm_lower_ds41.cpp
               core/vm_lower_ds41_report.cpp
               core/vm_lower_ds41_cli.cpp core/vm_ds41_dispatch.cpp)
vj_test(test_vm_ds41_dispatch)
vj_test(test_ds41_aql_fences)
vj_test(test_ds41_aql_moe)
vj_test(test_ds41_router_onepass_cpu)
target_compile_options(test_ds41_router_onepass_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_router_super_cpu tests/test_ds41_router_onepass_cpu.cpp)
target_link_libraries(test_ds41_router_super_cpu PRIVATE vegajet_core)
target_include_directories(test_ds41_router_super_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(test_ds41_router_super_cpu PRIVATE VJ_TEST_ROUTER_SUPER)
target_compile_options(test_ds41_router_super_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_super_cpu COMMAND test_ds41_router_super_cpu)

add_executable(test_ds41_hc_boundary_v3_cpu tests/test_ds41_hc_mega_v2.cpp)
target_link_libraries(test_ds41_hc_boundary_v3_cpu PRIVATE vegajet_core)
target_include_directories(test_ds41_hc_boundary_v3_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(test_ds41_hc_boundary_v3_cpu PRIVATE VJ_TEST_HC_BOUNDARY_V3)
target_compile_options(test_ds41_hc_boundary_v3_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_hc_boundary_v3_cpu COMMAND test_ds41_hc_boundary_v3_cpu)
add_executable(test_ds41_router_r3k6_cpu tests/test_ds41_router_r3k6_cpu.cpp)
target_include_directories(test_ds41_router_r3k6_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_router_r3k6_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_r3k6_cpu COMMAND test_ds41_router_r3k6_cpu)
# VJ_DS41_VERIFY_ROUTER_ONEPASS=1: one-launch M=4/6 BF16 logits + Wave64 DPP Top-6 parity vs V2 for 136/384 experts.
add_executable(test_ds41_verify_router_onepass_cpu tests/test_ds41_verify_router_onepass_cpu.cpp)
target_include_directories(test_ds41_verify_router_onepass_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_router_onepass_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_router_onepass_cpu COMMAND test_ds41_verify_router_onepass_cpu)
set_tests_properties(test_ds41_verify_router_onepass_cpu PROPERTIES TIMEOUT 300)
# VJ_DS41_VERIFY_QKV_DUAL=1: vj_verify_dense_v3_m4/m6_dual bit-exact CPU parity vs production trunk GEMV.
add_executable(test_ds41_verify_qkv_dual_cpu tests/test_ds41_verify_qkv_dual_cpu.cpp)
target_include_directories(test_ds41_verify_qkv_dual_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_qkv_dual_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_qkv_dual_cpu COMMAND test_ds41_verify_qkv_dual_cpu)
set_tests_properties(test_ds41_verify_qkv_dual_cpu PROPERTIES TIMEOUT 600)
# Opt-in 136-expert Wave64 DPP Top-6 router (VJ_DS41_ROUTER_DPP_136=1): CPU parity vs r3k6 + default-off dispatch invariance.
add_executable(test_ds41_router_dpp_136 tests/test_ds41_router_dpp_136.cpp)
target_include_directories(test_ds41_router_dpp_136 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_router_dpp_136 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_router_dpp_136 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_dpp_136 COMMAND test_ds41_router_dpp_136)
set_tests_properties(test_ds41_router_dpp_136 PROPERTIES TIMEOUT 300)
vj_test(test_ds41_raw_router_and_trunk_v2)
target_compile_options(test_ds41_raw_router_and_trunk_v2 PRIVATE -ffp-contract=off)
vj_test(test_ds41_names)
add_executable(test_vm_lower_ds41 tests/test_vm_lower_ds41.cpp)
target_link_libraries(test_vm_lower_ds41 PRIVATE vegajet_core)
target_compile_options(test_vm_lower_ds41 PRIVATE ${VJ_WARN} -UNDEBUG)
# Opt in to the 1214 headers fixture explicitly; skipped (77) when absent.
set(VJ_DS41_FIXTURE "$ENV{VJ_DS41_FIXTURE}" CACHE PATH "directory with the real 1214 config.json + safetensors headers")
add_test(NAME test_vm_lower_ds41 COMMAND test_vm_lower_ds41 ${VJ_DS41_FIXTURE})
set_tests_properties(test_vm_lower_ds41 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# w33: mHC pre-mix pipeline order (w29 Trap 4a) + the two config.json spellings / MTP router / VJ_DS41_* toggles (w29 s3)
foreach(t test_mhc_pipeline_skew test_ds41_config_aliases)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE vegajet_core)
    target_compile_options(${t} PRIVATE ${VJ_WARN} -UNDEBUG)
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 60)
endforeach()

# Opus MLA_VK_SEAM_SPEC s3/s4 dispatch packers (CSA core ops, csa_attn, engram): layouts, patch offsets, fail-closed refusals.
vj_test(test_ds41_csa_dispatch)
# DS41 large-M prefill suite host contract (ABI sizes, launch grids/24 B kernargs, DS41 CSR oracle).
vj_test(test_ds41_prefill_suite)
target_include_directories(test_ds41_prefill_suite PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ops/kernels")
# CPU numeric parity for the three prefill kernels (numpy emulation vs float64 references + object gate).
add_test(NAME test_ds41_prefill_parity
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_ds41_prefill_suite.py")
set_tests_properties(test_ds41_prefill_parity PROPERTIES TIMEOUT 600)
