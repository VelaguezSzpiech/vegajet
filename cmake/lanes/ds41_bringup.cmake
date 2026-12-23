# DS41 bring-up (w28): pack-directory bring-up, wo_a bf16 image, swl10 object selection, Engram two-region reader,
# planar repack and DSpark shortlist wiring. CPU only; nothing here opens a device.
target_sources(vegajet_core PRIVATE core/fp8_block_bf16.cpp)
add_executable(test_ds41_bringup_units tests/test_ds41_bringup_units.cpp
               ${PROJECT_SOURCE_DIR}/core/vm_interp.cpp ${PROJECT_SOURCE_DIR}/core/vm_interp_hy4.cpp
               ${PROJECT_SOURCE_DIR}/core/vm_interp_qwen4exp.cpp)
target_link_libraries(test_ds41_bringup_units PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_ds41_bringup_units PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_bringup_units COMMAND test_ds41_bringup_units)
set_tests_properties(test_ds41_bringup_units PROPERTIES TIMEOUT 120)

# Load-time prune remap for DSpark mtp.0/1/2 (Recipe D keeps 44 of 128 original ids): sorted kept-id mapping,
# WeightStreamer router-row pruning + dense 0..43 expert bank alias, and effective n_experts in the lowered plan.
add_executable(test_ds41_mtp_prune_remap tests/test_ds41_mtp_prune_remap.cpp)
target_include_directories(test_ds41_mtp_prune_remap PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_mtp_prune_remap PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_mtp_prune_remap PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_mtp_prune_remap COMMAND test_ds41_mtp_prune_remap)
set_tests_properties(test_ds41_mtp_prune_remap PROPERTIES TIMEOUT 120)

add_executable(test_ds41_mtp_keep44 tests/test_ds41_mtp_keep44.cpp)
target_link_libraries(test_ds41_mtp_keep44 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_mtp_keep44 PRIVATE ${VJ_WARN})
add_dependencies(test_ds41_mtp_keep44 vj_fp8_pack)
add_test(NAME test_ds41_mtp_keep44
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_mtp_keep44.py"
                 "$<TARGET_FILE:vj_fp8_pack>" "$<TARGET_FILE:test_ds41_mtp_keep44>")

# Phase 2a ragged per-layer kept_experts[L]: non-uniform pack router remap, per-layer lowering attrs,
# fast-router fallback (no 136-only router on 120/160/182 layers) and per-layer report router bytes.
add_executable(test_ds41_ragged_experts tests/test_ds41_ragged_experts.cpp)
target_include_directories(test_ds41_ragged_experts PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_ragged_experts PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_ragged_experts PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_ragged_experts COMMAND test_ds41_ragged_experts)
set_tests_properties(test_ds41_ragged_experts PROPERTIES TIMEOUT 120)

# w15 DSpark Recipe D mtp.* weight upload: converted VJ_Q4_DOT8 mtp.2.markov_head.head.weight read by GemvF32
# (non-projection FP32 image) + all other converted MTP projections/expert banks through the real WeightStreamer.
add_executable(test_ds41_dspark_weight_upload tests/test_ds41_dspark_weight_upload.cpp)
target_include_directories(test_ds41_dspark_weight_upload PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_dspark_weight_upload PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_dspark_weight_upload PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_dspark_weight_upload COMMAND test_ds41_dspark_weight_upload)
set_tests_properties(test_ds41_dspark_weight_upload PROPERTIES TIMEOUT 180)

# w19 two-region Engram reader (plain IORING_OP_READ + O_DIRECT; READ_FIXED is not implemented, ntfs3 -> -EFAULT)
target_sources(vegajet_core PRIVATE core/vj_engram_iouring.cpp core/vm_ds41_engram_host.cpp core/vj_engram_prefill_cache.cpp
               core/vj_engram_t0_prefetch.cpp core/vj_engram_deep_prefetch.cpp core/engram_dma.cpp
               core/ds41_dump_hidden.cpp core/vjlg_dump.cpp)
# w32 t=0 async Engram prefetch benchmark (plain IORING_OP_READ + O_DIRECT; never touches a device node).
add_executable(bench_t0_prefetch tools/bench_t0_prefetch.cpp)
target_link_libraries(bench_t0_prefetch PRIVATE vegajet_core Threads::Threads)
target_include_directories(bench_t0_prefetch PRIVATE "${PROJECT_SOURCE_DIR}")
add_executable(test_engram_two_region tests/test_engram_two_region.cpp)
target_link_libraries(test_engram_two_region PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_engram_two_region PRIVATE ${VJ_WARN})
add_test(NAME test_engram_two_region
         COMMAND test_engram_two_region "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/engram_hash_tables.bin" "${CMAKE_BINARY_DIR}")
set_tests_properties(test_engram_two_region PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# w20 planar -> row-interleaved repack, applied at H2D upload (opt-in VEGAJET_SUBWAVE_PLANAR=1)
target_sources(vegajet_core PRIVATE core/subwave_upload.cpp)
vj_test(test_subwave_planar_upload)

# w21 32K DSpark draft-head shortlist: loader/validator + kernel-object selection (VEGAJET_DSPARK_SHORTLIST)
target_sources(vegajet_core PRIVATE core/dspark_shortlist.cpp core/dspark_dyn_shortlist.cpp)
add_executable(test_dspark_shortlist tests/test_dspark_shortlist.cpp)
target_link_libraries(test_dspark_shortlist PRIVATE vegajet_core Threads::Threads)
add_test(NAME test_dspark_shortlist COMMAND test_dspark_shortlist "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
# w88 dynamic prompt-injected shortlist (VJ_DS41_DSPARK_DYN_SHORTLIST=1, default off)
add_executable(test_dspark_dyn_shortlist tests/test_dspark_dyn_shortlist.cpp)
target_include_directories(test_dspark_dyn_shortlist PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_dspark_dyn_shortlist PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_dspark_dyn_shortlist PRIVATE ${VJ_WARN})
add_test(NAME test_dspark_dyn_shortlist COMMAND test_dspark_dyn_shortlist "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_dspark_dyn_shortlist PROPERTIES TIMEOUT 120)

add_executable(test_dspark_dyn_logits tests/test_dspark_dyn_logits.cpp)
target_link_libraries(test_dspark_dyn_logits PRIVATE vegajet_core Threads::Threads)
add_test(NAME test_dspark_dyn_logits COMMAND test_dspark_dyn_logits)

# w13 Plasm-style <1 ms AQL kernel_object hot-swap for --warm-arms: in-place pre-baked packet patching with
# fail-closed ABI/grid/SHA256SUMS preflight (synthetic 700-packet ring; CPU only, no device node).
add_executable(test_aql_kernel_hotswap tests/test_aql_kernel_hotswap.cpp)
target_include_directories(test_aql_kernel_hotswap PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_aql_kernel_hotswap PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_aql_kernel_hotswap PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_aql_kernel_hotswap COMMAND test_aql_kernel_hotswap)
set_tests_properties(test_aql_kernel_hotswap PROPERTIES TIMEOUT 60)

# w12 DSpark fast draft (VJ_DS41_DSPARK_FAST_DRAFT=1): single pre-baked AGENT/SYSTEM-fenced AQL replay planner,
# preflight guards, lowering markers and CPU numerical parity against the standard DSpark path (CPU only).
target_sources(vegajet_core PRIVATE core/ds41_dspark_fast_draft.cpp)
add_executable(test_ds41_dspark_fast_draft tests/test_ds41_dspark_fast_draft.cpp)
target_include_directories(test_ds41_dspark_fast_draft PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_dspark_fast_draft PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_dspark_fast_draft PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_dspark_fast_draft COMMAND test_ds41_dspark_fast_draft)
set_tests_properties(test_ds41_dspark_fast_draft PROPERTIES TIMEOUT 300)

# w14 DSpark lean Q2 draft levers (VEGAJET_DSPARK_MAX_EXPERTS=2, VJ_DS41_DSPARK_Q2_EXPERTS=1; both default OFF):
# lowering invariance on backbone 0..39 + verify head, mtp max_experts/router tail semantics, k7_q2 DSpark slot ABI,
# Q3->Q2 transcode parity and measured CPU top-1/top-5 draft agreement vs the full top-3 Q3 baseline.
add_executable(test_ds41_dspark_lean_q2 tests/test_ds41_dspark_lean_q2.cpp)
target_include_directories(test_ds41_dspark_lean_q2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_dspark_lean_q2 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_dspark_lean_q2 PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_dspark_lean_q2 COMMAND test_ds41_dspark_lean_q2)
set_tests_properties(test_ds41_dspark_lean_q2 PROPERTIES TIMEOUT 300)

# w11 DSpark confidence schedule + 3-way striped 32K draft-shortlist + Zero-Tax Suffix Cascade bursts (CPU only).
add_executable(test_ds41_dspark_cascade tests/test_ds41_dspark_cascade.cpp)
target_link_libraries(test_ds41_dspark_cascade PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_dspark_cascade PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_ds41_dspark_cascade COMMAND test_ds41_dspark_cascade "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")
set_tests_properties(test_ds41_dspark_cascade PROPERTIES TIMEOUT 120)

# pack-directory bring-up (vegajet bench <pack> --dry-run) + pack -> Executor binder (models lib)
target_sources(vegajet_core PRIVATE core/ds41_bringup.cpp)
target_sources(vegajet_models PRIVATE models/ds41_pack_binder.cpp)

# --dump-hidden (ds41-dump-hidden/1): npz writer structure + numpy round trip
add_executable(test_ds41_dump_hidden tests/test_ds41_dump_hidden.cpp)
target_link_libraries(test_ds41_dump_hidden PRIVATE vegajet_core Threads::Threads)
add_test(NAME test_ds41_dump_hidden COMMAND test_ds41_dump_hidden "${CMAKE_BINARY_DIR}/dump_hidden_test.npz")
add_executable(test_ds41_logits_dump tests/test_ds41_logits_dump.cpp)
target_link_libraries(test_ds41_logits_dump PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_logits_dump PRIVATE ${VJ_WARN} -UNDEBUG)
add_test(NAME test_ds41_logits_dump COMMAND test_ds41_logits_dump "${CMAKE_BINARY_DIR}/vjlg_dump_test")
if(Python3_FOUND)
    add_test(NAME test_ds41_logits_dump_kld
             COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_logits_dump_kld.py"
                     "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/vjlg_dump_test")
    set_tests_properties(test_ds41_logits_dump_kld PROPERTIES DEPENDS test_ds41_logits_dump TIMEOUT 120)
endif()
set(VJ_NUMPY_PYTHON "$ENV{VJ_NUMPY_PYTHON}")
if(NOT VJ_NUMPY_PYTHON)
    set(VJ_NUMPY_PYTHON "${Python3_EXECUTABLE}")
endif()
add_test(NAME test_ds41_dump_hidden_numpy COMMAND ${VJ_NUMPY_PYTHON} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_dump_hidden_np.py"
         "${CMAKE_BINARY_DIR}/dump_hidden_test.npz")
set_tests_properties(test_ds41_dump_hidden_numpy PROPERTIES DEPENDS test_ds41_dump_hidden SKIP_RETURN_CODE 77)

# `vegajet bench <pack> --dry-run` on the real converted pack (skipped, rc 77, when the pack is not on this machine)
set(VJ_DS41_PACK "$ENV{VJ_DS41_PACK}" CACHE PATH "converted DS41 pack directory for the dry-run gate (env VJ_DS41_PACK; empty: skipped)")
add_test(NAME test_ds41_pack_dryrun
         COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_pack_dryrun.py" $<TARGET_FILE:vegajet> "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_pack_dryrun PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# Pack -> VmEngine binder CPU dry-check against the real converted mini13 pack (skipped, rc 77, when absent).
add_executable(test_ds41_pack_binder tests/test_ds41_pack_binder.cpp)
target_link_libraries(test_ds41_pack_binder PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_ds41_pack_binder PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_pack_binder COMMAND test_ds41_pack_binder "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_pack_binder PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# DS41 chunked-prefill BAR0/AQL safety regression on the host-memory MockBackend (M=16, HC_FUSED, K7_HC_POST=0/1);
# no device node, no gpuq; skips (77) without VJ_DS41_PACK.
add_executable(test_ds41_prefill_safety tests/test_ds41_prefill_safety.cpp)
target_link_libraries(test_ds41_prefill_safety PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_prefill_safety PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_prefill_safety COMMAND test_ds41_prefill_safety "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_prefill_safety PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME test_ds41_promoted_prefill_schedule COMMAND test_ds41_prefill_safety --promoted "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_promoted_prefill_schedule PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME test_ds41_raw_boundary_bind COMMAND test_ds41_prefill_safety --raw-boundary "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_raw_boundary_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME test_ds41_raw_w40_bind COMMAND test_ds41_prefill_safety --raw-w40 "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_raw_w40_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME test_ds41_raw_w42_bind COMMAND test_ds41_prefill_safety --raw-w42 "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_raw_w42_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME test_ds41_raw_sol_bind COMMAND test_ds41_prefill_safety --raw-sol "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_raw_sol_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "VJ_DS41_RAW_WOB_AR_OVERLAP=0")
add_test(NAME test_ds41_raw_wob_ar_overlap_bind COMMAND test_ds41_prefill_safety --raw-sol "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_raw_wob_ar_overlap_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "VJ_DS41_RAW_WOB_AR_OVERLAP=1")
add_executable(test_ds41_raw_sol_v2_cpu tests/test_ds41_raw_sol_v2_cpu.cpp)
target_link_libraries(test_ds41_raw_sol_v2_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_raw_sol_v2_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_raw_sol_v2_cpu COMMAND test_ds41_raw_sol_v2_cpu "${VJ_DS41_PACK}")
add_test(NAME test_serve_ds41_pack_init COMMAND test_ds41_prefill_safety --serve-pack $<TARGET_FILE:vegajet>)
set_tests_properties(test_serve_ds41_pack_init PROPERTIES TIMEOUT 120)
add_test(NAME test_ds41_router_logits_r3k6_plan
         COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_pack_dryrun.py"
                 $<TARGET_FILE:vegajet> "${VJ_DS41_PACK}" --router-fusion)
set_tests_properties(test_ds41_router_logits_r3k6_plan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(test_ds41_attn_chain_dryrun tests/test_ds41_attn_chain_dryrun.cpp)
target_link_libraries(test_ds41_attn_chain_dryrun PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_attn_chain_dryrun PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_attn_chain_dryrun COMMAND test_ds41_attn_chain_dryrun "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_attn_chain_dryrun PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME test_ds41_raw_mega_plan COMMAND test_ds41_attn_chain_dryrun "${VJ_DS41_PACK}" --raw-mega)
set_tests_properties(test_ds41_raw_mega_plan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

add_executable(test_ds41_attn_chain_cpu tests/test_ds41_attn_chain_cpu.cpp)
target_include_directories(test_ds41_attn_chain_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_attn_chain_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_attn_chain_cpu COMMAND test_ds41_attn_chain_cpu)

add_executable(test_ds41_attn_chain_bound tests/test_ds41_attn_chain_bound.cpp)
target_link_libraries(test_ds41_attn_chain_bound PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_attn_chain_bound PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_attn_chain_bound COMMAND test_ds41_attn_chain_bound)

add_executable(test_ds41_dual_qkv_rms tests/test_ds41_dual_qkv_rms.cpp)
target_link_libraries(test_ds41_dual_qkv_rms PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_dual_qkv_rms PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_dual_qkv_rms COMMAND test_ds41_dual_qkv_rms)

# DS41 CSA / Engram standalone bind on the host-memory MockBackend (no device node, no gpuq); skips (77) without VJ_DS41_PACK.
add_executable(test_ds41_engine_bind tests/test_ds41_engine_bind.cpp)
target_link_libraries(test_ds41_engine_bind PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_engine_bind PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_engine_bind COMMAND test_ds41_engine_bind)
set_tests_properties(test_ds41_engine_bind PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# Native-FP8 grouped wo_a vs the bf16-image kernel: the same .hip compiled for the host (VJ_CPU_EMU), relL2 <= 1e-6.
add_executable(test_ds41_woa_fp8_parity tests/test_ds41_woa_fp8_parity.cpp)
target_include_directories(test_ds41_woa_fp8_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_woa_fp8_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_woa_fp8_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_woa_fp8_parity COMMAND test_ds41_woa_fp8_parity)
set_tests_properties(test_ds41_woa_fp8_parity PROPERTIES TIMEOUT 300)

# VJ_DS41_WOA_W4=1: CPU parity of the VJ_Q4_DOT8 grouped wo_a kernel against the native-FP8 reference (cos >= 0.995).
add_executable(test_ds41_woa_w4_parity tests/test_ds41_woa_w4_parity.cpp)
target_include_directories(test_ds41_woa_w4_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_woa_w4_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_woa_w4_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_woa_w4_parity COMMAND test_ds41_woa_w4_parity)
set_tests_properties(test_ds41_woa_w4_parity PROPERTIES TIMEOUT 300)

add_executable(test_ds41_bar0_l2_prefetch_cpu tests/test_ds41_bar0_l2_prefetch_cpu.cpp)
add_test(NAME test_ds41_bar0_l2_prefetch_cpu COMMAND test_ds41_bar0_l2_prefetch_cpu)

add_executable(test_ds41_trunk_woa_v3_cpu tests/test_ds41_olora_w4_v2_parity.cpp tests/ds41_olora_w4_ref.cpp)
target_compile_definitions(test_ds41_trunk_woa_v3_cpu PRIVATE TEST_WOA_V3)
target_compile_options(test_ds41_trunk_woa_v3_cpu PRIVATE -ffp-contract=off)
target_link_libraries(test_ds41_trunk_woa_v3_cpu PRIVATE vegajet_core Threads::Threads)
add_test(NAME test_ds41_trunk_woa_v3_cpu COMMAND test_ds41_trunk_woa_v3_cpu)

add_executable(test_ds41_olora_w4_v2_parity tests/test_ds41_olora_w4_v2_parity.cpp tests/ds41_olora_w4_ref.cpp)
target_link_libraries(test_ds41_olora_w4_v2_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_olora_w4_v2_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_olora_w4_v2_parity COMMAND test_ds41_olora_w4_v2_parity)
set_tests_properties(test_ds41_olora_w4_v2_parity PROPERTIES TIMEOUT 300)

# DS41 trunk GEMV design B CPU parity (2-row/wave, 2-deep raw_buffer_load_b128) against the real
# pack_f32_to_vj_q4_dot8 / pack_f32_to_vj_q8 images; VJ_TRUNK_B_FULL=1 runs the full target row counts.
add_executable(test_ds41_trunk_gemv_b_cpu tests/test_ds41_trunk_gemv_b_cpu.cpp)
target_include_directories(test_ds41_trunk_gemv_b_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_trunk_gemv_b_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_trunk_gemv_b_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_trunk_gemv_b_cpu COMMAND test_ds41_trunk_gemv_b_cpu)
set_tests_properties(test_ds41_trunk_gemv_b_cpu PROPERTIES TIMEOUT 300)
# Synthetic FP8 pack -> TP3 Engram upload/bind -> bitwise CPU replay (no external tables).
vj_test(test_ds41_batch_engram_gather_cpu)
vj_test(test_ds41_engram_kv_shard)
target_compile_options(test_ds41_engram_kv_shard PRIVATE -ffp-contract=off)
# VJ_DS41_SHARD_ENGRAM_AND_TAIL=1: CPU bit-exact TP3 Engram shard + fused raw tail parity.
vj_test(test_ds41_engram_shard_tail_cpu)
target_compile_options(test_ds41_engram_shard_tail_cpu PRIVATE -ffp-contract=off)
# VJ_DS41_QKV_W4=1 + Dual Split-K: CPU parity of the FP8 -> VJ_Q4_DOT8 wq_a / wkv transcode (cos >= 0.995 on
# 1280x5120 and 512x5120) and bit-exact split_k > 1 vs split_k = 1 for the narrow trunk GEMV.
add_executable(test_ds41_qkv_w4_parity tests/test_ds41_qkv_w4_parity.cpp)
target_include_directories(test_ds41_qkv_w4_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_qkv_w4_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_qkv_w4_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_qkv_w4_parity COMMAND test_ds41_qkv_w4_parity)
set_tests_properties(test_ds41_qkv_w4_parity PROPERTIES TIMEOUT 300)
# Offline CPU parity for the fast DS41 straight LM head (VJ_DS41_FAST_HEAD=1): exact tropical argmax across rank
# boundaries / ties / NaN / -inf / signed zeros, random logits, and W4 head replay argmax.
add_executable(test_ds41_head_cpu tests/test_ds41_head_cpu.cpp)
target_include_directories(test_ds41_head_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_head_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_head_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_head_cpu COMMAND test_ds41_head_cpu)
set_tests_properties(test_ds41_head_cpu PROPERTIES TIMEOUT 300)
add_executable(test_ds41_head_batch_cpu tests/test_ds41_head_batch_cpu.cpp)
target_include_directories(test_ds41_head_batch_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_head_batch_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_head_batch_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_head_batch_cpu COMMAND test_ds41_head_batch_cpu)
# Opt-in VJ_DS41_LMHEAD_SHORTLIST_FAST=1: FR-Spec dynamic shortlist / fused
# RMSNorm+LM-head+Wave64 tropical argmax, exact restricted-argmax CPU oracle + dispatch lineage.
add_executable(test_ds41_head_shortlist_cpu tests/test_ds41_head_shortlist_cpu.cpp)
target_include_directories(test_ds41_head_shortlist_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_head_shortlist_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_head_shortlist_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_head_shortlist_cpu COMMAND test_ds41_head_shortlist_cpu)
set_tests_properties(test_ds41_head_shortlist_cpu PROPERTIES TIMEOUT 300)

# Offline CPU parity for the 2-bit DSpark draft LM head (VJ_DS41_DSPARK_HEAD_Q2=1): bit-exact VJ_Q2_DOT8 dot
# parity against production pack_f32_to_vj_sub4, tropical BAR0 fold, and >=95% argmax agreement on synthetic logits.
add_executable(test_ds41_head_q2_cpu tests/test_ds41_head_q2_cpu.cpp)
target_include_directories(test_ds41_head_q2_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_head_q2_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_head_q2_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_head_q2_cpu COMMAND test_ds41_head_q2_cpu)
set_tests_properties(test_ds41_head_q2_cpu PROPERTIES TIMEOUT 300)
# Offline CPU parity for the two-stage lossless 2-bit screen LM head (VJ_DS41_HEAD_Q2_SCREEN=1):
# 100% top-1 / top-64 exact W4/FP16 match across M=1,4,6 on skewed logit distributions + ~2x traffic cut.
add_executable(test_ds41_head_q2_screen_cpu tests/test_ds41_head_q2_screen_cpu.cpp)
target_include_directories(test_ds41_head_q2_screen_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_head_q2_screen_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_head_q2_screen_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_head_q2_screen_cpu COMMAND test_ds41_head_q2_screen_cpu)
set_tests_properties(test_ds41_head_q2_screen_cpu PROPERTIES TIMEOUT 300)
# CPU parity of the two fused mHC kernels (vj_ds41_hc_pre_fused / vj_ds41_hc_post_ar_fused) against vj_ds41_hc_math.hpp.
add_executable(test_ds41_hc_fused_parity tests/test_ds41_hc_fused_parity.cpp)
target_include_directories(test_ds41_hc_fused_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_hc_fused_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_hc_fused_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_hc_fused_parity COMMAND test_ds41_hc_fused_parity)
set_tests_properties(test_ds41_hc_fused_parity PROPERTIES TIMEOUT 300)
# CPU parity of VJ_DS41_HC_PRE_FAST=1 (split-K hc_pre_fast + 512-thread rms_quant_pair_fast): fp32 <=1e-5,
# 100% exact int4/int8/Q8_1 bytes on the real DS4.1 shapes (d=5120, hc=4, q_lora=1280, kv_lora=512).
add_executable(test_ds41_hc_pre_fast_parity tests/test_ds41_hc_pre_fast_parity.cpp)
target_include_directories(test_ds41_hc_pre_fast_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_hc_pre_fast_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_hc_pre_fast_parity PRIVATE -ffp-contract=off -Wno-pragma-once-outside-header)
add_test(NAME test_ds41_hc_pre_fast_parity COMMAND test_ds41_hc_pre_fast_parity)
set_tests_properties(test_ds41_hc_pre_fast_parity PROPERTIES TIMEOUT 300)
foreach(t test_ds41_hc_mega_parity test_ds41_hc_mega_dry_run)
    add_executable(${t} tests/${t}.cpp)
    target_include_directories(${t} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${t} PRIVATE vegajet_core)
    target_compile_options(${t} PRIVATE ${VJ_WARN} -ffp-contract=off)
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 30)
endforeach()
# VJ_DS41_HC_MEGA_V2=1: CPU parity vs vj_ds41_hc_boundary_mega across 3 simulated TP=3 ranks and consecutive
# epochs (fp32 <=1e-5, exact Q8/Q8_1 codes/scales) + default-off plan/dispatch/HSACO-loader gating.
add_executable(test_ds41_hc_mega_v2 tests/test_ds41_hc_mega_v2.cpp)
target_include_directories(test_ds41_hc_mega_v2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_hc_mega_v2 PRIVATE vegajet_core)
target_compile_options(test_ds41_hc_mega_v2 PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_hc_mega_v2 COMMAND test_ds41_hc_mega_v2)
set_tests_properties(test_ds41_hc_mega_v2 PROPERTIES TIMEOUT 120)
# CPU parity of the fused FFN->Attn boundary (VJ_DS41_FUSE_ATTN_BOUNDARY=1): FFN hc_post + next-layer Attn hc_pre +
# RMSNorm(eps 1e-20) + Q8 image, bit-exact against the separate stages and <=1e-6 against double precision.
add_executable(test_ds41_attn_boundary_cpu tests/test_ds41_attn_boundary_cpu.cpp)
target_include_directories(test_ds41_attn_boundary_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_attn_boundary_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_attn_boundary_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_attn_boundary_cpu COMMAND test_ds41_attn_boundary_cpu)
set_tests_properties(test_ds41_attn_boundary_cpu PROPERTIES TIMEOUT 300)

# DS41 tiny standalone RmsF32 + Sub4/Q8 parity (mA 1-WG kernel; VJ_DS41_RMS_QUANT=1) on dims 512, 1280, 5120.
add_executable(test_ds41_rms_quant_cpu tests/test_ds41_rms_quant_cpu.cpp)
target_include_directories(test_ds41_rms_quant_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_rms_quant_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_rms_quant_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_rms_quant_cpu COMMAND test_ds41_rms_quant_cpu)
set_tests_properties(test_ds41_rms_quant_cpu PROPERTIES TIMEOUT 300)
# VJ_DS41_ROPE_FUSE=1: CPU parity of the batched vj_ds41_rope_tail_multi kernel (1..5 independent rope tasks, relL2 <= 1e-6).
add_executable(test_ds41_rope_multi_parity tests/test_ds41_rope_multi_parity.cpp)
target_include_directories(test_ds41_rope_multi_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_rope_multi_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_rope_multi_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_rope_multi_parity COMMAND test_ds41_rope_multi_parity)
set_tests_properties(test_ds41_rope_multi_parity PROPERTIES TIMEOUT 300)

# VJ_DS41_FAST_MISC=1: CPU parity of the fast fp4_row / idx_select kernels against the original kernels.
add_executable(test_ds41_fast_misc_cpu tests/test_ds41_fast_misc_cpu.cpp)
target_include_directories(test_ds41_fast_misc_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_fast_misc_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_fast_misc_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_fast_misc_cpu COMMAND test_ds41_fast_misc_cpu)
set_tests_properties(test_ds41_fast_misc_cpu PROPERTIES TIMEOUT 300)

# DS41 fused fp32->bf16 + window ring write parity (VJ_DS41_RING_FUSE=1): identical ring bytes vs the two-launch chain.
add_executable(test_ds41_ring_fuse_cpu tests/test_ds41_ring_fuse_cpu.cpp)
target_include_directories(test_ds41_ring_fuse_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_ring_fuse_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_ring_fuse_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_ring_fuse_cpu COMMAND test_ds41_ring_fuse_cpu)
set_tests_properties(test_ds41_ring_fuse_cpu PROPERTIES TIMEOUT 300)

# DS41 fused rope_tail_multi + ring_fuse parity (VJ_DS41_FUSE_ROPE_RING=1): identical ring bytes and rotated rows.
add_executable(test_ds41_rope_ring_fused_cpu tests/test_ds41_rope_ring_fused_cpu.cpp)
target_include_directories(test_ds41_rope_ring_fused_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_rope_ring_fused_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_rope_ring_fused_cpu PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_rope_ring_fused_cpu COMMAND test_ds41_rope_ring_fused_cpu)
set_tests_properties(test_ds41_rope_ring_fused_cpu PROPERTIES TIMEOUT 300)

# Wide row arithmetic runs unconditionally. Only the TP3 packet capture requires a pack.
add_executable(test_ds41_verify_m12_packets_cpu tests/test_ds41_verify_m12_packets_cpu.cpp)
target_link_libraries(test_ds41_verify_m12_packets_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_m12_packets_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_m12_rows_cpu COMMAND test_ds41_verify_m12_packets_cpu --math)
add_test(NAME test_ds41_verify_m12_packets_cpu COMMAND test_ds41_verify_m12_packets_cpu "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_verify_m12_packets_cpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME test_ds41_verify_batch_engram_packets_cpu COMMAND test_ds41_verify_m12_packets_cpu "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_verify_batch_engram_packets_cpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
    ENVIRONMENT "VJ_DS41_VERIFY_BATCH_ENGRAM_GATHER=1")
# W88: VJ_DS41_VERIFY_TREE=1 on the real pack plan (DSpark V3): arming report + tree-twin-only M=6 passes.
add_test(NAME test_ds41_verify_tree_realpack_cpu COMMAND test_ds41_verify_m12_packets_cpu --tree "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_verify_tree_realpack_cpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME test_ds41_verify_macro_packets_cpu COMMAND test_ds41_verify_m12_packets_cpu "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_verify_macro_packets_cpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
    ENVIRONMENT "VJ_DS41_VERIFY_MACRO_FUSE=1")
add_test(NAME test_ds41_verify_collapse_packets_cpu COMMAND test_ds41_verify_m12_packets_cpu "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_verify_collapse_packets_cpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
    ENVIRONMENT "VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1")

# VJ_DS41_VERIFY_LAUNCH_COLLAPSE host pass, fused phase coverage and ticket protocol (no pack, no device).
add_executable(test_ds41_verify_collapse_cpu tests/test_ds41_verify_collapse_cpu.cpp)
target_link_libraries(test_ds41_verify_collapse_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_verify_collapse_cpu PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_verify_collapse_cpu COMMAND test_ds41_verify_collapse_cpu)
set_tests_properties(test_ds41_verify_collapse_cpu PROPERTIES TIMEOUT 120)

# VJ_DS41_IKEY_MXFP4=1: packed MXFP4 indexer keys are bit-identical to the fp32 E8M0-32 image (format, device lane
# order, scores, top-512 / candidate masks, fused raw replay, packers, 40-layer lowering). CPU only.
add_executable(test_ds41_ikey_mx4_cpu tests/test_ds41_ikey_mx4_cpu.cpp)
target_link_libraries(test_ds41_ikey_mx4_cpu PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_ikey_mx4_cpu PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_ikey_mx4_cpu COMMAND test_ds41_ikey_mx4_cpu)
set_tests_properties(test_ds41_ikey_mx4_cpu PROPERTIES TIMEOUT 300)
add_test(NAME test_ds41_ikey_mx4_tree_cpu COMMAND test_ds41_ikey_mx4_cpu --tree)
set_tests_properties(test_ds41_ikey_mx4_tree_cpu PROPERTIES ENVIRONMENT
    "VJ_DS41_PROSE_ADAPTIVE_TREE=1;VJ_DS41_IKEY_MXFP4=1")

# Offline 40-layer per-rank VRAM budget (setup_replica allocation math on the MockBackend, no upload); skips (77) without VJ_DS41_PACK.
add_executable(test_ds41_dual_plan_raw tests/test_ds41_dual_plan_raw.cpp)
target_link_libraries(test_ds41_dual_plan_raw PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_dual_plan_raw PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_dual_plan_raw_indexed COMMAND test_ds41_dual_plan_raw "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_dual_plan_raw_indexed PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
                     ENVIRONMENT "VJ_DS41_SEEDED_RAW_FAST_REPLAY=1")
add_test(NAME test_ds41_dual_plan_raw COMMAND test_ds41_dual_plan_raw "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_dual_plan_raw PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
    ENVIRONMENT "VEGAJET_TP=3;VEGAJET_DSPARK_SHORTLIST=${CMAKE_CURRENT_SOURCE_DIR}/tests/data/dspark_shortlist_32k.bin")

vj_test(test_ds41_fitq_verify_cpu)
vj_test(test_ds41_fitq_gu_m_cpu)
vj_test(test_ds41_fitq_gu_g37_cpu)
target_compile_options(test_ds41_fitq_gu_m_cpu PRIVATE -ffp-contract=off)
add_executable(test_ds41_fitq_vram_fit tests/test_ds41_fitq_vram_fit.cpp)
target_link_libraries(test_ds41_fitq_vram_fit PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_fitq_vram_fit PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_fitq_vram_fit COMMAND test_ds41_fitq_vram_fit "${VJ_DS41_PACK}")
# W7 explicitly disables the shortlist; the defaults resolver therefore no longer
# promotes the straight draft used by its compact-layout reference measurement.
set_tests_properties(test_ds41_fitq_vram_fit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
    ENVIRONMENT "VJ_DS41_DSPARK_STRAIGHT=1")

# The bundled CSV is the sizing-column subset; the full blueprint layers.csv works unchanged.
set(VJ_DS41_LEDGER_CSV "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ds41_98pct_layers.csv" CACHE FILEPATH "DS41 rank ledger schedules")
add_executable(test_ds41_98pct_rank_ledger tests/test_ds41_98pct_rank_ledger.cpp)
target_link_libraries(test_ds41_98pct_rank_ledger PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_98pct_rank_ledger PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_fitq_giga_cpu COMMAND test_ds41_98pct_rank_ledger --giga)
add_test(NAME test_ds41_fitq_giga_wide_cpu COMMAND test_ds41_98pct_rank_ledger --giga-wide)
add_test(NAME test_ds41_fitq_giga_rescue_cpu COMMAND test_ds41_98pct_rank_ledger --giga-rescue)
add_test(NAME test_ds41_recipe_e_rescue_cpu COMMAND test_ds41_98pct_rank_ledger --recipe-e-rescue)
add_test(NAME test_ds41_fitq_giga_fused_cpu COMMAND test_ds41_98pct_rank_ledger --giga-fused)
add_test(NAME test_ds41_98pct_rank_ledger COMMAND test_ds41_98pct_rank_ledger "${VJ_DS41_PACK}" "${VJ_DS41_LEDGER_CSV}")
set_tests_properties(test_ds41_98pct_rank_ledger PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME test_ds41_fitq_t3_e2e
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ds41_fitq_t3_e2e.py"
            $<TARGET_FILE:vj_fp8_pack> $<TARGET_FILE:test_ds41_98pct_rank_ledger> "${VJ_DS41_PACK}" "${VJ_DS41_LEDGER_CSV}")
set_tests_properties(test_ds41_fitq_t3_e2e PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE)

add_executable(test_ds41_40l_vram_fit tests/test_ds41_40l_vram_fit.cpp)
target_link_libraries(test_ds41_40l_vram_fit PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_40l_vram_fit PRIVATE ${VJ_WARN})
add_test(NAME test_ds41_40l_vram_fit COMMAND test_ds41_40l_vram_fit "${VJ_DS41_PACK}")
# Use production TP3 wo_a striping for the 30.2 GiB leg; the legacy BF16 leg forces it off.
set_tests_properties(test_ds41_40l_vram_fit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
    ENVIRONMENT "VJ_DS41_WOA_TP3=1")
add_test(NAME test_ds41_40l_vram_fit_m12 COMMAND test_ds41_40l_vram_fit "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_40l_vram_fit_m12 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
    ENVIRONMENT "VJ_FIT_M12=1;VJ_FIT_CTX=2048")
add_test(NAME test_ds41_40l_vram_fit_cone_1m COMMAND test_ds41_40l_vram_fit "${VJ_DS41_PACK}")
set_tests_properties(test_ds41_40l_vram_fit_cone_1m PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600
    ENVIRONMENT "VJ_FIT_CONE_1M=1")

# Opus Spec 1 k=7 MoE: CPU parity of the shared codec / SwiGLU / combine / FP16-wire math against the production VJ_Q3_DOT8 / VJ_Q4_DOT8 packers.
add_executable(test_ds41_k7_moe tests/test_ds41_k7_moe.cpp)
target_link_libraries(test_ds41_k7_moe PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_ds41_k7_moe PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_k7_moe COMMAND test_ds41_k7_moe)
set_tests_properties(test_ds41_k7_moe PROPERTIES TIMEOUT 300)

add_executable(test_ds41_k7_ultra_parity tests/test_ds41_k7_ultra_parity.cpp)
target_include_directories(test_ds41_k7_ultra_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_k7_ultra_parity PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_k7_ultra_parity COMMAND test_ds41_k7_ultra_parity)

# DS41 MoE turbo options (all default OFF): VEGAJET_DS41_MAX_EXPERTS=4|5 (+ TOPP) raw M=1 standard/fused router
# and verify M=4/6 slot parity, VJ_DS41_HYBRID_Q2_LAYERS parser + Q3->Q2 load-time transcode parity + layer dispatch.
add_executable(test_ds41_moe_turbo tests/test_ds41_moe_turbo.cpp)
target_include_directories(test_ds41_moe_turbo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_moe_turbo PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_moe_turbo PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_moe_turbo COMMAND test_ds41_moe_turbo)
set_tests_properties(test_ds41_moe_turbo PROPERTIES TIMEOUT 300)

# Staged VJ_Q2_DOT8 k7 MoE kernel CPU parity: zero-LUT bit-plane v_dot8_i32_i4 block/row dot bit-exact
# against production pack_f32_to_vj_sub4(VJ_Q2_DOT8) and the scalar VJ_Q2_DOT8 reference dot product.
add_executable(test_ds41_k7_q2_cpu tests/test_ds41_k7_q2_cpu.cpp)
target_include_directories(test_ds41_k7_q2_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_k7_q2_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_k7_q2_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_k7_q2_cpu COMMAND test_ds41_k7_q2_cpu)
set_tests_properties(test_ds41_k7_q2_cpu PROPERTIES TIMEOUT 300)

# VJ_DS41_TAG_MRI=1: zero-sync hardware timestamp aggregation/conversion math (25 MHz s_memrealtime ticks).
add_executable(test_ds41_tag_mri tests/test_ds41_tag_mri.cpp)
target_include_directories(test_ds41_tag_mri PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_tag_mri PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_tag_mri PRIVATE -UNDEBUG)
add_test(NAME test_ds41_tag_mri COMMAND test_ds41_tag_mri)
set_tests_properties(test_ds41_tag_mri PROPERTIES TIMEOUT 60)

# VJ_DS41_ROUTER_GEMV=1: fused ffn_norm RMS + router GEMV parity (shared kernel math vs fp64, 24 / 136 / 384 experts).
add_executable(test_ds41_router_gemv tests/test_ds41_router_gemv.cpp)
target_link_libraries(test_ds41_router_gemv PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_ds41_router_gemv PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_gemv COMMAND test_ds41_router_gemv)
set_tests_properties(test_ds41_router_gemv PROPERTIES TIMEOUT 300)
# VJ_DS41_ROUTER_FUSED=1: single-pass norm + router GEMV + wave64 DPP bitonic Top-6 parity (ids/weights bit-exact
# against vj_router_math.h, fr/lg vs fp64; 24 / 136 / 384 experts, top-3 / top-6, bf16 / f32, exact ties).
add_executable(test_ds41_router_fused_cpu tests/test_ds41_router_fused_cpu.cpp)
target_include_directories(test_ds41_router_fused_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_router_fused_cpu PRIVATE vegajet_models Threads::Threads)
target_compile_options(test_ds41_router_fused_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_fused_cpu COMMAND test_ds41_router_fused_cpu)
set_tests_properties(test_ds41_router_fused_cpu PROPERTIES TIMEOUT 300)
# VJ_DS41_ROUTER_136_ULTRA=1: Recipe-D 136-expert fused raw-logits + zero-LDS Wave64 DPP Top-6 parity,
# 100 random + adversarial selector vectors vs r3k6, multi-WG arrival simulation, default-off plan invariance.
add_executable(test_ds41_router_136_ultra tests/test_ds41_router_136_ultra.cpp)
target_include_directories(test_ds41_router_136_ultra PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_router_136_ultra PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_router_136_ultra PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_router_136_ultra COMMAND test_ds41_router_136_ultra)
set_tests_properties(test_ds41_router_136_ultra PROPERTIES TIMEOUT 300)

# VJ_DS41_SCRATCH_ALIAS=1: lifetime / size guard predicates for aliased temporary workspaces.
add_executable(test_ds41_scratch_alias tests/test_ds41_scratch_alias.cpp)
target_link_libraries(test_ds41_scratch_alias PRIVATE vegajet_core Threads::Threads)
add_test(NAME test_ds41_scratch_alias COMMAND test_ds41_scratch_alias)
set_tests_properties(test_ds41_scratch_alias PROPERTIES TIMEOUT 60)

# VJ_DS41_MINIMAX_TP3=1: asymmetric 35/30/35 % TP=3 split geometry + bit-exact CPU merge parity.
add_executable(test_ds41_minimax_tp3 tests/test_ds41_minimax_tp3.cpp)
target_link_libraries(test_ds41_minimax_tp3 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_minimax_tp3 PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_minimax_tp3 COMMAND test_ds41_minimax_tp3)
set_tests_properties(test_ds41_minimax_tp3 PROPERTIES TIMEOUT 120)

# VJ_DS41_SHARD_ATTN_TP3=1: exact ceil/floor head partition (64 -> 22/21/21) and CPU parity of the sharded
# wq_b -> RoPE -> csa_attn -> group-sliced wo_a -> wo_b K block sum vs the replicated full-head reference.
add_executable(test_ds41_shard_attn_tp3 tests/test_ds41_shard_attn_tp3.cpp)
target_include_directories(test_ds41_shard_attn_tp3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_shard_attn_tp3 PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_shard_attn_tp3 PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_shard_attn_tp3 COMMAND test_ds41_shard_attn_tp3)
set_tests_properties(test_ds41_shard_attn_tp3 PROPERTIES TIMEOUT 600)

# VJ_DS41_WOA_TP3: sum over ranks of wo_b strip @ wo_a strip (real native-FP8 kernel, host-compiled) == whole wo_b @ wo_a, relL2 < 1e-5.
add_executable(test_ds41_woa_tp3_parity tests/test_ds41_woa_tp3_parity.cpp)
target_include_directories(test_ds41_woa_tp3_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_woa_tp3_parity PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_woa_tp3_parity PRIVATE -ffp-contract=off)
add_test(NAME test_ds41_woa_tp3_parity COMMAND test_ds41_woa_tp3_parity)
set_tests_properties(test_ds41_woa_tp3_parity PROPERTIES TIMEOUT 1200)  # host-emulated kernel: ~4 min

# DS41 verify 2D register-tiled weight-once dense trunk GEMV (VJ_DS41_VERIFY_REG_TILE=1): CPU parity across M=2..6
# against M independent M=1 calls and production vj_ds41_trunk_gemv_b, fused-Q prologue parity, and the LDS/VGPR/
# spill/lds_dword/s_bfe_i64/hidden_block_count_x code-object gates on vj_ds41_verify_dense_tile_m4/m6.
add_executable(test_ds41_verify_reg_tile_cpu tests/test_ds41_verify_reg_tile_cpu.cpp)
target_include_directories(test_ds41_verify_reg_tile_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(test_ds41_verify_reg_tile_cpu PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_ds41_verify_reg_tile_cpu PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_ds41_verify_reg_tile_cpu COMMAND test_ds41_verify_reg_tile_cpu)
add_test(NAME test_ds41_verify_dense_tile COMMAND test_ds41_verify_reg_tile_cpu)
set_tests_properties(test_ds41_verify_reg_tile_cpu PROPERTIES TIMEOUT 300)

# w12 strict-gate negatives: all six crash/safety gates fail closed with a clear diagnostic, using synthetic
# bad inputs in a temporary build subdirectory (cleaned on exit). Offline only; no device node.
if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strict_gate_negatives.py")
    set(VJ_STRICT_GATE_NEG_ARGS)
    if(VEGAJET_HIPCC)
        list(APPEND VJ_STRICT_GATE_NEG_ARGS --hipcc "${VEGAJET_HIPCC}")
    endif()
    if(VEGAJET_OFFLOAD_BUNDLER)
        list(APPEND VJ_STRICT_GATE_NEG_ARGS --bundler "${VEGAJET_OFFLOAD_BUNDLER}")
    endif()
    if(CMAKE_CXX_COMPILER)
        list(APPEND VJ_STRICT_GATE_NEG_ARGS --cxx "${CMAKE_CXX_COMPILER}")
    endif()
    add_test(NAME test_strict_gate_negatives
             COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strict_gate_negatives.py"
                     ${VJ_STRICT_GATE_NEG_ARGS}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_strict_gate_negatives PROPERTIES TIMEOUT 300
                         ENVIRONMENT "VJ_GATE_TMP_ROOT=${CMAKE_CURRENT_BINARY_DIR}")
endif()

# w14 opt-in parallel cold-loader (VJ_FAST_LOAD_THREADS, default 4): parallel pread + FP8->W4 repack + .vjpack
# per-rank upload parity, 2 GiB staging cap, and tools/vj_strict_gate.py --audit on vj_ds41_k7_moe.hsaco.
add_executable(test_fast_cold_loader tests/test_fast_cold_loader.cpp)
target_include_directories(test_fast_cold_loader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_link_libraries(test_fast_cold_loader PRIVATE vegajet_core Threads::Threads)
target_compile_options(test_fast_cold_loader PRIVATE ${VJ_WARN} -UNDEBUG -ffp-contract=off)
add_test(NAME test_fast_cold_loader
         COMMAND test_fast_cold_loader "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}")
set_tests_properties(test_fast_cold_loader PROPERTIES TIMEOUT 120)

add_executable(test_ds41_verify_table_rebind tests/test_ds41_verify_table_rebind.cpp)
target_link_libraries(test_ds41_verify_table_rebind PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_verify_table_rebind PRIVATE ${VJ_WARN})
add_executable(test_ds41_root_policy tests/test_ds41_root_policy.cpp)
target_include_directories(test_ds41_root_policy PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME test_ds41_root_policy COMMAND test_ds41_root_policy ${PROJECT_SOURCE_DIR}/tests/data/ds41_root_policy_trace.txt)
add_executable(test_ds41_prefix_dual_turns tests/test_ds41_prefix_dual_turns.cpp)
target_link_libraries(test_ds41_prefix_dual_turns PRIVATE vegajet_core vegajet_models Threads::Threads)
target_compile_options(test_ds41_prefix_dual_turns PRIVATE ${VJ_WARN})
