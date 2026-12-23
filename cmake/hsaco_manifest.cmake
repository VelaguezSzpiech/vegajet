# SPDX-License-Identifier: AGPL-3.0-only
# The single registration manifest for every .hsaco code object (69 entries, registration order = build order).
#
# Both code-object paths read this file and nothing else:
#   * native hipcc path   CMakeLists.txt creates gated hsaco_<name> / <name>_hsaco targets (vj_hsaco_gate +
#                         vj_isa_scan) for every entry whose WHEN_EXISTS files are present, and the aggregate
#                         `vegajet_hsacos` depends on all of them, lane kernels included.
#   * upstream clang path cmake/lanes/vj212.cmake creates upstream_<name> for every entry that is not in
#                         VJ212_UPSTREAM_BLOCKED, with the same flags.
# Add a kernel by adding one vj_hsaco_register() call here (API and error rules: cmake/hsaco_registry.cmake).
# vj_add_hsaco() refuses a name that is not registered below, so a kernel can neither be built natively
# without the upstream job seeing it nor the reverse. Do not call vj_add_hsaco() from lane files.
#
# LANE records where the registration used to live: `root` = top-level CMakeLists.txt, otherwise the lane
# file stem (cmake/lanes/<lane>.cmake). WHEN_EXISTS keeps the existing optional-family conditions.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/hsaco_registry.cmake")

vj_hsaco_register(NAME vj_sub4_dot8 SRC ops/kernels/vj_sub4_dot8.hip LANE root)
# Equation 2 MoE expert-union kernels: a standalone code object, never folded into vj_universal_vm.
vj_hsaco_register(NAME vj_moe_eq2 SRC ops/kernels/vj_moe_eq2.hip LANE root FLAGS -Wno-pragma-once-outside-header)
vj_hsaco_register(NAME vj_verify_moe SRC ops/kernels/vj_verify_moe.hip LANE root)
vj_hsaco_register(NAME vj_milo SRC ops/kernels/vj_milo.hip LANE root)
vj_hsaco_register(NAME vj_kfd_base SRC ops/kernels/vj_kfd_base.hip LANE root)
vj_hsaco_register(NAME vj_quant_ops SRC ops/kernels/vj_quant_ops.hiph LANE root
                  FLAGS -Wno-pragma-once-outside-header -x hip)
vj_hsaco_register(NAME vj_ornith_l4 SRC ops/kernels/vj_ornith_l4.hip LANE root)
vj_hsaco_register(NAME vj_kvq SRC ops/kernels/vj_kvq.hip LANE root FLAGS -fno-unroll-loops)
vj_hsaco_register(NAME vj_kv_flash_ops SRC ops/kernels/vj_kv_flash_ops.hiph LANE root
                  FLAGS -Wno-pragma-once-outside-header -x hip)
vj_hsaco_register(NAME vj_ssm_neumann_ops SRC ops/kernels/vj_ssm_neumann_ops.hiph LANE root
                  FLAGS -Wno-pragma-once-outside-header -x hip)
vj_hsaco_register(NAME vegajet_megakernel_vm SRC ops/kernels/vegajet_megakernel_vm.hip LANE root)
# Promoted out of universal_draft/: this is the copy that carries the descriptor-validity fixes and
# the one every consumer below must build. Registering the draft copy here shipped a stale kernel
# whose invalid-geometry guards reported success. The target name is unchanged because
# ${VEGAJET_HSACO_DIR}/vj_universal_vm.hsaco is referenced by the VM test runner and lane files.
# -disable-machine-licm is not an optimisation preference here: the LICM build spills SGPRs into VGPR lanes
# in 7 of the 9 block kernels, and an SGPR spill steals the lanes the occupancy budget is computed from, so
# vj_hsaco_gate refuses it. The twin below (vj_universal_vm_nolicm, same source and flags) is the name the
# KFD loader opens.
vj_hsaco_register(NAME vj_universal_vm SRC ops/kernels/vj_universal_vm.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_universal_vm.hip
                  MISSING_MESSAGE "ops/kernels/vj_universal_vm.hip is missing: the universal VM target cannot be registered"
                  FLAGS -mllvm -disable-machine-licm)
# Eq3 differential GDN tree (conv pre-pass / frozen-root verify / deferred commit). -fno-unroll-loops keeps the
# three kernels' .text far inside the 32 KB SQC L1I window; the plan is one dense launch of 240 x 256 threads.
vj_hsaco_register(NAME vj_vm_spec_ops SRC ops/kernels/vj_vm_spec_ops.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_spec_ops.hip
                  FLAGS -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_gemm SRC ops/kernels/vj_vm_gemm.hip LANE root WHEN_EXISTS ops/kernels/vj_vm_gemm.hip)
vj_hsaco_register(NAME vj_vm_batch_ops SRC ops/kernels/vj_vm_batch_ops.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_batch_ops.hip)
vj_hsaco_register(NAME vj_ds41_driftguard SRC ops/kernels/vj_ds41_driftguard.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ds41_driftguard.hip)
# DFly2-B6 block drafter (core/dfly2_drafter.cpp, cmake/lanes/dfly2.cmake): the DFly2-specific pieces only; the dense
# projections run on vj_vm_gemm's vj_vm_gemm_q8_kernel / vj_vm_quant_batch_kernel. The engine resolves the 13 kernels
# by name at setup and only when VJ_DFLY2 / VJ_DFLY2_PATH names a drafter directory, so this object is inert -- and a
# build without it still runs every other model -- until the env var is set.
vj_hsaco_register(NAME vj_dfly2_hy4 SRC ops/kernels/vj_dfly2_hy4.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_dfly2_hy4.hip)
vj_hsaco_register(NAME vj_vm_verify SRC ops/kernels/vj_vm_verify.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify.hip
                  FLAGS -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_verify_w4 SRC ops/kernels/vj_vm_verify.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify.hip
                  FLAGS -DVJ_DENSE_W4=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_verify_straight SRC ops/kernels/vj_vm_verify_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify_straight.hip
                  FLAGS -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_verify_straight_w4 SRC ops/kernels/vj_vm_verify_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify_straight.hip
                  FLAGS -DVJ_DENSE_W4=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_verify_straight_prof SRC ops/kernels/vj_vm_verify_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify_straight.hip
                  FLAGS -DVJ_VERIFY_SUBPROF=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_verify_straight_w4_prof SRC ops/kernels/vj_vm_verify_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_verify_straight.hip
                  FLAGS -DVJ_DENSE_W4=1 -DVJ_VERIFY_SUBPROF=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_straight SRC ops/kernels/vj_vm_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_straight.hip
                  FLAGS -DVJ_VM_LEAN=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_straight_w4 SRC ops/kernels/vj_vm_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_straight.hip
                  FLAGS -DVJ_VM_LEAN=1 -DVJ_DENSE_W4=1 -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_vm_straight_prof SRC ops/kernels/vj_vm_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_straight.hip
                  FLAGS -mllvm -disable-machine-licm -fno-unroll-loops)
vj_hsaco_register(NAME vj_ornith_ar SRC ops/kernels/vj_ornith_ar.hip LANE root WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_gemm SRC ops/kernels/vj_ornith_gemm.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_attn SRC ops/kernels/vj_ornith_attn.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_gdn_sv8 SRC ops/kernels/vj_ornith_gdn_sv8.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_moe SRC ops/kernels/vj_ornith_moe.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_acceptmoe_plain SRC ops/kernels/vj_acceptmoe_plain.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_moe_m1 SRC ops/kernels/vj_ornith_moe_m1.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_router_s240 SRC ops/kernels/vj_ornith_router_s240.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_vocab SRC ops/kernels/vj_ornith_vocab.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_spec_flash SRC ops/kernels/vj_spec_flash.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_spec_gdn SRC ops/kernels/vj_spec_gdn.hip LANE root WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Sealed tree-WY verify/commit pair. -fno-unroll-loops is a compile-only flag: with plain
# -O3 the 7.12 unroller takes the verify kernel to 124 VGPR (tiled limit 64); without
# unrolling it is 26 VGPR / 0 B private with the same source, ABI and arithmetic.
vj_hsaco_register(NAME vj_gdn_treewy SRC ops/kernels/vj_gdn_treewy_verify.hiph LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip
                  FLAGS -Wno-pragma-once-outside-header -x hip -fno-unroll-loops)
# Independent production-input producer for the sealed GDN verifier: a value-preserving
# strided copy of the conv kernel's q/k/v + decay/beta and the parent chain into the sealed
# token-major planes. Optional module: a missing object keeps the sequential verifier.
vj_hsaco_register(NAME vj_gdn_wire_pack SRC ops/kernels/vj_gdn_wire_pack.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_moe_dot8 SRC ops/kernels/vj_moe_dot8.hip LANE root WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Sealed hot-expert cache refill + hit set (ops/kernels/vj_moe_lru_refill_dot8.hiph): a separate
# cache payload from vj_moe_dot8.hip. Gated like every other module; the runtime keeps it
# optional so builds without the header keep working.
vj_hsaco_register(NAME vj_moe_lru_refill_dot8 SRC ops/kernels/vj_moe_lru_refill_dot8.hiph LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip ops/kernels/vj_moe_lru_refill_dot8.hiph
                  FLAGS -Wno-pragma-once-outside-header -x hip)
vj_hsaco_register(NAME vj_prefill_fa2 SRC ops/kernels/vj_prefill_fa2.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_prefill_gemm SRC ops/kernels/vj_prefill_gemm.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Standalone double-buffered W4A8 prefill GEMM (64x128x64, v_dot4_i32_i8). A separate code object so
# vj_prefill_gemm.hsaco and vj_universal_vm.hsaco stay untouched; dispatched only with VEGAJET_PREFILL_W4A8=1.
vj_hsaco_register(NAME vj_prefill_w4a8 SRC ops/kernels/vj_prefill_w4a8.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Combined prefill sequence object: 16:1 head-packed FA2 + the 128-WG WY/Neumann GDN pair.
vj_hsaco_register(NAME vj_prefill_seq SRC ops/kernels/vj_prefill_seq.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_prefill_dot8 SRC ops/kernels/vj_prefill_dot8.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_prefill_dot8_fwht SRC ops/kernels/vj_prefill_dot8_fwht.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_prefill_moe_iq_lds SRC ops/kernels/vj_prefill_moe_iq_lds.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_prefill_gdn SRC ops/kernels/vj_prefill_gdn.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_moe_down_grouped SRC ops/kernels/vj_moe_down_grouped.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_dflash2 SRC ops/kernels/vj_dflash2.hip LANE root WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
vj_hsaco_register(NAME vj_ornith_gqa_kvq SRC ops/kernels/vj_ornith_gqa_kvq.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip
                  FLAGS -fno-unroll-loops)
vj_hsaco_register(NAME vj_ornith_super SRC ops/kernels/vj_ornith_super.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Avoid hoisting LDS addresses across GU: fused AR otherwise triggers an 8 B Q3 spill.
vj_hsaco_register(NAME vj_ornith_super_x SRC ops/kernels/vj_ornith_super_x.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip
                  FLAGS -mllvm -disable-machine-licm)
# Lean production twin of the _x source (W21): experimental bits compiled out; kernels *_l (VEGAJET_SUPER_X=1).
vj_hsaco_register(NAME vj_ornith_super_l SRC ops/kernels/vj_ornith_super_x.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip
                  FLAGS -DVJ_SUPER_LEAN=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ornith_mega SRC ops/kernels/vj_ornith_mega.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_w75_vocab_q4a8 SRC ops/kernels/vj_w75_vocab_q4a8.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ornith_ar.hip)
# Sealed Q8_0/Q4_0 Split-KV FlashDecoding pair (host contract:
# ops/flash_decode_splitkv_launch.hpp). Built and gated like every other module; the runtime
# loader keeps it optional so builds without the sealed header keep working.
vj_hsaco_register(NAME vj_flash_decode_splitkv SRC ops/kernels/vj_flash_decode_splitkv.hiph LANE root
                  WHEN_EXISTS ops/kernels/vj_flash_decode_splitkv.hiph
                  FLAGS -Wno-pragma-once-outside-header -x hip)
# Normal-engine Q/KV wire producers + attention epilogue for the sealed pair
# (host contract: ops/wire_normal_launch.hpp, adapter: core/wire_normal_adapter.*).
vj_hsaco_register(NAME vj_wire_normal SRC ops/kernels/vj_wire_normal.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_wire_normal.hip)
# --- entries that used to be registered from cmake/lanes/*.cmake (GPU builds only; all are `if(NOT VEGAJET_CPU_ONLY)`
# there, which the native consumer still honours) ---
# cmake/lanes/qwen4exp.cmake: Qwen4Exp milestone 3 v1 decode kernels.
vj_hsaco_register(NAME vj_qwen4exp SRC ops/kernels/vj_qwen4exp.hip LANE qwen4exp)
vj_hsaco_register(NAME vj_gemv_q8_fused SRC ops/kernels/vj_gemv_q8_fused.hip LANE qwen4exp)
# bailingmoe3 (Ling-3.2-Air): KDA recurrence, group-limited top-8 router and the in-place K-quant routed-expert
# MoE. Standalone objects with by-value kernarg structs (ops/kernels/vj_ling_abi.hpp); VmEngine dispatches them as
# their own plan launches (vmplan::Kernel::Kda / LingRouter / LingKq) and loads them only when present.
vj_hsaco_register(NAME vj_vm_kda SRC ops/kernels/vj_vm_kda.hip LANE root WHEN_EXISTS ops/kernels/vj_vm_kda.hip)
vj_hsaco_register(NAME vj_vm_group_router SRC ops/kernels/vj_vm_group_router.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_vm_group_router.hip)
vj_hsaco_register(NAME vj_ling_kq_moe SRC ops/kernels/vj_ling_kq_moe.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_kq_moe.hip)
# VJ_LING_FUSE_DOWN=1: routed down + FFN tail in one dispatch, the same source built as a second object.
vj_hsaco_register(NAME vj_ling_ffn_post_kq SRC ops/kernels/vj_ling_kq_moe.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_kq_moe.hip
                  FLAGS -DVJ_LING_FFN_POST_KQ=1)
# VJ_LING_FUSE_FFN_PRE_GU=1: FFN pre phase + router + routed gate / up in one dispatch (core/vm_ling_dispatch.hpp).
vj_hsaco_register(NAME vj_ling_ffn_pre_gu SRC ops/kernels/vj_ling_ffn_pre_gu.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_ffn_pre_gu.hip)
# ... and the VEGAJET_DENSE_W4=1 twin of vj_ling_ffn_post_kq (shared down projection as VJ_Q4_DOT8), loaded only when the lever is armed.
vj_hsaco_register(NAME vj_ling_ffn_post_kq_w4 SRC ops/kernels/vj_ling_kq_moe.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_kq_moe.hip
                  FLAGS -DVJ_LING_FFN_POST_KQ=1 -DVJ_LING_DENSE_W4=1)
# bailingmoe3 straight-line decode: the three dense-projection phases of the KDA / FFN blocks as standalone kernels
# (Kernarg ABI ops/kernels/vj_ling_straight_abi.hpp, dispatched by VmEngine as vmplan::Kernel::LingKdaPre /
# LingKdaPost / LingFfnPre). Bits and numerics are transcriptions of the VM routines; the file is CPU-emulatable.
vj_hsaco_register(NAME vj_ling_straight SRC ops/kernels/vj_ling_straight.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_straight.hip)
# VEGAJET_LING_VERIFY=2..6: the same phases for M consecutive tokens (Kernarg ABI ops/kernels/vj_ling_verify_abi.hpp).
# Q8 and VEGAJET_DENSE_W4=1 dense planes. Loaded only when the batched verify is armed; without the object the verify
# runs its unrolled form.
vj_hsaco_register(NAME vj_ling_verify_m SRC ops/kernels/vj_ling_verify_m.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_verify_m.hip)
# bailingmoe3 opt-in dense W4 twins (VEGAJET_DENSE_W4=1, ops/kernels/vj_ling_dense_w4.hip): the four straight-line
# KDA / FFN phase kernels and the fused KDA recurrence + post, decoding VJ_Q4_DOT8 (4.5 bpw XOR-8) dense projections. Same kernarg ABI as
# vj_ling_straight.hip; core/vm_ling_dispatch.cpp selects them only when the lever is armed, so their symbols are
# never required by a default run. Built whenever the source is present.
vj_hsaco_register(NAME vj_ling_dense_w4 SRC ops/kernels/vj_ling_dense_w4.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_dense_w4.hip)
# VJ_LING_W4_MLA_STRAIGHT=1 (default ON under VEGAJET_DENSE_W4=1): the four straight-line W4 MLA phases
# (ops/kernels/vj_ling_mla_w4.hip) decoding VJ_Q4_DOT8 dense projections and FP16 attn_k_b / attn_v_b.
vj_hsaco_register(NAME vj_ling_mla_w4 SRC ops/kernels/vj_ling_mla_w4.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_mla_w4.hip)
# bailingmoe3 straight-line epilogue folds (ops/kernels/vj_ling_epilogue.hip): vj_epilogue_swiglu_q8 (shared-expert
# SwiGLU and dense blk.0/1 FFN -> Q8_1) and vj_epilogue_mla_gate_q8 (7 MLA blocks PW-22 O*sigmoid(gt) -> Q8_1).
# Shape-generic streaming kernels, 20 / 14 VGPR, 0 scratch, 0 LDS, 0 flat_ops; the kernarg structs are 48 B each.
vj_hsaco_register(NAME vj_ling_epilogue SRC ops/kernels/vj_ling_epilogue.hip LANE root
                  WHEN_EXISTS ops/kernels/vj_ling_epilogue.hip)
# cmake/lanes/sub4_universal.cmake: file-name twin of vj_universal_vm that vm_engine.cpp opens (same source and flags).
vj_hsaco_register(NAME vj_universal_vm_nolicm SRC ops/kernels/vj_universal_vm.hip LANE sub4_universal
                  FLAGS -mllvm -disable-machine-licm)
# cmake/lanes/vj304.cmake: VJ-304 wave64 sub4 DOT8 GEMV kernels.
vj_hsaco_register(NAME vj_sub4_dot8_gemv SRC ops/kernels/vj_sub4_dot8_gemv.hip LANE vj304)
# cmake/lanes/vj305.cmake: VJ-305 weight-major MoE kernel.
vj_hsaco_register(NAME vj_moe_weight_major SRC ops/kernels/vj_moe_weight_major.hip LANE vj305)
# cmake/lanes/vm_moe_iq.cmake: expert-indexed GemvIqPacked kernels, a separate gated object next to vj_universal_vm_nolicm.
vj_hsaco_register(NAME vj_vm_moe_iq SRC ops/kernels/vj_vm_moe_iq.hip LANE vm_moe_iq FLAGS -mllvm -disable-machine-licm)
# Opus AC's Hy4-Flash M = 2..8 verify batch (VJ_HY4_FAST_BATCH=1, host side core/hy4_fast_batch.cpp): eight
# straight-line kernels, each reading a dense weight once for every token of the chunk. vj_hy4_mla_batch /
# vj_hy4_ffn_batch stay the hand-installed, gated drop-ins they are: they bind generic references to
# address_space(4) descriptors, which clang 19 (/opt/rocm 6.4.1, the shipping compiler) rejects -- the same thing
# this patch fixes in vj_vm_moe_iq_16_22_batch.hip. Their sources are now in the tree (ops/kernels/
# vj_hy4_mla_batch.hip, the Opus AH value_gate build, and ops/kernels/vj_hy4_ffn_batch.hip, the ds-fix-fast-batch-bug
# stride build) so the two deployed .hsaco files can be reproduced by hand even though neither is registered here.
# The two objects below do build natively, so the build now reproduces them byte-identically instead of depending on
# a prebuilt drop.
# -mllvm -disable-machine-licm is the same flag as vj_universal_vm_nolicm / vj_vm_moe_iq.
vj_hsaco_register(NAME vj_vm_moe_iq_16_22_batch SRC ops/kernels/vj_vm_moe_iq_16_22_batch.hip LANE root
                  FLAGS -mllvm -disable-machine-licm)
# DeepSeek-H: the batched multi-workgroup BAR0 AllReduce (VJ_BAR0_AR_BATCH=1) for prefill_chunk's mo / lm / sd
# AllReduces. Its 192 B ArBatchDesc superset of vmar::ArTileDesc lives in ops/kernels/vj_vm_bar0_ar_batch.hpp.
vj_hsaco_register(NAME vj_vm_bar0_ar_batch SRC ops/kernels/vj_vm_bar0_ar_batch.hip LANE root
                  FLAGS -mllvm -disable-machine-licm)

# DS41-1214 split objects (w16 Step 0.4): each is one launcher family so its .text stays <= 24,576 B (vj_hsaco_gate).
vj_hsaco_register(NAME vj_router_r1k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=1 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r1k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=1 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_router_r2k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=2 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r2k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=2 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_router_r3k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=3 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r3k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=3 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_ds41_router_logits_r3k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=3 -DVJ_ROUTER_ONLY_K=6 -DVJ_ROUTER_FUSE_LOGITS)
vj_hsaco_register(NAME vj_ds41_verify_router_r3k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=3 -DVJ_ROUTER_ONLY_K=6 -DVJ_ROUTER_FUSE_LOGITS -DVJ_ROUTER_VERIFY_ROWS)
vj_hsaco_register(NAME vj_router_r4k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=4 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r4k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=4 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_router_r5k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=5 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r5k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=5 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_router_r6k3 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=6 -DVJ_ROUTER_ONLY_K=3)
vj_hsaco_register(NAME vj_router_r6k6 SRC ops/kernels/vj_router_sqrtsoftplus_topp.hip LANE ds41_step0
                  FLAGS -DVJ_ROUTER_ONLY_R=6 -DVJ_ROUTER_ONLY_K=6)
vj_hsaco_register(NAME vj_mla_olora_mt1 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=1)
vj_hsaco_register(NAME vj_mla_olora_mt2 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=2)
vj_hsaco_register(NAME vj_mla_olora_mt4 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=4)
vj_hsaco_register(NAME vj_mla_olora_mt8 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=8)
vj_hsaco_register(NAME vj_mla_olora_fp8_mt1 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=3 -DVJ_MLA_ONLY_MT=1)
vj_hsaco_register(NAME vj_mla_olora_fp8_mt2 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=3 -DVJ_MLA_ONLY_MT=2)
vj_hsaco_register(NAME vj_mla_olora_fp8_mt4 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=3 -DVJ_MLA_ONLY_MT=4)
vj_hsaco_register(NAME vj_mla_olora_fp8_mt8 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0
                  FLAGS -DVJ_MLA_PART=3 -DVJ_MLA_ONLY_MT=8)
vj_hsaco_register(NAME vj_mla_olora_w4 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0 FLAGS -DVJ_MLA_PART=4)
vj_hsaco_register(NAME vj_mla_olora_w4_ultra SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0 FLAGS -DVJ_MLA_PART=5)
# VJ_DS41_OLORA_W4_V2=1: persistent 4-row/WG <=38 VGPR 6-wave grouped wo_a (240-WG geometry).
vj_hsaco_register(NAME vj_mla_olora_w4_v2 SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0 FLAGS -DVJ_MLA_PART=6)
vj_hsaco_register(NAME vj_mla_kv_ring SRC ops/kernels/vj_mla_olora_sliding_delta.hip LANE ds41_step0 FLAGS -DVJ_MLA_PART=2)
# Deterministic 7-WG Split-KV sparse MLA (w1-prefill-and-splitkv-port; VJ_DS41_CSA_SPLITKV=1).
vj_hsaco_register(NAME vj_mla_splitkv SRC ops/kernels/vj_mla_splitkv.hip LANE ds41_step0)

# DS41-1214 standalone dispatches added by w24 (core/vm_ds41_dispatch.hpp): mHC coefficient / collapse / expand kernels,
# two-level candidate selection, and the SwiGLU-clamp (limit 10) twin of the routed-MoE dot8 object.
vj_hsaco_register(NAME vj_ds41_hc SRC ops/kernels/vj_ds41_hc.hip LANE ds41_step0)
# Fused mHC (VJ_DS41_HC_FUSED=1): HcNorm+mixes+Sinkhorn+hc_pre+RMSNorm in one dispatch, and BAR0 AR+hc_post in one dispatch.
vj_hsaco_register(NAME vj_ds41_hc_pre_fused SRC ops/kernels/vj_ds41_hc_pre_fused.hip LANE ds41_step0)
# VJ_DS41_HC_PRE_FAST=1 decode fast path: split-K mix rows + zero-LDS collapse/RMSNorm/quant, <=40 VGPR / 6-wave.
vj_hsaco_register(NAME vj_ds41_hc_pre_fast SRC ops/kernels/vj_ds41_hc_pre_fast.hip LANE ds41_step0)
# VJ_DS41_HC_PRE_V2=1 (opt-in): 24 mix-row WGs + 20 parallel collapse/RMSNorm/quant WGs.
vj_hsaco_register(NAME vj_ds41_hc_pre_v2 SRC ops/kernels/vj_ds41_hc_pre_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_hc_pre SRC ops/kernels/vj_ds41_hc_pre_fused.hip LANE ds41_step0 FLAGS -DVJ_HC_VERIFY_ROWS)
vj_hsaco_register(NAME vj_ds41_hc_post_ar_fused SRC ops/kernels/vj_ds41_hc_post_ar_fused.hip LANE ds41_step0)
# Fused Attn->FFN boundary (VJ_DS41_FUSE_BOUNDARY=1): wo_b BAR0 AR + Attn hc_post + FFN hc_pre/RMSNorm in one launch.
vj_hsaco_register(NAME vj_ds41_hc_boundary_fused SRC ops/kernels/vj_ds41_hc_boundary_fused.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_hc_boundary_mega SRC ops/kernels/vj_ds41_hc_boundary_fused.hip LANE ds41_step0
                  FLAGS -DVJ_HC_BOUNDARY_MEGA)
# VJ_DS41_HC_MEGA_V2=1 (opt-in): tile-resident boundary (on-the-fly hc_pre dots, no grid barrier, 20 WGs).
vj_hsaco_register(NAME vj_ds41_hc_boundary_mega_v2 SRC ops/kernels/vj_ds41_hc_boundary_mega_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_hc_boundary_v3 SRC ops/kernels/vj_ds41_hc_boundary_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_hc_boundary_m SRC ops/kernels/vj_ds41_verify_hc_boundary_m.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# VJ_DS41_VERIFY_AR_POST_SPLIT=1: one SYSTEM tile collective, two AGENT-only HC passes.
vj_hsaco_register(NAME vj_ds41_verify_moe_prep_fused SRC ops/kernels/vj_ds41_verify_moe_prep_fused.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_moe_prep_pre6 SRC ops/kernels/vj_ds41_verify_flat_hc.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm -DVJ_MOE_PREP_PRE_ONLY)
vj_hsaco_register(NAME vj_ds41_verify_moe_prep_fused12 SRC ops/kernels/vj_ds41_verify_moe_prep_fused.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm -DVJ_MOE_PREP_WIDE)
vj_hsaco_register(NAME vj_ds41_verify_moe_prep_pre12 SRC ops/kernels/vj_ds41_verify_flat_hc.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm -DVJ_MOE_PREP_WIDE)
foreach(part IN ITEMS ar dense router attn reduce chain select)
    vj_hsaco_register(NAME vj_ds41_verify_macro_${part} SRC ops/kernels/vj_ds41_verify_macro_${part}.hip LANE ds41_step0)
endforeach()
vj_hsaco_register(NAME vj_ds41_verify_ar_post_m SRC ops/kernels/vj_ds41_verify_ar_post_m.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_ar_post_m_v2 SRC ops/kernels/vj_ds41_verify_ar_post_m_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_ar_post_m_v3 SRC ops/kernels/vj_ds41_verify_ar_post_m_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_ar_post_m_v4 SRC ops/kernels/vj_ds41_verify_ar_post_v4.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_ar_post_v5 SRC ops/kernels/vj_ds41_verify_ar_post_v5.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_ar_post_v5_i8 SRC ops/kernels/vj_ds41_verify_ar_post_v5_i8.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_macro_router_pipe SRC ops/kernels/vj_ds41_verify_macro_router_pipe.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_macro_router_m1 SRC ops/kernels/vj_ds41_verify_macro_router_m1.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_compact SRC ops/kernels/vj_ds41_verify_compact.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_combine_rq SRC ops/kernels/vj_ds41_verify_combine_rq.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_wob_ar_v6 SRC ops/kernels/vj_ds41_verify_wob_ar_v6.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_wob_ar_v6_i8 SRC ops/kernels/vj_ds41_verify_wob_ar_v6_i8.hip LANE ds41_step0)
foreach(m IN ITEMS 4 6 12)
    vj_hsaco_register(NAME vj_ds41_verify_wob_moe_m${m} SRC ops/kernels/vj_ds41_verify_wob_moe.hip
                      LANE ds41_step0 FLAGS -DVJ_WM_M=${m})
    vj_hsaco_register(NAME vj_ds41_verify_wob_ar_v7_m${m} SRC ops/kernels/vj_ds41_verify_wob_ar_v7.hip
                      LANE ds41_step0 FLAGS -DVJ_WAR7_M=${m})
endforeach()
vj_hsaco_register(NAME vj_ds41_verify_wob_ar_v6_m1 SRC ops/kernels/vj_ds41_verify_wob_ar_v6_m1.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_woa_quant_m1 SRC ops/kernels/vj_ds41_verify_woa_quant_m1.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_woa_quant SRC ops/kernels/vj_ds41_verify_woa_quant.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_hc_mix_collapse_m SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0 FLAGS -DVJ_HC_COMBINED)
vj_hsaco_register(NAME vj_ds41_verify_hc_pre_stream SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0 FLAGS -DVJ_HC_COMBINED -DVJ_HC_PRE_STREAM)
vj_hsaco_register(NAME vj_ds41_verify_hc_mix_super SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0 FLAGS -DVJ_HC_COMBINED -DVJ_HC_SUPER)
vj_hsaco_register(NAME vj_ds41_verify_hc_pre_super SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0 FLAGS -DVJ_HC_COMBINED -DVJ_HC_PRE_STREAM -DVJ_HC_SUPER)
vj_hsaco_register(NAME vj_ds41_verify_seed SRC ops/kernels/vj_ds41_verify_seed.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_idx_m SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=7)
vj_hsaco_register(NAME vj_ds41_verify_idx_m12 SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=7 -DVJ_VERIFY_M12)
# VJ_DS41_IKEY_MXFP4=1 (opt-in): packed MXFP4 ikey rows (68 B at dim 128 instead of 512 B fp32), bit-identical scores.
vj_hsaco_register(NAME vj_ds41_ikey_mx4 SRC ops/kernels/vj_ds41_ikey_mx4.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_idx_score_select_mx4 SRC ops/kernels/vj_ds41_raw_idx_score_select.hip LANE ds41_step0
                  FLAGS -DVJ_RAW_IDX_IKEY_MX4=1)
vj_hsaco_register(NAME vj_ds41_verify_hc_mix_m SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_VERIFY_HC_MIX_M)
vj_hsaco_register(NAME vj_ds41_verify_hc_collapse_m SRC ops/kernels/vj_ds41_verify_hc_split_m.hip LANE ds41_step0)
# Fused FFN->Attn boundary (VJ_DS41_FUSE_ATTN_BOUNDARY=1): k7_down BAR0 AR + FFN hc_post + next-layer Attn hc_pre/RMSNorm/Q8.
vj_hsaco_register(NAME vj_ds41_hc_attn_boundary_fused SRC ops/kernels/vj_ds41_hc_attn_boundary_fused.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_cand SRC ops/kernels/vj_ds41_cand.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_engram SRC ops/kernels/vj_ds41_engram.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_engram_batch_gather SRC ops/kernels/vj_ds41_engram_batch_gather.hip LANE ds41_step0)
# Opus MLA_VK_SEAM_SPEC section 3 (w1 CSA): core ops (rope_tail/fp4_row/pool/idx_score/idx_select) + split csa_attn object.
# VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 opt-in fused raw non-core tail (front GEMV + pool/index tail).
vj_hsaco_register(NAME vj_ds41_tail_fused SRC ops/kernels/vj_ds41_tail_fused.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_kv_comp_fused SRC ops/kernels/vj_ds41_kv_comp_fused.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_csa SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=1)
vj_hsaco_register(NAME vj_ds41_csa_attn SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=2)
vj_hsaco_register(NAME vj_ds41_csa_attn_ultra SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=3)
vj_hsaco_register(NAME vj_ds41_csa_fast SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=3 -DVJ_DS41_CSA_FAST_BUILD=1)
vj_hsaco_register(NAME vj_ds41_verify_rope_ring_m SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=4)
vj_hsaco_register(NAME vj_ds41_verify_csa_attn_m SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=5)
vj_hsaco_register(NAME vj_ds41_verify_csa_splitkv_m SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=6)
# VJ_DS41_MLA_DECODE_FUSED=1: fused flash-latent MLA decode (short attn object + split/merge long object).
vj_hsaco_register(NAME vj_ds41_verify_mla_fused_short SRC ops/kernels/vj_ds41_verify_mla_fused.hip LANE ds41_step0
                  FLAGS -DVJ_MLAF_SHORT_ONLY=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_mla_fused_long SRC ops/kernels/vj_ds41_verify_mla_fused.hip LANE ds41_step0
                  FLAGS -DVJ_MLAF_LONG_ONLY=1 -mllvm -disable-machine-licm)
# VJ_DS41_MULTISLOT_BATCH_OPT=1: slot-aware batched decode attention/rope and indexer (new objects; stock objects unchanged).
vj_hsaco_register(NAME vj_ds41_verify_slot_attn_m SRC ops/kernels/vj_ds41_verify_slot_attn.hip LANE ds41_step0 FLAGS -DVJ_DS41_SLOT_ATTN_PART=0)
vj_hsaco_register(NAME vj_ds41_verify_slot_rope_m SRC ops/kernels/vj_ds41_verify_slot_attn.hip LANE ds41_step0 FLAGS -DVJ_DS41_SLOT_ATTN_PART=1)
vj_hsaco_register(NAME vj_ds41_verify_slot_idx_m SRC ops/kernels/vj_ds41_verify_slot_idx.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_M12 -DVJ_DS41_SLOT_IDX_PART=0)
vj_hsaco_register(NAME vj_ds41_verify_slot_idx_select_m SRC ops/kernels/vj_ds41_verify_slot_idx.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_M12 -DVJ_DS41_SLOT_IDX_PART=1)
# VJ_DS41_VERIFY_TREE=1 (W87 lane 4): top-2 tree verify twins; the linear objects above are byte-identical.
vj_hsaco_register(NAME vj_ds41_verify_tree_m SRC ops/kernels/vj_ds41_verify_tree.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_tree_mx4_m SRC ops/kernels/vj_ds41_verify_tree_mx4.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_tree_idx_m SRC ops/kernels/vj_ds41_verify_tree_idx.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_tree_select_m SRC ops/kernels/vj_ds41_verify_tree_select.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_csa_mshared_m4 SRC ops/kernels/vj_ds41_verify_csa_mshared.hip LANE ds41_step0 FLAGS -DVJ_CSA_MSHARED_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_csa_mshared_m6 SRC ops/kernels/vj_ds41_verify_csa_mshared.hip LANE ds41_step0 FLAGS -DVJ_CSA_MSHARED_MAXM=6 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_attn_chain SRC ops/kernels/vj_ds41_attn_chain.hip LANE ds41_step0)
# DPP + bitonic Top-K router (384e top6 / 128e top3).
vj_hsaco_register(NAME vj_ds41_router_dpp SRC ops/kernels/vj_ds41_router_dpp.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_router_top6_136 SRC ops/kernels/vj_ds41_router_dpp.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_VERIFY_BATCH_TOP6)
vj_hsaco_register(NAME vj_ds41_raw_router_136_v2 SRC ops/kernels/vj_ds41_raw_router_136_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_router_top6_v2 SRC ops/kernels/vj_ds41_router_dpp.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_VERIFY_ROUTER_V2_TOP6)
# Opus Spec 1 unified k=7 Q3+W4 MoE (vj_ds41_k7_gu + vj_ds41_k7_down), runtime toggle VJ_DS41_K7_MOE (default 0).
vj_hsaco_register(NAME vj_ds41_k7_moe SRC ops/kernels/vj_ds41_k7_moe.hip LANE ds41_step0)
# Opt-in alternate streaming implementation; independent object keeps the default K7 ELF identical.
vj_hsaco_register(NAME vj_ds41_k7_ultra SRC ops/kernels/vj_ds41_k7_ultra.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_strip SRC ops/kernels/vj_ds41_raw_strip.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_mega SRC ops/kernels/vj_ds41_raw_mega.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_mega SRC ops/kernels/vj_ds41_sol_mega.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_mega_59 SRC ops/kernels/vj_ds41_raw_wob_mega_59.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_bar0 SRC ops/kernels/vj_ds41_raw_wob_bar0.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_mega_recv SRC ops/kernels/vj_ds41_raw_mega_recv.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_ar_hc_recv SRC ops/kernels/vj_ds41_raw_mega_recv.hip LANE ds41_step0
                  FLAGS -DVJ_WOB_SPLIT_CONTROL=1)
vj_hsaco_register(NAME vj_ds41_sol_dual SRC ops/kernels/vj_ds41_sol_dual.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_dual_v2 SRC ops/kernels/vj_ds41_sol_dual_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_dual_bf16 SRC ops/kernels/vj_ds41_sol_dual_bf16.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_mega_bf16 SRC ops/kernels/vj_ds41_raw_wob_mega_bf16.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_chain SRC ops/kernels/vj_ds41_sol_chain.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_csa SRC ops/kernels/vj_ds41_sol_csa.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_csa_v2 SRC ops/kernels/vj_ds41_sol_csa_v2.hip LANE ds41_step0)
# DPP lane moves instead of LDS shuffles (VJ_DS41_ATTN_DPP, opt-in); chain and strip keep their symbols.
vj_hsaco_register(NAME vj_ds41_sol_dual_v3 SRC ops/kernels/vj_ds41_sol_dual_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_sol_chain_dpp SRC ops/kernels/vj_ds41_sol_chain_dpp.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_strip_dpp SRC ops/kernels/vj_ds41_raw_strip_dpp.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_k7 SRC ops/kernels/vj_ds41_k7_v3.hip LANE ds41_step0 FLAGS -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1)
vj_hsaco_register(NAME vj_ds41_k7_v3 SRC ops/kernels/vj_ds41_k7_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_k7_v2 SRC ops/kernels/vj_ds41_k7_v3.hip LANE ds41_step0 FLAGS -DVJ_DS41_K7_V2_BUILD=1)
vj_hsaco_register(NAME vj_ds41_k7_compute_bench SRC ops/kernels/vj_ds41_k7_v3.hip LANE ds41_step0 FLAGS -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_K7_BENCH_BUILD=1)
# Staged gated 6-wave VJ_Q2_DOT8 k=7 MoE gate/up kernel (zero-LUT bit-plane v_dot8_i32_i4, no rotation).
vj_hsaco_register(NAME vj_ds41_k7_q2 SRC ops/kernels/vj_ds41_k7_q2.hip LANE ds41_step0)
# DS41 trunk GEMV design B (2 rows/wave, two-deep raw_buffer_load_b128 glc|slc, <= 40 VGPR / 6-wave).
vj_hsaco_register(NAME vj_ds41_trunk_gemv_b SRC ops/kernels/vj_ds41_trunk_gemv_b.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_trunk_gemv_b_v2 SRC ops/kernels/vj_ds41_trunk_gemv_b_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_dual_qkv_rms SRC ops/kernels/vj_ds41_dual_qkv_rms.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_dual_qkv_rms_v2 SRC ops/kernels/vj_ds41_dual_qkv_rms.hip LANE ds41_step0 FLAGS -DVJ_DS41_DUAL_RMS_FAST=1)
# DS41 fast straight LM head (VJ_DS41_FAST_HEAD=1): RmsF32 -> Q8_1 LDS -> W4 GEMV -> local argmax -> BAR0 tropical.
vj_hsaco_register(NAME vj_ds41_head SRC ops/kernels/vj_ds41_head.hip LANE ds41_step0)
# DS41 DSpark draft head (VJ_DS41_DSPARK_HEAD_Q2=1) + Stage-1 two-stage screen head (VJ_DS41_HEAD_Q2_SCREEN=1):
# RmsF32 -> Sub4 int4 LDS -> VJ_Q2_DOT8 bit-plane dot -> top-256 candidate emit -> BAR0 tropical.
vj_hsaco_register(NAME vj_ds41_head_q2 SRC ops/kernels/vj_ds41_head_q2.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# Stage-2 exact VJ_Q4_DOT8/FP16 rescore of the top-256 screen candidates + 8-byte BAR0 tropical argmax.
vj_hsaco_register(NAME vj_ds41_head_rescore SRC ops/kernels/vj_ds41_head_rescore.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_head_rescore_list SRC ops/kernels/vj_ds41_head_rescore_list.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_head_batch_m4 SRC ops/kernels/vj_ds41_head_batch.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_HEAD_BATCH_M4 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_head_batch_m6 SRC ops/kernels/vj_ds41_head_batch.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# Opt-in fused FR-Spec dynamic-shortlist LM head + Wave64 tropical argmax (VJ_DS41_LMHEAD_SHORTLIST_FAST=1).
vj_hsaco_register(NAME vj_ds41_head_sl_m1 SRC ops/kernels/vj_ds41_head_shortlist.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_HEAD_SL_M1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_head_sl_m4 SRC ops/kernels/vj_ds41_head_shortlist.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_HEAD_SL_M4 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_head_sl_m6 SRC ops/kernels/vj_ds41_head_shortlist.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_HEAD_SL_M6 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_head_sl_m12 SRC ops/kernels/vj_ds41_head_shortlist.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_HEAD_SL_M12 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_prefill_moe_fitq_t3 SRC ops/kernels/vj_prefill_moe_fitq_t3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_prefill_moe_fitq_t3_v2 SRC ops/kernels/vj_prefill_moe_fitq_t3_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_shared SRC ops/kernels/vj_ds41_fitq_shared.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_shared_mega_m1 SRC ops/kernels/vj_ds41_fitq_shared_mega.hip LANE ds41_step0 FLAGS -DVJ_SM_M=1)
vj_hsaco_register(NAME vj_ds41_fitq_shared_mega_m4 SRC ops/kernels/vj_ds41_fitq_shared_mega.hip LANE ds41_step0 FLAGS -DVJ_SM_M=4 -DVJ_SM_AR)
vj_hsaco_register(NAME vj_ds41_fitq_shared_mega_m6 SRC ops/kernels/vj_ds41_fitq_shared_mega.hip LANE ds41_step0 FLAGS -DVJ_SM_M=6 -DVJ_SM_AR)
foreach(m IN ITEMS 4 6)
    vj_hsaco_register(NAME vj_ds41_fitq_shared_pre_m${m} SRC ops/kernels/vj_ds41_fitq_shared_mega.hip LANE ds41_step0 FLAGS -DVJ_SM_M=${m} -DVJ_SM_AR -DVJ_SM_PRE)
endforeach()
foreach(m IN ITEMS 4 6)
    vj_hsaco_register(NAME vj_ds41_verify_wob59r_m${m} SRC ops/kernels/vj_ds41_verify_wob59.hip LANE ds41_step0 FLAGS -DVJ_WM_M=${m} -DVJ_WB_ROUTE)
endforeach()
vj_hsaco_register(NAME vj_ds41_fitq_groups_trace SRC ops/kernels/vj_ds41_fitq_groups_trace.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_shared_gu_v2 SRC ops/kernels/vj_ds41_fitq_shared_gu_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_ep3 SRC ops/kernels/vj_ds41_fitq_ep3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_t3_verify_m SRC ops/kernels/vj_ds41_fitq_t3_verify_m.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_t3_gu_m SRC ops/kernels/vj_ds41_fitq_t3_gu_m.hip LANE ds41_step0)
# Do not hoist the two jobs' disjoint address/decoder state across the outer loop.
vj_hsaco_register(NAME vj_ds41_fitq_t3_gu_m_g37 SRC ops/kernels/vj_ds41_fitq_t3_gu_m.hip LANE ds41_step0
                  FLAGS -DVJ_FITQ_BUILD_G37 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_fitq_shared_gu_retile SRC ops/kernels/vj_ds41_fitq_shared_gu_retile.hip LANE ds41_step0)
# VJ_DS41_SHARED_COMBINE_FUSED=1 opt-in objects: fused shared pack+GU+act (T=1..4, T=5..6) and shared-down/routed combine.
vj_hsaco_register(NAME vj_ds41_fitq_shared_gu_lo SRC ops/kernels/vj_ds41_fitq_shared_fused.hip LANE ds41_step0
                  FLAGS -DVJ_SHARED_FUSED_PART=1)
vj_hsaco_register(NAME vj_ds41_fitq_shared_gu_hi SRC ops/kernels/vj_ds41_fitq_shared_fused.hip LANE ds41_step0
                  FLAGS -DVJ_SHARED_FUSED_PART=2)
vj_hsaco_register(NAME vj_ds41_fitq_shared_combine SRC ops/kernels/vj_ds41_fitq_shared_fused.hip LANE ds41_step0
                  FLAGS -DVJ_SHARED_FUSED_PART=3)
vj_hsaco_register(NAME vj_ds41_fitq_verify_shared SRC ops/kernels/vj_ds41_fitq_verify_shared.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_dot4_hdr SRC ops/kernels/vj_ds41_fitq_dot4_hdr.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_gu SRC ops/kernels/vj_ds41_fitq_gu.hip LANE ds41_step0)
# Same scalar symbol and ABI, mutually exclusive loader selection.
vj_hsaco_register(NAME vj_ds41_fitq_gu_r SRC ops/kernels/vj_ds41_fitq_gu.hip LANE ds41_step0
                  FLAGS -DVJ_FITQ_BUILD_R)
vj_hsaco_register(NAME vj_ds41_fitq_gu_shared SRC ops/kernels/vj_ds41_fitq_gu_shared.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_stage0 SRC ops/kernels/vj_ds41_raw_wob_stage0.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_raw_gu SRC ops/kernels/vj_ds41_fitq_raw_gu.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_raw_down_h128 SRC ops/kernels/vj_ds41_fitq_raw_down_h128.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_raw_down SRC ops/kernels/vj_ds41_fitq_raw_down.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_down_h128 SRC ops/kernels/vj_ds41_fitq_down_h128.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_down_h128_m SRC ops/kernels/vj_ds41_fitq_down_h128_m.hip LANE ds41_step0)
# Rung 2a: opt-in Raw M=1 dynamic-k (VJ_DS41_RAW_DYNK_MIN=2..5, VJ_DS41_RAW_DYNK_THRESH=0..1). Bounded quality.
vj_hsaco_register(NAME vj_ds41_fitq_dynk_gu SRC ops/kernels/vj_ds41_fitq_dynk.hip LANE ds41_step0 FLAGS -DVJ_DYNK_PART=1)
vj_hsaco_register(NAME vj_ds41_fitq_dynk_bridge SRC ops/kernels/vj_ds41_fitq_dynk.hip LANE ds41_step0 FLAGS -DVJ_DYNK_PART=2)
vj_hsaco_register(NAME vj_ds41_fitq_dynk_down SRC ops/kernels/vj_ds41_fitq_dynk.hip LANE ds41_step0 FLAGS -DVJ_DYNK_PART=3)
vj_hsaco_register(NAME vj_ds41_fitq_dynk_raw_down SRC ops/kernels/vj_ds41_fitq_dynk.hip LANE ds41_step0 FLAGS -DVJ_DYNK_PART=4)
# Rung 1: standalone silicon probes for bench_q2_streamer (no inference dispatch binds them).
vj_hsaco_register(NAME vj_ds41_q2_dp4a_streamer SRC ops/kernels/vj_ds41_q2_dp4a_streamer.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_moonshot_g1_streamer SRC ops/kernels/vj_moonshot_g1_streamer.hip LANE ds41_step0)
# Production VJ_Q2G64 routed FFN, Raw M=1 (VJ_DS41_Q2_ROUTED_OVERLAY / VJ_DS41_Q2_REPACK_AT_LOAD). Bounded quality.
vj_hsaco_register(NAME vj_ds41_q2_gu SRC ops/kernels/vj_ds41_q2_gu.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_q2_down SRC ops/kernels/vj_ds41_q2_down.hip LANE ds41_step0)
# Fused FFN RMS norm + router GEMV for k7 layers (VJ_DS41_ROUTER_GEMV=1, opt-in).
vj_hsaco_register(NAME vj_ds41_router_gemv SRC ops/kernels/vj_ds41_router_gemv.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_router_logits SRC ops/kernels/vj_ds41_router_gemv.hip LANE ds41_step0
                  FLAGS -DVJ_DS41_VERIFY_BATCH_LOGITS)
vj_hsaco_register(NAME vj_ds41_verify_router_logits_v2 SRC ops/kernels/vj_ds41_verify_router_logits_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_router_logits_v3 SRC ops/kernels/vj_ds41_verify_router_v3.hip LANE ds41_step0
                  FLAGS -ffp-contract=off)
vj_hsaco_register(NAME vj_ds41_verify_router_top6_v3 SRC ops/kernels/vj_ds41_verify_router_v3.hip LANE ds41_step0
                  FLAGS -ffp-contract=off -DVJ_DS41_VERIFY_ROUTER_V3_TOP6)
# VJ_DS41_VERIFY_ROUTER_ONEPASS=1: one-launch M=2..6 raw BF16 logits + Wave64 DPP Top-6 for up to 384 experts.
vj_hsaco_register(NAME vj_ds41_verify_router_onepass SRC ops/kernels/vj_ds41_verify_router_onepass.hip LANE ds41_step0)
# Single-pass fused router (ffn_norm RMS + router GEMV + sqrtsoftplus/noaux_tc Top-6, VJ_DS41_ROUTER_FUSED=1, opt-in).
vj_hsaco_register(NAME vj_ds41_router_fused SRC ops/kernels/vj_ds41_router_fused.hip LANE ds41_step0)
# Recipe-D 136-expert fused raw-logits + zero-LDS Wave64 DPP Top-6 (VJ_DS41_ROUTER_136_ULTRA=1, opt-in).
vj_hsaco_register(NAME vj_ds41_router_136_ultra SRC ops/kernels/vj_ds41_router_136_ultra.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_router_onepass SRC ops/kernels/vj_ds41_router_onepass.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_router_super SRC ops/kernels/vj_ds41_router_super.hip LANE ds41_step0)
# DS41 tiny standalone RmsF32 (+ optional Sub4 / Canonical Q8_1 quant), one 256-thread WG (VJ_DS41_RMS_QUANT=1).
vj_hsaco_register(NAME vj_ds41_verify_micro_batch SRC ops/kernels/vj_ds41_verify_micro_batch.hip LANE ds41_step0)
# VJ_DS41_VERIFY_FLAT_FUSE=1 (opt-in, default 0): high-occupancy flat verify twins.
vj_hsaco_register(NAME vj_ds41_verify_flat_hc SRC ops/kernels/vj_ds41_verify_flat_hc.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_flat_chain SRC ops/kernels/vj_ds41_verify_flat_chain.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_flat_rms SRC ops/kernels/vj_ds41_verify_flat_rms.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_rms_quant SRC ops/kernels/vj_ds41_rms_quant.hip LANE ds41_step0)
# VJ_DS41_HC_PRE_FAST=1: 512-thread vectorised 2-WG RMSNorm + Sub4/Q8 quant pair twin.
vj_hsaco_register(NAME vj_ds41_rms_quant_fast SRC ops/kernels/vj_ds41_rms_quant_fast.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_fitq_act_bridge SRC ops/kernels/vj_ds41_fitq_act_bridge.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_moe_dot8_swl10 SRC ops/kernels/vj_moe_dot8.hip LANE ds41_step0
                  FLAGS -DVJ_SWIGLU_CLAMP=1 -DVJ_SWIGLU_LIMIT=10.0f)

# DSpark 32K-shortlist draft-head argmax (w21), loaded only when VEGAJET_DSPARK_SHORTLIST names a shortlist file.
# DS41-1214 large-M prefill suite (w1 port: Q8_0 x Q8_1 tiled GEMM, causal Flash-MLA prefill,
# grouped Q3_DOT8 routed + W4_DOT8 shared MoE prefill). Built with -mllvm -disable-machine-licm; all
# kernels gated <=64 VGPR, 0 B private spill, <24,576 B .text, lds_dword == 0, flat_ops == 0.
vj_hsaco_register(NAME vj_prefill_gemm_q8 SRC ops/kernels/vj_prefill_gemm_q8.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_mla_flash_prefill SRC ops/kernels/vj_mla_flash_prefill.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_prefill_moe_q3_grouped SRC ops/kernels/vj_prefill_moe_q3_grouped.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_prefill_moe_q3_turbo SRC ops/kernels/vj_prefill_moe_q3_turbo.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# W76 DS41 prefill turbo: vj_prefill_q4_rt (tiled W4A4 trunk GEMM) + vj_ds41_idx_score_i8_m (tiled int8 indexer
# score). Same explicit ABIs and output bits as vj_vm_gemm_q4_kernel / vj_ds41_idx_score_m; opt-in at runtime.
vj_hsaco_register(NAME vj_prefill_turbo SRC ops/kernels/vj_prefill_turbo.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_dspark SRC ops/kernels/vj_ds41_dspark.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_dspark_woa SRC ops/kernels/vj_dspark_woa.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_dspark_ultra_v2 SRC ops/kernels/vj_dspark_ultra_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_dspark_ultra_v3 SRC ops/kernels/vj_dspark_ultra_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_dspark_markov_conf SRC ops/kernels/vj_dspark_markov_conf.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_dspark_v6 SRC ops/kernels/vj_dspark_v6.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_dspark_v5_moe SRC ops/kernels/vj_dspark_v5_moe.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
foreach(part IN ITEMS attention woa ob gu down lookup head router qkv)
    vj_hsaco_register(NAME vj_dspark_v4_${part} SRC ops/kernels/vj_dspark_v4_${part}.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
endforeach()
vj_hsaco_register(NAME vj_dspark_markov_tree SRC ops/kernels/vj_dspark_markov_tree.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_dspark_straight SRC ops/kernels/vj_dspark_straight.hip LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_dspark_shortlist_argmax SRC ops/kernels/vj_dspark_shortlist_argmax.hip LANE ds41_step0)
# DSpark / DS41 separated speculative-verify objects (Opus Spec 3): M <= 4 (<= 12 KiB LDS) and M = 5..6 are two
# independent template instantiations so kVerifyMaxM=6 can never push M<=4 onto the 16.1 KiB LDS cliff.
vj_hsaco_register(NAME vj_ds41_verify_m4 SRC ops/kernels/vj_ds41_verify_m.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_m6 SRC ops/kernels/vj_ds41_verify_m.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6)
# VJ_DS41_VERIFY_MOE_V2=1 (opt-in, default OFF): weight-once K-outer M<=4 down and owner-only activation GU twins.
vj_hsaco_register(NAME vj_ds41_verify_m4_v2 SRC ops/kernels/vj_ds41_verify_m.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MOE_V2=1 -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_m6_v2 SRC ops/kernels/vj_ds41_verify_m.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MOE_V2=1 -DVJ_VERIFY_MAXM=6)
vj_hsaco_register(NAME vj_ds41_verify_gu_m4_v3 SRC ops/kernels/vj_ds41_verify_gu_v3.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_gu_m6_v3 SRC ops/kernels/vj_ds41_verify_gu_v3.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6)
vj_hsaco_register(NAME vj_ds41_verify_gu_m4_v4 SRC ops/kernels/vj_ds41_verify_gu_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_gu_m6_v4 SRC ops/kernels/vj_ds41_verify_gu_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6)
vj_hsaco_register(NAME vj_ds41_verify_gu_m4_v5 SRC ops/kernels/vj_ds41_verify_gu_v5.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_gu_m6_v5 SRC ops/kernels/vj_ds41_verify_gu_v5.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6)
vj_hsaco_register(NAME vj_ds41_verify_gu_m4_v6 SRC ops/kernels/vj_ds41_verify_gu_v6.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_gu_m6_v6 SRC ops/kernels/vj_ds41_verify_gu_v6.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6)
vj_hsaco_register(NAME vj_ds41_verify_gu_m4_compact SRC ops/kernels/vj_ds41_verify_gu_compact.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_gu_m6_compact SRC ops/kernels/vj_ds41_verify_gu_compact.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_down_m4_q2 SRC ops/kernels/vj_ds41_verify_down_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4 -DVJ_Q2_MOE_BUILD=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_down_m6_q2 SRC ops/kernels/vj_ds41_verify_down_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6 -DVJ_Q2_MOE_BUILD=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_k7_q2_moe SRC ops/kernels/vj_ds41_k7_v3.hip LANE ds41_step0 FLAGS -DVJ_DS41_K7_V2_BUILD=1 -DVJ_Q2_MOE_BUILD=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_woa_v3 SRC ops/kernels/vj_ds41_verify_woa_v3.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_woa_pair12 SRC ops/kernels/vj_ds41_verify_woa_pair12.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# Bit-identical LDS-staged replacement of vj_woa_w4_verify_v3 (same WoAArgs/prep; 512-thread WGs, 40 x groups grid).
vj_hsaco_register(NAME vj_ds41_verify_woa_v4 SRC ops/kernels/vj_ds41_verify_woa_v4.hip LANE ds41_step0)
# Keep each owner specialization's address expressions in its own live range.
vj_hsaco_register(NAME vj_ds41_verify_down_m4_v3 SRC ops/kernels/vj_ds41_verify_down_v3.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_down_m6_v3 SRC ops/kernels/vj_ds41_verify_down_v3.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_down_m4_v4 SRC ops/kernels/vj_ds41_verify_down_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=4 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_down_m6_v4 SRC ops/kernels/vj_ds41_verify_down_v4.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_MAXM=6 -mllvm -disable-machine-licm)
# DS41 verify 2D register-tiled weight-once dense trunk GEMV (VJ_DS41_VERIFY_REG_TILE=1): M<=4 <=12 KiB LDS
# and M=5..6 <16.1 KiB LDS are two strict template instantiations in separate code objects.
vj_hsaco_register(NAME vj_ds41_verify_dense_tile_m4 SRC ops/kernels/vj_ds41_verify_dense_tile.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_DENSE_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_dense_tile_m6 SRC ops/kernels/vj_ds41_verify_dense_tile.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_DENSE_MAXM=6)
# Narrow half-wave-per-row verify, one object with independent M4/M6 and format entry points.
set(pmc_flags -DVJ_VERIFY_PMC -mllvm -disable-machine-licm)
foreach(width IN ITEMS 2 3 4 6)
    vj_hsaco_register(NAME vj_ds41_verify_pmc_gu${width} SRC ops/kernels/vj_ds41_verify_gu_compact.hip
                      LANE ds41_step0 FLAGS ${pmc_flags} -DVJ_VERIFY_MAXM=${width})
endforeach()
vj_hsaco_register(NAME vj_ds41_verify_pmc_gu12 SRC ops/kernels/vj_ds41_verify_gu_m12_compact.hip
                  LANE ds41_step0 FLAGS ${pmc_flags})
vj_hsaco_register(NAME vj_ds41_verify_pmc_down2 SRC ops/kernels/vj_ds41_verify_down_v5.hip
                  LANE ds41_step0 FLAGS ${pmc_flags} -DVJ_VERIFY_MAXM=2)
vj_hsaco_register(NAME vj_ds41_verify_pmc_down3 SRC ops/kernels/vj_ds41_verify_down_v5.hip
                  LANE ds41_step0 FLAGS ${pmc_flags} -DVJ_VERIFY_MAXM=3)
vj_hsaco_register(NAME vj_ds41_verify_pmc_down4 SRC ops/kernels/vj_ds41_verify_down_v5.hip
                  LANE ds41_step0 FLAGS ${pmc_flags} -DVJ_VERIFY_MAXM=4)
foreach(width IN ITEMS 6 12)
    if(width EQUAL 12)
        list(APPEND pmc_flags -DVJ_VERIFY_M12)
    endif()
    vj_hsaco_register(NAME vj_ds41_verify_pmc_down${width} SRC ops/kernels/vj_ds41_verify_down_v5.hip
                      LANE ds41_step0 FLAGS ${pmc_flags})
    vj_hsaco_register(NAME vj_ds41_verify_pmc_hc${width} SRC ops/kernels/vj_ds41_verify_hc_collapse_v2.hip
                      LANE ds41_step0 FLAGS ${pmc_flags})
endforeach()
unset(pmc_flags)
foreach(burst IN ITEMS verify_gu_m12_compact verify_dense_v5_m12)
    vj_hsaco_register(NAME vj_ds41_${burst} SRC ops/kernels/vj_ds41_${burst}.hip LANE ds41_step0
                      FLAGS -mllvm -disable-machine-licm)
endforeach()
foreach(burst IN ITEMS verify_down_v5 verify_hc_collapse_v2 verify_woa_v3 verify_router_onepass head_batch)
    vj_hsaco_register(NAME vj_ds41_${burst}_m12 SRC ops/kernels/vj_ds41_${burst}.hip LANE ds41_step0
                      FLAGS -DVJ_VERIFY_M12 -mllvm -disable-machine-licm)
endforeach()
vj_hsaco_register(NAME vj_ds41_verify_dense_v2 SRC ops/kernels/vj_ds41_verify_dense_v2.hip LANE ds41_step0)
# Keep tile-local staging/address temporaries out of the weight burst live set.
vj_hsaco_register(NAME vj_ds41_verify_dense_v3 SRC ops/kernels/vj_ds41_verify_dense_v3.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_dense_v4 SRC ops/kernels/vj_ds41_verify_dense_v4.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# vj_ds41_verify_dense_v5_fx: VJ_DS41_VERIFY_LAUNCH_COLLAPSE (opt-in) fused WoA/quant heads and
# micro-RMS tails on the v5 trunk GEMV (in-dispatch AGENT-scope phase chaining, vj_ds41_verify_phase.hpp).
foreach(sol dense_v5 dense_v5_m1 dense_v5_fx down_v5 hc_collapse_v2)
    vj_hsaco_register(NAME vj_ds41_verify_${sol} SRC ops/kernels/vj_ds41_verify_${sol}.hip LANE ds41_step0
                      FLAGS -mllvm -disable-machine-licm)
endforeach()
foreach(cap IN ITEMS 4 6 12)
    vj_hsaco_register(NAME vj_ds41_verify_dense_pair_m${cap} SRC ops/kernels/vj_ds41_verify_dense_pair.hip LANE ds41_step0
                      FLAGS -DVJ_PAIR_M=${cap} -mllvm -disable-machine-licm)
endforeach()
# VJ_DS41_VERIFY_M2_ULTRA: exact-width batched projection and fusion objects.
vj_hsaco_register(NAME vj_ds41_verify_dense_v5_m3 SRC ops/kernels/vj_ds41_verify_dense_v5_m3.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_ultra_chain SRC ops/kernels/vj_ds41_verify_flat_chain.hip LANE ds41_step0
                  FLAGS -DVJ_VERIFY_ULTRA -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_trunk_sol4 SRC ops/kernels/vj_ds41_verify_trunk_sol.hip LANE ds41_step0
                  FLAGS -DVJ_TRUNK_LEAN=1 -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_trunk_sol SRC ops/kernels/vj_ds41_verify_trunk_sol.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_trunk_sol12 SRC ops/kernels/vj_ds41_verify_trunk_sol.hip LANE ds41_step0
                  FLAGS -DVJ_TRUNK_WIDE=1)
# Opt-in M=12 dense-trunk fusion (VJ_DS41_DENSE_TRUNK_FUSED=1): W4A8 dense+RMS and WoA+quant entries.
vj_hsaco_register(NAME vj_ds41_verify_dense_trunk_fused SRC ops/kernels/vj_ds41_verify_dense_trunk_fused.hip
                  LANE ds41_step0 FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_m2_sol SRC ops/kernels/vj_ds41_verify_m2_sol.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_short SRC ops/kernels/vj_ds41_verify_short.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_short_rq SRC ops/kernels/vj_ds41_verify_combine_rq.hip LANE ds41_step0
                  FLAGS -DVJ_VERIFY_SHORT_RQ -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_ultra_wob_ar SRC ops/kernels/vj_ds41_verify_ultra_wob_ar.hip LANE ds41_step0)
# VJ_DS41_VERIFY_LEAN_M2=1: dedicated MaxM=2 dense object (only loaded when armed).
vj_hsaco_register(NAME vj_ds41_verify_dense_v5_m2 SRC ops/kernels/vj_ds41_verify_dense_v5_m2.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# VJ_DS41_VERIFY_DENSE_V6 (default on under SOL v2): barrier-once M 5..6 W4A8/W4A4 trunk GEMV.
vj_hsaco_register(NAME vj_ds41_verify_dense_v6 SRC ops/kernels/vj_ds41_verify_dense_v6.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# The 256-thread verify ABI must never resolve to the 64-thread legacy object.
vj_hsaco_register(NAME vj_ds41_verify_fast_dense_tile_m4 SRC ops/kernels/vj_ds41_verify_fast_dense_tile.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_DENSE_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_fast_dense_tile_m6 SRC ops/kernels/vj_ds41_verify_fast_dense_tile.hip LANE ds41_step0 FLAGS -DVJ_VERIFY_DENSE_MAXM=6)
vj_hsaco_register(NAME vj_ds41_raw_idx_score_select SRC ops/kernels/vj_ds41_raw_idx_score_select.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_mega SRC ops/kernels/vj_ds41_raw_wob_mega.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_raw_wob_mega_t64 SRC ops/kernels/vj_ds41_raw_wob_mega_t64.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_csa_v2 SRC ops/kernels/vj_ds41_verify_csa_v2.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_verify_woa_v2_m4 SRC ops/kernels/vj_ds41_verify_woa_v2.hip LANE ds41_step0 FLAGS -DVJ_WOA_V2_MAXM=4)
vj_hsaco_register(NAME vj_ds41_verify_woa_v2_m12 SRC ops/kernels/vj_ds41_verify_woa_v2.hip LANE ds41_step0 FLAGS -DVJ_WOA_V2_MAXM=12)
# W37 Unlocks 1, 5, 6.
vj_hsaco_register(NAME vj_ds41_verify_trunk_mega_pre SRC ops/kernels/vj_ds41_verify_trunk_mega_pre.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_verify_trunk_mega_post SRC ops/kernels/vj_ds41_verify_trunk_mega_post.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
# VJ_DS41_BAR0_AR_OVERLAP=1 (opt-in): split-publish BAR0 AllReduce producer/consume kernels.
vj_hsaco_register(NAME vj_ds41_verify_bar0_ar_overlap SRC ops/kernels/vj_ds41_verify_bar0_ar_overlap.hip LANE ds41_step0
                  FLAGS -mllvm -disable-machine-licm)
vj_hsaco_register(NAME vj_ds41_ep3_alltoall SRC ops/kernels/vj_ds41_ep3_alltoall.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_kapatch SRC ops/kernels/vj_ds41_kapatch.hip LANE ds41_step0)
# Mistral 5 Nano gated DeltaProduct mixer core (step 1..5 tokens + chunked prefill), ops/kernels/vj_m5n_gdp_abi.hpp.
# The pre-RA scheduler clusters the LDS loads of q/k in front of the 32 register-resident state values and spills.
vj_hsaco_register(NAME vj_m5n_gdp SRC ops/kernels/vj_m5n_gdp.hip LANE root
                  FLAGS -mllvm -enable-misched=false -mllvm -disable-machine-licm)
# DS4.1 GSQ-RCO IQ1_M routed-expert kernels (M=1, all 5 IQ types, mixed 3/3/3 + 4/2/3-3/2/4 layouts).
vj_hsaco_register(NAME vj_ds41_iq1m_act_quant SRC ops/kernels/vj_ds41_iq1m_act_quant.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_iq1s SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_iq1s SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_iq1m SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_iq1m SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_iq2xxs SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_iq2xxs SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_iq2xs SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_iq2xs SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_iq2s SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_iq2s SRC ops/kernels/vj_ds41_iq1m_m1.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=1)
# DS4.1 GSQ-RCO IQ1_M batched M=2..6 routed-expert kernels (all 5 IQ types, mixed layouts).
vj_hsaco_register(NAME vj_ds41_iq1m_gu_batch_iq1s SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_batch_iq1s SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_batch_iq1m SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_batch_iq1m SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_batch_iq2xxs SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_batch_iq2xxs SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_batch_iq2xs SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_batch_iq2xs SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_batch_iq2s SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_batch_iq2s SRC ops/kernels/vj_ds41_iq1m_batch.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=1)
# DS4.1 GSQ-RCO IQ1_M dense projection kernels (Q5_K, Q5_K GU, Q8_0, BF16).
vj_hsaco_register(NAME vj_ds41_iq1m_dense SRC ops/kernels/vj_ds41_iq1m_dense.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_index SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=1 -DVJ_IQ_INDEX_BASE)
vj_hsaco_register(NAME vj_ds41_iq1m_peer_post SRC ops/kernels/vj_ds41_iq1m_peer_post.hip LANE ds41_step0 FLAGS -ffp-contract=off)
vj_hsaco_register(NAME vj_ds41_iq1m_radix SRC ops/kernels/vj_ds41_iq1m_radix.hip LANE ds41_step0 FLAGS -ffp-contract=off)
vj_hsaco_register(NAME vj_ds41_iq1m_prefill_pair SRC ops/kernels/vj_ds41_iq1m_prefill_pair.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_prefill_q5x4 SRC ops/kernels/vj_ds41_iq1m_prefill_q5x4.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_prefill_hc8 SRC ops/kernels/vj_ds41_iq1m_prefill_hc8.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_compact SRC ops/kernels/vj_ds41_iq1m_compact.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_prepare SRC ops/kernels/vj_ds41_iq1m_prepare.hip LANE ds41_step0 FLAGS -ffp-contract=off)
vj_hsaco_register(NAME vj_ds41_iq1m_csa_f32 SRC ops/kernels/vj_ds41_csa.hip LANE ds41_step0 FLAGS -DVJ_DS41_CSA_PART=2 -DVJ_IQ_CSA_F32)
vj_hsaco_register(NAME vj_ds41_iq1m_dense_f32 SRC ops/kernels/vj_ds41_iq1m_dense_f32.hip LANE ds41_step0)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_f32_iq1s SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_f32_iq1s SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_f32_iq1m SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_f32_iq1m SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=29 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_f32_iq2xxs SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_f32_iq2xxs SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=16 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_f32_iq2xs SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_f32_iq2xs SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=17 -DVJ_IQ_OP=1)
vj_hsaco_register(NAME vj_ds41_iq1m_gu_m1_f32_iq2s SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=0)
vj_hsaco_register(NAME vj_ds41_iq1m_down_m1_f32_iq2s SRC ops/kernels/vj_ds41_iq1m_m1_f32.hip LANE ds41_step0 FLAGS -DVJ_IQ_TYPE=22 -DVJ_IQ_OP=1)
