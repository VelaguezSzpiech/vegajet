#!/usr/bin/env python3
"""Check that the by-value kernarg images core/vm_ds41_dispatch.cpp packs match the code objects' own ABI.
usage: ds41_abi_check.py HSACO_DIR [LLVM_READELF]
For each (object, symbol, bytes) the explicit kernel arguments in the amdhsa notes must end at exactly `bytes`; if the
kernel lists hidden_block_count_x it must sit at align_up(bytes, 8) (where the KFD backend writes the v5 implicit block)."""
import re, subprocess, sys
d = sys.argv[1]; RE = sys.argv[2] if len(sys.argv) > 2 else "/opt/rocm/lib/llvm/bin/llvm-readelf"
T = [("vj_ds41_hc.hsaco", "vj_ds41_hc_split_sinkhorn", 60), ("vj_ds41_hc.hsaco", "vj_ds41_hc_pre", 32),
     ("vj_ds41_hc.hsaco", "vj_ds41_hc_post", 48), ("vj_ds41_hc.hsaco", "vj_ds41_f32_to_bf16", 20),
     ("vj_ds41_hc_pre_fused.hsaco", "vj_ds41_hc_pre_fused", 144),
     ("vj_ds41_hc_pre_fast.hsaco", "vj_ds41_hc_pre_fast", 152),
     ("vj_ds41_hc_pre_v2.hsaco", "vj_ds41_hc_pre_v2", 152),
     ("vj_ds41_dual_qkv_rms.hsaco", "vj_ds41_dual_qkv_rms", 160),
     ("vj_ds41_dual_qkv_rms_v2.hsaco", "vj_ds41_dual_qkv_rms_v2", 160),
     ("vj_mla_olora_w4_ultra.hsaco", "vj_mla_olora_w4_ultra", 48),
     ("vj_mla_olora_w4_v2.hsaco", "vj_mla_olora_w4_v2", 48),
     ("vj_ds41_rms_quant_fast.hsaco", "vj_ds41_rms_quant_pair_fast", 128),
     ("vj_ds41_hc_post_ar_fused.hsaco", "vj_ds41_hc_post_ar_fused", 168),
     ("vj_ds41_engram.hsaco", "vj_ds41_engram", 36),
     ("vj_ds41_engram.hsaco", "vj_ds41_engram_gather", 144),
     ("vj_ds41_engram_batch_gather.hsaco", "vj_ds41_engram_batch_gather", 144),
     ("vj_ds41_cand.hsaco", "vj_ds41_cand_select", 44), ("vj_ds41_cand.hsaco", "vj_ds41_cand_apply", 24),
     ("vj_mla_kv_ring.hsaco", "_ZN7vjdelta24window_ring_write_kernelEPKtPhjjjjj", 36),
     ("vj_mla_kv_ring.hsaco", "vj_ds41_ring_fuse", 36),
     ("vj_mla_kv_ring.hsaco", "_ZN7vjdelta21attn_idx_build_kernelEPiPKijjjjj", 36),
     ("vj_mla_kv_ring.hsaco", "_ZN7vjdelta16kv_gather_kernelENS_10GatherArgsE", 56),
     ("vj_mla_splitkv.hsaco", "vj_mla_splitkv", 24)]
T += [(f"vj_mla_olora_mt{m}.hsaco", f"_ZN7vjdelta17olora_wo_a_kernelILi{m}EEEvPKtS2_Pvjjjjjj", 48) for m in (1, 2, 4, 8)]
T += [(f"vj_mla_olora_fp8_mt{m}.hsaco", f"_ZN7vjdelta21olora_wo_a_fp8_kernelILi{m}EEEvPKtPKhPvjjjjjj", 48) for m in (1, 2, 4, 8)]
T += [("vj_mla_olora_w4.hsaco", "_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj", 48)]
T += [("vj_ds41_tail_fused.hsaco", "vj_ds41_idx_front_fused", 8),
      ("vj_ds41_tail_fused.hsaco", "vj_ds41_idx_tail_fused", 272)]
T += [("vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_b", 64), ("vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_dual", 96),
      ("vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_sk", 80),
      ("vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_b_ultra", 64),
      ("vj_ds41_trunk_gemv_b.hsaco", "vj_ds41_trunk_gemv_dual_ultra", 96)]
T += [("vj_ds41_head.hsaco", "vj_ds41_head", 160), ("vj_ds41_head_q2.hsaco", "vj_ds41_head_q2", 160),
      ("vj_ds41_head_q2.hsaco", "vj_ds41_head_q2_screen", 208),
      ("vj_ds41_head_rescore.hsaco", "vj_ds41_head_rescore", 192)]
T += [("vj_ds41_head_sl_m1.hsaco", "vj_ds41_head_sl_m1", 192),
      ("vj_ds41_head_sl_m4.hsaco", "vj_ds41_head_sl_m4", 192),
      ("vj_ds41_head_sl_m6.hsaco", "vj_ds41_head_sl_m6", 192),
      ("vj_ds41_head_sl_m12.hsaco", "vj_ds41_head_sl_m12", 192)]
T += [(f"vj_router_r{r}k{k}.hsaco", f"vj_router_sqrtsf_topp_r{r}k{k}", 76) for r in range(1, 7) for k in (3, 6)]
# Rung 1/2 (opus_rung12): dynamic-k FITQ objects (opt-in VJ_DS41_RAW_DYNK_MIN) and the Q2 probe.
T += [("vj_ds41_fitq_dynk_gu.hsaco", "vj_ds41_fitq_t3_gu_dynk", 112),
      ("vj_ds41_fitq_dynk_bridge.hsaco", "vj_ds41_fitq_gu_bridge_dynk", 80),
      ("vj_ds41_fitq_dynk_down.hsaco", "vj_ds41_fitq_down_h128_dynk", 96),
      ("vj_ds41_fitq_dynk_raw_down.hsaco", "vj_ds41_fitq_raw_down_h128_dynk", 96),
      ("vj_ds41_q2_dp4a_streamer.hsaco", "vj_ds41_q2_dp4a_streamer", 48),
      ("vj_ds41_q2_dp4a_streamer.hsaco", "vj_ds41_q2_stream_only", 48),
      ("vj_ds41_q2_gu.hsaco", "vj_ds41_q2_gu_raw", 56),
      ("vj_ds41_q2_down.hsaco", "vj_ds41_q2_down_raw", 48)]
bad = 0
for obj, sym, want in T:
    notes = subprocess.run([RE, "--notes", f"{d}/{obj}"], capture_output=True, text=True).stdout
    blk = [b for b in re.split(r"\n  - \.args:", notes)[1:] if re.search(r"\.symbol:\s+" + re.escape(sym) + r"\.kd", b)]
    if not blk:
        print(f"FAIL {obj} {sym}: kernel not found"); bad += 1; continue
    args = re.findall(r"\.offset:\s+(\d+)\s*\n\s*\.size:\s+(\d+)\s*\n\s*\.value_kind:\s+(\w+)", blk[0]) or \
           [(o, s_, k) for o, s_, k in re.findall(r"\.offset:\s+(\d+)[^\n]*\n(?:[^\n]*\n)*?\s*\.size:\s+(\d+)[^\n]*\n(?:[^\n]*\n)*?\s*\.value_kind:\s+(\w+)", blk[0])]
    exp = [(int(o), int(s_)) for o, s_, k in args if not k.startswith("hidden")]
    hid = [int(o) for o, s_, k in args if k == "hidden_block_count_x"]
    end = max(o + s_ for o, s_ in exp)
    ks = re.search(r"\.kernarg_segment_size:\s+(\d+)", blk[0])
    # hidden_block_count_x is only listed when the kernel reads it; when listed it must sit at align_up(bytes, 8)
    ok = end == want and (not hid or hid[0] == (want + 7) // 8 * 8)
    print(("PASS" if ok else "FAIL"), f"{obj:28s} explicit_end={end:3d} (packed {want:3d}) kernarg_segment_size={ks.group(1) if ks else "?"} hidden_block_count_x={"@%d" % hid[0] if hid else "unused"} {sym}")
    bad += 0 if ok else 1
sys.exit(1 if bad else 0)
