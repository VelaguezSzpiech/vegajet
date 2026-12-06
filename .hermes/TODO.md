# Pipeline TODO (anchor 2a87bda, feat/universal-engine)

`.hermes/hooks/stop_gate.sh` exits 2 while any box below is unchecked or any task in
`pipeline_state.json` is not DONE. Check a box only after its command actually ran green.

## t1_fastgate_wave64_eps
- [x] t1.1 Review on-disk t1 diff (vj_universal_vm.hip gemv_f32, vm_engine.cpp eps, model_blueprints rms_eps)
- [x] t1.2 gemv_f32: coalesced LDS-staged loads, serial per-row FMA order (lane-split FP32 and FP64 both failed parity), router stays a separate Aux launch
- [x] t1.3 rms_eps from GGUF `<arch>.attention.layer_norm_rms_epsilon` (1e-6 fallback) reaches every RMS/L2 descriptor
- [x] t1.4 CPU unit test for rms_eps metadata read builds + passes
- [x] t1.5 fast_gate.sh --gpu-build/--hsaco vj_universal_vm: 0 waived, 0 B spill, <=64 VGPR, <24576 B .text, lds_dword=0
- [x] t1.6 gpuq live flint TP=3 capital-of-france: first_diff_char=-1
- [x] t1.7 gpuq live flint TP=3 fibonacci: first_diff_char=-1
- [x] t1.8 flint TP=3 decode <=90 ms/tok, 0 UE/DE, TMem <75 C (89.9 ms/tok, 0 UE/CE/DE, HBM max 47 C, rig/w3-213611)
- [x] t1.9 pipeline_state t1 DONE + commit

## t2_qwen4exp_tp3
- [x] t2.1 Inspect core/vm_interp_qwen4exp.*, core/vm_lower_qwen4exp.hpp, tests/test_interp_qwen4exp.cpp, cmake/lanes/interp_qwen4exp.cmake
- [x] t2.2 Wire the 9 qwen4exp opcodes into core/vm_interp.cpp (raw HcPost projection, no double scaling)
- [x] t2.3 Finalize + commit core/vm_lower_qwen4exp.hpp contract
- [x] t2.4 core/vm_lower_qwen4exp.cpp: shexp sigmoid gate (ffn_gate_inp_shexp.weight)
- [x] t2.5 GDN/HC TP layout: mixer replicated on every rank (parity-first, owner-approved in place of the 352/320/352 multi-range split), experts FF-row split on 32-row units
- [x] t2.6 core/vm_lower_qwen4exp.cpp: RoPE base 1e7, rot 64
- [x] t2.7 MADV_PAGEOUT parallel repack hygiene
- [x] t2.8 tests/test_interp_qwen4exp.cpp CPU parity TP=3 green
- [x] t2.9 fast_gate.sh green
- [x] t2.10 gpuq live Qwen4-35B-A3B Q4_K_XL TP=3 vs 16-token llama.cpp golden: first_diff_char=-1, 0 UE/DE
- [x] t2.11 pipeline_state t2 DONE + commit

## t3_hy4_flashnext_tp3
- [x] t3.1 Commit core/vm_interp_hy4.hpp contract (hy4 lowering already lives in core/vm_layer_program.cpp)
- [x] t3.2 core/vm_interp_hy4.cpp: MLA absorb + latent attention
- [x] t3.3 core/vm_interp_hy4.cpp: HC ops, sparse kpool indexer, Engram
- [x] t3.4 core/vm_lower_hy4.cpp: lowering, dual 1e7/1e4 rot-64 RoPE (2f73e6c; TP=3 numerics 6c2cca9, f23ad30)
- [x] t3.5 sub-4 activation-scale alignment for Q2_DOT8/Q3_DOT8 (native 2-bit sources take VJ_Q2_DOT8, owner ruling; IQ experts stay at disk bits)
- [x] t3.6 CPU parity TP=3 green: tests/test_interp_hy4_tiny.cpp (TP=3 vs TP=1 top-1 within 1e-3, llama.cpp goldens on synthetic hy_v4_flash) + test_universal_e2e; full ctest 322/322 at 6ea0457
- [x] t3.6a Parity rule (owner 2026-12-06: margin-aware, Hy4 only; strict for Flash-Next/Qwen4/Flint/fib) -- tools/greedy_parity.py + vj_greedy_parity_selftest (e4ed926): exact until the first divergence, which must be a llama.cpp near-tie (engine pick in llama.cpp's top-2, gap below threshold), top-5 logged; strict first_diff_char=-1 where it holds. Encode in the golden compare tool + test
- [ ] t3.7 fast_gate.sh green
- [ ] t3.7a Attach time <60 s (Hy4: ~220 s -> 88.4 s at e4ed926, disk-bound: 1.6 GB/s ceiling on a 197k-extent file, ~53 s floor; Flash-Next not re-measured)
- [ ] t3.8 gpuq live Qwen3.8-Flash-Next TP=3: attach <60 s, golden parity (margin rule), 0 UE/DE
- [ ] t3.9 gpuq live Hy4-flash TP=3: attach <60 s, golden parity (margin rule), 0 UE/DE -- parity + health PASS at f078d4d (rig/w5-hy4att2-*: capital margin PASS gap 0.3487, fib strict 16/16, 0 UE/CE/DE, HBM <=57 C, junction <=69 C); attach 87-91 s still FAILS <60 s
- [ ] t3.10 pipeline_state t3 DONE + commit

## t4_plugplay_serve_final
- [ ] t4.1 gpuq live tools/live_tp3_plugplay_e2e.py vs `vegajet serve --universal` TP=3, no shard flags
- [ ] t4.2 GET /v1/models + streaming /v1/chat/completions + /v1/messages SSE verified
- [ ] t4.3 FINAL_GATE=1 full outer gate (three-build matrix; test_spec_runtime isolated if needed)
- [ ] t4.4 privacy_audit.sh rc=0
- [ ] t4.5 pipeline_state t4 DONE, stop_gate.sh exit 0, commit
- [ ] t4.6 Consolidated TP=3 scorecard: Flint, Qwen4-35B-A3B, Flash-Next, Hy4-flash
