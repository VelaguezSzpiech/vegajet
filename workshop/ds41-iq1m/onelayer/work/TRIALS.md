| run | commit | what | measured | verdict |
|---|---|---|---|---|

## Cycle 1 — `onelayer-attn-entry` (`oneattn`, bit 25) — **REFUTED ON SILICON (+181 us)**
- `oneattn_p1` (Card 0, real weights): 9/10 buffers bit-exact, 1-ULP `fmaf` diff on `coeffs` (`relL2=3.77e-9`), fixed in `3bab86a7`, zero faults.
- `oneattn_ab16` (Cards 0,1,2, pos=16 M=1, 40 pairs, EXACT PASS all arms): +oneattn 11.148 ms vs base 10.967 ms = **+181 us slower (+4.52 us/L)**, `-120 launches/step`. Cause: codevram launch gap ~1.5-2 us; 80 idle WGs spin-polling GLC wait_gen during 40-WG post_y + 3 global atomic/wbinvl1 barriers + 13.5 KB I-cache. Default OFF.

## Cycle 2 — `onelayer-ffn-2q-parallel` (`one2q`, bit 31, commit `faa846c4` + race fix `62ec277c`) — **REFUTED standalone on mega6**
- Proof 769 us (`ram-prove` PROVED); CPU `cpu_one_2q.log` PASS + `gate/order_check.py` faulty=RACE / fixed=PASS.
- `one2q_mega6_p16` rc=1 (race: missing order between queues; fixed by `62ec277c` Rank-0 direct mail y_out + BARRIER_AND shared_done).
- Standalone 2nd queue on mega6 refuted (`flow_aux_tp3_p1200b` exact PASS): shared_down already ends 8-21 us before routed_gu; flow `auxqueue` +79 us M6 / -9 us M1. Kept fixed one2q as foundation (later retired).

## Cycle 3 — `onelayer-gpu-route-m1` (`gpuroute`, bit 30, commit `e6eb09fd`) — **REFUTED ON SILICON (-6 us 1Q / +572 us 2Q, EXACT PASS)**
- CPU `cpu_gpu_route_m1.log` PASS (24 VGPR, 42 SGPR, 0 spill, 12.6 KiB text; 40 real GGUF layers relL2=3.84e-09, 240/240 ids exact; `order_check.py` PASS; `ram::Cache` regression test).
- `gpuroute_mega6_p16b` (pos=16 M=1, 3 arms, EXACT PASS, evicted_ms=0): Arm0 base 11.244 ms; Arm1 +gpuroute 1Q paired **-6 us [-737,+319]**; Arm2 +gpuroute+one2q 2Q **+572 us [+32,+1526]**. Cause: 1-CU FP64 kernel 12-15 us/L serial on Card 1 before shared GU/down, while CPU routing already hides behind Card 1 shared GU/down. Default OFF/retired.

## Cycle 4 — `onelayer-qasplit-par` (`qasplit`, bit 31, join `a9d55360`) — **REFUTED (+270 us, EXACT PASS)**
- Proof 505 us; CPU `cpu_qasplit_par.log` PASS (bitEq=1, real GGUF).
- JOIN to combined run; `onelayer_ab_p1200b`: **+270 us [+152,+641]** median, relL2 5.58e-3 (engram rounding tie). Cause: 2-card qa_kv split added two P2P round-trips + full L2-invalidating sys_acq before state_prepare_wait. Retired.

## Cycle 5 — `onelayer-copy-pub-cut` (`copypub`, bit 30, commit `44f4d0eb`) — **REFUTED (+340 us, EXACT PASS)**
- Proof 369 us; CPU `cpu_copypub_cut.log`.
- `onelayer_ab_p1200b`: **+340 us [+68,+592]** median, `-398 launches/step`, bitEq=5/5. Cause: 120x synchronous PCIe BAR0 MMIO readbacks in flush_host_vram stalled CPU routing under GPU PCIe traffic; routed_down direct writes into COHERENT (L2-bypass) flow6_mail_ penalized RMW vs cached scratch y_f32. Retired.

## Cycle 6 — `onelayer-wb-logit-stage` (`wbhead`, commit `407ad9a5`) — **REFUTED (M1 +51 us, M6 +181 us, EXACT PASS)**
- Proof 500 us; `wbhead_mega12_p1200` rc=0, bitEq 5/5. Cause: alloc_queue_gtt is already WB-cached on this kernel (userptr WB saved 0 us M1); removing 6-thread OMP at M6 lost +181 us. Retired.

## Cycle 7 — `onelayer-intertok-pause` (`intertok`, bit 30, commit `d273f560`) — **PROVEN 410 us, CARD pending**
- Kernel `vj_ds41_iq1m_commit_ring_m6` (8 VGPR, 19 SGPR, 0 spill, 476 B code): 40 layers ring commit in 1 launch 40 WG, wrap-safe keep=1..6.
- `cpu_commit_ring.log`: PASS real=1 bitEq=1 mode=new layers=40 wrap=1. Sim: base 40x `kfd_memcpy_u32@1` = 1.271 us each (50.84 us) -> new 1x `commit_ring_m6@40` = 2.433 us. 117 fewer launches folded into lm_head; total booked 410 us.
- Added commit `f2c8834c` (announce intertok in `commit_ring_m6` enqueue path too; merge_gate PASS; rebuilt b/o9, dry/preflight rc=0).
- **Card run attempt `intertok_both1` (16,1200, 32 tokens, 2 arms) blocked by external gpuq safety latch HOLD**: every 60 s retry answered `gpuq: closed: HOLD: safety latch` until 20-try limit; CARD-LOG entry `06:34:58 rc=queue` (never started, no result). Safety hold: sysfs temps 40-49 C, `vrmem1` sensor reads 109, heavy CPU load; `gpuq recover --dry-run` refused-unknown; coordinator notified in `main/work/INBOX.md`. Resubmit as `intertok_both2` once hold cleared.

## Cycle 8 — `onelayer-m1-bundle` (`obpub` bit 31 + `newwin` bit 32 + `codepack` bit 33, commits `5aa9a145`, `bd1b8c0d`) — **PROVED 220.9 us (CPU PASS, CARD pending)**
- Proof `5aa9a145`: `iron-rule ram-prove` PROVED (`8743.77 -> 8522.91 us`), `lessons.credit = 220.85 us` (OB-fused-pub `124.0 us` + new_win batch `58.9 us` + official `irongate/sim` `8a40d2d72d96` UPDATE 135 `fetch=545->100`: `idx_select_m6@1` `15.264->11.594 us` = `23.68 us` and `p2p_wait_m6@1` `5.644->2.806 us` = `14.28 us`; runtime codepack also prefetches `state_prepare` ~100 us and `compress_ikey/kv` ~6 us, whose `v_cmp_class_f64_e32` hits `rc=70` in official `emu.cpp`).
- Implementation `bd1b8c0d`: `uint64_t flowsw` (keeping `kInterTok` bit 30 untouched), `kObPub` bit 31, `kNewWinBatch` bit 32 (`collapse`/`finish_in_chain`-safe), `kCodePack` bit 33 (`core/kfd_code_pack.hpp` + `Device::pack_loaded_code` sourcing `@vram` twins so `.rodata` stays in VRAM).
- CPU checks: `test_ds41_code_pack.py` (LLVM-objdump oracle on all 35 Rank-0 + 21 Peer real `.hsaco` kernels, 10+10 pc-rel exact, 384+128 tail loads inside BO, 5/5 negative tests refused) PASS; `cpu_m1_bundle.log` (real Layer 0 GGUF `attn_output_b`, 2-epoch arrival reset) `PASS real=1 bitEq=1 relL2=0.00e+00 ob_pub_bd=0 epochs_reset=2 flowsw64=1 newwin_bounds=1`; `test_iq_flow_m6`, `test_iq_p2p_chain_m6`, `test_iq_begin_fast_m6`, `VEGAJET_CPU_ONLY` compile, `bundle.sh --cpu 16/1200`, `intertok.sh --cpu 16/1200`, and `merge_gate.py 3f32ebb0..bd1b8c0d` ALL PASS.
- Card run `bundle_m1_both1` ready (after `intertok_both2`); cards closed under `gpuq` HOLD (UPDATE 139).
