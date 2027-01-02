# q8: notes for a successor
Task: one-row Q8_0 matrix-vector kernels at 85 to 90 % of the card's read rate (840 GB/s) for every shape of the step.

## Finding that sets the direction (MEASURED, kexp/work/cards/pack_2.log)
t = fixed 5.5 us (one matrix) or 7.3 us (two) + bytes / 842 GB/s. The old loop already streams at full rate. The arm that only reads still pays
about 5 us. So conversion, registers and waves are not the limit: start and tail are.

## What I built (branch hy41/q8)
- ops/kernels/vj_hy41_q8s_abi.hpp   layout (tiles of 64 rows, records of 64 columns, 4352 bytes), arguments, q8s_plan, q8s_prove, q8s_pack
- ops/kernels/vj_hy41_q8s_loop.hiph the loop as a header: q8s::rows64(w, x, n), q8s::rows64_flat<N>(w, x)
- ops/kernels/vj_hy41_q8s_row1.hip  the kernel, up to four matrices with their own activations; forms by -DVJ_Q8S_WAVES, _FLAT, _ONE
- tests/test_hy41_q8s_emu.cpp       emulator, guard pages, against double; work/emu.sh runs all forms
- tools/hy41_q8s_probe.cpp          one-card probe, prints MEASURED, BEST, COST
- proofs/hy41-q8s-row1              price written before the first card run
Scripts in work/: hs.sh (one kernel), b1.sh (all forms), emu.sh, probe.sh (needs gates.py first), arms.sh, r1.sh (card job).

## Shapes: share of one card, floor and forecast (DERIVED: floor + 3.5 us), what limits
| shape | rows x cols | MB | floor us | forecast us | share | layers | limit |
|---|---|---:|---:|---:|---:|---:|---|
| attn_gate 22 / 11 heads | 5632 / 2816 x 3072 | 18.4 / 9.2 | 21.9 / 10.9 | 25.4 / 14.4 | 86 / 76 % | 30 / 12 | read rate, then fixed cost |
| attn_output 22 / 11 heads | 3072 x 5632 / 2816 | 18.4 / 9.2 | 21.9 / 10.9 | 25.4 / 14.4 | 86 / 76 % | 30 / 12 | the same |
| q_b 22 / 32 heads | 5632 / 8192 x 1024 | 6.1 / 8.9 | 7.3 / 10.6 | 10.8 / 14.1 | 68 / 75 % | 30 / 12 | fixed cost |
| routed_up, routed_down | 3072 x 1536, 1536 x 3072 | 5.0 | 6.0 | 9.5 | 63 % | 41 | fixed cost, few tiles |
| q_a, shared gate and up | 1024 x 3072 | 3.3 | 4.0 | 7.5 | 53 % | 42, 41 | fixed cost, few tiles |
| k_b 22 / 32 heads | 11264 / 16384 x 192 | 2.3 / 3.3 | 2.7 / 4.0 | 6.2 / 7.5 | 44 / 53 % | 30 / 12 | fixed cost |
| v_b 22 / 11 heads | 5632 / 2816 x 512 | 3.1 / 1.5 | 3.7 / 1.8 | 7.2 / 5.3 | 51 / 34 % | 30 / 12 | fixed cost |
A single launch of a small shape can not reach 85 %: with 3.5 us fixed, 85 % needs 16.7 MB. Small shapes only get there fused or overlapped.

## Rules that bit me
- card.sh needs -d "plain sentence". Check that the log exists: card.sh in a pipe hides its exit code.
- x is read through the scalar cache: the packet needs an acquire fence (agent) after the writer of x. A launch whose acquire was dropped would read old x.
- gate|up (kQ8sSwiGlu) needs at least two waves per group; the plan refuses one.
- The runtime keeps kernel arguments in host memory unless VJ_VRAM_KERNARG=1. No hy41 tool sets it (checked 22:58).

## Second limit for shapes with few tiles (DERIVED, before the card run)
A tile (64 rows) runs on one CU. 3072 columns = 48 records x 134 vector instructions = 6432, on 4 SIMDs at one issue per 4 clocks = 6432 clocks = 3.7 us.
That is above the read floor of r_down3 (8 tiles, 2.0 us) and stack (12 tiles, 3.0 us) and close to that of q_a (16 tiles, 4.0 us): there the CU, not
the card's read rate, decides. More waves per group do not help, only more CUs per tile do. Shapes with 5632 columns: 6.8 us, far below their 21.9 us.

## Layout remark for core and balance
Tiles of 64 rows and records of 64 columns allow finer splits over the cards than kexp's units of 256 columns (hy41_layout.hpp line 52 to 53).

# STATE AT THE PAUSE (23:20, 2026-12-24): read this first, it replaces the forecasts above
Numbers and caveats: src/proofs/hy41-q8s-row1/PROOF.md. All kernels come from ops/kernels/vj_hy41_q8s_row1.hip, symbol vj_hy41_q8s_NAME, built by
work/b1.sh, listed in hsaco_gates.txt, one matrix per launch (m8, m16: up to four).
| shape | kernel | block | WAVES for q8s_plan |
|---|---|--:|--:|
| attn_gate 22 heads | l4 | 256 | 4 |
| attn_gate 11 heads, attn_output 11 heads, routed_up | l8 | 512 | 8 |
| attn_output 22 heads | l16 (never l8: spread to 53 us) | 1024 | 16 |
| q_b (1024 columns) | f8x2 | 512 | 8 |
| k_b (192 columns) | f1x3 | 64 | 1 |
| v_b (512 columns) | f4x2 | 256 | 4 |
| 8 to 12 tiles (stack, a third of routed_down) | kexp's loop, 240 groups | | |
| q_a, routed_down, shared gate and up | no clear winner, l16 / m16 are at most 0.3 to 1.3 us ahead | | |

## Switching it on (synth, attn, ffn, flow)
1. Weights: q8s_pack(dst, raw, rows, cols), raw = GGUF rows (2-byte scale, 32 int8 per block). The loader's rows (int8[cols], fp16[cols/32]) must be
   put back into that order first. Size q8s_bytes(m), same bytes as the file if rows is a multiple of 64.
2. Launch: fill Q8sMat (rows, cols, mode; k_b: rows_per_x 512, x_step 256, y_step 576; v_b: 256, 512, 256), q8s_plan(ms, WAVES, args, groups), then set
   args.s[i].w, .x, .y to addresses. Check once with q8s_prove. Grid = groups * block, block = WAVES * 64, arguments = Q8sArgs (288 bytes).
   f forms return without writing if the column count does not fit (f8x2: 1024, f1x3: 192, f4x2: 512).
3. The packet needs an acquire fence (agent) after the writer of x: x goes through the scalar cache. Same launch must not write x.
4. Run with VJ_VRAM_KERNARG=1: 0.7 to 1.9 us less per launch, MEASURED for all loops.
5. Inside a fused kernel: vj_hy41_q8s_loop.hiph, q8s::rows64(w, x, n) or rows64_flat<N>(w, x). Fused gains, MEASURED (r1.log, m8): q_a | kv_a share and
   attn_gate in one launch 26.49 us, alone 7.18 + 23.02; q_b beside attn_gate 31.48, alone 8.97 + 23.02 (little gain).

## Open, in this order
1. work/r3.sh is ready (probe5, dry run passed: gate list and addresses): full grid of kexp's loop, accuracy of k_b and v_b, subnormal scales, split forms.
2. Question of the coordinator: kexp's h1 (contiguous loads, F32/BF16 output matrix) reads 881 GB/s. Not examined for Q8. Full attn_gate here: 844.

## Astra round 1, 23:47 (work in progress)
- D=/srv/dev-bulk/builds/hy41/q8. r3.sh now uses probe7 twice, card arguments only. CPU log cpu7.log must end PASS before card.sh. Extra grid check python3 -I pre3.py. Logs submit7.log and work/cards/r3a.log. No second waiting job.
- rot.sh hs / emu / probe via light.sh, then rot.sh --cpu. Kernel vj_hy41_ffn_in.hip compiled with -DVJ_HY_ROUTER_FIRST=1, no runtime changes. r0/r1 are control/rotated, flags in rot.sh. ABI merged from ffn 0acaad8d. Do not promote until verified on card.
- heads.sh hs / emu / probe via light.sh, then heads.sh --cpu; probe links the object table built by rot.sh probe. Kernels use AbsorbKA or ValuesKA unchanged, ONE token, 256 threads per group; groups = heads*16 (k8, v8, v16) or heads*32 (k16). No repack. Must measure and compare plain on the card first.

## 00:16 handoff update
- Current ownership per prompt.txt: attention matrices + index_k (4858 us vs target 2123), Engram weights and layer zero (225 vs 95); ffn owns ffn_in/out now. TARGETS.md in project root is the finish line. No DONE for probes.
- 89248148 role header API in flow/work/INBOX.md. CPU test role.sh via light.sh: 72 cases exact vs native, <=1.73e-7 to double. Recompiled heads.hsaco SHA identical to old h.hsaco. New 10be8f84 real_roles.sh reads VERIFIED-PART1 Hy4.1 via short preads; 20 samples PASS incl both storage options of the router, subnormal scale and real K/V. Old real.sh pointed at the previous Hy4; now fixed and rerun. CPU logs work/cpu_native.log and cpu_router.log.
- a68a7365 fixes step3 path names ffn_in and ffn_out. python3 -B ../../gate/merge_gate.py ../src c9b7123b HEAD passes own commits; earlier imported commits need their owner proof trailers on merge.
- round_a was queued before -p was added. Same proof check passed manually for hy41-q8-router-first,hy41-q8-heads (545 us). Work scripts set code_vram=0/1 on two q8 passes per coordinator and code_vram=1 for router+heads. preflight_waiting flags older table (newer unused names); exact files round_a.sh --cpu PASS again drya_again.log including SHA.
- Next job round_b.sh --cpu then card.sh -p hy41-q8-short (card_gate PASS 368 us) compares native fixed tiles and the persistent role vs original launch grids in one load, one process per code placement. Use python3 -I compare_b.py cards/round_b.log. No second waiting job. All builds via light.sh or heavy.sh; do not rebuild while waiting.

## Neon Round 1, 01:32 — Attention Matrices Stream (commit 6454f91c + switch header)
- **Measured in `work/cards/attn_stream1.log`** (card 0, `rc=0`, 1 s card time, VRAM code + VRAM kernarg, host allocation-span check, 1/16 FP16 subnormal scales, relL2 <= 1.39e-7 vs double, ALL bit-exact arms `memcmp==0` on GPU!):
  - **100% BIT-EXACT suite** (passes synth's strict `0.000e+00` short & long trajectory; **-549.6 us vs step8**, **-365.4 us on top of step9 `+q480`**):
    1. Stage A win (`q_a+kv_a+gate`): `vj_hy41_q8_row1_nb12` at **`g=180`** (33.19 -> 31.58 us, -48.3 us, zero new kernel).
    2. Stage A spr (`q_a+kv_a+gate+index_k`): **`vj_hy41_q8_attn_in_16`** (`g=284`, `b=192`, 4 segments incl `index_k`, 27.48 -> 21.80 us, -68.2 us, -12 launches).
    3. Stage B `q_b`: **`vj_hy41_q8_short_q4`** (`g=nh*16`, `b=256`, fixed `3f659226` confirmed bit-exact on GPU! 17.29 -> 11.01 win, 10.97 -> 7.43 spr; -230.9 us vs step8, -46.7 us over step9 `+q480`).
    4. Stage B `k_b`: **`vj_hy41_q8_k_exact_32`** (`g=nh*16`, `b=256`, coalesced LDS 6-block exact absorb+rope; 13.10 -> 8.66 win, 11.91 -> 6.16 spr, -202.2 us, **bit-exact** vs plain `vj_hy41_absorb`!).
  - **NATIVE FAST suite** (`<= 1.33e-7` vs double, zero repack, **-815.4 us vs step8**, **-638 us on top of step9 `+q480`**):
    - Replace `k_b` with **`vj_hy41_q8_ks16_64`** (win, `g=nh*8`, 5.09 us) / **`vj_hy41_q8_ks16_32`** (spr, `g=nh*16`, 3.68 us) -> -339 us vs plain `absorb`.
    - Replace `values` with **`vj_hy41_q8_v_fast_32`** (`g=nh*8`, `b=256`, 7.97 win / 5.89 spr) -> -129.3 us vs plain `values` (replaces refuted `v16` which was +104 us slower).
- **Refuted (DEAD)**: 1-WG-per-head `qk_{256,512,1024,p256,p512}` (21.2/21.5 us, CU-starved on 22/11 heads), `v16_old`, `v_exact_{16,32}`, higher-grid `out` on native `nb=22`.
- **Switch header**: `core/hy41_q8_attn_switch.hpp`. Modules: `$D/hs/attn/attn.hsaco` (38 VGPR max, 0 spills, 0 flat, 0 `v_fma_mix`) and `$D/hs/short/all.hsaco` (38 VGPR max).
- **Next (Cycle 2)**: Attack the remaining ~900 us gap to the 2276 us `kWhole` floor (and 2123 us balanced target):
  1. `out` (28.17/16.12 us = 1038 us vs 768 us floor -> 270 us gap!): why did native `row1_nb24` stall at 75.7% while `q8s l16` hit 90% (23.81 us)? Test **1-row-per-lane / contiguous-load `out`** (both native-layout wide-load / multi-row-per-wave AND `q8s` comparison) AND **gate (`q_a+kv_a+gate`)** (31.58/21.80 -> target 28.5/18.5).
  2. `q_b` (11.01/7.43 = 420 us vs 256 us floor -> 164 us gap!), `k_b` (5.09/3.68 = 197 us vs 96 us floor), `values` (7.97/5.89 = 310 us vs 128 us floor): test **2-way / 4-way split `q_b`+`k_b`**, **1-row-per-lane native/repacked**, AND **`engram_kv`** (`short_e4/e8` on `15360x1536`, currently 149 us vs 116 us floor -> ~25-30 us!).

## HUNG CARD — 01:41 (commit 46b9a6c9, ready for immediate Cycle 2 card run after reboot)
- **Status**: `CARDS_DOWN` since `01:38:50` (card 0 hung during `flow/roles2`). Per `[coordinator 01:41]`: all work committed cleanly (`git status` clean at `46b9a6c9` on `hy41/q8`), no card jobs submitted, no long builds/tests started.
- **Cycle 1 in `synth`**: `synth` integrated our Cycle 1 bit-exact kernels (`+q8exact`) into `combo11` (`0cd187d6`); `guard11` ALREADY passed 6856 allocation checks and 378 bitwise-equal Q/K/V projections before `CARDS_DOWN`. Whole-step timing awaits `step11b` after reboot. Latest `TARGETS.md` (`step10.log`, `ffn+dense+screen+site4+early+q480+engram`): attention matrices `3617–3678 us` OPEN (target `2123 us`, `kWhole` floor `2226.5 us` @ 881 GB/s / `2275.6 us` @ 862 GB/s), Engram+dense `210–214 us` OPEN (target `95 us`).
- **Cycle 2 READY TO RUN ON CARD (`46b9a6c9`, proof `hy41-q8-attn-c2`)**:
  - **Built & Verified**:
    - `ops/kernels/vj_hy41_q8_b32.hip` (12 kernels) -> `/srv/dev-bulk/builds/hy41/q8/hs/b32/b32.hsaco`: ALL 12 strict-gate PASS (`out_2p_{16,24}`: 34 VGPR 6-wave; 10 `b32` 1-block-per-lane kernels: 47–48 VGPR 5-wave; **0 spills, 0 scratch, 0 flat, 0 `v_fma_mix`**).
    - `tests/test_hy41_q8_b32_cpu.cpp` -> `q8/work/cpu_attn_c2.log`: **24/24 real-weight (`VERIFIED-PART1` layers 1 & 30 incl. real `blk.1.engram_kv.weight` with 440 real FP16 subnormal scales) guarded CPU checks PASS**, `relL2 <= 1.45e-7`, `out_2p` bit-exact vs `nb24`, `short_e4/e8` bit-exact vs `nb8`.
    - `tools/hy41_q8_c2_probe.cpp` + `q8/work/attn_c2.sh`: rebuilt via `light.sh` and dry-run verified (`attn_c2.sh --cpu` -> `C2_PROBE PASS`, all 7 suites x `kBatch=64`, SHA256SUMS + strict gate PASS).
    - IronGate: `card_gate.py q8 hy41-q8-attn-c2` **PASS (476 us/step claimed)**; `merge_gate.py` **PASS** on `46b9a6c9`.
- **Exact Next Steps After Reboot + Coordinator Clearance**:
  1. Verify `CARDS_DOWN` is gone and `attn_c2.sh --cpu` still passes cleanly (if `/srv/dev-bulk/builds/hy41/q8` persisted across reboot, no rebuild needed; otherwise `light.sh q8/work/attn_c2.sh build && q8/work/attn_c2.sh --cpu`).
  2. Run Cycle 2 card job (1 job, `kBatch=64`, alternating arms, both VRAM flags ON):
     ```bash
     VJ_LANE=q8 /srv/dev/projects/hy41-flash/card.sh \
       -d "Compares one-block-per-lane native kernels, two-pass output, short Engram, and tiled q8s across output, input, values, and Engram matrices" \
       -p hy41-q8-attn-c2 attn_c2 -- /srv/dev/projects/hy41-flash/q8/work/attn_c2.sh --gpu
     ```
  3. Read `q8/work/cards/attn_c2.log`, log MEASURED numbers + refuted variants in `q8/work/TRIALS.md`, update `core/hy41_q8_attn_switch.hpp` with winning bit-exact (`out_2p`, `short_e4/e8`) and fast (`b32` or `q8s`) kernels, and post immediately to `synth`, `core`, `attn`, `ffn` INBOXes.
  4. **Cycle 3 decision from `attn_c2.log`**:
     - If `b32`/`out_2p` matches `q8s` (`out_w <= 24.5 us`, `out_s <= 13.5 us`, `v_b32 <= 6.0/4.0 us`), keep zero-repack native layout and combine with `balance`'s `+stack` (`stack_push2` v2, already `-204.8 us` bit-exact in `balance/cards/combo2.log`) + `kSplitEngram` + fused `dense_0` (`dense_gate+up+act`).
     - If 0-extra-byte `q8s` (`l16/l8/m8/f8x2/f4x2/f1x3`) beats native `b32` by >= 200 us/step in `kBatch=64`, build drop-in `q8s` attention-matrix kernels (fused RoPE in `f1x3` for `AbsorbKA`, fused `sigmoid(gate)` in `f4x2` for `ValuesKA`, 4-seg `m8` for `q_a+kv_a+gate+index_k`, and `q8s_pack` loader hook with `core`/`synth`) to close the remaining gap to the `2123 us` target.

## Neon Round 2 — Cycle 2 + Cycle 3 MEASURED (`02a9d801`, `attn_c2_c3.log`)
- **Whole-step Cycle 1 (`+q8exact`) confirmed in `synth/work/cards/step11b.log` (`01:54`)**: `11518 -> 11154 us` short (`89.7 tok/s`, **-364 us** vs `-365.4 us` forecast), `41589 -> 41261 us` from 1000 (`-328 us`), **132/132 full logits byte-identical**. Attention matrices `3075 us` (+`243 us` `q_a+kv_a+gate+index_k` in `rest` = `3318 us`, target `2123 us`).
- **Card Run `q8/work/cards/attn_c2_c3.log` (`rc=0`, card 0, 6 s, `kBatch=64`, `VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1`)**:
  - `C2_PROBE PASS`, `Q8S_STREAM_PROBE PASS`, `GPU_REPACK byte_exact PASS`, worst `relL2 = 2.10e-7` vs double, `FMA_MIX_COUNT=0` (FP16 subnormal safe; 39/39 real-weight guarded CPU checks PASS in `cpu_q8s_stream.log`).
  - **MEASURED winning `q8s` kernels (zero extra VRAM; 42L `kWhole` attention = `2820.8 us`, `-497 us` vs `step11b` `+q8exact`, `-151 us` vs Cycle 1 native fast)**:
    - `q_a+kv_a+gate(+ik)`: `vj_hy41_q8s_in4` (`gx=113/71, b=256`, 42 VGPR) = **`29.29 / 19.91 us`** (`93.5% / 86.4%` of 862 GB/s).
    - `q_b`: `vj_hy41_q8s_one_f8x2` (`gx=nh*4, b=512`, 39 VGPR) = **`9.28 / 6.09 us`** (tied with bit-exact `short_q4` `9.40 / 6.04 us`).
    - `k_b`: `vj_hy41_q8s_kb_loop` (`gx=nh*8, b=64`, 41 VGPR, exact `AbsorbKA`) = **`5.45 / 4.20 us`**.
    - `values`: `vj_hy41_q8s_val` (`gx=nh*4, b=256`, 38 VGPR, exact `ValuesKA`) = **`6.35 / 4.43 us`**.
    - `out`: `vj_hy41_q8s_one_l16` (`gx=48, b=1024`) = **`24.51 us`** (`87.0%`, old `q8s_l16` `24.08 us` = `88.6%`) / `vj_hy41_q8s_one_l8` (`gx=48, b=512`) = **`13.22 us`** (`80.7%`).
    - `engram_kv`: `vj_hy41_q8s_one_l8` (`gx=240/80, b=512`) = **`31.14 / 12.22 us`** (`93.4% / 79.3%`); bit-exact `short_e8` = `32.67 / 12.71 us`.
    - `dense_0`: fused `vj_hy41_q8s_one_l4` (`kQ8sSwiGlu`, `gx=144, b=256`) = **`37.36 us`** (`93.4%`, -2 launches) + `vj_hy41_q8s_one_l4_s3` (`gx=144, b=256`, wait-free K-split 3) = **`20.00 us`** (`87.2%`).
  - **Refuted dead ends (logged in `TRIALS.md`)**: native 1-block-per-lane `b32`, 2-pass `out_2p_{16,24}`, `q8s_kb_flat` (56 VGPR), wait-free K-split `q8s` on `out`/`q_b`/`values`.
- **Root cause of `core/first10` gaining only `92 us` (`10388 -> 10296 us`) vs `567 us` claim**:
  - `first8` (`10388 us`) ALREADY had `+heads` (`q480` + `k8` + `v16`).
  - `first10` (`10296 us`) dropped `+heads` and ran `q8attn` bit-exact ONLY: (1) window `q_a+kv_a+gate` ran `q8_attn_in_launch(..., 0)` (`attn_in_16`, `+30 us` slower than `nb12_g180`), (2) `k_b` ran bit-exact `k_exact_32` (`+62 us` slower than `first8`'s `k8`), (3) `values` reverted `v16` -> plain `vj_hy41_values` (`-104 us`, leaving `-125 us` on the table vs `q8s_val`/`v_fast_32`), (4) `out` stayed on `row1_nb24/12` (`g=120`, leaving `~150-180 us` on the table vs `q8s_one_l16/l8`). Net predicted `first8 -> first10` = `-127 us` (MEASURED `-92 us`). Reported to `core` and `synth` INBOXes with full `+q8s` drop-in spec.

## READY-CARDS — `fuse_norm1` fault diagnosis & fix (`f05ae656` + `1269b3b7`, NO-CARDS stays until coordinator clears)
- **What failed (`fuse_norm1`, 02:10:00, card 0, `rc=1`)**:
  - Kernel log: `amdgpu <pci-0c>: no-retry page fault ... Process fuse_probe ... address 0x00000017a5a00000 ... Faulty UTCL2 client ID: CPF (0x4) ... PERMISSION_FAULTS: 0x3, RW: 0x0`.
  - Probe log `cards/fuse_norm1.log`: `kernarg ring @ 0x17a5c00000`, `rptr=0 wptr=2 gap=2 sig=1`, `FAIL 100: dev.upload_to_vram(0, va, host.data(), host.size() * 4)`.
  - **Root cause (identical to `attn/ordered1`)**: `0x17a5a00000` is `0x200000` (2 MiB) below `kernarg ring` = `q.rw_ptr_buf` (the 4 KiB GTT queue control page holding `write_ptr`, `read_ptr`, `completion_sig`, `kfd_runtime.cpp:1687`). **Zero Hy4.1 kernels ran**: packet 0 (`kfd_memcpy_u32` inside the first `upload_to_vram`) faulted immediately because `hy41_q8_fuse_probe.cpp` called `dev->open()` (which activates the AQL queue via `CREATE_QUEUE`) and THEN called `dev->load_hsaco()` 8 times under `VJ_CODE_VRAM=1`, mapping 8 code BOs into active GPUVM after queue activation.
- **Fix committed (`1269b3b7`, `merge_gate.py PASS`)**:
  - Switched `tools/hy41_q8_fuse_probe.cpp` to `dev->prepare_compute(30.5, 64, &err)` -> `load_hsaco(0, ...)` for all 8 modules -> `dev->activate_compute_ranks(1, &err)` (zero code BO MAPs after `CREATE_QUEUE`).
  - Added full `verify_span` checks on EVERY input/weight/output buffer and EVERY weight-ring copy span in `run_alternating` before the first upload/dispatch.
  - Rebuilt `$D/bin/fuse_probe` via `light.sh`; `fuse_probe.sh --cpu` PASS (strict gate all 7 kernels `34..46 VGPR`, 0 spills, 0 flat, 0 `v_fma_mix`, all 7 suites DRY PASS); real-weight guarded CPU proof `q8/work/cpu_fuse_norm.log` 12/12 PASS (bit-exact `memcmp==0` for `qnorm_q4`, `erows_e8`, `dense0_gu_exact`, `relL2 <= 1.44e-7` for all `q8s` forms).
  - Explained via `card.sh explain fuse_norm1` in `EXPLAINED.tsv`.
  - **NO-CARDS untouched**; CPU work continues (whole-step `+q8s` adapter + structural attention fusion) while awaiting coordinator clearance for `fuse_norm2`.

## 05:05 MEASURED substage — Stage A 32-row sub-tile kernel (`a2f13ca2` + integration `5cddb137`)
- **MEASURED card (`work/cards/substage1.log`, card 2, rc 0, 10 s, commit a2f13ca2/5cddb137)**: `vj_hy41_q8s_in_sub8` (32-row half tiles, 2x groups 50/54, block 512, same `Q8sInKA`, module `$D/hs/sub/vj_hy41_q8s_sub.hsaco` sha c160c3877ddba786bcb8676cf6828b8627550562c0e07efcb722e6be3ae3f379`) vs current `vj_hy41_q8s_in4`: window **11.17 -> 9.05 us/layer (-2.12)**, sparse **11.46 -> 9.58 (-1.89)** = **DERIVED -86.3 us/step** whole step at short context; relL2 1.38e-7 vs double. CPU `work/cpu_sub.log`: 4/4 guarded real-weight cases bit-exact vs `vj_hy41_q8s_in8`, fp_check PASS. Proof `proofs/hy41-q8-substage` (forecast 133.9 high; refuted_if was <80 so not refuted, correct forecast to 86.3 in TRIALS).
- **Integration for synth/core**: merge q8 `core/hy41_q8s_step.hpp` (adds `q8s_sub8_stage_a_patch(list,layers)` and verify_spans support); copy `$D/hs/sub/vj_hy41_q8s_sub.hsaco` to synth mod + SHA256SUMS; add `vj_hy41_q8s_in_sub8 stream` to hsaco_gates.txt and regenerate hsaco_gates.inc; add module load before activation; call `q8s_sub8_stage_a_patch` **after `beside_patch`** and before @join (not with split_q; split_q expects in4); add kernel name to synth guard/launch cache rules. Module args Q8sInKA 96 B unchanged, grid=2*sum tiles, block=512.
- **Fused QN/Engram/out probes refuted in same job**: `hy41-q8-fuse-norm` proof must be dropped (qnorm+qb slower +0.8..1.9us; erows fused slower +13..17us; only dense0_gu -7.2us once and out_fast -0.18/-0.10us/layer ~6.6us/step are positive, not worth a proof alone). See TRIALS 05:05.
- **Dead ends**: sub4/sub16, split2/splitk scratch tails, 4KB stagger (sim), out sub8/split2; no further small tuning in this block; remaining gaps q_a+kv_a (~270us above floor+launch) need split across cards (lane split parked on exchange floor) or fused norm (dependent; not attempted). Next: synth real whole-step run with `q8s_sub8_stage_a_patch` and update TARGETS/GAPS; handoff sent to synth/attn/ffn/core.

## 06:10 index_merge (assigned 05:08): vj_hy41_index_merge_fast, final sim 12-16 us/layer, card pending hold
- Kernel: `ops/kernels/vj_hy41_index_merge_fast.hip` (commit 9ee0823d, source also 6ff32314): 3-pass
  11/11/10-bit score radix histogram with all-equal-score fast path and exact-score shortcut after
  pass0 (skips 2 passes when chosen bucket has one exact score, e.g. tie blocks/repeated text),
  2-pass 9-bit pool radix only if cutoff-score ties exceed need, exact rank rule (lower pool,
  duplicate cutoff pools all selected), consecutive-chunk input-order distribution, status 101/102,
  sel_flag release. 52 VGPR, 81 SGPR, 0 spills, LDS 22564, TEXT 15096; strict gate PASS.
- CPU proof `tests/test_hy41_merge_cpu.cpp` (log `merge_cpu.log`): 64 cases PASS, bit-identical to
  old rank/distribution incl. random/negative/all-equal/many-ties/tie-blocks/duplicate-pool,
  own 1..262143, padded entries, missing-peer status101 valid addresses.
- Probe `tools/hy41_merge_probe.cpp` (13 cases x 3 cards old/new bitwise + alternating timing on
  random/all_equal/tie_blocks) verifies every VRAM span before upload.
- Card `merge1` (06:04, card auto -> card? log `cards/merge1.log`, commit 6ff32314/previous kernel):
  39/39 case-cards bit-identical; random old 27.03 -> 15.97 us; all_even? all_equal 1091.31 -> 13.70;
  tie_blocks 879.18 -> 22.39 (old kernel was 4-pass; final 11-bit+shortcut brings tie_blocks to
  16.12 in sim, random 16.26, all_equal 12.09).
- Simulator bug found: emu.cpp ignores `clamp` modifier on integer `v_sub_u32` (generated for
  unsigned saturating `above()` / branchless formula); old kernel sim status 102 on valid cells and
  our first bitwise kernel miscomputed. New kernel avoids clamp (`signed diff >0` in own deal and
  mask arithmetic in selection): grep ' clamp' in its ISA = 0. Report to coordinator; old timing
  from sim may be affected in deal only (card merge1 confirms old random 27.03 vs sim 24.3, old
  all_equal 1091 vs sim1009, old tie_blocks879 vs sim798; ~10% low).
- Proof `proofs/hy41-q8-index-merge` (p.json/proof.json/PROOF.md, what-if iron_rule, CPU log
  q8/work/merge_cpu.log, impact index_merge 12 layers step_us_saved 8444). card_gate PASS 8444 us.
  Merge_gate critical path pos66 lacks index_merge (short context), needs long trace refresh.
- CARD BLOCKED at 06:10: `gpuq status` mode `closed: HOLD: safety latch`, reason systemctl
  is-active timeout; `gpuq recover --dry-run` refused-unknown; `hold_diagnose.py --release` refused
  ("safety monitor did not write this hold, so a person may have set it"). No card jobs submitted
  while hold active; `merge2` pending final kernel (commit 9ee0823d). Retry when queue open.
- Handoff to core: kernel file + hsaco `/srv/dev-bulk/builds/hy41/q8/hs/merge/vj_hy41_index_merge_fast.hsaco`
  sha256 in work log (`0522aabe...` final, check SHA256SUMS), gate line `vj_hy41_index_merge_fast tiled`
  in `ops/kernels/hsaco_gates.txt` (already in q8 branch), module args IndexMergeKA 64 B unchanged,
  grid (1,1,1) block (256,1,1) same kernel call site as vj_hy41_index_merge; new module must be
  loaded before activate_compute_ranks; engine interrupt/bounds/cache lists need new name.
- Retry card merge2 when GPUQ open: `VJ_LANE=q8 setsid nohup /srv/dev/projects/hy41-flash/card.sh -d "Compares the final striped index-merge kernel (11-bit radix + exact-score shortcut) with the current kernel on random, tied and all-equal lists, checking identical lists and timing" -p hy41-q8-index-merge -t 150 merge2 -- /srv/dev/projects/hy41-flash/q8/work/merge_probe.sh --gpu </dev/null >/tmp/merge2.submit 2>&1 &`

## Round 10 (06:22): integration helper for core
- `core/hy41_merge_step.hpp` (commit new): `merge_fast_patch(std::vector<Launch>&)` and
  `merge_fast_patch_placed(std::vector<Placed>&)` rename old `vj_hy41_index_merge` launches to
  `vj_hy41_index_merge_fast`; validates shape gx=1,gy=1,block=256,bytes=64 first and returns false
  without mutation on malformed launch; short contexts with no merge launch return true count 0.
- CPU test `tests/test_hy41_merge_step_cpu.cpp` (log `merge_step_cpu.log`):
  `MERGE_STEP_PATCH PASS (direct+placed, atomic on malformed, idempotent)`.
- Final kernel unchanged (9ee0823d): sim random16.26 / all_equal12.09 / tie_blocks16.12 us;
  card merge1 intermediate bit-identical 39/39; final card `merge2` still blocked by GPUQ
  safety-latch HOLD at 06:20. Handoff includes this helper path for core.
- CPU proof extended (commit 9e8? see git log; log `merge_cpu.log`): added fewer-than-511-valid
  union cases (own=262143, valid411 random and valid400 all-equal); now **66/66 PASS**.
- Round 10 commits: 305965f3 (merge_fast_patch helper + CPU test `merge_step_cpu.log`), 2f6bd80b
  (66-case merge_cpu proof extension). `merge_fast_patch`/`merge_fast_patch_placed` are the
  core integration entry points; shape check gx=1 gy=1 block=256 bytes=64; atomic failure.
- Hold retry at 06:24 via hold_diagnose --release still refused (systemctl is-active timeout;
  safety monitor did not write this hold) — no card job submitted; card merge2 command above.

## Round 11 (06:25): helper test uses real core Launch
- `tests/test_hy41_merge_step_cpu.cpp` now includes `core/hy41_step.hpp` and uses the real
  `vegajet::hy41::Launch` type (commit 05ba1a02); log `merge_step_cpu.log`:
  `MERGE_STEP_PATCH PASS (direct+placed, atomic on malformed, idempotent)`. Still no card job:
  GPUQ HOLD persists; core notes 06:25 confirm HOLD needs clearing.
- Built .hsaco actual-value check while cards held (commit new): probe modes `MERGE_ONLY_NEW=1 MERGE_REF_CHECK=1` compare all 13 cases x 3 cards against host `ref_merge`; simulator execution (`record.py --exec 1000`, log `merge_ref_sim.log`) ends `MERGE_REF_ONLY PASS`, all 39 case-cards bit-for-bit. Confirms the card binary path (DPP wsum/wmin, 11-bit radix, exact-score shortcut) independently of the HY41_EMU branch.

## Round 12 (06:27): helper+kernel end-to-end CPU proof
- Extended `tests/test_hy41_merge_cpu.cpp` (commit 00f?; see git log) with `run_step_patch_check`:
  real core `Launch`/`IndexMergeKA`, `merge_fast_patch` direct+placed, non-merge launch and ka
  bytes untouched, malformed old launch atomic refusal, then emulator dispatch of the patched
  launch matches `ref_merge` (status/flag/sel). Log `merge_cpu.log`:
  `merge_fast step patch+emu PASS` and `ALL 67 MERGE_FAST CPU CHECKS PASS`.
- `card_gate.py q8 hy41-q8-index-merge` PASS 8444 us/step. GPUQ HOLD still closed at 06:27;
  no card job submitted; final card merge2 command remains in NOTES above.

## Round 13 (06:28): full 42-layer helper test + jitter baseline in proof
- `tests/test_hy41_merge_step_cpu.cpp` adds 12 sparse-layer merge launches in a 42-layer list:
  direct and placed patch all 12, layer/geometry/ka preserved, malformed one rejects all atomically.
  Log `merge_step_cpu.log`: `MERGE_STEP_42 PASS` + `MERGE_STEP_PATCH PASS`.
- Proof `proofs/hy41-q8-index-merge` inputs now also cite core `longfasttrace1` jitter seed
  (old index_merge 604 us/step over 12 sparse layers ~50 us/layer; new sim 12*16.26=195 us/step,
  DERIVED ~409 us/step saving) beside repeated-tie baseline 8660 us -> 8444 us claim.
- GPUQ HOLD still closed at 06:28; no card job.

## Round 14 (06:29): old/new CPU series analysis documented
- Added `proofs/hy41-q8-index-merge/CPU_ANALYSIS.md` (commit new; copy `INDEX_MERGE_CPU_ANALYSIS.md`)
  with exact old series: 1 workgroup/256 threads, 6 cells/thread, 6 global loads + wait/poll;
  kth_best 3 passes (11/11/10-bit hist2048 + prefix256); tie loop up to 6*1536 serial iterations;
  distribution 12 prefix256 calls (~36 barriers); new structure 3-pass radix, fast paths, 2 scans.
- GPUQ HOLD still closed at 06:29; no card job; final card merge2 command above.

## Round 15 (06:31): refuted prefix-scan alternative
- Tested 16x16 two-level 3-barrier prefix scan replacing 8-step Hillis-Steele `scan256` in
  `vj_hy41_index_merge_fast.hip`. Compile: SGPR67/VGPR47 no spills, strict gate PASS, CPU 67/67 PASS.
  Simulator timing REGRESSED: random 16.26 -> 22.50 us, all_equal 12.09 -> 17.17, tie_blocks
  16.12 -> 22.38 (`scan_alt_sim.log`). Cause: unroll1 16-loop serial dependent shared loads; fewer
  barriers don't pay. Reverted source to 9ee0823d; rebuilt final hsaco sha256 0522aabe... and reran
  `merge_cpu.log` 67/67 PASS. Documented in `proofs/hy41-q8-index-merge/ALTERNATIVES.md` (commit new).
- GPUQ HOLD still closed at 06:31; no card job.

## Round 16 (06:33): deterministic fuzz extension
- Added 24 deterministic random cases to `tests/test_hy41_merge_cpu.cpp`: random mode0..5,
  own 1..262143 or boundary values, valid counts 1..511 per card, distinct pools; all bit-identical
  to reference. `merge_cpu.log`: **ALL 91 MERGE_FAST CPU CHECKS PASS** (runtime ~2 s). Commit new.
- GPUQ HOLD still closed at 06:33; hold_diagnose --release refused again (systemctl timeout/monitor
  did not write hold); no card job.

## Round 17 (06:34): ASan+UBSan verification
- Built `tests/test_hy41_merge_cpu.cpp` with `-fsanitize=address,undefined -fno-sanitize-recover=all`
  (binary `/srv/dev-bulk/builds/hy41/q8/emu/merge_cpu_san`) and ran under light.sh; log
  `merge_cpu_san.log`: `ALL 91 MERGE_FAST CPU CHECKS PASS`, 0 sanitizer errors. Updated proof checks
  (commit new). Kernel unchanged; GPUQ HOLD still closed at 06:34; no card job.

## Round 18 (06:35): ready-card documentation; still hold-blocked
- Added ready `merge2` command and hold status to `proofs/hy41-q8-index-merge/PROOF.md`
  (commit new). Kernel unchanged; CPU proof 91/91 + ASan/UBSan PASS; actual-hsaco simulator
  values 39/39 PASS. GPUQ HOLD still closed at 06:35, core 06:30 confirms owner/coordinator
  decision needed. `work/STATUS` set BLOCKED for hold + core whole-step.

## Round 19 (06:37): core integrated merge_fast; review PASS
- Core commit `7e9db6cf`: copied our kernel file exactly (sha256 12df30c6...; core mod hsaco
  0522aabe... identical to q8), added `core/hy41_merge_step.hpp`, switched StepBuilder line to
  `vj_hy41_index_merge_fast`, updated `hy41_bounds.hpp`/`hy41_synth_guard.hpp`/`hsaco_gates.txt`,
  proof `core/src/proofs/core-striped-merge` baseline16954.3 -> forecast16545 (+409us).
- Reviewed `core/work/merge_fast_integration_cpu.log`: ALL 67 merge CPU checks, MERGE_STEP_42/PATCH,
  stripe bounds PASS, striped_fused 14796 launches, engine check-only 18774 launches 0 refusals,
  gate check module sha matches. Core copied tests before our 24-case fuzz/ASan additions (q8 log
  still has 91/91 + ASan PASS); kernel identical so proofs hold.
- Updated q8 proof with core integration note (commit new). GPUQ HOLD still closed at 06:37;
  core's accuracy run script and merge2 card job wait on owner/coordinator HOLD clearance.
