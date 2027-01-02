# dsdense understanding (2026-12-24, round 1)

## 1. Where our part sits in the DSpark draft
- Scope: `wq_b` (32768x1280 W4A4), `wo_a` (8 groups x 1024x4096, W4 weight / Q8 input, stored FP8 in pack and converted to VJ_Q4_DOT8 at load), `wo_b` (5120x8192 W4A4). Glue/assembly=dspark, head=dshead, experts=dsmoe.
- `work/ref/draft.cpp:101` binds our three kernels from `vj_dspark_ultra_v2.hsaco`: `vj_dspark_woa_prep_v2`, `vj_dspark_woa_w4_v2`, `vj_dspark_tile_w4a4_v2`.
- Per layer, 5 rows: `draft.cpp:134` `k_norm` produces 4-bit `q4` for qh -> `fprep` (grid M*16 x 8) packs `o` (FP32, after attention/rope) into int8+Meta `pk` -> `fwoa` (grid 256 x 8) computes 8192 outputs; `draft.cpp:132` `ftile` computes wq_b (grid 4096) into qh then rope/attention; `draft.cpp:136` `k_quant` makes 4-bit oa -> `ftile` computes wo_b (grid 640) into y. 3 layers -> 3 prep + 3 woa + 6 tile launches per draft.
- ABIs: `VjDsparkWoa` 104 B (`vj_dspark_woa.hpp:5-8`; x[5], y[5], weights, rows, dg, queries, reserved); `DenseArgs` 176 B (`vj_dspark_straight_abi.hpp:14-18`; w, ws, row[5]{x,xs,y}, rows, cols, m, format). Kernarg maps: prep/w4_v2=104, tile=176 (`ops/kernels/vj_dspark_ultra_v2.kernargs:1-3`). Grid y carries the 8 groups for wo_a (group block diagonal over `o`).

## 2. MEASURED block times and lower bounds (MI50 single card, M=5)
MEASURED `work/ref/profile.txt:1-5,18` (real one-expert-shard draft body on one card; per draft=3 layers):
- `ftile` wq_b+wo_b: 418.4 us/draft (6 launches, 69.7 us avg/launch) -> wq_b ~70, wo_b ~70 per layer in this average.
- `fwoa`: 281.1 us/draft (3 launches, 93.7 us each) -> 93.7 us/layer.
- `fprep`: 34.2 us/draft (3 launches, 11.4 us each) -> 11.4 us/layer.
- Our dense total: 418.4+281.1+34.2 = 733.7 us/draft = 244.6 us/layer; draft body median 2.367 ms (min 1.859) (`profile.txt:18`), so dense is ~31% of one-card draft time (profile sum 2752.0 us). Per-layer draft ~789 us. INBOX.md:6 confirms profile is the newest one-card share; one-shard body 2.367 ms.
- Isolated whole-matrix `iq1s/STATUS.md:19` (`iq1s/work/dhot.log`, synthetic, M=5): wq_b 92.6 us, wo_a 92.3 us (and dhot "woa_w4" improved arm includes prep+w4 = 92.29 total), wo_b 52.4 us. Profile per-launch numbers include launch/sync/event overhead; use dhot as isolated compute baseline and profile for draft contribution. Difference profile 105.1 (fprep+fwoa) vs dhot 92.3 for prep+woa is ~13 us event/sync overhead; ask for separate timers for wq_b vs wo_b.

Bytes / HBM floor per layer (weights: codes e/2 + fp16 scale e/16 = 9/16 B per 4-bit weight; 840 GB/s):
- wq_b: 32768*1280=41,943,040 elems -> 23,592,960 B (23.59 MB) -> floor 28.1 us. Input 4-bit q4: 5*40 blocks*(16+8 B)=4.8 KB; output qh 5*32768*4=655 KB.
- wo_b: 5120*8192=41,943,040 elems -> 23,592,960 B -> floor 28.1 us. Input 4-bit 5*256*(16+8)=30.7 KB; output y 5*5120*4=102.4 KB.
- wo_a: 8192*4096=33,554,432 elems -> 18,874,368 B (18.87 MB) -> floor 22.5 us. Prep reads 5*32768*4=655 KB FP32 `o`, writes 5*8192*40 B=204.8 KB packed int8+Meta (40 B per 32 inputs, `ultra_v2.hip:55-72`); output 5*8192*4=163.8 KB. Prep traffic ~1.02 MB -> ~1.2 us floor.
- Activation traffic in current tile/wo_a: tile stages activation once per 8 rows/WG in 9,600 B LDS (`ultra_v2.hip:114,122-142`): wq_b 4096 WG*5*40*24 B=19.66 MB/layer; wo_b 640*5*256*24 B=19.66 MB/layer -> ~12 us at 1.6 TB/s L2. wo_a_v2 does NOT stage: each of 8192 rows rereads packed activation per block/token (`ultra_v2.hip:87-102`): 8192*128*5*40 B=209.7 MB/layer; at measured L2 ~1.6 TB/s (`experts/work/M6-DIAGNOSIS.md` L2=1.60 TB/s) =131 us, vs measured 93.7 us (so some L1 reuse / >1.6 TB/s effective). This is the dominant wo_a gap.

Instruction floor (ISA, static/disasm of old `vj_dspark_ultra_v2.hsaco`, sha 4784bce9...):
- Dynamic wave-dot instructions at M=5: wq_b tile = 4096 WG *4 waves *40 dot8/wave = 655,360; wo_b = 640*4*160 = 409,600; wo_a = 8192 rows * (2 blocks *5 tokens *8 dot4) = 655,360 wave-dot4.
- wq_b inefficiency: K=1280=40 blocks with the fixed 32-lane reduction (`sum32` xor16..1, `ultra_v2.hip:74-78,154-169`) means 8 of 32 lanes own a 2nd block; the h=1 iteration issues 20 dot8 with only 8/32 lanes active per half-wave. Useful capacity 40 blocks vs 64 lane-block slots = 62.5%; issued dot8 per useful weight is 1.6x wo_b, matching measured wq_b/wo_b 92.6/52.4=1.77.
- Full-rate issue ceiling: 60 CU * 1.725 GHz =103.5e9 wave64-instr/s (hw spec `3x_mi50_gfx906.json`, 4 SIMD*16 lanes/CU). Dot issue floor at 1/CU-cycle: wo_b 3.96 us, wq_b 6.33 us, wo_a 6.33 us. Hardware spec dp4a_int8=53.6 TOPS implies v_dot4_i32_i8 full rate (4 int8 MACs/lane/cycle). v_dot8_i32_i4 effective rate is not in the spec; if 1/8 rate the dot floor is 31.7 us wo_b / 50.7 us wq_b / 50.7 us wo_a, much closer to measured. X-Ray/probe must confirm dot8/dot4 issue rate and stalls before relying on it.
- Note static strict-gate audit of old object: woa_w4_v2 36 VGPR/0 LDS/2552 B text; tile 36 VGPR/9600 B LDS/4600 B text; prep 11 VGPR/320 B LDS/984 B; all PASS <=40, zero spills/flat. Audit flags tile low_x4_per_wait=0.82 (28 VLD, 14 x4, 17 VMWAIT) and woa=1.57; tile has 126 s_waitcnt static.

## 3. Dead ends and traps that touch us
- `w4_sched_fence()` (`vj_mla_olora_sliding_delta.hip:801-805`) is `__builtin_amdgcn_sched_barrier(0)` + `asm volatile("" ::: "memory")`, called inside inner token loops at `ultra_v2.hip:101,134,139,152,167`. gfx906 skill law: never place asm volatile memory in inner dot loops; it blocks scheduling and contributes to low x4/wait. Must test removing/hoisting (arithmetic/order unchanged; verify bitwise + gates).
- Memory-channel stride trap from prompt: keys 2048 B apart hit one channel (534->178 us when staggered). Our weight row strides hit powers of two: wo_a codes row stride =128 blocks*16 B=2048 B; wo_b=256*16=4096 B; wq_b=40*16=640 B. Accessing rows concurrently in waves/WGs can alias; any staggering/layout change must keep each row's block accumulation order/lane reduction bit-identical.
- Gfx906 laws: Wave64, no MFMA/BF16 ALU; hard <=48 VGPR, target <=40 (6 waves/SIMD); never <=24 VGPR/40 waves/CU (HBM collapses to 192 GB/s); LDS per WG <=16 KiB for 4 WGs/CU and keep lean M<=4 <=12 KiB; text <24,576 B (L1I 16 KiB); zero spills/flat loads/lds_dword/v_mul_lo_u32/s_bfe_i64; tracked `__builtin_amdgcn_raw_buffer_load_*` only, no manual vmcnt waits. Old kernels already use raw_buffer_load and have no flat ops. Avoid direct `bit_cast` of a vector element (ROCm 6.4.1 bug from UPDATE 28g; not currently in our kernels).
- Old `vj_dspark_woa_w4` (non-v2) is 565 us because it re-quantizes FP32 inside every WG; prep once is essential (`dhot.log`). Don't regress to per-row/per-WG raw quantization unless it is shared and measured.
- Precision: current path is 4-bit activations for wq_b/wo_b and 8-bit (after FP8) for wo_a; k3 scores roundings and hits are comparable to CPU (`iq1s/STATUS.md:25-27`). No lower precision without hit scoring; no silent quality downgrade. `ref/draft.cpp` FORCE=1 checks feed exact reference inputs; free hit check via `ref/hits.py` on captured rows is required for the final "same tokens within CPU spread".
- v4/v6 newer kernels exist (`vj_dspark_v4_woa.hip`, `vj_dspark_v6_woa/ob.hip`, `vj_dspark_v4_qkv.hip`, etc.) with different ABIs/fusions (group/row/head handling, OB+HC post). They are alternative structures to inspect, not yet measured at M=5 for our matrices; do not assume a v4/v6 variant is faster.

## 4. Exact working commands (run from own work dir; -j2, nice 19)
Environment (SPLIT/ROCm 6.4.1 as used by current objects; /opt/rocm is 6.4.1):
```
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
```
Kernel object build (matches experts/work/build.sh:12-13; prompt says `--offload-arch=gfx906 -O3 -std=c++17`):
```
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o build/<t>.bundle ../src/ops/kernels/<file>.hip
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=build/<t>.bundle --output=<out>/<t>.hsaco --unbundle
```
Build own gate binaries once (strict gate must use own checkout's manifest, not another lane's bin):
```
cmake -S ../src -B build -DVEGAJET_CPU_ONLY=ON
cmake --build build -j2 --target vj_hsaco_gate vj_isa_scan
cp build/vj_hsaco_gate build/vj_isa_scan bin/
```
Strict gate (without --audit; audit is advisory):
```
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src ../src/ops/kernels/<file>.hip --kernarg-map <name>.kernargs <out>/<t>.hsaco
```
(For existing symbols, `prove_objects.py` invokes the compiler gate with `ram_proposal`, baseline hash and exact grid; e.g. `nice -n19 python3 -B ../../gate/prove_objects.py NEW_DIR OLD_DIR ../src/proofs/<slug>/p.json "vj_dspark_tile_w4a4_v2=4096"`; grids are main-launch workgroups: wq_b 4096, wo_b 640, wo_a 256*8=2048, prep 80*8=640. New symbols with no baseline use standalone `iron_rule_compiler_gate.py --hw .../specs/hw/3x_mi50_gfx906.json --hsaco ... --proposal ../proofs/<slug>/compiler.json --actual-block 256` with `ram_proposal`, `hw_sha256`, `hsaco_sha256`, `grid`, `dispatches`, `min_waves_per_simd`.)
Iron Rule proof before code:
```
../../gate/math_engine/iron-rule ram-prove --model ds41_iq1m_tp3 --proposal ../src/proofs/<slug>/p.json
../../gate/math_engine/iron-rule ram --model ds41_iq1m_tp3
```
proof.json needs claim/baseline_us/forecast_us/inputs[{value,label,source}]/iron_rule[[...]]/refuted_if; p.json needs {id,before,after,evidence,refuted_if}. `iron-rule prove --model ds41_iq1m_tp3` returns NO_MEASURED_BASELINE (no measured_v1 baseline for RAM model); use `ram-prove`. Commit trailer: `Proof: <slug>`.
Merge gate (run in work dir; checks hot commits only):
```
TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 nice -n19 python3 -B ../../gate/merge_gate.py ../src iq1m/main HEAD
```
CPU parity tests exist: `tests/test_ds41_dspark_ultra_v2_cpu.cpp` exercises woa_w4/prep/w4_v2/tile and Markov through `tests/ds41_olora_emu_shim.h`; compile with g++ `-DVJ_CPU_EMU` as its includes require (host emu, no card). For card runs only write `work/CARD.md` (iq1s session answers in work/INBOX.md), never run cards.
Pre-existing baseline objects for prove_objects: `work/hs_old -> ../../iq1s/work/dbench/hs` (ultra_v2 sha 4784bce9b9d15747d5605d8e413b3d1431fd3dae28aa8e4c05034f37791f89fe; includes straight/head/woa; ultra_v2 contains tile, woa_v2, prep).

## 5. Own plan (best ideas first, forecast + refutation)
1) **wo_a: stage the packed activation in LDS and reuse across many rows** (biggest gap: 209.7 MB/layer L2 activation re-read vs 18.9 MB weights). Keep `VjDsparkWoa` drop-in and exact per-lane block order (b=lane, lane+64; line 87-103) and `sum32` tree so results are bit-identical. Stage per K=4096 chunk/group: packed activation is 128 blocks*(16+16? codes 2*uint4=32 B + Meta 8 B)=40 B/block -> 5,120 B/token, 25.6 KB for 5 tokens per group; alternatively K=2048 chunk 12.8 KB with sequential accumulation order preserved (accumulate blocks 0..63 then 64..127 per lane exactly as current) and loop rows inside WG so each WG handles e.g. 32-64 rows and grid stays >=240 waves. Barrier/LDS occupancy: 12.8 KB allows ~5 WG/CU; keep VGPR <=40 and LDS layout bank-conflict-free. Forecast wo_a 93.7->~35-50 us/layer (saving 45-60 us/layer, ~135-180 us/draft) plus prep remains 11.4; prep+woa 105->~47-62. Refuted if: <15 us/layer gain; activation L2 traffic not reduced/occupancy collapses; any output bit differs vs old object; strict/compiler gate fails (VGPR/LDS/text).
2) **wq_b partial second block: use all 32 lanes for the 8-block tail** (h=1). Map the 8 tail blocks x4 uint32 words =32 lanes, one dot8 per lane per token; reduce 4 int partials to the owner lane by shuffles (integer sum is exact, no overflow), then owner lanes 0..7 do the exact original `fmaf(float(d-sum), sc*xs, acc)` in original order (h0 then h1). This cuts wq_b wave-dot8 from 655,360 to ~409,600 (37.5% fewer; same issue count as wo_b). Must preserve per-row 32-lane sum32 tree and block order. Forecast wq_b 92.6->~58-68 us/layer (profile wq_b 70->~45-55), saving ~25-35 us/layer (75-105 us/draft). Refuted if: shuffle/reduction overhead cancels; dot8 not issue-limited; result differs bitwise; shuffles push VGPR>40/text; probe shows waits dominate.
3) **Persistent rows per WG + remove inner-loop memory-clobber fences** for tile (wq_b/wo_b): current 8 rows/WG stages activation for only 8 rows (4096 WGs for wq_b; each stages 4.8 KB, 4096 barriers). Make each WG loop multiple 8-row tiles over the same staged LDS tile (grid to ~480-960 WGs, still >=240 waves) and test dropping `w4_sched_fence()`/using sched_barrier only where needed; preserve M=5 token loop order and sum32. Forecast wq_b+wo_b another -10 to -25 us/layer; fence effect unknown (audit x4/wait 0.82/1.57) forecast -5 to -15 us/layer; refuted if occupancy/waves hurt or HBM not overlapped or bitwise changes.
4) **Fusion with quantization/rotation** (task c, coordinate dspark): fuse `k_norm` 4-bit quant into wq_b input stage or `k_quant` into wo_b, and fuse `prep` (8-bit quantization of `o`) into wo_a or into rope/attention epilogue, eliminating 11.4 us prep launch + 205 KB pack write/read; also fuse rope tail into q/wo_b epilogue if dspark agrees. Keep exact w4_stage rounding and accumulation order. Forecast prep fusion -8 to -11 us/layer (24-34 us/draft), other fusions need dspark ownership; refuted if re-quant per WG costs >launch, rounding/hits differ, or extra barriers/VGPR lose >gain.
5) **3-card split** (task b): row/column splitting wq_b needs 655 KB output allgather; rank1/x8 at 6.85 GB/s = >=64 us egress alone vs <=62 us compute saved -> not worth for wq_b. Per-matrix wo_b output 102 KB partial allreduce: rank1 egress 2*102.4/6.85=30 us + ~12 us sync vs compute saving ~35 us -> marginal. The favorable split is group-aligned 3/3/2 over the 8 groups: split wq_b heads (8 heads/group), attention and wo_a groups per card (no allgather of 655 KB o), then wo_b columns split by groups -> only 5*5120*4=102.4 KB partial output allreduce per layer (rank1 egress ~30 us + 12 us sync ~42 us; compute drops from ~244 to max 3/8=~92 us/layer -> net ~110 us/layer, ~330 us/draft; also saves ~85 MB/card draft weights). Requires dspark/engine weight-layout and head slicing; refuted if BAR0 sync/egress exceeds measured model, small-grid efficiency falls (wo_b 240 WGs <360 occupancy), or weight repack/engine complexity not justified.
6) **Memory-channel aliasing**: after X-Ray, check whether wo_a 2048 B / wo_b 4096 B row strides alias channels; if confirmed, stagger load issue or pad/swizzle image layout (must preserve per-lane arithmetic; requires loader/engine agreement). Refuted if X-Ray shows no channel imbalance or padding breaks ABI/bitwise.
Priority: 1 then 2 then 3 (independent bitwise-preserving, largest dense savings); 4 with dspark; then price/decide 5; channel layout only if X-Ray demands.

## 6. Unclear / looks wrong (flag for coordinator)
- **Iron Rule cannot express draft**: ram spec `specs/ram/ds41_iq1m_tp3.json` models target model 40 layers (defaults layer_overhead_us=549.2, rows=1); no draft knobs; its `not_modelled` does not list the DSpark draft. `merge_gate.py` requires every hot commit proof to contain prove/ram-prove on ds41_iq1m_tp3, but p.json only accepts ram knobs. Encoding a draft saving by subtracting it from target `layer_overhead_us` would be bending the tool (rule says say so in PROOF.md and never bend it); `prove` on ds41_iq1m_tp3 returns NO_MEASURED_BASELINE. Need coordinator ruling on how draft-kernel proofs should satisfy merge_gate without misusing RAM knobs.
- **Profile/dhot discrepancy**: `profile.txt` fprep 11.4+fwoa 93.7=105.1 us/layer vs `dhot.log` ULTRA_V2 arm 92.29 us total for prep+woa (and profile ftile average 69.7 vs isolated wq_b 92.6/wo_b 52.4). Need separate wq_b/wo_b timing in profile and a clean repeated kernel-only baseline (same card, same weights/synthetic) to judge <5 us changes; event/sync overhead is ~10-13 us and can hide gains.
- **INBOX.md:4 head task** ("Task b), head: use a UNION shortlist...") appears addressed to dshead/dspark, not dsdense (our scope is wq_b/wo_a/wo_b); confirm no head work expected here.
- `profile.txt` was updated at 14:45 to the real one-card draft (2.367 ms) while prompt still cites "wq_b 70, wo_a 93, wo_b 70 us"; values are consistent as profile ftile average, but individual timers are needed.
- Current engine already carries v4/v6/v3 DSpark kernels and `vj_dspark_v4_qkv`/`v6_woa/ob` beyond `ultra_v2`; unclear which path dspark lane will wire for the first TP3 draft. Our drop-in work targets `ultra_v2` ABIs per prompt, but if v4/v6 is adopted the same structural fixes must be ported to their ABIs (ob+HC fusion, qkv tile) — coordinate in INBOX before duplicating.

## Round 4 update: floor, padding, split, fusion (measured/derived)
- All dense kernels already share ONE weight read across the 5 rows/tokens
  (tile loads weight b128 once per row block then loops t=0..4; wo_a loads
  once per row/block then loops 5 tokens). Floor arithmetic (UPDATE 50
  measured instruction costs):
  * Byte floor: wq_b/wo_b = 23.59 MB /840 GB/s = 28.1 us/layer; wo_a =
    18.87 MB /840 = 22.5 us; prep reads 655KB+writes205KB ~1.2 us traffic.
  * wq_b unpadded: 16,384 waves; 655,360 dot8 wave-instr ~6.8 us; activation
    LDS ds_read_b128 (~8.1 cycles) + scale b32 ~13-16 us; staging 19.66 MB
    L2 ~12 us; WG/launch 4096 WGs overhead; measured 79.5 us.
  * wo_b unpadded: 409,600 dot8 ~4.3 us; LDS reads ~9-11 us; staging ~12 us;
    row stride 4096B channel trap added ~14 us; measured60 us vs padded
    stride264 46.56 us.
  * wo_a staged: 16,384 waves? weights row stride2048B trap ~3-4 us; padded
    stride130/136 gives67.4/67.0 vs70.4; rest LDS reads/dot/staging.
- Padded-strides implementation: vj_dspark_tile_w4a4_v2 uses DenseArgs.format
  as optional stride (0 old); wo_b stride264 blocks saves 13.76 us/layer
  (extra737KB/layer, 2.21MB/draft/card, bit-exact); wq_b padding refuted.
  vj_dspark_woa_w4_v2 uses VjDsparkWoa.reserved optional stride; stride130
  saves3.20 us/layer (+295KB/layer, 0.89MB/draft/card); stride136 saves3.68
  (+1.18MB/layer). Both default paths unchanged/exact; dspark loader repack
  needed (sent dspark/work/INBOX.md). Object b3ca9339... commit4f5eca60.
- 3-card split price (written to dspark/work/INBOX.md, endorsed by dspark):
  groups 8 (64 heads=8g x 8) split 3/3/2 aligns wq_b rows, attention heads,
  wo_a groups, wo_b cols with no exchange until wo_b output: one fixed-rank
  BAR0 sum of 5*5120*4=102.4KB/layer (x8 rank egress 204.8KB ->15us parallel
  links or29.9us shared6.85GB/s +12.8us sync =28-43us/layer). Saves dense
  ~84us/layer and attention ~67us/layer at 3/8 scaling (~151us minus
 28-43 = 108-123us/layer, 325-370us/draft DERIVED); VRAM saves ~132MB/card
  across 3 draft layers. Replicate wq_a (split saves5us but 15us sync) and
  wkv (split saves8.3us vs13.4us sync) + ring; leave wq_b/oa/ob split.
- Fusion (c): prep Q8 (11.4us/layer, 34.2us/draft, 640 WGs tiny) can be
  absorbed into dspark attn_rp epilogue: head owns 512 outputs=16 blocks32;
  exact w4_stage bf16-rounded amax/127/rint/clamp/sum*8 and packed layout
  group*128+head_in_group*16+blk; forecast -8..-10us/layer after ~0.3us
  epilogue. Rotation q/kv/o rope already fused by dspark attn_rp (73us/layer
  vs 177+41 old). k_quant after wo_a (6.3us/layer) needs 32-row wo_a block;
  k_norm 4 launches/layer (16.9us avg old) next larger glue target but dspark
  owns. Written dspark/work/INBOX.md.

## Round 9 update: six-domain S routing + draft-reserved placement
- Captured routes of IQ1_S itself natively across code (662 tokens), maths (661),
  prose (668), thinking (667), German (800), tool calls (800) = 4,258 tokens
  (work/qual6; run1 heat-stopped at82C during German, run2 cooled with 6s rests
  completed peak75; evicted_ms0).
- Rebuilt placement greedy from all six domains with full draft memory
  reserved: 3 x 2.4 GB =7.2GB total (COMMON UPDATE42 basis), capacity
  80,368,773,120 B at 31.5GiB budget (S315 hot total 87,568,773,120 minus
  reserve): `work/qual6/place/S315_draft.place`, 12,706 experts.
- In-sample hit comparison: S302.place outside cards 2.09% / hit97.91% /
  32.25 MB/token vs new S315_draft outside0.30% / hit99.70% / 4.64 MB/token
  (per-domain gains largest maths/thinking/tool calls/ code). S302_draft at
  30.2GiB+reserve 0.60% /9.28MB; S315 no reserve1.48%/23.34. Held-out odd
  2.10->0.29%, even-fit->odd0.49%; first-half split and leave-one-domain-out
  reported in qual6 (unseen-domain tradeoff: code/German worse, maths/thinking
  better), so claim is for the six specified domains, not unseen text.
- Existing ram_t1_decode tool only supports 30.2GiB limit (dry validation of
  S302_draft rc0); S315 placement format/capacity computed equivalently; the
  coordinator tests the31.5GiB step. 2.4GiB/card sensitivity file also supplied.

## Round 27-29 update: p64 shipped and draft-room whole-step job
- wo_b best now p64 block512 with padded stride264: 43.84 us/layer
  (floor 28.1; remaining gap ~15.7 us = activation staging L2 + LDS reads +
  barrier/launch; unpadded stride264 was 77.9 so channel trap dominates).
- wq_b best s64 block512 51.20 (floor 28.1); wo_a best v768 block12rows
  61.92 (floor 22.5); prep 11.5. Dense total per layer ~168.5 us vs ~73 us
  byte floor. Next diagnostics per coordinator: noact arm first to split
  cooperative activation staging from decode/LDS; p96 exists in
  work/trials/variant3 (34 VGPR) untested on card.
- Draft-memory fit question: S315_draft240GiB.place (12615 experts, 0.33%
  outside on six-domain fit; 5.43% code leave-one-domain-out) under
  VJ_IQ_CARD_LIMIT_GIB=31.5; user's JOB 1 run is the measurement.
