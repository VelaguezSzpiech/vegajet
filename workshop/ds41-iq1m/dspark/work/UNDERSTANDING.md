# DSpark lane understanding (first round, 2026-12-24)

## Scope and state
- DSpark: 3 layers, 5 parallel draft rows, 128 experts top-3 + shared; then base head and Markov chain; target checks 6 rows (PLAN-200.md:12,88-92).
- Inputs to draft: mean of four HC streams entering target layers 37/38/39, plus DSpark's own 128-row window (COMMON.md:495).
- Scope now (INBOX.md:5-6): 10 lanes share 12 cores, build -j2 nice 19, CPU tests 2 threads. dsdense owns wq_b/wo_a/wo_b; dsmoe owns experts+router; I own window attention, wq_a/wkv/HC-fn FP32 matrices, norms, RoPE, HC mixing, card sums/BAR0, assembly and engine wiring. Head belongs to dshead (INBOX.md:4; prompt b).
- Worktree /srv/dev/projects/ds41-iq1m/dspark/src is clean at abdec5dd = iq1m/main (git merge-base equals HEAD; nothing to merge this round).
- `work/ref/draft.cpp` is a complete body exact vs CPU with FORCE=1, routes 120/120 (iq1s/STATUS.md:25); free hits code1 4.57 vs CPU 4.68, prose1 2.89 vs 2.80 (STATUS.md:32). Pack /srv/ai/work/ds41-1214-dspark-q3, never copy.
- Current one-card measure (one expert shard, 3 layers, 5 rows): median 2.367 ms, min 1.859 ms (work/ref/profile.txt:18, updated 14:45). Profile sum 2752 us > wall because each timer tick syncs (~3.8 us/tick over 101 ticks); blocks below are inflated.
- Draft budget PLAN-200.md:27 is 5.4 ms (other engine); at 200 tok/s code a step has 23.7 ms total (PLAN:67). Missing from body: head/Markov (dshead), card sums, engine wiring.
- PLAN-200.md:88-92 phase 3: draft must give same tokens as no-draft (6,396 tokens), undo at all edges (0-6 accepted, 128 window, 512 picks), depth chosen per step by confidence/measured cost.

## My blocks: MEASURED in work/ref/profile.txt (one card, 3 layers) and floors
Floors use measured 840 GB/s HBM2 and 1.6 TB/s L2 (skills: HBM2 ~840-862 GB/s; L2 4 MiB/card, 16 KiB L1I/CU).
- **k_att 532.7 us** (profile.txt:7; 177.6 us/layer, 3 launches). FP32 window attention, grid 64 heads x 5 rows, one WG per pair.
  - Ring 128x512x4 = 262 KiB/layer fits 4 MiB L2. Profile anchors 32..186 give avg keys nk=100.5.
  - Bytes/layer = 64*5*100.5*512*4 = 65.9 MB -> 78.4 us at 840 GB/s HBM, 41 us at 1.6 TB/s L2. Measured 177.6 -> 2.3-4.3x above floor.
  - Cause: draft.cpp:71-78 uses one thread per key looping 128 float4; neighbouring lanes read keys 2048 B apart, hitting one memory channel (prompt trap: 534 us, stagger `d=(i+16*t)&127` gave 178 us, draft.cpp:73).
  - Existing alternative `vj_dspark_v4_attention.hip:27-46` fetches a 528 B packed key cooperatively (coalesced bytes 0..255 and 256..511, scales 512..527), LUT decodes, double-buffers dot[2][256]. Not used/timed in profile.
  - Packed bytes/layer = 64*5*100.5*528 = 17.0 MB -> 20.2 us HBM, 10.6 us L2 floor.
- **k_gemv 352.6 us** (profile.txt:8; 9 launches, 39.2 avg). Contains wq_a 26.21 MB/layer (floor 31.2 us), wkv 10.49 MB/layer (floor 12.5 us), router gate 2.62 MB/layer (dsmoe).
  - Old kernel draft.cpp:29-34: 4 rows/WG, float4, 5 queries share weights; grids 320 (wq_a), 128 (wkv), 32 (gate) (draft.cpp:131,138).
  - Mine (wq_a+wkv) floor 43.7 us/layer = 131 us/draft; measured all 3 gemv types 117.5 us/layer.
- **k_mixsum 109.3 us** (profile.txt:10; 6 launches, 18.2). Label is actually the two HC-fn GEMVs (draftp.cpp:132,139 calls k_gemv then tick("k_mixsum")); 24x20480 fp32 = 1.97 MB per launch, 3.93 MB/layer -> 4.7 us/layer floor. Grid `dim3(6,4)` = 24 WGs on 60 CUs (40% fill).
- **k_mix 124.7 us** (profile.txt:9; 6 launches, 20.8). HC RMS + softmax + 20 Sinkhorn iters on 4x4, one WG per row (M=5 WGs) draft.cpp:58-66. Reads h 4*5120*5*4=410 KB -> <1 us/layer floor; shuffle/barrier/underfill bound.
- **k_norm 202.9 us** (profile.txt:11; 12 launches, 16.9; 4/layer). Input x/y 5x5120 fp32 (102 KB) + weight; qr 5x1280; kv 5x512. Bytes <0.7 MB/layer -> floor <1 us/layer; grid M=5 WGs (draft.cpp:36-42,130-137). Also does optional 4-bit/quant with cross-lane shuffles.
- **k_rope 124.2 us** (profile.txt:16; 9 launches, 13.8; 3/layer: kv, qh, o). ~1.3 MB/layer -> floor 1.6 us; grid M*128 for q/o; launch/latency bound (draft.cpp:51-56,131-133).
- **k_pre 55.1 us** (profile.txt:14, 7 launches: 2/layer + final) **+ k_post 55.4 us** (profile.txt:13, 6 launches: 2/layer). 13 launches, tiny bytes -> <1 us/layer floor; fold into mix/norm (draft.cpp:67-69).
- **k_add 22.0 us** (profile.txt:6; 3 launches, 7.3; 1/layer): sums 3 expert-shard partials of 5x5120 fp32 (draft.cpp:86,140). On TP3 this becomes BAR0 reduction of 102.4 KB/layer/card.
- **k_open 11.4 us** (profile.txt:12; 1 launch): init h (5x4x5120) and mixF identity (draft.cpp:87,128); fuse into first pre/norm.
- Not mine (context): fgu 219.9 (profile.txt:2, 3 launches of 73.3; floor 66.7/layer/shard at 56.0 MB -> reads are 91% of 840), fdn 134.8 (:1, 44.9; floor 33.4 for 28.0 MB), ftile 418.4 (:4, 6 launches; wq_b and wo_b each 23.59 MB/layer floor 28.1 us; measured ~92 and ~52), fwoa 281.1 + fprep 34.2 (:5,:3; 18.87 MB/layer floor 22.5 vs 93.7).

## My totals and launch bill
- Profile sum 2752 us = body 2367 us + sync overhead.
- My owned blocks ~1550-1590 us (58% of profile): k_att 532.7 + k_rope 124.2 + k_norm 202.9 + k_mix 124.7 + HC-fn gemvs 109.3 + wq_a/wkv part of k_gemv (~300) + pre/post 110.5 + add 22.0 + open 11.4; minus router-gate share ~20.
- Actual body launch count from draft.cpp: 1 open + 3*32 per layer + 1 final pre = 98 launches (profile ticks total 101 because 3 k_quant ticks are empty during cmp=false; note profile.txt:15 says 6 k_quant launches, only 3 real, ~12.6 us each).
- Prompt says 78 launches; 98 is the actual bill for the current body. 13 small-kernel launches alone (pre+post+rope+norms+mix) cost ~620 us.
- Byte budget per draft per card (one shard): fgu 3x56.0=168 MB, fdn 3x28.0=84 MB (experts 756 MB if all 3 shards ran on one card), my dense weights 3x(26.2+10.5+3.9)=122 MB, tiles/woa 3x(23.6+23.6+18.9)=198 MB, window 3x66 MB from L2.

## Dead ends / traps that bind me
- Never use one thread per key over 2 KiB-strided keys (channel trap); stagger alone leaves 178 us vs 78/41 us floor.
- gfx906 laws (skills): Wave64 no MFMA/BF16; <=40 VGPR for streaming (fail >48); .text <24576 B (hot <16 KiB); LDS <=16 KiB (12 KiB cliff for M<=4); no spills/flat ops/manual `s_waitcnt vmcnt(>0)`; use raw_buffer_load primitives; >=240 waves, never 40 waves/CU; small LDS bank conflicts (<6K) are noise.
- No scattered host writes in kernels: host-write router cost 124 us vs 42 us (COMMON.md:498-503); keep state in VRAM and publish lines.
- BAR0 rules: BDF 0c/45/48, slot 45 is Gen3 x8 at 6.85 GB/s vs 12.98 for x16 pair; split evenly; COH-WC payload, drain stores + vmcnt0 + __threadfence_system before epoch flag, poll `flag-epoch>=0`; packets <2048, tiles <=64 (`bar0-tp3.md`).
- Quality: no lower precision than current kernels without measured hit/KL score (prompt; PLAN:88-92). Packed window must match FP32 baseline within CPU rounding spread; verify on positions 0,32,64,127,128,186 and full sink.
- Old v4/v5/v6 kernels exist; v4_attention is unmeasured against draft.cpp path; do not adopt without CPU parity + gate.

## Exact working commands (read/verified this round; no builds or card runs yet)
- Iron Rule: proof.json needs claim, baseline_us, forecast_us, inputs[{name,value,label,source}], iron_rule=[["ram-prove","--model","ds41_iq1m_tp3","--proposal","p.json"]], refuted_if. Run `gate/math_engine/iron-rule ram-prove --model ds41_iq1m_tp3 --proposal p.json`; top-level baseline/forecast must match rule output within 1% (gate/merge_gate.py:28-36). p.json exactly {id,before,after,evidence,refuted_if} with ram_tier.KNOBS.
- OPEN: `iron-rule prove --model ds41_iq1m_tp3 --hw 3x_mi50_gfx906 --proposal ...` exits 2 "no measured baseline" (tested); RAM model has no draft knob. gate/merge_gate.py:36 still requires prove/ram-prove for a HOT commit with a slug; `Proof: none <reason>` (>10 chars) passes mechanically (merge_gate.py:38-40) only for no speed claim. Need coordinator ruling; write byte+ISA+launch arithmetic in proofs/<slug>/PROOF.md and never bend the model.
- Strict gate (fail-closed, no --audit): `python3 tools/vj_strict_gate.py --skip-manifest --max-vgpr 40 --src ops/kernels/<k>.hip <hsaco>`; `--audit` separately (diagnostic only, --require-audit-pass for audit).
- Compiler gate: `python3 /srv/dev/projects/ds41-iq1m/gate/math_engine/tools/iron_rule_compiler_gate.py --hw /srv/dev/projects/ds41-iq1m/gate/math_engine/specs/hw/3x_mi50_gfx906.json --hsaco NEW --baseline-hsaco OLD --proposal p.json --actual-block 256 [--actual-dispatches 1 --actual-grid G]`, or `python3 /srv/dev/projects/ds41-iq1m/gate/prove_objects.py NEW_DIR OLD_DIR p.json SYM=GRID`.
- Kernel build: `/opt/rocm/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -ffp-contract=off -I <src> -o X.bundle ops/kernels/<k>.hip`; then `/opt/rocm/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=X.bundle --output=X.hsaco --unbundle` (CMakeLists.txt:1483-1492; verify_ds41_csa.py:218-222). Build -j2 nice 19.
- Merge gate: `TMPDIR=work/tmp python3 -B /srv/dev/projects/ds41-iq1m/gate/merge_gate.py src $(git -C src merge-base iq1m/main HEAD) HEAD`; commit trailer `Proof: <slug>` or `Proof: none <reason>`.
- Card runs: write work/CARD.md (commit, exact command, expected value, what it decides); iq1s session runs via gpuq/guarded.py with rests; lanes never touch cards, no gpuq, no network, never push.

## My plan, best ideas first (forecast DERIVED; refutation stated)
1. **Window attention rewrite (532.7 us; packed floor 10-20 us L2, 20 us HBM)**. Cooperative packed-key kernel: 528 B/key layout as v4_attention, 256 threads fetch coalesced, Q in registers/LDS, double-buffer keys/dot, reduce in wave64; or split heads/keys across WGs for occupancy; compare FP32 draft.cpp k_att parity on all anchors + CPU reference.
   - Forecast 532.7 -> 100-160 us/draft (30-50 us/layer), saving 370-430 us/draft.
   - Refuted if relL2 vs FP32 draft.cpp exceeds CPU rounding spread (or token hits drop), or measured >160 us/draft, or gate (VGPR/LDS/text) fails.
2. **Fuse and parallelize glue (~620 us: norm 203, mix 125, rope 124, pre/post 111, open 11, HC-fn 109)**. One WG per row = 5 WGs; fuse HC RMS+softmax+Sinkhorn with pre/post; fuse norm+RoPE(+quant) into consumer prologues or a row-parallel column kernel; cut launches from ~40 to <10 and fill 60 CUs.
   - Forecast 620 -> 180-250 us/draft, saving ~370-440 us.
   - Refuted if fused path >400 us, breaks exact ordering beyond rounding spread, or exceeds LDS/VGPR limits.
3. **FP32 matrices wq_a/wkv/HC-fn (mine ~420 us; floors 135 us)**. Rework k_gemv: 5 queries share weights with prefetched float4/raw loads, more WGs (rows or split-K) instead of 24-320; fuse HC-fn GEMV with HC mix. Forecast ~420 -> 170-200 us/draft.
   - Refuted if <80 us saving, spills/occupancy drop, or wq_a/wkv must stay per-head layout.
4. **TP3 split/assembly (task c,d)**. Experts stay 768/768/768; split dense outputs wq_a (5x1280=25.6 KB), wkv (10 KB), gate (2.6 KB), HC fn (480 B) per layer, and 5x5120=102.4 KB y/layer across 3 cards via BAR0 push; save 2/3 of ~30 MB/layer dense reads (~24 us/card/layer derived) against BAR0 link time (6.85-12.98 GB/s + 12.8 us latency). Decide repeat vs split per tensor by arithmetic; one prebuilt submission, no host wait; wire inputs (mean of HC streams at layers 37/38/39 + 128-row window) and interface with astra draft loop/undo/depth.
   - Refuted if measured BAR0 sum+sync costs more than saved card reads or destabilizes token parity.

## Unclear / looks wrong
- Profile labels/version mismatch: profile.txt:10 k_mixsum is HC-fn GEMV; profile.txt:15 k_quant counts 6 launches though draft.cpp:137 calls 3 real + 3 empty timer ticks; profile sum 2752 us vs body 2367 us from per-tick sync. `work/ref/draft.cpp` has old glue (5 k_gemv/layer, old k_mix) yet profile has 9 k_gemv launches and k_mixsum 6, matching draftp/draftp_v2 variants in iq1s/work/dbench. Need iq1s session to confirm which source/binary produced profile and which draft.cpp passed the newest 192-draft hit check (INBOX.md:2,7).
- Merge-gate/`prove` gap for draft speed commits (no baseline, no draft knob in RAM model) needs coordinator ruling.
- Ownership edges with dsdense/dsmoe: router gate gemv in k_gemv, k_quant after wo_a, k_add vs wo_a/wo_b output, and engine draft loop with astra need INBOX agreement.
