# pi — DONE through UPDATE 66 (23 Dec 2026)
06:57 Clean qwen4/pi fcf05693. All assigned changes checked and committed separately; build_profile64 gate 206 PASS, build + both emulators exit 0. No GPU work or pushes. Coordinator through cd45ad3f in build62; fcf05693 is just profile_steps, add it for per-kernel verification profiles. Next round merge qwen4/fused first (215e0e59 latest observed). UPDATE 66 supersedes producer switch directions: fused disables producer stores unless VJ_Q4_PRODUCER is set. The pi build below predates that flip: use VJ_Q4_OLD_PRODUCER=1 on this exact binary. Coordinator-only payload:
```
VJ_Q4_OLD_PRODUCER=1 /srv/dev/projects/qwen4-race/pi/work/build_profile64/vj_q4_engine --gguf "$G" --ple-gguf "$PLE" --ranks 3 --devices 0,1,2 --chunk 32 --chats 16 --max-seq 2048 --step-profile
```
MEASURED by coordinator build61: hc_lanes_batch improved prefill 512/2048 from 1167/1082 to 1211/1118 tok/s, 24 chats 970 → 998, 16 with drafts 865 → 898. verify_quad no difference. Producer sends LOST 4.69 → 4.73 ms; earlier packed and striped versions also lost. Raw still 212, short of 280. 600 tok/s was code copying with seven lookup drafts, not general MTP; single-chat via multi-chat path 303 over seven short texts. Build62 packed-ahead and other new timings pending, no speed claims for them.

# Historical UPDATE 65 (23 Dec 2026)
06:11 Merged 1376c7ee in fa1bc6ac, all four build60 losers off. router64 15d873bf PASS, build, gate and both emulators; 36 VGPR reserved, no scratch. Its wrapper hit a shell parse failure after the full check when interrupted to prioritize UPDATE 65. Checked exit 0 and byte-matched the snapshot manually before commit, no TP3 rerun. Use VJ_Q4_OLD_ROUTER_FOLD=1. Build60 MEASURED by coordinator: stripe raw 213 → 199, packed down saves 127 us/step but up adds 146; no gain from full down or paired router rows. No repeat of striping: old kernel quantizes 256 inputs with 4 waves once; striped uses 16 waves each doing four separate half-wave quantizations (4096 inputs/WG), plus 3 cross-stream permutes and all lanes doing sigmoid instead of 1 in 8. This trades the group barrier for 16× quant work and introduces serial reductions; plausible cause, NOT counter attribution.

pair65 in full check. Probe rejected 46 VGPR initial, 42 Q5K even after switching shared Q8 to paired gates followed by paired ups; forcing 40 spilled 8 bytes and was rejected. Final schedules the Q5K nibble unpack one byte plane at a time, no register override, 38/39 used, 40 reserved. pair65.isa: routed Q4 loads 4 low vectors + 4 dwords of metadata before first vmcnt wait, Q5 loads those + 4 high dwords. Benefit uncertain: activation directly loaded per wave and still only 54 groups. VJ_Q4_PACK_AHEAD=1 only (opt-in), VJ_Q4_PACK_SLOTS=1 alone = original two-pass, both unset = unpacked. Coordinator: for all three use VJ_Q4_OLD_PRODUCER=1 on this branch to isolate the change; compare wall, up+down and exchange with same inputs. Commands below, one per admission:
```
VJ_Q4_OLD_PRODUCER=1 "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile
VJ_Q4_OLD_PRODUCER=1 VJ_Q4_PACK_AHEAD=1 "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile
VJ_Q4_OLD_PRODUCER=1 VJ_Q4_PACK_AHEAD=1 "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --prefill 32 --tokens 64 --verify-mtp --mtp-depth 3
```
Next tail64, out64, profile64 (remaining UPDATE 64 patches), after pair65. No GPU jobs by pi.

# Historical UPDATE 64 (23 Dec 2026)
05:32 merged fused 4765615b in fb9f9158, preserving RowGatherKA and exchange types. All UPDATE 63 ready through 6332c8db; live PCIe visibility/timing still needs coordinator. Producer ISA checked: both stores in every variant are global_store_dwordx2 glc slc. Emulated tagged values compared on both links, local outputs and untouched padding checked; no card runs by pi.

MEASURED by coordinator UPDATE 64, build59 through 181ae949: 10.47 ms check8, 600 tok/s code copy, all exact. Eight chats with drafts check 18.1 of 21.0 ms at 15.8 rows. No per-kernel check16 profile yet. MEASURED proxy cmp59/c24-8,8,4.log (24 independent chats, NOT a draft check): ar 3063, HC up 2501, set16 2220+664, up grouped 1787+1344, GDN plain 1730 (wrong path for verify), down HC 1676, out16 1461, down grouped 1376+889, head 1233, router 891 us/step. No timing claims for UPDATE 64 changes. Run sequence many64.sh; PASS only at EOF, build_$name. One full check/commit per kernel, never two TP3 runs per kernel.
- 9..16 then also 17..32: hc64 uses the measured eight-row lane tree, zeroes final tile inputs without reading padding (32 reserved); quad64 groups four separate verify waves for ≥4 chats (e.g. 3072 → 768 groups at 8 chats, same slice id and replay banks), conv64 selects the 8-row check convolution by per-chat bound rather than total M, router64 folds four logits instead of four full reductions. Simultaneous load probe rejected (44), split request probe reserves 36.
- 17..24: tail64 and out64 stage only 8 activation rows in LDS at a time; last half of the 2nd 16-row tile does no math. Simple loop-break probe rejected (52 reserved despite 39 used, original 36 KiB LDS); 18 KiB variant reserves 40. 25..32 still use original full projections; no empty octet. profile64 adds profiles of 12, 16, 24 and 32 actual verify rows with replay, activated by --chats 8 or 16 only. No draft scheduler changes.

Coordinator only: E=$W/build_$name/vj_q4_engine, G and PLE the canonical GGUF pair, IDS=/srv/dev/projects/qwen4-race/fused/work/quick_pi59/short.ids. Compare switches at EOF individually old/new/old, identical IDs. Use one payload per admission. Set C=8 then 16. For paths not measuring producer sends set VJ_Q4_OLD_PRODUCER=1. Before profile64 use --many, not the one-chat profile, to evaluate verify_quad / conv.
```
"$E" --gguf "$G" --ple-gguf "$PLE" --ranks 3 --devices 0,1,2 --chunk 32 --chats "$C" --max-seq 2048 --tokens 64 --lookup 0 --many "$IDS"
"$E" --gguf "$G" --ple-gguf "$PLE" --ranks 3 --devices 0,1,2 --chunk 32 --chats "$C" --max-seq 2048 --step-profile
```

# Historical UPDATE 63 (23 Dec 2026)
05:03 READY d840065f proposal 2, full PASS, E=$W/build_stripe63/vj_q4_engine, compare VJ_Q4_OLD_HC_STRIPE1=1 vs unset. C router60 ac9ebb73 PASS. Merged fused 5f952e49 in d7784f7f. Independent proposal 3 in check (pack63); leave VJ_Q4_OLD_HC_STRIPE1=1 on both sides to isolate if needed. No card claims.

1 send63 scratch only, not yet checked. Each 16-output workgroup maps row requests onto four old-format triples + two pairs. No permanent permuted matrix: within-wave accesses are still contiguous; each group scatters local FP32 values and sends its six correctly positioned tagged cells to both peers. Same banks, tag sequence, original poll body, status, deadlines, fp16 and rank order. Only TP3 raw, never merged/check/draft/prefill. Skips send-down if a forced multirow path is in effect. Rejected ahead receiver probe (42 used/44 reserved); receive-only non-ahead probe 36 reserved, send_out 32, send_down 40, send_pack 36. No extra launch. Risks: smaller PCIe writes, one extra producer barrier, later residual reads. Compare total time AND output + down + exchange, not just exchange. VJ_Q4_OLD_PRODUCER=1 restores both; VJ_Q4_OLD_SEND_OUT=1 disables just attention push, VJ_Q4_OLD_SEND_DOWN=1 disables just expert push. Old exchange override disables both. Test both with and without VJ_Q4_OLD_PACK_SLOTS=1.
04:45 Coordinator MEASURED build58 exact up through bb33a572: MTP3 short 314 long 368; adaptive 326 short; check8 cards 10.95 ms. C head/out/hc/down ready through 50e93dea. router60 already in its only TP3 check before UPDATE 63 appeared; no additional C work ahead of the approved raw changes. New order 2 → 3 → 1. No GPU work by pi. For each READY line at EOF please measure before taking the next one, one payload per admission with old/new/old, identical token ids and weights; $W=/srv/dev/projects/qwen4-race/pi/work, G as usual. Check path and text before speed; any timeout/status, stop. For old use the listed OLD switch, for new unset. Compare whole step as well as affected kernels.
```
"$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile
"$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --prefill 32 --tokens 64 --profile
"$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --prefill 32 --tokens 64 --verify-mtp --mtp-depth 3
```
2 stripe63 probe 32 VGPR reserved, scratch 0. Extra GGUF raw Q8 matrix [column][stream][256] (DERIVED 180.5 MB/card total, no extra launch); each wave independently quantizes 256 inputs, four streamed gates gathered within half-wave, one block join left for quantizing 32 mixed outputs. Compare VJ_Q4_OLD_HC_STRIPE1=1. Risk: 16 copies of activation quantization. No change to Q5K drafts or batch path.
3 pack63 independent scratch probe: one group per 32 channels (two passes of 16 waves), 32 VGPR reserved on both up formats; 36 on both packed consumers, no extra launch. Risk: fewer up groups. Compare up+down together. Not yet checked.

# Historical UPDATE 60 (23 Dec 2026)
04:20 C through eec3310a (set60 / out60 / head60) full PASS. Second round merged fused 3872ddf6 in 866416bf, resolved ahead8 default OFF. Coordinator MEASURED quick_pi58/steps.log (through bb33a572, not out60/head60): one draft 0.372 ms wall/0.346 cards, head 99.3 us profiled (quick_pi57 235.8), slots 9.1 (28.5), 3 mixes 18.1 (34.0). Norm/8 4.4; norm/32 below top 20, not a measured zero. These are between builds, NOT isolated switches or proof of acceptance. Check8 keep8 11.266 wall/10.952 cards, keep3 11.330/10.844 ms. Three biggest non-exchange gaps below. last60.sh runs hc60 → down60 → router60, each with its own snapshot and independent commit after full PASS; coordinator compare flags at EOF with --step-profile. For comparisons before 866416bf use VJ_Q4_OLD_DOWN_AHEAD8=1 to match build58.

|quick_pi58 check8, rank 0|MEASURED us/step keep8 / keep3|DERIVED optimistic HBM floor us/step|proposed change / caveat|
|---|---:|---:|---|
|ar_hc_ahead|1516 / 1513|~34 local|fused owns|
|hc_full8|1344 / 1344|241|hc60: transpose xor-1/2/4 sums to lane per token, 1 sigmoid and gate store per lane instead of 8 masked, stride 136|
|hc_down_tile8|1009 / 1010|223|down60: fixed 8 rows, request 4 at once, stage 2 in LDS. All 8 probe failed cap at 46 used/48 reserved; four-row bursts 38/40|
|router_packed8|905 / 903|103|router60: paired reads, sum<2>, original planner, one launch for 5..8 rows|
|set8_pair|934 / 933|466|already in build58|
|gemv_m4_q8|688 / 686|318 repeated, 159 unique|out60 reads only one weight copy|
|lm_head_m8_q6k|633 / 633|177|head60 removes signed-dot compensation per activation|
|up q4+q5 / down q6+q5|1194 / 1188 up, 1015 / 1015 down|1504 / 997 if all picks distinct|repeated picks reduce actual bytes; no reliable headroom estimate without task counts|

03:48 A+B ready through 2966c517; E=$W/mix60/vj_q4_engine, see commands below. C set60 now checking, out60 + head60 queued locally for CPU checks. No cards. UPDATE 61: coordinator MEASURED build57 up to b12c4e53 ~12.2 ms per round with 7 copied drafts; down_ahead8 disabled in fused, keep it disabled when merging. Does NOT include any UPDATE 60 work. No quick_pi58 profile yet.

03:28 A ready 653126c1, B norms ready 3083c7ae. Slots checking now. Script order round60.sh through mix60 then check8_60.sh set60 → out60 → head60; commits/checked flags appended at EOF. MEASURED quick_pi57 old draft 553 us cards; profiled head 235.8, norms 59.4, Q5K mixers 34.0 and down 28.5. DERIVED floors (unique principal reads at 840 GB/s): norms .10 us both (serial 8 and 32 quantizer iterations), Q5K mixers ~1.92 us each (4 serial dependent stream reads), Q5K down ~3.16 us (9 slots serial). New norms duplicate a cache-hot sum for every 256 output stripe, Q4_SIX_WAVES reserves 40. C also drafted Q6K signed8: recenter once per weight, drop per-row activation sums. Fully unrolled probe failed strict gate at 54 VGPR, 2-way probe used 41; rolled version reserves 40, scratch 0; not checked yet. No GPU measurements from pi.

03:21 merged fused a22d3233 in 6e478e9d. No GPU jobs. A vocab60 and B norm60 full checks running, TP3 once each, automatic commits only after PASS via round60.sh. Other B candidates slots60, mix60 drafted, offline probes reserve 32/28 VGPR. C pending quick_pi58/steps.log; using UPDATE 56 proxy list meanwhile: set60 and out60 share both K stripes across 8 output waves (instead of looping over passes or running M4 twice), probes reserve 40 each. No timing claims for these changes.

A uses GGUF Q6K MTP-only packed draft weights. Keeping the original contiguous vocab split would leave rank 0 reading its entire shard. Repartition by *original tie priority* at load and inverse-map on host after reduction; no per-token gather. Default first 98304 + last 320, prefix rounded up to 32. DERIVED 32896/32896/32832 draft rows; rank 0 adds 58.95 MB device memory, bandwidth floor 70.2 us vs 176.6 full. Retain all 64 groups (shorter loops, all partials written even for tiny N); existing head_retain reserves 36 VGPR. Existing argmax_final tiny non-weight reducer still reserves 8; optional exact runner-up output avoids the loss in reconstructing it from a rounded margin. VJ_Q4_DRAFT_VOCAB=248320 or VJ_Q4_OLD_DRAFT_VOCAB=1 disables the extra allocation and uses full draft head. Empty/zero/malformed/out of range rejected. Trunk weights, raw/check/prefill dispatch and ids unchanged. Synthetic non-GGUF head not changed.

Coordinator only, E from latest PASS below, G the same GGUF. One payload per admission. First compare VJ_Q4_DRAFT_VOCAB=248320,98304,65536,248320 in that order; then toggle each OLD switch individually at 98304. Check text vs greedy, acceptance, and time/round as well as head time.
```
VJ_Q4_DRAFT_VOCAB=$N "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile
VJ_Q4_DRAFT_VOCAB=$N "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --prefill 32 --chunk 32 --tokens 64 --verify-mtp --mtp-depth 3
```

## UPDATE 60 D — raw proposal only, awaiting coordinator; no code
MEASURED rank 0 quick_pi56/steps.log one token, profiled span 4714.5 us, unprofiled cards 4781 us and clock 4860 us. Per launch = measured total divided by reported count, not a per-layer timestamp. DERIVED lower bounds, us per launch for unique principal reads at 840 GB/s (see UPDATE 45 byte table below), not including writes, re-reads or compute. Separate dispatch floor 1.27 us plus group starts, partly overlapped. Do not sum overlapping idx/PLE packets. Approx 614 visible positions in the profiled token case, one KV head on rank 0. T=typical trunk site twice per layer, L=linear layer only, F=full only. Dash = below top-20 report cutoff, not measured individually. Gap explanations are hypotheses.

|scope / launch|n/step|MEASURED us each|floor|dominant limitation|
|---|---:|---:|---:|---|
|T hc_down_tile1|80|5.06|2.70|130 groups, LDS activation staging and split dots|
|T hc_gate_first|81 incl final|7.11|2.69|64 groups, cross-wave reduction, late residual and quantization|
|L gemv_set_m1_q8|30|13.03|12.00|already bandwidth limited|
|L gdn_stage_gate|30|9.13|1.08|12 groups, dependent conv/norm/recurrent update + .79 MB state writes|
|F gemv_set_m1_q8|10|11.85|10.61|bandwidth, index contention|
|F BF16 idx_q / idx_k|10 each|5.82 / 4.23|2.51 / .63|128 / 32 groups, low concurrency; beside qkv|
|F full_prep_fused|10|4.25|.04|13 groups, norms and rotation|
|F scores_six / attn_values|10 each|7.29 / 13.30|~.39 / .40|KV reuse, two serial reductions, repeated scans|
|L or F gemv_m1_q8 output|40|6.97|3.98|partial stripe, 512 starts|
|T ar_hc_ahead|80|9.48|.11 local, ~1.79 link|rank skew, polling and normalization; x8 sends 2×768×8 bytes at 6.85 GB/s (anchor neon PLAN250, not measured peer bandwidth here)|
|FFN router_wave|40|9.38|2.52|257 publications, last-group reload, top-8 elections|
|FFN up_wide q4 / q5|24 / 16|9.37 / 10.57|5.68 / 6.62|dependent expert addresses and dequant|
|FFN slots_full q6 / q5|24 / 16|11.22 / 11.05|3.78 / 3.31|repeat activation quantization then 9-wave join|
|special norm_q8/4|2|12.05|.08|4 groups, serial quantizer|
|PLE BF16 key / value|1 each|47.30 / —|39.96 / 10|bandwidth, overlap|
|PLE norm_q8/1, gate, conv|1 each|—|.01 / .11 / .36|reductions, history and sigmoid|
|final down / head_retain / argmax|1 each|— / 239.30 / —|2.66 / 176.61 / .001|head bandwidth, serial final scan|

Top three proposals by FORECAST savings (targets for falsification, not measurements):
1. Move tagged stores into producer epilogues, NOT a resident launch. Permute output projection and expert-down rows at load so each producer owns all three values of each cell; scatter local result to original index. Leave consumer, status, deadlines, fp16 rounding and rank order intact. Existing 6/5/5 split: put x8 on a smaller shard and compare both light-rank assignments. Target 3 us net/site = 240 us/step; reject if extra VGPR/group starts shift the same time upstream. Requires fused approval/ownership.
2. Repack HC up by output stripe + stream, interleave the four streams' eight-lane dot teams within a wave. DPP/permute gates to one lane in fixed order rather than sharing gates through a second group barrier. Stage residual with the raw tile on the single-row path only. Aim 7.11 → 4.8 us, ~187 us/step. Reject for occupancy loss or changed FMA order; not the failed M8 ahead variant.
3. Quantize each slot once at end of up instead of in every down group: repack gate/up by 32-FF-channel blocks, retain the exact max and sum tree and hand packed words to down. Compare one extra small quantizer if 32-channel groups starve the up step. Target 4 us/layer net (~160 us/step), measure up+down together, not just down. No FF shard boundary changes: moving boundaries changes rounding.
Even adding all three optimistic deltas only gets ~4.13 ms from 4.71, not 3.6. Need another ~0.53 ms; no basis to claim target. No D implementation without response.

# Historical UPDATE 50 DONE (23 Dec 2026, 01:28; COMMON through 52)

Clean qwen4/pi f75331b3, fused 52fd4853 merged. Nine separate commits (five prefill, four check), each full check.sh PASS before commit, TP3 once per change. Final build 169 kernels pass strict gate; candidate descriptors 28–40 VGPR reserved, no scratch, no new cap needed. git diff --check clean. No pushes or GPU jobs. No UPDATE 50 speed claims. Coordinator: prefer E=$W/values450/vj_q4_engine for ALL comparisons (older builds before router450 lack UPDATE 52 sparse fixes). Switches and commit hashes in last nine PASS lines. Use --step-profile and --path-test commands below.

Merged fused 6ae93164 as a6e7422c (kept wait_scores and fused opt-in VALUES1). No GPU jobs. MEASURED rank 0 totals from fused/work/cmp50/{prefill,check4}.log. DERIVED distinct principal read bytes, decimal MB per launch, not counters. Floor us/launch at 840 GB/s; gap us per step is NOT a speed forecast. Hypotheses include 1.27 us launch plus group starts, not necessarily additive. Threshold ~283 us prefill / ~78 us check. Expert routing not logged: illustrative 80 distinct routed experts, up bytes .492/.590 MB per expert + .92 MB shared/input, down .344/.295 + .64. Repeat tasks, cache hits and stores not included. Attention illustrative T=448/776, one KV head + FP32 scores and gates, excluding intermediate partial rereads.

kernel | MB | n | floor | measured total us | gap | suspected cost
---|---:|---:|---:|---:|---:|---
32 HC raw8 |3.31|80|3.94|3138|2823|4 weight passes, 8 masked gate writes, 2 joins
32 prefill_up q4k |40.24|24|47.9|2340|1190|6336 groups, 8 waves wait for 1-4 producers, unpack
32 prefill_up q5k |48.11|16|57.3|1637|720|same plus high plane
32 down q6k |28.16|24|33.5|1565|760|4224 groups, repeated quantization, 48 VGPR
32 down q5k |24.23|16|28.8|1092|631|same, 47 VGPR
32 GDN gates |1.38|30|1.64|1700|1651|32 serial state updates, repeated Q/K reads
32 attn_values |.77|10|.92|1053|1044|32 parts rescan scores, atomic last-group reduction
4 HC gate4 |2.36|81|2.81|943|715|only 64 groups, LDS gates, output 2 waves
4 router_plan |2.14|40|2.55|571|469|257 publications, last group top8 and task packing
4 GDN verify |~1|30|1.19|423|387|replay and pending writes, dependent reads
4 attn_values |.50|10|.60|365|359|same as 32, fewer groups

Coordinator ONLY after PASS at EOF: W/G below, E=$W/<check>/vj_q4_engine, compare old/default/old in one window, set indicated switch only for old. `$E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile` and `$E --devices 0,1,2 --ranks 3 --gguf "$G" --path-test "$W/path22.ids" --chunk 32 --tokens 16`. No measured gains for these candidates.

00:59 Six PASS through 8ab56ca9. Merged fused 52fd4853 in 05b7bb26 before router450, resolving attention dispatch for scores_six (only through M4) + values_pairs (>4); values450 patch context refreshed. retry50.log continues end50.sh after merge conflict, no TP3 reruns. Coordinator build52 MEASURED through d549e99a: MTP3 286 short / 331 long, check 7.72 ms, prefill 1135 / 1050; set1_eight disabled (raw 211→201). No UPDATE 50 measurements yet.

00:13 hc850 full check running (TP3 exit 0), other eight changes drafted in work/*50.patch. start50.sh then end50.sh drive step50.sh, which stops before commit on check failure. PASS only at EOF. Probes (not full checks): hc850 32 reserved VGPR, up850 36, dn850 reuses check_dn with 32, gdn850 36, values850 36, hc450 40, router450 28, gdn450 40, values450 28; no new wave cap. Distinct from fused's wave-cap experiment: values850 handles M>4, complete aligned cache quartets loaded in pairs, values450 handles M=4 with twice as many groups, still 32 ordered sums. Set VJ_Q4_OLD_VALUES_PAIRS=1 and VJ_Q4_OLD_VALUES_CHECK=1 for fused's original paths with its own wave cap selection. No GPU work.

## Historical UPDATE 45

23:56 DONE UPDATE 45. Clean qwen4/pi d549e99a; latest shared git ref qwen4/fused 386e4fa8 merged. 13 commits (10 raw changes, 3 schedule changes), all check.sh exits 0 before commit, TP3 once per change. Final pool45: 156 kernels pass strict gate, 12 new symbols 18–40 VGPR / scratch 0; both emulators pass; git diff --check clean. No pushes or local GPU jobs. Coordinator: E=$W/pool45/vj_q4_engine for payloads below, switches at EOF. To isolate norms set VJ_Q4_OLD_DRAFT_FC=1 in both runs. To isolate FC leave VJ_Q4_OLD_DRAFT_NORMS unset. No card results yet for the nine changes after b2712749 in COMMON. Build49 MEASURED raw 211 short / 202.5 long, MTP3 284 / 326, below owner targets.

23:22 through 3405ca6c (out45) full PASS. Head checks underway, set and C follow in end45.sh. Coordinator MEASURED build49 through b2712749 all exact: new raw 210 tok/s; old router_wave 209.1, old masked slots 209.4, old GDN gate 208.0, old gate1 210.2 (no difference). No timings claimed for later kernels.

22:50 hc45 → gdn45 full PASS (through b2712749). down45 in check. Next merge before up45 will take UPDATE 47 (verify_gates off). No performance numbers for UPDATE 45 candidates yet.

22:25 UPDATE 45 in progress. 68c596f6 hc45 full PASS. Merged fused 19381751 (quad8 OFF per UPDATE 46) in d88117e9. router45 checking. Chain start45.sh → mid45.sh → end45.sh; PASS only at EOF; scripts stop on first failure. No GPU work, no measured gains claimed. Draft probes with probe45.sh pass; earlier probe31.sh used stale inc31 ABI and failed on RouterPlanKA, not the actual build. down45 patch context refreshed for UPDATE 46. Other drafts: slots45 (unmask loads via safe padding), gdn45 (two idle waves stage gate + norm), down45 (exchange only one stripe), up45 (schedule wider shared slot first), values45 (first quartet before score maximum), out45 (redirect spare tail reads), head45 (ISA head45.isa vs retain45.isa: two b128 LDS reads hoisted outside row loop), set45 (8 independent waves without LDS, halve group count). All changes independently switchable, names on PASS lines.

C dependency audit: raw QKV set + idx_q + idx_k and PLE key + value already parallel. No other adjacent independent raw default launch pair: HC uses down, products use HC, attention consumes QKV and cache, routed products consume winners, combine uses products, argmax uses head. Exchange not changed. Draft norm_q8(e) and norm_q8(h) have disjoint scratch; move h norm before fc_embedding and launch beside e norm (norm45). Then gemv_q5k(fc_embedding) and gemv_q5k_m4(fc_hidden) can run together, joined by mtp_add_streams (fc45; disabled if VJ_Q4_OLD_DRAFT_NORMS set). Separate idx_pool and attn_scores (or old dense_scores) share only the preceding full_prep dependency when dense; join at values (pool45). Retain barriers for sparse qsa_score and fused prep. Emulator tests compare completion orders, not real GPU concurrency. Coordinator after PASS compare switches one at a time; additionally for draft and pool run `$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --verify-mtp --mtp-depth 3` and `$E --devices 0,1,2 --ranks 3 --gguf "$G" --baseline "$W/path22.ids" --chunk 32 --tokens 32 --mtp-depth 3`.

Merged qwen4/fused (0745627a, already present). UPDATE 45 only. No GPU jobs. A: rank 0 raw, MEASURED us/token from fused/work/cmp46/raw.log, * from cmp45/raw.log because out1_tile and gdn_early disabled. Profile shows top 20 only; — means not reported, NOT zero. DERIVED decimal MB/launch of distinct principal reads (not traffic counters; include repacked scale/high planes and main inputs, omit small metadata, count cache hits once; attention illustrative T=128, one KV head used by rank 0). Floor us/launch = MB/.84; gap us/token = measured minus launches × floor, not recoverable time. Causes are hypotheses; all include launch ~1.27 us and group starts ~.0023–.0029 us/group (UPDATE 32), partly hidden. Overlapping launches not additive.

kernel | MB | n | floor | measured total | gap | suspected cost
---|---:|---:|---:|---:|---:|---
ar_hc_combine | ~.09 |80|.11|777.1|768|peer polls, skew, RMS barriers; fused owns
hc_raw_first |2.262|81|2.69|586.1|368|64 groups, two barriers, last half-wave waits on 4 residual reads
router_fused_m1 |2.114|40|2.52|397|296|257 atomic publications, last wave reload, 8 dependent elections
slots16_q6k |3.177|24|3.78|280.5|190|dependent expert addresses, quantize and nine-wave join
slots16_q5k |2.784|16|3.31|186.6|134|same
hc_down_tile1 |2.272|80|2.70|404.3|188|130 groups, activation staging and four partials/output
up_wide_q4k |4.771|24|5.68|226.4|90|route to weight address, bit unpack and two reductions
up_wide_q5k |5.557|16|6.62|169.6|64|extra high plane
lin_conv_gdn_m1* |~.91|30|1.08|278.3|246|12 groups only, state writes not in floor, dependent recurrence and norm
lm_head_q6k |148.35|1|176.61|243.4|67|repeated stripes, unpack and top two
attn_values |~.075|10|.09|137.8|137|repeated score scans and reduction, grows with T
attn_scores |~.072|10|.086|68.2|67|few visible keys per part, dot reductions
gemv_m1_q8* |3.344|40|3.98|279.9|121|512 groups, partial high stripe
gemv_set_m1_q8 linear |10.082|30|12.00|395.3|35|1158 groups, descriptor selection, near peak
gemv_set_m1_q8 full |8.915|10|10.61|120.3|14|1024 groups; overlaps idx products
gemv_bf16 idx_q |2.105|10|2.51|58.7|34|128 groups, FP32 reductions
gemv_bf16 idx_k |.532|10|.63|42.7|36|32 groups, low parallelism
full_prep_fused |~.03|10|.036|42.3|42|13 groups, norm and rotate
gemv_bf16 PLE key |33.563|1|39.96|47.3|7|1024 groups, bandwidth
gemv_bf16 PLE value |8.397|1|10.00|—|—|overlaps key
norm_q8 |~.066|2|.079|24.1|24|4 groups, reductions
ple_gate |~.09|1|.107|—|—|4 groups, reductions
ple_conv |~.3|1|.36|—|—|history and SiLU
hc_down_tile1 final |2.238|1|2.66|—|—|128 groups, no injection
argmax_final |~.001|1|.001|—|—|one wave

B: out45.isa, set45.isa from llvm-objdump -d --mcpu=gfx906 inputs42/vj_q4_gemv.co: out1_tile dynamic K=1536 masks high stripe twice, drains vmcnt(0) at A160 before LDS stores, drains vmcnt+lgkmcnt at A1A0 before s_barrier, then two serialized ds_read_b128 + scale phases A1AC/A20C. set1_tile constant K avoids first drain but still drains both at A6FC before barrier. No scratch. Thus staging fails to hide HBM and adds LDS roundtrip + slowest-wave wait; ISA alone cannot attribute the entire 6.6× out regression. No new tile1. Prioritize HC, router, slots, GDN, down, up, attention, output, head, set by family gap rather than absolute time.

Coordinator only after PASS, W/G as below, E=$W/<check>/vj_q4_engine, old/default/old in one window: `$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --no-merge --profile`.

## Historical

22:14 DONE UPDATE 42. qwen4/pi clean at 1d1ee6f3, fused 0745627a merged. Twelve commits, seven prefill / four check / one host. resume42.rc 0. Final inputs42: build, 144 kernel strict gates and both emulators PASS, 12 new symbols 26–40 VGPR / no scratch, git diff --check clean. TP3 once per change. No GPU jobs or pushes. Coordinator: W/G below, E=$W/inputs42/vj_q4_engine, payloads below, switch per PASS line at EOF. Ten commits after 07826086 await card measurements. Earlier progress entries below are historical.

21:58 merged 0745627a as 64b0fdbb before down442. Ten commits through 76595fa5 passed. plan42 now checking, 26 VGPR, no scratch. VJ_Q4_OLD_PLAN=1 separates plan from router; VJ_Q4_ROUTER_CHECK also uses separate plan. inputs42 next.

UPDATE 44 coordinator MEASURED build46 exact through 07826086: hc_raw_first_m8 3349→3142 us, set16_pair 3344→3193 us per 32 prompt tokens. slots16 saved 24 us raw. out1_tile 280→1836 us REGRESSION; gdn_early no gain. Coordinator: for any pi binary through hc442, use VJ_Q4_OLD_OUT1=1 VJ_Q4_OLD_GDN1=1, or prefer newer builds after merging 0745627a, which turn those candidates off. All seven A commits passed through 55659e59, B in progress.

21:32 Through 62115386: six kernels checked and committed (PASS lines at EOF), out1642 in check. No speed claims. B and C patches ready, check chain active in resume42.sh.

21:11 UPDATE 43: merged daa9eb74 in e7bdb824, router_pair/router_check off per fused. plan42.patch now joins to the non-pipelined router by default and leaves VJ_Q4_ROUTER_CHECK on the separate planner. up842fix 1aaeb3dc committed after both original tests passed (see EOF). resume42.log now testing down842. No local card runs.

UPDATE 42 only. Merged qwen4/fused (already at 1bc62082). hc842 testing: raw activation pairs before weights, not residual prefetch. set1642 draft: 16x2048 LDS, one barrier and two 8-row reductions. No GPU jobs or measured gains here. For coordinator after each PASS below: use W/G from below and E from PASS; run old/default/old in the same window, unset switch for default, one payload per admission:
```
VJ_Q4_OLD_HC8=1 $E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
$E --devices 0,1,2 --ranks 3 --gguf "$G" --path-test "$W/path22.ids" --chunk 32 --tokens 16
```
Substitute the switch on each PASS line at EOF. After the host check use real drafts, NOT --step-profile (its synthetic check skips drafts):
```
VJ_Q4_OLD_INPUTS=1 $E --devices 0,1,2 --ranks 3 --gguf "$G" --baseline "$W/path22.ids" --chunk 32 --tokens 32 --mtp-depth 3
$E --devices 0,1,2 --ranks 3 --gguf "$G" --baseline "$W/path22.ids" --chunk 32 --tokens 32 --mtp-depth 3
```
21:07 UPDATE 42 progress. hc842 and set1642 committed. up842 build failed (duplicate local wide in host dispatch), fixed to wide_up, up842fix build+strict gate exit 0. No changes to either emulator or kernel after starting up842. Waiting for the original two tests. chain42.sh and next42.sh expected to exit nonzero because check.sh reports the first host compile failure. resume42.sh running: checks individual results, commits only if all pass, then checks/commits down842, gdn842, router842, out1642, hc442, down442, verify42, plan42, inputs42 in order. Never rerun TP3. stage42 is a scratch dry application with all patches, syntax check PASS. Don't regenerate verify42.patch from patch42.sh; context fixed manually. Scratch probe failures before full checks: out16 60 VGPR fixed by branching around entire high stripe; GDN verify 20 bytes scratch fixed with pending key SRD and alternate bank offsets; both now <=40/zero scratch. M4 residuals requested AFTER gates, unlike rejected M8. Joining plan to router uses no polling. Reduce cannot join exchange (fused's scope); joining down would require cross-group coordination over independent expert tasks and global stores, so retaining separate deterministic reduction.

Host analysis: inputs ends before upload. MEASURED CPU-only bench42.log, synthetic 68 MiB warm file, 2048 four-row batches per round amid CPU contention, keys 0.63–0.71 us, 64 madvise requests 49–95 us, token lookup 8–11 us, PLE read/decode 11–13 us. Not the real weights or a GPU measurement. MTP already requests every PLE page in request_row; gather then repeated all 64 syscalls. inputs42 reuses those hints, stages the known rows during drafts, and validates every ID and every history-dependent PLE key before reuse. Only the last prediction still needs a synchronous read. Compare total time as well as inputs, since staging could delay draft preparation.

20:50 DONE UPDATE 37: 13 kernel commits, qwen4/pi 63e8a1b4 clean, fused 1bc62082 merged (set1_tile OFF). Every candidate full PASS before commit, TP3 once per kernel, new symbols <=40 VGPR / no scratch. Final 132 strict gates, both emulator exits 0. Logs first37, next37, last37, last37b and last37c; out137 patch context refreshed before check for the separate tile4. No local card jobs or pushes. Coordinator measurements still pending for last six commits c14b285f..63e8a1b4 inclusive. Use final binary for all comparisons (one payload per admission; e.g. baseline below, unset the switch for candidate; substitute each VJ_Q4_OLD_* switch from the PASS list at EOF). No speed claims for these six.
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/out137/vj_q4_engine
$E --devices 0,1,2 --ranks 3 --gguf "$G" --path-test "$W/path22.ids" --chunk 32 --tokens 16
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --verify-mtp --mtp-depth 3
VJ_Q4_OLD_OUT1=1 $E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
$E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
```

20:40: UPDATE 41 coordinator MEASURED build44 (through 2c9d53d0) exact. check_dn 795→593 us, lin_conv_check 215→124, hc_down_tile1 525→389, check four 8.42→7.99 ms. set1_tile regressed raw 5.07→5.33 ms, now off by default in fused (opt in VJ_Q4_SET1_TILE=1). Older pi builds through gdn137 still require VJ_Q4_OLD_SET1=1 to disable. Compare out137 carefully, it stages activations for a different product but may have a similar cost.

20:29: Ten PASS through 810d9147 (all A and first five B). Merge conflict resolved in fb6d5447: kept fused separate hc_down_tile4 for M<=2 AND raw hc_down_tile1, set1_tile. last37b.log resumed at router437 after that merge, no duplicate checks. Remaining slots137, gdn137, out137.

20:14: Seven PASS through 2c9d53d0 including conv437 snapshot and ring bit tests. UPDATE 40 coordinator MEASURED build43 through 7ecf4afe, exact: raw HC mix-up 592→560 us/step, four rows 933→893; check_up Q4K/Q5K no visible change. Keep distinct symbols for variants. router137 checking, then merge fused a28148cf including separate M<=2 tile symbol.

19:52: First four UPDATE 37 commits PASS through a1f68676; dn437 checking. UPDATE 39 coordinator MEASURED build42 (through prior a4eed971) exact. Retain fused M<=2 for the earlier batched HC down tile; down137 targets only raw. Next merge before set137.

19:35 UPDATE 37 alternation, UPDATE 38 M16 reversal merged from d36f052d in e1bd4ca6, retained gemv_tile16<true>. up437 31bde90b PASS. hc137 checking. All remaining candidates drafted as incremental work/*.patch, gate probes <=40, no scratch. NOT full passes until listed at end. first37.log → next37.log → last37.log (scripts step37.sh, next37.sh, last37.sh). No card jobs. Each candidate selectable against original; set only the indicated env var to 1 for baseline and unset it for candidate. Use E and --step-profile, path-test, verify commands as below; additional raw command: `$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --no-merge --profile`.

- hc137/hc437 VJ_Q4_OLD_HC1/HC4: issue activation before weights, not a residual prefetch. down137 VJ_Q4_OLD_DOWN1 pairs two outputs. dn437 VJ_Q4_OLD_CHECK_DN: four tokens quantized in parallel, 16 waves per group. set137 VJ_Q4_OLD_SET1 shares K2048 across four outputs.
- Important profile attribution: verify_mode dispatches vj_q4_lin_conv + lin_gdn_verify + lin_norm, NOT lin_conv_gdn_m1. conv437 VJ_Q4_OLD_CONV4 parallelizes the actual verify convolution (all four positions, one barrier, snapshot/ring memcmp); gdn137 VJ_Q4_OLD_GDN1 addresses fused one-token-per-sequence only. router137/router437 VJ_Q4_OLD_ROUTER1/ROUTER4: pair experts vs pipeline rows. up137 VJ_Q4_OLD_UP1: eight waves single pass. slots137 VJ_Q4_OLD_SLOTS: 16 outputs per quantization. out137 VJ_Q4_OLD_OUT1 stages the partial stripes too.
- Rejected pre-check drafts: down137 vector pointer incurred 32 scratch, replaced with buffer loads. gdn137 loading both rows early spilled; staggered version gate probe 40 VGPR / zero scratch. Only subsequent full PASS lines are ready to measure.

19:24 UPDATE 37 only. Initial merge already up to date (fused a890e10a). up437 check in background, TP3 once. Grouped verify gate/up fixed one pair per wave, each token staged by one wave for reuse; risk barrier vs lower activation traffic. Coordinator ONLY after each PASS below: use W/G below, E=$W/up437/vj_q4_engine etc; same --path-test, --verify-mtp and --step-profile payloads as UPDATE 36 below. Compare default to VJ_Q4_OLD_CHECK_UP=1 (set only for baseline; grouped M2–4 Q4K/Q5K + Q8). No local GPU jobs. No forecast counted as a measurement.

19:21 DONE: qwen4/pi a4eed971 clean. UPDATE 36 74abd9bf out436 and a4eed971 down436 full PASS (114 gates, both emulators, one TP3 run each). Awaiting coordinator-only measurements. 19 kernel commits across UPDATEs 31/33/36, all checked, one M8 regression reversed in fused and merged here. No push.

19:11: UPDATE 31 + 33 D complete at b0726d3a, 17 commits, 17 full PASS including one TP3 run each. No pi GPU jobs. hc831 reverted per coordinator. UPDATE 35 build38 MEASURED through 46868f5f (exact), check 8.81 ms, 32 prompt 29.0 ms; UPDATE 36 build40 MEASURED through 45ceff76 exact, check 8.44 ms, gemv_set 959→641 us, raw 194, MTP3 short 268 / long 308. No visible gain raw head or 4 gates. These are NOT measurements of new candidates.

UPDATE 36 merged a890e10a at 80addaf0. `chain36.log` COMPLETE. 35 VGPR, no scratch each. out436 reuses set4 tile, K1024..2048 incl partial second stripe, stride/epilogue/tail memcmp. down436 shares two activation rows across four outputs for K8192, prefetches second pair in registers. Risk: 65 groups vs 260, barrier cost. memcmp M=2,3,4,7,16,17,32 plus K4096 fallback. Coordinator after PASS compare against parent (check 4 gemv_m4 MEASURED build40 527 us total, gemv_m4_4w 760); E per PASS line, one payload per admission:
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/down436/vj_q4_engine
$E --devices 0,1,2 --ranks 3 --gguf "$G" --path-test "$W/path22.ids" --chunk 32 --tokens 16
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --verify-mtp --mtp-depth 3
$E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
```

18:26: 10 PASS through set431. UPDATE 34 coordinator MEASURED 24 chats router 1564→1301 us/step, set M16 3104→3019; HC M8 REGRESSION 2668→3191 (8 chats 1472→1602). Fused reversal merged into pi at 6d7889ab. Do NOT reapply hc831. Original hc431 depended on it and did not apply, no TP3 run. New hc431 (28 VGPR) computes gates before masking, no early residual loads, M8 back to original 29 VGPR/3956 B. Running `chain31c.log`, PID 1348549. Check appended PASS lines before selecting binaries.

17:48: up31, att31, set1631, hc831 PASS. Fused merged 3f1179b8 before hc831; changed router host context, chain stopped BEFORE router831 check, applied with -C2 preserving fused 1–8 path. `chain31b.log`, PID 991987 now in router831. Remaining patches (including UPDATE 33 group D) applied in scratch review33 cleanly, emulator syntax OK. See auto-appended PASS lines at end. No test reruns.

D: router831 covers M9–32 via 8-token tiles for separate logits, after fused router for 1–8. set833 (35 VGPR) then set1633 (47) pipeline the next weight stripe across output rows, keep group counts, two rows per wave on large segments. Risk: staged activations read twice per M16 group instead of once; compare with set1631. head833 (39) extends 16-wave head to M8. No hardware timings here. Coordinator ONLY after each PASS, one payload per admission, compare to parent and require the correctness commands below, set E per PASS line, M=8/16/24 separately:
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/head833/vj_q4_engine
M=8
VJ_Q4_TILE4=8,8,4 $E --devices 0,1,2 --ranks 3 --gguf "$G" --chats "$M" --prefill 32 --chunk 16 --tokens 32 --profile
```

17:33: UPDATE 31 in progress; background `chain31.sh` PID 684755, checks/commits `steps31` sequentially. See `chain31.log`, `<name>.rc`, `<name>/build.log`. No repeats of test_q4_tp3. up31 and att31 PASS; set1631 running. All remaining patches prepared and applied cleanly in scratch `review31` against 65afa195 plus up31/att31. CPU syntax OK. Always check new fused changes before resuming; never launch another chain while one is running. No speed claims. UPDATE 32 coordinator MEASURED empty launch 1.27 us, 4-wave groups about 2.9 ns each. Check total time, not just memory traffic.

Offline gate preflights (VGPR, no scratch), not card results:
- att31 (24): M>=4 shares maximum and atomic across four attention parts, identical 32 logical sums. DERIVED 8 vs 32 groups/head. Existing M4 vs M1 memcmp includes ragged 1,18,259,260 keys.
- set1631 (48): overlap second K2048 QKV weight stripe and remove last barrier. Earlier specialisation duplicated LDS; final version 18432 B. hc831 (35) and hc431 (32): early residual loads before HC gates.
- router831 (32): 8-token tiles with paired loads, 11-row tail memcmp. gdn31 (48): carry next key only (K+V preflight failed 49/50). down31 (47/48): paired routed outputs, shared LDS reads (Q6 first failed 49, sched barrier fixed it).
- bf431 (36): eight waves stage BF16 tile, bitwise tests including stride, padded rows, add and tails. up431 (45): one FF output per wave in M<=4, more groups so watch launch cost vs up31. First preflight used stale ABI include path; corrected via probe31.sh. set431 (35): stage K2048 by token in four-wave group. head431 (47) separates LDS halves. head131 (35) sixteen waves, independent partial tie scan. bf131 (37) raw 4 stripes in flight.
- For every PASS candidate substitute E as specified at bottom, run the exact --step-profile command below and original --path-test, --verify-mtp, --verify-batch commands. Coordinator only, base/candidate/base. Include M4 check and raw for att31 and up31. Do not mix builds; fused changed exchange between up31 and att31. 

17:20 CET: merged fused e3d88b9 as 801dfc9. UPDATE 31 only. Coordinator MEASURED build31 184 short raw, 174 long raw, MTP3 287; prior six changes + denser exchange together, not individually timed. No local card runs. Coordinator-only command per passing NAME below, compare against parent, plus original path-test and verify payloads:
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/up31/vj_q4_engine
$E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
```
up31: first paired up/gate 4-vector draft FAILED preflight 49–50 VGPR. Loop per active token passes preflight 45 VGPR Q4K/Q5K + Q8; checks running. DERIVED half activation loads on packed tasks of 2–4 hits, no change to singleton path. Risk: more shuffles per full task. Existing memcmp covers 1–4 hits and both TP3 widths.

## Prior rounds

17:17 CET — UPDATE 28 DONE on qwen4/pi 32c817c, clean, includes fused 72ca466. Six kernel commits; all six checks PASS (114 gates and both emulators each, TP3 exactly once each). Final offline counts confirmed as below. No GPU measurements. Full_attn skipped per UPDATE 30.

Final coordinator-only raw payload, after admission under shared rules:
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/slots528/vj_q4_engine
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --no-merge --profile
```
Use the path-test and verification payloads below separately, same E. Compare final against 72ca466. Individual candidates at end of file.

UPDATE 28 raw, skip full_attn. Fast-forward to fused 8b870b6 (includes 0678b6d). Coordinator only: use payloads below with E=$W/gdn28/vj_q4_engine etc after PASS, base 8b870b6, identical path/profile/verify commands. No GPU work here. No speed claims. Gate before full check, TP3 once per kernel.
`chain28.sh` runs checks sequentially, commits after PASS only. No rerun of TP3. See chain28.log for progress. MEASURED offline preflight gate, all zero scratch; no timing prediction:
- set28 direct K2048 Q8 and out28 direct K1024..2048 Q8, 35 VGPR each, one row per wave, no activation staging on fast path. Extra L1 requests may offset fewer stalls. M1 and M4 memcmp covers odd segments, K tails and add/scale.
- router28 20 VGPR: single-wave top-k via M4 helper on last group; preserves four partial sums and low-ID ties. Emulator uses simulated ballot; check exact path on GPU.
- slots628 then slots528 26 VGPR each: activation stripes loaded ahead of weight planes, slot-local barrier reduced to wave scope. Must compare both formats on hardware, since CPU uses WG barrier. Check raw step and individual kernels vs preceding candidate. No full_attn edits.
- gdn28: DERIVED 16 vs 4 waves/head, two independent state loads per team vs eight sequential rounds, same reduction order. 44 VGPR, no scratch. Compare 29 launches against build20 MEASURED 385 us total; risk only 10–12 CUs active. New memcmp of conv/SSM state and output scales.

15:46 CET: all four UPDATE 26 candidates committed on qwen4/pi, HEAD a8b3fbf, clean, includes qwen4/fused 8237e08. Full checks PASS. Ready for coordinator comparison.

CPU only. No GPU jobs submitted, no pushes. Historical checks, failures and traffic estimates in `NOTES-before-head26.md` and `NOTES-before-fused22.md`. Old verify/indexer/occupancy patches superseded. Checks here: nice 19 background `fused/work/check.sh SRC OUT` without timeout, one at a time under TP3 flock. Each NAME.rc=0 requires build, strict gate and both emulators. No new GPU speed or quality claim.

## Coordinator baseline and changes already taken

MEASURED by coordinator, build20 (`qwen4/fused` 8237e08): 155–163 tok/s raw, 174–204 / 176–241 / 171–239 with 1/2/3 drafts, 850 prefill for one 32-token chunk. MTP text equal to raw, path score deltas 0.00000 including rollback on prompts 26/28; verify-batch 64/64. Third token on 28-token case now 1156 matching llama.cpp. No attribution of the earlier mismatch to rounding. These are NOT results for the following candidates. Keep `-ffp-contract=off` and explicit FMAs.

Already in build20: 50df4f7 slot-parallel MoE-down, 135ea96 Q8 HC up streams, bb04760 grouped prefill and full exchange banks, 82f6c9b split PLE, 01d0d57 multi-row HC up, 1b89fb6 M16 GEMV/set. PLE first gate failed 52/54 VGPR then 28 B scratch, fixed with shorter gate unroll and history descriptor. First GEMV tile gate 32 B scratch, fixed via SRD activation loads. All final versions passed full checks.

## UPDATE 26 candidates on top of 8237e08

- 40670fb MoE plan: parallel per-pick bits, popcount rank and leaders per four hits; top-k IDs distinct per row. 17 VGPR, 10244 B LDS. `plan23` PASS. 9dd4fa4 and 51b63ae integrate latest fused, tree 358ea43c7b04b2d72ae2327caa79da4c7481dec9, `merge26` PASS (100 gates). Planner compared with serial grouping through M32 including bit 31, eight tasks per hot expert and 256 distinct experts. Grouped output memcmp in test_q4_emu.
- 4f78dcc HC down K8192 M>=8: four outputs per group, eight tokens per weight load, original four-wave K tree. DERIVED 1/4 activation requests, 1/2 weight requests at M32 vs M4. 30 VGPR no scratch. `down26` PASS (101 gates), M1 memcmp at M=7/16/17/32, M1 checks added to PLE and M16 GEMV/set.
- 80b48a8 dense attention M2..4: distributed key scores then 64-channel value waves. Keeps scalar tails, four-key softmax and ordered FMAs, sparse and other shapes unchanged. 19/38 VGPR no scratch. `att26` PASS (103 gates). M4 memcmp vs M1 includes both KV heads, all tail lengths, two sequences and positions through 259.
- a8b3fbf Q6_K M4 head: 16 waves per group, four contiguous slices per original strided wave to preserve tie order, same 64 output partials. 47 VGPR no scratch. `head26` PASS (103 gates, both tests, exit 0). Tests compare all logits, both partial scores and indices for M2/3/4, one tied row and odd chunk sizes.

## Coordinator only, after PASS, approval, gq3/heat/idle rules

One payload per admission. Base/candidate/base on identical prompts and weights, 8237e08 vs merge26 / down26 / att26 / head26 in sequence. Never mix binaries and kernel sets. Require zero score deltas on path test (also rerun original prompts 26/28), identical MTP text and batch check. Stop on any wait status or mismatch. `--step-profile` for prefill, verify and drafts; `--profile` for raw. Chunks <=32.
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/head26/vj_q4_engine
$E --devices 0,1,2 --ranks 3 --gguf "$G" --path-test "$W/path22.ids" --chunk 32 --tokens 16
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --verify-mtp --mtp-depth 3
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 32 --chunk 16 --tokens 64 --no-merge --profile
$E --devices 0,1,2 --ranks 3 --gguf "$G" --step-profile
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 512 --chunk 16 --tokens 16 --verify-batch
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 512 --chunk 32 --tokens 16 --verify-batch
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 512 --chunk 16 --tokens 16
$E --devices 0,1,2 --ranks 3 --gguf "$G" --prefill 512 --chunk 32 --tokens 16
```

- 703e582 gdn28 PASS (build, strict gate, both emulators). Coordinator: E=$W/gdn28/vj_q4_engine for payloads above.

- 8bc06cd set28 PASS (build, strict gate, both emulators). Coordinator: E=$W/set28/vj_q4_engine for payloads above.

- 81b5a37 out28 PASS (build, strict gate, both emulators). Coordinator: E=$W/out28/vj_q4_engine for payloads above.
- 42be5b5 integrates fused 72ca466 after out28. For router28 isolate by profiling router vs out28, NOT attributing raw changes across exchange fence change. first28.log missing Git identity resolved via command-local pi identity; first3.log ff-only stopped on divergence; merged normally. Neither repeated TP3.

- 621abba router28 PASS (build, strict gate, both emulators). Coordinator: E=$W/router28/vj_q4_engine for payloads above.

- d759c54 slots628 PASS (build, strict gate, both emulators). Coordinator: E=$W/slots628/vj_q4_engine for payloads above.

- 32c817c slots528 PASS (build, strict gate, both emulators). Coordinator: E=$W/slots528/vj_q4_engine for payloads above.

- baf5fb4 up31 PASS (build, strict gate, both emulators). Coordinator: E=$W/up31/vj_q4_engine for payloads above.

- e13478d att31 PASS (build, strict gate, both emulators). Coordinator: E=$W/att31/vj_q4_engine for payloads above.

- 3b5f4ae7 set1631 PASS (build, strict gate, both emulators). Coordinator: E=$W/set1631/vj_q4_engine for payloads above.

- 2638552f hc831 PASS (build, strict gate, both emulators). Coordinator: E=$W/hc831/vj_q4_engine for payloads above.

- cebceda8 router831 PASS (build, strict gate, both emulators). Coordinator: E=$W/router831/vj_q4_engine for payloads above.

- 1af3274d gdn31 PASS (build, strict gate, both emulators). Coordinator: E=$W/gdn31/vj_q4_engine for payloads above.

- 368e7b77 down31 PASS (build, strict gate, both emulators). Coordinator: E=$W/down31/vj_q4_engine for payloads above.

- d33aa280 bf431 PASS (build, strict gate, both emulators). Coordinator: E=$W/bf431/vj_q4_engine for payloads above.

- 46868f5f up431 PASS (build, strict gate, both emulators). Coordinator: E=$W/up431/vj_q4_engine for payloads above.

- 2e04e3a7 set431 PASS (build, strict gate, both emulators). Coordinator: E=$W/set431/vj_q4_engine for payloads above.

- 1fa12cac hc431 PASS (build, strict gate, both emulators). Coordinator: E=$W/hc431/vj_q4_engine for payloads above.

- abab301d head431 PASS (build, strict gate, both emulators). Coordinator: E=$W/head431/vj_q4_engine for payloads above.

- 45ceff76 head131 PASS (build, strict gate, both emulators). Coordinator: E=$W/head131/vj_q4_engine for payloads above.

- bb855cb9 bf131 PASS (build, strict gate, both emulators). Coordinator: E=$W/bf131/vj_q4_engine for payloads above.

- 30e18675 set833 PASS (build, strict gate, both emulators). Coordinator: E=$W/set833/vj_q4_engine for payloads above.

- 28a78c32 set1633 PASS (build, strict gate, both emulators). Coordinator: E=$W/set1633/vj_q4_engine for payloads above.

- b0726d3a head833 PASS (build, strict gate, both emulators). Coordinator: E=$W/head833/vj_q4_engine for payloads above.

- 74abd9bf out436 PASS (build, strict gate, both emulators). Coordinator: E=$W/out436/vj_q4_engine for payloads above.

- a4eed971 down436 PASS (build, strict gate, both emulators). Coordinator: E=$W/down436/vj_q4_engine for payloads above.

- 31bde90b up437 PASS (build, strict gate, both emulators). Coordinator: E=$W/up437/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_CHECK_UP=1.

- 7be33bdd hc137 PASS (build, strict gate, both emulators). Coordinator: E=$W/hc137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_HC1=1.

- 7ecf4afe hc437 PASS (build, strict gate, both emulators). Coordinator: E=$W/hc437/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_HC4=1.

- a1f68676 down137 PASS (build, strict gate, both emulators). Coordinator: E=$W/down137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DOWN1=1.

- b02a0185 dn437 PASS (build, strict gate, both emulators). Coordinator: E=$W/dn437/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_CHECK_DN=1.

- 7d35e39d set137 PASS (build, strict gate, both emulators). Coordinator: E=$W/set137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_SET1=1.

- 2c9d53d0 conv437 PASS (build, strict gate, both emulators). Coordinator: E=$W/conv437/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_CONV4=1.

- c14b285f router137 PASS (build, strict gate, both emulators). Coordinator: E=$W/router137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_ROUTER1=1.

- 171c371b router437 PASS (build, strict gate, both emulators). Coordinator: E=$W/router437/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_ROUTER4=1.

- 810d9147 up137 PASS (build, strict gate, both emulators). Coordinator: E=$W/up137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_UP1=1.

- a23823b7 slots137 PASS (build, strict gate, both emulators). Coordinator: E=$W/slots137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_SLOTS=1.

- f679bd15 gdn137 PASS (build, strict gate, both emulators). Coordinator: E=$W/gdn137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_GDN1=1.

- 63e8a1b4 out137 PASS (build, strict gate, both emulators). Coordinator: E=$W/out137/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_OUT1=1.

- 7099ec90 hc842 PASS (build, strict gate, both emulators). E=$W/hc842/vj_q4_engine; compare VJ_Q4_OLD_HC8=1.

- 07826086 set1642 PASS (build, strict gate, both emulators). Coordinator: E=$W/set1642/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_SET16=1.

- 1aaeb3dc up842fix build/strict gate PASS; up842 both emulators PASS, each once. Initial host build failed (duplicate wide), redeclaration fixed; no kernel/test changes for rebuild. E=$W/up842fix/vj_q4_engine compare VJ_Q4_OLD_PREFILL_UP=1.

- a302ee2d down842 PASS (build, strict gate, both emulators). Coordinator: E=$W/down842/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DOWN8=1.

- 50535327 gdn842 PASS (build, strict gate, both emulators). Coordinator: E=$W/gdn842/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_GDN_BATCH=1.

- 62115386 router842 PASS (build, strict gate, both emulators). Coordinator: E=$W/router842/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_ROUTER8=1.

- 55659e59 out1642 PASS (build, strict gate, both emulators). Coordinator: E=$W/out1642/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_OUT16=1.

- 8dc0429a hc442 PASS (build, strict gate, both emulators). Coordinator: E=$W/hc442/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_GATE4=1.

- 4be09229 down442 PASS (build, strict gate, both emulators). Coordinator: E=$W/down442/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DOWN34=1.

- 76595fa5 verify42 PASS (build, strict gate, both emulators). Coordinator: E=$W/verify42/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_VERIFY_GDN=1.

- 5a118f57 plan42 PASS (build, strict gate, both emulators). Coordinator: E=$W/plan42/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_PLAN=1.

- 1d1ee6f3 inputs42 PASS (build, strict gate, both emulators). Coordinator: E=$W/inputs42/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_INPUTS=1.

- 68c596f6 hc45 PASS build, strict gate (24 VGPR, no scratch), both emulators. VJ_Q4_OLD_GATE1=1.

- 7ba11e46 router45 PASS (build, strict gate, both emulators). Coordinator: E=$W/router45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_ROUTER_WAVE=1.

- 006e406b slots45 PASS (build, strict gate, both emulators). Coordinator: E=$W/slots45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_MASKED_SLOTS=1.

- b2712749 gdn45 PASS (build, strict gate, both emulators). Coordinator: E=$W/gdn45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_GDN_GATE=1.

- 3d5dc57c down45 PASS (build, strict gate, both emulators). Coordinator: E=$W/down45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DOWN_STRIPE=1.

- 62d56ad8 up45 PASS (build, strict gate, both emulators). Coordinator: E=$W/up45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_UP_ORDER=1.

- e653fa0d values45 PASS (build, strict gate, both emulators). Coordinator: E=$W/values45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_VALUES1=1.

- 3405ca6c out45 PASS (build, strict gate, both emulators). Coordinator: E=$W/out45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_OUT_MASK=1.

- e102644e head45 PASS (build, strict gate, both emulators). Coordinator: E=$W/head45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_HEAD_LDS=1.

- 808d630f set45 PASS (build, strict gate, both emulators). Coordinator: E=$W/set45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_SET_GROUPS=1.

- 304b613e norm45 PASS (build, strict gate, both emulators). Coordinator: E=$W/norm45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DRAFT_NORMS=1.

- a6953430 fc45 PASS (build, strict gate, both emulators). Coordinator: E=$W/fc45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_DRAFT_FC=1.

- d549e99a pool45 PASS (build, strict gate, both emulators). Coordinator: E=$W/pool45/vj_q4_engine for payloads above. Compare default to VJ_Q4_OLD_POOL_ORDER=1.

- 3435223c hc850 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 32 VGPR). Coordinator E=$W/hc850/vj_q4_engine, compare VJ_Q4_OLD_QUARTET8=1.

- ef018367 up850 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 36 VGPR). Coordinator E=$W/up850/vj_q4_engine, compare VJ_Q4_OLD_UP16=1.

- 2c6470e0 dn850 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 32 VGPR). Coordinator E=$W/dn850/vj_q4_engine, compare VJ_Q4_OLD_PREFILL_DN=1.

- 64fa0ef9 gdn850 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 36 VGPR). Coordinator E=$W/gdn850/vj_q4_engine, compare VJ_Q4_OLD_GDN_LANES=1.

- 5a9e73cf values850 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 36 VGPR). Coordinator E=$W/values850/vj_q4_engine, compare VJ_Q4_OLD_VALUES_PAIRS=1.

- 8ab56ca9 hc450 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/hc450/vj_q4_engine, compare VJ_Q4_OLD_HC_PAIR4=1.

- ed1c0a30 router450 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 28 VGPR). Coordinator E=$W/router450/vj_q4_engine, compare VJ_Q4_OLD_PACKED_PLAN=1.

- aa7e4198 gdn450 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/gdn450/vj_q4_engine, compare VJ_Q4_OLD_VERIFY_LANES=1.

- f75331b3 values450 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 28 VGPR). Coordinator E=$W/values450/vj_q4_engine, compare VJ_Q4_OLD_VALUES_CHECK=1.

## UPDATE 54
Merged fused 15cc2014 in de286ccb, retained values_check. All UPDATE 54 checks passed through c044ffee; UPDATE 55 has taken through d33b6ec5. Only c044ffee remains for coordinator pickup. No card results yet for these changes. qsa54 split scoring/selection is one switchable implementation (both launches required). Q4_SIX_WAVES. No GPU work by pi. Exact descending FP32 radix, then two exclusive scans for equal counts and ascending compaction. Old kernel uses lo-1e-6 and 24 floating bisections: near-cutoff unequal scores can be treated as ties by old, so unconditional parity on adversarial inputs would contradict exact top-K. Require equality on ordinary inputs and review any card divergence. No speed claim.

Coordinator only, one payload per admission, compare old/new/old with same build and weights, once without --spec and once with it. Set indicated VJ_Q4_OLD_* only for old runs. Use W and G above.
```
$E --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --prefill 2700 --chunk 32 --tokens 32 --profile
$E --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --prefill 2700 --chunk 32 --tokens 32 --profile --spec mtp --mtp-depth 3
$E --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 16384 --prefill 13000 --chunk 32 --tokens 32 --profile
```
C dependency check: dense scores already run beside separate idx_pool; fused prep produces Q itself, so cannot overlap it. Sparse scoring needs normalized, rotated query from full_prep. With separate pool, all prior complete blocks are safe, not necessarily all but one: a 32-row chunk can complete 8, and each sequence can have its own tail. Overlap would need a separate join and tail launch or scoring inside pool; leaving the barrier until measured savings justify that. Never read a concurrently produced pooled key.

- 2f4e926c qsa54 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/qsa54/vj_q4_engine, compare VJ_Q4_OLD_QSA=1.

- 459ab1f3 scores54 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/scores54/vj_q4_engine, compare VJ_Q4_OLD_SPARSE_SCORES=1.

- d33b6ec5 values54 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/values54/vj_q4_engine, compare VJ_Q4_OLD_SPARSE_VALUES=1.

- c044ffee prefill54 PASS (build, strict gate, both emulators, scratch 0; waves.py reserved 40 VGPR). Coordinator E=$W/prefill54/vj_q4_engine, compare VJ_Q4_OLD_QSA_PREFILL=1.

## UPDATE 56
5ad34d6a merged fused 1cf65b18, keeping sparse declarations. A: 2ba21e58 available to fused. No GPU runs. B/C complete through 0614830a. Each commit passed its own full check (one TP3 invocation each). UPDATE 59: fused has through b12c4e53; pick up 0614830a for profile_steps only. Coordinator MEASURED build56 through 344439cf: 532 tok/s code copy, 395 quote/summary; about 13 ms per round with seven copied drafts. Not a measurement of check-only latency or of the later three kernel changes. Check-only 11 ms target remains unverified. Next decision needs profile56 timings, especially gemv_set_m8, grouped experts and head. Replay consumes the low byte, not a four-row clamp. lin_conv_gdn_m1 is selected only when there is no pending replay; after rollback, a single plain token uses lin_conv + gdn_lanes + lin_norm instead. No Nano or generation-depth changes.

B baseline: **no one-chat 8-row measurement yet**. MEASURED proxy = fused/work/cmp54/c8-8,8,4.log rank 0, eight separate chats, 11623 us profiled span; times include warmup effects and parallel packets can overlap. DERIVED counts per trunk step, approximate decimal MB read per launch and us/launch floor at 840 GB/s (dominant unique inputs or tiled weight reads, not cache counters; not including 1.27 us launch or group start). Eight rows unless specified. Times are proxy us per STEP, not forecasts of check8.

| path, 5..8 rows | launches | MB | floor | MEASURED proxy | gap hypothesis |
|---|---:|---:|---:|---:|---|
|ar_hc_ahead |80|0.36|0.43|1472|PCIe and rank skew; fused owns|
|hc_quartet8 |81|2.50|2.98|1381|64 groups, LDS joins, two gate quartets then residual reads|
|router_fused_m4 twice + moe_plan |80+40|2.14 + .00026|2.55 + .0003|1011+163|two last-group selections, separate planner|
|hc_down_tile8 (5..7: m4_4w twice)|81|2.34|2.79|984|65 groups, LDS tile and cross-wave reductions|
|gemv_set_m8 linear/full|30+10|10.08/8.91|12/10.6|982+268|eight dot products and wave reductions|
|prefill_up q4k/q5k |24/16|29.1/35.4|34.6/42.1|809/619|upper bound 64 distinct experts plus shared twice, reuse reduces bytes; task loads, dequant|
|check_dn q6k/q5k |24/16|22.9/17.9|27.3/21.3|649/411|same bound, grouped reuse|
|gemv_m4 twice |40|6.68|7.96|657|weights repeated; 1024 groups|
|lm_head_m8_q6k |1|148.4|177|607|dot and reduction throughput, 64 groups|
|BF16 m4 twice PLE key/value, idx_qk|1/1/10|67/17/5.24|80/20/6.2|144/174/91|four-row reuse only|
|attn_scores, values_pairs|10+10|~.09 each at 64 positions|.11|65+104|prefill path, partition joins|
|moe_reduce |40|.59|.70|157|slot gathers and exchange push|
|lin_conv, verify_lanes, lin_norm |30 each|.18/.97/.10|.21/1.15/.12|N/A (8 chats stage_gate 718)|serial conv for 8 rows, sequential state update and up to 7 replays|

Coordinator only, E=$W/profile56/vj_q4_engine, old/new/old with the same weights and no other switches, after C lands. Compare VJ_Q4_OLD_HC_FULL8=1, VJ_Q4_OLD_PLAN8=1, VJ_Q4_OLD_DOWN_AHEAD8=1 and VJ_Q4_OLD_CONV8=1 individually:
`$E --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile`

- 2ba21e58 check56 PASS (build, strict gate, both emulators). Support eight-row checks and exact replay of seven accepted proposals. Active verify_lanes reserves 40 VGPR, no scratch. Legacy rollback (8), short conv (20), old GDN verify (44) and unsplit PLE mix (48) are outside 28..40 as before; no new kernel in A. Discarded first 512-thread conv8 draft (20 reserved despite Q4_SIX_WAVES); 256-thread replacement reserves 40.

- 344439cf hc56 PASS (build, strict gate, both emulators). Use fixed LDS offsets for complete eight-row HC up tiles 32 VGPR reserved, no scratch. Compare VJ_Q4_OLD_HC_FULL8=1.

- 0a25afc0 plan56 PASS (build, strict gate, both emulators). Join both four-row router tiles and plan up to eight rows in the last group 28 VGPR reserved, no scratch. Compare VJ_Q4_OLD_PLAN8=1.

- eb39bf05 down56 PASS (build, strict gate, both emulators). Prefetch the following HC down activation pair for five to eight rows 36 VGPR reserved, no scratch. Compare VJ_Q4_OLD_DOWN_AHEAD8=1.

- b12c4e53 conv56 PASS (build, strict gate, both emulators). Compute two four-row convolution windows in parallel for long checks 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_CONV8=1.

- 0614830a profile56 PASS (build, strict gate, both emulators). Profile eight-row checks with full and partial acceptance  

- 653126c1 vocab60 PASS (build, strict gate, both emulators). Balance compact MTP-only vocabulary shards in full-head tie order 36 VGPR reserved, no scratch. Compare VJ_Q4_OLD_DRAFT_VOCAB=1.

- 3083c7ae norm60 PASS (build, strict gate, both emulators). Quantize draft RMS norms in parallel output stripes 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_NORM_STRIPES=1.

- 387078ca slots60 PASS (build, strict gate, both emulators). Use nine parallel slots for draft Q5K expert and shared down products 32 VGPR reserved, no scratch. Compare VJ_Q4_OLD_DRAFT_SLOTS=1.

- 2966c517 mix60 PASS (build, strict gate, both emulators). Compute all four Q5K draft mixer streams concurrently 28 VGPR reserved, no scratch. Compare VJ_Q4_OLD_DRAFT_MIX=1.

- bb33a572 set60 PASS (build, strict gate, both emulators). Share both K stripes across eight sibling projection waves for checks of five to eight rows 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_SET_PAIR8=1.

- f34af4f1 out60 PASS (build, strict gate, both emulators). Read output weights once for up to eight check rows 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_OUT_PAIR8=1.

- eec3310a head60 PASS (build, strict gate, both emulators). Center packed Q6K head weights once per eight-row tile 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_HEAD_SIGNED8=1.

- 181ae949 hc60 PASS (build, strict gate, both emulators). Reduce eight HC gates across the eight lanes of each dot product 32 VGPR reserved, no scratch. Compare VJ_Q4_OLD_HC_LANES8=1.

- 50e93dea down60 PASS (build, strict gate, both emulators). Stage check-eight HC down activations in two four-row bursts 40 VGPR reserved, no scratch. Compare VJ_Q4_OLD_DOWN_FULL8=1.

- ac9ebb73 router60 PASS (build, strict gate, both emulators). Pair router activation reads and logit reductions for checks of five to eight rows 36 VGPR reserved, no scratch. Compare VJ_Q4_OLD_ROUTER_ROWS8=1.

- READY d840065f stripe63 PASS (build, strict gate, both emulators). Interleave HC up streams by output column and combine gates within each half wave. Coordinator compare VJ_Q4_OLD_HC_STRIPE1=1 vs unset with E=$W/build_stripe63/vj_q4_engine and the UPDATE 63 commands.

- READY 621cf082 pack63 PASS (build, strict gate, both emulators). Quantize each raw expert slot once at the end of gate-up and reuse in down. Coordinator compare VJ_Q4_OLD_PACK_SLOTS=1 vs unset with E=$W/build_pack63/vj_q4_engine and the UPDATE 63 commands.

- READY 6332c8db send63 PASS (build, strict gate, both emulators). Send tagged raw attention and expert results directly from producer groups. Coordinator compare VJ_Q4_OLD_PRODUCER=1 vs unset with E=$W/build_send63/vj_q4_engine and the UPDATE 63 commands.

- READY e3fda9d9 hc64 PASS (build, strict gate, both emulators). Use lane-reduced HC gates across complete and partial check tiles above eight rows. Coordinator compare VJ_Q4_OLD_HC_LANES_BATCH=1 vs unset with E=$W/build_hc64/vj_q4_engine and the UPDATE 64 commands.

- READY 4e8c98aa quad64 PASS (build, strict gate, both emulators). Group four independent GDN slices per workgroup for many-chat checks. Coordinator compare VJ_Q4_OLD_VERIFY_QUAD=1 vs unset with E=$W/build_quad64/vj_q4_engine and the UPDATE 64 commands.

- READY ab83b79c conv64 PASS (build, strict gate, both emulators). Select short convolution by per-chat check limit rather than total batch rows. Coordinator compare VJ_Q4_OLD_CONV_MANY=1 vs unset with E=$W/build_conv64/vj_q4_engine and the UPDATE 64 commands.

- READY 5c8b36f7 pair65 PASS (build, strict gate, both emulators). Request both routed gate-up passes together before quantizing a slot. Coordinator compare VJ_Q4_PACK_AHEAD=1 vs unset with E=$W/build_pair65/vj_q4_engine and the UPDATE 65/64 commands.

- READY bcc78f75 tail64 PASS (build, strict gate, both emulators). Skip empty token octets in sibling projections of checks with 17 to 24 rows. Coordinator compare VJ_Q4_OLD_SET_TAIL=1 vs unset with E=$W/build_tail64/vj_q4_engine and the UPDATE 65/64 commands.

- READY cd45ad3f out64 PASS (build, strict gate, both emulators). Skip empty token octets in output projections of checks with 17 to 24 rows. Coordinator compare VJ_Q4_OLD_OUT_TAIL=1 vs unset with E=$W/build_out64/vj_q4_engine and the UPDATE 65/64 commands.

- READY fcf05693 profile64 PASS (build, strict gate, both emulators). Profile multichat checks separately from plain batches at 12, 16, 24 and 32 rows. Coordinator compare --chats 8 or 16 vs unset with E=$W/build_profile64/vj_q4_engine and the UPDATE 65/64 commands.

## UPDATE 67 — merged qwen4/fused. Four rows, per rank, DERIVED floors (840 GB/s; x8 6.85 GB/s), MEASURED quick_pi61/steps.log.
|site|unique bytes (weights + data), floor us/launch|measured us/launch × count|gap us/step; likely cause|
|---|---|---|---|
|up|2228224 + ~178k, 2.86|11.65 × 81|712; four serial gate trees, sigmoid/write under 1/8 mask, then residual and quantizer tail|
|exchange+combine|~0.50 MB local, 0.60; 49152 B per direction x8, 7.18|13.96 × 80|543 above link floor; polling and 4x duplicate receives, norm + eight serial quantizers|
|down|2263040 + 41024, 2.74|9.16 × 80|513; 65 groups each stage 36 KiB, four dots, LDS barriers and second CU pass for last 5 groups|
Coordinator commands (same weights G, matched engine E and objects; switch=1 / unset / switch=1, require exact texts and scores):
`$E --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile`
`for d in 1 2 3; do "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --prefill 32 --tokens 128 --spec mtp --mtp-depth "$d" --profile; done`
`for d in 4 5; do "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --tokens 200 --baseline "$CODE" --mtp-depth 3 --lookup "$d"; done` (CODE = coordinator's code-rewrite prompt file for copied drafts; fixed --mtp-depth has a hard limit of 3).
FORECAST hc67: four gates need 7 xor exchanges instead of 12 and one sigmoid/store instruction sequence instead of four; same xor order.
Exact tiles for 2,3,5,6 skip 2,1,3,2 dot products respectively vs padded 4/8; no second weight pass like 4+1. Probe 28–32 reserved, zero scratch (initial probe used stale ABI include, corrected).
FORECAST ar67: 704 tagged triples vs 768 per peer per row (−8.3% PCIe); one receive/sum rather than four, shared by the four streams in LDS. No producer change.
Risk: 2–6 groups can underfill CUs; compare across depths. First probes 44/52 reserved rejected; staging four norm stripes in LDS gives 40 reserved and no scratch. Emulator checks wire bytes and combined outputs, not PCIe polling.
hc67 check.sh: build + gate 211 and TP3 PASS; test_q4_emu failed at line 391 because the test poisoned the entire y while launching only one sampled tile. Fixed sentinel range; rerunning test_q4_emu only against the same snapshot with just the fixture changed, no TP3 rerun.
UPDATE 67 follow-on forecasts before full checks (snapshot pipeline pre67.sh; TP3 strictly sequential; commit only after check rc=0 and matching source).
down67: at M3, 27 vs 36 KiB staged, three vs four dots, under 32 KiB occupancy boundary. At M2 already one pair; M4 no padding. Neither touched.
At M5/6 use 3+2/3 with one weight read instead of 4+1/2 with two. Probe 32 reserved, zero scratch.
head67: 2/3/5/6 useful Q6 products per vocabulary row vs 4/4/8/8; only the xor tree pads with zeros. Weight bytes unchanged.
No 4+1: that would reread 148 MB. M2/3 also center weights once as for M8. Probe 36–40 reserved zero scratch.
router67: reuse the two-expert logit tile within the last-group planner on F32 checks M2,4. Activation requests about 8.42→4.23 MB at M4.
257→129 groups and atomic increments; 516 waves remain. Skip M3 (odd tail). Probe 36 reserved, zero scratch.
up67: select existing 8-wave prefill up at 4 rows (same kernel tests vs raw and 4-wave). 1584→792 groups on rank 0, same wave count.
Half as many activation tiles staged and task headers read. Do not retry 16 waves. Existing 36 reserved zero scratch.
dn67: ISA of check_dn_q6k has 4 serial scalar loads before the task (kernarg/count/kernarg/task). New code requests both pointers then count and 16-byte task in parallel, 2 waits.
The whole grid is within task capacity; ignore even nonzero stale descriptors beyond count. Probe 32 reserved zero scratch.

- READY 63f19598 hc67 PASS after emulator fixture fix (build, gate and TP3 unchanged, test_q4_emu rerun alone). Coordinator compare VJ_Q4_OLD_HC_CHECK=1 vs unset with E=$W/build_hc67/vj_q4_engine and UPDATE 67 commands.

- READY e11fc81a ar67 PASS (build, strict gate, both emulators). Share compact tagged exchange results across HC streams for short checks. Coordinator compare VJ_Q4_OLD_AR_ROW=1 vs unset with E=$W/build_ar67/vj_q4_engine and the UPDATE 67 commands.

- READY 9b155ac5 down67 PASS (build, strict gate, both emulators). Reuse HC down weights across exact triples and short second stages. Coordinator compare VJ_Q4_OLD_DOWN_TRIPLES=1 vs unset with E=$W/build_down67/vj_q4_engine and the UPDATE 67 commands.

- READY f24cb496 head67 PASS (build, strict gate, both emulators). Skip padded vocabulary dots in two, three, five and six row checks. Coordinator compare VJ_Q4_OLD_SHORT_HEAD=1 vs unset with E=$W/build_head67/vj_q4_engine and the UPDATE 67 commands.

- READY 082da678 router67 PASS (build, strict gate, both emulators). Share F32 activations between two experts in the short-check router and planner. Coordinator compare VJ_Q4_OLD_ROUTER_DUAL=1 vs unset with E=$W/build_router67/vj_q4_engine and the UPDATE 67 commands.

- READY 094864ea up67 PASS (build, strict gate, both emulators). Share each activation across eight gate and up pairs on four-row checks. Coordinator compare VJ_Q4_OLD_UP_CHECK8=1 vs unset with E=$W/build_up67/vj_q4_engine and the UPDATE 67 commands.

- READY 0972654e dn67 PASS (build, strict gate, both emulators). Request short-check expert descriptors in parallel with their task count. Coordinator compare VJ_Q4_OLD_DN_PLAN=1 vs unset with E=$W/build_dn67/vj_q4_engine and the UPDATE 67 commands.

UPDATE 67 complete through 0972654e, clean qwen4/pi. Final build_dn67/report: 222 gate passes, both emulator exits 0. No GPU jobs. UPDATE 68: coordinator measuring first three changes; remaining four ready. No speed measurement for this round in this lane. Suggested compare M2/3/4 via fixed depths and M5/6 via lookup as above. Dense set/output tile4 already skip missing activation rows and dots, and pair8 already reads weights once; no 4+1 there. Expert loops already bound to actual task counts.

## UPDATE 69 — merged qwen4/fused. Exchange for M=2..6 only.
MEASURED rank 0 quick_pi61 profile/steps: 9.32 us M1; 13.96/13.49 M4; 19.37/19.40 M8; 54.84 M32. DERIVED M1→32 slope 1.47 us/row, intercept 7.85 us; M4→8 slope 1.35–1.48. Consistent with link-dominated marginal rows plus a large fixed tail. 12288 B/rank/row per direction at 6.85 GB/s would need 1.79 us/row, more than observed slope. 7.18 us M4 is a link budget from another benchmark, NOT a lower bound on rank 0 elapsed (peer starts can lead, effective BW differs). Four groups each poll six local uncached cells/lane with a full vmcnt drain per retry; start skew and store drain count in poll time. Post-arrival: group vote, rank-ordered sum, inject, square chain, DPP+LDS reduction, 8 halfwave Q8s. MEASURED ar_row 18.78 M4 despite smaller wire: fewer polling waves alone not the lever. No evidence separating skew from polling retries yet.
FORECAST diagnostic only: M4 ~14–15 us including timestamps. On each card capture wave entry, poll begin, successful tag observation and end-of-work; compare extrema within each launch, never subtract different cards' clocks. Link counters to corroborate: per-port TX/RX payload bytes and busy time, retry load traffic via TCC reads; compare against AQL duration to bound instrumentation and store drain.
FORECAST compact: keep four groups per row; 11 rather than 12 Wave64 sends per peer, using the unused third halves in waves 8,9 to carry wave 11. Save ~1.47*M/12 us gross; allow 0.15 us for LDS handoff at existing vote. M4 target ~13.6 vs 13.96, M2/M6 net ~0.1/0.6 us. Reject on slower matched runs. Two-hop FP16 partial sums change bits; FP32 subtotals cost as much as two halves before extra tags and serialization.

Probe history: original compact/trace used 47/42 VGPR. Staging all residuals got 39/38 used but waves.py revealed **68 reserved**, not acceptable. Final: 3/2 stripes staged, 6/8 gamma stripes ahead, last two requested with inject for compact. 40 reserved each, scratch zero. Compact last wave polls four cells, gets two packed pairs via LDS across existing timeout vote. Local rounded halves held in pairs during polling. No changes to deadlines, status word, rank order or cell stride. Probe ISA: s_memrealtime before first poll, on retries, on loop exit before group vote, and after quantization in trace. Trace is a diagnostic of the 768-cell path, not unmodified timing: includes staging, paired halves, extra timestamps and writes, excludes final drain. Compare trace vs uninstrumented old AQL; arrival spread measures first-to-last successful wave, not pure PCIe time.
Coordinator only, matched engine & objects E=$W/final_ar69/vj_q4_engine, G as before. No VJ_Q4_AR_ROW, VJ_Q4_OLD_EXCHANGE, VJ_Q4_AR_TRACE or VJ_Q4_OLD_AR_COMPACT in parent environment. Commands inside usual guarded allocation:
`VJ_Q4_AR_TRACE=1 "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile` (please send AR trace lines for each rank; 2 sets, last M4 step of each keep, up to 80 sites; excludes sites without next norm).
`for old in 1 0 1; do (if [ "$old" = 1 ]; then export VJ_Q4_OLD_AR_COMPACT=1; fi; "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile); done` (old ar_hc_ahead vs default ar_compact). Please also compare seven texts, token equality and fixed depth 1/2/3 using UPDATE 67 commands. Other M unchanged.
check.sh background snapshot build_ar69 started before the descriptor issue was found. Final build/gate and test_q4_emu repeated separately in final_ar69; TP3 once only (it never calls ar_hc_combine_impl). recheck69.sh also compared dead-code-eliminated TP3 builds without rerunning. Whole ELF cmp differed (.eh_frame length +4); objcopy .text+.rodata+.data byte-identical, SHA256 80e5be7677a4db4c774c6de6330c72d9d809868677e7c871a7d1a03e2ef4f1f9 for both.

READY 8573d8e5 (merge 62705aaf). check.sh build_ar69 exit 0 including TP3 and emu; final_ar69 rebuild/gate 224 PASS and emu exit 0. Both kernels 40 reserved, no scratch. Compact emulator checks all M=2..6, all ranks, with/without next norm, both transmit buffers and output bits; does not emulate actual PCIe waits or timestamps. No GPU jobs. Use final_ar69 only for measurements, NOT build_ar69. Awaiting coordinator timings.

## UPDATE 70 — merged fused 447eef2b. FORECAST before coding (not measured).
MEASURED old trace M4 last ready → end 4.70–5.00 us. ISA isa69final.txt lines 1717–2892: __syncthreads_or expands to three barriers, then rank sum, dependent inject load, FMA/square chain, residual stores drained by the DPP/LDS norm barrier, eight serial (~100 instructions each, two shuffle waits) quantizers and stores. FORECAST M2–6 tail 2.8–3.2 us: budget 0.6 sum/inject/squares with inject prefetched, 0.5 wave+LDS norm and failure check, 1.7–2.1 two batches of four quantizers and stores. ~1.8 us/site or ~144 us/check potential, if polling unchanged. Reject if matched trace and untraced AQL disagree on benefit.
Start each Wave64 stripe immediately on its own six valid tags; defer only the group vote, NOT per-lane timeout/status. Safe: speculate register arithmetic and private LDS only, invalid cells never control addresses, all waves reach the same norm barrier, and no residual/norm/Q8 store before uniform success. Other groups can already have committed on failure, so host must still discard the failed step.

One kernel vj_q4_ar_stripe. CHECKED ISA isa70d.txt (byte-identical probe and build_ar70 .co): inject load line 156 before first poll; six tag compares, status and deadline intact; ready timestamp 246; wave vote 247–259; only s_barrier at 488, no residual store before checking failed[4]. Two groups of four Q8s share scale/sum lane masking, final four shuffles outstanding at once in each batch. Timestamps remain in the kernel; only the trace variant writes the optional ring via unused tagged-cell flags[0]. Older trace and ar_hc_ahead remain selectable. Staging 5 or 3 residuals reserved 52/44 VGPR (rejected); staging two: 39 used, 40 reserved, 10272 B LDS, scratch zero. No claims about real PCIe/timeout timing from CPU emulation.

Coordinator only, inside guarded allocation, no VJ_Q4_OLD_EXCHANGE, VJ_Q4_AR_ROW, VJ_Q4_AR_COMPACT or other exchange overrides. For each trace setting, run baseline/candidate/baseline (can split across reservations):
```
W=/srv/dev/projects/qwen4-race/pi/work
G=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=$W/build_ar70/vj_q4_engine
for trace in 1 0; do for old in 1 0 1; do (
  unset VJ_Q4_AR_TRACE VJ_Q4_OLD_AR_STRIPE
  if [ "$trace" = 1 ]; then export VJ_Q4_AR_TRACE=1; fi
  if [ "$old" = 1 ]; then export VJ_Q4_OLD_AR_STRIPE=1; fi
  "$E" --devices 0,1,2 --ranks 3 --gguf "$G" --max-seq 4096 --chunk 32 --step-profile
); done; done
```
Please compare both check-4 traces per rank (goal ≤3 us), poll duration, untraced /80 AQL and token equality. For other lengths compare VJ_Q4_OLD_AR_STRIPE=1 vs unset (trace off) with UPDATE 67 fixed depths 1,2,3 and lookup 4,5 commands above. No GPU jobs in pi.

READY e7f20911. build_ar70 check.sh exit 0: build, 225 strict gate passes, TP3 once and test_q4_emu both exit 0. Bitwise comparison of both send buffers, residual, xn, q, d and packed sums across M=2..6, all ranks, with/without norm. Snapshot matches committed files. No card measurements yet; stopping after one kernel as ordered.
