- v5_gu_pipe (iq-dspark-onerow): work/build/gu_pipe.hsaco; card run `arms-v9` descpipe GU; real8 67.0 vs 68.4 old; bit-exact; kept.
- Down lane-packed/staged/prefetch variants: refuted, logs arms-v1..v9; keep old v5_down.
- router2 (64-block 2-row fused): parity exact, 19.0 vs 19.1 base, no gain; not kept.
- exact object arms-v11 (45eb329ddd21ed971c6b09da2c8d18e1f112323c7e3405450c3902d0474301ea): real8 67.15-67.40 vs old68.33/68.34; parity gu_bad=0; log work/cards/arms-v11.log.
- split-route owner/shared+quant/combine: refuted; parity fixed in split8 but extra launches+tail slower (GU 74-119, Down 51-84 vs old 69/45); sources archived, not committed.
- router-r2 (2-row/block GEMV): gate-refuted (62 VGPR >48, flat loads), no card run.
- down-combreduce: refuted, card log downred-v1b.log; real8 49.9/52.7 vs old47.3/47.9, relL2 5.7e-9, not kept.
- router-gemv-passes: refuted rgemv-v1b.log (old13.7 vs g2 20.4/g1 33.5, parity bad); not kept.
- down-sdesc: parity exact, no reproducible timing gain (d_sdesc-v2.log); not kept.
- gu-sharedpipe: bit-exact, but no gain vs committed gu_fast (gu-sp-v1.log; real8 67.5 vs67.15); not kept.
- router-tokenpass: gate-refuted (64 VGPR +8B private spill); no card run.
- gu-wire into v5_moe.hsaco: gates PASS, card blocked by safety HOLD/EBUSY (wire-v1/v2.log); reverted, candidate archived.
- gu-wire v5_moe.hsaco (f8f7f748): full-module card parity 0 bad; real8 64.01/64.69 vs old66.00/66.03, triples62.53/62.03 vs65.41/65.38; kept.
- down-splitwide: refuted dsw-v1.log (real8 56.3 vs old45.7, parity bad); not kept.
- down-red2 (shared sep + routed combined): parity exact0 on card, but slower all patterns (red2-v1.log real8 50.3 vs old46.3); not kept.
- down-occ sweep: refuted occ-v1.log (shmem cap monotonic slower 55->78 vs old46); not kept.
- router-wide512: 512-thread 2-row-per-half GEMV, gates+CPU exact PASS; card queue blocked, unmeasured; archived.
- router-wide512 (ef86207c object): GPU parity wide_bad=0; old k_gemv 13.7 ->11.6 us/layer; KEPT; needs dspark wiring.
- down-512: gates+CPU bit-exact PASS; card queue blocked (d512-v2/v3 timed out waiting); unmeasured archived.
- down-512 (card1 d512-v4): parity exact0, timing mixed/no reproducible gain vs old46; not kept.
- router-fused512: parity exact, but 21.7 vs old19.0 us; not kept.
- JOB2 Engram prefetch (CPU/disk, no card): commit 5b21993a core/offload/ds41_engram_rows.hpp persistent O_DIRECT 64 workers + prefetch_batch + last4 cache; bit-equal PASS; cold n1 allrow med79.8us; cold n6 issue med13.2us, all 6 rows both layers ready med5962us (2-3ms forecast refuted on split; side-by-side DERIVED ~2.98ms). No card run needed; not kernel change.
- Engram decode exact bit tables (CPU, no card): commit 024ec7ff core/offload/ds41_engram_rows.hpp; bit-exact 256 bytes/255 scales + official PASS; decode-only 62.6->3.8us, warm row median 70.0->14.6us; ~12 calls/6-row step ~0.71ms host DERIVED. No card run.
- JOB3 Engram prefetch overlap test (CPU/disk): commit 470cfd3a tests/test_ds41_engram_prefetch_overlap.cpp; 200 interleavings/812 calls/2440 row checks/20 alt-key bit-equal PASS; anchor layer1 row0 ready med1010us p991258 cold random; staged 1.8ms gap row call med30.2us. No cards.
- Engram slab/cache prefault+decode precheck (CPU, no card): commit 4dcd00f2 core/offload/ds41_engram_rows.hpp; cache_insert 21.7->2.3us; ready row1 30.6->12.2us, row14 25.0->9.3us; bit-equal VTA+overlap PASS. No card.
- Engram packed payload + worker decode (CPU, no card): commit 8750b9ad core/offload/ds41_engram_rows.hpp; ready row1 12.0->11.0us, row14 8.6->6.9us; parity+overlap PASS. No card.
- Down pair candidate (CPU/gates, card queued/cancelled): commit 8225623c ops/kernels/vj_dspark_v5_down_pair.hip; 22V/56S/4608LDS/2220text gates PASS, CPU 8-case bit-exact; forecast -2..-4us/layer from -4.44MB L2 shared weight reuse; card NOT measured (queue).
- Down pair v2 (CPU/gates/card queued cancelled): commit 30e91422 ops/kernels/vj_dspark_v5_down_pair.hip; shared + same-slot routed reuse (-6.3MB/54.7 L2); 31V/72S/4608LDS/2844text gates PASS; CPU 8-case bit-exact; forecast -3..-6us/layer; card NOT measured (queue). Arm sha f45152de... probe ready.
- GU pair candidate (CPU/gates, card not run queue): commit 3f700bd7 ops/kernels/vj_dspark_v5_gu_pair.hip; shared-slot paired queries reuse shared gate/up W4 (5->3 loads, -8.84MB of73.7); 34V/87S/8192LDS/6316text strict+compiler PASS; CPU 6/6 byte-exact; forecast -5..-8us/layer; no card run (16 3-card jobs ahead). Probe work/probe_gu_pair ready.
- New chat corpus/recording prep (CPU only, card cancelled UPDATE99): 10 dialogues 8153 tokens exported (work/chat_corpus), qinA/B + dynamic extra_arm binary dry rc0, refit.py ready (S315_chat7.place / S315_draft_chat7.place generation, held-out halves + slot cache + engine --dry); chat_capA cancelled by coordinator, no card result; NOT fitted on noram q-ref1.
- Down pair legacy-grid candidate (CPU/gates, no card run): changed vj_dspark_v5_down_pair to old TP3 body grid (M,dim/8) with even blocks computing pairs and odd blocks returning (no gridDim use, kernarg16 B). CPU emulator 8/8 bit-exact (relL2 0, bitdiff0) vs old v5_down; strict gate PASS 31V/72S/4608LDS/2876text; compiler VERIFIED_1TO1 grid3200; object work/build/down_pair_v3.hsaco sha256 05ed387be39c098e7bc6f7c3c70a37032f66c0f188bf4dd5fcbcc5210fdda32c. No card timing (UPDATE99 draft-only gate); proof/iq-dspark-down-pair updated.
- dense O_A+O_B pair (pairs2): exact bitwise, -2.400 us/layer (41.424->39.024); shared GU+down pair refuted +1.672 us/layer (down phase 120 block320 vs old 240 block192); switch row1pairs handed to clmega (ae78d52c,d2479778, Proof dense-row1-q8prep).
- dense Q8+prepare resident pair (q8prep): 120 WGs block320, exact CPU model PASS, strict 34V/52S/4136LDS/7092B, compiler VERIFIED; q8p1 failed missing prepare_m6 module, q8p2 failed probe bounds-audit bug (new kernel not launched); 2-run proof cap reached, handed to clmega combined run; peer synchronisation fixed with rank-local pair_sync (d2479778).
- dense 2-ahead pipeline (pipe2b, proof dense-row1-pipe2): parity exact all 5 shapes; q5k p2 +0.056/+0.488/+0.040 us/layer on oa/ob/sd, gu -0.352, q8 -0.096; REFUTED (SASS still waitcnt(1); extra tuples did not stay in flight). Cause: -ffp-contract mismatch gave tiny ULP in first run; rebuilt with manifest flags matches old hash; probe q8 fixture was already packed.
- dense branch-free wait-pipelined q5k (nb, proof dense-row1-nb b2ad2d7a): peeled prologue/epilogue unconditional next-tuple load; SASS waitcnt vmcnt(3) leaves next 3 loads in flight; 59V/33S/4096LDS/0 spill/3620B strict+compiler PASS; real-source host test vs old on real L0 slices bitwise relL2=0 PASS; card probe queued (nb, 02:56 slot).
- dense branch-free wait-pipelined Q5K/Q8 kernel (nb, proof dense-row1-nb 1ed065df): SASS waitcnt vmcnt(3) vs old1, host source bitwise PASS on real slices, but IronGate simulator REFUTED before card: base q5k@240 14.072us, @120 21.298us, q8@120 14.903us; new q5k@240 14.148, @120 22.461 (5.5% slower), q8@120 14.420 (3.2% faster, tie). Busy old arithm62%/memory59%; waves already hide waitcnt, added tuple copies cost. DROP; no card run (queued job was refused by gate before start, no CARD-LOG entry).
- dense side6 shared GU+down pair + OAOB (pairs2e, proof dense-row1-pairs2 b6d230c2/a9dd309b): parity exact oa=0 ob=0 ea=0 sd=0, barriers clean; OAOB old41.248->fused38.832 (-2.416 us/layer); sgu_sdn6 old22.120->23.208 (+1.088 us/layer slower; improved from old side4 +1.672 but still refuted: 120 block320 cannot match 240 block192 waves, plus resident barrier). REFUTED sgu_sdn6, drop; OAOB kept in earlier proof.
- dense Q8+prepare+Q5_K q_b resident kernel (q8pqb, proof dense-row1-q8prepqb 22772837): 3 phases/2 barriers on 120 WGs block320; exact arithmetic/layouts; strict PASS 50V/64S/4136LDS/0spill/10060B, compiler VERIFIED_1TO1; CPU q_b partition/model PASS; card probe q8pqb1 queued behind 3-card jobs.
- dense Q8+prepare+Q5_K q_b resident kernel (q8pqb3, proof dense-row1-q8prepqb 22772837): parity exact oa=0 ob=0 raw_q8=0 packed=0 peer=0 peer2=0 win/winp/winp2=0 qb=0 pub=1 finite=1 sync gen 2; active ARM q8pqb=1. Measured interleaved: oaob 41.072->38.696 (-2.376us/layer); q8prepqb old46.064->fused44.136 (-1.928us/layer =77.1us/step vs 248 forecast), below 5us/layer refuted_if and 200us gate; DROP kernel; keep oaob in earlier proof.
- dense row1 waves/48VGPR probe (waves1, proof dense-row1-waves 53ab6527): parity exact oa=0 ob=0 gu=0 qb=0 finite=1 barrier sync 0/341/0; card delta per layer: OAOB old41.087->new38.760 (-2.328 confirmed); GU G180 old14.320->new17.840 (+3.520 slower; simulator had predicted -0.673, REFUTED); q_b 48VGPR G240 old23.376->new22.784 (-0.592; simulator had -2.775). Total -0.601us/layer (probe FAIL under4.0); densewaves occupancy proof refuted/dropped; only OAOB pair remains worth handoff.
- UPDATE131 ver8a40 simulator cross-check (CPU, no cards): q_b base23.13 vs card23.38 exact; qb48 G240 19.43 vs card22.78 (+17% fast); GU base14.52 vs card14.32 exact, G180 13.70 vs card17.84 (+30% too fast wrong sign) -> card keeps GU G180 refuted. Cleaned unused q8prep/q8prepqb sources/manifest/gates/backend; backend syntax PASS, merge_gate rc0 (654a72e8).
- round55: removed refuted sgu_sdn/sdn6 symbols+dead ABI from dense_row1_pairs; strict PASS 50V/48S/4100LDS/6056text, compiler VERIFIED_1TO1 object sha 78f0b931b562500f67dd19836ea55febf288fd3018227f4c8c84e7bd98a58a7f; merge_gate rc0 5dcd8836. Dense one-row kernels at judge law; handoff OAOB needs clmega bit slot (all 32 bits used).
- round56: dense one-row vs plan.py law: q_b805/out_a669/out_b805/shared_down316/head272 us/card all at bytes/897+launch+unpack; trace dense_q5k_row1 2714us; kernel-only headroom ~150us <200 gate. Removed dead pair phase helpers (object unchanged sha78f0b9), merge_gate rc0 d5023e0d.

## 2026-12-25 round 57: cold-code task (UPDATE 133) — CPU table and forecast, NO BUILD (sum < 200 us)
Method: `clmega/work/traces/mega12-trace-p1200.tsv`, one-row arm0 blocks `(step,width=1)` steps 0..7, launches with `groups=ceil(gx/wx)*ceil(gy/wy)*ceil(gz/wz) <= 8`; counts = launches per step summed over the three ranks (658/step, same 12 names in all 8 steps); code bytes from `clmega/work/mod/m10/*.hsaco` ELF FUNC size; "between" = kernels since the previous same-name launch on the same card within a step (median count and sum of code bytes over repeats), shared 32 KB I-cache.
Forecast: private simulator copy `dsmoe/work/simlocal` from irongate/sim; `fetch=245` vs `0`, card.launch with trace kernargs/geometry/lds segment (empty memory as engine.py). Local-only decoder additions: v_cmp_class_f64 treated as zero-data compare for state_prepare, `ds_cmpst_rtn_b32` unsupported remains for csa_m6_union (m6 only); p2p_wait supplied flag page with epoch so it exits (loss 1.562 us/launch); state_prepare loss 1.0425 us/launch m1, 0.39 m6.
All-card fetch245 loss per step: m1 382.83 us, m6 330.29 us (csa_m6_union omitted).
Table sorted by count x loss/step (all 3 cards, one row):
| kernel | cnt/step | groups | codeB | between med n / B | cases | fetch245 loss/step us | per launch us |
|---|---:|---|---:|---:|---:|---:|---:|
| vj_ds41_iq1m_p2p_wait_m6 | 182.00 | 1 | 776 | 5 / 16,732 | 64 | 284.34 | 1.562 |
| vj_ds41_iq1m_state_prepare | 40.00 | 1 | 3,888 | 14 / 52,636 | 14 | 41.70 | 1.043 |
| vj_ds41_iq1m_p2p_pub_m6 | 89.00 | 1 | 164 | 14 / 40,524 | 19 | 23.17 | 0.260 |
| vj_ds41_iq1m_idx_select_m6 | 8.00 | 1 | 4,788 | 65 / 239,760 | 2 | 14.07 | 1.759 |
| kfd_memcpy_u32 | 197.00 | 1,2,4,7,8 | 124 | 3 / 8,688 | 40 | 6.76 | 0.034 |
| vj_ds41_iq1m_gtt_pub_m6 | 120.00 | 6 | 436 | 14 / 40,904 | 14 | 3.72 | 0.031 |
| vj_ds41_iq1m_idx_q_prep_pack_m6 | 8.00 | 8 | 2,120 | 65 / 242,428 | 2 | 3.58 | 0.448 |
| vj_ds41_iq1m_compress_ikey_m6 | 1.00 | 1 | 1,980 | no repeat | 0 | 3.24 | 3.24 |
| vj_ds41_iq1m_engram_m6 | 2.00 | 4 | 2,136 | 213 / 775,796 | 1 | 1.04 | 0.52 |
| vj_ds41_iq1m_compress_kv_m6 | 4.00 | 1 | 3,992 | 97 / 355,768 | 1 | 0.46 | 0.12 |
| vj_ds41_iq1m_flow_begin_m6 | 3.00 | 1,5 | 572 | no repeat | 0 | 0.37 | 0.12 |
| vj_ds41_iq1m_collapse_m6 | 4.00 | 5 | 516 | 17 / 59,120 | 1 | 0.36 | 0.09 |
Example intervening sequence (most common): for state_prepare 14 launches / 52.6 KB between repeats: dense_q5k_row1,csa_m1,post_y_m6,mixpair_gu,kfd_memcpy,gu_row1_m6(q1_0),down_m6(iq1s),gtt_pub,mixpair_qa; for p2p_wait 5 / 16.7 KB: dense_q5k_row1,csa_m1,p2p_pub.
Critical path sum via `vj_step_crit` walk (6 fastest steps arm0, path occurrences x per-launch loss):
- one row: **87.99 us/step** (state_prepare 41.70, idx_select 14.07, p2p_wait 9.37, p2p_pub 9.80, idx_q_pack3.58, compress_ikey3.24, memcpy3.91, engram1.04, other<1). Largest single path: state_prepare.
- six rows: **69.93 us/step** (state_prepare15.21, gtt_pub28.03, p2p_wait10.67, idx_select5.32, compress_ikey4.40, p2p_pub3.08, memcpy2.65, other<2). csa_m6_union unsupported by simulator: code1,628 B (26 lines), 8 path launches/step -> upper bound ~30 us; total still ~100 us.
All-card totals are 382.8 us (m1) / 330.3 us (m6) but peers' p2p waits overlap; critical path sum 88 / ~70-100 us is below the 200 us build threshold. Per task: report only, **no switch built**; no card run.

## UPDATE135 correction (06:20): fetch=545 card memory vs fetch=100 level 2, ONE serial group only
One-group low launches only (groups==1, count/step all 3 cards): all-card fetch545-vs100 loss m1 709.29us, m6 537.34us (peer waits overlap). Per launch: p2p_wait 2.84us (182/step all cards), state_prepare 2.50us (40), p2p_pub 0.52us (89), idx_select 3.55us (8), kfd groups1 0.258us (44), compress_ikey 5.68us (1), compress_kv 0.255us (4); gtt_pub m6 0.26us (40); csa_m6_union unsupported in simulator (code 1628 B, path9, max ~60us).
Critical path sum (`vj_step_crit` walk, groups==1 launches on path):
- one row: **180.51 us/step** (state_prepare 99.82, idx_select 28.37, p2p_pub 19.82, p2p_wait 17.97, kfd_memcpy 7.78, compress_ikey 5.68, compress_kv 1.02, flow_begin 0.04). Below 200 by 19.5us.
- six rows: **36.05 us/step** (p2p_wait 22.32, gtt_pub 6.77, p2p_pub 6.10, flow_begin 0.34, csa_m6_union 0.00, kfd 0.26) + csa_m6_union upper bound ~60us -> still <200.
Wide launches (>1 group) contribute no fix per UPDATE135 (keep fetch 0). Sum below 200 -> **no switch built, no card run**.
