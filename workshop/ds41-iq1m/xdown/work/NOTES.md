# xdown NOTES (Round 16, DeepSeek stand-in for Neon)

## Branch / HEAD state
- Branch `iq1m/xdown` at **`ab74c676`** on top of `07a314d4` (prototype) and main `26c75802`.
  - `07a314d4` Opt-in IQ1_S Q8_1 on-the-fly v_dot4_i32_i8 prototype (GU + Down, default OFF) — `Proof: xdown-iq1s-q8-dot4-v1`.
  - `ab74c676` Records measured v2 speed + accuracy status in `src/proofs/xdown-iq1s-q8-dot4-v1/PROOF.md` (proof-only commit; `gate/merge_gate.py` PASS, skips it).
- `git -C src status` clean. Default path is untouched exact FP32 (`VJ_IQ1S_Q8_DOT4` unset); switch accepts `1|all`, `gu`, `down` and fails closed under `--no-fallback`.
- +New files are all in scratch `work/` (not committed): `eng/hs` (97 objects + SHA256SUMS built from this branch via `buildmod_x.py`), `eng/hs_gu88` (same with candidate per-8 GU q8 object), `work/step_q8_v2/iq` (engine tool from this branch), `work/q8_quality` (real-model quality tool), `work/cand/*` trial objects.

## Round 16 measured results
1. **Q8 v2 probe (Card 1, 150 ms rests, `cards/q8-dot4-v2-ab2.log`, also reproduced in `cand-slc-1`, `cand-gu88-1`, `cand-nosb-pb-noact`):**
   - Down m=1 6 slots: `v11 = 33.2-35.2 us` -> `q8 = 23.2-25.7 us` (~1.35x). Down 22x36: `v11 = 142.4-143.1` -> `q8(G=120) = 100.2-100.6 us` (1.43x, -42.7 us/layer).
   - GU m=1 6 slots: `gu_row1 = 40.4-40.7 us`, `gu_s1 = 56.6-58.9` -> `gu_q8(rpg=26) = 31.0-33.3 us` (~1.3x vs row1). GU 22x36: `gu_m6 = 349.2-349.5` -> `gu_q8(rpg=48) = 135.7-136.0 us` (2.57x, -213.5 us/layer).
   - Cold-interleaved pair (GU+Down back-to-back): base 74.9 -> both q8 50.5-52.7 us (1.48x).
   - Accuracy vs FP32 GPU on probe heavy-tail x: Down `relL2 = 3.09e-3..3.37e-3` PASS; GU (Q8_16 v2) `relL2 = 1.41e-2..1.48e-2` -> probe OVERALL_VERIFY = FAIL only because the v1 probe's hard 1.2e-2 limit (v1 Q8_8 was 1.01e-2). CPU checks with realistic unclamped weights confirm ~1% expected Q8_16 dot error (old CPU test's 1.63e-3 was masked by SwiGLU clamp=7).
2. **Real-model baseline measured with `q8_quality` (S IQ1_S, `test-code.in`, N=1000 -> 999 transitions, flow 6-row verify tiles vs exact M1 reference, `cards/q8qual-on2.log`, `cards/q8qual-down.log`):**
   - Both `VJ_IQ1S_Q8_DOT4=1` and `=down` gave bit-identical stats: top-1 agree 965/999 = 96.60% (34 mismatches), NLL delta -0.001231 nats/token, **KL(ref||cand) mean 2.996e-3**, logit relL2 mean 4.95e-2, `q8_quality PASS`, `evicted_ms=0`, peak junction 76C.
   - **These are NOT Q8 quality**: the switch was inactive (wiring gap below); this is the exact flow-vs-M1 E4M3 window-rounding baseline.
3. **Per-8-scale GU candidate "gu88"** (`work/cand/gu88.hip`, same symbol/ABI, 58 VGPR, 20544 B LDS, 0 spill, `__launch_bounds__(kThreads,4)`):
   - Probe `cards/cand-gu88-1.log`: **ALL 7 VERIFY PASS**: gu_rel 1.006e-2..1.052e-2, dn_rel 3.10e-3..3.37e-3, e2e 1.05e-2..1.10e-2 (OVERALL PASS).
   - Speed cost: m=1 GU 44.06 us (**slower than exact gu_row1 40.55 at m=1**), 22x36 GU 158.31 us (vs v2 135.7, exact 349.5), m=6 one-row 243.6 (vs v2 167). HFS m>=2 still 2.2x faster than exact. Not committed; candidate only.
   - `eng/hs_gu88` is prepared for a real-model quality run of gu88+down (job `q8qual-gu88` queued; also `q8qual-down` for Down-only).
4. **Exact-FP32 Down v11 experiments (all rejected, no commit):**
   - `down_v11_slc` (weight-field loads with aux=2 / slc): 22x36 142.39 vs 143.10 baseline, no gain -> drop.
   - `down_v11_nosb` (removed all `sched_barrier(0)`; 39 VGPR, 88 waitcnt): 22x36 149.02 (+4%) -> slower -> drop.
   - `pairboth` hoisting fS fields before FMAs: spills 16 B scratch/3 spills at 40 VGPR; `pseq` sequential pair x load also spills -> drop.
   - `__launch_bounds__(256,7/8)` forcing 36/32 VGPR: spills 4/9 VGPR -> drop.
   - v11 ISA (22x36 3-block, per-block bodies): triple(3 tok) 123 instrs (48 v_fma_mix + 6 v_fmac, 6 LDS, 12 VMEM, 11 waitcnt), pair 101, single 76. Dynamic ~7.9M wave-instr/layer = ~76 us issue floor; measured 143 us indicates waits/LDS latency. No exact restructure found that keeps 40 VGPR/6 waves without spilling.

## Open / next
- Check `cards/q8qual-down.log` and `cards/q8qual-gu88.log` when the queued runs complete (results also go in TRIALS.md): down-only vs gu88+down quality on the same 999 tokens.
- If gu88 quality is much better than v2 at 22x36, consider committing gu88 as the Q8 GU source (flow must choose exact row1 at m=1 since gu88 m=1 is 44 us > 40.5) with `Proof:` update; otherwise keep v2 (it is the faster prototype).
- Full 6,396-token teacher-forced check (4 domains) and owner approval are still required before any Q8 adoption; coordinator/owner run the final check.
- Exact Down m=1/6-row: QC floor documented; Q8 prototype is the only large lever found. Exact v11 stays default.
- Do not repeat: slc cache hint on weight loads, removing sched_barrier, forcing >6 waves, pair-field hoisting without freeing registers.

## Reusable scratch tools
- `work/buildmod_x.py hs` -> rebuilds all manifest modules from `src` into `work/eng/hs` (2 workers, gated, writes SHA256SUMS + copies vj_kfd_base). `eng/hs_gu88` is a hardlink copy with the gu88 q8 GU object swapped.
- `work/q8_quality SHARD1 PLACEMENT MODDIR INPUT N`: pass0 exact M1 logits, pass1 flow 6-row verify tiles (needs `VJ_IQ_VERIFY_FLOW=1`, `VJ_IQ1S_Q8_DOT4` optional), prints top1/NLL/KL/relL2 over N-1 transitions. Requires SHA256SUMS complete in MODDIR; card memory check requires >=40 GiB MemAvailable at card.sh time.
- `work/step_q8_v2/iq`: `iq_prefill_decode --no-fallback --verify-sweep` built from this branch.
- `work/run_q8qual_arm.sh NAME Q8VAL MODDIR` queues one quality run via card.sh.
- `work/cand/{slc,nosb,...}` dirs have ready SHA256SUMS for q8_dot4_probe single-condition runs (note: multiple probe invocations in one card.sh lease fail after the first with "GPU 0 has 1.4 GiB" - run one probe per card.sh call).

## IMPORTANT correction (round 16 late)
- Q8 switch in FlowM6Dispatch::enqueue_rank_routed is dead on the active flow-verify FFN path (M6Verify::ffn_flow_m6 -> M6FfnStep::enqueue_routed_mode). `VJ_IQ1S_Q8_DOT4=1` and `=down` gave bit-identical logits; those stats (top1 965/999, KL 2.996e-3, relL2 4.95e-2) are the exact flow-vs-M1 window-rounding baseline, NOT Q8.
- Patch to wire Q8 into the active path: `work/q8_wiring_active_path.patch` (astra's core/ds41_iq1m_m6_step.hpp + core/ds41_iq1m_prefill_m6.hpp; launch block 320/768 behind the same default-off switch). Sent to astra/flow/main INBOX. Locally applied to src for the rebuild of work/q8_quality, then must be reverted in src before round end (src diff now has these 2 files; do NOT commit them in xdown lane).
- With the patch, queued runs: q8qual-wired-on (both), q8qual-wired-down (Down only), q8qual-gu88 (eng/hs_gu88 + both; it will load the rebuilt wired q8_quality binary). Check their logs after they run; then `git -C src checkout -- core/ds41_iq1m_m6_step.hpp core/ds41_iq1m_prefill_m6.hpp` to drop the local patch (keep work/q8_wiring_active_path.patch).
