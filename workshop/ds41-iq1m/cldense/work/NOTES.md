# cldense: one-row Q5_K dense (2026-12-25)
- an/shapes.py: launches per card and shape with bytes. Today 345-526 GB/s against 842 (card 0: 4.80 ms in dense launches, floor 2.30 ms).
- r64/: new layout "r64" (same 176 bytes per block, 64 rows interleaved, header first, 5-bit pairs read as tiny FP16 by v_fma_mix) + kernel q5k_r64
  (one wave = 64 rows x 1 block, 64-lane groups, last wave of a row set adds the partial sums in the old order). Bit-equal in the simulator on real weights.
  mk.sh NAME FILE; sim.sh NAME MODE; all.sh NAME. edit1-3.py make the variants from r64.hip (b/c = load order, 2 = scalar activations ahead, t = parallel tail).

## 12-25, r64 wired (switch r64, bit 31; other lanes: take bit 33+ of clunlock's 64-bit mask at the merge)
- Load VJ_IQ_DENSE_R64=1, switch r64, S302 at 31.5 GiB (33.75 of 33.82 GB). Build b/c1, kernels mod/m14r, run run1.sh. CPU tests all pass, test_iq_dense_r64 is new.
- DERIVED (an/whatif.py, queue order of the mega12 trace): q_b -250, output_a -112, output_b -178, head -60, all -598 us of 12,053.
- Memory price (an/memcost.py, held-out routes, 295/267 us per missed expert): all copies +78..192 us at one row and +427..1,056 us at six rows without the draft model; with the draft model +188..403 and +1,055..2,426 us. So the second copy pays only for one-row decode without a draft.
- Six rows (sim6): q_b 46.4, output_b 46.4, output_a 41.2 us, not bit-equal (tree order differs). dsdense's lane layout is faster there.
- Way out: r64 as the ONLY copy during decode, converted on the card in place, strip by strip (64 rows), at the end of the prompt and back before the next one: about 1.2 GB per card, 2 passes, ESTIMATE 5-10 ms per change. Needs a bit-equal six-row kernel on r64 that is no slower than today's.
- clmega merged r64 as bit 40 (084bc31c). mega15-p1200 did not load (shared loader refuses 31.5 GiB). r64-p1200 used VJ_BATCH=0. LEARN stays open until mega15 has a time.
- In-place converter work/conv (simulator a890e46bd983): byte-exact both ways for q_b, output_a, output_b. DERIVED 5.8 ms to r64, 6.4 ms back per card, from the 842 GB/s floor; the simulated r64_mv (15.1 us for 21.6 MB = 1,430 GB/s) is faster than card memory can be, tell clrule. Open: wiring at the end of the prompt; six-row kernel on r64 (dsdense).

## Resume here (13:00)
- f3529107: head copy gone, 31.3 GiB, shared loading; build b/c2 done; dry run at 31.3 with clmega mod/m15 still to repeat (the first try had no binary).
- Six rows on r64 (work/m6): o_b bit-equal, 49.17 -> 46.38 us simulated, 51 % arithmetic: structure not good enough yet (3 waves per SIMD, activations in small loads). Results p2.*.txt (6 kinds); the 12-kind variant p1 spills 25 registers, not simulated. Then tune: more waves per SIMD, activations further ahead.
- In-place conversion: kernels byte-exact (work/conv). To wire: state Packed / r64 / Moving per card set; every reader (engine 522 and 1123, tile.hpp 466-487, runtime 1407-1515) asks for the layout it needs; Moving or a failed launch = every reader refuses; full check there-and-back against the originals over 120 tensors per card; next prompt after converting back; scratch 10,813,440 B per card.
- Trace for LEARN: in the same load as the next exactness run (clmega), not a run of its own.

## Layout p8, 25 December 14:10 (replaces r64)
- ONE layout for prompt, 1 row, 2-6 rows: ops/kernels/vj_ds41_iq1m_dense_p8.{hpp,hip}; prompt format VJ_TG_TYPE=1008 in tile_gemm.hip (modules *_p8). No conversion, no copy: VJ_IQ_DENSE_R64=2 packs at loading. =1 keeps the copy beside the packed matrices, switch bit 40, to compare in one load.
- Simulated (3d90b9a1ce3b), all bit-equal: six rows q_b 48.6 -> 31.7, O_A 41.5 -> 30.7, O_B 49.6 -> 37.0; one row 23.0 -> 17.0, 17.2 -> 14.7, 20.5 -> 17.0; prompt strips -1 to -2 %. DERIVED (an/whatif_p8.py): -1,502 us per six-row step, -502 one row, no experts lost.
- Card run: run2.sh NAME 16,1200 (copy, paired), run2.sh NAME 16,1200 place (in place; LOGITS lines must equal those of the first run). Proof dense-p8 allows two runs.
- Path without flow chain and tiles (frames, more than 6 rows) refuses in-place matrices.

## STATE 25 December 14:12 (user: p8 is stored ONCE, no second copy; lane pauses after this)
- ONE COMMAND, one-card test: `/srv/dev/projects/ds41-iq1m/cldense/work/p8card.sh p8-card1` (add --cpu instead of the name for a check without cards). Today's kernels against p8, q_b, O_A, O_B of card 0, real weights, one and six rows, 41 alternating pairs, times from the packet stamps, bits compared before and after. Log: cards/p8-card1.log, lines MEASURED and VERIFY.
- card_gate refused it at this time only because TRACK.md is at STABILITY; it can start once the track is RAW DECODE. The proof itself was not judged again after its text changed.
- The test compares six rows of q_b with the plain kernel, without the state mix that today's step folds into q_b (8 us per layer booked as ESTIMATE).
- Commit c57d66ec (branch iq1m/cldense), base f64b517d merged, address slide in. VJ_QUEUE_FLUSH (2df3186b, iq1m/clmega-idx) is NOT in: not yet in staging. Merge it and rebuild before three-card runs.
- Build b/p3 (= c57d66ec), kernels mod/p2, test program p8/card/p8card (source src/tools/iq_dense_p8_card.cpp).
- Switch: VJ_IQ_DENSE_P8=1 at loading, off by default. Bit 40 (r64) is gone. Replaces every older line here about VJ_IQ_DENSE_R64.
- Six unit tests rc=0. Not yet run on a card: anything of p8. Whole step afterwards: run2.sh NAME 16,1200 p8, against a second load with base (two loads, as no copy exists); run_check will not accept the base run under proof dense-p8 (no p8 line in its log).
