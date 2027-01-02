# HANDOVER 2026-12-25 14:15 (lane pq stopped by the coordinator, owner's priority is drafted decode; nothing of mine runs, NO card run was made)
Bit-exactness: the rebuild (proof src/proofs/pq-even-v10, branch hy41/pq) keeps FP32 but changes the order of sums across parts. It is NOT bit-equal to the old products; it is within relL2 1e-6 per layer list.
READY (CPU only)
- Builds /srv/dev-bulk/builds/hy41/pq/v10 (kernels + 3 probes, SHA256SUMS) and engine_pq (42 layers, three cards, VJ_VA_SLIDE in it). Address checks PASS: v10_cpu.log (layer and FFN lists, 32 to 256 rows, 28 PASS), engine dry runs 32/64/128 (build_engine.log), --ab also 256 and 512 rows.
- Values, SIMULATED with 3d90b9a1ce3b at 128 rows (v10_layer128.log): layer 2 relL2 8.94e-7, layer 1 relL2 6.66e-7, repeat gives the same bits.
- Engine: launches are cut behind the same exchange when stamps or dumps would fill the queue (the cause of eng3-b32). Not run on cards.
SPEED (nothing MEASURED for the new kernels)
- 5632 x 3072 x 64: old 379.5 us, one row per lane 237.4, two rows per lane 252.7, all SIMULATED. DO NOT use 237: it needs 2.64 lines of x per cycle, the best MEASURED is 2.4, so at least 261 us (DERIVED). The two-row form needs 1.24 lines and is the one that is built.
- Attention layer lists, 128 rows, v10: layer 2 2248 us, layer 1 1976 us SIMULATED. Old, MEASURED on card 0: 3163 and 3001 us, but the simulator underrates the old list: 2534 us for layer 2 (v9_layer128.log, same version). Compare 2534 -> 2248 (-11 %), not 3163 -> 2248.
- Proof forecast 2059 -> 1500 us per token without exchange (DERIVED; expert part assumed). The goal of 970 tok/s needs 1031 with exchange (397 DERIVED today), so this rebuild alone does not reach it; 256 or 512 rows and a smaller exchange are needed too.
MISSING
1. FFN list (experts, router, routed products) of v10: NEVER simulated, neither values nor time. Command: done/20.cmd (HV=1; may need more than 590 s). Base in the same version is missing as well.
2. pq/work/v10_sim.log (named in the proof) does not exist: join v10_5632.log, v10_layer128.log and the FFN log and make sure the version 3d90b9a1ce3b stands in it. Then `loop.py pq CPU pq-even-v10`.
3. Card test, only after the coordinator's clearance: step_pq.sh 0 NAME pq-even-v10 (64 and 128 rows, old beside new, RAS before and after), then card 2, then step_engine_pq.sh (three cards). Both scripts are UNTRIED.
24 BITS, parked: switch and data kept (/srv/ai/work/hy41-pq/nudge). Rule of eight nudges, text code: seven of eight done, largest differences n1..n7 = 0.2609, 0, 0.0028, 0.2609, 0, 0.9327, 0.0044; 24 bits 0.0767, no best token changed on code. UNDECIDED: depending on n8 the ratio is 0.58 to 21 (limit 3). Finish: TEXTS=code THREADS=3 ./nudge.sh run n8; python3 -B nudge8.py code p3. The n8 folder is incomplete, overwrite it.
long_b position 15: best token 1143 -> 1404. Gap in the reference 0.0695 (13.1829 against 13.1134), not an exact tie; the one-bit nudge n0 flips it to the same token. Coordinator decides. 20 and 16 bits closed (LEARNED.tsv).

# Lane pq: 8/16-bit and even prefill products (branch hy41/pq)
Goal 1500 prompt tokens/s. MEASURED 128 rows: 2101 us per token without exchange = 476/s; FP32 floor of the present layout 797 us = 1255/s (DERIVED, work/gaps128.log).
Gaps, us per token: Q8 products 419, experts 399, sites 130, values 113, router 102, score 60.
Next: simulate the even stream kernels and the site join, remove SGPR spills, whole-model nudge run (work/nudge.sh, nudge_report.py).

## State 2026-12-25 13:55
Goal of the race: about 970 tok/s MEASURED on 42 layers and three cards. Proof: src/proofs/pq-even-v10 (iron rule PROVED, loop.py PROVE noted). Next loop step: CPU, then CARD.
Running: queue.sh (q/*.cmd; v10_layer128, then v10_ffn128), build_engine.log (engine_pq with cache kernels, r2, address slide, windows of the queue), nudge8_run.log (n1 to n8 on text code, 24 bits judged at the end by nudge8.py).
Then: cat the simulation logs into v10_sim.log, dry checks into v10_cpu.log, `loop.py pq CPU pq-even-v10`, `step_pq.sh 0 NAME pq-even-v10` (one job, card 0; card 2 afterwards). SHA256SUMS in the build folder is checked first.
After that READY report for step_engine_pq.sh (three cards: exact128, then speed with old and even repeats in one load).
Engine: launches of a batch are cut behind the same exchange when stamps or dumps would fill the queue (lane prefill failed on that, eng3-b32).
