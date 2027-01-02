# NOTES mtp3 (newest first)
## 2026-12-25 11:50 PAUSE (BUDGET.md, until 13:00). Nothing measured or simulated yet, no card run
- Branch hy41/mtp3 = draft2 state + hy41/synth ffb1502c + hy41/ffn-rows 31965e88 (merged, one conflict in hsaco_gates.txt, both sides kept).
- ANGLE: "rm", k rows in one launch with the UNCHANGED bodies of the live one-row kernels. Grid x = rows, y = groups of the one-row launch, so rows of one
  tile start next to each other and should share the weights through the L2 (HYPOTHESIS, the simulation decides). Synth's site4_rows works the same way.
  Row buffers lie `row` bytes apart; k is the grid (the core also has it in a.pad). core/hy41_rm.hpp, ops/kernels/vj_hy41_rm.hip: rm_in4, rm_qk, rm_core, rm_val.
  Compiled: strict gate PASS, 38 to 61 registers, no spills. Bits NOT checked. rm_core: a pool closed by several rows of one launch is closed by the last group (counter `closed`).
  Changed for it: beside.hip (store_role with a hook), lin.hip (lin_in with a row distance), q8s_attn.hip (entries can be left out). Same objects for the live kernels NOT checked.
- RUNNING ALONE: build of tools/hy41_rm_probe.cpp (work/rm/probe.sh, waits for a light slot), then work/rm/sim.sh -> sim-all.log, sim-LAYER-POS.log/.json. Look for BITS EQUAL and PASS rm.
- NEXT: 1 read the simulation; 2 account of one round (start: ffn/work/verify/launches.py and chain.py; base now 7837.5 us per new token, real26a MEASURED; gu64 stays OFF, fails the accuracy rule on one text);
  3 loop program with "verify = k plain steps": tests accept, roll back, Engram rows, accepted lengths on real text; it is slower than plain, no speed claim; 4 replace the plain launches by k-row ones.
- Others have: sites with rows (synth, CPU proved), gate/up rows (balance, needs the gu64 layout, so blocked while gu64 is off), out / ffn_out / down rows (ffn, MEASURED alone in rows1, rows2). Missing: choice of 16 per row, list of distinct experts, Engram, head.
