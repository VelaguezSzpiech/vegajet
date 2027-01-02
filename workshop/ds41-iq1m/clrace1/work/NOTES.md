# NOTES clrace1 (state 25 December, before the pause until 13:00)
## Is 6.67 ms reachable with unchanged numerics, all experts, today's files? No sign of it
- Bytes block after block 3.70 ms, evenly over three cards 2.88 ms (DERIVED, clmega/work/bytes_floor.py at 842 GB/s).
- Launches on the path: about 14 per layer x 40 x 3.1 us = 1.74 ms (DERIVED from mega14 trace, constant of UPDATE 120).
- Attention beyond its bytes 0.7 to 1.2 ms, host about 0.5 ms or more, head 0.15 ms (ESTIMATE). Sum about 6.8 to 7.3 ms, with every kernel at full card bandwidth, which no kernel here reaches (dense today 345-526 GB/s).
- With today's kernels: any order of work at most -434 us, work spread evenly without exchange 9.1 ms (DERIVED, dag.py; the 9.1 is clmega's, mega12).
- So 6.67 ms lies at or below the serial floor. It would need fewer dependent stages per layer AND nearly full bandwidth.
## Claim: card relief A+B (mega14 trace, an/what2.py, DERIVED, model 256 us below the measured step)
- A: router rows cut in two over cards 1 and 2: -115 (7.5 us each) / -146 (6.5 us) at 1,200, -90 / -118 at 16. Cut in THREE with card 0: -16 to +104, DROPPED.
- B: in the 8 selector layers cards 1 and 2 compute card 0's q_b rows: -149 at 1,200, 0 at 16. Not in the model: card 0 then needs a wait launch, about 3 us x 8.
- Both together were not modelled with halves; the sum of about 280 is an ESTIMATE, under it the 200 us rule leaves little room.
- clattn plans a faster router kernel: only one of the two gains counts (their INBOX note).
## Design (nothing built, src unchanged at b4ac66a8)
- Bits 41 (router halves) and 42 (q_b away): free in all lanes read at 11:45; recheck.
- A: bf16_row1_pub_m1 on card 2 with rows 192..383, logits + 768 B, second host flag in the same 64 B line (+32), counter ws[2].csa_status+16. Host polls both.
- B: second dense_q5k_row1 launch on cards 1, 2 (6,144 rows each, 880 B per row), gtt_pub_m6 into a PUBLIC|COHERENT buffer on card 0 (49,152 B new), flag slots 7 and 8, counter csa_status+24; card 0: p2p_wait_m6 on both, attention reads that buffer.
- Prebuilt launch lists: every new epoch needs its own patch pointer in FlowM6AqlEntry.
- Card memory ESTIMATE: card 1 +43 MB, card 2 +83 MB.
## Simulator 3d90b9a1ce3b, real weights (sim/cut2.log, sim/d_packed.json, 11:55)
- Router (layer 7) 384 rows 8.09 us, about half 6.61 with 60 groups (6.76 / 7.38 with 48 / 96); bits equal for cuts at 192 and 160. The card needs 10.9 us for the full router, so a half is about 8.9 there (ESTIMATE, scaled).
- q_b cut at 6,144 and 8,192 rows: bits equal with the packed weights (engine layout). The FAIL in cut.log and cut2.log came from my probe: raw file instead of the packed one. cut.log is void altogether (threads launched instead of groups).
- q_b 6,144 rows about 14.5 us (DERIVED: mean of five launches, full one taken as 23.0 from cldense).
- Model with these times and the 3 us wait launch (an/what3.py), 1,200 / 16 tokens: A -70 / -48 (scaled; -143 / -115 with the simulated 6.6), B -142 / 0, A+B -212 / -48 (up to -285 / -115).
## Next (from 13:00)
1. A+B is just at the 200 us rule before the measured history is applied. Run judge/lessons.credit first. B is the solid part, A is weak and overlaps with clattn's router kernel.
2. If the gate credits under 200: offer B to clmega as an arm of a combined run instead of an own card run.
3. Proof, commit, then build as designed above.

## 12-25, stopped by the reset of the user (one track at a time). State to resume from
Branch of clrace1/src on staging 9ddc48ad. Two switches, both off by default, both need r64 (bit 40, VJ_IQ_DENSE_R64=1):
- oaobchain (bit 46): O_A + O_B + the "attention done" flag of cards 1/2 in one launch. Kernel vj_ds41_iq1m_dense_r64_oaob.
- qshare (bit 47, VJ_IQ_QSHARE=8192,0): card 1 computes 8,192 of the 12,288 q_b rows of card 0; q_b of cards 1/2 replaces p2p_wait and reads its weights before the inputs arrive. Kernel vj_ds41_iq1m_dense_r64_qshare. The dry run fits at 31.37 GiB beside S302 (card 1 has the room); 4096,4096 does not fit (card 2).
MEASURED on a card: NOTHING. a1-e16 (exactness, 16 tokens) was refused or waiting for the combined run and never started.
Checked: CPU test test_iq_dense_r64 PASS (arguments, areas); simulator 3d90b9a1ce3b, real weights, random inputs: outputs bit-equal. The last register change (no spills) of oaob has no bit check yet.
ESTIMATE (simulator), O_A+O_B two launches -> one: card 0 31.15 -> 30.15 us, card 1 24.54 -> 20.61, card 2 31.37 -> 29.3 to 29.7. Runs scatter by 1 to 2 us, so card 0 is hardly a gain.
ESTIMATE, q_b of card 0 with 4,096 rows 10.04 us (12,288 rows: 16.7).
OPEN: time of card 1 from the arrival of the inputs to the last row. The simulator does not time s_sleep, and its clock register counts instructions, so all runs with a delay (qa, qb, d2, d3) say nothing about it. PCIe of the rows is not modelled either.
DERIVED on trace mega15e arm 3: oaobchain -93 to -173 us; both -415 to -575 us per step, with ASSUMED q_b savings of 8 to 10 / 2 to 4 / 11 to 13 us per card. Far below 1 ms.
r64 itself displaces experts; cldense's common layout p8 would remove that price, both kernels would have to be ported to it.
Loop: cycle 1 stands at PROVE, no proof written. Programs: b/c3 (commit 11c504f5) with mod/c2, script a1.sh.
