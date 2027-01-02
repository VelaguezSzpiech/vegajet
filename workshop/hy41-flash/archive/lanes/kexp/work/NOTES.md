# kexp: Round 1 active. Since 00:11 IQ4_XS + IQ3_S only, GU and down. dsexp owns 16/18/22. ffn owns switching/fusion, q8 dense.
## 00:32 current state — OPEN, no jobs pending
- Step4 supersedes step3: synthetic 12.30 ms, 81.3 tok/s, 2286 us expert total vs target 808. Equal-input card checks PASS 2439 parts (0..5 and 1000..1002); random-weight output drift also happens on a plain one-bit nudge. Both VRAM flags now mandatory, no off control. No whole-step result yet with new grids.
- pair8 card 2 PASS, 41 alternating repeats per arm, bit equal. REJECT planes, keep 03967acb unit-major with IQ4_XS GU gps=18, down groups=60; IQ3_S GU gps=45, down groups=120, AHEAD=1. Sent ffn/synth/attn the switch expert_grids, changes to both grid and q/rem. DERIVED 188.29 us isolated; bundle only. See TRIALS.md. Do not retry plane or standalone grid tests. No 256-role timing yet. Static issue model in price_isa.py: next structural idea must reduce IQ3_S instructions and bundle IQ4_XS; no standalone claim under 200 us. Check next TARGETS.md after synth integrates. All card and compile jobs ended. No DONE while OPEN.
## 00:19 new IronGate loop — read prompt.txt end, newest INBOX, COMMON.md, TARGETS.md
- OPEN: step3 ffn+dense provisional short 2855 us all experts vs target 808 (1000+ 2803); large whole-output mismatches unresolved by synth. CPU or isolated success isn't a step gain. Don't write DONE. Fused role API 162bb33e, see proofs/hy41-compact/ROLE.md. Sent to flow/ffn/attn/synth. Strict 256-lane IQ4 strided fixture r60gate.log: 47 VGPR, no spills, 2600/2532 B text, 2608/5248 B LDS. Real replay r60real.log <=2.24e-7. 256 single-tile r256gate.log and r256cpu.log all PASS. The work/rolebuild.log native run incorrectly defined READONLY via shell glob (compact.sh corrected), ignore those numbers. No 256 role GPU run.
- pack_6 withdrawn by coordinator (73us <200); explained. Never run pack7.sh on its own. No jobs for small formats here now. New decision hy41-expert-pair baseline 368/180 groups vs aligned primary planes at new grids, 223.92us DERIVED including old 72.95, not additive. e252aa4d proof, 87bafd0b paired harness, 04f062ff updates older proofs for step3 critical path. Frozen hs/c1 ro1 from 03967acb, hs/p1 rop1 from bb3ac91b. Each tested separately on emulator with real weights and guards. New CLI probe8 --pair-cpu or --pair-gpu B/hs requires VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=B/hs/base/vj_kfd_base.hsaco. KFD caches VJ_CODE_VRAM at first module: no 0/1 toggle within process, asked core. All arms in one process, code in VRAM only, no claim for it. Never reuse this proof after the decision. CPU log via bash paircheck.sh >pair_cpu.log PASS. card_gate PASS, pair8 already run. Earlier proofs use block expert_gate/up as measured in the fused path, gate now checks the critical path.
## 03967acb (Dec 24, 23:57) — pack_5 PASS, sent to ffn, synth, attn
- Read TRIALS.md. 18 IQ3_XXS GU/down, 22 IQ2_S GU, 16 IQ2_XXS GU: same packing API, stride and row1 arguments as 21,23. Must use packed GU only where gf == uf, mixed layer 15 remains dsexp. Symbols match dsexp but ABI and data are incompatible: load only one per shape. Each uniform expert still takes exactly file bytes. Sent MEASURED IQ3_XXS GU 27.71 us and down 16.94 us to ffn, synth, attn. Prioritize switching 18 on, keep dsexp for 22. Merge gate PASS. Forecast in proofs/hy41-compact/.
- work/compact.sh compiled c1 and ro1 for all 8 shapes under light.sh. gate5.log 16 strict PASS. cpu5.sh under light.sh, build5light.log from ../../light.sh ./probe.sh hy41_exp_probe probe5 (refresh gates.py before compile), layout5.log under light.sh bash ../src/tools/hy41_exp_layout_check.sh. preflight5.sh PASS. CPU replay b492345d (bash real7.sh), 18 real experts per shape at x=1e-5 passed. Card logs name HEAD at completion not build; pack_5 used 03967acb. No work on Q8.
- bb3ac91b p1/rop1: same code with VJ_HY_PLANES, requires pack_exp_plane and kExpPlaneAbi. Primary stream 64-byte aligned. CPU6, strict gate and probe6 PASS, pack_6 cancelled (see above). Dictionary for IQ2_S b5530caf CPU and gate PASS; handed to dsexp.

## Prior lane status (historical)
## State
| kernel | card (MEASURED, pack_3.log) | correct |
|---|---|---|
| head BF16, 40320 rows (arm h1) | 281 us at 480 groups, 105 % of the 840 GB/s floor | card, 1.1e-7 |
| first_sh: shared gate/up + routed_down + router share (arm m1) | 13.5 us at 180 groups, 63 % | card, 1.2e-7 |
| ffn_in_r: the same with the whole router | 21.7 us at 120 groups, 80 % | card, 1.1e-7 |
| router F32 alone | 11.2 us at 120 groups, 67 % | card, 1.2e-7 |
| gate/up IQ4_XS, 16 experts | 24.9 us at 256 to 304 groups, 64 % | card, 2.5e-7 |
| down IQ4_XS, gate/up and down IQ3_S | never run on a card | emulator <= 2.6e-7 |
All with arguments in host memory; VJ_VRAM_KERNARG=1 took 2 to 4 us off the dense launches.
## How to switch it on (ffn, synth)
- Head: ops/kernels/vj_hy41_q8_row1.hip with -DVJ_HY_FMTS=2 -DVJ_HY_VGPR=48 -DVJ_HY_NAME=<name> (NB 12, look-ahead defaults). Weights as in the file.
  Arguments: q8_plan({{rows, 1, kQ8Store, kFmtBf16, w, x, y}}, 12, 480, args, used); launch `used` groups of 192 threads. Card 0 needs >= 480 groups (84 rows per group at most).
- first_sh / ffn_in_r: same file with -DVJ_HY_FMTS=5 -DVJ_HY_VGPR=48. Shared gate and up interleaved by row (kJoinShared), mode kQ8SwiGlu, rows = gate + up rows; then routed_down (Q8), router (kFmtF32).
  The F32/BF16 load order changed (dense_off has the step p, dense_x_chunk): take the .hip and vj_hy41_q8_abi.hpp together. Weight bytes in memory did not change.
- Lane math found that the router is BF16 bit for bit: load it as BF16, use kFmtBf16 and VJ_HY_FMTS=3. Not built or tested here.
- Experts: vj_hy41_exp_row1.hip, -DVJ_HY_FMT=23|21 -DVJ_HY_DOWN=0|1 -DVJ_HY_AHEAD=1 -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_{gu,down}_row1_{iq4xs,iq3s}. Weights through pack_exp_unit (after dc764d88: nibble order).
  gate/up: 16 x 16..32 groups of 192 threads; down: 48 or more groups of 512 threads. At most 32 rows per group.
- Set VJ_VRAM_KERNARG=1. New names go into ops/kernels/hsaco_gates.txt. Limit is 48 registers.
## Open for ffn (nothing of it has run)
- work/pack4.sh is a ready card job: all four expert kernels (look-ahead 1, 2, read only), arguments on the card, activations times 1e-3, 1e-5, 30.
  Why the scales: activations are split into two FP16 parts. If the card flushes FP16 subnormals in v_dot2_f32_f16, small activations lose accuracy; the emulator cannot show it. The code descriptors I read keep denormals on.
- Packing (vj_hy41_exp_abi.hpp) and decoding (struct Lane) are separate from the products, so lane math's new encoding can replace both.
- Real blocks have not been tested, only random ones (IQ4_XS scales were subnormal there, as in the real weights).
## Scripts in work/
hs.sh one kernel, e1.sh and e4.sh experts, b3.sh dense/head, probe.sh, gates.py, emu.sh. Tests: tests/test_hy41_row1_emu.cpp, tools/hy41_exp_layout_check.sh. Trials: TRIALS.md.
