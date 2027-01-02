# Critical path | raw M=1 | offline follow-up

**First trial: network router. Second: direct expert table reads.** No new device measurements, no engine edits. Target the actual expert selection algorithm rather than shaving more bytes from router storage. Archive patches are alternatives for different sources, not a stack.

## Prioritization

Wave 10 historical Hy4 TP3, 9 prompt tokens, no speculation. cp.py validates the two shape snapshots at steps 1 and 9 on all three ranks. Only rank 0 has dispatch timings. IQ16 gate/up plus activation 4.411 ms, IQ22 down 3.379–3.386 ms. Standalone IQ totals 7.790–7.797 ms across 82 launches. These are dispatch durations, **not** host launch overhead. Rank-zero MLA 12.92–13.68 ms and FFN 12.29–12.31 ms are enclosing kernels, not individual opportunities. Router device bucket inside FFN 2.472–2.478 ms across 41 sites. Do not add a child to its parent, sum ranks or mix profiled steps with unprofiled throughput. trace.json includes a half-cost arithmetic sensitivity (~5.13 ms) only, not a forecast or wall saving. Profiling times come from an instrumented run, not a certified baseline. The trace does not establish overlap or cross-rank wait cost.

Unfocused samples: Norm/HC/Q 5.204–5.226 ms (important but shared and not yet isolated), ArTile 2.347–2.371 ms; ActMul 0.131 ms. ops/kernels/vj_vm_desc.hpp:21–41 explains focus remapping. The next discriminator for HC is opcode-isolated profiling before another fusion. No device profiling authorized.

## Candidate 1

network.hpp implements 4 independent groups of 128, each held as 2 values per lane. Sort 64 ascending and 64 descending by score with lower original expert ID winning ties. Keep the better half of the bitonic sequence, merge, publish 16 per group, sort 64 finalists and take 16. A discarded element already has at least 16 better keys in its group. Bias only affects selection; sum the original probabilities in original winning order. Only one-row, 512-expert, normalized biased sigmoid top-16 with 256 threads; fallback otherwise. Finite logits and bias assumed. Test oversized, nonfinite and unnormalized cases separately before production.

Wave 10 trials/opt-wave10/vj_universal_vm.hip:356–450 used 16×6 exchange rounds for each of two stages. Here the two parallel halves take 21 stages, then one local comparison, 6 merge stages and 21 final stages. The 48 rounds are dependency depth, not instruction count. Two parallel streams, branches, probability broadcasts, larger code and occupancy can offset the gain. Current 846b9c5b95e9d42178bef89997df4598768b4901 uses a different 16-pass workgroup implementation, not 192 rounds. Its router helper grows 4,696→6,708 bytes; historical helper 4,236→6,244. Both FFN kernels grow 52→54 VGPR. This risk makes direct A/B essential.

## Candidate 2

On the archived strict Wave 8 and fast Wave 9 IQ sources, directly read each lane’s four bytes at offset 0 or 4 instead of fetching the whole entry on even lanes and forwarding its high half. Unchanged table, weights and arithmetic. May cost extra LDS bank conflicts. audit.log uses full ELF symbol ranges; use it rather than the partial first-endpgm counters in flags.jsonl. Strict IQ16 pair-swap sites 4→1, fast IQ16 4→1, fast IQ22 2→0. No claim that all static sites execute. Fast retains the parent’s approximate arithmetic and is not promoted to strict.

## Qualification boundary

Original builds without project flags failed gates, including spills in controls. Restored -fuse-cuid=none -mllvm -disable-machine-licm per CMakeLists.txt:200–206,239–243 and cmake/lanes/vm_moe_iq.cmake:5. All 4 controls and 4 variants then passed the archived vj_hsaco_gate, including existing IQ waivers. audit.py checks that the Wave 8, Wave 10 IQ (Wave 9 source) and Wave 10 VM control binaries reproduce archive bytes exactly. Not a complete project judge or device pass. CPU network simulation uses the same comparators and emulates shuffles by snapshot, not GPU code execution. IQ test exhausts table halves and signed nibbles, not entire expert GEMVs.

For later authorized work: in an isolated vj_loop sidecar use qualified_flags_router_new.diff against ops/kernels plus network.hpp alongside the VM source. Test bench_op_vm_ops router_sigmoid_512k16_norm and unchanged unnormalized fallback (tests/bench_op_vm_ops.cpp:170–188), not the separate router benchmark. Require native bitwise logits/IDs/weights and raw matched flanking trials. The other three patches are historical only. Standalone bench_op_moe_iq does not cover fused gate/up; extend that test before accepting the IQ result. No launch script or permission to run is included.

## Reproduce offline

Requires the original trial directory, headers, GGUF, saved p00–p03 CPU logits and bias, NumPy, g++, binutils and TheRock 7.12. Override VJ_TRIALS, HY4_DIR, ACTS, VJ_ROCM, DEV_PROJECTS as needed. Run from the extracted directory with assertions enabled:

```sh
set -eu
python3 -B -m unittest -v
python3 -B cp.py > trace-replay.json
cmp trace.json trace-replay.json
python3 -B verify.py > verify-replay.log
cmp verify.log verify-replay.log
python3 -B build.py > flags.jsonl
python3 -B -c 'from build import *; [build("wave10",T/"opt-wave10/vj_universal_vm.hip",T/"opt-wave3/src","vm",v) for v in (False,True)]' > wave10.jsonl
python3 -B audit.py
```

## Compendium entries
- **PW-CP1 · Exact network router (CPU + compiled)** — 7,872 saved logit/bias cases, ordered top-16 IDs and normalized weights bit-identical to CPU reference. Wave 10 comparison: 192 serial wave exchange rounds → 48 plus local pair compare, not a 4× timing. FFN 52→54 VGPR. [tests](verify.log)
- **PW-CP2 · Direct IQ half-grid reads (CPU + compiled)** — 40,960 signed quartets matched. Strict IQ16 8,972→8,884 bytes; fast IQ16 9,532→9,460 and IQ22 7,040→6,936. Same VGPR counts. No strict IQ22 improvement claimed. [ISA](audit.log)
- **DE-CP1 · Local shortlist below k without a bound** — keeping 15 per group lost a required ID under ties. Retain 16 or prove a tighter bound. [control](verify.log)
- **DE-CP2 · Focused ActMul attribution** — Wave 10 folds other opcodes into bucket 5 while focused. All three unfocused readings were 0.131 ms. Do not budget 5+ ms for this multiply. [trace](trace.json)