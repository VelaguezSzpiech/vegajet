# WO-B split — gfx906, offline only

`VJ_DS41_WOB_MEGA_SPLIT=1` selects two dispatches on the scalar SOL TP3 overlap path (`VJ_DS41_RAW_WOB_AR_OVERLAP=1`, promoted default). Split is off by default, overrides MEGA_FUSE, and rejects T64. Install `vj_ds41_wob_mega_split.hsaco` in the resolved kernel directory after applying the patch.

1. **160 × 256**: 32 rows/WG, four contiguous 16-byte stores per destination. Every WG drains and system-fences before its local acq_rel increment. Only arrival four resets and calls `leader_publish` (second system fence). Exactly 40 tiles, unchanged double-buffered FP16 wire.
2. **92 × 256**: 40 tile owners acquire and update H/collapse. The bounded SOL barrier counts those 40 writers; 52 groups wait without incrementing. Afterwards 24 mix and 68 two-expert router groups run independently, with 256 float4s of router input in LDS. Last arrivals finish Sinkhorn and Top-6. This retains one H barrier to avoid a third packet and intermediate projection buffer.

## Checks

`fast_compile_gate.py --json --max-vgpr 40` and `vj_strict_gate.py --max-vgpr 40 --src vj_ds41_wob_mega_split.hip --kernarg-map kernargs.map` passed. ELF `.text` including alignment: **13,960 B**. Zero scratch, spills, MUL32, BFE64, flat accesses and hazards in both entries. ISA shows three `global_store_dwordx4 ... glc slc` sites and system invalidations. Diagnostic low x4/wait flags remain (0.615 / 0.340).

| Entry | VGPR | SGPR | LDS B | Code B | Hidden block offset |
|---|---:|---:|---:|---:|---:|
| push_160 | 32 | 36 | 2768 | 2964 | 112 |
| recv_hc_router | 40 | 58 | 4632 | 10888 | 272 |

`vm_engine.cpp.diff`: **core/vm_engine.cpp +38 −9** against checkout edbb815. Adds toggle/conflict check, 160 zeroed sequence-scratch bytes, producer/receiver bindings, producer SYSTEM classification and one conditional object load. Moves router validation before the split return. Existing producer epoch VA, receiver by-value mirrors, direct kernargs and single collective accounting remain. `git apply --check`, patched C++20 syntax check and repository privacy audit passed.

CPU: `g++ -std=c++20 -O2 -ffp-contract=off -I../repo -I../repo/include -I../repo/ops/kernels oracle.cpp -o oracle && ./oracle`. Bitwise CPU replay passed for 2048, 3072 and 4096 on every rank plus 3072/2048/3072. Uses baseline project<512> lane math and CPU HC/router references; checks shuffled writers, both banks, all destinations, H, mix/Sinkhorn, RMS, all 136 logits and Top-6 including ties. `./oracle corrupt` rejected a one-bit wire error (exit 1).

No GPU run. CPU replay does not establish hardware coherence, GPU bit parity, token parity or the 42–48 µs target. Measure the two packets together, including the H wait and last-writer tails.
