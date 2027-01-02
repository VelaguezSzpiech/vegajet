# CSA → packed WoA split (gfx906, offline)

**Gate and CPU parity passed.** No GPU execution, timing, bandwidth or token-parity result. `VJ_ALLOW_GPU=0`; checkout unchanged. Reproduce with `bash check.sh` from this directory.

| Entry | WGs | VGPR / SGPR | LDS B | code B | x4/wait |
|---|---:|---:|---:|---:|---:|
| `vj_ds41_csa_pack1wg` | local heads | 39 / 50 | 12,416 | 5,552 | 0.25 |
| `vj_ds41_woa_q8_stream` | 128 × groups | 34 / 20 | 5,120 | 1,580 | 1.75 |

ELF `.text` **7,212 B** including alignment. Wave64, explicit kernargs 128 / 48 B; both layouts checked against existing ELFs. Zero scratch, spills, FLAT, vector MUL32, `s_bfe_i64`, atomics or reported hazards. `gate.json` reports the lower of both ratios; the 1.5 target applies to WoA (7 x4 loads / 4 vmcnt0 waits). Both ratios trigger the tool's advisory 2.5 threshold.

The W64-derived producer keeps four ordered chains in one WG, merges in LDS and packs after BF16 pre-round, inverse RoPE and final BF16 rounding. It writes only the compact image at `a.os` on success, not `a.oq` or global planes. Distinct producers clear foreign slots. Both packets have the AQL barrier bit set, so WoA cannot overwrite aliased Q early. No producer fences, tickets or mailboxes. WoA stages 5,120 B once per WG, then computes two rows/wave, eight/WG. WoA grids: 384/512/384 WGs for 22/21/21; 384/256/384 for 24/16/24.

## Integration

- `vm_engine.cpp.diff`: `core/vm_engine.cpp` **+33 −8**. Load the object under raw SOL v2 only when `VJ_DS41_CSA_WOA_SPLIT=1`; enable TP3 replay context tracking independently of the old fuse switch. Split takes precedence for matched SOL CSA + raw WoA through pos 512. Retain live CSA args; redirect copied WoA `x` to `os`, flatten grid Y. Default path unchanged.
- `registration.diff`: `cmake/hsaco_manifest.cmake` **+1**, `ops/kernels/hsaco_gates.txt` **+2**. Copy the HIP file to `ops/kernels/`, apply both patches, reconfigure and rebuild the host/gate table and object. The old gate table lacks these two symbols. Refresh deployment hashes and rebuild replay packets; not a symbol-only hot swap.
- Both patches passed `git apply --check`. Staged host passed C++17 syntax checking with build-tree defines (two unrelated unused-variable warnings). CPU file gate rebuilt with staged entries passed without waivers. Repository privacy audit passed.

`oracle.cpp` modeled baseline SOL planes and raw WoA vs split schedules, including the HIP pair-dot body on CPU. Bitwise pass at 0/25/127/128/255/512 × both layouts × all ranks: 768 heads, 108 packed groups, 110,592 rows including lane partials and final FP32. RoPE and correction corruptions detected. CPU `exp` does not validate device `__expf` or AQL visibility.

**Timing constraint:** at 650 GB/s, cold weights alone require 7.26 / 10.89 / 14.52 µs for 2 / 3 / 4 groups. A 10 µs three-group stream needs ~708 GB/s; the four-group case cannot meet that at cold MI50 bandwidth. Validate actual cache traffic and end-to-end latency before claiming the 16–19 µs target.
