# M12 head and compact seed — offline handoff (821b8a4)

**Both gfx906 objects pass offline checks. The 0.65 ms head and 0.30 ms seed targets are unmeasured.** No GPU execution, device access or live profiling. Timing, on-device token parity and cross-rank behavior need coordinator validation.

## Drop-ins

| Object in `hsaco/` | Changed kernel | VGPR / SGPR | LDS bytes | Symbol / ELF .text bytes | hidden_block_count_x offset |
|---|---|---:|---:|---:|---:|
| `vj_ds41_head_batch_m12.hsaco` | `vj_ds41_head_batch_m12` | 37 / 52 | 16144 | 7688 / 7688 | 176 |
| `vj_ds41_verify_compact.hsaco` | `vj_ds41_verify_seed_q8wave12` | 37 / 34 | 13824 | 1604 / 12600 | 72 |

All eight symbols passed `vj_strict_gate.py --max-vgpr 40` and the additional kernarg-map run. Maximum VGPR in compact is 40. Zero scratch, spills, FLAT or BFE64. Existing `stream` registrations in `ops/kernels/hsaco_gates.txt` cover both; no symbols, host structs or grids added. `lane.patch` changes only two HIP files. `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"` passed at 821b8a4. `git diff --check` and `bash tools/privacy_audit.sh` passed on the patched isolated checkout.

## What changed

- Head: the baseline already streams each weight once. Unlike M6's 6 × 64-block LDS tiles, M12 cached only the first 24 blocks and fetched the rest of each token's activation and metadata inside the row loop. The new 12 × 32-block tile shares all K chunks across eight output rows. Each half-wave stages token `hw` and, where present, `hw+8`. Tail rows skip weights and winner updates, not barriers. Rematerializing thread coordinates reduces register lifetimes. Weight/scale loads stay outside the M loop. For K=4096, 104 of 128 blocks previously took the uncached path; now none do. This describes instructions, not measured HBM traffic.
- Seed: baseline M12 ran three separate four-token weight sweeps. The dspark wave64 comparator actually uses a full-token register tile, not LDS. Here one wave owns one row, one weight dword feeds 12 signed dot4s, and four waves share 1024 columns of Q8 codes/scales. Four activation loads issue before the first wait in the ISA. Tail waves still stage; unused token slots copy token zero and produce no stores. Smaller M can do redundant work. LDS occupancy, head peer waits and end-to-end speed remain measurement questions.

## CPU evidence and reproduction

Run from this directory: `bash build.sh head`, `bash build.sh seed`, `python3 oracle.py`, `sha256sum -c SHA256SUMS`. The build uses TheRock 7.12 hipcc `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, `-DVJ_VERIFY_M12` for head, pinned kernel headers under `tmp/base` from `git archive 821b8a4 ops/kernels`, then unbundles the ELF. See `head.gate`, `seed.gate`, `*.abi.log`, `*.isa`, `oracle.log`, `privacy.log`.

`oracle.py` extracts the edited LDS fill and compute loops plus the W4 helper into a CPU harness. `oracle.cpp` replays each barrier phase sequentially and compares against direct signed nibble/byte scalar dots in the old lane order, with separate scale multiply, FMA and descending XOR reductions. Both kernels matched **100% of tested bits**: 22,044 scores and their lane accumulators plus 2,352 derived argmax index/logit pairs each. Corrupting head correction metadata or seed codes triggered mismatches. Seed argmax is an extra oracle check, not a kernel output. M=1..12, K=32/224/256/992/1024/1056/2048/4096/7168/8192, rows=1/8/19, padded strides and an all-zero 17-row tie case. This is finite CPU arithmetic and indexing evidence, not execution of AMD ISA, a synchronization test, or a full-model trace.
