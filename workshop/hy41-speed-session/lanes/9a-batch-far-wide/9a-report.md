# Lane 9A — wide far, offline gfx906

`VJ_HY41_WIDE_FAR=1` opts unified M=5–12 passes into six slot-major grids (`gy=C`). Unset/0 preserves the tile path. The engine requests the fused query for these passes only. Scalar inputs are checked together before replacing the six sites; hot replay patches positions, per-row pool IDs and per-slot exchange tags. The two far inbox banks now use absolute pass rows when enabled (+393,216 bytes/rank, including room accounting, relay relocation and clearing). Reusing the four old tile rows concurrently would alias peer writes.

**Launch counts per rank, 12 sparse layers**, fused query and one scan/tile: C=2 **144 → 72** (−72, 50%); C=3 **216 → 72** (−144, 66.7%); C=4 **288 → 72**. With dense=2, relay and wide attention, the full 4+4 and 4+4+4 host schedules go 724 → 652 and 818 → 674 respectively. No hardware run or latency claim.

| `build/` module | KA B | VGPR | LDS B | scratch B | SGPR/VGPR spills | `.text` B |
|---|---:|---:|---:|---:|---:|---:|
| `vj_hy41_far_store_wide.hsaco` | 224 | 22 | 4672 | 0 | 0/0 | 6676 |
| `vj_hy41_far_pack_wide.hsaco` | 144 | 16 | 0 | 0 | 0/0 | 3256 |
| `vj_hy41_far_query_wide.hsaco` | 104 | 28 | 6148 | 0 | 0/0 | 4060 |
| `vj_hy41_far_direct_wide.hsaco` | 184 | 36 | 9552 | 0 | 0/0 | 4940 |
| `vj_hy41_far_merge_wide.hsaco` | 144 | 38 | 7236 | 0 | 0/0 | 3964 |
| `vj_hy41_far_gather_wide.hsaco` | 120 | 37 | 0 | 0 | 0/0 | 1976 |

- **Static PASS:** ROCm 6.4.1 `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm`, `-DVJ_WIDE_<OP>` per symbol. `llvm-readelf -n` and `llvm-objdump -h -d` verified wave64 and all limits (`build/gate.log`, `*.notes`, `*.isa`). FFN build recipe reproduced all six objects byte-for-byte. Merged engine syntax check passed with `-DHY41_WITH_PROMPT`.
- **Parity PASS:** `tests/test_hy41_wide_far.cpp`, HIP compiler in host C++20 mode, g++ sanitizer link, `-O2 -DHY41_EMU -ffp-contract=off -fsanitize=address,undefined`. 16 cases / 168 rows, 0 ULP against scalar and independent kernels, all requested shapes, three formats, all four pool residues, mirrored/striped crossing, every row 65530–65540 and 483100–483199. Checked raw/cache updates, query scratch, candidate cells and both peer copies, selection and gathered bytes (`build/far-final.log`).
- **Host PASS:** `tests/test_hy41_wide_step.cpp` under g++ C++20 with the same sanitizer flags. Three ranks, mixed widths and depths, fallback equality, span/alias and producer rejection, mailbox geometry, cold rebuild vs patch and hot replay including tag wrap (`build/step-final.log`). Additional CPU checks exercised DIRECT=0/2.

**Trade-off:** short tiles previously used direct or direct_indep; deep tiles used stripe_scan(_indep). Wide direct scores the mirrored and striped ranges exhaustively, retaining the FP32 reduction and selection order. A last-arrival ticket retires non-final groups without spinning; merge retains bounded peer-cell validation. Bypassing the screen may cost time at long contexts. The requested millisecond savings remain unmeasured.

`9a.patch` is a Git diff against the initial lane files, using an isolated Git index in `build/` because the checkout’s `.git` points outside the lane. New files included via `git add -N`.
