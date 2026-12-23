# W44A — raw SOL V2, second Card-0 candidate

**Default off. Offline build and CPU checks only.** `VJ_DS41_RAW_SOL_V2=1` selects this path for scalar decode with fast prefill, DSpark and verify off. The prior screen measured 25.19 µs for dual and 47.74 µs for loopback mega, with 13.86 µs standalone WO-B. It stopped at chain parity. **None of those numbers measures this revision.**

## Parity diagnosis

`rope_ring_load<true>` writes the rotated last 64 FP32 values back through `rope.x[ring_task]`. The old benchmark gave both kernels the same KV allocation. At position 128 the baseline rotated the original KV; SOL rotated the baseline result. The CPU regression reproduces different ring bytes with that alias and identical bytes with independent inputs. There was no reason to change device RoPE or relax the comparison.

Each arm now gets a private copy per image. The comparison covers Q, all 128 ring slots (including untouched bytes) **and** the FP32 KV writeback. A failure reports the first image, byte offset and two byte values. Chain offsets within one image: Q at 0, ring at 45056, KV at 112640.

- CSA: checked plane ownership, window wrap, compressed selection holes, ordered updates, pairwise merge and BF16-before-inverse-RoPE against the short baseline. The test at pos=20 uses 21 window keys and four valid selected entries. The benchmark now also checks that the counter region beyond the plane workspace returns to zero. Long-context routing is unchanged.
- Down: both compute arms read the same seven immutable Q8 images, per-block signed sums, six routed Q3 experts, shared W4 expert and routing weights. Grid sizes now follow tile width: 60 × 3 raw groups at 86 rows versus 59 baseline groups at 88 rows, including the final partial tiles. No AR timing is implied by this arm.

## Scheduling changes

- **Dual:** 104 × 512 threads. The 48 HC mix workers and 56 projection workers have no producer/consumer wait. Each projection WG reads the carried `pre_in` and cacheable four-stream H, computes its own RMS/Q8 row, then reuses the 20 KiB LDS staging area for packed codes, scales and sums. Only group zero writes the nominal Q8 outputs. Forty Q and sixteen KV WGs each process two 16-row passes. The nonblocking last arrivals run the original ordered RMS epilogues; other groups exit. The four weight x4 loads at `0x2488..0x24c0` precede the first compiler wait at `0x24f8`. No `s_sleep` in dual. Redundant reads of H (80 KiB per projection WG) and optional gamma are costs to measure.
- **Mega:** split off `raw_wob` (320 × 256), then launch **58 × 256**. The benchmark times both packets. Forty 128-row tile owners read the completed partial and perform the existing FP16 BAR0 push, publication, bounded peer wait, ordered reduction and HC post. The bounded H-release barrier remains within the 58-WG grid. After it, 24 full mix WGs run alongside 34 router WGs. Each router WG computes its own exact RMS and feeds four rows from two 10 KiB strips; only one WG writes the GU input. No projection election or wait on a separate router-input producer. The 272-byte direct kernarg keeps its epoch offset; the table pointer now names the router descriptor alone for split SOL. Rebuild host and device together.
- The 40-layer TP3 sizing test reports **397 launches**, up from 357 because of the explicit WO-B packets. Dual, chain, WO-B, mega and baseline K7 Down each occur 40 times; no separate attention pre launch. The earlier <280 packet goal is not met. The non-SOL W42 path retains the fused triple.

## Verification

Rebuilt `build_w44a/gfx/vj_bench_raw_sol_v2`, comparison objects, modified HSACOs and CPU tests with two jobs. Tier 0 `vj_judge.py --fast` passed (`a56bf99587bc4280b90bb02362a83f99`). The SOL objects passed `vj_strict_gate.py --max-vgpr 40` with the explicit kernarg map, zero private/SGPR/VGPR spills, LDS-direct dword loads or `s_bfe_i64`.

| SOL object | VGPR | SGPR | LDS B | Text B | Args B | x4/wait |
|---|---:|---:|---:|---:|---:|---:|
| dual | 40 | 78 | 20724 | 11716 | 160 | 2.00 |
| mega (excludes WO-B) | 35 | 48 | 10608 | 12764 | 272 | 0.33 |
| chain | 32 | 42 | 800 | 11096 | 256 | 0.71 |
| CSA | 38 | 51 | 10360 | 5488 | 128 | 0.22 |

`--audit` exited zero, with drains OK and zero hazards on all four SOL symbols. Its advisory cutoff is 2.5, so all four still flag low aggregate x4/wait; dual meets the requested 2.0 (64/32). This is not a `--require-audit-pass` claim. Eight comparison objects matched the saved base binaries byte-for-byte, including `hc_pre_v2`, `hc_boundary_fused` and `hc_boundary_mega` with their existing diagnostic terminal-drain warnings.

Mega ISA: three `global_store_dword ... glc slc` payload writes at `0x1e08/1e2c/1e50`, `vmcnt(0)` and `s_barrier` at `0x1e5c/1e64`, leader fence/invalidate before flag store at `0x1ee4`, coherent polls and `buffer_wbinvl1_vol` on the successful acquire path at `0x49d0` before returning to the payload readers. This is static ordering evidence, not proof of remote coherence.

CPU tests passed: `test_ds41_raw_sol_v2_cpu`, `test_ds41_attn_chain_cpu`, `test_ds41_k7_v2_cpu`, `test_ds41_dual_qkv_rms`, `test_ds41_qkv_rms_csa_cpu`, and the three-rank mock `test_ds41_raw_sol_bind` / `test_ds41_raw_w42_bind`. SOL binding checks the adjacent WO-B output and AR input VA, dispatch dimensions, tile count and epoch offset. Logs and hashes are local under `build_w44a/` (`all-strict.log`, `tier0-new.log`, `bind-new.log`, `screen.sha256`).

## Coordinator rerun required

On a leased logical Card 0 under rig policy, screen `build_w44a/gfx/vj_bench_raw_sol_v2 build_w44a/gfx/hsaco`. Require all five exact comparisons, clean status and measurements of **dual <16 µs**, **WO-B + loopback mega <28 µs** and speedups vs the contemporaneous baselines. The targets and GPU parity remain unverified. Loopback uses two synthetic zero peers. Check TP3 token IDs, sticky status, epoch/reset behavior and RAS before judging live speed.
