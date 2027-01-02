# W83 (Opus #2, offline CPU lane): 40L prefix-cache restore parity — `TURN_A_COLD != TURN_A_FULL_HIT`

Deliverables in this directory:

- `prefix_restore_parity.patch`: a `git diff` against the current working tree of `/srv/dev-bulk/vj-ds41-swarm/repo` (HEAD `df41fc7` plus its uncommitted changes).
  - 9 files, +1454/−14.
  - `git apply --check` passes on the live repo; that check is read-only and nothing in the live repo was written.
  - Applying the patch to a fresh copy of those files reproduces the build tree byte-for-byte.
- `logs/`: CPU test output (shown below).
- All builds were done in `/tmp/w83_opus2_build`. `/dev/kfd` and gpuq were never touched; `VJ_ALLOW_GPU` was unset throughout.

## 1. Bottom line (the honest status)

**I could not prove the live root cause on CPU.** I traced every suspect in the brief through the code (section 3). None of them, under the current defaults, makes a restored state differ from cold-prefill state. It holds in particular for the TP=3 sharded-region theory: all 54 cached regions are replicated, and the AllReduce leaves every rank bit-identical. What I did find:

1. **A real defect, now fixed.** `prefix_cache_save_boundary` captured the anchor without draining the ranks. `prefix_cache_save_committed` does drain.
   - Pre-patch code: `core/vm_engine.cpp:15995-16011` (boundary) vs `:16016-16020` (committed).
   - The boundary capture runs from the prompt loop right after a `step()` whose I/O is only checked every 32 tokens (`core/vm_engine.cpp:25715-25721`), and on the M>1 chunk path (`:25695-25701`).
   - Rank 0's download is ordered on rank 0's own queue, so this alone probably does not explain the live mismatch. It is still a missing barrier, and the new cross-rank guard needs it.
2. **The exact failure class behind "restored state ≠ cold state" is now impossible to hit silently.** The cache is single-copy: it reads rank 0 and broadcasts to ranks 0, 1 and 2. Any byte where ranks differ, or any lost or partial upload, turns into wrong output on a later hit. The patch adds:
   - a **capture-time rank-parity guard**: every captured range is compared across all ranks, and a divergent capture is refused and named;
   - a **restore read-back**: every written range is read back from every rank;
   - **fail-closed**: on any divergence the process disables the prefix cache and gives correct but uncached output, instead of serving corrupt state;
   - **per-rank, per-region digest tracing** (`VJ_PREFIX_CACHE_TRACE=1`) at capture and restore.

   Together these turn the live symptom into either correct output or a log line that names the region.
3. **The real certification tool.** `tools/certify_mtp_and_caching.py` did not exist in the repo. The w80 harness of that name is a mock: its "fresh" run is also cached, it checks VmSwap on its own pid, and it does no NVMe reload. The new tool runs:
   - a cache-OFF A/B/A **control**: if that already differs, the live failure is request-to-request nondeterminism, not the cache;
   - the cache-ON A_COLD→B_PARTIAL→A_FULL_HIT run with the **first divergent region named** from the trace;
   - a restart with an NVMe reload;
   - VmSwap of the **server** pid after every turn;
   - an arena cap of **≤ 30.2 GiB**.
4. **The likeliest explanation not ruled out: nondeterminism outside the cache.** The live TURN_A_COLD was request #1 of the process (`mean_accept=1.00` vs `1.37` on the warm turn).
   - `VJ_DS41_SKIP_IDX_SHORT` (a promoted default, `core/ds41_defaults.hpp:37`; `core/vm_engine.cpp:17447`, `:21958`) makes verify use identity selection for pos < 512. So verify (M>1) and the M=1 path are not guaranteed batch-invariant there.
   - Any warm-up or first-request effect, or any M-dependence, changes the token stream without any cached byte being wrong.
   - The certify control phase settles this on the first live run.

## 2. The fix (what the patch changes)

| File | Change |
|---|---|
| `core/vm_engine.cpp` `prefix_cache_save_boundary` (patched `:16082-16113`) | Drain every rank (`be_->wait`, `:16091`) before capture, and skip with a message if the drain fails. Trace `capture@boundary` (`:16096`). If the guard counted a rank mismatch (`:16099-16103`), call `prefix_cache_disable`. |
| `core/vm_engine.cpp` `prefix_cache_save_committed` (patched `:16115-16131`) | Same mismatch → fail-closed handling. |
| `core/vm_engine.cpp` `prefix_cache_restore_prompt` (`:16019`, trace at `:16065`) | Trace `restore@anchor` after the post-restore drain (`:16058`). A failed read-back already returns false, which makes the caller prefill from 0. |
| `core/vm_engine.cpp` `prefix_cache_io` (`:15741`, env knobs `:15781-15790`) | `io.ranks`, `io.read_rank` (bounds-checked download of `rr.st[t].prefix_kv_regions[ri]` from rank t), `io.verify_restore`. |
| `core/vm_engine.cpp` `prefix_cache_trace` (`:15817`), `prefix_cache_disable` (`:15863`); declared in `core/vm_engine.hpp` | FNV digest per region per rank: Window/Pool full, Cmp/Ikey rows `[0, pos/ratio)`. Printed as `[vegajet] prefix trace <what>@<pos> rank<t> all=… rank0_diff=<idx> win0=… pool8=…`. |
| `core/prefix_cache_12g.hpp:105-113` | `StateIO::ranks`, `read_rank`, `verify_restore`; `Stats::rank_mismatches`, `restore_verify_failures`. |
| `core/prefix_cache_12g.cpp:373-398` | `ranks_hold()`: compares ranks `[first, ranks)` with the reference bytes and names the rank, region (`pool L8`), first differing byte and range. Also `is_rank_divergence()`. |
| `core/prefix_cache_12g.cpp:900, 928, 941` | Chunk-row reads and anchor reads are guarded across ranks. `save_chunk` and `save_committed` count divergences (`:1423`, `:1493`). |
| `core/prefix_cache_12g.cpp:1325-1335` | Every restore write goes through `put`, which reads the range back from every rank when `verify_restore` is set. On a mismatch: `restore read-back mismatch: …`, `restore_verify_failures++`, and the restore fails. |
| `tests/test_caching_trifecta_cpu.cpp:1073-1571` (`namespace liveaba`, called at `:1579`) | Live regression test (section 4). |
| `tests/test_prefix_cache_12g.cpp:410` (`test_single_copy_guard`) | Unit test of the guard and the read-back. |
| `tools/certify_mtp_and_caching.py` + `cmake/lanes/prefix_restore_parity.cmake` | Live certify harness; its `--self-test` is registered as ctest `test_certify_mtp_and_caching_selftest`. |
| `tests/test_ds41_40l_vram_fit.cpp:6,14,356` | Default arena 30.8 → **30.2 GiB** (the certified ceiling, matching the `u.used <= 30.2` assertion at `:385`). See the caveat in section 5. |

Env knobs (all default ON; cost: one extra D2H read per captured or restored range per extra rank):

- `VJ_PREFIX_CACHE_RANK_CHECK=0`: turns off the capture-time cross-rank guard (`io.ranks=1`).
- `VJ_PREFIX_CACHE_VERIFY_RESTORE=0`: turns off the restore read-back.
- `VJ_PREFIX_CACHE_TRACE=1`: enables the per-rank region digest trace (default off; diagnostic only).

## 3. Audit of every suspect (CPU code inspection; live repo line numbers unless noted)

| Suspect | Verdict | Evidence |
|---|---|---|
| TP=3 sharded vs replicated regions | **Not sharded.** All 54 regions are replicated. | `kv_record` registers only window/cmp/ikey/pool (`core/vm_engine.cpp:6254`). The 24/16/24 split covers only the weights `attn_q_b`, `attn_o_a`, `attn_o_b`. The AllReduce reduces in fixed card order on every rank (`ar_reduce_elem`, `ops/kernels/vj_vm_bar0_ar_batch.hpp:26`, and `vj_ds41_hc_post_ar_fused`), so every rank's KV inputs are identical. w81 `probe_shard` agrees. The new guard now proves this live on every capture instead of assuming it. |
| ratio-2 vs ratio-1 strides | OK | L2/8/14 are ratio 2 (cmp 512 B/row, ikey 288, 1024 rows; pool 8192 B). L20 is ratio 1 (2048 rows, **no pool**), so `pool=3` is correct. The layout summary matches the live line `regions=54 … fixed=2930688 B`; the CPU test asserts that string. |
| SWA ring `pos % 128` | OK | Anchors store the whole 128-slot ring (`67584 B`) at P. `resume_after_restore` (`core/prefix_cache_12g.cpp:1668`) re-runs token N−1 on a full hit. The ring slot it rewrites holds the same value, and the csa_pool store is per-slot and idempotent. |
| TURN_B mutations beyond the matched prefix | OK | Cmp/ikey rows are masked until complete. Rows ≥ P/ratio are never read before they are rewritten, and the restore writes the whole window and pool. Verified on CPU: B's tail rows are left in place and A_FULL_HIT is still exact. |
| Engram history | OK | `seed_history` on restore (`core/vm_engine.cpp:25743`). `HashPlanner` is position-addressed, and the n-gram lookback stays inside the shared prefix. `EngramPrefillCache` is unused. |
| DSpark state | OK | The draft rings L40..42 are in the 43 windows. `kAnchorDsparkSeeded` (`:15873`) is set only when `dspark_window.end == pos`. Seeding/invalidation: `:16390-16392`, `:17985`, `:18113-18118`. `kv_comp_fused` and the idx-tail fused path are off when DSpark is on. |
| hc / last_token / kv_pos / RoPE / prebaked AQL | OK | `patch_positions` uses absolute positions. hc and last_token are per-token outputs that the replayed token N−1 recomputes. Up/downloads use `dispatch_sync` on the same queue, and prebaked kernarg slots are invalidated. |
| Other per-sequence device state | OK | The other `seq_regions` (`:2869`, `:2874`) are per-token scratch or self-resetting counters: sel, cand mask, iqf, score scratch, markov counter, bar slots. `reset_sequence` zeroes them. |
| MTP rollback right after restore | OK | `ds41_undo` is a circular undo over ring and pool writes (`overwrites(pos)`, `:18107`). On CPU, the first verify after the restore (pos 407) rejects drafts and rolls back, and the output stays bit-exact (34 verifies, 34 rollbacks). An embedded nextn MTP disables the cache (`:15908`). |
| Spec cascade suffix trie | OK | Per-request. |
| EVICT / coprune / driftguard | Off by default | — |
| Boundary capture barrier | **Defect, fixed** | §1.1 |
| Batch invariance verify vs M=1 at pos < 512 | **Open (most likely)** | §1.4; the certify CONTROL phase decides it. |
| Arena 30.8 | **Fixed / guarded** | §5 |

## 4. Regression test: fails before, passes after

`test_caching_trifecta_cpu` → `liveaba` reproduces the live run on a TP=3 CPU device model:

- the exact 54-region geometry in `kv_record` order;
- 3 rank copies, with a rank-ordered AllReduce mix;
- Engram host history, DSpark rings, and verify undo over 43 rings + 3 pools on every rank;
- 128-token chunks;
- TURN_A_COLD → TURN_B_PARTIAL_HIT → TURN_A_FULL_HIT with 48 decoded tokens and MTP verify plus rollback right after the restore;
- a restart that reloads from NVMe;
- `VmSwap == 0` checked from `/proc/self/status`.

Fail-before/pass-after is shown inside the test:

- With the guard off (the pre-patch single-copy behaviour), each fault class makes A_FULL_HIT diverge from A_COLD. That is the live symptom.
- With the patch, the same fault is refused or caught, and A_FULL_HIT == A_COLD.
- Fault classes covered: a sharded/divergent window (L37), pool (L8) and cmp (L14) region, and a lost upload on rank 2 (win L21).

```
live aba (54 regions, TP=3): A_COLD == A_FULL_HIT (48 tok, 34 verifies, 34 rollbacks, first verify at pos 407 rejected drafts), B_PARTIAL_HIT == uncached, restored 384 tok in 54 writes
live aba restart: 6 records reloaded, A/B served from NVMe (8 spill reads) bit-exact
live aba fault sharded win L37: unguarded A_FULL_HIT diverges (bug reproduced); guard refused 9 captures, A_FULL_HIT == A_COLD
live aba fault sharded pool L8: unguarded A_FULL_HIT diverges (bug reproduced); guard refused 3 captures, A_FULL_HIT == A_COLD
live aba fault sharded cmp L14: unguarded A_FULL_HIT diverges (bug reproduced); guard refused 3 captures, A_FULL_HIT == A_COLD
live aba fault lost upload rank 2 win L21: unverified restore diverges; read-back caught 2 restores -> full prefill, exact
live aba: VmSwap=0 kB
test_caching_trifecta_cpu: OK (prefix multi-turn/restart/rollback parity, engram budget + zero-sync hits, DSpark reuse=1 + verify M=2..6 resident)
```

`test_prefix_cache_12g`:

```
save/restore byte integrity: 4784128 bytes exact (0 mismatches)
LRU eviction: cap=1026048 B, used=1026048 B, evicted=1 chunks, nodes=4 (invariants OK)
NVMe spill: 3 chunks spilled, 3 spill reads, RAM used=290816 B <= cap=513024 B, restore exact
single-copy guard: rank-divergent capture refused (pool L8 rank 2), unguarded restore overwrites rank 2 (bug class reproduced), lost upload caught by restore read-back
test_prefix_cache_12g: OK (hash match, 12 GiB cap/LRU, exact save/restore, NVMe spill)
```

Other affected tests:

```
test_ds41_defaults: promoted toggles + zero-flag serve defaults PASS
test_prefix_batching: OK
certify_mtp_and_caching self-test: PASS   (clean A/B/A+restart PASS with an inherited VEGAJET_VRAM_ARENA_GIB=30.8 overridden to 30.2;
   injected pool-L8 restore corruption -> FAIL "first divergent region pool8"; nondeterministic control -> CONTROL_NONDETERMINISTIC;
   --arena-gib 30.8 / 30.5 / 30.21 and server flag --vram-gib 30.8 refused)
ctest (selected): 100% tests passed, 0 failed out of 7 (test_ds41_40l_vram_fit[_m12] skipped: pack not on this host)
```

Wide CPU regression run: `ctest -R "prefix|cach|ds41|engram|spec|dspark|socket|mtp|certify"` on the patched tree, `VJ_ALLOW_GPU` unset; log in `logs/ctest_wide.log`.

- **Result:** 196 tests: 170 passed, 19 skipped (pack/GPU absent), 7 failed or not run.
- **All 7 are pre-existing and none comes from this patch:**
  - `test_ds41_verify_batch_attn` (`:279 out == expected`), `test_ds41_dspark_ultra_v3_bind`, `test_ds41_dspark_shard_v3`, `test_serve_ds41_pack_init` (`test_ds41_prefill_safety.cpp:3359`, wants `shard_attn=1 fast_prefill=1`) and `test_ds41_prefill_parity` (missing prefill `.hsaco` objects).
    - These 5 fail **identically on an unpatched baseline**: the live repo's files, built separately in `/tmp/w83_opus2_build/baseline` (`logs/ctest_baseline_unpatched_failures.log`).
  - `test_ds41_verify_bar0_safety` and `test_ds41_fast_prefill` were "Not Run" only because the full `ninja` stopped on a pre-existing `-Werror` break in `tests/test_pack_materialize.cpp:38-39` (`mismatched-new-delete` / `array-bounds`; this patch does not touch it).
    - Built explicitly, both **pass**.

## 5. Arena audit (≤ 30.2 GiB, never 30.8)

- `tools/certify_mtp_and_caching.py` handles the arena as follows:
  - the default is 30.2;
  - `--arena-gib` > 30.2 is refused;
  - any extra server flag containing `arena`, and `--vram-gib`, above 30.2 is refused;
  - it **always** sets `VEGAJET_VRAM_ARENA_GIB` in the server env, overriding anything inherited;
  - it re-reads the value from `/proc/<server pid>/environ` and aborts if it is above 30.2.
- **Pitfall: `BEST_DS41_ENV.sh:14` exports `VEGAJET_VRAM_ARENA_GIB=30.5`.** The engine's default is also 30.5, and it accepts up to 31.6 (`core/vm_engine.cpp:28644-28646`). Anything launched outside the certify tool can therefore exceed the cap. I did not change the engine clamp; that is a policy decision for the owner of `open_kfd_backend`.
- `tests/test_ds41_40l_vram_fit.cpp` defaulted to 30.8 and now defaults to 30.2.
  - **Caveat:** the Recipe D pack (`$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`) is not on this host, so the test skips (77). I could not measure whether 40L + DSpark at ctx 2048 fits 30.2 with 200 MiB to spare.
  - Run it once on the rig host: `VJ_FIT_CTX=2048 VJ_FIT_DSPARK=1 build/test_ds41_40l_vram_fit $VJ_DS41_PACK`. It is CPU/MockBackend only and needs no GPU.

## 6. Next live run (needs the gpuq lease; not done here)

```bash
gpuq run --cards 3 --wait 30 --max-sec 1800 --purpose w83-prefix-cert -- \
  env VJ_ALLOW_GPU=1 python3 tools/certify_mtp_and_caching.py --vegajet build/vegajet --pack "$VJ_DS41_PACK" \
      --cache-dir /srv/dev-bulk/vj-cache/prefix_cert3_$(date +%s) --out-dir <lane>/cert --require-spec
```

Use the same card subset as the live run. Recipe env defaults to `VEGAJET_DS41_VERIFY=6 VJ_DS41_DSPARK=1 VEGAJET_SPEC_CASCADE=1`; use `--env K=V` to change it. Reading the verdict:

- **`CONTROL_NONDETERMINISTIC`**: cache-off A1 ≠ A2. The bug is not in the prefix cache. Start with `VJ_DS41_SKIP_IDX_SHORT=0`: rerun with `--env VJ_DS41_SKIP_IDX_SHORT=0` and compare.
- **A rank-divergence line or `prefix cache: DISABLED for this process (…)`**: the guard caught a divergent rank, and the message names the region. The warm output is then correct, uncached.
- **`TURN_A_COLD == TURN_A_FULL_HIT` FAIL with `restore@P == cold capture@P` all PASS**: the cached bytes are exact, so the difference comes from post-restore execution, i.e. M-dependence or first-request effects. Compare with the CONTROL A2 sha.
- **A `restore@P` vs `capture@P` FAIL**: the named `first divergent region` (e.g. `pool8`, `win37`) is the root cause.
- **PASS**: certified, including NVMe reload, MTP rollback after restore and VmSwap == 0.
