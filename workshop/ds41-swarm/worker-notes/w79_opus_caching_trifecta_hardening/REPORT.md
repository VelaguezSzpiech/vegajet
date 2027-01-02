# W79 — Caching trifecta hardening (prefix KV 12G · Engram LRU · AQL/Verify/DSpark templates)

Scope: CPU-only, offline. No `/dev/kfd`, no `gpuq`, no write to the shared repo.
Deliverables in this directory:

| File | What |
|---|---|
| `caching_trifecta_hardening.patch` | 22 files, +3090/−493, sha256 `a0cc9729…9e3e92`. `git apply --check` clean onto `/srv/dev-bulk/vj-ds41-swarm/repo` (live working tree, re-checked 2026-12-18 after the last drift). Byte-identical to the tree that was built and tested |
| `tests/test_caching_trifecta_cpu.cpp` (inside the patch) | new CPU test `test_caching_trifecta_cpu` (ctest-registered, TIMEOUT 120) |
| `REPORT.md` | this file |
| `work/` | git work tree: `baseline2` = snapshot of the repo working tree, staged index = the patch |

**Silicon status: NOT validated on MI50.** Everything below is proven on CPU (byte emulators, the real
host-side Engram/T0/AQL code paths with KFD stubs or a fake queue). The protected Raw M=1 spine
(105.58 tok/s) must be re-measured through `tools/vj_judge.py` before the defaults ship (see §6).

---

## 1. Prefix KV cache (`prefix_cache_12g`) — ON by default, ≤12 GiB pinned, persistent NVMe spill

### Root causes found
1. **Engram history corruption after a restore (correctness bug, reproduced).** `HashPlanner::cache_` is a
   process-global, position-addressed n-gram history that is never reset between requests. After a prefix
   restore the engine resumes at `prefix_start`, so the Engram hashes for positions `< prefix_start` were
   computed from the *previous request's* tokens. A restored turn therefore produced different Engram rows
   than an uncached run. The test reproduces the divergence with the seed disabled, and shows bit-exact
   parity with the fix.
2. **DSpark was force-disabled with the cache.** The DSpark draft layer's window ring is recorded in
   `prefix_kv_regions` like every other `csa_alloc` window, but the `DsparkWindow{end,consumed,predicted}`
   contiguity state was not carried. After a restore the first proposal saw `end != pos` and silently fell
   back to a cold seed. Only embedded MTP (`mtp.ready`, own `seq_regions`) has to keep the cache off.
3. **No persistence and no integrity.** The spill had no versioned format, no checksums, no restart reload,
   no disk budget, and no namespace isolation between engine builds.
4. **Partial-prefix hits replayed from the wrong place.** Multi-turn hits must resume at the deepest
   *exact* 128-token anchor whose tail is still valid, and replay at least the 128-token SWA window. This
   is now one pure function, `prefix12g::resume_after_restore()`, so the emulator and the engine share it.

### Design (what the patch does)
- **Zero-flag default:** the cache is on in CLI and `vegajet serve`. The cap comes from the joint host budget
  (§2): ≤12 GiB and ≤60 % of the host-cache total. `VEGAJET_PREFIX_CACHE=0` turns it off;
  `VEGAJET_PREFIX_CACHE_GIB` lowers or raises the cap (still clamped by the budget).
- **Persistent spill:** `$VJ_PREFIX_CACHE_DIR` takes precedence; otherwise `VEGAJET_PREFIX_CACHE_SPILL`
  (unset = default dir, `0/off` = RAM only, a path = that path). Default dir: `/srv/dev-bulk/vj-cache/prefix`.
  This is the owner-specified path, so it is a deliberate constant. It does not match
  `tools/privacy_audit.sh` patterns (`/srv` is not a private mount), but is called out here per AGENTS.md
  ("[quote removed]") for the owner to confirm.
- **On-disk format v2:** a 128-byte header (`VJPC12G`, version, chain hash, parent chain, payload size,
  FNV-1a 64 payload checksum, header checksum). Chunk files `c_<chain>.vjc`, anchor files `a_<chain>.vja`.
  Writes go to a `.tmp.` file then `rename()` (atomic), through an async writer thread. One `flock` per
  namespace directory stops two engines from sharing a store.
- **Namespace:** `<layout fingerprint>-<engine tag>`. The tag hashes plan launches (kernel, layer, tag,
  attrs), weight records, ctx/TP, the Engram tables path, the build commit (`VEGAJET_PREFIX_CACHE_BUILD_TAG`,
  injected by CMake from `VJ_GIT_COMMIT`), and an optional `VJ_PREFIX_CACHE_NAMESPACE`.
- **Restart reload (`load_existing`):** deletes stray `.tmp.` files, validates every header and size,
  rebuilds the trie by chain/parent hash, and rebases the LRU clock. Payload checksums are verified lazily
  on the restore path. A corrupt chunk drops its subtree and the request does a full prefill. Corruption
  can never be restored.
- **Eviction (`reserve`)**, cheapest first:
  1. Release RAM copies of anchors already on disk.
  2. Release RAM copies of chunk data already on disk.
  3. Spill anchors, then chunks.
  4. Drop RAM-only anchors.
  5. Drop LRU leaves.

  The disk cap is `min(requested 64 GiB, free + used − 16 GiB reserve)`. Disk eviction never removes a
  node protected by the in-flight `reserve()` (`disk_protect` guard). A RAM-complete victim only loses its
  files.
- **Restore:** deepest anchor with a matching tail. Coalesced writes per compressed region in ~8 MiB
  batches, then the tail rows, then the Window rings (including the DSpark draft ring), then the Pool. All
  ranks are waited on before decode starts.
- **Resume:** `resume_after_restore()` gives (prefix_start, replay_from). The engine replays the last 128
  tokens through the normal prefill to rebuild the SWA ring, re-seeds the DSpark window when the anchor
  carries `kAnchorDsparkSeeded`, and calls `EngramHost::seed_history(prompt, prefix_start)`. If seeding
  fails the engine resets and prefills from 0, so it fails closed.
- **Decode-side capture (late anchors) is OPT-IN** (`VEGAJET_PREFIX_CACHE_DECODE=1`). Decode/verify-kernel
  KV is not proven bit-identical to a batched re-prefill, and a late anchor shifts the 128-aligned prefill
  chunk partition of the next turn. The default only stores exact 128-boundary prompt anchors, which are
  bit-exact by construction. The emulator proves late-anchor resume is self-consistent (anchor at 513), but
  turning it on by default needs a silicon parity run.

### MTP / DSpark rollback after a cached restore (the CRITICAL requirement)
`test_caching_trifecta_cpu` contains `prefixemu`, a byte-level emulator of the DS4.1 KV shape:
- 3 SWA rings, including the DSpark draft ring;
- ratio-2 compressor, indexer-key and pool regions, plus ratio-1 compressor/indexer regions;
- verify that writes the ring slot before reading;
- `ds41_undo`-style rollback of ring and pool slots in reverse row order, because rejected rows can clobber
  pool slots of the same group.

It runs the **real** `PrefixCache` (save/restore/persist/reload) and the real `resume_after_restore`:

| Scenario | Result |
|---|---|
| Turn 2 (950-token prompt) after a **process restart** | 640 tokens restored from NVMe in 8 coalesced writes, 310 replayed, then 139 DSpark M=4/M=6 verifies with 133 rollbacks (the first right at pos 950). Token stream and every KV byte are **bit-exact** vs an uncached run |
| Full-hit rerun (prompt == cached prefix) | bit-exact, rollback at the restore boundary included |
| DSpark window not seeded (fallback path) | bit-exact (cold seed) |
| Engram history seed disabled | **diverges** (bug reproduced); with the seed: bit-exact |
| Corrupted payload / header on disk | detected; falls back to full prefill; output exact |
| Namespace isolation (different engine tag) | no cross-hit |
| Late anchor (opt-in decode capture), deepest anchor at 513 | resume bit-exact |
| Disk budget 64 KiB | 57 760 B on disk ≤ cap, 19 evictions, invariants hold |

`test_prefix_cache_12g` (existing, extended): byte integrity over 4 784 128 bytes, NVMe spill of 3 chunks
with 3 spill reads and an exact restore, `resolve_spill_dir` and `effective_disk_cap` truth tables.

---

## 2. Engram LRU — joint host budget, zero-sync 100 %-hit path

### Joint budget (`core/host_cache_budget.hpp`, new)
`hostcache::plan_budget(MemTotal, MemAvailable, prefix_req, engram_req)`:
- `total  = min(24 GiB, 40 % MemTotal, MemAvailable − 8 GiB)`
- `prefix = min(prefix_req, 12 GiB, 60 % total)`
- `engram = VJ_DS41_ENGRAM_LRU_GIB if set (clamped 64 MiB..12 GiB), else clamp(min(8 GiB, total − prefix), 64 MiB, 12 GiB)`

On the 62 GiB host this gives **12 GiB prefix + 8 GiB Engram = 20 GiB of 24 GiB allowed**. Model weights stay
in VRAM, and the pinned staging buffers are unchanged. The worst case with explicit overrides is
12 + 12 = 24 GiB, under the ≲36 GiB envelope. The `MemAvailable − 8 GiB` term keeps a small host from
swapping: the budget shrinks instead of thrashing. One log line at startup prints the plan.

### Redundant syncs removed
- **T0 prefetcher, all rows LRU hits:**
  - step-2 now uses `RowLru::contains()` (no copy, no LRU promotion under the lock);
  - per-step scratch is reused;
  - the coalesce/io_uring submit is skipped entirely when there are no windows;
  - the state goes straight to Ready.

  The CPU test measures **0 io_uring submits and 0 windows** for an all-hit step. The copy-out now checks
  `get()`; a row evicted between check and copy fails the layer (`failed[k]`) instead of reading garbage.
- **Raw M=1 decode:** `EngramHost::step_ready()` is true when the T0 state is Ready. The engine then skips
  the `en_cuts` split (wait_rank + engram drain) and takes the unified `ds41_engram_step` path
  (`VJ_DS41_ENGRAM_HIT_UNIFIED=0` restores the old split).
- **Verify M=4/M=6 with `VJ_DS41_VERIFY_ONE_SUBMIT=1 VJ_DS41_VERIFY_ZERO_HOST=1`:**
  `verify_engram_cuts(batch_ready())` now also runs under zero-host. When the batch is all-hit there are
  no cuts, so one submit and no host sync (`VJ_DS41_VERIFY_EN_HIT_UNIFIED=0` restores the old behaviour).
  The test drives the real `EngramHost` T0 path and checks `step_ready`, `batch_ready` and
  `verify_engram_cuts` all agree.
  - `batch_ready()` is also true when every NVMe read was already reaped, not only on LRU hits. Either way
    nothing remains to overlap, so the staged split could only add drains.
  - This deliberately changes what the existing `test_ds41_verify_zero_host_cpu` fixture observes: its
    synchronous fake reads made every batch ready, while its 3-chunk assertions expected the old
    always-split behaviour.
  - The fixture (`tests/test_ds41_verify_ar_post_split.cpp`) now asserts **one submission per rank** for a
    ready M=6 batch. It still covers the 3-chunk async-Engram template cache, by setting
    `VJ_DS41_VERIFY_EN_HIT_UNIFIED=0`. To allow that, the switch is read on every call: one `getenv`,
    the same cost as the `ONE_SUBMIT` gate beside it.

### Limitation (documented, not changed)
Raw-replay Engram slices still drain once per slice. `submit_group` requires the slice's completion signal
to be idle (0), so the next slice cannot be queued behind an unfinished one without a wait. Removing that
needs a double-buffered signal pair per replay slice, which touches the replay ABI. That is out of scope
for an offline patch.

---

## 3. AQL / Verify / DSpark template cache

### task-1495 — DSpark proposal re-baked every step (packets=55, reuse=0)
**Root cause:**
- The proposal went through the shared `q.prebaked` slot with a moving kernarg base, so every step
  invalidated the previous bake.
- Raw, verify and proposal entries were indistinguishable in the cache, so they evicted each other.

**Fix:**
- `VerifyPrebakedEntry::kind` (0 raw, 1 verify, 2 DSpark proposal); entries match by kind.
- New `KfdDevice::submit_proposal_prebaked()`: a cached, stable-base proposal entry. The caller decides
  publish, so the group publish can be deferred. Fences are strict with `proposal_agent`.
- The engine's `try_prebaked` routes `dspark_proposal` there, falling back to `submit_prebaked`. Counters:
  `dspark_template_submits_` and `dspark_template_reuses_`.
- `VJ_DSPARK_TEMPLATE_CACHE=0` disables it.

### task-1506 — width switching M=6→3→2 costs template_builds=135, +7.3 ms per switch
**Root cause:**
- An M=6 verify uses 1983 of the 2048 kernarg slots. Any other width or the proposal had to recycle the
  pool, so every switch re-baked.
- The host-side template LRU (`ds41_verify_cache`) was a single 12-entry FIFO shared by all widths.

**Fix:**
- **Kernarg pool:** 2048 legacy slots plus a **template region** (default 14 336 slots × 1 KiB, so the pool grows
  from 2 MiB to 16 MiB per queue, `VJ_AQL_TEMPLATE_SLOTS`, max 63 488, `0` = legacy). If the larger pool cannot be allocated,
  queue init falls back to legacy. Cached entries are placed in `[template_slot_floor, top)`, so they never
  collide with legacy slots. Max 64 cached entries with the region, 16 without.
- **Host template cache:** `insert_bucketed()` gives each width (M) its own bucket of 64 entries
  (384 total). An insert evicts the LRU entry of the *same* width first. Callers that are not LRU keep the
  legacy 12-entry FIFO. `ds41_template_entry` buckets by `key.M`, `ds41_full_entry` by `keys.front().M`.

### Result (`test_caching_trifecta_cpu`, real `kfd_runtime` prebake/submit code on a fake queue, 3 ranks, 60 cycles = a 20-step width sequence over M∈{2..6} × 3 rounds)

| | DSpark proposal reuse | Verify reuse (M = 6,3,2,4,5,6,3,2,6,6,…) | M=1 token reuse |
|---|---|---|---|
| Legacy pool (`VJ_AQL_TEMPLATE_SLOTS=0`) | 0 / 180 | 18 / 180 | 0 / 180 |
| Template region (default) | **177 / 180** (3 cold = 1 per rank) | **165 / 180** (5 widths × 3 ranks cold) | 177 / 180 |

Every replayed kernarg block is compared byte-for-byte with a fresh bake: identical. The host-side AQL path
measured warm replay **54 µs vs 305 µs cold bake per rank** for a full verify group. The 0.02 ms
"expansion" target refers to the engine's host template expansion. That is O(1) for a resident key (bucket
lookup plus base patch), but **it was not timed in isolation here**; only the AQL replay path was timed.
`templcache` checks that the M=2..6 buckets never evict each other under a 6→3→2→… cycle.

---

## 4. Env knobs (all optional; defaults are the hardened behaviour)

These are documented in the patch in `release/docs/CLI_REFERENCE.md` (environment table, one row each, so
`tests/test_cli_reference.py` gets no new drift) and in `release/docs/OPERATIONS.md` §4.4 (operator view).

| Env | Default | Effect |
|---|---|---|
| `VEGAJET_PREFIX_CACHE` | on | `0` disables the prefix cache |
| `VEGAJET_PREFIX_CACHE_GIB` | 12 | RAM cap request (clamped by the joint budget) |
| `VJ_PREFIX_CACHE_DIR` | — | spill dir, overrides everything |
| `VEGAJET_PREFIX_CACHE_SPILL` | default dir | `0/off` = RAM only, path = explicit dir |
| `VEGAJET_PREFIX_CACHE_DECODE` | off | `1` = late (decode-side) anchors, see §1 |
| `VJ_PREFIX_CACHE_NAMESPACE` | — | extra namespace salt (force-invalidate a store) |
| `VJ_DS41_ENGRAM_LRU_GIB` | budget (8) | explicit Engram LRU size |
| `VJ_DS41_ENGRAM_HIT_UNIFIED` | on | `0` = old split engram path on M=1 all-hit |
| `VJ_DS41_VERIFY_EN_HIT_UNIFIED` | on | `0` = old verify behaviour under zero-host |
| `VJ_DSPARK_TEMPLATE_CACHE` | on | `0` = proposal via the legacy prebaked slot |
| `VJ_AQL_TEMPLATE_SLOTS` | 14336 | `0` = legacy 2048-slot kernarg pool |

---

## 5. Verification run (CPU)
Build: preset `cpu-release` (`VEGAJET_CPU_ONLY=ON`), full tree (1126 targets) **EXIT 0**. No new warnings in
changed files; the only `vm_engine.cpp` warnings are pre-existing unused variables.

`test_caching_trifecta_cpu` (new, 0.6 s):
```
prefix multi-turn: turn2=950 tok, restored 640 tok from NVMe after restart (8 writes), replayed 310, 139 verifies (133 rollbacks, first at pos 950) bit-exact vs uncached
prefix engram-history: unseeded restore diverges from uncached (bug reproduced); seeded restore is bit-exact (fixed)
prefix integrity: 14 corrupted records detected by checksum (1 failures), restore fell back to a full prefill, output unchanged
prefix decode capture (opt-in): late anchor at 513 (chunk 4), resumed mid-chunk bit-exact
prefix disk budget: 57760 B on disk <= cap 65536 B (19 disk evictions)
engram budget: 62 GiB host -> host caches 24.00 GiB: prefix 12.00 GiB + engram LRU 8.00 GiB
engram hit path: 8 M=1 steps all-LRU (0 submits, 0 windows), step_ready() at submit; verify M=2..6 all-hit batches ready -> single submission
aql template cache: legacy dspark reuse 0/180, verify reuse 18/180 | template region dspark reuse 177/180, verify reuse 165/180 (5 cold builds/rank), M=1 token reuse legacy 0/180 -> 177/180, verify AQL replay warm 54.3 us vs cold bake 334.8 us per rank
test_caching_trifecta_cpu: OK
```
(The budget line prints the 24 GiB *ceiling*. The plan allocates 12 + 8 = 20 GiB of it.)

`test_prefix_cache_12g`: OK (4 784 128 B exact save/restore, LRU invariants, NVMe spill + exact restore).

Regression run (`ctest`, CPU):
- **Targeted set, 145 tests** (every test matching prefix/engram/kfd/aql/verify/raw/dspark/template/t0/serve/
  bar0/mtp/spec_cascade/ds41_defaults): **145/145 passed**, 9 skipped (artifact-gated `*_bind`/packet tests).
  - First run: `test_ds41_verify_zero_host_cpu` failed. This was the intended behaviour change in §2
    (ready batch → one submission). The fixture was updated as described there.
- **Remaining suite:** 369 tests: **360 passed, 9 failed. All 9 fail identically on the unpatched baseline**
  (rebuilt and re-run with the patch removed), so they are pre-existing:
  - `test_model_blueprints`: blueprint dir env not set.
  - `test_cli_reference`: 208 doc-drift items from other work. This patch documents all of its own
    variables and *reduces* the drift from 219 to 208.
  - `test_vm_lower_bailingmoe3`: W4 vs Q8 fusion.
  - `test_offline_ref_hy4_tp3`.
  - `test_vm_layer_program`: opcode set.
  - `test_hsaco_manifest`.
  - `test_interp_dense_qwen3`: interpreter VA range in FlashDecodeGqa.
  - `test_ds41_prefill_parity`: prefill `.hsaco` objects not built.
  - `test_universal_e2e`: MTP drafter / VRAM fit.

  For the three engine-level ones the FAIL lines were diffed between baseline and patched builds:
  identical failure sets (no new or changed FAIL line).
- **Excluded on purpose** (constraint: never touch `/dev/kfd`/GPU): tests that open or stat real device
  nodes or run hardware preflight (`userptr_staging`, `ir_gpu_bind`, `*_parity`/`*_bind` silicon tests,
  doctor/portability/power/rig/vk tests, `*preflight*`, `gpuq`/`judge`).

**Live-repo check:** the shared repo moved twice while this ran. The second drift reworked the prefill
split parts in `vm_engine.{cpp,hpp}`. The final patch was applied to a scratch copy of the live `core/`,
and all 8 changed core translation units pass `-fsyntax-only` with the build flags.
`git apply --check` passes on the live tree.

---

## 6. Caveats and owner actions
1. **Silicon.** Run the Raw M=1 spine and the DSpark M=4/M=6 parity suite through `gpuq`/`vj_judge`
   before shipping the defaults. Expected effect on Raw M=1:
   - neutral to positive (fewer host waits on all-hit Engram steps);
   - +14 MiB per queue for the kernarg template region (pool 2 → 16 MiB).

   Kill switches are listed in §4.
2. **Spill volume is full here.** `/srv/dev-bulk` has ~1.4 GiB free. With the 16 GiB free-space reserve,
   the effective disk cap is 0, so the persistent spill degrades to **RAM-only** on this rig until space is
   freed (or `VJ_PREFIX_CACHE_DIR` points to a volume with room). It does this cleanly: logged, no
   failure. Records already in that namespace are evicted down to the effective cap at startup, which frees space.
3. **Namespace staleness.** The namespace covers plan, weights, ctx/TP, Engram tables and the build commit.
   A kernel change that keeps the same commit (dirty tree) and the same plan launches would reuse stale KV.
   Set `VJ_PREFIX_CACHE_NAMESPACE`, or clear the dir, after local kernel edits.
4. **Verify templates warm once per (M, regime)**, not prewarmed at startup, so there is one cold bake per
   width per rank (the 5 cold builds per rank above).
5. **Raw-replay Engram** still drains per slice (§2 limitation).
6. **Default spill path** is the owner-specified `/srv/dev-bulk/vj-cache/prefix` constant (AGENTS.md
   hardcoded-path rule). Confirm it, or move it to a config.
7. **Repo drift during this task.** The shared repo working tree changed while this work ran
   (`vm_engine.cpp` gained spec-cascade governor hooks, plus DSpark shortlist auto-discovery and others).
   The work tree was re-based onto a fresh snapshot (`baseline2`), rebuilt and retested; the patch was
   re-checked against the live tree. If the tree moves again, `git apply --3way` is expected to resolve:
   no hunk overlaps those regions.
