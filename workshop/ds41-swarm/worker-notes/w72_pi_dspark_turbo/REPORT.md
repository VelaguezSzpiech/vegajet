# w72_pi_dspark_turbo — DSpark + SuffixTrie Cascade Audit & Live-Test Recipe

Strictly offline (CPU plan/dry-run, `g++ -fsyntax-only`, Python only). `/dev/kfd` and `gpuq` were
never touched; `/srv/dev-bulk/vj-ds41-swarm/repo` was never modified (patches were checked with
`git apply --check` against it). All staged artifacts live in this directory:

- `REPORT.md` (this file)
- `patches/0001-vm_engine-dspark-suffix-cascade-hybrid.patch` — **required** to actually combine SuffixTrie with DSpark
- `patches/0002-shortlist-env-aliases-and-off.patch` — **recommended** so `VJ_DS41_SHORTLIST` / `VJ_DS41_DSPARK_SHORTLIST` work in `vegajet bench` and `=0/off` disables instead of failing
- `dryruns/*.log` — captured outputs of the verified offline dry-run matrix
- `logs/side_full_mtp_dryrun.log` — empty (full-source scan exceeds 180 s; see §3 for disk/time note)

---

## 1. TL;DR — why the baseline was 51.69 tok/s and the immediate live-test recipe

### Baseline facts (from `w71_live/dspark_base.log`)

- `VEGAJET_DS41_VERIFY=4` → verify kernel `vj_ds41_verify_m4`, `M=2..4`, log line:
  `673 standalone launches -> 351 per-token steps, 471 M-token steps` (= **822 verify dispatches**).
- `dspark shortlist: off (set VEGAJET_DSPARK_SHORTLIST=<file> to arm)`.
- DSpark straight/Ultra V3 was active: `DSpark straight proposal per rank: 255 -> 53 dispatches, VM 76 -> 0`
  (`53 dispatches/rank`, 0 VM).
- `pack run 0: 30 prompt + 64 generated, wall 1733.8 ms (prefill 495.4, decode 1238.2, 51.69 tok/s)`;
  that is `19.35 ms/token` of decode wall time.
- The promoted verify sub-toggles were active (`vj_ds41_verify_m4 + verify_sol_v2`): `verify_sol_v2`
  is only set by `apply_ds41_promoted_defaults()` when `VEGAJET_DS41_VERIFY >= 2`, so `PMC_KILL`,
  `MACRO_FUSE`, `AR_V5` were already armed in that run. Explicit exports are harmless but were **not**
  the missing piece.

### Exact reason the shortlist was off

The shortlist file **does exist** (not beside the pack, which is why auto-detection misses it):

```
/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin
size 334719 B   sha256 25666e596023a78120ce7cc8a24779423d608984d2f5569381a8605c2986d656
32768 / 129280 ids (FR-Spec v1 text table; accepted directly by core/dspark_shortlist.cpp::load)
3-way balanced stripes: 10944 / 10944 / 10880 (rank rows)
```

A second copy exists at `lanes/w1-stage-wave1-bundle/artifacts/s0f/ds41_fr_spec_32k.bin`.

There are two real traps in the current tree:

1. **`vegajet bench` only reads `VEGAJET_DSPARK_SHORTLIST`.** `core/dspark_shortlist.cpp::armed_path()` reads
   only `kEnvVar == "VEGAJET_DSPARK_SHORTLIST"`, and `core/vm_lower_ds41.cpp::env_shortlist_rows()` reads
   `VJ_DS41_DSPARK_SHORTLIST` / `VEGAJET_DSPARK_SHORTLIST` but not `VJ_DS41_SHORTLIST`.
   `BEST_DS41_ENV.sh` exports **`VJ_DS41_SHORTLIST`**, so a `bench` invocation sourced from that file
   prints `dspark shortlist: off`. Verified:
   `dryruns/15_alias_VJ_DS41_SHORTLIST.log` and `15_alias_VJ_DS41_DSPARK_SHORTLIST.log` both show `off`.
   `serve` (which calls `apply_ds41_serve_defaults` / `ds41_find_shortlist`) understands all three
   aliases — verified in `dryruns/14_serve_dspark_v6.log`.
2. **`VEGAJET_DSPARK_SHORTLIST=0` currently fails.** `armed_path()` returns the literal `"0"`, and
   bringup tries to open a file named `0` (`dryrun: FAIL`). Patch `0002` treats `0/off/false/no` as off.

With `VJ_DS41_DSPARK=1`, promoted defaults arm `VJ_DS41_DSPARK_FAST_DRAFT=1`; lowering then *assumes*
the 32768-row shortlist (`core/vm_lower_ds41.cpp` `mtp_fast ? kShortlistRows : env_shortlist_rows()`),
but the engine only gathers the compact 3-way head when `armed_path()` is non-empty. That is why a run
can pass lowering and still print `dspark shortlist: off` / run the full-vocab draft head.

### Immediate live-test recipe (after applying patch `0001` for real DSpark+Cascade)

Stage the patches with `git apply` in the repo (or cherry-pick the two hunks manually), rebuild
`vegajet`, then:

```bash
PACK=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
SL=/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin
BIN=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet

env HOME=$HOME VJ_ALLOW_GPU=1 VEGAJET_VRAM_ARENA_GIB=30.5 \
  VJ_DS41_DSPARK=1 \
  VEGAJET_DSPARK_SHORTLIST="$SL" \
  VEGAJET_DS41_VERIFY=6 \
  VEGAJET_SPEC_CASCADE=1 \
  "$BIN" bench "$PACK" --tp 3 --ctx 512 \
  --hsaco-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco \
  --prompt "Hello" -n 128 --sweep 2
```

Why these values:

- `VJ_DS41_DSPARK=1` arms `FAST_DRAFT`, `STRAIGHT`, `ULTRA_DRAFT`, `ULTRA_V2`, `ULTRA_V3` (unless any is
  explicitly set to `0`) — gives the 53-packet Ultra V3 straight draft path.
- `VEGAJET_DSPARK_SHORTLIST="$SL"` is the **only** alias `bench` honors pre-patch; it enables the
  balanced 32K striped draft head (`vj_ds41_k7_mtp_shortlist` / `mtp_markov_shortlist_tp` path).
- `VEGAJET_DS41_VERIFY=6`: `M=2..6`, `vj_ds41_verify_m6`, `330 per-token + 471 M-token = 801` verify
  dispatches in the canonical log (`W47_4_m6_verify_promoted_all.log`), vs `351 + 471 = 822` at `M=4`.
  Also lets cascade suffix bursts up to 5 drafts (or `VEGAJET_SPEC_CASCADE_MAX=12` chained 6+6 lean
  passes, as in `BEST_DS41_ENV.sh`).
- `VEGAJET_SPEC_CASCADE=1`: required for the hybrid suffix logic in patch `0001`; without the patch it
  only maintains/commits the suffix index while DSpark runs (see §2.4).
- `VEGAJET_DS41_VERIFY=12` is **not** the default recommendation for DSpark: the neural DSpark block is
  still `dspark_block_size = 5` (5 rows; 3 rows at `M=4`, 5 rows at `M=6`), so `M=12` does not increase
  neural K without DLOOP. Historical DSpark `M=12` (`W49A_3_dspark_v3_chat_m12_cap.log`) had the same
  `351 + 471` counts as `M=4` and ran slower (`65.17` vs `70.09 tok/s` warm). Use `M=12` only for
  suffix-heavy workloads or explicit `VEGAJET_DS41_VERIFY=12` experiments.
- Note `vegajet bench` does **not** apply serve's verify=6 default; only `apply_ds41_promoted_defaults()`
  runs in bench. `vegajet serve` does default `verify=6, cascade=1, vram_kernarg=1` (and finds the
  shortlist only if one of the alias env vars is set, since the file is not beside the pack).

---

## 2. Task 1 — exact flag-by-flag answer + verified dry-run matrix

All dry-runs below used the current `build-gpu/vegajet` under a clean environment (`env -i HOME=$HOME
PATH=/usr/bin:/bin ...`), with `--tp 3 --ctx 512 --dry-run` on the read-only Recipe D pack. They open **no
device**. Logs are in `dryruns/`. While this audit ran, `core/vm_engine.cpp` briefly carried an uncommitted
W71 fast-prefill edit from another worker; patch `0001` was generated and `git apply --check`-verified
against both that working tree and clean HEAD (`df41fc7`), and does not touch those edits. The repo was
left untouched.

### 2.1 Verified dry-run commands

**Baseline reproduction (shortlist off):**

```bash
env -i HOME=$HOME PATH=/usr/bin:/bin \
  VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=0 VEGAJET_DS41_VERIFY=4 \
  /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet bench \
  $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d \
  --tp 3 --ctx 512 --dry-run
```
→ `dryruns/01_baseline_repro.log`: `TokenPlan::missing = 0`, `dspark shortlist: off`, `dry-run: PASS`.

**Recommended shortlist + M6 / M4 / M12 variants (all PASS with shortlist armed):**

```bash
SL=/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin
PACK=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
BIN=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet

for V in 4 6 12; do
  env -i HOME=$HOME PATH=/usr/bin:/bin \
    VJ_DS41_DSPARK=1 VEGAJET_DSPARK_SHORTLIST="$SL" VEGAJET_DS41_VERIFY="$V" \
    "$BIN" bench "$PACK" --tp 3 --ctx 512 --dry-run
done
```
→ `dryruns/02_shortlist_v4.log`, `03_shortlist_v6.log`, `04_shortlist_v12.log`:
`dspark shortlist: armed: 32768/129280 ids, draft head only, 3-way balanced stripes 10944/10944/10880`,
`TokenPlan::missing = 0`, `dry-run: PASS`.

**Serve dry-run (defaults + shortlist auto-report):**

```bash
env -i HOME=$HOME PATH=/usr/bin:/bin \
  VJ_DS41_DSPARK=1 VEGAJET_DSPARK_SHORTLIST="$SL" VEGAJET_DS41_VERIFY=6 \
  "$BIN" serve "$PACK" --tp 3 --ctx 512 --dry-run
```
→ `dryruns/14_serve_dspark_v6.log`:
`DS4.1 serve defaults: verify=6 cascade=1 vram_kernarg=1 shortlist=/srv/.../ds41_fr_spec_32k.bin`.

**Q2 / HEAD_Q2 combinations:**

```bash
# Works in lowering when ULTRA/STRAIGHT/FAST_DRAFT are explicitly disabled (verified PASS):
env -i HOME=$HOME PATH=/usr/bin:/bin \
  VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=0 \
  VJ_DS41_DSPARK_ULTRA_DRAFT=0 VJ_DS41_DSPARK_ULTRA_V2=0 VJ_DS41_DSPARK_ULTRA_V3=0 \
  VJ_DS41_DSPARK_STRAIGHT=0 \
  VJ_DS41_DSPARK_Q2_EXPERTS=1 VJ_DS41_DSPARK_HEAD_Q2=1 \
  VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$SL" VEGAJET_DS41_VERIFY=4 \
  "$BIN" bench "$PACK" --tp 3 --ctx 512 --dry-run
```
→ `dryruns/05_q2_headq2.log`: `TokenPlan::missing = 0`, PASS.

```bash
# With VJ_DS41_DSPARK=1 defaults (Ultra V3/Straight still on): FAILS lowering (verified):
env -i HOME=$HOME PATH=/usr/bin:/bin \
  VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_Q2_EXPERTS=1 VJ_DS41_DSPARK_HEAD_Q2=1 \
  VEGAJET_DSPARK_SHORTLIST="$SL" VEGAJET_DS41_VERIFY=4 \
  "$BIN" bench "$PACK" --tp 3 --ctx 512 --dry-run
```
→ `dryruns/06_q2_ultra_conflict.log`:
`TokenPlan::missing = 2`:
- `DSpark ultra: VJ_DS41_DSPARK_HEAD_Q2 has no bound proposal GEMV`
- `DSpark ultra: VJ_DS41_DSPARK_Q2_EXPERTS has no straight Q2/A4 expert chain`

**DLOOP M=6 dry-run (PASS in lowering only; measured dead end):**

```bash
env -i HOME=$HOME PATH=/usr/bin:/bin \
  VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_DLOOP=1 \
  VEGAJET_DSPARK_SHORTLIST="$SL" VEGAJET_DS41_VERIFY=6 \
  "$BIN" bench "$PACK" --tp 3 --ctx 512 --dry-run
```
→ `dryruns/07_dloop_v6.log`: PASS.

**Cascade+DSpark env dry-run (PASS in lowering; wiring was missing until patch 0001):**
`dryruns/08_cascade_env.log` with `VJ_DS41_DSPARK=1 VEGAJET_SPEC_CASCADE=1 ...`.

**MAX_EXPERTS sweep:** `dryruns/13_maxexp2_v4.log` (`VEGAJET_DSPARK_MAX_EXPERTS=2`) PASS.

### 2.2 Flag matrix — what actually unlocks what

| Flag / combo | Current behavior (audited in source + dry-run/tests) | Recommendation |
|---|---|---|
| `VEGAJET_DSPARK_SHORTLIST=<file>` | **Works.** Loads FR-Spec text or DSPK, validates 32768 ids / vocab 129280 / balanced 3-way stripe. Must be set under this exact name for `vegajet bench` pre-patch. | **Set** to `/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin`. This is the missing baseline flag. |
| `VJ_DS41_SHORTLIST`, `VJ_DS41_DSPARK_SHORTLIST` | Ignored by `bench` pre-patch (only `serve` maps them). `VEGAJET_DSPARK_SHORTLIST=0` fails by trying to open `"0"`. | Use `VEGAJET_DSPARK_SHORTLIST` immediately; apply patch 0002 to fix aliases and off-values. |
| `VJ_DS41_DSPARK_Q2_EXPERTS=1` | A **real** Q2-expert path exists in lowering and CPU tests (`test_ds41_dspark_lean_q2`: PASS, top-1 5/5 synthetic; dryrun 05 PASS). But: (1) it conflicts with Ultra V3/Straight auto-set by `VJ_DS41_DSPARK=1` → lowering `missing=2`; (2) **hard KFD quarantine** in `VmEngine::create` (`core/vm_engine.cpp:1296-1308`) refuses `VJ_DS41_DSPARK_Q2_EXPERTS=1` live unless `VJ_ALLOW_QUARANTINED=1`; `BEST_DS41_ENV.sh` lists it as quarantined. | **Do not arm live** until the KFD/BAR0 hazard is cleared and the Ultra conflict is resolved. It is not a safe `<1.5 ms` unlock today. |
| `VJ_DS41_DSPARK_HEAD_Q2=1` | Allocates/uploads a separate Q2 draft head copy (`RankState::draft_head_q2_va`, ~68 MiB/rank) at `vm_engine.cpp:2726-2736, 3706-3728`, but **no proposal dispatched kernel consumes `draft_head_q2_va` / `draft_head_q2_meta_va`** (grep only finds the alloc/upload). It is a dead allocation, not a speedup, and also conflicts with Ultra lowering. | **Off.** Needs binder work to consume the Q2 image before it can help. |
| `VEGAJET_DSPARK_MAX_EXPERTS=3` | Default is already `3` (`kDsparkDefaultMaxExperts = 3u`); setting `=3` is a **no-op**. Valid cap range is 1..3; `=2` caps the DSpark router to top-2 and renormalises kept weights (CPU test); `<3` is a quality trade-off, not required for speed if draft is memory-loaded. | Leave default 3 (full top-3) unless deliberately trading draft quality for speed with `=2`. |
| `VJ_DS41_DSPARK_MARKOV` | **Does not exist in the repo** (zero grep hits). The Markov head (embed + head + 5-step chain, `dspark_markov_rank=256`) is unconditional in the DSpark forward head; Ultra V3 fuses embed+GEMV+argmax into `vj_dspark_markov_step_v3`. Setting this env var has no effect. | No flag needed / ignore. |
| `VJ_DS41_DSPARK_DLOOP=1` | Exists (`ds41_dspark_dloop.hpp`); requires `VEGAJET_DS41_VERIFY>=5` and Ultra draft. At `M=6` extends K=3→5 when a log-prob gate passes. **Measured live W41_3: `dloop_loops=8 dloop_accepted=0` (0% Stage-2 acceptance)**, and gate/seed overhead ~64-66 ms. Also `PROVEN_MOVES_AND_DEAD_ENDS.md` lists zero-shot DLoop as a dead end. | **Keep off.** There is no free K=5..6+ neural drafting today; the neural DSpark block is capped at 5 rows (`dspark_block_size=5`). |
| `VEGAJET_SPEC_CASCADE=1` + `VJ_DS41_DSPARK=1` | In current `vm_engine.cpp`, the DSpark branch (`if (dspark || dfly2...)` at ~24515) executes first and **never calls `cascade.decide()` or `cascade.extension_after()`**; it only calls `cascade.commit()` for history. So on DSpark-capable cycles SuffixTrie drafts are **not used**; the CPU index is maintained but ignored. Historical `S3Z_dspark_pmin55_cascade...log` shows `spec_cascade` armed and all `dspark_prof` submissions neural. | **Apply patch 0001** to wire real hybrid: (a) confirmed `SUFFIX_ONLY` cycle skips the GPU DSpark proposal and verifies the CPU suffix chain (0.00 ms draft); (b) still updates DSpark window via `step_batch`; (c) otherwise appends a confident suffix continuation after the neural DSpark prefix into the same verify batch. Lossless because verification is unchanged. |
| `VJ_DS41_DSPARK_FAST_DRAFT=1` | Auto-set by `apply_ds41_promoted_defaults()` when `VJ_DS41_DSPARK=1`. Adds single pre-baked AQL replay planning/validation and assumes 32K shortlist rows in lowering (`mtp_fast ? kShortlistRows : ...`); does **not** itself load a shortlist file — the runtime still needs `armed_path()` nonempty. `test_ds41_dspark_fast_draft` CPU parity PASS. | Keep on (default under `VJ_DS41_DSPARK=1`) **and always set `VEGAJET_DSPARK_SHORTLIST`**. |
| `VEGAJET_DS41_VERIFY=4/6/12` | `4`: baseline `M=2..4`, `673` launches → `351 per-token + 471 M-token = 822` verify dispatches, `vj_ds41_verify_m4`. `6`: `M=2..6`, canonical log `599` launches → `330 + 471 = 801`, `vj_ds41_verify_m6`; supports cascade suffix bursts up to 5 (and `VEGAJET_SPEC_CASCADE_MAX=12` chained 6+6 passes). `12`: `M=2..12`, `vj_ds41_verify_m12`; historical DSpark log still `351 + 471` counts and slower step; neural DSpark K remains 5 (block size 5) unless DLOOP. | Default **`6`** for DSpark general tasks; use `4` for A/B against baseline; use `12` (or `6` + `VEGAJET_SPEC_CASCADE_MAX=12`) only for suffix-heavy workloads. |
| `PMC_KILL + MACRO_FUSE + AR_V5` (`VJ_DS41_VERIFY_PMC_KILL`, `..._MACRO_FUSE`, `..._AR_V5`) | Auto-armed by `apply_ds41_promoted_defaults()` whenever `VEGAJET_DS41_VERIFY >= 2`. Baseline log's `+ verify_sol_v2` proves promoted defaults were active, so these were already on. Explicit exports are fine for reproducible scripts but change nothing when defaults are on. | Keep promoted defaults; explicit export is optional/reproducible. |
| `VEGAJET_DSPARK_P_MIN` | Optional cumulative confidence truncation (K=1..5). Historical `p=0.55` run (`S3Z`) truncated 92/98 cycles to K=1 and dropped to ~40 tok/s. Default 0 (off). | Leave off initially; sweep only after shortlist+fresh-bank+cascade baseline. |

### 2.3 Baseline 51.69 tok/s — concrete attribution

- Missing shortlist is the one env/alias defect demonstrated by the log: baseline ran the full-vocab
  draft head path and the un-gathered/compact head was not used (`dspark shortlist: off`). Compare
  `wave44d_w45cfix_live/W44D_2_dspark_chat_ultra_v3.log` (same 673 launches / 351+471 / 53-packet Ultra V3
  straight, **shortlist armed**): `70.09 tok/s` warm with `3.52 ms/submission` draft and
  `37/55 first_matches`, `73/55 accepted` (E≈2.33). Baseline was `51.69 tok/s` on a 64-token decode window
  (`19.35 ms/token`) — a ~35% slowdown consistent with full-vocab draft head and/or prompt-specific
  acceptance; the shortlist omission is independently confirmed by the log.
- `VJ_DS41_DSPARK_MARKOV`, HEAD_Q2, and "MAX_EXPERTS=3 speedup" are non-levers in this tree; Q2_EXPERTS is
  quarantined/conflicting; DLOOP is measured 0% accepted; SuffixTrie currently bypassed on DSpark cycles.
- Physics ceiling (from `w71_opus_dspark_draft_accept/logs/spec_physics.json`): with the measured mis-pruned
  drafter `E(K3)=2.327`, `draft 3.52 ms`, `verify M4 29.56 ms` gives 70.4 tok/s; fixing acceptance to
  DS-V3 MTP class (`a1=0.85`) gives `97.7 tok/s` at K5 with current verify, and **300+ tok/s requires both**
  the fixed drafter and verify down to ~14 ms (b2 regime: `K5=300.4 tok/s`, `K3=284.6`), or cascade suffix
  bursts at 300-450 tok/s (`c`/`b2` S3 rows). The shortlist + M6 + hybrid cascade + fresh full-bank drafter
  are the practical path toward that; verify-kernel latency remains the dominant term.

---

## 3. Task 2 — 44/128 mis-pruned drafter and clean MTP side-pack overlay

### 3.1 What is wrong in the shipped Recipe D pack

Read-only base pack `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`:
`18110` entries, `94,433,582,856 B` payload (94.43 GB) in one shard, plus external Engram.

Python inspection of `pack.idx` (`tools/read_pack_idx.py` from w71):

- `mtp.*` entries total `478`:
  - `396` routed-expert entries = `3 stages × 3 roles (w1/w2/w3) × 44 experts`.
  - Expert ids present are sparse `[3, 7, 9, 10, 13, ..., 134, 135]` (44 ids), not `0..127`.
  - `82` non-expert mtp entries (attention, gate/router, shared experts, main_proj, markov/confidence, etc.).
- Each mtp stage router `mtp.N.ffn.gate.weight` has `128` rows (checkpoint declares 128 experts); the
  pack only carries 44 expert banks because the original packer applied layer 0's `136-of-384` keep list
  to the `mtp.N.ffn.experts.*` names (no `.layers.<N>.` in the name → `layer_of()` failed and left
  `layer = 0`). `WeightStreamer::open` then prunes the 128-row mtp router down to the 44 kept source ids
  and remaps the 44-bank to dense 0..43, so DSpark can still execute but routes among an arbitrary
  44/128 subset with renormalised weights — the low-acceptance drafter in Opus #3's S0 measurement.
  `w71`'s `test_w71_mtp_full_bank` reproduces both the legacy sparse remap and the desired dense-bank
  no-remap path; it passes (`test_w71_mtp_full_bank: OK`).

### 3.2 What `0001-vj_fp8_pack-mtp-prune-has_layer-guard-only-prefix.patch` fixes

Verified against `w71_opus_dspark_draft_accept/patches/src/vj_fp8_pack.cpp` and `.orig`:

1. Adds `--only-prefix P`: filters source tensors to names starting with `P` (e.g. `mtp.`) before
   planning/conversion, so a drafter-only side pack can be written without reading/packing backbone
   tensors. Scale companions share the prefix and survive.
2. Changes the pruning guard from `if (has_expert && !keep_by_layer.empty())` to
   `if (has_expert && has_layer && !keep_by_layer.empty())`. `mtp.N.ffn.experts.<id>` has no layer id,
   so it no longer falls into block 0's keep list and no longer gets re-indexed to sparse layer-0 slot
   positions. Full 128-expert banks stay dense `0..127` matching the 128-row router.

Evidence from the two packer dry-run logs:

- Original: `experts : 136 of 384 kept per block, 30516 expert tensor(s) dropped, 16716 re-indexed`
- Patched:  `experts : 136 of 384 kept per block, 29760 expert tensor(s) dropped, 16320 re-indexed`
- Difference: `-756` dropped = `3 stages × 3 roles × 84` restored drafter experts; `396` fewer re-indexed
  (the 44×9 kept mtp entries no longer renamed). Backbone pruning is unchanged.

The existing w71 side pack `work/side_mtp0_e16/` contains only 3 tensors for
`mtp.0.ffn.experts.16.w1/w2/w3` (`15,482,928 B`, Q3_DOT8 g64, 2304×5120 / 5120×2304, 5,160,976 B each),
which matches the base geometry/format exactly. Running the overlay tool's `--check-only` correctly
refuses it (side bank not dense full 128); `--allow-partial --check-only` plans `-396 base, +3 side`
but such an overlay is not runnable (missing 125 experts × 3 stages).

### 3.3 Can a clean MTP side-pack overlay be loaded without touching the 88.6 GB base?

**Yes — by design, with no engine C++ change.** `tools/build_mtp_overlay.py` produces an overlay
directory:

- `pack-0000.vjdata` → symlink to the read-only base shard (base payload untouched);
- `pack-0001.vjdata` → symlink (or `--copy`) to the side pack shard;
- `pack.idx` → merged: base entries minus the `396` `mtp.N.ffn.experts.*` entries, plus the side pack's
  `1152` dense expert entries with offsets rebased by `base_total` (shards are concatenated in order by
  `WeightStreamer`);
- `pack.json` → base manifest with updated `data.shards/data.bytes` and a `w71_overlay` provenance note;
- other base files (`config.json`, tokenizer, `encoding`, `engram_hash_tables.bin`) → symlinks;
- `ds41_fr_spec_32k.bin` → symlink if `--shortlist` is passed so serve auto-detection finds it beside
  the overlay.

Why the engine needs no change: with dense names `0..127`, `pack_expert_ids(mtp)` reports 128,
`WeightStreamer` sees the bank contiguous `0..127`, and the load-time router remap
(`pe.rows <= kept` in `core/vm_weight_upload.cpp`) is skipped — routing is the checkpoint's own top-3
of 128. `test_w71_mtp_full_bank` verifies `pack_expert_ids == 0..127`, router rows stay identity, and
the dense bank aliases `ne[2] == 128` (`test_w71_mtp_full_bank: OK`).

**Build commands (to run on a volume with ≥8 GiB free):**

`/srv/dev-bulk` currently has only **1.4 GiB free** (side full payload ≈ `1152 × 5,160,976 =
5,945,444,352 B` = 5.54 GiB for expert weights alone, plus non-expert mtp tensors; overlay adds
`+3,901,697,856 B` ≈ 3.63 GiB over the sparse base, ~1.21 GiB per TP rank). `/tmp` on `/` has 191 GiB
free. The overlay directory itself is tiny (`pack.idx` ~1.7 MB + symlinks), so you can keep the side
shard in `/tmp` and the overlay under this directory.

```bash
PK=/srv/dev-bulk/vj-ds41-swarm/w71_opus_dspark_draft_accept/build/vj_fp8_pack_w71
SRC=$MNT/e/models-test/deepseek-v4.1-flash-1214          # 48 shards, 475 GiB, read-only source
BASE=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
SL=/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin

# 1) Full dense mtp. side pack (writes ~6.5 GB; --fmt q3 --group 64 match Recipe D Q3_DOT8 g64;
#    use --dry-run first if you only want to inspect the plan)
"$PK" "$SRC" --out /tmp/ds41_side_mtp_full \
  --only-prefix 'mtp.' --fmt q3 --group 64 \
  --trunk-w4 --head-w4 --threads 8 --write-index

# 2) Overlay directory (tiny; base shard only symlinked, read-only)
python3 -I /srv/dev-bulk/vj-ds41-swarm/w71_opus_dspark_draft_accept/tools/build_mtp_overlay.py \
  --base "$BASE" --side /tmp/ds41_side_mtp_full \
  --out /srv/dev-bulk/vj-ds41-swarm/w72_pi_dspark_turbo/overlay_recipe_d_mtp_full \
  --shortlist "$SL"

# 3) CPU-only verification of the merged plan (no device)
/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet bench \
  /srv/dev-bulk/vj-ds41-swarm/w72_pi_dspark_turbo/overlay_recipe_d_mtp_full \
  --tp 3 --ctx 512 --dry-run
```

The overlay builder refuses to write unless every stage `mtp.0/1/2` has the dense full 128-expert bank
with matching geometry/format/group/bytes; its summary should read `-396` base and `+1152` side entries.
Expected dry-run: `TokenPlan::missing = 0`, `dry-run: PASS`, and (after the overlay) DSpark routing over
all 128 experts instead of 44.

**Status note:** I did not write the 6.5 GB side shard in this session (volume space + a full-source
dry-run scan exceeded the 180 s tool timeout; the empty `logs/side_full_mtp_dryrun.log` is that aborted
probe). Independent verifications performed: patched packer binary builds and runs; existing e16 side
pack demonstrates exact Q3_DOT8 g64 side geometry matching the base; overlay tool check-only correctly
rejects partial side packs and plans the merge; `test_w71_mtp_full_bank: OK` proves the engine's
dense-full-bank load/no-remap path.

---

## 4. Task 3 — minimal C++ patches and verification status

### Patch 0001 — `patches/0001-vm_engine-dspark-suffix-cascade-hybrid.patch` (required)

Touches only `core/vm_engine.cpp` ~24517-24735, inside the existing DSpark/DFly2 verify branch:

- Calls `cascade.decide()` once per DSpark-capable cycle when `sc_cfg.enabled` (currently `decide()` is
  never reached because the DSpark branch jumps straight to its own verify and `continue`s).
- If `DraftSource::SUFFIX_ONLY` with a non-empty suffix chain: sets `K` to the suffix length capped by
  `room` (`batch_M - 1`), sizes `dd` for `K`, fills `dd` from the suffix draft, and **skips
  `run_token_program` (the GPU DSpark proposal)**. `step_batch` verifies the suffix tokens greedily as
  usual; because `step_batch` recomputes `r.dspark_window` from `prior.end == pos0` whenever
  `!st[0].dspark_ids.empty()`, the next neural DSpark cycle remains correctly seeded.
- Otherwise, after the normal GPU DSpark proposal (including confidence truncation / DLOOP), appends
  `cascade.extension_after(dd, room - K)` tokens into the same verify batch (free suffix continuation,
  capped by `sc_cfg.max_draft`, `min_match` gate), preserving `draft_probs_n` for the original neural
  draft slots.
- Verification remains unchanged and lossless (same `step_batch`, same greedy commit; suffix drafts are
  just another draft source; shorter acceptance simply commits the verified prefix).
- Disabled/unaffected when `VEGAJET_SPEC_CASCADE=0` or DSpark is not active.

Verification done offline: `git apply --check` OK; `g++ -fsyntax-only` with the exact build flags
(`-std=c++17 -Wall -Wextra -Wpedantic -fopenmp -I...`) exits 0 (only pre-existing unused-variable
warnings in untouched code). Not live-tested (no device access in this task).

### Patch 0002 — `patches/0002-shortlist-env-aliases-and-off.patch` (recommended)

Touches `core/dspark_shortlist.cpp::armed_path()` and `core/vm_lower_ds41.cpp::env_shortlist_rows()`:

- Honors all three documented names in bench/lowering/engine:
  `VEGAJET_DSPARK_SHORTLIST`, `VJ_DS41_DSPARK_SHORTLIST`, `VJ_DS41_SHORTLIST`;
- Treats `0/off/false/no` as disabled (empty path / 0 rows), fixing the current `=0` dry-run FAIL.

Verification: `git apply --check` OK; `g++ -fsyntax-only` exits 0; no live run needed for the logic.
Without this patch, the immediate live recipe in §1 works by setting `VEGAJET_DSPARK_SHORTLIST`
directly.

### What deliberately is *not* patched

- `VJ_DS41_DSPARK_Q2_EXPERTS`: remains quarantined on KFD in `VmEngine::create`. Do not bypass
  `VJ_ALLOW_QUARANTINED` on the rig without an offline safety fix/audit. Its lowering also conflicts
  with Ultra V3/Straight defaults unless those are explicitly disabled.
- `VJ_DS41_DSPARK_HEAD_Q2`: the Q2 draft-head copy is allocated/uploaded but has no consumer in the
  proposal binder; wiring it would require a separate binding/dispatch patch and still collides with
  Ultra V3. It is currently a no-op memory cost.
- `VJ_DS41_DSPARK_MARKOV`: no such env exists; the Markov head is already built into the forward head
  (V3 fuses it into `vj_dspark_markov_step_v3`).

---

## 5. Staged artifacts

```
w72_pi_dspark_turbo/
├── REPORT.md
├── patches/
│   ├── 0001-vm_engine-dspark-suffix-cascade-hybrid.patch   (apply-check OK, -fsyntax-only OK)
│   └── 0002-shortlist-env-aliases-and-off.patch            (apply-check OK, -fsyntax-only OK)
├── dryruns/
│   ├── 01_baseline_repro.log                 shortlist off, PASS
│   ├── 02_shortlist_v4.log                   armed, PASS
│   ├── 03_shortlist_v6.log                   armed, PASS
│   ├── 04_shortlist_v12.log                  armed, PASS
│   ├── 05_q2_headq2.log                      Q2+HEAD_Q2 with Ultra/Straight/Fast off: PASS
│   ├── 06_q2_ultra_conflict.log              Q2+HEAD_Q2 with Ultra on: FAIL missing=2
│   ├── 07_dloop_v6.log                       DLOOP lowering: PASS
│   ├── 08_cascade_env.log                    cascade+DSpark lowering: PASS
│   ├── 09_dspark_default_noshortlist.log     VJ_DS41_DSPARK=1, no shortlist: PASS, shortlist off
│   ├── 10_serve_defaults.log                 serve defaults (no shortlist)
│   ├── 11_serve_shortlist_v6.log             serve defaults + env shortlist, verify=6
│   ├── 12_serve_shortlist_v12.log            serve defaults + env shortlist, verify=12
│   ├── 13_maxexp2_v4.log                     VEGAJET_DSPARK_MAX_EXPERTS=2, PASS
│   ├── 14_serve_dspark_v6.log                VJ_DS41_DSPARK=1 + shortlist serve dry-run, PASS
│   ├── 15_alias_VJ_DS41_DSPARK_SHORTLIST.log bench ignores VJ_DS41_DSPARK_SHORTLIST (off)
│   └── 15_alias_VJ_DS41_SHORTLIST.log        bench ignores VJ_DS41_SHORTLIST (off)
└── logs/
    └── side_full_mtp_dryrun.log              (0 B; aborted full-source scan >180 s)
```
