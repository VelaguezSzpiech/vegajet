# LANDMINE_AUDIT.md — End-to-End Readiness & Safety Gate Audit

**Auditor:** `w27-readiness-audit` (independent)
**Date:** 2026-12-14
**Scope:** all deliverables under `/srv/dev-bulk/builds/vj-ds41-1214/w{1..26}-*`, the 17 Day-1
landmines `L1`–`L17` (`w8-xray-extrapolation/PREEMPTIVE_OPT_CHECKLIST.md` §3), the `gpuq`
runbook safety gates, and the storage/download state.

## 0. Method, and what this audit did *not* do

**Zero GPU execution.** No access to `/dev/kfd`, no `gpuq`, no `rocm-smi`, no GPU kernel ever ran.
Nothing outside `$WORK` (`w27-readiness-audit/`) was created or modified. Every claim below is
either (a) a static reading of a file, (b) a compile-only or ELF-level measurement I performed
here, or (c) a CPU probe that touches no model volume for writing.

Three things were *executed* by this audit, all offline:

| Action | Command surface | Why it is safe |
|---|---|---|
| ELF/ISA gate sweep over all 105 `.hsaco` | `scratch/hsaco_sweep.py` → `scratch/gate/sweep.json` | reads object bytes only |
| O_DIRECT alignment probe on `$MNT/ai-active` | `os.open(O_RDONLY|O_DIRECT)` + `preadv` | read-only; no file created |
| `df`/`shutil.disk_usage` storage math | — | no writes |

Toolchain actually used for the gate: **TheRock 7.12** (`$HOME/therock-7.12`, HIP
`7.12.60610-393beba96`, AMD clang `22.0.0git`) disassembly via its `llvm-objdump`, kernel metadata
via `/opt/rocm-6.4.1/llvm/bin/llvm-readobj` (TheRock ships no `llvm-readobj`; its reader parses
clang-22 `NT_AMDGPU_METADATA` correctly), and the repository's own audited checker
`hsaco_audit.py` in `--default-class tiled --json` mode.

> **Caveat that applies to the whole document:** no number anywhere in this project is a silicon
> measurement of DS41. `w14` ran nothing on a GPU ("No GPU was touched"); `w18` reports
> "parity impossible: lowering-only"; `w12`'s headline `-400…-1000 us/tok` is self-declared an
> estimate; `calibrated_ds41_sim.py` has zero DS41 anchors. This audit can therefore *close* a
> landmine only where the artefact itself is the evidence (static binary, schema, arithmetic).
> Anything requiring the model to run is `NEEDS LIVE GPU CHECK`.

---

## 1. Verdict summary

| Status | Count | Landmines |
|---|---:|---|
| **CLOSED** (with file/test proof) | **1** | `L2` (DS41 shipping object set only) |
| **OPEN** (exact fix stated) | **9** | `L3 L4 L7 L8 L9 L10 L15 L16 L17` |
| **NEEDS LIVE GPU CHECK** (`gpuq`) | **6** | `L1 L5 L6 L13 L14` + `L2`'s run-time half |
| **N/A for this tree** | **1** | `L11` (kernel absent) |

One line each, then the detail:

| id | landmine | verdict | one-line reason |
|---|---|---|---|
| L1 | Slot-1 doubling | **NEEDS LIVE GPU** | twin proves `M=6 ≡ 6×M=1` at `d=256`; real `d=5120` exercises the `readfirstlane` path at 20× the address range |
| L2 | ISA/resource gates | **CLOSED** (shipping set) / **OPEN** (w24 `new/`) | 105 objects swept, DS41 shipping set 0 spills/0 scratch/0 `lds_dword`; `w24/hsaco/new` regressed to **48 B scratch on 8/9 kernels** |
| L3 | `rms_norm_eps=1e-20` | **OPEN** | real value confirmed `1e-20`; guard exists but no fp16 all-zero-row test was ever written |
| L4 | Engram layer-1 window | **OPEN** | `w19`'s two-region reader exists and is bit-exact but **is not wired**; engine still ships the broken 264-byte reader |
| L5 | BAR0 flag aliasing `M>=4` | **NEEDS LIVE GPU** | never reachable on the twin (`ar_tiles=6`, limit 64; real needs 120) |
| L6 | BAR0 `M>1` hazards | **NEEDS LIVE GPU** | no evidence of any kind |
| L7 | Silent feature disable | **OPEN — launch blocker** | coverage line works and proves it: **`mla 0/13 layers straight (7 shapes, 0 registered)`**, every class on generic fallback, yet the plan still **exits 0** |
| L8 | Prefetch/VGPR A/B hygiene | **OPEN** | not one alternating warm A/B exists in the project |
| L9 | Source/binary skew | **OPEN** | no per-object `source path + sha256` register exists |
| L10 | RoPE layout | **OPEN** | no CPU test against `apply_rotary_emb`; no layout decision recorded |
| L11 | `vj_dfly2_fast` blockers | **N/A** | kernel exists only in the w8 analysis doc, not in the tree; `w6`'s 8+8 `__syncthreads` and zero `!=` spins verified |
| L12 | Numerics silently wrong | **OPEN** | all five real values confirmed in `config.json`; no engine parity against them |
| L13 | TP asymmetry | **NEEDS LIVE GPU** | arithmetic confirmed (22/21/21, 3/3/2, 43094/43093/43093); nothing measured |
| L14 | Memory budget | **NEEDS LIVE GPU** | never measured; `harness_state/` does not exist |
| L15 | Engram shards unverified | **OPEN** | shards 47/48 are **not on this box at all** |
| L16 | Measurement hygiene | **OPEN** | no warm A/B; four reports contain numbers that do not reproduce |
| L17 | Ling 3/3 token identity | **OPEN** | the string "3/3 runs token-identical" appears nowhere |

---

## 2. `L2` — ISA / resource gates (the only fully CLOSED landmine)

Required by the register: `s_bfe_i64 = 0`, `lds_dword = 0`, `buffer_wbinvl1 = 0`, **0** SGPR/VGPR
spills, `vgpr <= 64`, `.text <= 24,576 B`, `hidden_block_count_x == kernarg_bytes`.

### 2.1 Sweep result — 105 objects, 99 PASS, 6 FAIL

Full machine-readable table: `scratch/gate/sweep.json`. Reproduce with:

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w27-readiness-audit
python3 scratch/hsaco_sweep.py /srv/dev-bulk/builds/vj-ds41-1214 scratch/gate
```

Verdict column is per-kernel `.text <= 24576`, `vgpr <= 64`, `private_segment == 0`,
`vgpr_spill == 0`, `lds_bad == 0`, `lds_dword == 0`, `s_bfe_i64 == 0`, `buffer_wbinvl1 == 0`.

**The six failures, all classified:**

| object | why it fails | is it shipping? |
|---|---|---|
| `w16/hsaco-orig/rocm641/vj_mla_olora_sliding_delta.hsaco` | `.text 24,936 > 24,576`; `VGPR 88 > 64` | **No — archived "before" baseline.** `STEP0_REPORT.md:102` keeps unmodified originals in `hsaco-orig/`; `:124` states "the unsplit originals fail the same audit". Its existence is the *proof* the fix worked (`:109` VGPR 88 → 46/47). |
| `w16/hsaco-orig/therock/vj_mla_olora_sliding_delta.hsaco` | `VGPR 89 > 64` | same — archived baseline |
| `w24/hsaco/base/vj_universal_vm_base.hsaco` | `buffer_wbinvl1 = 16` | pre-existing engine debt, present *before* w24's edit |
| **`w24/hsaco/new/vj_universal_vm_new.hsaco`** | **`private_segment = 48 B` on 8 of 9 kernels**, VGPR 56→61, `buffer_wbinvl1 = 16` | **YES — this is the wired DS41 engine object, and it is a real regression** |
| `w6/build/vj_verify_tropical_argmax_tp3.hsaco` | `VGPR 73` (kernels at 69 / 72 / 73) | superseded by `w21`'s shortlist (VGPR 45), but still self-declared open |
| **`w14/hsaco-rocm641/vj_moe_dot8.hsaco`** | **`private_segment = 28 B` + VGPR spill** (`vj_moe_gu_dot8_kernel` 28 B, `vj_moe_down_dot8_kernel` 12 B, `vj_moe_gu_q3_kernel` 8 B); the object's own audit line also says `barrier leaves buffer_wbinvl1_vol unordered` | **No — rocm641-only build.** The TheRock 7.12 counterpart `w14/hsaco-therock/vj_moe_dot8.hsaco` is **clean** (0 scratch, 0 spill), so this is the known 6.4.1-vs-7.12 divergence and is exactly why TheRock is the qualified toolchain |

Two things worth stating explicitly, because they change how you read the tool output:

1. **`hsaco_audit.py`'s own `ok` flag does not gate `buffer_wbinvl1`.** It reports
   `w24/hsaco/base` as `ok: true` with `failures: []` while the disassembly contains **16** plain
   `buffer_wbinvl1` instructions (plus 42 correct `buffer_wbinvl1_vol`). My verdict is stricter than
   the shipped tool because `L2` requires `buffer_wbinvl1 == 0`. Under the shipped tool's reading,
   only **5** objects fail; under the landmine register's reading, **6** do.
2. **The two `w9` objects are not failures.** `w9/build/*.hsaco` are `__CLANG_OFFLOAD_BUNDLE__` fat
   binaries, so the C++ `vj_hsaco_gate` rejects them with "not an ELF file". Unwrapped, both PASS
   (VGPR 12 and 62, 0 scratch). That is a limitation of the gate binary, not a defect in `w9` — but
   it means **the shipped gate silently cannot see offload-bundle objects at all**.

### 2.2 The one open regression, with exact numbers

`w24`'s wiring pass changed the universal VM's per-kernel resources:

| kernel | base VGPR / scratch / .text | new VGPR / scratch / .text |
|---|---|---|
| `vj_vm_attn_block` | 56 / 0 / 22,184 | **61 / 48 / 22,204** |
| `vj_vm_qsa_block` | 56 / 0 / 24,516 | **61 / 48 / 24,536** |
| `vj_vm_mla_block` | 62 / 0 / 23,404 | **62 / 48 / 23,480** |
| `vj_vm_index_block` | 52 / 0 / 19,636 | **61 / 48 / 19,788** |
| `vj_vm_engram_block` | 56 / 0 / 19,176 | **61 / 48 / 19,196** |
| `vj_vm_ffn_block` | 61 / 0 / 20,560 | **61 / 48 / 20,580** |
| `vj_vm_ffn_iq_block` | 56 / 0 / 16,116 | **61 / 48 / 16,136** |
| `vj_vm_aux_block` | 60 / 0 / 10,836 | **61 / 48 / 10,836** |
| `vj_vm_gdn_block` | 60 / 0 / 24,352 | 60 / 0 / 24,352 (unaffected) |

**Fix needed:** the `48 B` private segment means `hsaco_audit.py` reports
`failures: ['private segment/spill']` — a hard `L2` violation (`private_segment_fixed_size must be
0`). It is caused by the new per-block wiring raising register pressure past the point where clang
keeps everything in VGPRs. Either re-tile the affected blocks, add
`__launch_bounds__(<wg_x>, 4)` and re-measure, or drop the added state to LDS/constants. Also note
`vj_vm_qsa_block` is at **24,536 B = 40 B of headroom** (its own `hsaco/new.sz` records the same),
so there is no room for further wiring without a split.

### 2.3 What *is* clean

The DS41 production object set — `w24/hsaco/new2/{vj_ds41_cand,vj_ds41_hc,vj_mla_kv_ring,
vj_mla_olora_mt4}.hsaco` and `w16/hsaco-new/therock/*` (17 objects, TheRock 7.12) — is
**all PASS**: 0 spills, 0 scratch, `lds_dword=0`, `s_bfe_i64=0`, `buffer_wbinvl1=0`, max VGPR
**63** (`olora_wo_a<8>`), max single-kernel `.text` **21,224 B** (router `r6k6`).

`w16/HSACO_SPLIT_GATE_TABLE.md` independently records `OBJECTS: 34, FAIL: 0` for both toolchains,
and `w18`'s `hsaco-split-build/{audit_therock,audit_rocm641}.txt` re-derive 17 PASS each.

### 2.4 Two gate defects that let a regression through

1. **The gate does not evaluate `.text` per kernel in its PASS column.** `w15` Step 0.4 flagged
   this; it is still true — the `vj_hsaco_gate` summary prints `max code=…` but the shipped
   `hsaco_gates.txt` manifest gates only VGPR class, private segment and hard-coded ceilings.
   My sweep enforced `.text` explicitly, which is how `w6`'s **object-level** `.text` total of
   **25,608 B** becomes visible. Every individual `w6` kernel is under the limit (max 14,124 B),
   so the per-kernel reading passes — but a loader that maps the whole `.text` section is being
   handed 25,608 B. `w6/REPORT.md` §3 labels that column "per kernel"; it is the object total
   repeated on each row. **Decide which reading is normative and encode it.**
2. **Unclassified kernels hard-fail instead of defaulting.** Running the stock gate over new
   kernels aborts with `not listed in ops/kernels/hsaco_gates.txt`. 105 objects cannot be gated
   with the shipped manifest; `w18` §8 already noted w6/w9/w12/w14 kernels were never ported into
   `hsaco_gates.txt`.

---

## 3. Tracked sub-audits the brief called out

### 3.1 `w19` two-region Engram vs `w5`/`w9` interleaved layout — **OPEN, and it is the engine that is wrong**

The finding is real and `w19`'s fix is real, but **the fix is not in the engine**.

- `w14` §4.6 stated it plainly: *"w5/w9 assume 264-byte interleaved rows … Needs either an
  interleave-repack step (~203 GB of writes) or a two-region read. **Not fixed.**"* and
  `claude.log`: *"I found this by reading the code, not at runtime, and did not fix it."*
- `w19` built `TableSource::two_region_from_safetensors()` + `split_address()` +
  `prefetch_rows()`, reading the two real tensors in place. Proof: **330,652 gathered lookups
  byte-compared, 0 mismatches**, plus 8,165 golden records, and `build/verify.log` is reproducible
  (`cmp` of `verify.log` vs `verify_repro.log` → identical).
- **Verified here:** `grep -c two_region` gives **8** in
  `w19-engram-two-region/vj_engram_iouring.hpp`, and **0** in
  `w14-ds41-e2e-integrate/src/core/vj_engram_iouring.hpp`,
  `…/vj_engram_iouring.cpp`, and `w9-prefill-grouped-engram/vj_engram_iouring.hpp`.
  The engine copy still documents `row_bytes_ = 264` and the
  `{"model-00047-of-00048.safetensors", 1, off1, 384006168, 264}` initialiser, i.e. **the exact
  layout `w19` proved reads the wrong bytes at row 1 and drifts 8 B per row.**

**Exact fix:** port `w19`'s `TableSource` + `split_address()` + `prefetch_rows()` into
`w14/src/core/vj_engram_iouring.{hpp,cpp}` (or delete that copy and consume `w19`'s header), set
`Config::align = 0` on the preadv path (the `w19`-found out-of-bounds bug), and rebuild. The
caller must also raise `queue_depth` to ~2× the row batch, because one row is now two reads.

**The 203 GB repack is avoidable and should stay avoided**: `w19` measured it at
**≈958 s (16.0 min)** at 387 MB/s write, versus 0 B for the two-region path. Its cost is latency
(**M=1 +56.7 %, M=6 +77.8 %, M=512 +26.5 %**; ±0.0 % warm-LRU).

### 3.2 `w20` planar → row-interleaved repack for `w12` — **built and proven in w20, NOT consumed by w12**

- Tests genuinely pass: `w20/logs/parity_repack.txt` ends `PASS (0 failures)`, **21 cases**,
  best relL2 **5.81e-08**, worst **7.58e-08**, cos `1.000000`, on **real shard-5 weights**.
  Gate 3 is the strong one — the re-quantiser reproduces stored `.vjpack` bytes bit-for-bit
  (3,686,416 B and 5,160,976 B identical), and Gate 2 is sha256-identical to `w16`'s decoder.
- **But `w12` has zero reference to it.** `grep -rIl 'planar_repack|subwave_planar'` across the
  whole tree returns only six `w20` files. The include direction is the reverse:
  `vj_subwave_planar_repack.hpp:41` is `#include "vj_subwave_dot8_common.hpp"` — i.e. w20 depends
  on w12, not the other way round. So `w14` §4.7 ("repack not implemented") is closed **as a
  deliverable** and still **open as an integration**.
- Consequence to respect: `w12` is compile-only. Its `-400…-1000 us/tok` is explicitly an
  estimate; the 14 kernels have never executed. `w12` also has **no Q2 `DOT8` kernel**, so the
  routed `w1`/`w3` repack path is untested (`w20` §1.3).

**Exact fix:** have `w12`'s uploader call `vjsw::planar_repack_row_interleaved()` at H2D time
(one extra `memcpy` per plane per row, guard words dropped), then re-run `w20/run_all.sh` from
inside `w12` to prove the link. Until then, treat the `.vjpack` → local-image path as unbridged.

### 3.3 Storage math on `$MNT/ai-active` — **PASS, with a filesystem caveat that matters**

Measured:

```
filesystem   /dev/nvme2n1p2   type ntfs3   (kernel 7.0.0-44-generic, logical sector 512 B)
free         318,163,197,952 B  = 318.16 GB = 296.31 GiB   (snapshot; box is live)
```

The brief's "297 GB free" is the **GiB** figure (296.31 GiB). Use decimal GB for the arithmetic:

| item | bytes | GB | GiB |
|---|---:|---:|---:|
| free (snapshot) | 318,163,197,952 | 318.16 | 296.31 |
| Engram, 2 layers (`layers.{1,14}.engram.embed.{weight,scale}`) | 202,758,032,400 | **202.76** | 188.83 |
| remaining after Engram | 115,405,165,552 | **115.41** | 107.48 |

Full-pack totals are not a free parameter — `w20` §2.6 measured routed GiB per recipe and the
trunk is 9.31 GB, giving the four candidate packs:

| recipe | pack GB | headroom after Engram | vs the ≥5 GB rule |
|---|---:|---:|---|
| **C** lossless FP4-UE8M0 (96–118 experts) | 81.51 | **33.90 GB** | PASS |
| **D** `Q3 g64` everywhere (128–143) — w20's recommendation | 88.58 | **26.83 GB** | PASS |
| **B** `Q2 g64`/`Q3 g64` (what w16/w22 actually packed, 160) | 89.53 | **25.88 GB** | PASS |
| **B+** `Q2 g32`/`Q3 g32` (160) | 103.68 | **11.73 GB** | PASS (but w20 says *drop it*) |
| the brief's planning figure "~84 GB" | 84.00 | **31.41 GB** | PASS |

**Verdict: PASS.** Every candidate recipe clears the 5 GB floor; the planning figure leaves
31.41 GB, and even the rejected B+ leaves 11.73 GB. Two corrections to carry forward:

1. **The "~84 GB" figure sits between C (81.5) and B/D (88.6–89.5).** Budget **89.6 GB** for the
   pack, not 84, or the 5 GB floor shrinks to ~26 GB of real margin (still fine, but do not quote
   84 and spend 89).
2. **`$MNT/ai-active` is `ntfs3`, and `L4` says "ext4/XFS not ntfs3".** This is the production
   mount for the 202.8 GB Engram. `w5` §2 already found the practical consequences:
   `IORING_OP_READ_FIXED` returns `-EFAULT` on kernel 7.0.0-44, and *"ntfs3 rejects the
   fixed-buffer path but honours O_DIRECT"*. **Verified live here** (read-only probe):
   O_DIRECT succeeds on this mount, including the unaligned shapes the Engram path needs —
   `off=0 len=256` OK, `off=256 len=256` OK, `off=512 len=8` OK. So the two-region reader can work
   on ntfs3 **provided it uses plain `IORING_OP_READ` with an O_DIRECT fd and never `READ_FIXED`.**
   Record that as a hard requirement, and re-verify after any kernel upgrade, because ntfs3's
   O_DIRECT alignment leniency is a filesystem property, not a guarantee.

---

## 4. The remaining 15 landmines

### `L1` — Slot-1 doubling — **NEEDS LIVE GPU CHECK**

Evidence: `w14/logs/e2e_*.log` carries `[verify M=6 vs 6x M=1] max|dlogit|=0 argmax agree 6/6` in
all eight logs. That is a genuine bit-exact `M=6 ≡ 6×M=1` check — the right test, per the register
("require `M=6` slot m == `M=1` output bit-for-bit for m = 0..5, **not just m = 0**").

Why it cannot close: the twin is `d=256`, so `t >> 5` addresses 6 tiles; the real model is
`d=5120` → 20 tiles/token, and the `readfirstlane`'d offset arithmetic is exactly what the twin
does not stress. Nothing has been run at real depth.

**Fix needed:** re-run the identical assertion at `d=5120`, `M=6`, on silicon. It is already
cheap — the harness support exists (`--dump-hidden`, `--dump-logits`, `--dump-tokens` in
`cli/bench.cpp`).

### `L3` — `rms_norm_eps = 1e-20` — **OPEN**

Real value confirmed directly from the checkpoint:
`text_config.rms_norm_eps = 1e-20` in
`$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json`. The `w13` guard fires on it
(`guard finding: norm_eps (rms_norm_eps) = 0.000000, want 1e-20` — it reads the *twin's* `0.0`,
which is a twin defect, not the real model's).

**Not done:** the register's acceptance test — "accumulate in fp32; no `v_rsq_f16`; no fast-math
rsq on the mHC path; **test with an all-zero row and a 1e-12 row**" — has never been written.
This is CPU-only and cheap.

**Fix:** add a unit test that feeds an all-zero row and a 1e-12 row through both the rmsnorm and
the mHC `rsqrt(mean(x²)+eps)` flattened path, and asserts finite output in fp32; assert no
`v_rsq_f16` appears in the mHC object's disassembly.

### `L4` — Engram layer-1 window — **OPEN**

Compounded by §3.1. The register's point stands undisputed: `w5` measured the 150 us window as
unable to hide even 24 rows (160 k IOPS needed, device 50–101 k), so the real window is
host-pre (0.17 ms) + layer 0.

**Fix (three parts, all required):** (a) wire the two-region reader (§3.1); (b) issue the prefetch
at argmax-download time, layer-1 rows first; (c) plain `READ` + `O_DIRECT`, never `READ_FIXED`, on
this ntfs3 mount (§3.3). Then measure the actual layer-1 stall on silicon.

### `L5` — BAR0 flag aliasing at `M >= 4` — **NEEDS LIVE GPU CHECK**

Never reachable in any artefact: `w14` logs `[w13 plan_ar_tiles M=6 d=256] … tiles=6
(256-row tiles, ar_tiles=6 <= 64)`. The real model needs **120 tiles at `M=6`, `d=5120`**, so
tile 64 aliases tile 0 and no test in this project can see it.

**Fix:** at `d=5120` force `tile_rows >= 512`, or switch to `vj_vm_bar0_ar_batch`
(max_flat_wg 256, *never run*), and assert `ar_tiles <= 64` at plan time with a hard failure.

### `L6` — BAR0 `M>1` hazards — **NEEDS LIVE GPU CHECK**

No evidence of any kind for `rx_b` sizing, the `1<<29` epoch reset, the FP16-wire flag on batch
paths, or the missing `__syncthreads()` after `sm_ell[m]` (the V2/E1 acceptance
0.08 → 0.55 defect). The twin's BAR0 traffic is ~6 KB.

**Fix:** confirm the engine copy carries `29dbddc`; bound `batch_M` against `kArGpuBytes`; run
`M=6` with `bd.barrier=true` and assert acceptance returns to the `M=1` value.

### `L7` — Silent feature disable — **OPEN, and this is the launch blocker**

The good news first: the coverage line that checklist item 3 asked for **exists and works**, and
`w24` did land a real DS41 plan surface (`core/vm_lower_ds41_cli.cpp`, `models/ds41_names.cpp`,
reachable via `vegajet plan <dir> --plan-only` or `vj_vm_plan_probe <dir> --ds41`). I ran it:

```bash
w24/build-cpu/vj_vm_plan_probe $MNT/h/LocalAI/ds41-mini13/source --ds41 --slice realslice \
  --recipe b --tp 3 --kept-experts 160 --plan-json scratch/p_rs_mini.json
```

Result — **exit 0**, `loader name map: 5193 tensors, 5193 classified, 0 unknown; 2489/2489 .scale
companions resolve`, `generic_fallbacks: 0`, `bad_descriptors: 0`, `missing: []`.

The bad news is in the same JSON:

```
"straight_layers": 0,  "straight_layers_total": 13
guards.straight_coverage:
  "straight coverage rank0: mla 0/13 layers straight (7 program shapes, 0 registered)"
  window-only [0,1] 0/2 FALLBACK          ratio-2 non-source [3,5] 0/2 FALLBACK
  ratio-2 kv-source [2,4] 0/2 FALLBACK    ratio-1 kv+index [6] 0/1 FALLBACK
  ratio-1 non-source [7,9] 0/2 FALLBACK   ratio-1 index-only [8] 0/1 FALLBACK
  dspark-mtp window (layers 10,11,12)     → WARNING risk +2,200 to +3,400 us/tok
```

**Every one of the 13 layers is on the generic fallback path; 0 kernel programs are registered.**
So `L7` is *not* silent here — which is a genuine win for checklist item 3 — but the underlying
condition it was written to catch is fully present.

**The exit code is therefore misleading and must not be used as the gate.** `lowered_all()` is true
(all layers *described*), while `straight_layers` is 0 (none *executed straight*). A launch that
accepts exit 0 would run the whole model down the slow generic path and pay the documented
`+2,200…+3,400 us/tok`.

Two further admissions the tool makes about itself, both material:
`fit_unverified` lists 5 opcode-fit gaps — `KPoolGate` is the HY4 gated pool while DS41's Compressor
"pools `ratio` tokens with a learned softmax gate and no ape"; `LatentAttention` absorbs a per-head
`v_b` while DS41 "attends over the shared latent itself (V = K), adds `attn_sink` and applies an
inverse RoPE to the output"; `EngramRows/Gate/Delta` are the HY4 form; `QkNormRopeKv` notes DS41
RoPE is **adjacent-pair complex with YaRN** with FP8 window KV and FP4-act-quant compressed KV;
`FP8_BLOCK` trunk tensors "need the load-time FP8 → Q8 repack (+6 % bytes) or an FP8-block GEMV".
And `guards.validate_config` returns `ERROR: n_layers = 10, want 40` even on the mini13 slice.

Also still true from `w15` P0-3: `VmEngine` hard-codes
`dm_desc.mixer = {blueprint::Mixer::Gqa}` at `core/vm_engine.cpp:3976`, and for a long time the
tree carried only `vm_lower_hy4.cpp`/`vm_lower_qwen4exp.cpp`.

**Exact fix:** register the 7 MLA program shapes for `mla` (currently `0 registered`), port the
`w24/hsaco/new2` DS41 blocks into the straight path, and change the gate to
`straight_layers == straight_layers_total and not missing` — making exit 0 require the straight
path, not merely a description of it.

### `L8` — Prefetch / VGPR A/B hygiene — **OPEN**

The register's rule is "A/B every kernel change with **alternating warm arms (>= 3 pairs)**,
discarding the first run after a module swap". **Not one such A/B exists anywhere in this
project.** Every timing is a single cold run. `w12`'s entire value proposition is unmeasured.

**Fix:** build the A/B harness before the first optimisation claim; require ≥3 alternating warm
pairs and print the discarded first arm explicitly.

### `L9` — Source/binary skew — **OPEN**

The register demands, per borrowed kernel, the **source path and the sha256 of the object it
produced**. No such register exists. The only `sha256` in any report is for a *tensor dump*
(`064c78cb…` in `STEP0_REPORT.md`), and `w15` §2.5 could not even re-verify its own provenance
table because the `vj-models-prep` tree moved under it (8,708 lines/`ce1c13ba…` at audit time →
8,828 lines/`3692c1b9…` at 17:39).

**Fix:** emit `object, source_path, source_sha256, object_sha256, toolchain` for all 105 objects.
This is mechanical and should precede Step 3.

### `L10` — RoPE layout — **OPEN**

No layout decision is recorded and no CPU test against `apply_rotary_emb` exists. The risk is
concrete: a drafter reading the target's rope cache in the other layout gave **0.48 mean_accept**.
`w15` §2.6.1 notes `model.py` also applies an **inverse** RoPE on `o`, which no artefact tests.

**Fix:** pick one cache layout, write the CPU test against `apply_rotary_emb` including the
inverse-on-`o` step, and make the DSpark block attention read the same buffer.

### `L11` — `vj_dfly2_fast` blockers — **N/A here, still OPEN as a class**

`grep -rl vj_dfly2_fast` over the whole build root returns exactly **two** files, both analysis
documents (`w8/DS41_XRAY_EXTRAPOLATION.md`, `w8/PREEMPTIVE_OPT_CHECKLIST.md`). **The kernel is not
in this tree**, so the landmine cannot be discharged or triggered here.

The register's two proxy checks *were* performed on `w6`: `__syncthreads` count is **8** in
`vj_dspark_markov_draft.hip` and **8** in `vj_verify_tropical_argmax_tp3.hip` (matching the
expected 8 + 8), and there is **no** `!=` equality spin on any flag, and no `sm_red`/`kGThr`
symbol at all.

**Fix:** when the DSpark fused kernel is actually written, apply the rule up front —
`(int32_t)(flag - epoch) >= 0` instead of `!=`, a `__syncthreads()` inside every reduction loop,
and `kGThr` tied to the live `wg_x`.

### `L12` — Numerics silently wrong — **OPEN**

All five values verified present in the real `config.json` (`text_config`):
`swiglu_limit = 10.0`, `routed_scaling_factor = 1.5`, `norm_topk_prob = true`,
`rope_scaling = {rope_type: yarn, factor: 16, original_max_position_embeddings: 65536}`,
`rms_norm_eps = 1e-20`. Also confirmed: `scoring_func = sqrtsoftplus`, `topk_method = noaux_tc`,
`sliding_window = 128`, `index_topk = 512`, `candidate_topk_blocks = 2048`,
`candidate_block_size = 8`, `num_experts_per_tok = 6`, `o_groups = 8`, `head_dim = 512`,
`qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`,
`num_nextn_predict_layers = 3`, `dspark_target_layer_ids = [37,38,39]`,
`engram_head_dim = 256`, `engram_n_heads = 8`.

**Not done:** the register's acceptance test — "per-layer CPU parity of one real layer (w2 twin)
through the final kernels". `w14` never consumed the real `config.json` (it claimed it was "not
available" while the file sat readable, mtime 2h37m before the report). `bias_vl` has no tensor in
the twin at all. `w20` §2.1 did show `swiglu_limit` never binds at layer 2 (0 of 1,179,648
elements clamp) — useful, but layer 2 only.

**Fix:** run `w13`'s `validate_config` against the real `config.json` (trivial, and it would have
caught the twin's `0.0`), then one real layer end-to-end against `w17`'s golden.

### `L13` — TP asymmetry — **NEEDS LIVE GPU CHECK**

Arithmetic confirmed from the real config: 64 heads / 3 = **22/21/21**; 8 `o_groups` / 3 =
**3/3/2**; vocab 129,280 / 3 = **43,094/43,093/43,093**. Nothing measured: `w14` §6 says "TP=3
behaviour: nothing measured", and the twin drives a **zero-group rank** (`o_groups` 2 → 1/1/0), so
it cannot represent the asymmetry at all.

**Fix:** set `tp_weights` for the head split; either accept the 33 % idle on rank 2 in `wo_b` or
split `wo_b` by columns; measure per-rank step time.

### `L14` — Memory budget — **NEEDS LIVE GPU CHECK**

Never measured. `harness_state/` (where `anchors.jsonl`/`calib.json` would live) **does not
exist**, which is independent proof that `--mode bench` has never produced a measurement.
The byte accounting exists only as critique: `w15` §2.6.7 shows the sim's DS41 byte budget omits
`hc_attn_fn`+`hc_ffn_fn` = **157.3 MB/token** (which I re-derived: 2 × 1,966,080 B × 40) and the
compressor/indexer ≈ 88 MB.

**Fix:** on a granted 3-card slot, read VRAM after load, after KV arena, and after scratch, and
record the per-card figure rather than the 74.71 GiB model estimate.

### `L15` — Engram shards unverified — **OPEN, and worse than "unverified"**

`w19` did extract the real offsets from `real_schema.json` — `layers.1.engram.embed.weight`
F8_E4M3 `[384006168, 256]` at shard 47/`header_len 656`, `…embed.scale` F8_E8M0 `[…, 8]`, layer 14
in shard 48/`664` — and the totals reconcile: **202,758,032,400 B** for both layers.

But the register's test, `tools/probe_shard.py --shard` on the real files, **cannot be run**: the
real `model-00047-of-00048.safetensors` and `…00048…` are **not on this box at all**. Verified:
`find $MNT -maxdepth 5 -name 'model-0004[78]-of-00048.safetensors'` → nothing. The checkpoint in
`$MNT/e/models-test/deepseek-v4.1-flash-1214` holds **27 of 48 shards, 165.8 GB**, and the 21
missing shards are 28–48. `w19` therefore validated against declared offsets plus a synthetic file
with an identical layout — honest, and correctly labelled as such.

**Fix:** when 47/48 land, run `probe_shard.py --shard` **before** any pack or Engram work, and
re-check the two data_offsets against the real headers.

### `L16` — Measurement hygiene — **OPEN, and it has already bitten four reports**

No alternating warm A/B anywhere (§`L8`). Worse, this audit found **four reports containing
numbers that do not reproduce**, which is exactly the failure mode `L16` predicts:

| report | claim | measured | 
|---|---|---|
| `w14` | "**64 kernels** / 9 objects" | 63 |
| `w14` | "**VGPR ≤ 62**" | TheRock max is **63** |
| `w14` | vjpack "**13.7 MB**" | 11,576,814 B (11.04 MiB) |
| `w14` | engram intermediate "**0.014**" | 0.00683 (not reproducible) |
| `w18` | ctest "**360 / 367 pass**" | 356/367 (§4 of the same report says 7 failed of 367) |
| `w20` §2.4 | routed "GB" column | mixes GB and GiB (B and D rows wrong; §2.6 is correct) |
| `w22` | `source_bytes` | 20,281,673,536 vs 20,281,109,944 (Δ 563,592 B) |
| `w22` | `no_scale_error_text` | "error text found" in `finalize.log` vs "clean" in `verify_pack_manifest.log` |
| `w23` | "kl-ablation" | **no KL metric exists** — it measures cosine/relL2 |

**Fix:** adopt the register's rule literally — uninstrumented alternating A/B for every claim, and
reject any capture whose peer wait exceeds the enclosing phase. Then re-derive the nine numbers
above.

### `L17` — Ling 3/3 token identity — **OPEN**

The string "3/3 runs token-identical" appears **nowhere** in the workspace. Several artefacts
already violate the spirit: `w14`'s own fixture reaches **3/4** argmax agreement vs bf16, and
`w22` `pack_verify.log` reports as-stored `cosine 0.938678` / `relL2 0.373285`.

**Fix:** every printed speed must carry its run-identity count. Encode it in the harness so it
cannot be forgotten: refuse to print tok/s unless `runs == 3 and all tokens identical`.

---

## 5. Runbook safety gates (`gpuq`) — verified from source, not executed

`gpuq system 2026.12.13.2` (`/usr/local/bin/gpuq`, 7,621 B). The client is a symlink target of
`~/.local/bin/gpuq`; `gpuq-service` is **byte-identical to the client**, not a daemon — the real
server is `/usr/local/libexec/gpuq/broker.py` under `gpuq.service`/`gpuq-safety.service`.

Gates that will refuse a launch, all from `broker.py`:

| gate | trigger |
|---|---|
| `HOLD: cutover not authorized` | missing `/etc/gpuq/admit` — **present** (0 B, 0600), so this gate is open |
| `HOLD: safety latch` | `/var/lib/gpuq/HOLD` present |
| `stop flag` | `$HOME/local-ai/run/TRIPPED`, `NO-GPU-STOP`, `/var/lock/vegajet/PAUSED` |
| stale heartbeat / `vrmem1` | `$HOME/local-ai/run` |
| `card N VRAM not drained` | requires under **512 MiB** |
| `foreign KFD client; hold` | another process on `/dev/kfd` |
| `nested or unsupported request` | `gpuq` inside `gpuq` |

**Three defects in the runbook surface that must be fixed before it is used as a launch document:**

1. **`--cards` takes physical IDs, not a count.** The parser: `--cards default='0,1,2'`,
   `help='physical IDs e.g. 0,2 (default all three)'`. `broker.validate()`:
   `if not set(indices) <= {'0','1','2'} or len(indices)!=len(set(indices)): raise
   ValueError('invalid card set')`. **So `--cards 3` is rejected.** "3× MI50" is `--cards 0,1,2`
   or `--exclusive`.
2. **`ds41_harness.py --mode bench` builds an unrunnable command.** Its line 357 is
   `gpuq run --cards 3 --wait 30 --max-sec 300 … vegajet bench … --tp 3 --tokens 128`.
   `--cards 3` fails admission (above), **and `--tokens` is not a `vegajet bench` flag** — the
   parser accepts `--n-predict`/`--prompt`/`--ctx`, not `--tokens`. Two independent errors on one
   line.
3. **No priority flag exists.** Scheduling is FIFO among *overlapping* card masks only
   (`Queue.claim()`), so disjoint masks run concurrently. Budget is `--wait` (queue) and
   `--max-sec` (runtime, max 1800 s; 21600 with `--campaign`).

Also relevant: the worker injects `GPUQ_*`, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
`CUDA_VISIBLE_DEVICES`, `VJ_GPU_DEVICES` and **strips** inherited `GPUQ_*`/`NOTIFY_SOCKET`.
`gpuq` writes **no per-job log file** — job output goes to your own stdout/stderr, and systemd
records land under `journalctl -u 'gpuq-job-*'`.

---

## 6. Consolidated blocker list, in the order they will bite

| # | blocker | evidence | fix |
|---|---|---|---|
| 1 | **Engram reader in the engine is the broken 264-byte variant** | `two_region` count 8 in w19, **0** in `w14/src/core/*` | port w19's two-region path |
| 2 | **Deploy-target filesystem is `ntfs3`** | `findmnt` → `ntfs3`; L4 says ext4/XFS | plain `READ`+O_DIRECT only, never `READ_FIXED`; verified working |
| 3 | **w24's wired VM regressed to 48 B scratch** | `hsaco/new` 8/9 kernels `private_segment=48` | re-tile / `__launch_bounds__`, re-gate |
| 4 | **Shards 28–48 absent (21 of 48); Engram 47/48 not on box** | 27/48 shards, 165.8 GB on disk | finish the download before Step 3 |
| 5 | **0 of 13 layers on the straight path** | `plan_mini13` JSON: `straight_layers 0 / 13`, `mla 0/13 straight (7 shapes, 0 registered)` | register the 7 MLA shapes + wire `new2` blocks; gate on straight==total |
| 6 | **The plan exit code does not mean what it looks like** | `lowered_all()` true with `straight_layers = 0` | change the gate so exit 0 requires the straight path |
| 7 | **Parity impossible with the built engine** | no `ds41-dump-hidden/1` marker in any `vegajet` | rebuild with marker, or compare npz directly |
| 8 | **`--pack` wants a `.vjpack` file; packer writes a directory** | `bench.cpp:144` "needs a .vjpack file" vs `pack-0000.vjdata`+`pack.json` | confirm which loader accepts the dir format |
| 9 | **`w12` repack bridge not wired** | `planar_repack` only inside w20 | wire at H2D time |
| 10 | **`w23` never measured KL despite its name** | `meta.metric` = cosine/relL2; layer 3 crashed | rename, or implement KL |
| 11 | **`w24` has no report; ctest was still running** | 366/368 at audit close, no `*.md` | let it finish, then gate |
| 12 | **`vj_fp8_pack --dry-run` is not read-only** | `vj_fp8_pack.cpp:1055`: `!dry_run && out_dir.empty()`; `--dry-run --out D` wrote 8,209,759,832 B | use `--dry-run` with no `--out`; never pair them on the 89 GB Step-3 pack |

---

## 7. Bottom line

The **only** landmine that can be closed on evidence today is `L2`, and only for the DS41
production object set — where the result is genuinely good (0 spills, 0 scratch, 0 `lds_dword`,
0 `s_bfe_i64`, 0 `buffer_wbinvl1`, max VGPR 63, max kernel `.text` 21,224 B under TheRock 7.12).

Everything else is either **coupled to a defect that is still in the shipping tree** (the Engram
layout, the w24 scratch regression, the 0-of-13 straight path) or **requires silicon that has
never been granted**. The project has not yet executed a single DS41 GPU run: no `harness_state/`,
no `anchors.jsonl`, no `3/3 token-identical` line, no alternating warm A/B, and one `vegajet` in
three trees that cannot dump the hidden states parity needs.

The single most important number in this audit is the one the plan tool prints about itself:

```
straight coverage rank0: mla 0/13 layers straight (7 program shapes, 0 registered)
```

Every DS41 layer is on the generic fallback path, at a documented
**+2,200 to +3,400 us/tok**, and the plan still returns **exit 0**. Wiring that path — not the GPU
slot — is what stands between this project and a meaningful smoke test.

The storage question, however, is comfortably answered: **$MNT/ai-active has ~318.1 GB free (a live snapshot — re-measure), the
Engram needs 202.76 GB and the recommended pack 88.58 GB, leaving ~26.8 GB — 5.4x the 5 GB floor.**
