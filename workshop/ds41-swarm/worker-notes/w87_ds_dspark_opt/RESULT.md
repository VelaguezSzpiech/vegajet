# W87 — Offline DSpark latency (drop-in gfx906 .hsaco)

**Scope / compliance.** Strictly offline CPU work: no `/dev/kfd`, no `gpuq`, no writes to
`/srv/dev-bulk/vj-ds41-swarm/repo`. All edits/tests were built in
`/srv/dev-bulk/vj-ds41-swarm/w87_ds_dspark_opt/src` (a copy of repo `57fc767`). No edits to
`core/ds41_defaults.hpp` or `core/vm_engine.cpp`. All kernel symbols, kernarg maps and ABIs are
**unchanged**, so the delivered `.hsaco` files are drop-in hot-swappable (same `hsaco_gates.txt`
manifest entries, same `vj_hsaco_gate` symbol set).

**Honest result summary**

- `vj_dspark_tile_q8_wave` diagnosed and rewritten: the 0.401 ms (M=4) / 0.445 ms (M=6) verify launch
  was a 4×-activation-reread / serialized-load Q8 Wave64 kernel at 3.4–3.8× the 117 µs HBM floor.
  The staged rewrite removes the 4× L2 activation traffic and serialized load chains (bit-identical
  arithmetic). **Predicted 0.13–0.20 ms**, saving **~0.22–0.31 ms on every verify step**.
- DSpark draft (`54` pkts, `2.658 ms`): `markov_conf` and `tile_norm` are optimized drop-in
  (`markov_conf` 7572→5456 B text / 1553→1077 ins, per-WG L1 invalidation removed; `tile_norm`
  pass-1 8-way load batching). **Predicted ~0.045–0.075 ms saved** (`2.658 → ~2.58–2.61 ms`).
- **The `≤ 1.8 ms / ≤ 32 pkts` DSpark target was NOT reached.** Packet count stays 54: all remaining
  DSpark launches are in a strict data-dependency chain (details in §3); the only legal fusion
  points require new ABIs/binding in `core/vm_engine.cpp` (forbidden for this lane). No packet is
  claimed.

---

## 1. `vj_dspark_tile_q8_wave` diagnosis (verify seed `mtp_main_proj`)

**Which launch is it?** In `core/vm_lower_ds41.cpp` the DSpark prologue emits
`main_proj` (`mtp_main_proj.weight`, `15360 → 5120`) with `GemvQ8Dp4a` unless
`VJ_DS41_DSPARK_W4_MTP=1`. `core/vm_dspark_straight.hpp` maps `GemvQ8Dp4a` + `!fast`
(`VEGAJET_FAST_DOT8` unset) to `ds::Q8Wave64` / `vj_dspark_tile_q8_wave`, `rpg=4`.
`core/ds41_verify_compact.hpp` promotes this seed launch to `M = batch_M` (**4 or 6**), grid
`((5120+3)/4)=1280` WGs. So the single 0.401–0.445 ms call inside verify is `mtp_main_proj`
with geometry `rows=5120, cols=15360, Q8 two-plane, M=4/6`.

**Baseline ISA / geometry (live `vj_dspark_straight.hsaco` `42f832fe…`)**

- Weight image: `5120*15360` int8 codes (78.64 MB) + `5120*(480)` uint16 scales (4.92 MB) =
  **83.55 MB**, HBM2 floor at the rig's measured 715 GB/s = **116.9 µs**.
- 32 VGPR / 84 SGPR / 0 LDS, `__launch_bounds__(256,4)`; 1280 WGs ×4 waves, each wave owns one
  output row; each lane walks `c = lane*4; c < cols; c += 256` (60 K iterations for 15360).
- **Root cause 1 — 4× redundant activation rereads.** `dense<Q8Wave64>` used no LDS staging: each
  of the 4 row-wave groups in a WG independently loaded `x[m][c/4]` and `xs[m][c/32]` from global
  for every `m`. Total activation traffic = `1280 WGs × 4 groups × M × (15360 + 1920) B` =
  **354 MB (M=4) / 531 MB (M=6)**, i.e. 4.2–6.4× the weight bytes, served from L2. At the measured
  0.401 ms this is ~0.88–1.17 TB/s of L2 traffic — the kernel was L2-reread bound, not HBM bound.
- **Root cause 2 — serialized load-use chains and per-row branches.** In the disassembled K loop,
  each `m` did `global_load_dword` (x) + `global_load_dword` (scale) + `global_load_ushort`
  (weight scale) with `s_waitcnt vmcnt(1)` before `v_dot4_i32_i8` and `vmcnt(0)` before
  `v_fma_f32`, guarded by a runtime `s_andn2_b64`/`s_cbranch` per `m` (the `m < a.m` predicate was
  not hoisted because `a.m` is a kernarg scalar). Audit: static 993 ins, 28 VMEM loads, LDavg 8.2.

**Rewrite (bit-exact)**

`ops/kernels/vj_dspark_straight.hip`:

1. **LDS activation staging (`dense_q8wave_staged` / `dense_q8wave_exact`)**. One WG shares a
   single `Q8WaveTile` (`6×256` dwords + `6×32` floats = **6912 B** LDS). For each 1024-column span
   the 4 waves cooperatively load all active activation rows' dwords (6 independent loads in
   flight, then commit to LDS) and scales (`tid < 32`), then both compute and reduce are LDS-fed.
   Activation global traffic drops 4× to **88.5 MB (M=4) / 132.7 MB (M=6)**.
2. **Compile-time M=4 and M=6 specializations** in the entry (`a.m==4`, `a.m==6`), with the generic
   staged fallback for other M (M=1..3,5). This hoists every `m < a.m` predicate out of the K loop
   for the two live verify widths; the generic body keeps a.m checks.
3. **Exact arithmetic preserved**: the per-lane column order (`base` ascending by 1024, `k=0..3`
   giving the same `c = lane*4 + 256*k` sequence), `d = half(scales[c/32])`,
   `w = nontemporal dword at weights[c]`, `x = row[m].x[c/4]`, `s = row[m].xs[c/32]`,
   `acc[m] = fmaf(float(dot4(w,x)), d*s, acc[m])`, and the `sum<64>` XOR tree are identical.
   Inactive rows (last partial block) clamp to row 0 and skip stores; all 4 waves hit the span
   barriers. Offline bit-parity simulation (log `logs/math_parity.log`) compared the reference
   `c += 256` loop against the staged simulation for M=1..6 and `cols ∈ {32,256,512,1024,1056,
   1536,2080,5120,15360}` (including non-1024 tail spans): **ALL MATH PARITY CHECKS PASS**.
4. Also fixed the two >40 VGPR kernels in `vj_dspark_straight.hsaco` so the whole object passes
   `--max-vgpr 40`:
   - `vj_dspark_qkv_dense` now dispatches each `DenseFormat` to a **compile-time-constant**
     `dense_staged_w32<5>` / `dense<Q8Workgroup,5>` / `dense_q8wave_legacy<5>` body (the baseline
     passed `static_cast<DenseFormat>(d.format)` as a runtime value, keeping both body states live:
     47 VGPR). Explicit branches → **39 VGPR, 0 spill** (same arithmetic; `Q8Wave64` keeps the
     legacy non-staged loop, unused in live `VJ_DS41_QKV_W4` W4A8 path).
   - `vj_dspark_moe_gu_batch` launch bounds 5→6 (`ops/kernels/vj_dspark_batch.hiph`) → **34 VGPR,
     0 spill** (was 43).

**Projected latency (offline model — NOT silicon)**

Memory floor = 83.55 MB / 715 GB/s = **116.9 µs**. New traffic: 83.5 MB HBM weights + 88.5/132.7 MB
L2 activation + ~0.5 MB writes. Issue floor with 4 SIMD issue/CU at 1.14 GHz: ~12 M wave-instr ⇒
~44 µs (well below memory). With 34 VGPR → 7 waves/SIMD/WGs per CU, 4 waves/WG × 7 WGs/CU × 4 SIMD
per CU gives >430 KB of 256-B weight requests in flight (enough to saturate 715 GB/s at ~400 ns).
Expected **0.13–0.18 ms (M=4)** and **0.15–0.20 ms (M=6)** → **0.22–0.31 ms saved per verify step**
(baseline 0.401/0.445 ms). The apparent occupancy change 8→7 WGs/CU is minor versus the 4× L2
traffic reduction.

---

## 2. `markov_conf` / `markov_step_v3` and `tile_norm`

### 2.1 `vj_dspark_markov_conf` (5 sequential steps, 237 µs total / 47.4 µs-call)

`markov_body` (shared with `vj_dspark_markov_step_v3`) in `ops/kernels/vj_dspark_ultra_v3.hip`
was dominated by:

- a per-row, per-j **format branch** and 64-bit index math inside the hot loop (`Q8Exact` is the live
  shortlist format, `rows=10944, cols=256`, 8 scales/row, two uint16 pairs/lane);
- ~100-instruction inlined `head_merge`/`head_wins` per row for lane 0 (NaN/zero branches), even
  though only the winning `(score,id)` is needed;
- `v3_atomic_add(... __ATOMIC_ACQ_REL ...)` on the single arrival counter: disassembly showed
  `global_atomic_add … glc` followed by `s_waitcnt vmcnt(0)` + **`buffer_wbinvl1_vol` executed by
  every one of the 240 WGs** (L1 invalidation on each arrival), then a second partial fold.

Changes (all bit-exact, same ABI):

1. **Hoisted `cols==256 && format==kQ8Exact` fast path** (live shape): loads two uint16 pairs and
   their 2 scales, decodes with the exact `decode_markov(int8_t(...), sc)` calls, and performs the
   two pair updates in the exact reference `j=lane` then `j=lane+64` order. Generic loop retained
   for BF16 / Wave64 / other cols.
2. **Branchless tropical key** (`markov_key`): maps NaN→0, `±0`→`0x80000000`, negative finite→
   `~bits`, positive finite→`bits|0x80000000`; `markov_wins(ak,ai,bk,bi)` is
   `ak>bk || (ak==bk && ai<bi)`. This is an exact total-order encoding of `head_wins` including NaN
   (loses to non-NaN; NaNs tie by id) and `±0` equality/tie-by-id; used for the row fold, WG fold,
   partial fold, `wave_best_v3` and TP fold. Exhaustively verified against `head_wins` over special
   bit patterns (NaN payloads, ±0, ±inf, subnormals) + 200k random bit pairs
   (`logs/math_parity.log`).
3. **Release-only producer atomics + one acquire fence in the last WG**
   (`v3_atomic_add_release` → `__ATOMIC_RELEASE`, then `v3_acquire_agent()` =
   `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent")` after the `last` barrier). Codegen confirms
   the per-WG `buffer_wbinvl1_vol` is gone; only the single last-arriving WG emits it. The counter
   self-reset and partial visibility contract are unchanged.

Baseline → new: text 7572→5456 B, instructions 1553→1077, SGPR 57→52, VGPR 23→28 (still ≤40),
audit LDavg 4.3→6.9, `markov_step_v3` text 7228→5308, ins 1485→1047, LDavg 4.2→8.0.
**Projected 47.4 → ~36–42 µs/call** (compute/row-merge cut plus 239 fewer L1 invalidations; the
remaining floor is the sequential TP BAR0 mailbox exchange + ~5–6 µs stamp/dispatch per launch).
Estimated **0.03–0.06 ms saved across the 5 sequential steps**; the 2.43/0.64 ms BAR0-straggler
spike observed at `pos=373` is a peer-wait artifact and is not changed.

### 2.2 `vj_dspark_tile_norm` / `vj_dspark_qkv_norm` (`draft_norm`)

Baseline pass 1 (`for i=lane; i<cols; i+=64 …`) emitted one `global_load_dword` → `s_waitcnt
vmcnt(0)` → one `v_fmac_f32` per iteration (80 serialized global load latencies per lane for
cols=5120; audit LDavg 6.0, 459 ins). Head norm has only 5 WGs (1 WG per used CU, 1 wave per SIMD)
so the latency is fully exposed (38 µs for the one draft head-norm launch).

Rewrite: pass 1 batches **8 independent loads** before the same-order `fmaf` chain
(`i+0..i+448`, then `i+=512`; remaining cols stay in the scalar tail); pass 2 processes **two
32-column blocks per iteration** (`b` and `b+8`, same per-block `quant<false,true>/<false>/<true>`
sequence and write sets), with the original stride-8 tail. The exact accumulator order is
preserved; block coverage was checked exhaustively for `nblk=1..200` (`logs/math_parity.log`).
Audit LDavg 6.0→16.5; text 2100→5172, VGPR 24→40, 0 spill. Grid sizes here are tiny (5–10 WGs),
so the higher VGPR count does not change effective occupancy, while exposing 8× more memory
parallelism per wave. **Projected 38 → ~18–24 µs** for the draft head norm and ~13 → ~8–9 µs per
verify seed norm (4 calls ≈ 0.015 ms saved per verify step).

---

## 3. DSpark 54-packet draft — diagnosis and why ≤ 32 pkts was not reached

Live `pos=453`, 54 draft-only packets (M=5 rows, `VJ_DS41_DSPARK_ULTRA_V3=1`,
`VJ_DS41_DSPARK_MARKOV_CONF=1`, `VJ_DS41_QKV_W4/TRUNK_ALL_W4=1`, `W4_MTP` off):

| # | packet | count | chain dependency |
|---:|---|---:|---|
| 1 | `vj_dspark_lookup_batch` (draft embed) | 1 | → stage 0 HC pre |
| 2–16 | stage 0: `hc_pre_fused`, `qkv_dense`, `qkv_norm`, `qb_store_v3`, `attention_v3_batch`, `woa_prep_v2`, `woa_w4_v2`, `tile_quant`, `ob_hcpost_v3`, `hc_pre_fused`, `f32_v3_batch`, `router`, `moe_gu_v3_batch`, `moe_down_v3_batch`, `hc_post_ar_fused` | 15 | each stage is strictly serial |
| 17–31 | stage 1 (same 15 packets, mtp.1) | 15 | depends on stage 0 output |
| 32–46 | stage 2 (same 15 packets, mtp.2) | 15 | depends on stage 1 output |
| 47–49 | head: `hc_pre_batch` (collapse), `tile_norm` (norm+Q8), `tile_w4a8` (compact W4 head) | 3 | serial |
| 50–54 | `markov_conf` ×5 (step s: lookup → GEMV → tropical argmax → confidence) | 5 | **each step consumes `$did{s}` produced by step s−1 and rendezvous across the 3 TP ranks via BAR0** |

- Already fused by earlier lanes: `q_a + attn_kv` (`qkv_dense`), q/kv norms (`qkv_norm`),
  `q_b + KV block store` (`qb_store_v3`), attention rope tails (`attention_v3_batch`),
  `wo_a W4` (`woa_w4_v2`), `ob + HC post` (`ob_hcpost_v3`), `lookup+gemv+argmax+confidence`
  (`markov_conf`).
- Every remaining adjacent pair is **data-dependent** within the same stage:
  `qkv_dense → qkv_norm → qb_store/attention → woa_prep → woa_w4 → ob_quant → ob_hcpost → hc_pre →
  ffn_prep (router logits + act quant) → router → moe_gu → moe_down → hc_post_ar`; the 5
  `markov_conf` steps are autoregressive and cross-GPU synchronized. There is no independent pair
  to batch, and no `draft_batch` row left unbatched (already M=5 per stage).
- Fusion with existing ABIs is impossible without `core/vm_engine.cpp` binding changes:
  `pack` (`core/vm_dspark_straight.hpp`) only sees the **pack-bound** launches (`mtp_ffn_prep`,
  `mtp_moe_gu`, `mtp_moe_down`, `mtp_head_norm`, `mtp_head_base`, seed dens/norms); the large
  kernels (`attention_v3`, `woa_*`, `ob_hcpost_v3`, `qb_store_v3`, `hc_pre_fused`, `router`,
  `hc_post_ar_fused`, `markov_conf`) are bound directly in `vm_engine.cpp` with fixed symbols/args.
  Merging them would require new ABI/state plumbing in that forbidden file (or implementation of a
  co-resident cross-WG grid barrier / 5-step persistent Markov kernel with new args).
- **Dispatch delta: 54 → 54 draft packets. Verify dispatch count unchanged (669 M=4 / 673 M=6);
  same symbols/ABIs/manifest.** This lane therefore ships **drop-in .hsaco replacements** rather
  than a new gated plan path.

**Honest note on the `≤ 1.8 ms` target:** the 5 largest draft kernels (`attention_v3` 0.378,
`moe_down_v3` 0.296–0.306, `moe_gu_v3` 0.255–0.277, `ob_hcpost_v3` 0.262, `woa_w4_v2` 0.256) plus
`markov_conf` 0.237 and `qb_store_v3` 0.195 already sum to ~1.88 ms; reaching 1.8 ms additionally
needs structural fusions or further rewrites of those kernels (and would still not drop below
~32 packets without collapsing the 15-per-stage chain). Not claimed here.

---

## 4. Strict gate (before → after) and audit

Command shape (all rc=0, logs in `logs/`):
`tools/vj_strict_gate.py --max-vgpr 40 --max-lds <12288|9600> --gate-bin-dir repo/build-gpu
--kernarg-map <kernargs> --src <hip> --src <hiph> hsaco/<obj>.hsaco` (manifest check included, no
`--skip-manifest`), then the same tool with `--audit`.

| Object / kernel | VGPR B→A | SGPR B→A | LDS B (A) | TEXT B→A | FLAT/SCR/BFE64 (A) | Audit INS B→A | LDavg B→A | Status (A) |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `vj_dspark_straight.hsaco` — `tile_q8_wave` | 32 → **34** | 84 → 80 | 0 → **6912** | 4912 → **9412** | 0/0/0 | 993 → 1912* | 8.2 → 7.4 | PASS(≤40) |
| `…tile_norm` | 24 → **40** | 32 → 36 | 0 | 2100 → **5172** | 0/0/0 | 459 → 1036* | 6.0 → **16.5** | PASS(≤40) |
| `…qkv_norm` | 24 → **40** | 32 → 36 | 0 | 2092 → **5164** | 0/0/0 | — | — | PASS(≤40) |
| `…qkv_dense` | 47 → **39** | 64 → 64 | 5840 | 10824 → **13120** | 0/0/0 | — | — | PASS(≤40, was 5-wave) |
| `…moe_gu_batch` | 43 → **34** | 84 → 84 | 6400 | 3992 | 0/0/0 | — | — | PASS(≤40, was 5-wave) |
| `vj_dspark_ultra_v3.hsaco` — `markov_step_v3` | 26 → **27** | 62 → 60 | 4132 | 7228 → **5308** | 0/0/0 | 1485 → **1047** | 4.2 → **8.0** | PASS(≤40) |
| `vj_dspark_markov_conf.hsaco` — `markov_conf` | 23 → **28** | 57 → 52 | 5168 | 7572 → **5456** | 0/0/0 | 1550 → **1074** | 4.3 → **6.9** | PASS(≤40) |

\* static instruction count includes the M=4/M=6/generic variants and the unrolled loops; the
dynamic hot-loop count and memory traffic decrease as described in §1–2. `vj_dspark_ultra_v3.hsaco`
all 8 kernels ≤40 VGPR/LDS ≤8960/text ≤8580; `vj_dspark_straight.hsaco` all 27 kernels ≤40 VGPR,
LDS ≤7680 (only `qkv_dense` 5840, `q8_wave` 6912), text ≤13120, 0 spills/scratch/FLAT/BFE64.
Audits return rc=0; the only `FAIL(...)` labels are diagnostic `terminal_drain` flags on early-return
paths, identical in category to the baseline audit logs (`logs/before_audit_*.log`), plus baseline
`low_x4_per_wait` on `qkv_dense`. `lds_dword=0` for all objects.

## 5. CPU tests (fresh, offline)

`build-cpu` (CMake CPU-only, g++ 13.3 Release; logs `logs/ctest_dspark.log`, `logs/build_tests.log`):

- `test_ds41_dspark_ultra_v3_cpu` — **PASSED** (all 8 checks: f32_v3, moe_gu/down_v3, tile_w4a4_v3,
  attention_v3+rope, compact head, ob_hcpost_v3, **markov_step_v3 and fused markov_conf bit-exact**
  across BF16/kQ8Exact/Wave64 + counter reset + winner-change control, qb_store_v3).
  The new `cols==256 && kQ8Exact` fast path and key merge are exercised by stage 1 of that test.
- `test_ds41_dspark_ultra_v2_cpu` — **PASSED**.
- `test_ds41_dspark_e2e` and variants — **PASSED**: `test_ds41_dspark_e2e`,
  `test_ds41_dspark_ultra_v2_bind`, `test_ds41_dspark_ultra_v3_bind`,
  `test_ds41_dspark_markov_conf` (`VJ_DS41_DSPARK_MARKOV_CONF=1`), `test_ds41_dspark_shard_v3`,
  `test_ds41_dspark_shortlist_e2e`, `test_ds41_dspark_dloop_cpu`, `test_ds41_dspark_mri_mock`,
  `test_ds41_dspark_lowering`, `test_ds41_dspark_batch`, `test_ds41_dspark_fast_draft`.
  (4 unrelated CTest entries were `Not Run` because their targets were not built in this CPU-only
  tree: `weight_upload`, `shortlist`, `lean_q2`, `cascade`.)
- `tools_local/verify_math` (`logs/math_parity.log`) — **ALL MATH PARITY CHECKS PASS**: staged vs
  reference Q8 Wave64 kernel simulation M=1..6 × 9 column widths incl. non-1024 tails; `markov_key`
  vs `head_wins` exhaustive special-value/NaN/±0 matrix + 200k random pairs; norm block coverage
  for `nblk=1..200`.

## 6. Files / deliverables

- `lane.patch` — 3 files, 574 lines; `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check
  lane.patch` **rc=0** (verified against the current working tree; touches only the three kernel
  sources). Applying it to clean copies reproduces `src/` byte-for-byte, and the exact CMake build
  command (`hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo> [-I <repo>/ops/kernels]`)
  reproduces the delivered objects byte-for-byte.
- `hsaco/` + 3-column `hsaco/SHA256SUMS` (`<sha256> <bytes> <name>`):

| sha256 | bytes | name |
|---|---:|---|
| `a00a1565902b97d840c70fcab7a65fc8d9540b6a954c7c247b3036745687582c` | 131152 | `vj_dspark_straight.hsaco` |
| `bbb57043e3d1973469b347f6aa895bbc811e8bfb771e91d9aa208e609a5c98be` | 59688 | `vj_dspark_ultra_v3.hsaco` |
| `5249fd651264880d80697a142c7de33cd50e776d0c1cae3d90522cf1b97d8383` | 9768 | `vj_dspark_markov_conf.hsaco` |

- `logs/`: `gate_straight.log`, `gate_ultra_v3.log`, `gate_markov_conf.log`,
  `audit_straight.log`, `audit_ultra_v3.log`, `audit_markov_conf.log`,
  `before_gate_*.log`, `before_audit_*.log`, `ctest_dspark.log`, `math_parity.log`.
- No changes to `core/ds41_defaults.hpp`, `core/vm_engine.cpp`, `core/vm_lower_ds41.cpp`,
  `ops/kernels/hsaco_gates.txt`, or `ops/kernels/*.kernargs` / ABIs. All new/changed code is pure
  device-side kernel arithmetic; the three `.hsaco` files are hot-swappable with an updated
  `SHA256SUMS` manifest (no target rebuild needed).
