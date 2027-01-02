# cquick — Single-Row Pruning HIP (`vj_m5n_tail_quick`)

## Deliverables

- `/srv/dev-bulk/builds/m5n/fast/agents/cquick/vj_m5n_tail_prune.hiph` — isolated `#pragma once` helper header containing `m5n::prune_tail_wave(float& mw, uint32_t l, uint32_t permille)` with identical logic to `tail.hip` (internal constants/wave intrinsics scoped under `m5n::tail_detail` so the coordinator can share the header cleanly with both `tail.hip` and `quick.hip` without symbol collisions).
- `/srv/dev-bulk/builds/m5n/fast/agents/cquick/quick.hip` — `vj_m5n_tail_quick(const TailQuick)` derived from `vj_m5n_quick_row.hip`, preserving the GDP (`g < k->a.s.gdp_wgs` -> `vjm5ngdp::step4_stage_wg<false>`) and quant (`1 <= w <= 12` -> `quant_wg`) paths and adding wave-0 tail pruning + compact item emission.
- `/srv/dev-bulk/builds/m5n/fast/agents/cquick/quick.hsaco` — compiled gfx906 code object (`bash compile`, 1/3 compiles used).
- `/srv/dev-bulk/builds/m5n/fast/agents/cquick/quick.gate` and `/srv/dev-bulk/builds/m5n/fast/agents/cquick/compile1.log` — strict gate, ISA audit, `.text` size check, and `PROTECTED.sha256` (`1737/1737`) verification log.
- `/srv/dev-bulk/builds/m5n/fast/agents/cquick/verify.log` — offline CPU parity verification of `prune_tail_wave` against `tail.hip` and `fast_mass::tail` on `r1-{0,1,2}.bin` and synthetic edge cases.

## ABI & Kernel Semantics

- `struct TailQuick { Stage1LanesKA a; unsigned cap; };`
  - `static_assert(sizeof(TailQuick) == 576)` and `static_assert(offsetof(TailQuick, cap) == 568)` (4 bytes trailing alignment padding at offsets `572..575`, matching `abi` `vj_m5n_tail_quick=576` and `host.py`'s `struct One`).
- On `w == 0` after `router_topk_quick_wg<false>(r, 0u)` and `__builtin_amdgcn_wave_barrier()`:
  - All 64 lanes load `mw = l < 10u ? r.w[l] : 0.0f` and invoke `m5n::prune_tail_wave(mw, l, k->cap)`.
  - `r.ids[0..9]` are left intact.
  - For `l < 10u`: writes `r.w[l] = mw` (renormalized for kept lanes, `0.0f` for dropped lanes).
  - Kept lanes (`(keep >> l) & 1u`): compute `idx = __popc(keep & ((1u << l) - 1u))` and emit `r.items[idx]` with `expert = uint32_t(r.ids[l])`, `ntok = 1u`, `tok[0] = 0u`, `pad[0] = idx`, and `r.tokref[l] = idx`.
  - Dropped lanes: write `r.tokref[l] = 0u` and do not write `r.items`.
  - Lane `0` writes `r.nitems[0] = __popc(keep)`.

## `pad[0]` Concern (Important)

- **Brief vs. downstream contract (`item.pad[0] = 0` would corrupt M=1 experts):**
  - The brief wrote `ntok=1 tok[0]=0 pad[0]=0, tokref[l]=idx. Report any pad concern.`
  - In the live compact MoE pipeline, `Item::pad[0]` is **not** unused padding — it is the compact activation/partial slot base read as `base = it.pad[0]` by:
    - `/srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_compact.hip:208` (`vj_m5n_compact_up` writes `h`/`hsc` at `base + t`; `vj_m5n_compact_down` reads `h`/`hsc` at `base + t0` and writes `part[(base + t) * 768 + row]`),
    - `/srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_low_down.hip:383` (`base = it.pad[0]`),
    - `/srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_quick_row.hip:28` (`r.tokref[l]=item.pad[0]=l;`),
    - `/srv/dev-bulk/builds/m5n/fast/agents/cquick/tail.hip:567` (`dst.pad[0] = p; r.tokref[l] = p;`),
    - `/srv/dev-bulk/builds/m5n/fast/path-c/bench/mass.cpp:55` (`it.pad[0] == pos`).
  - Writing `item.pad[0] = 0` for every kept item would make all `nitems` kept experts race on slot `0` in `h`/`hsc`/`part`, while `reduce_row` reads `part[tokref[l] * 768 + r]` (`idx = 0..nitems-1`), reading uninitialized/stale memory for all `idx > 0`.
  - Therefore `quick.hip` sets **`r.tokref[l] = item.pad[0] = idx`** (keeping `item.ntok = 1u` and `item.tok[0] = 0u`).
  - `item.pad[1]` is untouched/unused, matching `vj_m5n_quick_row.hip` and `tail.hip`.
  - `TailQuick` itself has 4 bytes of trailing struct padding at bytes `572..575` (`sizeof(Stage1LanesKA) == 568`, `sizeof(unsigned) == 4`, alignment `8` -> `576`).

## Resource Report (`quick.hsaco`)

Compiled via `bash compile` (1 compile used, max 3). Verified against `PROTECTED.sha256` (`1737/1737`), `vj_strict_gate.py --max-vgpr 40 --kernarg-map abi --require-abi-set`, `llvm-readelf --notes`, and `llvm-objdump -d --mcpu=gfx906`:

| Metric | `vj_m5n_tail_quick` | Requirement | Status |
|---|---:|---:|---|
| VGPR | `36` | `<= 40` | PASS (6-wave) |
| SGPR | `44` | — | OK |
| LDS (`group_segment_fixed_size`) | `2864` B | — | OK (same as `vj_m5n_quick_row`) |
| Scratch (`private_segment_fixed_size`) | `0` B | `0` | PASS |
| VGPR / SGPR spills | `0` / `0` | `0` | PASS |
| `.text` size | `8740` B | `<= 24576` B | PASS |
| `FLAT` | `0` | `0` | PASS |
| `MUL32` (`v_mul_lo_u32`) | `0` | `0` | PASS |
| `BFE64` (`s_bfe_i64`) | `0` | `0` | PASS |
| `kernarg_segment_size` | `576` B (`cap` @ `0x238`) | `576` B | PASS |
| `wavefront_size` | `64` | `64` | PASS |

Note: `vj_strict_gate.py --audit` reports `TERMINAL_DRAIN` at `0x1620` (same diagnostic flag as `vj_m5n_quick_row` / `tail.hsaco`), while the strict gate (`PASS(<=40 6-wave)`) and `.text` check pass cleanly.

## Verification Summary

- `bash compile` (`compile1.log`, `quick.gate`): exit 0, `PASS(<=40 6-wave)`, `.text bytes 8740`, `PROTECTED.sha256` `1737/1737`.
- `verified-build` ELF/ISA inspection (`tmp/quick.notes`, `tmp/quick.isa`): confirmed `cap` loaded from kernarg offset `0x238` (568), `s_waitcnt vmcnt(0)` before reading reloaded `r.w[l]` and `r.ids[l]`, `v_bfe_u32` + `v_bcnt_u32_b32` for preceding-keep-bit `idx`, `global_store_dwordx3` (`{expert, 1, 0}`) + `global_store_dword offset:24` (`pad[0] = idx`), `tokref[l] = idx` (kept) / `0` (dropped), and `nitems[0] = s_bcnt1_i32_b32(keep)`.
- Offline CPU verification (`verify.log`): confirmed `prune_tail_wave` in `vj_m5n_tail_prune.hiph` matches `tail.hip` identically (modulo `tail_detail::` qualification) and matches `fast_mass::tail` on `r1-0.bin`, `r1-1.bin`, `r1-2.bin` (`cap=0, 80, 100`) plus exact-tie, `min6`-floor, and `cap>1000` edge cases.
- Scope/ceiling: `B/path-c/ceiling.json` (`verdict: GO`, `ceiling_gain_ms: 0.5936`) covers pruning. No GPU runs or performance claims made.
