# W72 — Batched Verify: BAR0 AGENT fences + BF16 ZERO_HOST + SKIP_IDX_SHORT

Offline worker: **CPU + compilers + Python only**. No `/dev/kfd`, no `gpuq`, no GPU/BIOS tooling, and
`/srv/dev-bulk/vj-ds41-swarm/repo` was **not modified** (all work was done in a staged copy under this directory;
`verify_wins.patch` was only checked with `patch --dry-run` against `repo`).

## Staged outputs

- `verify_wins.patch` — unified diff against `/srv/dev-bulk/vj-ds41-swarm/repo` (17 files, applies cleanly with `patch -p1`; dry-run log `logs/patch_dry_run.log`).
- `hsaco/` — updated gfx906 code objects for every changed verify CSA kernel (6 files; hashes below).
- `logs/` — exact build/gate/test logs and patch dry-run log.
- `src/` — staged working tree used for compilation/tests.

## What changed

### 1. Verify BAR0 AGENT fences (`VJ_AQL_VERIFY_BAR0_AGENT=1`, default OFF)

- `core/vm_engine.hpp`: added `BatchDispatch::bar0_uc` (default 0, fail-closed).
- `core/vm_engine.cpp`:
  - Before verify preflight/submission, stamps `d.bar0_uc = all_uc && d.system_collective && d.bar0_collective`,
    where `all_uc` requires **every** rank's `RankState::rx_uc` (the mailbox came from `peer_buffers()`, i.e. the UC
    P2P mailbox; the arena+`share()` fallback is not UC). Template hits re-stamp idempotently.
  - `BatchDispatch -> AqlPrebakedDispatch` conversion sets
    `sp.bar0_uc = sp.system_collective && d.bar0_collective && d.bar0_uc && dev_.allreduce_transport() == PeerBarP2P`.
    The fallback per-packet path computes the same `p2p && system_collective && bar0_collective && bar0_uc` and
    passes `uc` + `aql_verify_bar0_agent_enabled()` to `assign_aql_verify_fences`. The wide `TokenLaunch` route also
    propagates `tl.bar0_uc` with the same `PeerBarP2P` gate.
- `core/kfd_aql.hpp`: added `aql_verify_bar0_agent_enabled()` and extended `assign_aql_verify_fences(..., agent_ok,
  bar0_agent)` / `prebaked_dispatch_headers(..., verify_bar0_agent)`. Only a strict-verify collective with
  `bar0_uc=1` drops from SYSTEM/SYSTEM to AGENT/AGENT; barrier bits are untouched (collective and successor still
  keep `barrier=1`), and the closing BARRIER_AND completion packet remains SYSTEM/SYSTEM.
- `core/kfd_runtime.cpp`: strict verify prebake passes `strict_verify_fences && aql_verify_bar0_agent_enabled()`;
  fence-report prints `bar0_agent` for verify too.
- Expected effect: **0 SYSTEM dispatch fences** instead of 178/186/210 (M=4/6/12) per rank per step, removing the
  same 178–210 SYSTEM L2 writeback+invalidate operations (plus the closing BARRIER_AND SYSTEM/SYSTEM is retained).

Safety proof (matches `notes_q3_shard_skipidx.md` §3): every DS41 verify BAR0 peer pointer (`ArTileDesc`
peer_rx/peer_flag, engram gather rx tail, head argmax pair/flag) derives from a rank's `RankState::rx/flag`, which
is `MTYPE_UC` on all GPUs when it comes from `peer_buffers()`; the BAR0 exchange is inside the kernel with
glc|slc stores, `vmcnt(0) + __threadfence_system`, nontemporal polls and L1 invalidate; same-GPU producer/consumer
edges only need AGENT (L2 is the coherence point), and host-visible results are covered by the closing
SYSTEM/SYSTEM completion barrier.

### 2. Verify BF16 `VJ_DS41_VERIFY_ZERO_HOST=1`

- Audit of `repo/core/vm_engine.cpp`: `zero_host` itself was not gated on `emb_type_ == Q8_0`, but `ZeroSeed` had
  only `Q8`; BF16 fell through to `F32Scratch` (host-decoded F32 upload). `vjds41seed::kBf16Symbol` existed but was
  neither bound nor selected.
- `core/vm_engine.cpp`:
  - binds `vjds41seed::kBf16Symbol` under `ds41_verify_zero_host_on()`;
  - adds `ZeroSeed::Bf16` and shares the raw-row upload/Q8Args path with `Q8`, selecting `kBf16Symbol` for BF16
    Recipe D (`emb_type_ == BF16`, `rb == cols * 2`); host uploads only raw BF16 rows (`M*cols*2` B) and the kernel
    widens on device via `u16 << 16` (bit-exact with `dec_bf16`). Existing `F32Scratch`/`Legacy` fallback remains.
- CPU proof (`test_w71_verify_seed_bf16_cpu` + extended zero-host engine fixture in
  `test_ds41_verify_zero_host_cpu`): all 65,536 BF16 encodings bit-exact incl. 254 NaN payloads; M=12 x 5120 x 4
  streams layout exact; engine fixture runs the BF16 zero-host route with only `kBf16Symbol` bound, verifies
  61,440 B raw seed upload (vs 122,880 B F32) and bit-exact decoded HC/premix images, and compares the non-decoder
  dispatch schedule byte-for-byte against the legacy host path.

### 3. Verify `VJ_DS41_SKIP_IDX_SHORT=1`

- Kernels — added the identity path `(cv <= a.n_sel) ? j : sel[j]` to all three verify CSA kernels:
  - `ops/kernels/vj_ds41_verify_csa_attn_m.hiph` (also covers `csa_splitkv_m` and `macro_attn`): skips loading the
    stale sel array when `cv <= a.n_sel` and uses `int32_t(j)` in the compressed loop (Split and non-Split).
  - `ops/kernels/vj_ds41_verify_csa_v2.hip`: per-wave multiplicity loop uses `short_idx ? j : sel[j]`.
  - `ops/kernels/vj_ds41_verify_csa_mshared.hip`: per-token multiplicity loop uses `short_idx ? j : sel[j]`.
  - For `cv <= n_sel` the ascending top-k selection is exactly `0..cv-1`, so identity is bit-exact; `cv > n_sel`
    still reads `sel`.
- Host — `core/ds41_dispatch_hot.cpp/hpp` + `core/vm_engine.cpp`:
  - `ds41_skip_idx_short_on()` reads `VJ_DS41_SKIP_IDX_SHORT=1`; `ds41_skip_idx_short_pos(pos0, M)` is exactly
    `M != 0 && uint64_t(pos0) + M - 1 < 512` (overflow-safe).
  - `ds41_skip_idx_short_launch(plan, li)` drops exactly the 5 dead query-side launches per `index_source` layer:
    `kTagTrunkGemv` with role `indexer.attn_q_b.weight` (iq) or `indexer.proj.weight` (iw), `kTagCsaFp4` with
    `dst==0` (iqf), `kTagCsaScore`, `kTagCsaSelect`. It keeps pool, `ikey` fp4 (`dst=1`), `cmp` fp4 (`dst=2`),
    `attn_k` projection, rope/ring and all non-indexer launches; `draft_only` is never skipped.
  - Verify emission skips those plan launches in `plan_native_steps`, dense weight-once precompute, and
    `emit_range`; the verify template cache key gains `skip_idx_short`, so short/boundary/off regimes never share a
    cached packet table.
  - On the 8-index_source-layer DS41 shape this removes **8 x 5 = 40 dead launches** per verify step when
    `pos0 + M - 1 < 512`, and keeps every launch at the 512 boundary.

## Strict gate results (gfx906, `--max-vgpr 40`)

All objects rebuilt offline with TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none` and passed
`vj_hsaco_gate`, `vj_isa_scan`, and `tools/vj_strict_gate.py` (full log: `logs/hsaco_gates.log`):

| Object | Kernel | VGPR | SGPR | LDS | TEXT | Gate |
|---|---|---:|---:|---:|---:|---|
| `vj_ds41_verify_csa_attn_m.hsaco` | `vj_ds41_verify_csa_attn_m` | 40 | 54 | 12404 | 5100 B | **PASS <=40**, 0 B spill, 0 flat, 0 BFE64, manifest+ISA scan OK |
| `vj_ds41_verify_csa_splitkv_m.hsaco` | `vj_ds41_verify_csa_splitkv_m` | 38 | 50 | 10288 | 3768 B | **PASS <=40** (3 kernels max 38; split/reduce/rope all <=40) |
| `vj_ds41_verify_csa_mshared_m4.hsaco` | `vj_ds41_verify_csa_mshared_m4` | 35 | 94 | 10608 | 14004 B | **PASS <=40**, LDS <=12288, audit PASS |
| `vj_ds41_verify_csa_mshared_m6.hsaco` | `vj_ds41_verify_csa_mshared_m6` | 31 | 94 | 15908 | 18668 B | **PASS <=40**, LDS <=16099, audit PASS |
| `vj_ds41_verify_csa_v2.hsaco` | `vj_ds41_verify_csa_v2` / `_reduce` | 39 / 18 | 72 / 42 | 11620 / 20 | 7260 / 3096 B | **PASS <=40**, 0 B spill, 0 flat, 0 BFE64 |
| `vj_ds41_verify_macro_attn.hsaco` | `vj_verify_macro_attn` | 42 | 56 | 11380 | 6036 B | PASS manifest (`--max-vgpr 48`, 5-wave) |

`macro_{ar,dense,router,reduce,chain,select}` were also rebuilt from the changed header and are byte-identical
(SHA256 same as `repo/build-gpu/hsaco`), so only the 6 changed `.hsaco` files are staged in `hsaco/`:

```
84990f13d31af04bdc849d2ff6e5fb29853239069e4d9a0a0ff8bd08b2666524  vj_ds41_verify_csa_attn_m.hsaco
053189c4d09d1c1a9757e39efecf837660c91c2c2ba5f8ca1e89f084df80071c  vj_ds41_verify_csa_splitkv_m.hsaco
8e24332f09bf98371ed735fdb64df91dfbf22c7c7998d8b9acbcc10159ba19e8  vj_ds41_verify_csa_mshared_m4.hsaco
61e6f0701a0399dbc82386637b3c53b14230dde0c7ec6d2f00e716dc11f62107  vj_ds41_verify_csa_mshared_m6.hsaco
740f68a5815a3612fba91d540f46021f74a04af96d99866ce3c37d1ee738700d  vj_ds41_verify_csa_v2.hsaco
0569597e4b28eaa04fa884857d116b4e5e5357e89409f9d9c478b3b2668fb2ba  vj_ds41_verify_macro_attn.hsaco
```

## CPU unit test proof (`logs/cpu_tests.log`)

All targeted targets built cleanly in a CPU-only Release CMake build (`-DVEGAJET_CPU_ONLY=ON`, `nice -n15 -j2`)
and passed with RC=0:

- `test_w71_verify_bar0_agent_cpu`: PASS — 887-dispatch M=4 verify shape, 83 collectives. Toggle off headers are
  byte-identical to the promoted strict verify policy (83 SYSTEM acq / 83 SYSTEM rel); toggle on yields **0 SYSTEM
  dispatch fences** (agent acq/rel = 887, barriers unchanged, 16 barrier-free fp4 siblings survive); a collective
  missing the UC audit bit stays SYSTEM/SYSTEM (fail-closed); non-verify `strict_agent` policy ignores the toggle;
  `VJ_VRAM_KERNARG=2` packet-0 SYSTEM acquire survives; closing BARRIER_AND remains SYSTEM/SYSTEM; `bar0_uc` is part
  of the template identity.
- `test_w71_verify_seed_bf16_cpu`: PASS — exhaustive 65,536 BF16 encodings bit-exact (`u16<<16`, incl. 254 NaN
  payloads), M=12 x 5120 x 4 streams layout exact vs `DecoderRegistry::decode_row_f32`, upload halved.
- `test_ds41_verify_zero_host_cpu`: OK — includes the extended zero-host engine fixture for BOTH Q8 and BF16 raw
  paths, verifying the BF16 `ZeroSeed::Bf16` kernel selection, 61,440 B raw seed upload, bit-exact HC/premix images,
  template-cache replay, and non-decoder schedule parity with legacy host upload.
- `test_w72_verify_wins_cpu` (new): PASS — 8 index_source layers plan: exactly **40 dead launches skipped**
  (iq/iw/iqf/score/select = 5 x 8) and all cache-maintaining/non-indexer launches (pool, ikey dst1, cmp dst2,
  attn_k, rope, backbone q_b, draft_only) kept; `pos0+M-1<512` boundary exact (511 -> skip, 512 -> keep; overflow
  safe); template key separates short/off/boundary regimes.
- `test_ds41_verify_batch_attn`: PASS — actual verify scheduler capture (TP3 M=2..12): with `VJ_DS41_SKIP_IDX_SHORT=1`
  the `kSide` (indexer select) launch is absent for `pos=20/506` short windows and byte-identically retained at
  `pos=509/512`; all CSA CPU replay cases pass bit-exactly (starter identity contract updated to realistic
  `sel=0..n-1` when `cv<=n_sel`; stale `sel` deliberately poisoned and ignored bit-exactly; non-split long wph=1
  case tolerates 1 BF16 ULP due to wave-vs-split reduction association, all split/short paths exact).
- `test_ds41_verify_woa_csa_v2_cpu` (compiled manually against CPU build libs; not a registered CMake target):
  PASS — WoA V2 M=2/4/6/12 bit-exact; CSA V2 M=2/4/6/12 bit-exact across integer/random fixtures, plus stale-sel
  identity probe bit-exact.
- `test_ds41_verify_csa_ar_sol_cpu`: PASS — AR V4 60-WG replay bit-exact; M-shared mirror updated with the same
  identity selection and bit-exact vs Split-KV on integer fixtures, <=1 BF16 ULP on random fixtures.
- `test_ds41_verify_ar_post_split`: PASS — fresh vs cached verify schedules unchanged.
- `test_ds41_aql_fences`, `test_kfd_aql_fences`, `test_w70_raw_bar0_agent_cpu`: PASS — fence policy/default
  regressions clean.
- Privacy pattern scan on all added patch lines: PASS (no personal/mount/PCI/firmware/model/copyleft literals).

## Expected verify step impact (offline estimate; silicon A/B left to coordinator)

- BAR0 AGENT fences: removes 178/186/210 SYSTEM L2 writeback+invalidate pairs per rank per verify step
  (M=4/6/12) -> roughly -0.3 to -0.5 ms/step per `notes_q3_shard_skipidx.md` (scales with M dirty L2).
- BF16 zero-host seed: halves embedding upload (Recipe D 2 B/col vs F32 fallback) and avoids host BF16 decode;
  makes `VJ_DS41_VERIFY_ZERO_HOST=1` actually use the device seed on BF16 instead of silently using F32Scratch.
- SKIP_IDX_SHORT: -40 dead indexer launches per verify step at `pos0+M-1<512` (8 index_source layers x 5), keeping
  pool/ikey/cmp cache maintenance and all attention/rope work; estimated ~0.5–0.75 ms at M=6 from the Q3 audit.
