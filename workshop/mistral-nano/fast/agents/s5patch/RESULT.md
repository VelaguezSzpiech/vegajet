# Independent Pre-AB CPU Verification: Spec5 (`readout.q8` & AB Harness)

**Mode:** Strictly offline, CPU-only (`VJ_ALLOW_GPU=0`, no subagents/network/GPU/`gpuq`/CMake/installs/live edits).  
**Write scope:** `/srv/dev-bulk/builds/m5n/fast/agents/s5patch` only (`tmp/` for scratch binaries/packets).  
**Verdict basis:** No performance claims; no training run. Verification covers this single artifact and paired Q8 A/B harness only.

---

## Verdict

**VERDICT: PASS**  
- **P0 (this measurement):** **0**  
- **P1 (this measurement):** **0**  
- **Future risks (outside this artifact):** documented separately below (not blocking this AB measurement).

---

## 1. Binary Packet Validation (`/srv/ai/work/nano-fast/spec5/qat/readout.q8`)

Verified independently by both Python ([verify_spec5.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/verify_spec5.py) / [verify_spec5.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/verify_spec5.log)) and C++ `Readout::load()` ([test_readout.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/test_readout.cpp) / [test_readout.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/test_readout.log), compiled with `clang++ -std=c++20 -O2 -Wall -Wextra -Werror` via `bash "$B/verified-build"`):

- **Size & SHA256:** `2,493,572` bytes (`88 + 763 × (4 + 96 × 34)` exact); SHA256 `c17cf333e263495afa1169c24c8746cbad4bcb4346dec2cae72b79ee71150584` matches both `B/spec5/training.json` and `/srv/ai/work/nano-fast/spec5/qat/summary.json` (the two JSON files are identical).
- **Header:** `magic=VJN5Q8A1`, `S=65536`, `D=3072`, `count=763`, `block_bytes=34`.
- **Shortlist map digest:** `633d52b2b2d92d1dbc3a10d5f3c5f9c78c46ae7e0ca434f18764b57c7c59e334` matches SHA256 of `/srv/dev-bulk/builds/m5n/fast/freq64.ids` serialized as `<u4` (sorted, unique, `65,536` IDs in `[0, 262144)`).
- **Base readout digest:** `6fa400524689fe3823e6696d224bf648e4d84b6a86f1aacd2be9ba1b53385a8e` matches GGUF `output.weight` rows selected by `freq64.ids` and `native.json["readout_sha256"]`.
- **Expected AB stderr fingerprints:**
  - `S5_SCREEN 0 763 6fa400524689fe3823e6696d224bf648e4d84b6a86f1aacd2be9ba1b53385a8e`
  - `S5_SCREEN 1 763 d81970f9c32d0196facc4218465d2c4bc2b114dfd4abef4fa92e42c29d060dc0`
- **Changed rows:** `763` strictly ascending shortlist rows in `[2, 65354]`; **100% (`763/763`)** differ from GGUF base (`71,997/73,248` = `98.29%` of their Q8 blocks differ). All `763` are a strict subset of the `772` trainable rows derived from `train_ids[:, 0] >= 2` (`0` out-of-set rows changed; `9` trainable rows `[2304, 4043, 5098, 5724, 5921, 8724, 10566, 19299, 50950]` remained identical after Q8 rounding). All remaining `64,773` shortlist rows are byte-identical to base.
- **FP16 scales (`73,248` blocks):** `73,248/73,248` `< 0x7c00`; `0` inf, `0` NaN, `0` negative, `0` `-0.0`, `0` `+0.0`, `0` subnormal. Candidate range `[1.4079e-4, 1.3256e-3]` (median `3.3998e-4`); ratio vs base `[0.9759, 1.0241]` (median `1.0007`).
- **int8 codes (`2,343,936` values):** range `[-127, 127]`, `0` `-128` codes (base also `0`), `15,957` zeros (`0.68%`). `max(|q|) == 127` invariant holds for `73,248/73,248` blocks. `repack(dequant(cand))` matches `cand` with `0` scale diffs and `0` code diffs.
- **Weight magnitudes:** base absmax `0.171865`, cand absmax `0.168352`, diff absmax `0.004641`, per-row norm ratio `[0.9907, 1.0089]`, per-row relative L2 diff `[0.0005, 0.0512]`, max `|cand - base|` in base Q8 scale units `3.5116` (consistent with `3.0` trust region + `0.5 * 1.0241` rounding).
- **C++ negative tests (all rejected cleanly):** wrong SHA256, double load, truncated packet, `0x7c00` scale (`+inf`), unsorted rows, bad magic.
- **Training evidence (`qat.inputs`, `qat.jsonl`, `qat.post`, `training.stderr`):**
  - `qat.inputs`: `12/12` SHA256 hashes match current files on disk.
  - `qat.jsonl`: `191` samples over `31.23 s`, `mem_info_vram_used=[0.0197, 0.8748]` GiB (`< 1.8` GiB), `card0c_mem=[44.0, 67.0]` C, `card0c_junc=[42.0, 52.0]` C, `vrmem1=[110, 111]`, `swap=0`, `pause=0.0`.
  - `qat.post`: `18` RAS counter lines, all `ue=0`, `ce=0`, `de=0`.
  - `training.json`: `steps=606`, `nonfinite=0`, `device=cuda`, `dtype=torch.float16`, `peak_reserved=0.583984 GiB`, `elapsed=8.147 s`. (For completeness, reported `heldout_full_screen` values: depth 1 `2406→2394`, depth 2 `1616→1617`, depth 3 `960→954`; no performance claim made.)

---

## 2. Engine Integration, Memory, & Target-Head Isolation

Reviewed `P/tools/m5n/{m5n_spec_readout.hpp,m5n_spec_replay.inc,m5n_swarm_bench.inc}`, `vj_m5n_engine.cpp`, `m5n_spec_engine.inc`, `m5n_hsa.hpp`, `ops/kernels/m5n/vj_m5n_draft_head.hip`, `B/swarm4/host`, and `B/spec5/pair.plan`:

- **Target-head isolation (100%):**
  - `s.out` (full 262,144-row target head) is allocated separately via `upload_q8(s, vocab, kCompact && !draft_map.empty())` (`vj_m5n_engine.cpp:1039`).
  - `s.out_short` (65,536-row draft replica) is allocated separately via `mat(s, m)` (`m5n_spec_engine.inc:38`) across ranks `21856 / 21856 / 21824` rows (`s.short_base = 0 / 21856 / 43712`).
  - `s.q.alloc` calls `hsa_amd_memory_pool_allocate` independently per buffer (`m5n_hsa.hpp:150,386`), guaranteeing disjoint device ranges; `m5n_spec_replay.inc:12-13` also enforces `w.q != s.out.q`, `w.d != s.out.d`, `!w.packed`, non-null pointers, and contiguous `65,536`-row coverage.
  - `apply_readout()` writes only `s.out_short.{q,d}` (with synchronous `hsa_memory_copy` and full `65,536`-row round-trip check), then dispatches `draft_pack` to repack `s.wbits`/`s.wscale` using the same launch args/geometry as load (`vj_m5n_engine.cpp:1172`).
  - All `record_argmax` target calls pass `draft=false` (`s.out`). `teacher` records `640` full-vocab logits in all 3 arms (`firstW1`, `testW1`, `lastW1`). The `196,608` non-shortlist rows are outside `out_short` entirely.
- **Single & swarm draft paths (important `M5N_PACKED` check):**
  - `B/swarm4/host` compiles with `-DM5N_PACKED`. In `m5n_spec_engine.inc:285-315`:
    - `c=1` (single) executes `draft_screen` (`s.wbits`/`s.wscale`, repacked) + `draft_rerank` (`s.out_short`, updated).
    - `c=10` (swarm; per-rank rows `21856/21856/21824 <= 24576` and `% 8 == 0`) executes `s.direct[10]` on `s.out_short` directly + `MultiPick`.
  - Both paths consume the exact updated candidate in `cand` and base in `first`/`last`.
- **Single-process Q8 A/B control (`m5n_swarm_bench.inc` + `B/spec5/pair.plan`):**
  - Enforces exact 3-arm order `first base`, `test cand`, `last base` (`arms != 3` aborts).
  - Each arm calls `e.clear_cells()` and resets `swarm_upgrade=false`, `low_options=0`, `swarm_policy={}`, `use_int8=false`, `tail_permille=0`, `exact_anchor=false` before `apply_readout(candidate)`. Only `out_short` (and repacked `wbits`/`wscale`) changes.
  - `pair.plan`: `46` lines, `3` variants, `43` measures, `10` matched `depth=2` cohorts per arm (`prose1`, `code1`, `think_mix`, `facts` × `{0, 0.85}` for `c=1` and `c=10`), plus `10` `depth=0` cohorts in `first base`. All `.ids` inputs exist, are in `[0, 262144)`, and satisfy `249984 + len(prompt) + max_new <= 250880`. `22` unique direct prompts across `single.jsonl`/`swarm.jsonl`.
- **Memory budget (plausible, 0 extra VRAM):**
  - Host persistent (`base + candidate`): `408.00 MiB` (`2 × 204.00 MiB`).
  - Host peak during `load()` (`+ggml + packet`): `614.38 MiB` (`644,222,084` B); during `apply_readout()` (`+check`): `612.00 MiB` (host currently has `44 GiB` available).
  - Device buffers overwritten in place: `out_short` `204.00 MiB`, `wbits+wscale` `27.00 MiB` total across 3 ranks (`0` additional allocation).
- **Prebuilt AB binary check (read-only):** `B/spec5/ab/SHA256SUMS` passes; `check.log` = `CHECKS PASS`; `polls` = `21 polls, 0 bad`.

---

## 3. Prior `s5review/RESULT.md` P0/P1 Closure (For This Artifact)

| Prior Item | Status for This Artifact | Evidence |
|---|---|---|
| **P0:** `spec5/native` passed `--dtype bfloat16` for `cpu` and `live` | **CLOSED** | `cpu` branch fixed to `precision=float32` (`B/spec5/native:9`); `native-pre.json` == `native-pre.check.json` (`preflight=true`, `max_roundtrip=0.0`). `live` ran coerced to `torch.float16` (`training.stderr:1`, `training.json["dtype"]="torch.float16"`). |
| **P1 #1:** `nano_readout.py:274-276` CPU `pack()` vs GPU `fake_quant_weight()` `np.array_equal` | **CLOSED** | Required gate **passed before export** for this artifact (`training.json`/`summary.json` emitted with `sha256=c17cf333...`; `repack(dequant(cand))` = `0` diffs). |
| **P1 #2:** `spec5/native` relies on caller-exported `$A`/`$B` | **CLOSED** | `qat-guard.py:13` exports `B`, `A`, `P`, `VJ_HEAT_FILE` before running `native live`. |
| **P1 #3:** No engine consumer for `VJN5Q8A1` | **CLOSED** | Implemented in `m5n_spec_readout.hpp`, `m5n_spec_replay.inc`, and `#ifdef M5N_SPEC5_AB` in `m5n_swarm_bench.inc`; built and checksummed in `B/spec5/ab/`. |

---

## 4. Future Risks & Minor P2 Observations (Non-Blocking)

1. **Future risk (`B/spec5/native:11`):** `live` branch still passes `precision=bfloat16` (relying on `trainer.py:196` coercing to `float16` on `gfx906`). Change to `float16` before future training runs.
2. **Future risk (`nano_readout.py:274-276`):** CPU `pack()` vs GPU `fake_quant_weight()` `np.array_equal` is still unfixed and can abort a future run after training on a 1-ULP `.5` tie. Evaluate both on the same device (CPU) or pack directly from computed `scale_fp16`/`q` tensors.
3. **Future risk (`B/spec5/native`):** `$A` and `$B` are still not set or checked inside `spec5/native` itself (only by `qat-guard.py`).
4. **P2 (`m5n_spec_readout.hpp:85`):** checks `scale < 0x7c00` but does not explicitly reject `-128` int8 codes or `+0.0`/subnormal scales (`readout.q8` has `0` of each).
5. **P2 (`m5n_spec_replay.inc:12-13`):** verifies pointer inequality `w.q != s.out.q && w.d != s.out.d` rather than byte-range disjointness (currently guaranteed by separate `hsa_amd_memory_pool_allocate` calls).

---

## 5. Verification Files & Logs

- [verify_spec5.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/verify_spec5.py) / [verify_spec5.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/verify_spec5.log) — full Python verification of JSONs, `qat.inputs`, `readout.q8` header/digests/rows/scales/codes/repack/isolation, `qat.jsonl`/`qat.post`, `pair.plan`/inputs, and memory budget (exit 0).
- [test_readout.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/test_readout.cpp) / [test_readout.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/test_readout.log) — standalone C++ `Readout::load()` check against `readout.q8`, GGUF, `freq64.ids`, plus 6 negative tests, built via `bash "$B/verified-build"` (`1737/1737` protected hashes, `-Wall -Wextra -Werror`, exit 0).
- [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s5patch/RESULT.md) — this report.
