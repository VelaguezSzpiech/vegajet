# Independent CPU-Only Audit: Native Draft-Head QAT (Spec5)

**Mode:** Strictly offline, CPU-only (`VJ_ALLOW_GPU=0`, 1 thread, no GPU/gpuq/network/subagents/live edits).  
**Scope:** `P/tools/m5n/{m5n_spec_capture.inc,m5n_spec_dataset.py}`, `/srv/dev/projects/torchspec-nano-offline/torchspec/vegajet/{nano_readout.py,cli.py}`, `B/spec5/{prep.py,native}`, `/srv/dev-bulk/datasets/torchspec/nano-english/{track1,track5,track5-native}`.  
**Constraint check:** No user text, no token content, no performance claims, no writes outside `/srv/dev-bulk/builds/m5n/fast/agents/s5review`.

---

## Verdict

**HOLD — Fix 1 P0 + 1 P1 before launching the Card 0 run.**

Capture data, split isolation, GGUF Q8_0 integrity, FP16 dynamic range, loss/gradient math, and analytical VRAM budget all pass CPU-only verification. However, `spec5/native` currently fails CPU preflight with a precision flag mismatch (P0), and `nano_readout.py` contains a fragile GPU-vs-CPU exact-equality gate right before saving `readout.q8` (P1) that can abort the entire run after training completes.

---

## Findings

### P0 — Blocking

1. **`B/spec5/native:14` passes `--dtype bfloat16` for both `cpu` and `live`.**
   - `nano_readout.py:163` enforces `require(dtype == (torch.float32 if cpu else torch.float16), "native precision")`.
   - `_resolve_dtype("bfloat16", cpu)` (`trainer.py:178`) returns `torch.bfloat16`, causing immediate failure (`ValueError: native precision`). This reproduces `B/spec5/native-pre.json` verbatim (`audit_nano_readout.log`).
   - On `live`, MI50 (`gfx906`) only passes accidentally because `_resolve_dtype` coerces `bfloat16 -> float16` with a stderr warning.
   - **Actionable fix:** pass `--dtype float32` when `device=cpu` and `--dtype float16` when `device=cuda`.

### P1 — High Risk

1. **`nano_readout.py:274-276` compares CPU `pack()` against GPU `fake_quant_weight()` with exact `np.array_equal`.**
   - `candidate = pack(update().detach().cpu().numpy())` executes IEEE division/rounding on x86 CPU NumPy, while `expected = fake_quant_weight(update(), "q8_0", group_size=32).detach().cpu().numpy()` executes on ROCm `gfx906` GPU.
   - Simulated 1-ULP division-vs-reciprocal difference on a `1536×3072` perturbed matrix produced **`2` differing weights** (`audit_nano_readout.log`).
   - If even one of the `772×3072` (`2.37M`) weights falls on a `.5` rounding boundary and diverges between GPU and CPU, `require(np.array_equal(unquant(candidate), expected))` aborts **after** all training steps finish and **before** `readout.q8` and `summary.json` are written.
   - **Actionable fix:** evaluate `expected` on CPU (`fake_quant_weight(update().detach().cpu(), ...)`) or pack directly from the exact `scale_fp16` and `q` tensors computed on the same device.

2. **`B/spec5/native:14` relies on `$A` (and `$B`), which `B/unified/qat-env` does not export.**
   - `set -u` will abort unless the caller exports both `B` and `A` before calling `spec5/native`.

3. **No engine consumer for `VJN5Q8A1` (`readout.q8`) exists yet in `P/tools/m5n/`.**
   - Grep found zero references to `VJN5Q8A1` or `readout.q8`. The Card 0 run produces a standalone overlay file; engine loading and paired A/B evaluation require a separate implementation.

### P2 — Observations & Caveats

1. **`nano_readout.py:110` (`pack()`):** does not check `np.isfinite(d)` after casting `max(|w|)/127` to `<f2` (confirmed with `overflow_1e7`: `pack()` emitted `inf` without raising; `unquant()` caught it).
2. **`nano_readout.py:111` rounding convention:** `np.rint` / `torch.round` use round-half-to-even; ggml `quantize_row_q8_0_ref` uses `roundf` (half-away-from-zero). Confirmed on exact `.5` ties (`d=1.0, x=[127, 2.5, 0.5, -2.5]` -> `[127, 2, 0, -2]`); `0` diffs observed across `320k` random normal weights vs `roundf(w * (1/d))`. Both dequantize identically via `q * fp16(d)`.
3. **Train/eval domain & row coverage:** `train` = `code` + `prose` (18 histories, `9,657` rows); `eval` = `edit` (9 histories, `6,871` rows) — deliberate leave-domain-out split. With `counts >= 2` (`nano_readout.py:153-155`), **`772` rows** are selected (not `1,536`). Only **`38.17%`** of eval rows (`86/278` unique eval top-1 tokens) belong to the 772 trainable rows; the remaining `61.83%` are frozen and can only change via suppression of competing tokens in the 772 set.
4. **Effective step count:** `stop = min(max_steps=900, 3 * ceil(9657/48)) = 606` steps (not `900`).
5. **Eval reporting & screen gap:** `evaluate()` logs `heldout_full_screen_{before,after}` by depth 1/2/3 only (no `base` vs `think` or `updated` vs `frozen` breakdown). On a 64-row eval sample, `1/64` disagreement was observed between full-screen `h @ screen.T` argmax==teacher_top1 (`0.7500`) and engine `hit` (`0.7656`), reflecting the engine's 1-bit `draft_screen` + `draft_rerank` path.
6. **`m5n_spec_dataset.py:102-104`:** sums unreachable counts across all 3 depths into one counter per `(split, mode)`.
7. **`m5n_spec_dataset.py:109`:** `stream` dtype is `u1` (safe for `35` captures; wraps at `>=256`).
8. **GPU memory margin (unverified on hardware):** analytical tensor peak for `S=65536, D=3072, M_train=772, batch=48` is **`0.5354 GiB`** (`screen` fp16 `0.3750 GiB` + trainable/Adam fp32 `0.0445 GiB` + transient fwd/bwd `0.1159 GiB`); ~`0.73 GiB` estimated with 1.25× allocator + 64 MiB overhead vs `vram_limit_gib=1.79` (capped at `<=1.8` in `nano_readout.py:217`). Actual rocBLAS fp16 GEMM workspace and HIP caching allocator overhead cannot be measured without a GPU run.

---

## Verified PASS Areas

- **Capture alignment (`m5n_spec_capture.inc`, `m5n_spec_engine.inc`, `vj_m5n_engine.cpp`, `spec5/host`):**
  - `spec5/host:11` builds without `M5N_PACKED`. `draft_lanes` with `n=1` invokes `run_block(-1, "")` and `write_mix(s.shared_norm, s.h)` directly feeding `draft_screen`/`draft_rerank`.
  - Depth 0 uses committed target `before` (`e.lane_prev[0]` / `e.hidden(0)`) and writes committed `s.mtp.kv[p]` / `s.mtp.ikey[p]` before `t+1` reads position `p`. Depths 1–2 use `e.draft_hidden(0)` matching `vj_m5n_engine.cpp:4567`.
  - `capture.log` confirms `35` `S5_CAPTURE` rows, `0` errors, `peak mem=[57,54,59]C`, `gpuq verify` schema matches `gpu_grant()` (`power_cap=175`, `mclk_mhz=1140`).
  - `base` vs `think` diff check: **`2,040/2,040`** active rows differ in hidden/logits; **`0`** inactive rows differ.
- **Train/eval leakage (`audit_data.log`):**
  - `track1` `manifest.jsonl` SHA256 matches `track5-native/native.json`.
  - Unique tail hashes: `train=6`, `eval=3`, `overlap=0` (same 9 tails reused across the 3 stops `8192/249984/1047552`, with `0/9` identical anchors across stops).
  - Unique anchor hashes: `train=18`, `eval=9`, `overlap=0`.
  - Anchor 8-gram overlap: `0/993` (`0.00%` of eval). Anchor 16-gram overlap: `0/1209` (`0.00%` of eval).
  - Exact `h`-vector overlap between train and eval: `0`.
  - Trainable row selection uses only `train["ids"][:, 0]`.
- **Q8_0 & GGUF fidelity (`audit_data.log`, `audit_nano_readout.log`):**
  - `freq64.ids` SHA256 matches (`722075a0...`), sorted, `65,536` unique ids in `[0, 228724]`.
  - `output.weight`: shape `(262144, 3072)`, type `8` (Q8_0), offset `54318558368`, `readout_sha256` match (`6fa40052...`).
  - All `6,291,456` Q8_0 blocks finite; `0` zero, negative, subnormal, or `-0.0` FP16 scales; codes in `[-127, 127]`, `0` `-128` codes.
  - `nano_readout.train_readout(..., device="cpu", dtype="float32")` passed on real data (`preflight=True`, `train=9657`, `eval=6871`, `updated_rows=772`, `max_roundtrip=0.0`, CUDA not initialized).
  - `serialize()` header (`VJN5Q8A1`), size, map SHA256, and base readout SHA256 passed.
- **FP16 numerical safety (`audit_data.log`):**
  - `h` absmax `133.4660` (train), `136.1151` (eval); `h -> fp16` finite with `0` zero-underflows (`max_abs_err=0.0618`).
  - `w_f32` absmax `0.3515` (`w_f16` finite, `max_err=1.20e-4`).
  - Sampled full-screen logits (64 train, 64 eval): `[-17.71, 36.65]` (far below FP16 max `65504`), `p32` vs `p16` `argmax_agree=1.0000` (`max_logit_diff <= 0.0066`).
- **Loss / gradient / optimizer (`audit_nano_readout.log`, `audit_step_loop.log`):**
  - Masked `-1` top-64 entries receive zero gold probability mass; `gold` sums to 1.0.
  - `frozen` receives no gradient; `delta` receives finite non-zero gradient; loss weights `0.6 + 0.25 + 0.15 = 1.0`.
  - 10-step CPU simulation (`D=3072, S=256, M=16, B=8, lr=0.12`): loss decreased `7.4355 -> 7.2571`, `delta` stayed in `[-0.1626, 0.1626]`, `16/16` rows changed cleanly with exact Q8 round-trip.
- **CLI / wrapper routing:** `$HOME/.local/bin/vj spec` execs `/srv/dev/opt/venvs/rocm-kl-lora/bin/torchspec-vj`.

---

## Deliverables & Verification Logs

- [audit_data.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_data.py) / [audit_data.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_data.log) — integrity, leakage, base-vs-think diffs, FP16 dynamic range, Q8_0 GGUF block audit, sampled `p32`/`p16`/engine agreement (exit 0).
- [audit_nano_readout.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_nano_readout.py) / [audit_nano_readout.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_nano_readout.log) — `_resolve_dtype`, `pack`/`fake_quant_weight`/`unquant` edge cases, 1-ULP GPU/CPU divergence reproduction, `serialize()` header check, real `train_readout(cpu, float32)` preflight, VRAM estimate, tiny forward/backward check, `bfloat16` error reproduction (exit 0).
- [audit_step_loop.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_step_loop.py) / [audit_step_loop.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/audit_step_loop.log) — 10-step CPU simulation of optimizer/loss/Q8 pack loop (exit 0).
- [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s5review/RESULT.md) — this report.
- Temporary scratch artifact: `tmp/test_readout.q8` (only under `s5review/tmp`).

---

## Minimal Pre-Run Checklist (before Card 0)

1. Update `B/spec5/native` to pass `--dtype float32` for `cpu` and `--dtype float16` for `live`, and ensure `B` and `A` are set/checked explicitly.
2. Fix `nano_readout.py:274-276` so `expected` and `candidate` are computed on the same device (CPU) or packed directly from the same `scale_fp16`/`q` tensors.
3. Re-run `bash spec5/native cpu` to confirm `preflight=true` before submitting the Card 0 `gpuq` run.
4. Keep in mind that `readout.q8` (`VJN5Q8A1`) still needs an engine loader + paired A/B check before any serving use.
