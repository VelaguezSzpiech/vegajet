# VegaJet Decode X-Ray (`vj_xray`) — HBM2 Roofline, ISA & Barrier Forensics

`tools/vj_xray.py` is VegaJet's end-to-end GPU decode diagnostic framework. It runs a real query through `vegajet run --universal`, captures **100% of all launches across all TP ranks** with zero extrapolation, disassembles the production `gfx906` `.hsaco` to audit inner-loop memory-level parallelism (MLP), and produces compact, LLM-readable bottleneck ledgers and before/after parity diffs.

---

## 1. How It Works (Zero-Tax Architecture)

1. **Separate Profiling `.hsaco` (`-DVJ_VERIFY_SUBPROF=1`):**
   - Built alongside production kernels as `vj_vm_verify_straight_w4_prof.hsaco` and `vj_vm_verify_straight_prof.hsaco`.
   - **Production `.hsaco`s add 0 bytes** to Vega 20's 24,576-byte SQC L1I cache and 0 VGPRs.
   - Profiling builds pack two 32-bit counters into each unused `uint64_t` slot of `bar_base + 128..255` across **every launch**:
     - **Low 32 bits:** 25 MHz `s_memrealtime()` end timestamp of each phase.
     - **High 32 bits:** exact spin-wait ticks of **each individual `tile_flag_sync` barrier**.
   - Also records exact **PCIe BAR0 peer spin-wait ticks** inside `ar_tile_hcpost_ss_verify_m` (`ar_wait_tile`), exact **live unique experts `U`** on all MoE layers, and all **AQL inter-dispatch gaps**.
2. **Engine Telemetry Dump (`VJ_XRAY_JSON=<path>`):**
   - `core/vm_engine.cpp` emits a structured JSONL trace containing exact model/rank sharding dims (`meta`), per-step host + GPU wall accounting + per-rank sub-phases + per-barrier waits + per-layer `moe_u` (`step`), and generated token IDs (`summary`).
3. **Offline `gfx906` ISA & Recursive Bottleneck Analyzer (`tools/vj_xray.py`):**
   - Disassembles the production `.hsaco` with `llvm-objdump -d --mcpu=gfx906` to detect every backward-branch inner loop and count `buffer_load_dwordx4` (NT vs cached), narrow 16-bit `ushort` scale loads, `s_waitcnt vmcnt(0)` stalls, `v_dot4`/`v_dot8` density, quarter-rate ALU ops (`v_mul_lo_u32`, `rcp`, `rsq`, `exp`), global atomics, and L1D flushes (`buffer_wbinvl1`).
   - Merges live hardware timings, calibrated per-card HBM2 bandwidth ceilings (`doctor --bench`), sysfs power/clock/TMem/RAS telemetry, and ISA constraints into three outputs:
     - **`xray.json`** — complete machine-readable report (used by `diff`).
     - **`xray_brief.md`** — compact brief designed to paste directly into an LLM context.
     - **`xray_deep.md`** — exhaustive ledger with all phases, all inner loops, all barriers, all 40 MoE layers' `U`, and every discovered bottleneck (`BN-01..BN-N`).

---

## 2. Quickstart Commands

### Run a Live Hardware X-Ray
Runs through `tools/rig_queue.sh` by default so GPU jobs stay serialized and RAS-checked:

```bash
python3 tools/vj_xray.py run \
  --model <PATH_TO_MODEL> \
  --out-dir /tmp/xray_baseline \
  --tp 3 --mtp-k 1 -n 64
```

Useful flags:
- `--tp N`: Tensor-parallel rank count (default `3`).
- `--mtp-k K`: Fixed `VEGAJET_MTP_K` for deterministic A/B comparisons (default `1`; omit or set `--mtp-k 0` for raw `M=1`).
- `--no-dense-w4`: Test `Q8_DP4A` dense weights instead of `VEGAJET_DENSE_W4=1`.
- `--env KEY=VAL`: Pass extra engine env flags (repeatable, e.g. `--env VEGAJET_ROUTER_F16=1`).
- `--bin PATH` / `--hsaco-dir PATH`: Override the `vegajet` binary and `.hsaco` directory.
- `--card-bw BW0 BW1 BW2`: Override calibrated HBM2 bandwidths in GB/s (defaults to measured `841.2 746.3 839.7`).

### Compare Before vs After (`diff`)
Always run `diff` after any kernel or engine change to verify **bit-exact token parity** and see the exact per-phase `Δ ms` and `Δ GB/s`:

```bash
python3 tools/vj_xray.py diff /tmp/xray_baseline/xray.json /tmp/xray_after/xray.json
```

### Re-Analyze an Existing Trace Offline
```bash
python3 tools/vj_xray.py analyze /tmp/xray_baseline/xray_raw.jsonl --deep
```

---

## 3. How to Read the Output & Drive Open-Heart Surgery

1. **Section 1 — 100% Wall-Time Reconciliation:**
   - Splits `wall_step_ms` into six mutually exclusive buckets that sum to 100%:
     `GPU Active Compute+HBM` + `Intra-Chip Barrier Spin-Wait` + `PCIe BAR0 Peer Spin-Wait` + `AQL Inter-Dispatch Gaps` + `Layer 0 Bytecode` + `Host/MTP/H2D/D2H/Rollback`.
   - Compare `GPU Active Compute+HBM` against the exact `HBM2 Roofline` floor to see how much compute/memory latency is recoverable.
2. **Section 2A — Inner-Loop `gfx906` ISA Forensics:**
   - Lists every hot inner loop (`WEIGHT_STREAM_DOT8`, `WEIGHT_STREAM_DOT4`, `FMA_STREAM_OR_GDN`) with `x4/wait (MLP)`, narrow `ushort` scale loads per iteration, and quarter-rate ALU ops.
   - `LOW_MLP (x4/wait < 2.0)` + `USHORT_SCALES` + `VGPR63` explains *why* a weight-streaming loop only achieves ~10% of HBM2 bandwidth.
3. **Section 2B — Per-Barrier Spin-Wait & Workgroup Imbalance Forensics:**
   - Breaks down the `tile_flag_sync` tax by **each individual barrier** and separates `Phase Total ms = Net Compute ms + Barrier Wait ms`.
   - High `Imbalance %` (`WG_IMBALANCE_SEVERE >= 35%`) proves workgroup `0` finished early and sat spinning for wave-tail or uneven-load straggler workgroups in that exact phase.
4. **Section 3 — Recursive Bottleneck Findings (`BN-01..BN-N`):**
   - Ranked by recoverable `impact_ms`, each finding gives exact evidence, the `file:line` / symbol anchor, and a concrete surgery prescription while respecting hard silicon guardrails (`L1I_BOXED`, `VGPR63`).

---

## 4. Recommended Closed-Loop Workflow

1. Capture baseline: `python3 tools/vj_xray.py run --out-dir /tmp/xray_base --mtp-k 1 -n 64`
2. Pick the highest-impact actionable `BN-xx` finding (checking Section 2's L1I headroom before editing a kernel).
3. Rebuild (`ninja -C <gpu-build> vegajet`) — verify `vj_hsaco_gate` + `vj_isa_scan` pass with `0 B` spill and `0` SGPR spills.
4. Capture candidate: `python3 tools/vj_xray.py run --out-dir /tmp/xray_cand --mtp-k 1 -n 64`
5. Diff: `python3 tools/vj_xray.py diff /tmp/xray_baseline/xray.json /tmp/xray_after/xray.json`
6. Keep only if token parity is `EXACT MATCH` (or explained 1-ULP reduction-order change verified clean), RAS is `0 UE / 0 CE / 0 DE`, and target phase + wall latency improved.

---

## 5. Verified X-Ray Campaign Baseline (`2026-12-08`, `TP=3` `Qwen4-35B-A3B-UD-Q4_K_XL`, `M=2`, `VEGAJET_DENSE_W4=1`)

Using `vj_xray.py`, six verified engine/kernel optimizations reduced `verify_batch` GPU time from **`10.93 ms` → `9.96 ms/step` (`-0.97 ms/step`)** and wall step from **`12.11 ms` → `11.15 ms/step`** (`81/81` launches straight-line, `bar_wait` `1.47 → 0.85 ms`, HBM2 achieved `87.6 → 97.5 GB/s`, `167.04 tok/s` at `0.88` accept / `177.8 tok/s` matched, `10.90 ms/step` uninstrumented `--sweep 4 -n 128` with `4/4` identical parity, `0 UE / 0 CE / 0 DE`). Bit-exact BF16 router auto-packing is enabled by default for zero-padded BF16 routers (opt-out via `VEGAJET_NO_ROUTER_BF16=1`). See `docs/qualification/EXPERIMENT_LOG.md` (Phase 5) for the full 18-run query ledger, kept wins, and ruled-out experiments.
