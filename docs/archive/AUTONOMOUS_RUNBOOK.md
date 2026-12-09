# Autonomous runbook — universal engine (raw M=1 determinism, then Eq3)

Working copy of the standing directive. Paths are given as variables so this file stays free of host-specific
values (the privacy audit scans tracked files).

```
REPO      = the vegajet-universal checkout, branch feat/universal-engine
MODEL_40L = the 40-layer Qwen4-35B-A3B Q4_K_XL first shard
FIXTURE_1L= the 1-layer qwen3-30b-a3b fixture
BUILD     = the gpu-gate build directory (targets: vegajet, <name>_hsaco)
```

## Mandate

1. Raw M=1 greedy decode reaches **4/4 token identity across 3 consecutively cold-started processes** on the
   40-layer model at TP=3.
2. `s.eq3_tree` (`VEGAJET_EQ3_GDN_TREE=1`) with `kMaxVerifySnap = 7` wired, verified on live TP=3 hardware at
   `M >= 5`, committed with measured dispatch collapse and throughput.
3. Then attack the top `s_memrealtime()` bucket under the inner-loop rules below.

## Never do (closed by measurement)

- Re-test: wire precision (`kArFlagFp16Wire` / `VEGAJET_FAST_DOT8`), cross-run state bleed as a *whole*,
  `VJ_VM_SYNC=1` inter-launch sync, uninitialised scratch / rollback ring / Eq3 tape (`VJ_VM_POISON` 00 vs aa),
  the 1L fixture as a TP=3 determinism oracle, `VJ_VM_FORCE_FLUSH_L1=1` on every barrier.
- Never use `VJ_VM_TRACE`: its per-launch host readback drains the AQL queue and suppresses the race.
- Full-tree rebuilds mid-loop; full `ctest` / sanitizers inside the loop; GPU access from subagents.

## Loop rules

- Build only changed targets. Never wipe a build directory for an mtime glitch; `rm -f` the stale artifact.
- Gate kernel work on the 1L fixture (<10 s) before loading the 40-layer weights; use env toggles inside one warm
  process instead of paying the model attach twice.
- One frozen-tree gate at the end: `-O3 -Werror`, targeted `ctest`, ASan+UBSan on touched tests, the hsaco gate,
  `./tools/privacy_audit.sh` (must exit 0 without advancing the baseline).
- ISA gates on every code object: 0 B private spill, 0 SGPR spills, VGPR <= 48 streaming / <= 64 tiled,
  `.text < 24,576 B`, `lds_dword == 0`. New kernels must be listed in the gate manifest before they can load.

## Phase 1 — determinism (instrument first)

`VJ_VM_RING_HASH=<dir>` writes a VRAM ring of device-computed 64-bit digests, one row per launch of the M=1 plan
(`ops/kernels/vj_vm_diag_hash.hip`, its own code object, loaded only when the variable is set). The digests ride
the same queue as the model, so nothing is read back during a run; `reset_sequence` dumps the ring at each run
boundary (queue already idle) and zeroes it. Compare `run<N>.rank<R>.bin` files on the host.

Established with it so far:

- The divergence is **intra-rank**: TP=1 on the 40-layer model diverges too, on the first decode step, with a
  one-token prompt (no prefill KV). The cross-rank AllReduce protocol is not implicated.
- The first diverging launch is always a **full-attention mixer** (`vj_vm_gqa_straight`, layers 3, 7, 11, ...).
  The GDN blocks and the FFN/MoE blocks that precede it agree bit for bit, and every run differs from every
  other run at that launch — a per-launch race, not a warm-up artefact.
- Timing is unaffected (decode ms/token matches the un-instrumented binary), so the instrument does not hide it.

Next: tap the attention block's own stages (`qg_out`, `k_out`, `v_out`, the paged K/V cache, `attn_out`) with the
same digest call, from a diagnostic build (`-DVJ_VM_RING_STAGE_TAPS`) so the production code object keeps its
registers and `.text`, and find which handoff inside the block is racy.

## Phase 2 — Eq3

Wire `s.eq3_tree` layer resolution in `step_batch()`, keep `commit_mode = 0` (bit-exact chain replay) as the
default, and A/B `VEGAJET_EQ3_GDN_TREE=0` vs `1` at `M >= 5` in one warm process: dispatches/step, ms/step,
speculative tok/s, 3/3 token identity, 0 UE / 0 DE, temperature.

## Deliverable

Root cause + commit SHA for the determinism fix, the Eq3 A/B table, the ISA gate table, `privacy_audit.sh` rc=0,
final temperature and RAS ECC status.
