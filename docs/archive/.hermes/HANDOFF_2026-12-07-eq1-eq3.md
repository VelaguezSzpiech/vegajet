# Handoff 2026-12-07 — Equation 1 (TP / minimax / tropical argmax / split-K) + Equation 3 (differential GDN tree)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

Branch `feat/universal-engine`. **Committed, not pushed.** Four commits on top of `bf9c7a4`:

| SHA | What |
|---|---|
| `b9b5ede` | SGPR gate hardening, deterministic barrier sense, minimax splitter, Eq3 GDN tree kernels |
| `32951f2` | register the three new tests in ctest |
| `f40e1d4` | `tools/check_eq1_eq3_gates.sh` |
| `d263b88` | document `VEGAJET_EQ3_GDN_TREE` in the CLI env table |
| `215b30c` | CHANGELOG entry |

**The ~1,000-line pre-existing WIP is deliberately NOT committed.** It is still in the working tree
(`docs/archive/.hermes/HANDOFF_2026-12-06.md`, `CMakeLists.txt`, `cli/universal_cmd.cpp`, `core/vm_engine.cpp`,
`core/vm_engine.hpp`, `ops/kernels/vj_vm_straight.hip`, `ops/kernels/vj_vm_straight_desc.hpp`) and snapshotted at
`/srv/dev-bulk/vj-universal/backup/preexisting-wip-bf9c7a4.patch`. My hunks were staged out of the shared files with
`git apply --cached`, so the two are separated.

## Starting state (do not re-derive)

- 3 MI50s are `card0`, `card1` and **`card3`** by BDF in the rig notes (not repeated here: this file is tracked). `card2` is an **NVIDIA** nanosecond device — reading `card2`'s hwmon gives the wrong card. Power cap is **200 W** per card, not the 150 W rule
  (`release/contrib/hardware/set_power_cap.sh`) that `tp3_plan` still assumes.
- Build dirs: `gpu-gate` (ROCm, main tree), `cpu-werror` (CPU, `-Werror`), `baseline-wt`/`baseline-build`,
  `head-cpu`, `levers-wt`/`levers-build`/`levers-cpu` (HEAD + selected levers, no WIP), `backup/`, `backup/levers/`.
- Toolchain: `VEGAJET_ROCM_PATH` points at the Therock 7.12 tree (path in the rig notes).
  `llvm-objdump-18` has **no** `--amdhsa-code-object-metadata`; use `llvm-readobj-18 --notes`.
- GPU entry: `~/.local/bin/gpuq run --cards 0,1,2 --max-sec N --wait N -- <cmd>`, and the engine needs
  `VJ_ALLOW_GPU=1` inside the window.

## Proven on hardware (3x MI50, Qwen4-35B-A3B TP=3, 24.84 GiB Q4_K_XL)

Barrier-sense fix, identical binary and command, `--sweep 3`:

| | runs token-identical | ms/token |
|---|---|---|
| before | **2/3** (run 2 diverged) | 10.13 / 10.09 / 10.80 |
| after | **3/3** | 11.64 / 11.57 / 11.62 |

The "before" tree looked ~15 % *faster*; that was the bug, not a win — the skipped barrier made it skip
synchronisation. Both raw M=1 (`VEGAJET_MTP_K=0`) and live MTP (`spec=8/18`, accept 0.44) reach 3/3 after the fix.
For reference, the shipped levers measured **neutral** against `HEAD + barrier-fix` in both modes
(MTP on: 16.13/16.05/16.57 vs 16.21/16.25/16.09 ms/token; 1-layer fixture 0.77–0.84 ms/token both).

Eq3 toggle `VEGAJET_EQ3_GDN_TREE=0` vs `1` on the 1-layer fixture: tokens identical, 0.77–0.84 ms/token both, 2/2
identical each — the arm is inert (see below), and default-off is safe.

Gates: ctest **326/329**, all 3 failures reproduce identically on pristine HEAD (**0 regressions**);
ASan+UBSan clean on the three added tests; `privacy_audit.sh` rc=0; `vj_hsaco_gate` → `max_sgpr_spills=0` on
`vj_universal_vm.hsaco`, `vj_universal_vm_nolicm.hsaco`, `vj_vm_spec_ops.hsaco`.

## Root causes found (keep these, they cost real time)

1. **Barrier sense.** Kernels wait for an *exact* sense match (`vj_vm_straight.hip:99`
   `ld_u32_glc(&bar[16]) == sense`, same contract `vj_universal_vm.hip:1363`). `reset_sequence()` set
   `bar_sense = 0`, so every run's first barrier expected `1` — exactly what the previous run leaves behind when it
   used the slot an odd number of times. If the zero-upload lost the race with the next dispatch, waiters were
   released early and consumed half-written scratch, **silently** (`io.status` stays 0). Fix: prime once
   (`RankState::bar_primed`), never re-zero. This also explains the `8 -> 4 -> 7` spec-step oscillation.
   Ruled out by audit: the cascade/EMA governor is a per-`generate()` local; MoE LRU / EVICT / hot-refill /
   async prefetch are not on the universal-VM path at all.
2. **SGPR spills were invisible.** The msgpack reader never parsed `.sgpr_spill_count`/`.vgpr_spill_count`, so the
   LICM build of `vj_universal_vm.hsaco` loaded green with 10–16 SGPR spills into VGPR lanes on 7 of 9 kernels.
   `vj_hsaco_gate` did not check it either. Both are fixed; `-disable-machine-licm` is now on *both* VM twins.
3. **Split-policy / LM-head minimax was reverted** (patches kept in `backup/levers/eq1-split-policy.patch` and
   `eq1-sharder-minimax.patch`). Two reasons: it broke `test_universal_e2e` — a 64-row test head cannot give 3 ranks
   a whole 64-row unit, so rank 2 got an empty slice and attach was refused — and it bought no measured speed.
   Note HEAD **already** sharded `output.weight` (`vm_engine.cpp` `shard_head` guard), and the head is <1 % of the
   byte stream (151936x2560x4.5 bit ≈ 200 MB of 24.84 GiB), so a head-only hunk cannot move `ms/tok`.
4. `card2` mis-mapping and the 200 W vs 150 W discrepancy above.

## Eq3: what is wired and what blocks it

Wired behind `VEGAJET_EQ3_GDN_TREE=1` (default off): the code object is in the loader's optional list, three
`BatchKernels` slots resolve via `try_k`, and per GDN layer the engine allocates the FP32 tape, a 72 B
`VjGdnTreePlan`, a 40 B `VjVmTreeDesc` and `pa[8]`, publishing real device VAs. The dispatch arms on
`launchable = plan.conv_w && plan.raw_in && plan.stride_in`.

It never fires, correctly, because **`vj_gdn_tree_verify_kernel` does not return early at `commit_node_a == 0`**
(only `commit` does, `vj_vm_spec_ops.hip:502`), and the producers are missing. Remaining work, in order:

1. **Conv ring transpose.** Engine stores `[conv_dim][K-1]` (`vj_vm_batch_ops.hip:687`, `vj_universal_vm.hip:905`);
   the tree kernels index `[K-1][conv_dim]` (`vj_vm_spec_ops.hip:170`, `:541-550`). Firing verify before this reads
   past a 4-row ring. Either migrate both paths to one layout (blast radius: the hot 1-token kernel + goldens) or
   keep a mirrored ring plus a transpose dispatch.
2. **Plan producers**: fill `conv_w`, `raw_in`, `stride_in`, `rec_out`, `ring_out`; decide the node→row bias
   (nodes 1..M vs tokens 0..M-1 — a negative pointer bias is unsafe at the arena start).
3. **Numerics for real parity** (blocks Mode B 0 ULP, not the wiring): the tree path has no L2 norm of k/q and no
   `1/sqrt(dv)` (chain normalises inside `vj_universal_vm.hip:935-943` / `vj_vm_gemm.hip:637-644`), and the
   reduction order differs (64-lane `wave_sum` vs 16-slice `sum16`) — 1–2 ULP. Expect to start at
   `max|dS|/|S| <= 1e-6` before tightening.
4. `step_batch` M=2..8 partial accept today costs `restore_recurrent_slot` (~60 memcpy dispatches, 2 regions x 30
   GDN layers) or `restore_recurrent` + `prefill_chunk(1+acc)` ≈ **~1,200 dispatches**. That is the real target.
   Note M=5..8 never has fast slots (`(M-1) <= kMaxVerifySnap == 3`).
5. `kMaxBatchTokens` stays **8**: `vj_vm_gemm.hip` holds the batch in `toks[8]`/`acc[8]`; widening drops tokens
   8..15 silently. The tree path has its own `kMaxTreeTokens = 16`.

## Open items for the owner

- `baseline-wt` is **not** pristine HEAD any more (it carries the 11-line barrier fix so the A/B measured levers,
  not the bug). A raw-HEAD number needs a fresh worktree + build.
- `test_cli_reference` / `test_interp_dense_qwen3` / `test_interp_qwen4exp_e2e` fail **identically on pristine
  HEAD** (doc drift on `prune`, `logits read-back failed`, `no host implementation for opcode 2872320`).
  `VJ_VM_SUBPROF` remains undocumented — it comes from the WIP, not from this pass.
- The `run/TRIPPED` latch cleared this session was a stale clock pin on the third MI50, stale since
  2026-12-06. Owner ruling now in force: if `run/TRIPPED` reappears, **stop** and do not clear it.
  Verified before clearing: `kfd` idle, heartbeat current, all three MI50s at sclk 1725 MHz / 43–45 °C, fans off max.
- Nothing has been pushed.
