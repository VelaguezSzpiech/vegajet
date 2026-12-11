# Phase C — deep technical implementation plan (VJ-302 … VJ-313)

**Branch:** `lane/docs-c` · **Scope:** docs only, no code in this PR · **Applies to:** `v0.3.0` (gate VJ-313, day 18)
**Companion doc:** XGMI (VJ-300/301), MI100/gfx908 (VJ-307) and gfx900 (VJ-312) are **not** detailed here; this
document only cross-references them where a shared interface is involved.

Every claim below about the current code was read from this tree. Where a number comes from a measurement it is
labelled *measured* and the file that records it is named. Where a number is a target it is labelled *target*.
Nothing here is a qualification record: "code-complete" never means "supported" (`AGENTS.md`).

---

## 0. The basement: what Phase C builds on

Phase C is not greenfield. Nine of the eleven items are upgrades of host-side controllers and kernels that already
exist; two (Vulkan, PP) need a new seam. The seams, and who owns them:

| Seam | Today | Phase C consumer |
|---|---|---|
| **Draft source** (`core/spec_engine.hpp`, `core/suffix_trie.hpp`, `core/spec_cascade.*`, `core/spec_policy.*`, `core/mtp_draft.hpp`, `core/fr_spec.*`, `core/evict_controller.*`) | Ornith-only, env-gated, per-request suffix automaton + neural drafter + zero-tax cascade | VJ-302, VJ-303 |
| **Planner** (`core/vram_planner.*`, `core/rig_planner.*`, `core/quant_registry.*`, `core/quant_repacker.*`, `core/sharder.*`) | Scores `IQ_*`/`Q4_DOT8`/`Q8_DP4A`; no 3/2-bit natives | VJ-304, VJ-306 |
| **Kernel dispatch** (`core/kfd_runtime.hpp`, `ops/kernels/*.hip`, `ops/kernels/hsaco_gates.txt`) | One AQL queue per GPU, in-order; ~100 dispatches/token on Ornith | VJ-305, VJ-309 |
| **Offload/residency** (`core/moe_offload.*`, `core/moe_lru_cache.*`, `core/moe_lru_sealed.*`, `core/moe_slot_launch.*`, `core/moe_draft_budget.hpp`) | Frequency-gated LRU admission, sealed slot kernels with generation ledgers, synchronous refill | VJ-306 |
| **Transport** | TP only (BAR0 P2P AllReduce, `core/tp3_plan.*`); no socket data path | VJ-311 |
| **Device abstraction** | `kfd::Runtime` is the only backend; models call `rt.enqueue_kernel(g, kernel, …)` directly | VJ-309 |
| **Packaging** | `Dockerfile`, `release/`; no bootable image path | VJ-308 |

### 0.1 Contract headers this plan codes against

`include/vegajet/` does not exist yet — VJ-100 freezes it (see `docs/archive/briefs/A0_contracts_claude.md`). Phase C is
written against these intended headers; where a Phase C item needs a field that the contract does not have, the step
is marked **contract:** and must land as its own PR *before* the dependent step, per `AGENTS.md`.

- `include/vegajet/planner.hpp` — `HwProfile`, `Plan` (per-tensor format, per-rank shard, KV budget, offload set,
  predicted tok/s + quality, `explain()`), `PackFormat` (`.vjpack` manifest).
- `include/vegajet/ir.hpp` — `ModelGraph`, the ~15-op set, the op-registration hook.
- `include/vegajet/transport.hpp` — `Transport` (allreduce/allgather today), extended for stage frames (VJ-311).
- `include/vegajet/device.hpp` — **new**, needed by VJ-309 only (see §7.3).

### 0.2 Gate mechanics (used by every step below)

1. **ELF gate.** Every `.hsaco` kernel must be listed in `ops/kernels/hsaco_gates.txt` (class `stream` ≤ 48 VGPR,
   `tiled` ≤ 64 VGPR), with `private_segment_fixed_size == 0` and `< 24 576 B` of code. An unlisted kernel fails the
   build — a new kernel without a manifest line is a build break, not a warning.
2. **CPU test gate.** `vj_test(<name>)` in `CMakeLists.txt` builds `tests/<name>.cpp` against `vegajet_models` and
   registers it with ctest. Host-only logic must be provable here.
3. **Privacy gate.** `tools/privacy_audit.sh` exits 0: no home paths, no mount paths, no PCI BDFs, no lowercase
   model/VBIOS extensions, no copyleft header drift.
4. **Rig gate.** `/dev/kfd` is single-owner: `tools/rig_queue.sh --cards N -- <cmd>`. Results append as JSON lines to
   `$RIG_RESULTS/<date>.jsonl`; the queue JSON is the only accepted perf evidence.
5. **Parity.** 129/129 bit-exact token match against the reference set for *any* change to runtime, kernels or IR. For
   a deliberately lossy format (VJ-304) parity is restated as "kernel ≡ host oracle on the same packed bytes, and the
   reference set is run at the plan that the pack names" — see §3.6.

### 0.3 Sources to merge from local branches (read-only; do not check out)

| Branch | What it already contains | Phase C use |
|---|---|---|
| `feat/v1.3-tpn` / `v13/dot8-planner` | IQ3_XXS / IQ2_S repacker with odd-256 B rows and XOR tile swizzle; **measured-bandwidth promotion rule** in the VRAM planner (`VEGAJET_V13_DOT8_PROMOTE`, default off); expert pack + io_uring/O_DIRECT reader; `tests/test_v13_dot8_universal.cpp`, `tests/test_v13_dot8_promo.cpp` | VJ-304 (format/planner/pack), VJ-306 (expert pack reader) |
| `v13/tree-gpu` | `core/spec_tree.{hpp,cpp}` (tree drafts, tree acceptance, KV commit plans), tree verify kernels, `tests/test_tree_*.cpp` | VJ-302 (tree drafts), VJ-303 (D-Loop/tree verify) |
| `backup/v13-tree-gpu-clean` | Clean ancestor of the above | Fallback if `v13/tree-gpu` conflicts |

**Relicensing hazard:** the `spec_tree.hpp` on `v13/tree-gpu` still carries the pre-relicense
`PolyForm-Noncommercial-1.0.0` header. Any cherry-pick must rewrite the header to `AGPL-3.0-only` (the repo's
provenance note in `CHANGELOG.md` and `THIRD_PARTY_NOTICES.md` governs) **and** the privacy audit re-run.

---

## 1. VJ-302 — SuffixDecoding default-ON (CPU suffix trees + adaptive governor)

**Acceptance (CSV):** lossless; no slowdown on prose.

### 1.1 Current state

| Piece | Where | Behaviour today |
|---|---|---|
| Depth-bounded trie | `core/spec_engine.hpp` `spec::SuffixTree` | Inserts every window up to `max_depth=24` per token (`std::unordered_map` per node); `draft()` expands best-first into a scored tree; `MoeKGovernor` picks K from observed α |
| Suffix automaton | `core/suffix_trie.hpp` `sfx::SuffixIndex` | O(1) amortized `push`, O(1) `longest_match` (= `link(last)`), linear-chain `draft(max)`, `continuation_degrees()` for the chain |
| Zero-tax cascade | `core/spec_cascade.{hpp,cpp}` | Skips the neural drafter when the suffix match is long enough *and* the chain is confident; verification unchanged ⇒ lossless |
| Governor + policy | `core/spec_policy.{hpp,cpp}` `AcceptanceGovernor` | Windowed per-position acceptance, k-level hysteresis with periodic probe, `observe(proposed, accepted)` |
| Engine wiring | `models/ornith/ornith_gpu.cpp:5809-5990`, `run_greedy_suffix()` at 5323 | Suffix-first only inside the Ornith hybrid loop; `min_chain` from `mtp_draft::suffix_min_chain()`; `VEGAJET_SPEC_CASCADE`, `VEGAJET_MTP_SUFFIX_MIN4` |
| Defaults | `models/ornith/ornith_gpu.hpp:29` `use_suffix_spec = false` | Suffix-only decoding is **opt-in**; `zero_tax_catchup` is default-ON for Ornith Hybrid only |

Gaps against the paper (arXiv 2411.04975): no **global** (cross-request) tree, no `MAX_SPEC = α·p` rule, no
score-based selection between candidate trees, no automatic off-switch on prose, and no path for non-Ornith models
(the IR families of VJ-205).

### 1.2 Target design

Three host objects, all pure CPU, no device types:

1. **`sfx::SuffixStats`** — per-state transition counts added to the automaton so a draft node carries an empirical
   acceptance estimate `D(N) = count(child)/count(parent)` (this is the paper's `D(N)`).
2. **`sfx::SuffixPool`** — two trees: `per_request` (today's `SuffixIndex`) and `global` (a bounded ring of the last
   `N_global` tokens across all live requests, ≈ 1–4 M tokens, rebuilt by compaction when it overflows). `draft()`
   returns up to `max_nodes` ancestors-closed nodes, each with `D(N)`, depth and source tag.
3. **`spec::SuffixGovernor`** — implements `MAX_SPEC(p) = clamp(α·p, k_min, k_max)` with α ∈ [1,4] from an EWMA of
   accepted tokens per cycle, plus the paper's hybrid handoff: build both trees, score
   `SCORE(T) = Σ D(N)`, take the best; if `SCORE ≤ τ` hand the cycle to the neural drafter (τ = the neural drafter's
   mean accepted tokens from its own `AcceptanceGovernor`, clamped to `[1, 6]`). Per-request hysteresis: after
   `W_off` consecutive cycles with acceptance `< 0.25` at `p ≥ 4`, the request drops to `α = 1` for `W_cool` cycles —
   this is the prose guard.

Losslessness is structural: drafts are proposals; `spec_engine`/`spec_policy` verification is untouched.

**Default-ON semantics** (this is the part the CSV acceptance tests):
`--spec=auto` (new default): suffix drafting enabled for every architecture, but a cycle only *uses* a suffix draft
when `SCORE(T) > τ`; the governing invariant is `E[tokens]/t > 1` from the measured cost model
(`spec_policy::VerifyCostModel`). On prose (low match length, low `D(N)`) the governor emits `k=0` and the engine
takes the identical path it takes today, so a slowdown can only come from tree-build CPU cost — which the budget
caps at 2 % of a decode step (§1.5, P1-3).

### 1.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| add | `core/suffix_pool.hpp/.cpp` | `sfx::SuffixPool::{push,extend,match,push_global,draft_tree,compact,stats}` |
| add | `core/suffix_governor.hpp/.cpp` | `spec::SuffixGovernor::{observe,alpha,max_spec,score,decide,request_reset}` |
| change | `core/suffix_trie.hpp/.cpp` | `SuffixIndex`: add `counts_` per transition, `node_prob()`, `draft_nodes(max_nodes, max_branch)`; keep `draft()` byte-identical for existing callers |
| change | `core/spec_policy.hpp/.cpp` | `PolicyConfig`: `suffix_alpha`, `suffix_k_max`, `suffix_tau_auto`; `DraftSource` selection moves behind `SuffixGovernor` |
| change | `core/spec_cascade.cpp` | `min_chain` becomes the governor's `k` (behaviour-preserving when `alpha=0`/legacy env set) |
| change | `models/ornith/ornith_gpu.cpp` | `run_greedy_suffix` + hybrid loop call the governor; delete the two `getenv` sites; `opt.suffix_*` defaults change |
| change | `models/ornith/ornith_gpu.hpp` | `use_suffix_spec` default `true` under `--spec=auto`; add `spec_mode` enum |
| change | `cli/bench.cpp` | `--spec=off\|suffix\|neural\|auto`, `--spec-alpha`, metrics line |
| add | `tests/test_suffix_pool.cpp`, `tests/test_suffix_governor.cpp` | see §1.6 |
| change | `CMakeLists.txt` | two `vj_test()` lines |

Contract touch: `planner.hpp` gains `Plan::speculation{ mode, alpha, k_max, tau, global_tree_mb }` and an
`explain()` line (`"spec: suffix α=2 k≤11 τ=3.4 (neural mean 3.2)"`). **contract:** PR first.

### 1.4 PR-sized steps (order matters; each ≤ 600 lines)

| # | Step | Size | Depends |
|---|---|---|---|
| C302-1 | `SuffixIndex` transition counts + `draft_nodes()` + oracle test vs brute-force n-gram counting on 50 k synthetic tokens | ~260 | — |
| C302-2 | `SuffixPool` (global ring, compaction, per-request isolation) + tests: global-off ≡ today's output, global-on never returns a token not in history | ~320 | C302-1 |
| C302-3 | `SuffixGovernor` (α·p rule, `SCORE`, τ handoff, prose hysteresis) + replay test on recorded acceptance traces (fixture: 5 traces × 2 k-configs) | ~300 | C302-2 |
| C302-4 | Engine wiring: Ornith loop uses the governor; legacy env path preserved behind `--spec=legacy`; **token-dump identical** with `--spec=legacy` | ~380 | C302-3 |
| C302-5 | Default flip + IR seam: a `spec::DraftRouter` that the IR executor (VJ-205) calls, so non-Ornith families get suffix drafting; `--spec=auto` default; metrics `spec_suffix_cycles`, `spec_suffix_accept`, `spec_tree_us` | ~420 | C302-4, VJ-205 |
| C302-6 | Perf A/B + prose guard tuning; publish the 3-workload table in `docs/EVICT_DEPTH.md` §"suffix governor" | ~120 | C302-5 |

Fastest integration order: 1→2→3 merge with no rig; 4 is the first rig PR (1 card); 5 after VJ-205 lands; 6 nightly.

### 1.5 CPU-testable vs rig-only

**CPU (all of 1–3, plus determinism of 4):**

```bash
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_suffix_pool|test_suffix_governor|test_spec_policy|test_spec_cascade' --output-on-failure
```

Pass criteria (asserted in the tests, not eyeballed):
- `draft_nodes()` on 10 k random histories: every returned node's `D(N)` equals `count(child)/count(parent)` from an
  independent `std::map` counter (±0 for integer counts).
- Global-off config produces byte-identical draft vectors to the pre-PR `SuffixTree::draft()` on the same history.
- Governor: on a trace with mean acceptance 0.2, `k ≤ 2` after 32 cycles; on mean acceptance 0.9, `k ≥ 6`; α never
  leaves `[1,4]`; hysteresis fires exactly once per prose streak in the fixture.
- Tree-build CPU cost ≤ 2 % of a 6.0 ms decode step at 4 M history tokens (`SuffixPool::stats().build_us`).

**Rig (C302-6):**

```bash
tools/rig_queue.sh --cards 0 --label spec-suffix -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --spec=auto --json-out results/spec_auto.json
tools/rig_queue.sh --cards 0 --label spec-legacy -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --spec=legacy --json-out results/spec_legacy.json
```

Three workloads, 5 warm runs each, medians compared: (a) prose (a long article prompt, temperature 0, greedy),
(b) code completion, (c) a repeated agent loop (same tool-call scaffold 20×). Pass:
- (a) `tok/s(auto) ≥ 0.99 × tok/s(legacy)` and `129/129` identical tokens;
- (b) `≥ 1.05×`; (c) `≥ 1.10×`;
- `spec_suffix_accept ≥ 0.55` on (c), `≤ 0.15` on (a).

### 1.6 Iteration loop

1. `test_suffix_*` red → green on `build-cpu` (no rig, seconds).
2. Replay a recorded acceptance trace from the previous nightly (`--spec-trace-in`) and check the governor's `k` curve
   matches the trace's optimum ±1.
3. C302-4: `--dump-tokens` diff against the pre-PR dump on the 129-token reference (`tools/token_compare.py`) —
   must be identical with `--spec=legacy`, and identical with `--spec=auto` on prose.
4. C302-5/6: 1-card gate (`tools/vj_dev.sh` is kernel-only; here use `vegajet bench --tp 1`), then the nightly
   3-card run.

### 1.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Global tree pollutes unrelated requests (a chat request drafting from a code request) | Score-gated use only; per-request tree always preferred on ties; global ring capped at 1 M tokens by default |
| Prose slowdown from tree build | Build cost budget test above; α drops to 1 and `k=0` is emitted; ultimate fallback `--spec=off` |
| Duplicate drafts from two trees inflate the verify union (expensive on MoE) | Dedup by token path before `evict::EvictController::decide()`; union cap from `moe_draft_budget` |
| `spec_tree` merge conflict with `v13/tree-gpu` | Land C302-1..3 on `main`'s API (no tree API change), then cherry-pick `spec_tree` separately with relicensing |

### 1.8 Status: CPU core merged; host serving seam wired behind `--spec` (default OFF); Ornith hook pending

Implemented and CPU-proven (no GPU, no `/dev/kfd`):

| Piece | File | Notes |
|---|---|---|
| `sfx::SuffixPool`, `sfx::DraftTree`, `DraftLimits`, `PoolStats` | `core/suffix_pool.hpp/.cpp` | per-request trie over prompt + generated tokens, bounded global trie over past outputs, frequency scored candidate tree, token/node caps with rebuild eviction |
| `spec::SuffixGovernor`, `spec::SuffixDraftRouter` | `core/suffix_governor.hpp/.cpp` | `MAX_SPEC(p)=clamp(α·p,k_min,k_max)`, measured-efficiency on/off hysteresis, prose cool-down, τ score handoff, drafter adapter |
| Host serving adapter | `core/spec_suffix_wire.hpp/.cpp` | `spec::SuffixSpecDrafter` on the real `sched::Drafter` seam: per-request pool created/committed/dropped (ServeLoop `request_finished` hook), shared cross-request tree with the pool's token/node caps, accepted count inferred from committed context growth, `off`/`suffix`/`auto` modes, `CycleReport` sink for /metrics |
| Flag + metrics | `core/config.*`, `cli/serve_cmd.cpp`, `core/metrics.*`, `core/request_scheduler.*` | `--spec off|suffix|auto` through `load_config` (env `VJ_SPEC` > CLI > file `spec` > default `off`); `vegajet_spec_governor_enabled` / `..._governor_k` gauges plus the existing drafted/accepted/verify-step counters; explicit `ServeHooks::request_finished` |
| Tests | `tests/test_suffix_pool.cpp`, `tests/test_suffix_governor.cpp`, `tests/test_spec_suffix_wire.cpp` | D(N) vs an independent `std::map` n-gram oracle, limits, eviction, governor traces; and the seam: IDENTICAL tokens spec on/off on repetitive and random text, acceptance > 0 on repetitive text, governor gates random text off, a shared-tree draft, and `--spec`/`VJ_SPEC`/file precedence |
| Micro-benchmark | `tools/suffix_decoding_bench.cpp` | update / extract latency |
| Build | `cmake/lanes/suffix.cmake` | static `vj_suffix` (pool, governor, wire adapter), does not link `vegajet_core`; `vegajet_cli` links it |

Deviation from §1.3, deliberate: transition counts live on the trie nodes inside `SuffixPool` instead of being added
to `sfx::SuffixIndex` (the suffix automaton). `core/suffix_trie.hpp/.cpp` and its callers are byte-identical, so the
existing `spec_engine`/`spec_cascade`/`mtp_draft::SuffixBypass` paths cannot regress. The trie additionally stores
`kTreeHeadroom = 16` continuation levels above `PoolLimits::max_depth`, so a maximum-depth match still yields a full
draft tree; without that headroom a 24-token match could only propose one token.

CPU measurement on this branch (Release, 200 k synthetic tokens, 512-symbol vocabulary with a recurring 8-token
scaffold; `./build-lane/vj_suffix_bench 200000 5000`): update 6.32 µs/token (~0.11 % of a 6.0 ms decode step),
extract 0.89 µs/draft, mean 7.7 nodes, 100 % match rate on the scaffold, peak RSS ~0.30 GB for both pools at the
default caps. This is a synthetic CPU micro-benchmark, **not** rig evidence, and it does not carry the plan's 4 M-token
global-tree budget by itself. Because a trie adds up to `max_depth + kTreeHeadroom` nodes per token of fresh text,
the node caps (`request_node_cap`, `global_node_cap`), not the token caps, are the binding memory limit in practice;
raise them together with measured RSS, not independently.

C302-4/C302-5 status on this branch: the host seam is complete and CPU-proven. `--spec off|suffix|auto` reaches
`spec::SuffixSpecDrafter` through `serve --mock --slots N`, per-request and shared pools honour the `PoolLimits`
caps, and `/metrics` exposes drafted/accepted plus the governor state. `spec::RouterConfig::enabled` stays `false`
in code: the default is still `off`, and nothing flips it automatically.

Remaining, frozen-file gated (C302-4 on the real model): `models/ornith/ornith_gpu.cpp` is the frozen oracle.
`OrnithLiveEngine` (≈ line 9403) advertises a `sched::BatchEngine` through `sched::SlotBatchEngine`, whose
`step()` rejects any item with `tokens.size() != 1` ("slot batching requires greedy decode"); the model's own
speculation runs inside `run_greedy_dflash2` / `run_greedy_suffix`, not through the host `Drafter`. So on the real
model the host drafter is never consulted. The narrowest hook is one branch in that file's batch `step()`:

* accept `w.n_draft > 0`: run the existing multi-token greedy forward over `w.tokens` (the same left-to-right
  acceptance `run_greedy_dflash2` already implements), commit the accepted KV positions, and return accepted
  drafts + one bonus token in `StepOutput` (the shape `RequestScheduler::commit` expects);
* then in `cli/serve_cmd.cpp` drop the `if (!c.mock)` guard around the adapter install and keep
  `sc.speculative = true`. No other host change is needed: the drafter, `EvictController`, lifecycle hook and
  metrics are already wired.
* alternative (plugin-side, no scheduler): call `spec::SuffixDraftRouter` / `spec::SuffixSpecDrafter` from
  `run_greedy_suffix` and feed it the committed tokens — same governor, same losslessness rule.

Rig A/B (C302-6) is written in `ops/rig_jobs/VJ-302.sh`: job A runs the mock seam on the node CPU today (identical
reply off vs suffix, drafts accepted > 0); job B is queued only with `VJ302_ORNITH_HOOK=1` after the hook above,
and asserts identical 129-token text plus `tok/s(suffix) ≥ 0.99 × tok/s(off)`. MANUAL_RUN.sh carries a `skip`
line until then, so the owner never queues a known-failing job. Flipping the default to `--spec=auto` still needs
the §1.5 three-workload table (prose ≥ 0.99×, code ≥ 1.05×, agent loop ≥ 1.10×, accept ≥ 0.55 on the loop and
≤ 0.15 on prose).

```bash
tools/rig_queue.sh --cards 0 --label spec-suffix -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --dump-tokens results/spec_auto.dump --json-out results/spec_auto.json
tools/rig_queue.sh --cards 0 --label spec-off -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --dump-tokens results/spec_off.dump --json-out results/spec_off.json
python3 tools/token_compare.py results/spec_off.dump results/spec_auto.dump   # 129/129 once --spec reaches bench
```

**Sources:** https://arxiv.org/abs/2411.04975 · https://arxiv.org/html/2411.04975v3 (§"Adaptive Speculation
Lengths", `MAX_SPEC(p)=αp`, α∈[1,4]) · https://github.com/snowflakedb/ArcticInference

---

## 2. VJ-303 — SlimSpec draft head + DSpark / D-Loop drafter + opt-in AcceptMoE

**Acceptance (CSV):** lossless default; opt-in documented.

### 2.1 Current state

- Drafter: DFlash2, 6 blocks, `embedding_length=3072`, `selector_rank=256`, `selector_top_k=16`,
  `target_layers=[2,8,15,21,27,33,40,46]`, byte-accounted in `core/moe_draft_budget.hpp` (that header is the
  authoritative footprint record).
- Drafter LM head: full-vocab per draft row. The only mitigation today is **FR-Spec** (`core/fr_spec.hpp`): score a
  frequency-ranked hot subset of output rows while drafting (`mtp_draft::LmMode::kShortlist`), full-vocab at verify.
  `fr_spec::build_shortlist` + `fr_spec::ShortlistManager` + `tools/build_fr_spec_table.py` produce the table;
  `tests/test_fr_spec.cpp`, `test_fr_spec_lossless.cpp`, `test_tools_fr_spec_table.py` cover it.
- Draft loop: one pass per cycle, `mtp_draft::ChainConfig` / `ChainPlan`, `MtpLedger`, `SuffixBypass`; verification in
  `spec_engine`/`spec_replay`; tree verify exists only on `v13/tree-gpu` (`core/spec_tree.{hpp,cpp}`).
- AcceptMoE: policy in `core/acceptmoe.hpp` (`commit_mode`, `multiplier`, `plain_equivalent`, `cold`), kernel
  `ops/kernels/vj_acceptmoe_plain.hip`, engine gate `VEGAJET_SPEC_ACCEPTMOE` at `models/ornith/ornith_gpu.cpp:983`.
  **Measured:** Hybrid 275 tok/s and **122/129** (lossy) — `README.md` opt-in table.
- Parity diagnostics: `core/dflash_host.{hpp,cpp}` (four divergence points, `rel_l2`), `tools/dflash_parity_diag.py`,
  `tools/dflash_ref/`, `tests/test_dflash_host.cpp`.

### 2.2 Target design

**(a) SlimSpec head (arXiv 2605.10453).** Compress the drafter's LM head, not the vocabulary:
`W_v (V×d) ≈ U (V×r) · M (r×d)`, r ∈ {128, 256, 512}, both operands F16 in VRAM. Runtime per draft row:
`z = M·h` (r×d) then `logits = U·z` (V×r). Bytes per row drop from `V·d·2` to `(r·d + V·r)·2`; for the deployed
drafter (`d=3072`, `V≈128 k`, `r=256`) that is 786 MB → 67 MB per row-equivalent, a 12× reduction, which is exactly
what the paper's 4–5× head speedup implies for a bandwidth-bound gfx906. The head is trained offline (SVD init of the
existing head, then a short low-rank distillation on target hidden states) and shipped as a **sidecar** next to the
drafter GGUF: `draft.head.{u,m}` (F16) + metadata `{rank, dtype, vocab_sha256}`.

**(b) DSpark (arXiv 2607.05147).** Semi-autoregressive: keep the parallel backbone for the first `n_par` positions,
then a *cheap sequential fixup* for the tail (`n_seq` ∈ {2,4}) that conditions each tail token on the previously
accepted draft — this is the paper's answer to acceptance decay. Scheduling is confidence-driven: the head emits
per-position confidence; if `p_i < p_min` the fixup stops, and the draft is truncated before verification. VegaJet
already has the truncation mechanism (`evict::EvictController::decide`, `spec_cascade::truncate_draft`); DSpark only
changes *what* is proposed and *how many* positions get the sequential pass.

**(c) D-Loop (arXiv 2610.07659).** Loop the drafter on its own output inside one cycle: `L ∈ {1,2,3}` iterations,
each conditioned on the KV of the previously drafted block (drafter KV only), with a per-iteration confidence gate.
Effect: longer drafts from the same weights; cost is linear in `L` drafter passes, which is why it is only enabled
when the governor's `E[tokens]/t` model says the extra pass pays. Default `L=1` (identical to today).

**(d) AcceptMoE stays opt-in.** Its routing change is lossy by construction (`commit` mode changes expert sets), so:
default `commitment = 0` ⇒ `acceptmoe::plain_equivalent` ⇒ bit-identical path; documented in
`release/docs/CLI_REFERENCE.md` with the measured 122/129; a test asserts `plain_equivalent(1.0, 1.0, 0)` is true and
that the engine's routing under `commitment=0` equals the plain dispatch byte-for-byte.

Losslessness: (a)–(c) are draft-side only (verification unchanged). The only quality risk is a *lower* acceptance
rate, which shows up as tok/s, never as different tokens.

### 2.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| add | `core/slim_head.hpp/.cpp` | `draft::SlimHead::{load,ready,rank,gemv_row,gemv_rows,ref_logits}`, `draft::SlimHeadSpec{rank,dtype,vocab_sha}` |
| add | `core/draft_schedule.hpp/.cpp` | `draft::Schedule{n_par,n_seq,loops,stop_on_confidence}`, `plan_cycle(conf[], cfg)` → per-position keep mask |
| add | `core/draft_sidecar.hpp/.cpp` | sidecar reader/writer (GGUF-compatible metadata + 2 tensors), sha256 of vocab table |
| add | `tools/slim_head_fit.py` | SVD init + 2–5 k-step distillation from `tools/dflash_hidden_diff` dumps; emits sidecar + a report JSON |
| change | `core/fr_spec.*` | keep as the fallback when no sidecar exists; shortlist and SlimSpec are mutually exclusive per plan (SlimSpec wins: full vocab, no curation) |
| change | `models/ornith/ornith_gpu.cpp` | draft path: if `slim_head.ready()` use `gemv_row`; DSpark/D-Loop behind `opt.draft_sched` |
| change | `models/ornith/ornith_gpu.hpp` | `draft_mode {full, slim, slim_dspark, slim_dloop}`, defaults `slim` when sidecar present, `loops=1` |
| add | `ops/kernels/vj_slim_head.hip` | `vj_slim_head_gemv_kernel` (r ≤ 512 per row, 64-lane wave, LDS-staged `M` tile), `vj_slim_head_gemm_kernel` (M ≤ 12) |
| change | `ops/kernels/hsaco_gates.txt` | 2 lines: `stream` / `tiled` |
| change | `cli/bench.cpp` | `--draft-mode`, `--draft-loops`, `--draft-par`, `--draft-seq`; metrics `draft_head_us`, `draft_accept_pos[]` |
| add | `tests/test_slim_head.cpp`, `tests/test_draft_schedule.cpp`, `tests/test_acceptmoe_plain.cpp` | §2.6 |

**Contract touch:** `PackFormat` gains a `draft_head` block (`{rank, dtype, u_sha, m_sha}`) and `Plan` gains
`draft{ kind, rank, loops, par, seq, acceptmoe_commitment }`. **contract:** PR first (VJ-100 extension).

### 2.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C303-1 | `draft_sidecar` reader/writer + `SlimHead` host reference + reconstruction test | ~300 | — |
| C303-2 | `vj_slim_head.hip` (gemv + gemm) + gate manifest + oracle test vs `SlimHead::ref_logits` (max abs err ≤ 2e-3 on F16) | ~420 | C303-1 |
| C303-3 | `slim_head_fit.py` + one trained sidecar for Ornith's drafter + report (reconstruction, top-1 agreement ≥ 99.5 %) | ~380 | C303-1 |
| C303-4 | Engine wiring: head selection + metrics; `--draft-mode`; parity (tokens identical, acceptance compared) | ~350 | C303-2, C303-3 |
| C303-5 | `DraftSchedule`: DSpark tail fixup + confidence truncation; CPU replay test | ~330 | — (CPU only) |
| C303-6 | D-Loop iterations (`L=2,3`) + governor cost gate; rig A/B | ~300 | C303-5, C303-4 |
| C303-7 | AcceptMoE documentation + `plain_equivalent` assertion test + `--acceptmoe=commit` warning | ~120 | — |

Fastest order: 1,5,7 are CPU-only and merge first; then 2,3 in parallel (one rig-less, one CPU fit job); 4; 6 last.

### 2.5 CPU vs rig

**CPU:**

```bash
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_slim_head|test_draft_schedule|test_acceptmoe_plain|test_fr_spec' --output-on-failure
python3 tools/slim_head_fit.py --hidden results/hidden_dumps/ornith --rank 256 --steps 400 --out results/draft_head
```

Pass: `SlimHead::ref_logits` vs full-head logits on 512 held-out hidden states: top-1 agreement ≥ 99.5 %, top-5
overlap ≥ 99.9 %, mean |Δlogit| ≤ 0.05. `DraftSchedule`: on synthetic confidence vectors the keep-mask is monotone
(dropping a position drops all later positions), and `loops=1, par=0` reproduces the current plan exactly.
`AcceptMoE`: `plain_equivalent` truth table + a routing-diff test that `commitment=0` produces zero routing deltas over
1 k synthetic steps.

**Rig:**

```bash
tools/rig_queue.sh --cards 0 --label slimspec -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --draft "$VEGAJET_DRAFT_PATH" --draft-mode slim --tp 1 --json-out results/slim.json
tools/rig_queue.sh --cards 0 --label dspark -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --draft "$VEGAJET_DRAFT_PATH" --draft-mode slim_dspark --json-out results/dspark.json
```

Pass: tokens identical to `--draft-mode full` on the 129 reference (lossless); `draft_head_us` ≥ 3× lower;
Hybrid tok/s ≥ 1.03× (SlimSpec alone), ≥ 1.06× (DSpark on prose), and D-Loop only merged if `L=2` beats `L=1` by
≥ 2 % on at least two of the three workloads. AcceptMoE: no perf claim, documentation only, and the flag must print a
`[lossy]` banner.

### 2.6 Iteration loop

`SlimHead` host reference → kernel oracle (5 s per iteration with `tools/vj_dev.sh` style module build) → sidecar fit
(CPU job, minutes) → engine A/B (1 card) → nightly 3-card. Acceptance-rate regressions are diagnosed with
`tools/dflash_parity_diag.py` and `core/dflash_host` (the four divergence points) before touching the scheduler.

### 2.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Low-rank head loses rare-token logits (names, code identifiers) | Rank sweep 128/256/512; keep FR-Spec shortlist as fallback; gate on top-1 agreement over a *code* slice, not just prose |
| Drafter retraining needed per target model (SlimSpec is trained, not analytic) | Ship SVD-only sidecars first (zero training) and let the planner mark them "approx"; distillation is a follow-up |
| D-Loop doubles drafter cost with little acceptance gain | Governor cost gate; default `L=1`; merge only on measured ≥ 2 % |
| AcceptMoE users mistake it for a free win | `[lossy]` banner, docs, and a planner field that records the commitment |

**Sources:** https://arxiv.org/abs/2605.10453 · https://arxiv.org/abs/2607.05147 ·
https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/ · https://arxiv.org/abs/2610.07659 ·
https://arxiv.org/abs/2608.02989

### 2.8 Done in branch `p/vj303` (CPU; rig jobs listed, not run)

| Item | Where | State |
|---|---|---|
| C303-1 sidecar codec + IR head | `core/draft_sidecar.{hpp,cpp}`, `core/slim_head.{hpp,cpp}`, `tests/test_slim_head.cpp` | Done. Format `VJSLIMH1`: ASCII header (`version/dtype/hidden/ffn/rank/vocab/positions/vocab_sha256/tensors`) + F16 `w1[f*d]`, `w2[r*f]`, `u[V*r]`. The head is a 5-node IR graph (Linear·SiLU·Linear·Linear·Softmax) on `ir/cpu.cpp`, digit-for-digit equal to `SlimHead::ref_logits`; a hand-set copy head reproduces the fixture transition. |
| C303-3 DSpark/D-Loop policy | `core/draft_schedule.{hpp,cpp}`, `tests/test_draft_schedule.cpp` | Done as a pure function: `plan_schedule(acceptance, cfg, cost)` → `{n_par, n_seq, loops}`; warm width below `min_samples`, tail below `seq_below`, second pass only above `min_loop_gain`. `plan_cycle` keeps a confidence prefix (p_min inclusive, NaN stops). |
| C303-2/C303-5 drafter on the seam | `core/slim_drafter.{hpp,cpp}`, `core/slim_spec_config.{hpp,cpp}`, `tests/test_slim_drafter.cpp` | Done on `sched::Drafter` with a `HiddenFn` seam. Through the real `RequestScheduler` + deterministic CPU target: tokens identical for `slim`/`slim_dspark`/`slim_dloop`, accepted drafts > 0 with the copy head (148/148, 164/164). Head file resolves flag > env > file. |
| C303-7 AcceptMoE opt-in | `core/acceptmoe_budget.hpp`, `tests/test_acceptmoe_budget.cpp` | Done. Default `off` (and `commitment == 0`) returns `top_k` at weight 1.0, i.e. `plain_equivalent`; opt-in shrinks monotonically with reach probability, floored/capped; `[lossy]` banner for `budget`/`commit`. |
| CLI | `cli/serve_cmd.cpp`, `core/config.cpp`, `release/docs/CLI_REFERENCE.md` | `--spec slimspec` + `--spec-slimspec FILE` (env `VJ_SLIMSPEC_WEIGHTS`, `VJ_SLIMSPEC_MODE`, file key `spec_slimspec_weights`). Default off; validates the head (exit 2 without a file, 1 when unreadable) and reports the plan. It proposes nothing until the hidden-state hook exists. |
| Rig | `ops/rig_jobs/VJ-303.sh`, `ops/rig_jobs/MANUAL_RUN.sh` | Job A = the four CPU checks on the node. Job B (Ornith A/B) gated on `VJ303_HOOK=1` + `VJ303_HEAD`; `MANUAL_RUN.sh` carries the SKIP line. |

**Not done here:** the trained sidecar (`tools/slim_head_fit.py`), `ops/kernels/vj_slim_head.hip` + gates, the engine
attach in `models/ornith/ornith_gpu.cpp` (frozen oracle), `cli/bench.cpp --draft-mode`, and the `PackFormat`/`Plan`
contract fields.

**Next step:** C303-3 (`tools/slim_head_fit.py`) to produce one SVD-init sidecar for Ornith's drafter, then C303-2
(the HIP gemv) against `SlimHead::ref_logits`; attach the head in the frozen engine only after both pass, and run
`ops/rig_jobs/VJ-303.sh` job B for the lossless/throughput gate.

---

## 3. VJ-304 — VJQ3_DOT8 / VJQ2_DOT8 formats + AutoPack integration

**Acceptance (CSV):** 0 spill; measured `vj-eval` quality.

### 3.1 Current state

| Piece | Where | Status |
|---|---|---|
| Format ids | `core/quant_repacker.hpp:23-30` | `VJ_Q2_DOT8 = 4`, `VJ_Q3_DOT8 = 5` exist |
| Packer / dequant / host GEMV | `quant::PackedVjSub4`, `pack_f32_to_vj_sub4`, `pack_f16_to_vj_sub4`, `dequantize_vj_sub4`, `sub4_code`, `gemv_vj_sub4`, `repack_tcc_xor` | complete, CPU-tested (`tests/test_sub4.cpp`) |
| Toggle | `quant::sub4_dot8_bits()` — `VEGAJET_SUB4_DOT8` = `q2` / `q3` | **opt-in, load-time** |
| Kernel | `ops/kernels/vj_sub4_dot8.hip` (98 lines): `vj_sub4_q{2,3}_{gemv,gemm}` + `_xor` twins, 64 threads/row, `M ≤ 8`, group 64, 4× `buffer_load_dwordx4` ILP | built + gated (`hsaco_gates.txt:206-222`) |
| Bench / quality | `tools/vj_sub4_bench.cpp` (BUILD ONLY, never a ctest), `tools/vj_sub4_quality.cpp`, `tests/test_sub4_quality.py`, `test_sub4_isa.py`, `test_sub4_integration.cpp` | exist |
| **Measured** | `README.md` opt-in table | `q3`: raw **92.0 tok/s**, 32-token parity **6/32**, "forces standalone launches" |
| Planner | `core/vram_planner.hpp` `enum class Fmt` | **no** Q3/Q2 entries; no bandwidth entries; no promotion rule |
| AutoPack | `core/quant_registry.hpp` (`ConvertFn`, `UnpackerHook`, `convert_requant_q8`, `convert_requant_q4_dot8`) | **no** `convert_requant_sub4`; not a plan candidate |
| `.vjpack` | `docs/specs/AUTOPACK.md` | no `sub4` field (bits/group/xor) |

The reason `q3` is slower than Q4 despite 22 % fewer bytes is **not** VALU: it is the dispatch change. The sub-4-bit
path loads as a separate engine mode (`ornith_gpu.cpp:526`, `955`, `7999`) that disables the persistent SUPER fusion
and the peer epilogue prepush, so it pays ~100 extra dispatches per token. That single fact drives the step order.

### 3.2 Target design

**Format.** Q3 = 3 bits/weight + FP16 `(scale, zero)` per group of 64 (3.5 bpw); Q2 = 2 bits + the same metadata
(2.5 bpw). Both keep the existing `PackedVjSub4` layout (`qs` planes per 32-column block, `dm` per group) and the
`Kernarg` ABI (`ops/sub4_launch.hpp`, 56 B). `_xor` variants keep the `block ^ (row & 15)` permutation.

**Where it is allowed.** Routed-expert Gate+Up and Down only. Never: LM head, embeddings, attention projections,
norms, router, shared expert. Reason: the routed experts are ~70 % of decode bytes on a MoE (`spec_engine.hpp`
`MoeCostModel::moe_byte_fraction`), and they are the only tensors whose error is averaged over top-k experts; the LM
head and router amplify quantization error through softmax and top-k ordering.

**Promotion rule** (reuse the measured-bandwidth law from `v13/dot8-planner`, not the VALU roofline):
`promote Q4 → Q3 iff  bw_eff(Q3, M) / bw_eff(Q4, M) > 3.5/4.5` and `KLD(Q3) ≤ kld_budget`, with `bw_eff` measured per
M-bucket by `vegajet bench`, i.e. the same shape as `vram::BandwidthTable` with new entries. Q2 is **capacity mode
only**: `--quality-floor` must be relaxed explicitly and the plan must print `capacity mode` (AutoCut/AutoPack refusal
style, `docs/specs/AUTOCUT.md` §"does not silently degrade").

**Dispatch integration (the actual speed fix).** Two kernel changes:
1. `vj_moe_gu_sub4_kernel` / `vj_moe_down_sub4_kernel` added to `ops/kernels/vj_moe_dot8.hip` as **drop-in twins** of
   the VJ_Q4_DOT8 tile bodies (`ops/kernels/vj_moe_dot8.hiph` already factors the body), same launch geometry, same
   output buffer layout — so the SUPER chain can select format per tensor without changing its launch plan.
2. The `M ≥ 9` verify GEMM path (`ornith_gemm_q4a8_m12_x_kernel` family) gets a Q3 twin using the same LDS staging, so
   speculative verify keeps fusion. Q3-Q2 at `M > 8` is out of scope (Q3 verify is dominated by activation loads).

After (1)+(2), `VEGAJET_SUB4_DOT8` stops being a *mode* and becomes a *per-tensor plan field*; the env var keeps
working as a debug override that only changes the plan, not the dispatch path.

### 3.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| change | `core/vram_planner.hpp/.cpp` | `Fmt::VJ_Q3_DOT8`, `Fmt::VJ_Q2_DOT8`; `fmt_bpw` 3.5/2.5; `BandwidthTable::gfx906_defaults()` entries; promotion + bans (`Role::LmHead`, `Router`, `SharedExpert`, `Embed`, `Dense`) |
| change | `core/quant_registry.hpp/.cpp` | `convert_requant_sub4(disk, src, rows, cols, NativeTensor&)`; struct hook `UnpackerHook.target` accepts the new formats; `native_bits_per_weight` values |
| change | `core/quant_repacker.hpp/.cpp` | `sub4_group_for(rows,cols)`, `sub4_bpw(fmt)`; keep `sub4_dot8_bits()` as the override reader |
| add | `ops/kernels/vj_moe_sub4.hip` (or twins in `vj_moe_dot8.hip`) | `vj_moe_gu_sub4_kernel`, `vj_moe_down_sub4_kernel` (M ≤ 16) |
| change | `ops/kernels/hsaco_gates.txt` | 2 lines (`tiled`) |
| change | `models/ornith/ornith_gpu.cpp` | remove the three `sub4_load` mode branches; load uses `plan.tensor_format`; kernel table gains the twins |
| change | `ops/kernels/vj_prefill_dot8.hip` | Q3 prefill twin (optional, only if prefill is in the acceptance run) |
| change | AutoPack (`core/autopack/**`, VJ-201) | candidate set + knapsack with the role bans; `.vjpack` tensor record gains `{fmt, group, xor, bits}` |
| add | `tests/test_v13_dot8_universal.cpp` (cherry-pick), `tests/test_sub4_planner.cpp` | plan-level tests: never promotes a banned role; Q3 chosen only when the law holds |
| change | `tools/vj_sub4_quality.cpp` | per-role KLD report + `--roles routed_gu,routed_down` |

### 3.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C304-1 | Planner formats + bandwidth table + promotion law + bans + `test_sub4_planner` (CPU) | ~340 | VJ-201 |
| C304-2 | `convert_requant_sub4` + registry hook + `.vjpack` field + round-trip test (CPU) | ~300 | C304-1 |
| C304-3 | MoE Gate+Up / Down sub-4 twins, same geometry as the Q4 bodies; oracle test vs `gemv_vj_sub4`/`gemm` reference; gate manifest | ~520 | — |
| C304-4 | Engine: per-tensor format selection replaces the `sub4_load` mode; delete the fusion-disabling branches; token parity at a fixed plan | ~450 | C304-3 |
| C304-5 | Per-role KLD + `vj-eval` delta on the calibration set; publish the quality table; Q2 capacity-mode refusal text | ~200 | C304-2, C304-4 |
| C304-6 | Rig qualification: 0 spill, tok/s, VRAM, 129-token dump at the planned formats | ~120 | C304-5 |

Fastest order: 1→2 CPU-mergeable now (independent of rig); 3 is the only kernel PR; 4 flips the default for
*planned* tensors; 5–6 produce the numbers the gate needs.

### 3.5 CPU vs rig

**CPU:**

```bash
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_sub4|test_sub4_integration|test_v13_dot8_universal|test_sub4_planner|test_quant_registry_plan' --output-on-failure
./build-cpu/vj_sub4_quality "$VEGAJET_MODEL_PATH" --roles routed_gu,routed_down --max-tensors 8
```

Pass: pack/dequant exact for all 2^bits levels × every bit position (`tests/test_sub4.cpp` already does this);
`convert_requant_sub4` reproduces `pack_f32_to_vj_sub4(decoded)` bit-for-bit; planner never promotes a banned role on
any of the five tier-1 SKUs in `docs/specs/HARDWARE_SUPPORT.md`; `.vjpack` round-trip keeps
`{fmt,group,xor,bits}`.

**Rig:**

```bash
cmake -S . -B build-gpu -G Ninja -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_GFX_ARCH=gfx906
cmake --build build-gpu -j"$(nproc)"            # fails if any kernel spills or is unlisted
tools/rig_queue.sh --cards 0 --label sub4-bench -- ./build-gpu/vj_sub4_bench build-gpu/hsaco
tools/rig_queue.sh --cards 0 --label sub4-e2e -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --prefer quality --json-out results/sub4.json
```

Pass criteria:
- **0 B spill** on all four new kernels (`vj_hsaco_gate` inside the build; `tools/hsaco_audit.py` in CI).
- `vj_sub4_bench`: Q3 weight-effective GB/s ≥ 1.10 × Q4 at `M=1`, ≥ 1.05 × at `M=6`; max abs error vs the host
  reference ≤ 1e-4 relative (integer accumulate must be exact — assert `dot8` output equals the int32 reference
  before the scale is applied).
- End-to-end: routed-tensor decode time −8 % or better; **no** regression when the plan stays Q4 (≤ 1 %).
- Quality: Q3 plan mean KLD ≤ 0.010 vs the Q4 plan on the calibration set and `vj-eval ≥ 0.99 ×` Q4 plan; no single
  task −2 pt. Q2 capacity mode: KLD ≤ 0.03, `vj-eval ≥ 0.97 ×`, and the plan text must say `capacity mode`.

### 3.6 Iteration loop and the parity restatement

Per iteration: `build-cpu` unit test (seconds) → `vj_add_hsaco`-style single-module build with the gate (under a
minute) → `test_sub4_isa.py` (checks no `ds_read_b128`/`ds_write` in the sub-4 module, as for the other stream
kernels) → `vj_sub4_bench` (5 s on one card) → `vegajet bench` A/B.

Parity rule for a lossy format: the *plan* is part of the artifact. A `.vjpack` that names Q3 must produce
run-to-run identical tokens, and must match the reference set **that was generated with the same plan**. The
"129/129 vs BF16" gate applies to Q4/Q8 plans only; the Q3 plan is qualified by KLD + `vj-eval`, and the pack
manifest records `quality_estimate` so the gate can tell which claim is being made.

### 3.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| 3-bit unpack VALU cost eats the byte win at `M=1` | Measured `bw_eff` gate (≥ 1.10×) instead of the roofline model; per-role promotion, so Gate+Up can be Q3 while Down stays Q4 |
| Q3 verify at `M ≥ 9` regresses | Keep Q4 for verify-sized batches; planner records the M-bucket |
| Quality cliff on code/math | Per-role KLD, per-task `vj-eval` floor, "no task −2 pt" |
| Pack incompatibility with existing `.vjpack` caches | Manifest version bump + cache key includes the new fields; old packs invalidate (documented, cheap to rebuild) |
| Merge conflict with `v13/dot8-planner` | That branch touched `quant_repacker.*` and `q4_dot8_repack.*`; take its format/planner work as the base of C304-1/2 and rebase the kernel PR on it |

**Sources:** the measurement table is `README.md` (opt-in levers) · `docs/specs/AUTOPACK.md` (pack/plan contract) ·
`v13/dot8-planner` (`tests/test_v13_dot8_promo.cpp` for the measured-bandwidth law)

### 3.8 Done in branches `p/vj304` and `p/vj304-mat` (CPU; no rig run)

Format layer, quality gate and the AutoPack per-tensor fallback are implemented; nothing was imported from
`feat/v1.3-tpn` / `v13/dot8-planner` — its lossless IQ3_XXS/IQ2_S re-code is a different layout from the affine
group-64 formats here, and the branch still carries pre-relicence headers, so the anti-camping pieces were taken
from this tree's existing TCC layer instead (`pack_tcc_deswizzled`, `repack_tcc_xor`).

| Piece | Where | What it does |
|---|---|---|
| Layout spec | `docs/specs/VJQ_SUB4.md` | bytes/block, bit fields, FP16 `(scale, zero)` per 64, guard words, XOR variant and why rows stay dense, exact byte formulas |
| Byte geometry | `core/quant_repacker.hpp` (inline) | `sub4_bits`, `sub4_bpw`, `sub4_group_for`, `sub4_row_bytes`, `sub4_tensor_bytes` (`== total_bytes()`), `sub4_source_supported` |
| Encoder | `core/quant_repacker.cpp` | `repack_to_vj_sub4(disk, …)` = `DecoderRegistry` row decode → `pack_f32_to_vj_sub4`, bit-identical to decode-then-pack for Q8_0/Q4_K |
| Decoder / dot | `core/quant_repacker.cpp` | `dequantize_vj_sub4`, `dot_row_vj_sub4` (FP32 reference, double accumulate), `gemv_vj_sub4` (integer path the kernels mirror) |
| AutoPack | `core/autopack/placement.*` | `plan_sub4(placement, Sub4Mode::{Off,Q3,Q2Capacity})`: routed experts only, triggered by a source-byte overflow, packed byte accounting, `capacity mode` in text+JSON, fail-closed refusals |
| Tests | `tests/test_sub4_quality.cpp`, `tests/test_sub4_autopack.cpp`, `cmake/lanes/vj304.cmake` | per-group error bounds (uniform/gaussian/heavy-tailed/spiked/offset), Q3<Q2, registry cross-check, dot vs dequant, XOR round trip, refusals; planner byte sizes 112/80 B per 256-wide row, 7184/5136 B per 64-row expert, refusals |

**Done in branch `p/vj304-mat`: CPU streaming follow-up.**

- `vegajet plan --sub4 q3|q2-capacity --write-pack model.vjpack` serializes an applied, fitting fallback
  even when the source placement overflows. Source-fitting plans stay source-format; a fallback that still
  overflows refuses the write. No automatic bandwidth promotion is enabled.
- `Placement::to_json(&sub4)` keeps slice `bytes` / `source_offset` as source extents, but card `weights` /
  `total` as packed residency. Each converted slice carries `format`, `group:64`, `bits:3|2`, `xor:false`,
  and `planned_bytes`; the placement carries explicit `capacity_mode` for Q2. Host/cut experts retain source
  bytes. This remains a v2 metadata/identity envelope, not an on-disk native-weight payload or serving ABI.
- `pack::materialize` directly calls the existing row-wise sub4 encoder (no `NativeTensor` registry detour).
  Its preflight checks geometry, role, group/bits/XOR, packed accounting and explicit Q2 capacity mode before
  any sink call. Each bounded chunk emits dense `qs` and `dm` planes with offsets/lengths/row strides plus
  group/bits/XOR metadata, per-buffer SHA-256 and per-rank FNV-1a. Each chunk has a 16-byte code guard;
  residency counts **one guard per slice**, stream byte totals/checksums include **one per chunk**.
  Consumers must assemble planes by row/stride, not concatenate whole chunks into a tensor.
- `vj_pack_verify` uses `core/autopack/sub4_verify.hpp` to check SHA, plane geometry and zero guards, then
  decode first/middle/last rows of every sub4 chunk against `DecoderRegistry` source rows. It enforces
  the documented group-64 max-error and RMSE bounds in `docs/specs/VJQ_SUB4.md` §5 and prints
  `sub4_sampled_rows`. The scratch is one decoded source row plus one decoded output row and packed row;
  this is a sampled CPU quality gate, not full-model KLD, a content identity, GPU upload or authorization.
- `promote_sub4_q3(q3_bw, q4_bw, kld, kld_budget, routed_expert, enabled=false)` is a pure, default-off gate:
  finite positive measurements from the same shape/M bucket, strict ratio `> 3.5/4.5`, nonnegative finite
  KLD/budget and `KLD <= budget`, routed experts only. No Q2 speed promotion and no fabricated bandwidth defaults.
- `test_sub4_pack` exercises a synthetic, genuinely 32 MiB expert tensor through both CLI fallback modes,
  pack serialization, streaming, the real verifier, malformed-field refusals before sinks, corrupted sampled
  codes with recomputed SHA, guards/strides, and repeated byte/SHA/FNV stability. Global allocation tracking
  includes throwing/array/nothrow new/delete pairs (ASan-safe); with a 1 MiB work budget, observed maximum
  tracked live heap was 27,204 bytes and largest allocation 10,752 bytes. The verifier sampled 1,536 rows
  per format. Release and ASan/UBSan CPU round trips passed; the requested existing pack/sub4 regressions
  are run alongside the new test. No top-level CMake or serving-dispatch files were changed.

Reproduce (CPU only, targeted build):

```bash
cmake --build build-lane --target test_sub4_pack test_pack_materialize test_vjpack test_vjpack_cli vj_test_sub4_quality vj_test_sub4_autopack -j2
ctest --test-dir build-lane -R '^(test_sub4_pack|test_pack_materialize|test_vjpack|test_vjpack_cli|vj_test_sub4_quality_cpu|vj_test_sub4_autopack_cpu)$' --output-on-failure
```

Exact next step: collect measured Q3/Q4 bandwidth by routed shape/M bucket and calibrated KLD on the rig
before connecting the default-off promotion gate to a candidate selector. Per-tensor serving/registry hooks,
GPU uploads and fused dispatch remain C304-3/4 work; do not infer them from CPU pack verification.
Rig (C304-5/6): `vj_sub4_quality` on the real model per routed role (KLD + `vj-eval`), then e2e A/B —
`ops/rig_jobs/MANUAL_RUN.sh` retains the existing `skip VJ-304` until those paths are implemented.

---

## 4. VJ-305 — MonoMoE weight-major persistent megakernels

**Acceptance (CSV):** +10 % decode on MoE.

### 4.1 Current state

- Persistent machinery exists: `ops/kernels/vegajet_megakernel_vm.hip` (309 lines) executes a `VjVmOpDescDev` bytecode
  stream in ONE dispatch, with a lock-free grid barrier on isolated cache lines, wave64 DPP fused
  `ResidualAdd + RMSNorm + INT8 quantize`, `< 24 KiB` text, `≤ 64` VGPR. **Measured `VEGAJET_MEGA=1`: 151.6 tok/s,
  −13 %, 27 disp/tok** (`README.md`).
- The production MoE path is *not* that: `models/ornith/ornith_gpu.cpp` issues ~100 dispatches per token across
  `vj_ornith_moe.hip` (router, merged/grouped IQ2_S & IQ3_XXS, SwiGLU), `vj_ornith_moe_m1.hip` (fused M=1 front/back
  with work stealing, 1772 lines), `vj_moe_dot8.hip` (standalone A/B tile bodies), plus AllReduce and LM head.
- Aggressive prefetch was measured *slower*: `VEGAJET_MOE_PREFETCH` 174 → 132–154 tok/s (`CHANGELOG.md` v0.1.2).
- Layer shape on the reference model: 48 MoE layers, 256 routed experts, top-8, `GdnRingSlots`-sized verify batches.

So the honest starting point is: the fused persistent kernel we have is slower than the launch-heavy path, and naive
prefetch hurts. MonoMoE must therefore be **weight-major and union-driven**, not "fewer launches because fusion".

### 4.2 Target design

**Principle.** Verification batches are routed-token sparse: `M` tokens × top-8 across 256 experts touch at most
`M·8` distinct experts per layer, and often far fewer (union measured by `VEGAJET_VERIFY_PROFILE`). Weight-major
means: iterate over the *union of experts* (outer), and over the *tokens routed to each expert* (inner). Each expert's
weight tile is read **once per step**, not once per token — which is where the M>1 win comes from. For `M=1` the win
is dispatch elimination plus overlap: the next layer's router runs on the CUs freed by the current layer's tail, with
the weight stream prefetched into LDS by the same workgroup that will consume it.

**Kernel shape.**
- Grid: one workgroup per CU (60 CUs, 2 CTAs each where LDS allows), persistent for the whole token.
- Stage loop per layer: `(1)` router GEMV + top-8 (device-side, reusing `core/router_s240_layout.hpp` layout, result
  written to an LDS-resident per-token expert list), `(2)` build the union table in LDS (expert → token list, max
  `M·8` entries), `(3)` for each expert in the union: double-buffered stream of Gate+Up (`buffer_load_dwordx4`,
  `s_waitcnt` staged), SwiGLU in registers, Down accumulate, `(4)` AllReduce epilogue for the TP split when needed.
- Grid barrier only at layer boundaries, on an isolated 64 B line (existing technique), with a `s_sleep 1` spin.
- Text budget: the two-block VM discipline (`< 24 KiB`, `≤ 64` VGPR) is a hard gate, enforced by
  `scripts/check_mega_text.py` for `vj_ornith_mega`; the new module gets the same check.

**Why this can win where `VEGAJET_MEGA` lost:** the mega VM interpreted a generic opcode stream (one branch per op,
per layer) and re-read activations per op. MonoMoE has a *fixed* schedule for a given plan — the plan is host-built
(`PersistentPlan`), so the kernel has no interpreter loop and no per-op branches: it walks a table of
(expert, token-offset) pairs. The per-step dispatch count goes from ~100 to 1 (2 for the tail LM head), and the
union loop makes verify-batch cost sub-linear in `M`.

**Fallbacks.** Any of: no LDS budget, non-MoE layer, `M > M_max` (16), or a plan without a persistent grant ⇒ the
existing per-op path. The planner decides per layer, so a partial win is possible (e.g. only the 32 hottest layers).

### 4.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| add | `core/moe_persistent_plan.hpp/.cpp` (CPU) | `moe::PersistentPlan`, `build_persistent_plan(layer_shape, union_max, lds_budget, regs_budget)`, `validate_plan()` → `{ok, why}`; emits a device descriptor array |
| add | `ops/kernels/vj_moe_persistent.hip` | `vj_moe_persistent_kernel` (`M ≤ 16`), `vj_moe_persistent_tail_kernel` |
| change | `ops/kernels/hsaco_gates.txt` | 2 lines (`tiled`) |
| change | `CMakeLists.txt` | `vj_add_hsaco(vj_moe_persistent ops/kernels/vj_moe_persistent.hip)` + the text-size check |
| change | `models/ornith/ornith_gpu.cpp` | per-layer selection: persistent when `plan.ok`, else today's path; descriptor upload once per plan |
| change | `core/moe_slot_launch.hpp` | admit the persistent plan as a consumer of the slot table (so the LRU cache from VJ-306 feeds it) |
| add | `tests/test_moe_persistent_plan.cpp` | CPU: LDS/register/union accounting, monotone sizes, rejection reasons |
| change | `cli/bench.cpp` | `--moe-persistent=auto\|on\|off`, metrics `disp_per_tok`, `union_experts_per_layer` |

### 4.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C305-1 | `PersistentPlan` + accounting + tests (CPU, no kernel) | ~380 | VJ-205 |
| C305-2 | Kernel skeleton: persistent grid, barrier, router + top-8 device-side, union table; output must match the existing router output bit-for-bit | ~520 | C305-1 |
| C305-3 | Gate+Up expert loop with double-buffered streaming + SwiGLU; layer-level oracle vs `vj_ornith_moe_m1` | ~560 | C305-2 |
| C305-4 | Down accumulate + residual + AllReduce epilogue hook; full-layer oracle | ~500 | C305-3 |
| C305-5 | Engine selection + descriptor upload + `disp_per_tok` metric; default off | ~350 | C305-4 |
| C305-6 | A/B and default decision (only if +10 %); text-size/ISA audit; docs | ~150 | C305-5 |

### 4.5 CPU vs rig

**CPU:**

```bash
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_moe_persistent_plan|test_moe_route_group|test_moe_slot_budget' --output-on-failure
```

Pass: for every layer shape in the fixture set (48-layer MoE, 32-layer MoE, dense 4096-wide), `build_persistent_plan`
either returns `ok` with `lds_bytes ≤ 64 KiB` and `unique_experts ≤ M·8`, or a `why` string; union accounting equals a
brute-force `std::set` count over 10 k random routings; a plan built twice is byte-identical.

**Rig:**

```bash
tools/rig_queue.sh --cards 0 --label moe-persist-m1 -- ./build-gpu/vegajet_layer_test --stage moe --m 1,5,16 --json
tools/rig_queue.sh --rig --priority 1 --label moe-persist-3card -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 3 --moe-persistent=on --json-out results/persist.json
```

Pass: layer oracle within `0 B` spill and bit-identical expert outputs for `M ∈ {1,5,16}`; `disp_per_tok ≤ 8`
(from ~100); end-to-end Hybrid tg128 ≥ 1.10 × the same-build baseline (median of 5 warm runs), raw tg128 ≥ 1.04 ×,
129/129 parity, `0 UE / 0 DE`.

### 4.6 Iteration loop

Layer-level only, on the 2-layer golden fixture (`--dump-golden-layers`, then `vegajet_layer_test`): router → union →
Gate+Up → Down, each its own red/green oracle. Never run the full model until all four stage oracles pass — the
persistent kernel's failure mode (a deadlock at the barrier) costs a rig slot and a reset, so barrier logic changes are
tested with `tests/test_aql_ring_deadlock.cpp`-style host simulation first.

### 4.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Union loop loses the work-stealing load balance → idle CUs | Persistent CTA count = `n_cu`, per-expert work pushed through an LDS atomic counter (the existing `m1` trick), measured by per-CU busy time (`VEGAJET_SUPER_PROFILE=2`) |
| Barrier cost at 48 layer boundaries | Barrier only where TP AllReduce already forces one; measured against the current implicit wait |
| Register pressure breaks the 64-VGPR gate | Two-block VM discipline; arithmetic spilled to LDS by design (the gate fails the build, so this is caught early) |
| The kernel is slower (like `VEGAJET_MEGA`) | Default stays off; the merge bar is +10 %, otherwise the PR reports the negative result and MonoMoE ships as a documented experiment |
| Interaction with the LRU cache slot table (VJ-306) | `build_persistent_plan` takes the slot map as an input; if the map is stale (generation mismatch) the plan is rebuilt next step |

**Sources:** https://arxiv.org/abs/2609.04244 · in-tree baseline `ops/kernels/vegajet_megakernel_vm.hip`,
`ops/kernels/vj_ornith_moe_m1.hip`, README opt-in table (`VEGAJET_MEGA`, `VEGAJET_MOE_PREFETCH`)

### 4.8 Done in branch `p/vj305` (host plan + CPU reference executor; kernel not written)

| Piece | State |
|---|---|
| `core/moe_persistent_plan.hpp/.cpp` | `build_persistent_plan` (counting sort of routes by expert, ascending union, per-expert slices, contiguous work list), `validate_plan` (structural + budget re-check), `plan_imbalance`, `plan_cost_bound` |
| `core/moe_persistent_plan.cpp` executors | `execute_plan_ref` (weight-major expert passes + fixed-order combine), `execute_token_major_ref` (baseline), `combine_routes` (`SlotAscending` / `ExpertAscending`) |
| `tests/test_moe_persistent_plan.cpp` | union vs brute-force set on a 16×8 trace, rebuild determinism, bytes (< token-major on a repeating trace), balance bound over 200 random shapes, executor bit-exactness, M=1 / one-expert / 254-empty-expert / duplicate-slot edges, every rejection reason, corruption detection |
| `cmake/lanes/vj305.cmake` | `vj305_moe_persistent` static lib + `test_moe_persistent_plan`, both `-ffp-contract=off` |
| `ops/rig_jobs/VJ-305.sh` | gated A/B: `VEGAJET_MEGA=1` vs `VEGAJET_MOE_PERSISTENT=1`, 129/129 parity, raw tg128 ≥ 1.04× (Hybrid 1.10× is C305-6); MANUAL_RUN has the matching `skip` |

**Reduction order (the exactness contract).** A route is one expert FFN pass with ascending-column float
accumulation (`-ffp-contract=off`, same as `ir/cpu.cpp` Linear/ExpertLinear). The weight-major schedule visits
routes grouped by expert, so it buffers one partial per route and `combine` replays the token-major chain:
token ascending, slot ascending (`y += p[t][j] * partial[t][j]`, `ir/cpu.cpp` ExpertCombine). That makes the
persistent executor **bit-identical** to the token-major reference, which the test asserts with `memcmp`.
`combine_deviations` counts the tokens whose slot experts strictly descend — the only tokens where an
expert-arrival accumulation (`Combine::ExpertAscending`) would change the addition order; that mode is
checked to the fp32 tolerance only, as documented in the header.

**Decisions.**

- **Cost model** is `expert_bytes + count * route_units` per expert (`route_units = 0` prices bytes only), so a
  wide expert can outweigh a hot one. The partition puts group boundaries on the cumulative `k·ceil(sum/N)`
  thresholds with at least one expert per group; that is exactly the `plan_cost_bound()` ceiling
  (`ceil(sum/N) + heaviest expert`), and the bound is asserted on every random shape in the test.
- **LDS accounting** is `32 KiB` (double-buffered Gate+Up stage) `+ 4 B/route + 4 B per union entry + 4 B`;
  a plan over `64 KiB`, over `M = 16`, or with `kPlanVregEstimate > 64` is rejected with a `why` string rather
  than built and failed on the device.
- **Route ids** are masked to the low byte like the device path; negatives and ids outside `shape.experts`
  are rejected, so a plan cannot index past the expert table.
- **The HIP skeleton was skipped, not stubbed.** The upstream-clang preset cannot configure on this machine
  (`clang-offload-bundler` is not installed; the local clang is 18, the lane requires ≥ 19), and
  `cmake/lanes/vj212.cmake` builds only kernels named by `vj_add_hsaco()` in the top-level `CMakeLists.txt`,
  which this lane must not edit. A kernel file that no preset compiles would be untested text.

**Next step:** C305-2 — persistent grid + barrier + device router/union table in
`ops/kernels/vj_moe_persistent.hip`, registered in the top-level `CMakeLists.txt` by the parent with the
`vj_add_hsaco` + text-size check; it must reproduce the existing router output bit for bit before any timing.


---

## 5. VJ-306 — AutoCut v2 runtime hot-expert LRU promoter

**Acceptance (CSV):** +10 % on skewed workloads.

### 5.1 Current state

| Piece | Where | Behaviour |
|---|---|---|
| Admission/LRU policy | `core/moe_lru_cache.hpp` `moecache::MoeLruCache` | `route()` per layer, frequency gate (`admit_after_misses=2`, decay 0.98), `max_admits_per_step=48`, `max_admits_per_layer_step=1`, victims = LRU unpinned, `rebalance()` by Hamilton apportionment, `check_invariants()` |
| Sealed slot kernels | `core/moe_lru_sealed.hpp` + `ops/kernels/vj_moe_lru_refill_dot8.hiph` | `CacheLayout`, `SlotLedger` (generation/epoch), `sealed_stride`, async refill launch |
| Launch planning | `core/moe_slot_launch.cpp` `build_admission_plan(SlotCacheView, admissions)` | turns admissions into repack/upload descriptors |
| Host staging | `core/moe_offload.hpp` `MoeOffload`, `ExpertTable`, `CardWatermark`, `ReadRequest`, `IoCompletion` | page-locked staging, hot/cold split, watermarks |
| Budget | `core/moe_slot_budget.hpp`, `core/moe_draft_budget.hpp` | slot grant from measured free arena; drafter footprint accounting |
| Engine wiring | `ornith_gpu.cpp:4643` (gate), `4856-4876` (route → admissions → **repack launch → `submit_all()` + `wait_all()`** → slot-table upload) | **synchronous**, only `M ∈ [4,16]`, only after a verify pass, all GPUs, `VEGAJET_MOE_LRU` env |
| Anti-pattern already measured | `VEGAJET_MOE_PREFETCH` | 174 → 132–154 tok/s |

So the mechanism exists and is *correct*; what is missing is (a) it never runs during `M=1` decode (the case that
matters for latency), (b) it blocks the step on the transfer, (c) it has no cross-layer budget and no deadline, (d) it
has no prior (`.vjscore`) — it learns from misses only, which is exactly the cold-start problem AutoCut v1 solves.

### 5.2 Target design

A host-side **promoter** that is a pure function of (step context, routing history, plan) → `PromotionBatch`, executed
by a transfer stage that never blocks the token:

1. **Prior.** Load `model.vjscore` (AutoCut v1 offline scoring: activation frequency + gate mass per expert per layer).
   Initial residency = top `slots_per_layer` by prior. This removes the first-100-token thrash.
2. **Observation.** Per layer, EWMA of routed frequency over a window `W=64` steps, plus the current step's union.
   Score = `prior_weight · prior + (1 − prior_weight) · ewma`, `prior_weight` decays as observations accumulate.
3. **Budget.** `bytes_per_step` from measured SDMA/repack throughput (the repack kernel is ~10.8 µs/expert per the
   engine comment at `ornith_gpu.cpp:4850`) and the free-arena slack from `moe_slot_budget`; the batch never exceeds
   `min(max_admits_per_step, bytes_budget / expert_bytes)`. Deadline = the step at which the expert is predicted to be
   routed again (`1/score` steps); an expert whose deadline is later than the end of the current request is not
   admitted.
4. **Execution.** Software pipelining on the existing in-order AQL queue: enqueue the refill for step `t+1`'s
   predictions *between* the layer launches of step `t`, and never `wait_idle` for it. The slot-table update is
   double-buffered with an epoch, so a hit is only possible after the refill's completion flag is set; `SlotLedger`
   generations already give the stale-ticket protection (`MoeLruCache::commit` returning false).
5. **Rebalance.** Every `R=32` steps, `rebalance(total_slots)` with hysteresis (a layer must be over/under pressure for
   two consecutive windows), pinned shared experts excluded.
6. **Promotion of Q4 cache copies.** The cache payload is the DOT8 copy (`vj_moe_dot8.hip` `vj_moe_gu_dot8_lru_kernel`,
   `Dot8RowLayout` from `core/q4_dot8_repack.hpp`) or the sealed payload; the promoter chooses per layer based on
   measured repack cost, not a global switch.

Second AQL queue (`create_aql_queue` per GPU is one today): only as a **P2 optimization** if the interleaved
single-queue version fails the acceptance. A second queue needs its own ring-space math
(`aql_wait_space`, `ring_doorbell`) and a test, so it is not the first move.

### 5.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| add | `core/hot_promoter.hpp/.cpp` | `promo::HotPromoter::{load_prior,observe,plan,deadlines,rebalance,stats}`, `PromotionBatch{layer,expert,slot,bytes,deadline_step,priority}` |
| add | `core/promoter_stage.hpp/.cpp` | `promo::TransferStage::{enqueue, poll, completions, epoch}` — owns the double-buffered slot tables and the completion flags |
| change | `core/moe_lru_cache.*` | `route()` accepts a `prior` seed; `admit()` takes a deadline; expose `pressure(layer)` |
| change | `core/moe_slot_launch.cpp` | `build_admission_plan` gains deadline ordering and a per-step byte budget |
| change | `models/ornith/ornith_gpu.cpp` | delete the `M ≥ 4` gate + `wait_all()` in the promoter block; call `HotPromoter::observe` on every step (including M=1); interleave refills |
| change | `core/moe_offload.*` | `MoeOffload::submit` feeds `TransferStage` (host staging path for experts not in VRAM at all) |
| add | `tests/test_hot_promoter.cpp`, `tests/test_promoter_stage.cpp` | §5.5 |
| change | `cli/bench.cpp` | `--promoter=auto\|off`, `--skew <profile>`, metrics `promo_admits`, `promo_us`, `promo_hit_rate`, `promo_stall_us` |

Contract touch: `Plan::offload.hot_set` (expert ids per layer) and `OffloadBackend::promote(batch) → future` — the
latter is already described in `docs/archive/briefs/A0_contracts_claude.md` ("submit hidden state … → future result"), so the
promoter implements the same future/poll discipline and needs only a `promote` overload. **contract:** PR first.

### 5.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C306-1 | `HotPromoter` policy (prior + EWMA + deadlines + budget) against a fake clock/queue; CPU tests | ~420 | VJ-209 |
| C306-2 | `TransferStage` (double-buffered slot table, epoch/completion flags, stale-ticket handling) with an in-memory device stub; CPU tests | ~380 | C306-1 |
| C306-3 | Engine: observe on every step, interleaved refill on the in-order queue, no `wait_all`; default off (`--promoter=off`) | ~450 | C306-2 |
| C306-4 | Cross-layer rebalance + hysteresis + shared-expert pinning | ~220 | C306-3 |
| C306-5 | Rig A/B on skewed and uniform workloads; default flip only if both gates pass | ~150 | C306-4 |
| C306-6 | (optional) second AQL queue for transfers, only if C306-5 shows `promo_stall_us > 45 µs` | ~300 | C306-5 |

### 5.5 CPU vs rig

**CPU:**

```bash
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_hot_promoter|test_promoter_stage|test_moe_lru_cache|test_moe_slot_budget|test_moe_offload' --output-on-failure
```

Pass: with a Zipf(1.1) synthetic routing trace over 256 experts × 48 layers, `hit_rate` after 200 steps ≥ 0.80 at 44
slots/layer (the prior alone must already give ≥ 0.55 at step 1); admission bytes per step never exceed the budget;
zero stale commits accepted; `check_invariants()` holds after every step; rebalance never oscillates more than once per
`R` steps on a stationary trace; the promoter's decisions are a pure function of its inputs (replay = identical
batches).

**Rig:**

```bash
tools/rig_queue.sh --cards 0 --label promo-off -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --promoter=off --skew code --json-out results/promo_off.json
tools/rig_queue.sh --cards 0 --label promo-on  -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --tp 1 --promoter=on --skew code --json-out results/promo_on.json
```

`--skew code` = the 256-expert working set restricted to ~40 experts by prompt domain (documented fixture). Pass:
skewed `≥ 1.10 ×`; uniform prose `≥ 0.99 ×`; `promo_stall_us p95 ≤ 45 µs`; 129/129 parity; hit rate ≥ 0.75 on skew.

### 5.6 Iteration loop

Policy first, transfer second. Every policy change is proven on the trace replay (CPU, seconds) before a rig run; the
transfer stage is proven on the in-memory stub including a simulated eviction race (commit after re-assignment) so
`SlotLedger` generation handling is exercised without hardware. Rig iteration is 1 card, 5 warm runs, JSON.

### 5.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Prefetch thrash (measured before) | Deadline gate: admit only if reuse is predicted within the request; per-layer cap 1/step; measured `promo_stall_us` |
| Transfer steals HBM bandwidth from decode | Byte budget from measured slack; refill uses the standalone repack kernel (already streaming-shaped) |
| Stale slot hits → wrong expert output | `SlotLedger` generation + double-buffered table + a parity test that deliberately races the commit |
| Promoter + MonoMoE (VJ-305) disagree on the slot map | Single owner: the promoter produces the map, `build_persistent_plan` consumes it (generation-stamped) |
| Skew fixture is not representative | Publish the fixture; re-run on a real workload (agent loop) as a second gate |

**Sources:** `docs/specs/AUTOCUT.md` (definitions, v2 residency), `docs/EVICT_DEPTH.md` (controller semantics),
`core/moe_lru_sealed.hpp` (generation protocol), README (`VEGAJET_MOE_PREFETCH` negative result)

### 5.8 CPU slice — Done in branch `p/vj306`

Implemented the opt-in CPU policy and transfer owner in `core/hot_promoter.*` and `core/promoter_stage.*`,
registered only through `cmake/lanes/vj306.cmake`. Routing counts decay lazily per original expert ID;
priors fade, byte-weighted selection uses a ratio margin, two eligible windows and minimum residency,
and LRU breaks equal-score eviction ties. Initial/pinned placement, resident **plus pending** byte limits,
per-step byte/admission caps, one admission per layer/step and request-end deadline gates are checked.
Policy calls are externally serialized; transfer-stage acquisition/completion supports concurrent batches.

The stage exclusively owns the existing sealed `SlotLedger`. Reservation atomically checks target and
cross-layer demotion generations and read leases before invalidation. Layer-wide RAII leases conservatively
retain layer-stamped snapshots until the last in-flight batch releases; pending/failed/stale completions
cannot publish a payload as a hit. VJ-400 demand rows are copied before their borrowed loader view expires.
`ir/promoter.*` connects this to the existing CPU AutoCut cold path: actual copied F32 gate/up/down payloads
serve hits; misses retain the existing terminal-wait offload protocol and exact combine order. Neither graph
schema nor the frozen GPU oracle changed. Structural cuts remain cuts, not cache candidates.

`vj_promoter_trace` provides a real CPU `--promoter auto|off` flag, `VEGAJET_PROMOTER`, and mode-only config
file, with **flag > env > file > off** precedence; the environment row and CPU-only scope are documented in
`release/docs/CLI_REFERENCE.md`. This is not a new `vegajet bench`/`serve` option.

Observed CPU evidence (Release, targeted `-j2`):

- Fixed-seed 30,000-route Zipf(1.1) request shifted away from the offline initial placement, 256 experts,
  16 slots, 1,024-byte resident cap; after 1,000 warm-up routes: hit rate `0.454552` versus static `0.0148966`,
  gain `0.439655` (43.9655 percentage points), six promotions. Deterministic replay matched expert IDs/generations.
- Same-size stationary uniform trace: hit rate `0.0635517` for both policies, **zero promotions**.
- Tests enforce pending/resident and per-step byte budgets, cross-layer variable-size eviction, pinned experts,
  free-slot preference, two-window hysteresis, zero/oversized budgets, prior decay and short-request exclusion.
- Two simultaneous in-flight batch threads block refill until **both** release; 10,000 racing dispatch acquisitions
  retain matching payloads/generations. Invalid generations, duplicate completion and failed payload/read are tested.
- Qwen3MoE and Mixtral CPU AutoCut logits are bit-identical with/without the promoter, including cached payload
  execution and default-off behavior. Existing GPT-OSS cold execution remains explicitly unsupported.
- `ctest --test-dir build-lane -R '^(test_autocut_promoter|test_promoter_cli|vj_ir_.*)$' --output-on-failure`:
  **20/20 passed**. CLI-reference tests pass (one pre-existing optional live-binary skip).
- AddressSanitizer/UndefinedBehaviorSanitizer runs of the policy/ledger test, CLI and AutoCut cases passed.

**Exact next step:** implement a separately owned GPU DMA/repack/dispatch adapter with a terminal device
completion lease, consume the existing VJ-400 capacity/slack plan, then queue the same-build on/off rig A/B
and parity/RAS gates from §5.5. No GPU runtime integration or performance is claimed by this CPU slice.
`ops/rig_jobs/VJ-306.sh` runs the executable CPU qualification and prints the explicit GPU skip;
`MANUAL_RUN.sh` also records that skip. There is deliberately no pretend GPU job with unimplemented flags.

---

## 6. VJ-308 — VegaJet Live USB appliance

**Acceptance (CSV):** boots on 3 boards.

### 6.1 Current state

Nothing in the tree builds an image. `docs/specs/UI_AND_WINDOWS.md` Part B path 2 defines the product ("boot a
minimal immutable Linux image (VegaJet + drivers + UI) from USB or a second SSD; manage it from Windows in the
browser"), and the roadmap dates it (Mar 29 in v2, now `v0.3.0`). `Dockerfile` exists but is a source-build container,
not an OS image. There is no first-boot path, no node config file, no LAN discovery.

### 6.2 Target design

**Build tool: mkosi** (systemd) over live-build/Ubuntu cubic. Reasons: reproducible declarative config, produces a
GPT disk image with ESP + verity root + extra partitions in one step, supports unified kernel images and
`mkosi qemu` boot smoke in CI, and does not depend on a chroot + squashfs + casper stack whose persistence overlay is
a second, untested code path. Ubuntu cubic is a GUI ISO remaster tool — unusable in CI and unreviewable in a PR.
live-build stays only as a documented alternative for Debian users.

**Image layout.**

| Partition | Contents | Notes |
|---|---|---|
| ESP (FAT32, 1 GiB) | UKI (kernel + initrd + cmdline), systemd-boot | Secure Boot optional (sign with the project key or leave unsigned and document) |
| root A (squashfs, dm-verity) | read-only OS + `vegajet` + UI assets | A/B pair for updates (`systemd-sysupdate`) |
| root B | second slot | swapped on update, atomic |
| `VEGAJET-DATA` (ext4, rest) | models, `.vjpack` cache, node config, logs | labelled; mounted at boot; survives updates |

**Packages.** `linux-image-generic` (≥ 6.8), `linux-firmware`, `mesa-vulkan-drivers` (radv, for `doctor` and the future
Vulkan backend), `systemd`, `systemd-sysupdate`, `avahi-daemon` (mDNS `vegajet.local`), `caddy` or `nginx` for TLS
termination if the node is exposed, and the `vegajet` payload from `release/linux/make-bundle.sh` (a `.deb` wrapper, if
wanted, is C308-2's job; the bundle's only runtime dependencies are libc and libstdc++ — zero ROCm).

**No DKMS.** `amdgpu` is in-tree and gfx906 has been supported since the 4.20/5.x era; the image pins a kernel and a
matching `linux-firmware`. DKMS is rejected for three reasons: (a) it needs headers and a compiler at first boot, which
an immutable image must not ship; (b) it can silently change module behaviour per boot, against the "never change
amdgpu module params" rule; (c) it makes the image non-reproducible. If a kernel feature is missing, the image bumps
its pinned kernel — that is a reviewed change, not a boot-time one.

**First boot.** `vegajet-firstboot.service` (oneshot, `ConditionPathExists=!/var/lib/vegajet/node.yaml`):
1. Enumerate cards via `vegajet doctor --json` (already exists, mockable).
2. Write `/var/lib/vegajet/node.yaml`: API key (32 random bytes, base64url), listen address, model dir, card allowlist.
3. Print a console block: URL, API key, a QR code (text fallback), and the Windows-client instructions.
4. Start `vegajet serve --listen 0.0.0.0:8080 --api-key-file …` with the UI at `/`.
5. If a model is present in the model dir, `vegajet plan` + `serve` start immediately; otherwise the UI shows the
   advisor.

**Update path.** `systemd-sysupdate` pulls a signed image from the release channel, writes the inactive root slot,
reboots. No package manager on the running system.

**CI.** `mkosi --profile usb build` on a GitHub runner (no GPU needed), then `mkosi qemu` boot to a
`vegajet --version` marker in the journal, plus a unit test that parses `node.yaml` produced by a simulated first boot.

### 6.3 Files

| Action | Path | Contents |
|---|---|---|
| add | `packaging/live/mkosi.conf` | base distro, release, packages, bootable=yes, format=disk, verity, partitions |
| add | `packaging/live/mkosi.conf.d/10-gpu.conf`, `20-vegajet.conf` | kernel/firmware; the `.deb` + drop-ins |
| add | `packaging/live/mkosi.extra/etc/systemd/system/vegajet-firstboot.service` | oneshot |
| add | `packaging/live/mkosi.extra/usr/lib/vegajet/firstboot.sh` | doctor → node.yaml → console block |
| add | `packaging/live/mkosi.extra/etc/systemd/system/vegajet-serve.service` | `serve` with `--api-key-file`, restart-on-failure |
| add | `packaging/live/mkosi.extra/etc/avahi/services/vegajet.service` | mDNS |
| add | `packaging/live/README.md` | build, flash (`dd`), persistence, recovery, board matrix |
| add | `packaging/live/test_boot.sh` | qemu boot smoke, greps the marker |
| change | `.github/workflows/*` (existing CI) | `live-image` job: build + qemu boot |
| add | `tests/test_live_firstboot.py` | runs `firstboot.sh` against a fake sysfs/doctor; asserts `node.yaml` schema, idempotence, key uniqueness |

### 6.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C308-1 | `mkosi.conf` + minimal image that boots to a shell in qemu | ~200 | VJ-217 |
| C308-2 | Packages + `vegajet` install + `vegajet --version` reachable in qemu | ~150 | C308-1 |
| C308-3 | First boot + node.yaml + console block + firstboot test | ~320 | C308-2 |
| C308-4 | `serve` unit + API key + mDNS + UI reachable from another machine | ~180 | C308-3 |
| C308-5 | A/B updates via `systemd-sysupdate` + signed image metadata | ~250 | C308-4 |
| C308-6 | Persistence partition + model-dir discovery + recovery doc | ~160 | C308-5 |
| C308-7 | Board matrix boot report (3 boards), README qualification section | ~100 | C308-4 |

### 6.5 CPU vs rig

**CPU/CI (the whole build):**

```bash
mkosi --directory packaging/live --profile usb build
packaging/live/test_boot.sh            # qemu, no GPU: expects the version marker in the journal
python3 -m pytest tests/test_live_firstboot.py -q
```

Pass: image builds reproducibly (two builds, same `sha256` of the root partition given a pinned snapshot); qemu boots
to the marker within 90 s; `node.yaml` parses, has a unique key per boot-fresh image, and the script is idempotent
(second run is a no-op); the image contains no compiler, no headers and no DKMS tree (`dpkg -l` allowlist check).

**Rig (real boards, unavoidable):** three boards — one consumer board with ReBAR on, one board with ReBAR off and
Above-4G decoding on, one board with IOMMU enabled. Pass: boots to `vegajet doctor` clean (no missing firmware), serves
one model over the LAN, UI reachable from a browser on another machine, and a clean shutdown/reboot cycle twice.

### 6.6 Iteration loop

Every change is validated in qemu first (no rig slot, ~2 min); hardware boots are batched (one session, three sticks)
because each boot costs a physical action. Kernel/firmware bumps are their own PR with the qemu smoke as evidence.

### 6.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Boot failure on one board family (UEFI quirks, ReBAR off) | Legacy BIOS boot entry + a documented `nomodeset`-free path; board matrix gate; keep the shell accessible on tty2 |
| Firmware missing for a card variant | `linux-firmware` pinned + `doctor` check at first boot that names the missing blob |
| Model too big for the image; users expect "it just works" | Image ships no weights (licence), UI advisor downloads on first run to `VEGAJET-DATA` |
| Secure Boot blocks the unsigned image | Document the MOK enrolment or ship an unsigned image with SB disabled note; never ship a keys file |
| `systemd-sysupdate` complexity | Fallback: two static squashfs slots + a 40-line `vegajet-live-update` script |

**Sources:** https://github.com/systemd/mkosi · https://manpages.debian.org/live-build ·
https://docs.kernel.org/gpu/amdgpu/ · https://github.com/PJ-Singh-001/Cubic · `docs/specs/UI_AND_WINDOWS.md`

### 6.8 Done in branch `p/vj308` (CPU; no image built here)

The recipe is in `live/` — the file names moved from `packaging/live/` because the lane owns a new top-level
directory, which keeps the CPack `packaging/` tree untouched.

| Piece | What it does |
|---|---|
| `live/mkosi.conf` | Debian trixie, `Snapshot=` pin, `Format=disk` + `Bootable=yes` + `systemd-boot`, `ImageId=vegajet-live`, `RemovePackages=` the toolchain/DKMS |
| `live/mkosi.conf.d/10-gpu.conf` | `linux-image-amd64` (6.12.x from the pin, inside the doctor-supported 6.12-7.0 range), `linux-firmware`, `mesa-vulkan-drivers`, `KernelInitrdModules=amdgpu`, cmdline `amdgpu.vm_fragment_size=9` |
| `live/mkosi.conf.d/20-vegajet.conf` | payload packages, `PostInstallationScripts=mkosi.postinst.chroot` |
| `live/mkosi.repart/` | ESP (UKI, `CopyFiles=/boot:/` + `/efi:/` — the generated defaults are replaced, not merged), verity `root-x86-64` (squashfs, `CopyFiles=/`), `VEGAJET-DATA` (ext4, grows) |
| `live/mkosi.postinst.chroot` | `dpkg -i` the staged CPack DEB, wizard + catalog install, `vegajet` system user, `SYSTEMD_OFFLINE=1` enable |
| `live/mkosi.extra/` | `vegajet-firstboot.service` (oneshot, `ConditionPathExists=!…firstboot.done`), `vegajet-serve.service` (local 127.0.0.1:8080, `EnvironmentFile` key), `firstboot.sh`, `serve.sh` (model launcher), `fstab`, avahi record |
| `tools/live_build.sh` | mkosi/root/debootstrap preflight, stages the DEB at `live/stage/`, builds into git-ignored `live/out/`, prints SHA-256 of image + DEB |
| `tests/python/test_live_config.py` | static recipe tests (see below) |

Decisions that differ from §6.2/§6.3 — each is a reviewable one-liner, not a silent drift:

- **root A is single-slot.** §6.2 wants an A/B pair in the first image; `10-root.conf` carries one verity root and
  the comment names the copy to `11-root-b.conf` that C308-5 does. Shipping a second unused 2-4 GiB slot on a USB
  stick buys nothing until `systemd-sysupdate` has a signed metadata path.
- **squashfs, not erofs**, to stay with the plan's wording; `Verity=data` is the repart-native path either way.
- **`vegajet setup` is still the VJ-218 python tool.** `firstboot.sh` calls `/usr/lib/vegajet/vegajet_setup.py`:
  dry run (no `--yes`, prints the plan), then `--yes`, then `vegajet doctor --report`. When the C++ CLI grows a
  `setup` subcommand the only change is dropping the `python3` prefix.
- **The ESP definition carries its own `CopyFiles=`.** A `mkosi.repart/` directory replaces mkosi's generated
  partition defaults instead of merging with them, so `00-esp.conf` copies `/boot` and `/efi` onto the ESP itself;
  without those two lines the ESP is built empty and the stick does not boot. `test_esp_receives_the_bootloader`
  locks that in.
- **localhost bind is enforced twice** (unit `ExecStart --host 127.0.0.1` and the wizard's `--host`); LAN mode stays
  an explicit owner drop-in, as §6.2 asks.
- **`serve` starts through `serve.sh`, not a bare `ExecStart`.** `vegajet serve` takes the model as a positional
  argument and the image ships no weights, so the unit cannot name one at build time; the launcher resolves
  `$VEGAJET_MODEL` or the newest model in `VEGAJET-DATA/models` at start time and pins the loopback bind. It exits 0
  when no model is present, so `Restart=on-failure` does not spin on a fresh stick.
- **`firstboot.sh` falls back to tmpfs** for its state directory when `VEGAJET-DATA` did not mount (`nofail`), so the
  console wizard still comes up on a wiped partition; nothing persists in that case, which is stated in the README.

CPU verification (no mkosi, no root, no GPU):

```bash
python3 -m unittest discover -s tests/python -p 'test_live_config*.py' -v
ctest --test-dir build-lane -R '^live_config$' --output-on-failure
```

The test parses every mkosi/repart file as INI, checks the package set (kernel, distro firmware, payload present;
no DKMS/toolchain/proprietary blob), the localhost bind, the dry-run→apply→report order, `bash -n` on every script
(shellcheck only when installed), and scans for secrets, home/mount paths and PCI BDFs.

**Exact next step:** on a host with `mkosi >= 25` + `mmdebstrap`, with a CPack DEB built
(`cpack --config build/CPackConfig.cmake -G DEB`), run
`tools/live_build.sh --deb build/vegajet-<ver>-x86_64.deb` and then
`mkosi --directory live --output-dir live/out qemu`, expecting `vegajet-live: installed <ver>` in the journal
within 90 s. Nothing in this branch proves an image boots: `which mkosi` was empty on the CPU host, so no image was
built. Then `ops/rig_jobs/VJ-308.sh` on three boards (ReBAR on / ReBAR off + Above-4G / IOMMU on) fills the board
matrix in `live/README.md`, which is the remaining half of the "boots on 3 boards" acceptance.

---

## 7. VJ-309 / VJ-310 — Vulkan compute backend (Radeon VII / Pro VII) + qualification

**Acceptance:** VJ-309 passes Vulkan CI on Linux RADV; VJ-310 ≥ 50 % of KFD tok/s on Windows.

### 7.1 Current state

Zero Vulkan code. The engine's device surface is `kfd::Runtime` (raw AQL): `core/kfd_runtime.hpp` exposes
`init(vram_arena_gib, host_pinned_mb)`, `load_hsaco`, `get_kernel`, `vram_arena(g).alloc`, `upload_to_vram`,
`enqueue_kernel(gpu, kernel, grid, block, kernargs, bytes, barrier, lds)`, `submit_batch`, `wait_idle`, plus P2P
AllReduce mailboxes. Models call those directly (e.g. `tools/vj_sub4_bench.cpp` is a compact example of the whole
contract in 40 lines). Kernels are HIP `.hip` compiled to `.hsaco` through `vj_add_hsaco` with the spill/VGPR/ISA gate.

Two facts constrain the design and must be stated up front:
- **gfx906 is wave64-only.** Vulkan on Radeon VII / Pro VII reports a subgroup size of 64 and no 32-wide mode; every
  shader must be written for `local_size_x` multiples of 64 and must not assume 32-lane subgroups
  (`subgroupBroadcast` patterns differ from the HIP kernels' `__shfl_xor(..., 64)`).
- **No cooperative matrix on gfx906.** `VK_KHR_cooperative_matrix` is implemented on RDNA3+ (and CDNA); AMD's Windows
  driver does not expose it for Vega either. The matmul must be a classic tiled compute shader using
  `VK_KHR_shader_integer_dot_product` (SDOT/UDOT, present on gfx906) when the driver exposes it, and an
  IMAD-based fallback when it does not — the extension's presence must be **probed, not assumed**, on both RADV and the
  Windows driver.

### 7.2 Target design

**Backend seam.** A thin abstract device interface, with the KFD runtime adapted to it *without behaviour change*:

```
include/vegajet/device.hpp        // contract: Device, Buffer, Kernel, CmdBatch, DeviceCaps
core/device_api.hpp               // vj::dev::Backend (virtual), vj::dev::Caps
core/kfd_device.cpp               // adapts kfd::Runtime -> vj::dev::Backend (1:1, no logic)
backends/vulkan/                  // vk::Backend
```

`DeviceCaps{ wave_size, int_dot, fp16, coopmat, lds_bytes, max_wg, max_push_const, buffer_device_address }`.
The KFD adapter reports `wave_size=64, int_dot=true, coopmat=false` so the *same* capability logic selects kernels on
both backends.

**Kernel set** (SPIR-V from GLSL 4.50 compute, compiled at build time by `glslc`, committed as `.spv` artifacts next to
the `.hsaco` bundle):

| Shader | Replaces | Notes |
|---|---|---|
| `mv_q4_dot8.comp` | `vj_gemv_q4_dot8_kernel` | 64-lane row per workgroup, 4× `dvec4` loads (`dwordx4` equivalent), `dot4add_i8packed` per 32-block |
| `mv_q8_dp4a.comp` | `vj_gemv_q8_dp4a_kernel` | embeddings/LM head later; starts at the router |
| `mm_q4_dot8_tiled.comp` | verify GEMM (`M ≤ 12`) | 8×8 register tile, LDS staging of the activation tile, `local_size 64×4` |
| `rmsnorm_q8.comp`, `rope_kvwrite.comp`, `attn_decode_splitk.comp` | GDN/GQA decode | split-K flash decode with `shared` reduction; no `subgroupShuffle` assumptions beyond 64 |
| `router_topk.comp`, `moe_gu.comp`, `moe_down.comp`, `argmax.comp` | MoE + head | the MoE pair mirrors the HIP tile bodies; Q4_DOT8 first, sub-4 later |

**Dispatch model.** Push constants carry the small arg structs (the sub-4 `Kernarg` is 56 B — fits the 128 B guaranteed
minimum); larger arg sets go through a device-address UBO (`VK_KHR_buffer_device_address`), which lets the existing
host-side argument structs be reused verbatim. One command buffer per token step, descriptor sets pre-allocated per
pipeline (no per-dispatch allocation), pipeline cache persisted to disk on first run.

**Explicit non-goals for v1:** no cooperative matrix, no fp8, no TP across Vulkan devices, no speculative decode on the
Vulkan path until `attn_decode_splitk` + `mm_q4_dot8_tiled` are correct.

### 7.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| add (**contract**) | `include/vegajet/device.hpp` | `Device`, `DeviceCaps`, `Buffer`, `Kernel`, `CmdBatch`, `BackendKind` |
| add | `core/device_api.hpp`, `core/kfd_device.cpp` | `dev::Backend`, KFD adapter |
| change | `core/kfd_runtime.hpp` | no signature changes; the adapter wraps it (keeps TP/AllReduce on the KFD path) |
| add | `backends/vulkan/vk_backend.cpp/.hpp` | instance/device, queues, allocator, pipeline cache, descriptor pools |
| add | `backends/vulkan/vk_shaders/*.comp` | the shaders above |
| add | `backends/vulkan/CMakeLists.txt` | `glslc` rule → `.spv`; `spirv-val` gate; optional (no Vulkan SDK ⇒ backend off, KFD unaffected) |
| add | `tests/test_vk_caps.cpp` | capability selection truth table |
| add | `tests/test_vk_oracles.cpp` | lavapipe-run integer-dot and GEMV oracles |
| add | `tools/vk_bench.cpp` | mirrors `vj_sub4_bench` (GB/s + max abs error) on Vulkan |
| change | `cli/bench.cpp` | `--backend=kfd\|vulkan`, `--vk-device N` |

### 7.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C309-1 | `device.hpp` contract + `Backend` + KFD adapter + parity (tokens identical through the adapter) | ~420 | VJ-205, VJ-100 |
| C309-2 | vk instance/device/allocator/queue + `vk_bench` smoke on lavapipe (no GPU) | ~450 | C309-1 |
| C309-3 | `rmsnorm_q8`, `argmax`, `router_topk` shaders + oracles on lavapipe | ~380 | C309-2 |
| C309-4 | `mv_q4_dot8` with `dot4add_i8packed` + IMAD fallback; int-dot exactness oracle | ~520 | C309-2 |
| C309-5 | `mm_q4_dot8_tiled` (M ≤ 12) + oracle vs the CPU reference | ~480 | C309-4 |
| C309-6 | `attn_decode_splitk` + `rope_kvwrite`; first end-to-end single-card decode on RADV | ~560 | C309-5 |
| C309-7 | MoE pair + IR-path integration (`--backend vulkan`), CI job on RADV | ~520 | C309-6 |
| C309-8 | VJ-310: Windows qualification record (driver version, caps probe, tok/s vs KFD) | ~120 | C309-7 |

### 7.5 CPU vs rig

**CPU (no GPU at all, this is the majority of the work):**

```bash
# lavapipe (Mesa's CPU Vulkan implementation) runs the whole shader set in CI
cmake -S . -B build-vk -G Ninja -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_VULKAN=ON -DVEGAJET_GFX_ARCH=gfx906
cmake --build build-vk -j"$(nproc)"                 # glslc + spirv-val gate
VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json) ctest --test-dir build-vk -R 'test_vk_' --output-on-failure
```

Pass: every SPIR-V module passes `spirv-val` with the Vulkan 1.2 target; `test_vk_oracles` shows the integer dot
kernel equals an int32 CPU reference **exactly** (no tolerance) on 4 k random blocks — if lavapipe does not advertise
`VK_KHR_shader_integer_dot_product`, the capability probe selects the IMAD pipeline and that is what gets validated;
`mv_q4_dot8` matches the CPU
`gemv_vj_sub4`/`q4_dot8` reference within 2e-3 relative; caps table: a device without `int_dot` selects the IMAD
pipeline, a device with `coopmat=false` never selects a coopmat pipeline.

**Rig:**

```bash
tools/rig_queue.sh --cards 0 --label vk-radv -- ./build-vk/vk_bench --device 0 --repeat 20
tools/rig_queue.sh --cards 0 --label vk-e2e -- ./build-vk/vegajet bench "$VEGAJET_MODEL_PATH" \
  --backend vulkan --tp 1 --json-out results/vk.json
```

Pass (VJ-309): RADV CI green on `gfx906` (the rig's Radeon VII is the reference device; MI50 runs the same ISA and
must produce the same tokens); tokens identical to the KFD backend at the same plan on a 129-token reference; decode
≥ 0.5 × KFD tok/s (the roadmap's expectation is 50–70 %).
Pass (VJ-310): Windows record with `vulkaninfo` capture, driver version, `int_dot` presence, ≥ 0.5 × KFD tok/s on the
same model, and no page faults / TDR in a 10-minute soak.

### 7.6 Iteration loop

Shader → lavapipe oracle (seconds, no rig) → RADV one card (`vk_bench`) → end-to-end. Never debug a shader on the rig
without a lavapipe oracle: the failure modes (descriptor mismatch, missing barrier) are identical on both and lavapipe
gives a stack-free deterministic repro.

### 7.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| No cooperative matrix ⇒ matmul far below KFD | Tiled int-dot path is the design, not a fallback; expect 50–70 %; the acceptance is 50 % |
| Wave64-only quirks (no 32-lane subgroup) | All shaders written for 64; a `test_vk_caps` case asserts the backend refuses a 32-only shader set |
| Windows driver lacks `VK_KHR_shader_integer_dot_product` on Vega | Probe + IMAD fallback (≈ 2× the VALU cost, still bandwidth-bound at M=1); qualification records which path ran |
| Descriptor/push-constant limit exceeded by the mega arg structs | Device-address UBO; `max_push_const ≥ 128` asserted at init |
| Vulkan SDK absent on a build machine | Backend is optional in CMake; KFD builds are unaffected (`-DVEGAJET_VULKAN=OFF` default until C309-7) |
| Windows CI unavailable | Qualification is a manual, recorded run (like every other hardware claim in this repo); CI covers RADV + lavapipe only |

### 7.8 Done in branch `p/vj309` (CPU + lavapipe; rig jobs listed, not run)

First slice of the Vulkan backend: the device layer and the five kernels a decode step needs before
any tiling work, each checked against `ir/cpu.cpp` rather than against a hand-written formula.

* `backends/vulkan/vk_api.hpp` / `vk_api.cpp` — the Vulkan 1.0 ABI subset the backend uses, declared
  in-tree so it builds with no Vulkan SDK and no `libvulkan` link dependency (`dlopen` + a resolved
  entry-point table). The struct sizes and offsets were diffed against the real `vulkan_core.h`
  during development: `VkPhysicalDeviceProperties` is read through a prefix struct over an oversized
  buffer, and `limits` starts at offset 296 because it is 8-byte aligned.
* `backends/vulkan/vk_backend.cpp` — instance/device/queue selection (discrete first, then CPU, so a
  laptop falls back to lavapipe), host-visible coherent storage buffers, one descriptor set per
  pipeline, push-constant parameter block, one command buffer per dispatch. Deliberately not the fast
  path: no suballocation, no staging, no pipelining — that is C309-4+.
* `backends/vulkan/vk_shaders/*.comp` — `gemv_f32`, `gemv_q8_0`, `rmsnorm_f32`, `swiglu`, `softmax`.
  `local_size_x = 64` everywhere (gfx906 is wave64-only), shared-memory reductions instead of
  subgroup shuffles, and a hand-written fp16 decode in `gemv_q8_0` (no 8/16-bit storage extension:
  the Q8_0 blocks are read through 32-bit words).
* `cmake/lanes/vulkan.cmake` — `option(VEGAJET_VULKAN ... OFF)`, `glslc`/`glslangValidator` rule,
  SPIR-V embedding, optional `spirv-val` gate, `test_vk_ops`. Without a shader compiler the backend
  still builds and its test skips; the default build has no Vulkan target at all.
* `tests/test_vk_ops.cpp` — the oracle: every kernel against `universal::interpret` on a small graph
  (rows 17 / width 96 for GEMV, width 80 over 3 tokens for RMSNorm, 25x8 SwiGLU, 4x37 softmax, and a
  Q8_0 fixture whose block scales are a normal, a negative and a **subnormal** power of two). Exits
  77 (CTest `SKIP_RETURN_CODE`) with the reason when the machine has no loader/ICD/device or the
  build embedded no SPIR-V.
* `.github/workflows/vulkan.yml` — separate workflow: `glslang-tools` + `spirv-tools` +
  `mesa-vulkan-drivers`, `-Werror`, `spirv-val --target-env vulkan1.2` on all five modules, and the
  oracle on lavapipe where **a skip fails the job** (a green run that executed nothing is worse than
  a red one). A second job asserts the default build has no Vulkan target and no Vulkan test.
* `ops/rig_jobs/VJ-309.sh` — RADV oracle on card 0 and on card 1 (MI50, same ISA) plus a capability
  capture; `ops/rig_jobs/VJ-310.sh` — the qualification record, currently a guard that refuses to
  queue until `vk_bench`/`--backend vulkan` exist (C309-6/7).

Observed here (no GPU; lavapipe 24.0.5 + LLVM 17, glslangValidator 15.1, spirv-tools 2025.1):

```
$ cmake -S . -B build-lane-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON -DVEGAJET_VULKAN=ON
-- VEGAJET_VULKAN: SPIR-V via glslangValidator (...)
$ cmake --build build-lane-vk --target test_vk_ops -j2      # -Werror clean
$ ctest --test-dir build-lane-vk -R 'test_vk' --output-on-failure
100% tests passed, 0 tests failed out of 6        # 5 spirv-val + test_vk_ops
$ VK_ICD_FILENAMES=<lvp> ./build-lane-vk/test_vk_ops
vk device: llvmpipe (LLVM 17.0.6, 256 bits) (api 1.3.274, driver 1, vendor 0x10005)
vk caps: max_push_constants=256 max_storage_range=134217728 wave64_only=1 coopmat=0
ok: 5 kernels match ir/cpu.cpp
$ ./build-lane-vk/test_vk_ops          # same binary, no ICD configured
SKIP test_vk_ops: vkCreateInstance failed: no Vulkan ICD for this process (set VK_ICD_FILENAMES)
# and with no glslc on PATH: "SKIP test_vk_ops: no SPIR-V embedded (glslc/glslangValidator absent at build time)"
```

The same binary also runs on the newer lavapipe here (Mesa 25.2.8, api 1.4.318, LLVM 20.1), which is
a second, independent SPIR-V front end for the same modules.

Two bugs this oracle caught before the rig: the embedding script emitted the SPIR-V words
byte-swapped, which made `vkCreateComputePipelines` die inside the driver's compiler rather than
return an error (the backend now checks the module magic itself and fails cleanly instead of handing
a driver garbage); and the Q8_0 weight upload was not padded to a 32-bit word, so the last block's
final word read past the buffer and the driver's robustness rules zero-filled it.

### Done in branch — VJ-309 second correctness slice / VJ-310 owner job

- Six additional portable shaders: add/mul (including dense bias), embedding gather,
  partial/interleaved/split-half RoPE, stable causal GQA attention with position offset,
  optional window/sinks, explicit KV append, and Q4 dequantizing GEMV.
- `backends/vulkan/vk_executor.*` executes validated dense IR with complete SSA traces,
  strict bindings and transactional IR state. Arithmetic dispatches Vulkan; there is no
  CPU-interpreter fallback. Default and linear RoPE are supported; other scaling and MoE
  fail closed. View/effect operations and transfers remain host bookkeeping.
- Q4 upload adapters preserve Q4_0, native planner `PackedVjQ4Dot8` signed nibble order,
  and padded `PackedVjQ4A8` code/scale planes. They use canonical 20-byte upload blocks,
  not a new disk format. FWHT64 DOT8 is explicitly refused. Q4_K disk decoding and
  integer-dot acceleration are not implemented here.
- `test_vk_dense`: a complete synthetic embedding-to-probabilities decoder layer,
  every intermediate vs `ir/cpu.cpp`, five incremental cached decode steps vs both CPU
  decode and causal prefill, all three Q4 formats (32/64-wide rows), partial/linear RoPE,
  attention masks/windows/sinks/offsets and invalid-binding/state-rollback checks.
  Float tolerance is `3e-5 + 3e-4 * abs(reference)`, not a bit-exact token qualification.
  The frozen IR has no append op: decode deliberately runs projection IR, explicit Vulkan
  cache append, then attention/FFN IR with cache inputs. No IR contract was changed.
- Observed on local Mesa lavapipe 25.2.8 / LLVM 20.1.2: old kernel oracle, dense suite
  and all eleven SPIR-V modules pass. Build is Release CPU-only + Vulkan with `-Werror`,
  targeted `-j2`; ordinary no-ICD execution returns skip 77. CI directly runs both
  oracles and treats skip as failure on its mandatory lavapipe runner.
- `ops/rig_jobs/VJ-309.sh` includes dense RADV parity jobs. `VJ-310.ps1` captures private
  Windows caps/driver information, checks real 129-token KFD/Vulkan record identities,
  >=50% decode rate, >=600-second soak and Windows reset events; missing native engine
  or real records remains skip 77. Offline record validation is regression tested,
  including malformed/failed evidence, and never qualifies hardware.
  `MANUAL_RUN.sh` marks `hw:radeon-vii-windows` explicitly. No Windows/RADV execution,
  performance, model-backed inference or hardware-support claim is made by this slice.

Exact next step: wire model-backed dense decode/bench and a native Windows loader/build;
run the queued RADV parity jobs before optimizing persistent device-resident buffers,
integer-dot Q4 and tiled attention. Owner Windows qualification remains pending.

Prior planned optimization: C309-4 — `mv_q4_dot8` with `dot4add_i8packed` plus the IMAD fallback. The two
pipelines are selected by probing `VK_KHR_shader_integer_dot_product` (and the
`shaderIntegerDotProduct` feature bit) at device creation, the oracle is exact int32 equality on 4 k
random blocks, and the caps table (`Caps::int_dot`) gets its first real consumer. `test_vk_caps`
landing with that step should also assert that a device with `coopmat=false` never selects a
cooperative-matrix pipeline.

**Sources:** https://www.phoronix.com/news/RADV-VK_KHR_cooperative_matrix (coopmat on RDNA3 WMMA) ·
https://vulkan.gpuinfo.org/ · https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan (per-op SPIR-V
variants, pipeline cache, capability-driven variant selection) · `docs/specs/UI_AND_WINDOWS.md` Part B path 3

---

## 8. VJ-311 — Pipeline parallel over 10GbE

**Acceptance (CSV):** PP=2 adds < 0.2 ms/tok (loopback ok).

### 8.1 Current state

TP only. `core/sharder.*` splits tensors across ranks, `core/tp3_plan.*` plans the split, AllReduce is BAR0 P2P with
mailboxes in VRAM (`kfd_runtime.hpp` `kAr*` constants, `kMaxGpus = 4`). There is no socket data path; the only
networking in the tree is the HTTP server (`core/server.cpp`, `cli/http_mini.cpp`). `include/vegajet/transport.hpp`
(as specified in the contracts brief) describes allreduce/allgather over {none, BAR0 P2P, SDMA, USERPTR staging, XGMI}
— it has no *stage* concept, which is exactly what PP adds.

### 8.2 Target design

**Why PP at all:** PP buys capacity, not single-stream speed. With `S` stages the per-token time is
`Σ t_stage + (S−1)·hop`, i.e. roughly the same as one device holding the whole model, but each device holds `1/S` of
the layers at full width. Throughput scales with concurrent requests (micro-batches), which is how every PP system
(exo, Petals, llama.cpp RPC) actually wins. The plan must say this in the docs, because "PP=2 doubles tok/s" is false.

**Frame format** (extends `transport.hpp`):

```
struct MetaFrame {           // 64 B header, then payload
  uint32_t magic, version;   // 'VJPP', 1
  uint32_t kind;             // HIDDEN, LOGITS, KV_PAGE, CONTROL, HEARTBEAT
  uint32_t stage, epoch, seq;
  uint64_t bytes, token_index;
  uint32_t crc32c, flags;
};
```

One frame per stage boundary per token for decode (hidden state only, `n_embd·2 B` = 8 KiB for a 4096-wide model,
`n_embd` bytes if int8-quantized on the wire). Control frames carry the stage map and the KV page table for
disaggregated prefill (post-1.0).

**Transport.** TCP with `TCP_NODELAY`, one connection per stage pair, 1 MiB send/recv rings, `sendmsg` batching for
prefill (many tokens), single `send`+`recv` per decode step. CRC32C on every frame; sequence numbers with a resync
path (drop to the last acked token and replay from the KV snapshot). Optional `io_uring` later; not in v1.

**Scheduling.** The stage executor is a host-side state machine (`pp::StageExecutor`) with a slot per in-flight
request: `RECV_HIDDEN → COMPUTE → SEND_HIDDEN`. For decode with `B ≥ 2` requests, two slots fill the pipeline so the
hop of request A overlaps the compute of request B — this is what turns a latency cost into a throughput win. For
`B = 1` the hop is exposed, which is exactly what the acceptance criterion measures.

**Stage map.** Contiguous layer blocks, `S ∈ {2,3}`; split points chosen by measured per-layer weight bytes × per-rank
bandwidth (reuse `core/sharder.cpp`'s BW-proportional snapping, applied to layer boundaries instead of rows). The stage
map is part of the `.vjpack` manifest (`Plan::pp_stages`), so a pack built for PP=2 names it.

**Cross-reference:** XGMI (VJ-300/301) implements the *same* `Transport` interface with a BAR0/SDMA peer path; the frame
format above is shared so a 2-card box can run PP over XGMI and a 2-box rig can run PP over Ethernet with one code
path.

### 8.3 Files and functions

| Action | File | Symbol |
|---|---|---|
| change (**contract**) | `include/vegajet/transport.hpp` | `MetaFrame`, `Transport::send_frame/recv_frame`, `StageMap`, `Plan::pp_stages` |
| add | `core/pp_frame.hpp/.cpp` | codec: serialize/parse/validate, CRC32C, versioning |
| add | `core/pp_stage_executor.hpp/.cpp` | `pp::StageExecutor::{add_request,step,poll,stats}`, slot state machine |
| add | `core/pp_transport_tcp.cpp` | `pp::TcpTransport` (ring buffers, non-blocking, resync) |
| add | `core/pp_transport_mem.cpp` | in-process transport for tests (same API) |
| change | `core/sharder.*` | layer-boundary stage planning from measured bytes |
| change | `cli/serve.cpp`/`cli/main.cpp` | `--pp-stages S --pp-rank R --pp-addr host:port`, `--pp-loopback` for tests |
| add | `tests/test_pp_frame.cpp`, `test_pp_stage_executor.cpp`, `test_pp_transport_mem.cpp` | §8.5 |
| change | `ops/kernels` | none (hidden-state send/receive uses existing upload/download paths) |

### 8.4 PR-sized steps

| # | Step | Size | Depends |
|---|---|---|---|
| C311-1 | `MetaFrame` + CRC32C + versioning + fuzz/round-trip tests | ~260 | VJ-100 |
| C311-2 | `StageExecutor` state machine on the in-memory transport: determinism, backpressure, resync, timeout | ~420 | C311-1 |
| C311-3 | `TcpTransport` + loopback integration test (two processes on one box, no GPU) | ~380 | C311-2 |
| C311-4 | Stage map from measured bytes + `.vjpack` `pp_stages` + planner output | ~300 | C311-3 |
| C311-5 | Engine: serve a 2-stage model with real kernels, 1 card per rank; latency instrumentation `[pp] hop_us` | ~450 | C311-4 |
| C311-6 | Micro-batching (2 slots) + throughput measurement at `B ∈ {1,2,4}` | ~320 | C311-5 |

### 8.5 CPU vs rig

**CPU (all of 1–4 and most of 5's logic):**

```bash
cmake --build build-cpu -j"$(nproc)"
ctest --test-dir build-cpu -R 'test_pp_frame|test_pp_stage_executor|test_pp_transport_mem|test_sharder' --output-on-failure
# two-process loopback, no GPU, no model: synthetic hidden states
./build-cpu/vegajet pp-selftest --stages 2 --transport tcp --loopback --steps 10000
```

Pass: frame round-trip 100 % over 1 M random payloads (including truncated/corrupt frames → clean error, no crash);
executor produces byte-identical outputs to a single-process reference for 10 k steps with random `B`; under an injected
100 µs per-hop delay the executor still emits the same tokens (only slower); CRC failure triggers exactly one resync
and no duplicate token; `pp-selftest` reports `hop_us` p50 and p99 and zero lost frames.

**Rig:**

```bash
tools/rig_queue.sh --cards 0,1 --label pp2 -- ./build-gpu/vegajet serve "$VEGAJET_MODEL_PATH" \
  --pp-stages 2 --pp-rank 0 --pp-addr 127.0.0.1:29500 --tp 1 &
tools/rig_queue.sh --cards 0,1 --label pp2 -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" \
  --pp-stages 2 --pp-rank 1 --pp-addr 127.0.0.1:29500 --json-out results/pp2.json
```

Pass: single-stream `tok/s(PP=2)` within 0.2 ms/tok of the same model on one card (i.e.
`1/tok_s(PP2) − 1/tok_s(PP1) ≤ 0.2 ms`); `[pp] hop_us` p50 ≤ 120 µs on loopback and ≤ 250 µs across a 10GbE switch;
at `B=4` throughput ≥ 1.8 × single card; 129/129 tokens identical to single-card; zero CRC errors in 10 k steps.

### 8.5.1 Done in branch `p/vj311` (CPU; rig work listed, not run)

Landed the wire and the scheduler, plus a conformance suite that runs the *same* checks against both links:

- `core/transport/tcp_transport.{hpp,cpp}` — 64 B frame codec with CRC-32C and truncation-tolerant parsing;
  `pp::TcpTransport` (non-blocking socket, 64 B header stream reassembly, ring backpressure, heartbeat/Ack/Nack
  control frames, hello exchange of the registration table, `corrupt_next_frame_for_test`); `pp::LinkMeter`
  token-bucket 10GbE emulation; and `pp::make_loopback_pair` — an in-memory link that runs the same codec, ring,
  CRC and schedule without sockets. Both implement `transport::Transport` (Copy + refusals) and the `pp::Link`
  send/poll faces.
- `core/pp/pipeline.{hpp,cpp}` — `plan_stages` (largest-remainder contiguous layer blocks, same apportionment as
  `core/sharder`), `stage_imbalance`, and `Pipeline`: one thread per stage, prefill micro-batches through a
  ring_depth-bounded window, end-of-stream wound down through every stage, per-stage compute timing and hop stats.
  `Pipeline` is the §8.2 `StageExecutor` shape (host-side state machine, slot per in-flight micro-batch) without the
  `.vjpack`/CLI wiring; it is not yet driven by real kernels.
- `tests/test_pp_transport.cpp` — codec/CRC/wire-model checks; roundtrip, ticket contract, backpressure, CRC
  failure, emulated 10GbE hop, 40 ms latency and the Copy face run unchanged on loopback and TCP; plus a
  two-process TCP check (child listens/connects, parent sends 4 frames, byte count and checksum over a pipe).
- `tests/test_pp_pipeline.cpp` — stage split/imbalance/refusals; 2- and 3-stage pipelines over loopback and TCP
  (results match an in-process reference, frames/wall/hop stats, restart-after-stop); a throwing stage surfaces
  `ExecutionFailed` to `run()`.
- `cmake/lanes/vj311.cmake` — `vj_pp` static lib plus `test_pp_transport` and `test_pp_pipeline`, CPU only.

Exact next step: C311-4/C311-5 — feed `plan_stages` from measured per-layer bytes (`.vjpack` `pp_stages`), drive
`Pipeline` stage callbacks with real kernel calls, then run the rig job in §8.5 to measure `hop_us` p50/p99 and
the ≤ 0.2 ms/tok added-latency acceptance. Real 10GbE across two boxes is still untested; loopback only.

### 8.5.2 Done in branch `p/vj311c` (C311-5, C311-6; CPU only)

The frozen engine (`models/ornith/ornith_gpu.cpp`) is not edited. A *stage* is the schema-2 IR graph itself:
the whole model graph is cut at a layer boundary, each stage runs its graph on the CPU interpreter
(`ir/cpu.cpp`) in its own thread, and the stages are connected by `pp::Link` (in-memory loopback and
127.0.0.1 TCP) shipping the boundary hidden states as `Hidden` frames.

- `core/pp/stage_graph.{hpp,cpp}` — `split_ir_graph`: contiguous layer blocks, renumbered Value/State/Weight
  and Node IDs, per-stage weight/state sets, boundary values in wire order. Refuses an empty stage, a
  layer-count mismatch, a value that would skip a stage (needs a two-hop message), a layer-less node between
  layers, and a state shared across a cut. Each stage graph is `validate_graph`-checked before it is returned.
- `core/pp/ir_stage.{hpp,cpp}` — `IrStagePipeline`: binds the whole-graph weights to per-stage IDs, runs
  `interpret()` per stage and forwards the payload byte for byte. Frame layout is
  `[boundary values][every graph input, in inputs order]`, so a stage forwards the per-request
  tokens/positions/state effects later stages still need for RoPE without a second channel; the last stage publishes
  `outputs` only. Tensors are raw F32/U32 bytes, which is why a two-stage run is bit-exact against a
  single-graph run. `reference()` is that single-graph run; `hop_line()` prints `[pp] hop_us`.
- `core/pp/pipeline.{hpp,cpp}` — `StageBytes` callback and `run_bytes()` (opaque payloads, same scheduling as
  the F32 path), plus `hop_us` instrumentation inside the pipeline: `forward()` stamps the submit instant and
  the receiving stage closes the interval when the frame becomes visible to it, so `hop_us_p50/p99/max` are
  1 µs-bucketed samples (8.192 ms range plus an overflow tail) that do not depend on when the peer's
  acknowledgement lands. Measured at the receiver, so every `pp::Link` backend reports hops the same way.
- `core/pp/synth_model.hpp` — deterministic Dense (`llama`) and MoE (`qwen3_moe`, top-2 of 4) `ModelDesc`
  fixtures with F32 tensors, lowered by the real `lower_model`, so the tests need no model file.
- `cli/pp_stage.cpp` + target `vj_pp_stage` — `--fixture dense|moe --layers N --stages N --sequence N
  --requests N --transport loopback|tcp --slots N|--sweep`; prints the bit-exact verdict per slot count, the
  `[pp] hop_us p50/p99/max` line, per-stage compute time and throughput (`--sweep` = B ∈ 1,2,4).
- `tests/test_pp_stage.cpp` — split refusals and shape (including a boundary value consumed twice in the next
  stage, which must cross once); 2-stage and 3-stage bit-exact logits against the single-graph CPU reference
  for dense and MoE over loopback and TCP; micro-batching keeps request order at 2 slots and the bytes are
  identical to a 1-slot run; `hop_us` recorded (p50 > 0, p99 ≥ p50, max ≥ p99, `frames == (S-1)(B+1)`).
- `ops/rig_jobs/MANUAL_RUN.sh` — the VJ-311 two-rig step stays a `skip`: the remaining acceptance (real
  kernels, two boxes, 10GbE) needs the frozen engine or a GPU stage driver, and no one-box step is added
  because `ir/gpu/exec.*` is a single-rank executor with no per-stage arena/hsaco path.

Exact next step: C311-4 measured per-layer bytes → stage map, then either (a) the two-box rig run in §8.5 or
(b) a one-box two-card step once a GPU stage driver exists (`bind()` each stage graph, one `gpu::Executor` per
card, one `IrStagePipeline` link pair between them). C311-5's `hop_us` instrumentation and C311-6's 2-slot
micro-batching are CPU-proven; the ≤ 0.2 ms/tok added-latency acceptance is still unmeasured.

### 8.6 Iteration loop

Frame + executor on the in-memory transport (CPU, no sockets at all) → loopback TCP with synthetic tensors (CPU) →
real model, two ranks on one box → two boxes. Sockets are never debugged for the first time on the rig.

### 8.7 Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Users expect PP to double single-stream speed | Documented explicitly; the acceptance measures the added latency, not a speedup |
| Tail latency / jitter on a shared 10GbE switch | Micro-batching (2 slots) hides the hop; frame retransmit-free design (TCP) + CRC detect only |
| Version skew between ranks (different `.vjpack`) | Manifest hash in the handshake; refuse to start on mismatch |
| Interaction with XGMI path (VJ-300) | Single `Transport` interface; XGMI is another implementation, the frame codec is shared and tested once |
| Long-context KV growth per stage | KV stays local to the stage that owns the layers; only hidden states cross the wire (the exo/Petals lesson: activations are KB, latency dominates) |

**Sources:** https://blog.exolabs.net/day-1/ (pipeline shards; "activations < 4 KB, bottleneck is latency, not
bandwidth") · https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc (simple socket graph protocol) ·
https://arxiv.org/abs/2209.01188 (Petals: sequential stage blocks over the internet) ·
https://github.com/exo-explore/exo

---

## 9. VJ-313 — Phase C gate → `v0.3.0`

**Acceptance (CSV):** code-complete items pass gates; hw items qualified or flagged.

The gate is a checklist artifact, not a tag: `AGENTS.md` forbids agents from creating tags. Output:
`release/docs/PHASE_C_GATE.md` + a JSON scorecard under `results/`, then the owner tags.

| Item | "Code-complete" evidence | "Qualified" evidence | If unqualified |
|---|---|---|---|
| VJ-302 | C302-1..5 merged; `--spec=auto` default; prose A/B JSON | 3-workload table, 129/129 | Ship default `--spec=auto` with prose guard **only** if (a) passes; else default `legacy` and flag |
| VJ-303 | sidecar + SlimSpec kernel + schedule merged; default lossless | acceptance/tok-s table; AcceptMoE documented as lossy | SlimSpec stays opt-in (`--draft-mode full` default) |
| VJ-304 | formats in planner/registry/pack; MoE twins; 0 spill in CI | KLD + `vj-eval` per plan; tok/s | Q3 ships only for routed experts; Q2 stays capacity-mode opt-in |
| VJ-305 | plan builder + kernel merged, default off | +10 % on MoE or it stays off | Documented experiment, no claim |
| VJ-306 | promoter + stage merged, default off | +10 % skew / −1 % uniform | Default off, flag stays |
| VJ-308 | image builds, qemu boot green | 3-board boot matrix | `code-complete` only; no "supported" claim |
| VJ-309 | Vulkan CI green on RADV + lavapipe | RADV on the rig | Beta flag; `--backend kfd` default |
| VJ-310 | (depends on hardware) | Windows record ≥ 50 % | Flag `hw:radeon-vii-windows` |
| VJ-311 | frame/executor/TCP merged | PP=2 ≤ 0.2 ms/tok added | Flag; PP stays experimental |

Gate commands (run in this order, all must be recorded):

```bash
tools/vj_commit_gate.sh                       # build-gpu + build-cpu + full ctest + privacy + doctor + ECC
./build-cpu/vegajet doctor --report results/doctor.json
tools/privacy_audit.sh
python3 tools/ci_regression.py --build build-gpu --json results/regression.json
tools/rig_queue.sh --rig --priority 0 --label phase-c-gate -- ./scripts/fast_bench.sh --tp 3
```

Pass: every item above is either green or explicitly flagged with a follow-up issue id; `privacy_audit` 0 hits;
`0 UE / 0 DE`; no perf regression > 1 % on the reference set versus `v0.2.0`; CHANGELOG + `release/docs/CLI_REFERENCE.md`
updated for every new default and every new env var (the CLI reference is the contract for opt-in levers).

---

## 10. Integration order (fastest path, with dependencies)

```
Day 3  ─ C302-1..3 (CPU)        ── merge immediately, no rig
Day 5  ─ C308-1..2 (CPU/CI)     ── parallel, no rig
Day 6  ─ C309-1..3 (CPU/lavapipe)
Day 8  ─ C304-1..2 (CPU)        ── needs VJ-201 (AutoPack)
Day 9  ─ C302-4 (rig, 1 card)
Day 11 ─ C303-1,5,7 (CPU)  ·  C306-1..2 (CPU)  ·  C311-1..3 (CPU)  ·  C305-1 (CPU)
Day 12 ─ C311-4, C304-3 (kernel)  ·  C309-4
Day 13 ─ C302-5 (needs VJ-205)  ·  C306-3  ·  C308-3,4
Day 14 ─ C304-4,5  ·  C305-2,3
Day 15 ─ C306-4,5  ·  C303-2,3,4
Day 16 ─ C305-4,5,6  ·  C309-5,6  ·  C311-5,6
Day 17 ─ C309-7  ·  C302-6, C304-6, C303-6  ·  C308-5,6
Day 18 ─ VJ-313 gate (night)
```

Rules that make this order work:
1. **CPU halves first.** Six of the eleven items have a mergeable, rig-free half. Landing those early means rig PRs are
   only about hardware, and the merge train never stalls on a queue.
2. **One kernel PR at a time per module.** C304-3, C305-2..4 and C309-4..7 all touch `.hip`/`.comp` and the gate
   manifest; serialize them in the order above (sub-4 twins are smallest and unlock the planner work).
3. **VJ-205 is the real dependency.** C302-5, C303-4, C305 and C309-7 all need the IR executor to call a generic
   draft/moe/device seam. Everything that can be written against the *current* Ornith loop should be, so the IR landing
   is a wiring change, not a rewrite.
4. **Two rig-adjacent items never run in the same window:** VJ-305 (whole-rig, barrier deadlock risk) and VJ-311
   (multi-card, two ranks) both want `--rig`; VJ-311 is loopback-friendly and should take the 1-card windows.

## 11. Test matrix summary

| Item | CPU-testable | Rig-only | Blocking gate |
|---|---|---|---|
| VJ-302 | pool, governor, replay, determinism | 3-workload A/B | prose ≥ 0.99×, 129/129 |
| VJ-303 | head reference, schedule, sidecar, AcceptMoE truth table | head kernel, A/B | tokens identical |
| VJ-304 | formats, conversion, planner bans, pack round-trip, quality tool | MoE twins, tok/s, KLD | 0 B spill, KLD budget |
| VJ-305 | plan/accounting, layer oracles on fixture | end-to-end, barrier | 0 B spill, +10 % |
| VJ-306 | promoter, stage, invariants, replay | skew/uniform A/B | +10 % skew, −1 % uniform |
| VJ-308 | mkosi build + qemu boot + firstboot test | 3 boards | boots, serves |
| VJ-309 | lavapipe + spirv-val + int-dot exactness | RADV e2e | CI green, ≥ 0.5× KFD |
| VJ-310 | caps probe logic | Windows record | ≥ 0.5× KFD |
| VJ-311 | frame, executor, mem transport, loopback TCP | 2-rank e2e | ≤ 0.2 ms/tok added |

## 12. Consolidated risk register

| Risk | Items | Fallback |
|---|---|---|
| A 2026 paper's claimed win does not reproduce on gfx906 (Audit §3 flags MonoMoE/AcceptMoE/SlimSpec/D-Loop as unverified) | 302, 303, 305 | Every item ships default-off or default-lossless until *measured*; the plans above state the numeric bar, not the paper's |
| gfx906 VALU is the bottleneck, not bytes (Q3 unpack, Vulkan int-dot) | 304, 309 | Promotion via measured bandwidth; Vulkan acceptance is 50 % of KFD, not parity |
| Rig time is the scarce resource (one owner of the device) | all rig steps | CPU halves first; 5-second module gates; nightly for whole-rig |
| Contract drift (VJ-100 headers not yet written) | 302/303/304/306/309/311 | Marked **contract:** steps are separate PRs and land before dependents |
| Pre-relicense headers on merge sources | 302, 304 | Explicit relicensing step + privacy audit before cherry-pick lands |
| Speculative stack interactions (suffix × DSpark × D-Loop × AcceptMoE × EVICT) | 302, 303 | One governor owns the decision; EVICT prices the union; each feature testable alone (`--spec`, `--draft-mode`, `--acceptmoe`) |
| The gate turns into a grab-bag | 313 | The table in §9 is the contract: green or flagged, nothing in between |

## 13. Sources

- SuffixDecoding — https://arxiv.org/abs/2411.04975 · https://arxiv.org/html/2411.04975v3 ·
  https://github.com/snowflakedb/ArcticInference
- SlimSpec — https://arxiv.org/abs/2605.10453
- DSpark — https://arxiv.org/abs/2607.05147 · https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/
- D-Loop — https://arxiv.org/abs/2610.07659
- MonoMoE — https://arxiv.org/abs/2609.04244
- AcceptMoE — https://arxiv.org/abs/2608.02989
- Vulkan cooperative matrix on RADV (RDNA3 WMMA) — https://www.phoronix.com/news/RADV-VK_KHR_cooperative_matrix
- Vulkan device/extension database — https://vulkan.gpuinfo.org/
- ggml-vulkan backend (per-op SPIR-V variants, pipeline cache, capability selection) —
  https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-vulkan
- llama.cpp RPC (socket graph transport) — https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc
- exo pipeline parallel benchmarks — https://blog.exolabs.net/day-1/ · https://github.com/exo-explore/exo
- Petals (sequential stage blocks over a network) — https://arxiv.org/abs/2209.01188
- mkosi — https://github.com/systemd/mkosi · live-build — https://manpages.debian.org/live-build ·
  Cubic — https://github.com/PJ-Singh-001/Cubic
- amdgpu (in-tree driver, firmware) — https://docs.kernel.org/gpu/amdgpu/
