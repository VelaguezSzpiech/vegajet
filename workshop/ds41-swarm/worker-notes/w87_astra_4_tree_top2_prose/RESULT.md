# W87 Lane 4: DS41 top-2 branching tree verify (`VJ_DS41_VERIFY_TREE=1`, default 0)

Everything here was done offline: CPU, compilers and Python only. Nothing touched `/dev/kfd` and nothing ran `gpuq`. The live repo was not modified; work was done in a `--shared` clone at `lane/` (HEAD `57fc767`).

## Bottom line

| Item | Status |
|---|---|
| Tree kernels: RoPE/ring, Split-KV CSA attention + reduce, compressor pool, FP4 publish, indexer score, winning-path commit | Built for gfx906; strict gate PASS (≤ 40 VGPR, ≤ 12 KiB LDS, ≤ 16 KiB `.text` per object, 0 spills). The one exception, the long-context select twin, is listed under the gate table. |
| Linear mode (`VJ_DS41_VERIFY_TREE=0`) untouched | 11 linear code objects rebuilt from the lane are **byte-identical** to golden (`logs/linear_identity.log`). |
| CPU parity, tree vs serial M=1 | **PASS, bit-exact.** 111 tree steps, 254 emitted tokens; every accepted/bonus row's f32 logits match; the full live state matches after every commit. All 6 outcomes are covered, plus a negative control. |
| Engram tree contexts | `HashPlanner::plan_tree` matches serial `plan` bit-for-bit on both branches; seeding the winner continues exactly like serial. |
| `lane.patch` | `git -C repo apply --check` OK against `57fc767`. |
| **Not done (needs the rig / a follow-up lane)** | Wiring into `VmEngine::step_batch` and `ds41_verify_attn_pair`. The DSpark top-2 / branch-B Markov step on the GPU. Any measured tok/s. Everything below the parity line is **projected**, not measured. |

## 1. Why the brief's plan had to grow: the compressor

The brief anticipated RoPE positions plus a causal mask. DS41 verify also carries three kinds of state indexed by position:

- **CSA ratio-4 pool state ring.** `vj_ds41_pool`: `pool[pos % r]`, softmax-gated pooling when a group completes.
- **Published compressed rows and indexer keys.** `cmp[pos / r]`, read by attention and `idx_score` as soon as they are visible (`cv = (pos+1)/r`).
- **Engram's host n-gram cache.** `HashPlanner::cache_[pos]`.

Two siblings at the same depth would overwrite each other's slot in all three. Within two draft depths a CSA group completes on 50% of steps, so this cannot be avoided by gating. The compressor therefore gets tree twins as well.

## 2. Architecture: "root in place, branches in scratch"

**Topology ABI.** It is one `uint64_t anc`. Byte `m` is the ancestor-or-self mask of physical row `m` (row 0 = `0x01`). Parents always have smaller indices, so everything else is derived from it:
- `depth(m) = popcount(mask) - 1`. This is the `slot_pos_delta`: logical RoPE/causal position = `pos0 + depth`.
- `at_depth(m, e)` = the e-th lowest set bit = the ancestor at depth e.

This is the brief's `parent_mask` + `slot_pos_delta` in 8 bytes of kernarg (`ops/kernels/vj_ds41_verify_tree.hpp`).

**Top-2 tree, M=6 (recommended), breadth-first:**

| row | token | parent | depth | pos | mask |
|---|---|---|---|---|---|
| 0 | anchor `t0` | – | 0 | P | `0x01` |
| 1 | `a1` = DSpark top-1 | 0 | 1 | P+1 | `0x03` |
| 2 | `b1` = DSpark runner-up | 0 | 1 | P+1 | `0x05` |
| 3 | `a2` | 1 | 2 | P+2 | `0x0b` |
| 4 | `b2` = Markov step from `b1` | 2 | 2 | P+2 | `0x15` |
| 5 | `a3` | 3 | 3 | P+3 | `0x2b` |

`anc = 0x2b150b050301`. M=5 drops row 5.

**Memory contract.**
- Row 0, the anchor, is always committed. It writes the live window ring, pool ring and compressed rows exactly as linear verify does.
- Rows with depth ≥ 1 write their window KV (528 B), pool state (`8·dim` B) and any published compressed/key row to **per-layer scratch indexed by physical row**. They never touch live state.
- As a result there is **no undo snapshot and no rollback**: a losing branch simply disappears.
- Readers resolve logical position `q`:
  - `q ≤ pos0`: the live cache. It is guaranteed intact, because the root's write lands on slot `pos0 & 127` = position `pos0-128`, which is outside every row's window.
  - `q > pos0`: the scratch row of the reader's ancestor at depth `q - pos0`.

**Kernels** (built from the same sources as `vj_ds41_csa.hip` parts 6/7; linear kernels are compiled out of the tree objects):
- `vj_ds41_verify_rope_ring_tree_m`: rotates Q, side and KV at `pos0+depth`. The KV row goes to the live ring for the root and to `tree_win[m]` for branches.
- `vj_ds41_verify_csa_splitkv_tree_m` / `_reduce_tree_m`: the unchanged Split-KV body with a `Tree` template hook.
  - Window row at index t: `e = (t+1+d) & 127`. If `1 ≤ e ≤ d`, read `tree_win[at_depth(e)]`; otherwise read live slot `(pos0+e) & 127`.
  - Compressed row `k ≥ (pos0+1)/r`: read `tree_cmp[at_depth((k+1)r-1-pos0)]`.
  - The reduce body is shared textually (`vj_ds41_verify_csa_reduce_body.hiph`, a macro-parameterised include), so the linear reduce stays byte-identical. A template refactor changed scheduling, so it was rejected.
  - Short rows (`pos < 128`) run split 0 only, exactly as the linear kernel does.
- `vj_ds41_pool_tree_m`: rows run in physical order in one WG, like linear. A branch row that completes a group stages the r slots in slot order (live ring for `q ≤ pos0`, ancestors otherwise) into `gather[m]`, then calls the **unchanged** `vj_ds41_pool` body. A non-completing branch row stores its state straight into `tree[m]`.
- `vj_ds41_fp4_row_fast_tree_m`: publishes on completion only. Root → `cmp[pos/r]`, branch → `tree_cmp[m]`. Calls the unchanged body.
- `vj_ds41_idx_score_tree_m` / `vj_ds41_idx_select_fast_tree_m`: the indexer uses `n = (pos0+depth+1)/r`, and keys `k ≥ (pos0+1)/r` come from ancestors. Score is a verbatim copy of the body; select calls the unchanged body.
- `vj_ds41_verify_tree_commit`: one WG per `CommitEntry` (window ring / pool ring / compressed rows / keys, all layers, one launch). For e = 1..L it copies `tree[path[e]]` to its live slot, deepest last, so ring collisions resolve exactly as serial decoding would.

**Host** (`core/ds41_verify_tree.hpp`, engine-agnostic):
- `make_top2` / `make_chain` and `finalize`: validate parents and distinct siblings, derive depth and masks, and self-check the device `depth`/`at_depth` against the tree.
- `top2`: the drafter's merge order (larger value wins, ties go to the lower id).
- `accept`: from the root, follow the unique child whose token equals the parent's target argmax. Emitted = path tokens + bonus.
- `commit_cpu` / `commit_args`: CPU reference and kernargs for the commit kernel.
- `engram_context`: ancestor-chain n-gram window.
- `step_eligible`: falls back to linear verify for a step if an HCA ratio-128 group would complete at depth ≥ 1 (≤ 3/128 of steps), or if the position is ≥ 512 without the select twin loaded.
- `tree_verify_on()`: exact `"1"` only.

**Engram.** `HashPlanner::plan_tree(ids, M, pos0, anc, out)` (new method; `plan` is untouched):
- Each row's lookback walks its own ancestors, then committed history.
- Only the root is written to the positional cache.
- After acceptance the engine calls the existing `seed(accepted, L, pos0+1)`.

**Why it is lossless.** Every emitted token is the full-vocabulary target argmax after its exact prefix: the accepted ancestors, or the committed history. Each tree row sees exactly the KV, compressed rows, pool states and Engram ids that serial M=1 would see at that position, so its logits are bit-identical. The parity test below checks this directly.

## 3. Gate table (`$WORK/hsaco`, gfx906, therock-7.12 hipcc `-O3 -fuse-cuid=none`)

Gate binaries were rebuilt from the lane (`build_gate/`) so that `hsaco_gates.txt` classifies the new kernels. Logs are `logs/strict_gate_*.log`; the table comes from `gate_table.py`.

| object | kernel | VGPR | SGPR | LDS B | scratch B | .text B (kernel) | .text B (object) | strict gate | lane budget |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| vj_ds41_verify_tree_idx_m | `vj_ds41_pool_tree_m` | 23 | 86 | 16 | 0 | 3596 | 9356 | PASS | PASS |
| vj_ds41_verify_tree_idx_m | `vj_ds41_fp4_row_fast_tree_m` | 13 | 29 | 0 | 0 | 3212 | 9356 | PASS | PASS |
| vj_ds41_verify_tree_idx_m | `vj_ds41_idx_score_tree_m` | 22 | 33 | 128 | 0 | 1532 | 9356 | PASS | PASS |
| vj_ds41_verify_tree_idx_m | `vj_ds41_verify_tree_commit` | 8 | 30 | 0 | 0 | 652 | 9356 | PASS | PASS |
| vj_ds41_verify_tree_m | `vj_ds41_verify_rope_ring_tree_m` | 28 | 35 | 0 | 0 | 6568 | 14832 | PASS | PASS |
| vj_ds41_verify_tree_m | `vj_ds41_verify_csa_splitkv_tree_m` | 39 | 58 | 10288 | 0 | 4112 | 14832 | PASS | PASS |
| vj_ds41_verify_tree_m | `vj_ds41_verify_csa_splitkv_reduce_tree_m` | 20 | 68 | 20 | 0 | 3824 | 14832 | PASS | PASS |
| vj_ds41_verify_tree_select_m | `vj_ds41_idx_select_fast_tree_m` | 27 | 66 | 19488 | 0 | 10064 | 10064 | PASS | **Exception: 19 KiB LDS + LDS atomics** |

- **All objects:** no flat ops and no undecodable ISA. The kernarg ABI was checked against `kXxxKernargBytes` in `vj_ds41_verify_tree.hpp`.
- **The select exception:** it is the unchanged linear radix-select body, which has the same 19 488 B LDS as golden `vj_ds41_idx_select_fast_m`. It sits in its own object under the linear kernel's gate class, and it is only needed past position 512, where the W72 identity selection stops applying.
- **Attention choice:** the attention tree uses the Split-KV body, at 10 288 B LDS. The plain `csa_attn_m` body is 12 404 B, over the 12 KiB budget.

## 4. CPU parity proof

All runs are bit-exact (`logs/test_final.log`, `logs/test_ds41_verify_tree_cpu.log`).

**`tests/test_ds41_verify_tree_cpu.cpp`** decodes a 2-layer DS41-shaped model twice:
- Model: D=512, 2 heads, FP8 window ring 128×528 B, CSA ratio-4 gated pool + FP4 compressed rows, W72 identity select, Engram 3-gram embedding, greedy head.
- **Serial M=1** uses the production linear kernels and the scalar reference. On 112 layer-rows it also cross-checks the linear `vj_ds41_verify_csa_splitkv_m` + reduce kernels (grid.z=1) against the scalar reference.
- **Tree** uses the tree kernels compiled under the repo's CPU launch emulation (real 256-thread workgroups, emulated wave64 shuffles). Pool and FP4 use the same `vjds41tree::pool_src` addressing as the kernels, plus `accept` and `commit_cpu`.
- **Forced outcomes:** each step forces one outcome by drafting from the serial greedy sequence, cycling over both shapes. Coverage:
  - positions 0–29 for prompts 1–4, so every `pos0 mod 4` is hit and CSA groups complete at every depth, including inside branch B;
  - positions 117–155, so the 128-slot window wraps and wph=2 splits are used.

```
negative control: corrupted ancestor mask of b2 changes its logits; correct mask matches serial
linear Split-KV kernel (M=1) == scalar reference on 112 layer-rows
tree-vs-serial parity: 111 steps, 254 emitted tokens, 254 logit rows bit-exact, 111 live-state checks
  root-only           24 steps
  branch-A depth 1    23 steps
  branch-A depth 2    21 steps
  branch-A depth 3     9 steps
  branch-B depth 1    17 steps
  branch-B depth 2    17 steps
PASS
```

What each step checks:
- Emitted tokens equal serial greedy.
- `memcmp` equality of the f32 logits on every accepted row and the bonus row.
- After commit, the whole live state (window ring bytes, pool ring floats, all compressed rows) equals the serial state at the same position.

**Negative control.** Swapping b2's parent from b1 to a1 in its mask leaves rows 0–3 identical and changes b2's logits. This shows the masking is load-bearing and the test is sensitive to it.

**Other tests:**
- `tests/test_ds41_verify_tree_host_cpu.cpp`: top-2 ordering, all 6 walks, chain degeneration, commit collision ordering and completion-only publishing, malformed topologies.
- `tests/test_engram_plan_tree_cpu.cpp`: 40 tree rows and continuations bit-exact vs serial `plan` using the checked-in hash tables.

All three tests are registered in `CMakeLists.txt`.

**Scope of the proof:**
- The GPU pool body is called unchanged. The CPU test drives the scalar twin `vj_ds41_cpu_pool` / `vj_ds41_cpu_fp4_row` through identical addressing, so the proof covers tree addressing and data flow; the in-kernel arithmetic identity holds by construction.
- The test uses the identity selection. The score/select twins are compiled and gated but have no CPU emulation.

## 5. Expected E and tok/s on prose (projection, not measured)

Model, consistent with the brief's numbers:
- Linear chain E = 1.1, i.e. 2.1 tok per 15 ms step = 140 tok/s.
- Depth-1 top-1 hit rate p1 = 0.50, which implies a deeper conditional acceptance of q = 0.574.
- Branch B is caught with probability c (target picks DSpark's #2), and b2 is then accepted with probability q_B.

M=6 tree: E = p1·(1+q+q²) + c·(1+q_B). Per-step overhead is about 30 µs: one commit launch plus one extra Markov step.

| c | q_B | E (M=6 tree) | tok/step | tok/s | vs linear 140 |
|---|---|---:|---:|---:|---:|
| 0.25 | 0.45 | 1.31 | 2.31 | 154 | +10% |
| 0.30 | 0.57 | 1.42 | 2.42 | 161 | +15% |
| 0.35 | 0.57 | 1.50 | 2.50 | 166 | +19% |

- **Trade-off:** branch A gives up depths 4–5 (−0.15 tok/step) in exchange for branch B (+0.39 to +0.55).
- **M=5 shape:** at the same 15 ms it only reaches +2% to +11%, so it is worth it only if M=5 verify is measurably cheaper.
- **Recommendation:** M=6 `Top2M6`, with a per-step fallback to the linear chain when the drafter has no valid runner-up or `step_eligible` fails.
- **Costs to measure on the rig:**
  - the tree path always uses Split-KV attention, while the default linear path may use the mshared/v2 variants;
  - the scratch footprint per layer is about M·(528 + 8·dim + 2·288) B plus 4·M·8·dim gather.

## 6. Remaining integration (rig lane)

1. **DSpark.** `vj_dspark_markov_step_v3`'s `head_merge` must carry (best, runner-up) at depth 1. Then one extra Markov step from `b1` on base row 1 gives `b2`. The host merge order is `ds41tree::top2`.
2. **`VmEngine::step_batch`** (`vm_engine.cpp:18320`):
   - if `tree_verify_on() && step_eligible`, build the tree;
   - pass `tree.anc` and the scratch VAs to `ds41_verify_attn_pair` (`ds41_dispatch_hot.cpp:1201`), choosing the `vjds41tree::k*Symbol` kernels with `RopeRingTreeArgs` / `CsaTreeArgs` and the pool/fp4/score `TreeIdxArgs`;
   - replace the accept rule at :18324 with `ds41tree::accept`;
   - launch `vj_ds41_verify_tree_commit` instead of `undo_rows`;
   - call `HashPlanner::plan_tree` / `seed`;
   - set `pos += 1 + L`.
3. **Prove it on the rig.** Run `VJ_DS41_VERIFY_TREE=1` greedy against raw M=1 for token-for-token parity on prose, then run the tok/s A/B test.

## Artifacts

- `lane.patch`: 18 files. New: tree header, tree kernels, reduce body, host header, 3 tests. Modified: CMake/manifest/gates entries, `HashPlanner::plan_tree`, and `#if` guards in the shared `.hiph` files.
- `hsaco/*.hsaco` and `hsaco/SHA256SUMS` (sha256, bytes, file).
- `logs/strict_gate_*.log`, `logs/linear_identity.log`, `logs/test_*.log`, `logs/apply_check.log`.
- Scripts: `build_one.sh`, `cmp_linear.sh`, `gate_table.py`.
