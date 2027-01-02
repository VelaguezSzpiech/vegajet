# Offline RDSM / SwiftLoRA Interface & Cache-Invalidation Audit

Scope: strictly offline, read-only inspection of upstream adapter contract and VegaJet `m5n-fast` runtime paths. No code written, no builds or executions run, no GPU/network/other-lane access, no performance claims.

Inspected files:
- `B/agents/rdsm/inspection/upstream.txt` (read only, no execution)
- `P/tools/m5n/m5n_spec_engine.inc`
- `P/tools/m5n/m5n_fast_bench.inc`
- `P/tools/m5n/vj_m5n_engine.cpp`
- `P/tools/m5n/m5n_wide_sched.hpp`
- Cross-referenced read-only headers/includes pulled directly by `vj_m5n_engine.cpp`: `P/tools/m5n/{m5n_retained.inc,m5n_cache_engine.inc,m5n_fast_burst.inc,m5n_fast_checkpoint.inc,m5n_resident.hpp,m5n_prompt_cache.hpp,m5n_serve.hpp,m5n_lane_sched.hpp,m5n_fast_policy.hpp}`, `P/core/{m5n_model.hpp,m5n_spec.hpp}`, `P/ops/kernels/m5n/{vj_m5n_lanes_abi.hpp,vj_m5n_gemv_m_abi.hpp}`.

---

## 1. Upstream Adapter Contract vs `m5n-fast` Trunk Topology

- **Target layers (`upstream.txt:37,41-57,150-185,380-438`):** `SWIFT_LORA_DEFAULT_LAYERS = (32..39)`, `hidden_size = 3072`, `shared_intermediate_size = 4096`, `rank = 32` (`lora_alpha = 32.0`), `readout_rank = 64` (`readout_alpha = 64.0`), `default_scale = 1.0`, `think_only = True`, `max_decode_seq_len = 6`.
  - Cross-check with `core/m5n_model.hpp:33-34,37-39`:
    - `kMixers[32..39] = "AGGGGAGG"` (`L32`, `L36` sparse attention `'A'`; `L33,34,35,37,38,39` GDP `'G'`).
    - `kFfns[32..39] = "EEE.EEDD"` (`L32,33,34,36,37` MoE `'E'`; `L35` no FFN `'.'`; `L38,39` dense `'D'`).
    - `upstream.txt:416-435` wraps `shared_experts.w2` + `shared_experts` on MoE layers (`L32,33,34,36,37`), skips `L35` (`ffn == '.'`), and wraps `layer.mlp` (input-side `shared_in` only) on dense layers (`L38,39`).
    - Block 40 (`kMtpBlock`, MTP draft block) is **not** in `SWIFT_LORA_DEFAULT_LAYERS` and is not wrapped directly.
- **Exact-zero contract (`upstream.txt:135-145,320-322,352-353,375-376`):** When effective scale is `0.0`, no LoRA contribution is added (exact identity).
- **TP=3 sharding hazards (not modeled in single-device MLX `upstream.txt`):**
  1. **`shared_in` double-counting (`upstream.txt:159-166`, `vj_m5n_engine.cpp:3376,3403`, `m5n_model.hpp:16`):** `shared_in` takes replicated `D = 3072` input and outputs full `D = 3072`. On `m5n-fast`, `s.part` is **summed** across all 3 ranks in `X2` (`exchange_mix(index, &Rank::part, ...)` at `vj_m5n_engine.cpp:3403`). Adding full `shared_in` on every rank would multiply it by 3×. Safe fix: add `shared_in` on rank 0 only before `X2` (or identically on all ranks after `X2`), and likewise for dense `mlp` `shared_in` on `L38..L39`.
  2. **`shared_w2` sharding (`upstream.txt:167-172`, `m5n_model.hpp:38`):** `shared_intermediate_size = 4096` is column-split across TP=3 as `kExpertHiddenSplit = {1376, 1376, 1344}` (`b.hs`). Because `(sum_k x_k @ A_k) @ B == sum_k ((x_k @ A_k) @ B)`, slicing `lora_a` across `b.hs` and replicating `lora_b` lets each rank accumulate into `s.part` before `X2` with no extra collective.
  3. **Quantized vs FP32 `h_crelu2` input (`vj_m5n_engine.cpp:2356,3369-3376`, `vj_m5n_gemv_m_abi.hpp:18-19,57-66`):** On `fast_m` MoE layers (`L32,33,34,36,37`), `b.up` runs with `kSegCrelu2 | kSegQ8Out` writing Q8 `s.fxq/s.fxd`, consumed by `b.down_lat`. Upstream `shared_w2` consumes `h_crelu2` (BF16/FP32). **Unverified detail:** this inspection did not read the `.hip` kernels (`s.sp`, `s.direct`, `s.ep`, `s.collapse_ep`) to confirm whether `s.hid2[0..b.hs)` is still written alongside `s.fxq/s.fxd` in `fast_m`; implementation must verify that before hooking `shared_w2`.
  4. **Pre-`lm_head` `readout` vs `s.hb[cur]` / `s.prev` / `s.headq` (`upstream.txt:316-322`, `vj_m5n_engine.cpp:1651,2114,3487-3504,3527,4406`, `m5n_spec_engine.inc:178,190-192,216`):**
     - When `use_mtp` is enabled, `head_in(s)` returns `s.hb[cur]` (`vj_m5n_engine.cpp:2114`), which is also saved as `s.prev` (`m5n_spec_engine.inc:178`) and `lane_prev[l]` (`vj_m5n_engine.cpp:4406`, `m5n_spec_engine.inc:190-192,216`). Mutating `s.hb[cur]` in place would poison MTP `mtp_front` / `mtp_append` / `append_lanes` / `cache_prev` with readout-adapted hidden states.
     - On `fast_m`, `record_argmax` (`vj_m5n_engine.cpp:3493-3495,3527`) reads **Q8** `s.headq` (`q8_of(head_in(r[k])) + first * kQ8Row`), **not** FP32 `s.hb[cur]`. Updating FP32 only would be silently ignored on `fast_m`.
     - Safe rule: apply `readout` into a separate scratch FP32/Q8 buffer used exclusively by `record_argmax` (copying inactive rows verbatim from `s.headq` so disabled rows stay bit-exact), applied identically on all 3 ranks (since `s.out` is vocab-sharded with no all-reduce before argmax).

---

## 2. Per-Request Scale (`0.0` vs `0.85`) and `[THINK]` (`34`) / `[/THINK]` (`35`) Gating Check

Required semantics: per-request scale `0.0` (disabled) or `0.85` (enabled), active **only** on generated token runs from **consumed `[THINK]` (id `34`)** until **before `[/THINK]` (id `35`)**.

- **Why upstream gating cannot be reused as-is:**
  - `SwiftLoRAController` (`upstream.txt:256-315`) holds a single global `_in_thinking` boolean and single scalar `scale` — no per-request, per-lane, or per-row state.
  - `is_active` (`upstream.txt:304-311`) gates on `seq_len <= max_decode_seq_len` (default `6`, `upstream.txt:56`). In `m5n-fast`:
    - **False-negative:** multi-lane batches reach `M = kLaneMaxRows = 30` (`vj_m5n_lanes_abi.hpp:18`), and single-lane wide suffix verify reaches `FastPolicy::burst + 1 = 13` (`m5n_fast_policy.hpp:20`, `m5n_fast_burst.inc:30-35`). Any total `M > 6` or run `> 6` would spuriously disable the adapter during active `[THINK]` decode.
    - **False-positive:** prompt prefill chunks of `1..6` rows (e.g., final prompt tails, `vj_m5n_engine.cpp:4001-4003`, `m5n_spec.hpp:229-236`) have `M <= 6` and would spuriously enable the adapter if `_in_thinking` were true.
- **Exact transition rule per row `t` in a lane's causal run `toks[first .. first + n - 1]`:**
  - **Prefill (all prompt tokens, including any `34`/`35` in prompt):** force `row_scale[t] = 0.0`, `in_think[lane] = false`.
    - **Gap found:** `reading_prompt` is set **only** in `prefill_lane()` (`m5n_spec_engine.inc:203,212`), **not** in `prefill()` (`vj_m5n_engine.cpp:3903`). Direct `prefill()` callers (`vj_m5n_engine.cpp:4907,5462,5477,5485,5499,5508`) leave `reading_prompt == false`. Do not rely on `reading_prompt` alone to suppress the adapter during prefill; force `row_scale = 0.0` explicitly in `prefill()`.
  - **Ambiguity to flag explicitly (prompt ending in `34`):** Under the literal rule "only generated token runs from consumed `[THINK]` id 34 until before `[/THINK]` 35", prompt tokens never set `in_think`, so the first decode row consuming a prompt-supplied `34` stays `0.0` until a *generated* `34` is consumed. If a future chat template expects a prompt-trailing `34` to open thinking immediately, that must be specified explicitly before implementation.
  - **Decode (generated tokens only, `pos >= prompt_len`):** Scan a lane's run sequentially from its committed entering state `s = in_think[lane]`:
    - If `toks[t] == 34`: `s = true` (row consuming `34` runs at `req_scale`: `0.85` if enabled, `0.0` if disabled).
    - Else if `toks[t] == 35`: `s = false` (row consuming `35` already runs at `0.0`; the prior row that *predicted* `35` ran at `0.85` if it was inside `[THINK]`).
    - Else: `s` unchanged (idempotent on repeated `34` or stray `35`).
    - `row_scale[t] = s ? req_scale[lane] : 0.0f`.
  - **Intra-run crossings are mandatory:** One speculative run can enter (`[x, 34, y, z]` -> `[0.0, 0.85, 0.85, 0.85]`), exit (`[a, b, 35, c]` -> `[0.85, 0.85, 0.0, 0.0]`), or both (`[x, 34, y, 35, z]` -> `[0.0, 0.85, 0.85, 0.0, 0.0]`) within a single `step_rows` / `verify_spec` launch. A per-lane scalar is insufficient; scale **must** be per-row.
- **No request-level adapter field exists yet:**
  - `ServeRequest` (`m5n_serve.hpp:80`) only allows `{id, ids, max_new, cache, base}`; `parse_serve` (`m5n_serve.hpp:107-108`) rejects unknown keys.
  - `Req` (`vj_m5n_engine.cpp:4162`) has no adapter/scale field, and `lanes > 1` forbids per-request overrides (`vj_m5n_engine.cpp:4833-4837`).

---

## 3. Cache Invalidation Audit (Alternating Enabled `0.85` vs Disabled `0.0` on Same History)

| Cache / Key | Location | Included in Key | Adapter / Scale Safety |
|---|---|---|---|
| `ResidentPrefix` (per-lane in-RAM checkpoint) | `m5n_resident.hpp:23-33`, `vj_m5n_engine.cpp:4016-4027`, `m5n_retained.inc:36-101,225-240` | `std::vector<int> tokens` only | **Safe only if** prefill/checkpoints remain strictly `scale = 0.0` and decoded rows are never saved into `resident[lane]`, `common`, or `resting`. If any adapted prefix is ever cached, keys lack adapter fingerprint/mode/scale and will cross-contaminate alternating `0.0`/`0.85` requests. |
| `PromptCache` (32-tok page tree + `cache_prev`) | `m5n_prompt_cache.hpp:40-41,121-125`, `vj_m5n_engine.cpp:3972-3976` | `(parent, int[32])`, root `-1 - space` where `space = use_mtp` | Same: safe only while prefill is strictly `0.0` and `readout` never mutates `s.hb[cur]` / `s.prev` / `s.cache_prev`. **Hazard:** `be.ended` (`vj_m5n_engine.cpp:4458-4461,5414`) re-prefills `prompt + gen` at `0.0`, which produces `0.0` KV states rather than `0.85` thinking KV states (not bit-equivalent to continuing a live `0.85` turn). |
| `SessionDisk` (on-disk 10-slot LRU) | `m5n_resident.hpp:61-94,118-130,174-200`, `m5n_retained.inc:147-171` | `model`, `cmdline`, `M5N_*` env vars, `.co` hashes, `lanes`, `ctx_rows`, `topk`, `nblocks`, `replay`, `use_mtp`, `layout()` | **Hazard:** `session_build_key()` (`m5n_resident.hpp:71-73`) only hashes env vars starting with `M5N_`, not `RDSM_*` / `OMLX_*` / `VJ_*`. Any adapter loaded via non-`M5N_` env var will collide with non-adapted images if ever active during prefill. |
| `PrefixFile` / `fast_checkpoint.inc` | `m5n_fast_checkpoint.inc:14-18` | `fast-v1/<model>/K8V4/stacked8/2048/<ring>/<dwindow>/<begin>/<end>/<layout>` | No adapter identity/scale. Safe only while fixture/prefill runs strictly at `0.0`. |
| `LineSource::wire_prefix` | `m5n_serve.hpp:23-24`, `vj_m5n_engine.cpp:4177-4182` | `wire_id` -> raw token IDs | Safe (tokens only, no KV/hidden state). |
| `fast_bench` `greedy` transcript map | `m5n_fast_bench.inc:40,169-177,190-200` | `suite:stop:name:c:exact:(i8\|q8)[:tail:anchor]` | **Direct hazard:** omits adapter enabled/scale/fingerprint. Alternating `0.0` and `0.85` arms in `fast_bench` will compare `0.85` output against the `0.0` `raw_tokens` reference and report bogus splits/mismatches. |
| `M5N_RADIX` `stride2` `prior_indices`/`prior_rows` | `vj_m5n_engine.cpp:265,965-966,2622-2627,3905` | `prior_rows.m == M` and `row[t] == prior_rows.row[t] + 1` | **Double hazard:** (1) `L32` and `L36` are both in `SWIFT_LORA_DEFAULT_LAYERS` (pair 3: `L32` computes `s.sel`, `L36` reuses it; `cross`/`stacked` reuse within the same step so no cross-request leak, though `stride2` reuses across steps without checking scale changes on `34`/`35` crossings). (2) `b.prior_rows = lane_rows` (`vj_m5n_engine.cpp:2627`) executes at **record time**, not submit time, so `drop_recorded()` leaves stale `prior_rows` mismatched with `prior_indices`. |
| `M5N_PACKED` `s.mtp.kv` / `mtp_cache` | `m5n_cache_engine.inc:84-93`, `m5n_retained.inc:46,96,134,205,291` | Full ring `live_bytes` copied on save/restore, zero-padded `< ring` | Safe on request switch provided `record_state(lane, true)` only runs during prefill (`vj_m5n_engine.cpp:4016-4017`) at `scale = 0.0`, and `record_state(lane, false)` overwrites live dirty decode rows on restore. (`s.mtp.ikey` is not saved/restored under `M5N_PACKED`, which is unused because draft uses `s.recent` with `dwindow = 128` at `vj_m5n_engine.cpp:2684`.) |

---

## 4. Lane Reuse Audit

- **Assignment & start:** `LanePool::fill()` (`m5n_lane_sched.hpp:107-160`) resets `LanePool::Lane` and calls `be.prefill` / `be.prefill_slice` -> `e.prefill_lane()` (`m5n_spec_engine.inc:195-218`, `vj_m5n_engine.cpp:4298-4315`).
  - **Hazard:** Engine-side per-lane adapter state (`req_scale[lane]`, `in_think[lane]`) is **not** cleared by `LanePool::fill()`. If an enabled `0.85` request ends inside `[THINK]` (length limit or EOS), a subsequent disabled `0.0` (or new `0.85`) request reusing that lane would inherit stale `in_think = true` and/or `req_scale = 0.85` unless reset on every request start (`!offset || !*offset`, alongside `replay_live[lane] = false` at `vj_m5n_engine.cpp:3907`) and cleared on finish / lease refusal (`first == -2` at `vj_m5n_engine.cpp:4315`).
- **Interleaved prefill slices:** While `prompting == true`, `prefill_lane(lane, ids, 32, &offset)` runs across multiple rounds alongside decoding lanes (`m5n_lane_sched.hpp:143-160`, `vj_m5n_engine.cpp:3917`). All slices must stay strictly `scale = 0.0`.
- **Arena neighbor eviction:** Under `M5N_FAST_ARENA` (`vj_m5n_engine.cpp:4306-4312`), starting a request on `lane` can evict `resident[lane ^ 1]`. Active `req_scale[lane ^ 1]` / `in_think[lane ^ 1]` must belong to the active request on `lane ^ 1`, **not** to `resident[lane ^ 1]`.
- **`fast_bench` bypasses `LanePool`:** `restore()` (`m5n_fast_bench.inc:21-35`) and direct `prefill_lane` + `verify_spec` replay (`m5n_fast_bench.inc:210-250`) and `verify`/`tags`/`capture` (`m5n_fast_bench.inc:267-296`) bypass `LanePool`. Resetting state in `prefill()` (on `!offset || !*offset`) and `restore()` covers both `serve_lanes` and bench harnesses.
- **`carry` in `run_lanes_wide` (`m5n_wide_sched.hpp:185,278,440`):** Cleared on entry for every active candidate (`line 278`) and only written when `l.busy` (`line 434-440`); clean on lane reuse.
- **Note on non-correctness heuristic sharing:** `planner.odds` / `gate.odds` (`m5n_wide_sched.hpp:411`) pool acceptance statistics across `0.0` and `0.85` requests; this affects draft depth only, never output correctness.

---

## 5. Rejected K Steps & Speculative Rollback Audit

1. **`run_lanes_wide` (`m5n_wide_sched.hpp:372-448`):**
   - A round may split into 2 physical passes (`pass = 0, 1`, `line 372`); each lane is indivisible across passes (`line 108` / comment `81`). Build `row_scale[0..M-1]` per physical `be.step(rows, toks, ...)` call.
   - Tokens `cm.fed[cm.keep .. n-1]` are **rejected drafts** (never consumed in committed history). Even if they contain `34` or `35`, they must **not** update `in_think[lane]`.
   - Advance `in_think[lane]` **only** inside `be.commit(live)` (`vj_m5n_engine.cpp:4398-4409`) strictly over `cm.fed[0 .. cm.keep - 1]` — never inside `be.step()` or `record_rows()`.
   - Lanes that hit EOS or `max_new` are omitted from `live` (`m5n_wide_sched.hpp:434-442`); clearing on finish / next `prefill` prevents stale state.
2. **`verify_spec` burst rejection retry (`m5n_fast_burst.inc:30-56`, `m5n_fast_policy.hpp:20-21`):**
   - When `rows.size() > FastPolicy::fed (6)` on one lane (up to `13` rows) and `overwritten(rows.size(), keep)` (`rows.size() > keep + 5`), `verify_spec` runs `step_rows(rows, input, {})` (`line 41`), restores GDP state (`line 51`), resets `cur = old_cur` (`line 52`), and re-runs `step_rows(rows[0..keep), input[0..keep), {})` (`line 53`), asserting exact equality (`line 54: die("GDP rejection replay diverged")`).
   - **Hazards:**
     - If `in_think[lane]` mutated during the first `step_rows` (`line 41`), the retry (`line 53`) would enter with the wrong state (poisoned by rejected `34`/`35` in `input[keep..]`) and diverge/abort.
     - If adapter math depends on total batch width `M` (instead of strictly per-row independent computation), the retry (`M = keep`) can diverge from the first launch (`M = rows.size()`) and trigger `die("GDP rejection replay diverged")`.
3. **`run_lanes_spec` (`m5n_lane_sched.hpp:265-372`):** Same contract — advance `in_think[lane]` strictly in `be.commit(live)` over `keep[j].fed[0 .. keep[j].keep - 1]`.
4. **Single-lane `spec_decode` / `SpecBackend` (`m5n_spec.hpp:164-224`, `vj_m5n_engine.cpp:4058-4100`):** Advance `in_think` inside `SpecBackend::rollback(keep)` (`vj_m5n_engine.cpp:4096`) over `rows[0..keep-1]`, not in `SpecBackend::verify` (`line 4088`).
5. **`fast_bench` `SAME_WIDTH` replay (`m5n_fast_bench.inc:210-251`):** Calls `e.prefill_lane` and `e.verify_spec` directly without `be.commit`. If adapter-enabled runs are ever replayed there, committed `in_think[lane]` must be advanced explicitly over `row.pos < end[j][i]` after each `verify_spec`.
6. **Non-speculative `run_lanes` (`m5n_lane_sched.hpp:165-206`):** Never calls `be.commit()`. Every row in `rows` is committed immediately upon `be.step`.

---

## 6. Pipelined Pre-Recorded Packets (`ahead` / `recorded`) Audit

- **Single-lane raw decode (`vj_m5n_engine.cpp:3644-3665,3830-3847`):**
  - `step()` submits current packets (`line 3841`), then immediately calls `if (ahead && pos < ctx_rows) record_step(pos);` (`line 3846`) **before `join()`** (`line 3848`).
  - Only `EmbedKA::token` (`token_at[k]`) is patched (`line 3840`). There is **no** check for `rec_rows` or `rec_scale` before reusing the recorded packet (`line 3839`).
  - At record time (`line 3846`), the GPU has **not yet returned** the token that will be patched into `token_at[k]` on the next step — so whether the next token is `34` (`[THINK]`) or `35` (`[/THINK]`) is **unknown**.
- **Multi-lane raw decode (`vj_m5n_engine.cpp:3660-3695,3733-3760`):**
  - `step_rows()` reuses a recorded packet checking **only** `recorded && rec_rows == rows` (`line 3736`), **not** `toks` or per-row scales.
  - Only `EmbedKA::token` (`lane_token[k][t]`) is patched (`line 3743`).
  - Immediately after submit (`line 3747`), `if (ahead && !use_mtp && !next.empty()) record_rows(next);` (`line 3757`) executes **before `join()`** while the previous step is still running on GPU and before the next step's tokens (and `34`/`35` transitions!) are known.
  - `drop_recorded()` (`vj_m5n_engine.cpp:3660-3665`) discards packets and rolls back `seq = seq_done; used = used_done;`, **without** restoring any adapter state or `b.prior_rows` (see `stride2` finding above).
- **In-flight buffer race hazard:** Because `record_rows(next)` executes while the previous submission is actively running on GPU (before `join()`), a single shared device-side `row_scale` buffer overwritten before submit would race with the running step. Either pass/patch `row_scale` inline per recorded packet (distinct kernarg slot, like `lane_token`) or double-buffer per in-flight slot.
- **Note on `replay_live` precedent (`vj_m5n_engine.cpp:3753-3755`):** `replay_live` / `replay_origin` are updated only on submission (not during record-ahead) precisely because record-ahead packets may be discarded. Follow that same discipline for `in_think` state.

---

## 7. Additional Per-Row Scale Hazards

1. **Row-offset under `vm::lane_tile` (`vj_m5n_engine.cpp:1816,1821,2071`):** When `M > 8`, `launch()` splits a `FastSet` into sub-tiles starting at row offset `first`. Any per-row scale lookup must index by step-global row `first + local_t`, never `local_t`.
2. **TP=3 rank consistency:** All 3 ranks must receive the exact same `row_scale[0..M-1]` bits on every launch; any divergence corrupts `X2` all-reduced residuals (`vj_m5n_engine.cpp:3403`) and vocab logits (`record_argmax`).
3. **Decode path parity (`M=1` vs `M>1`):** `record_rows()` dispatches `record_step()` when `!canonical_row()` and `lane_step = true` when `canonical_row()` (`vj_m5n_engine.cpp:1637-1645,3691`). `run_block()` covers `fast_m`, `merged`, and legacy paths (`vj_m5n_engine.cpp:3369-3403`). Every active decode path must apply the identical per-row adapter math so `M = 1` matches `M > 1` (especially on `verify_spec` burst retry where `M = rows.size()` is compared against `M = keep`, `m5n_fast_burst.inc:53-54`).
4. **Diagnostic arms in `m5n_fast_bench.inc:267-296`:** `verify`/`tags`/`capture` call `e.step_rows` directly without `prefill_lane` or `be.commit`; keep `row_scale = 0.0` there unless explicitly testing a fixed-scale arm.

---

## 8. Minimal Safe Design (No Code)

1. **Per-lane state in `Engine` (committed state only):**
   - `req_scale[kLaneMaxLanes]` (`0.0f` or `0.85f`), initialized on request start (`prefill()` when `!offset || !*offset`, and `restore()`), cleared to `0.0f` on request finish / lease refusal (`first == -2`).
   - `in_think[kLaneMaxLanes]` (`bool`), initialized to `false` on request start and cleared on finish / lease refusal; never mutated by `record_rows()`, `record_step()`, `step_rows()`, `verify_spec()`, `SpecBackend::verify()`, or `draft_lanes()`.
   - Advance `in_think[lane]` strictly from committed consumed tokens:
     - `run_lanes_wide` / `run_lanes_spec`: inside `be.commit(live)` over `cm.fed[0..cm.keep-1]`.
     - `SpecBackend`: inside `rollback(keep)` over `rows[0..keep-1]`.
     - `run_lanes` (non-spec): after `step_rows` submission over the single token per lane.
     - `fast_bench` `SAME_WIDTH` replay: explicitly over `row.pos < end[j][i]` after `verify_spec`.
2. **Pure per-row scale array `row_scale[kLaneMaxRows]` computed per physical launch:**
   - During `prefill()` / `prefill_lane()`: always all zeros (`0.0f`), regardless of `reading_prompt` or `M <= 6`.
   - During decode (`step`, `step_rows`, `forward` for verify): for each lane's contiguous run `toks[first..first+n-1]`, copy entering `s = in_think[lane]`, scan `toks[first+i]` (`34 -> true`, `35 -> false`), write `row_scale[first+i] = s ? req_scale[lane] : 0.0f`.
   - Drop `seq_len <= max_decode_seq_len` gating completely (rely on explicit prefill vs decode separation + `in_think`).
   - Pass `row_scale` by value in kernarg (or per-packet patched slot, never a single shared mutable GPU buffer), indexing by global row `first + local_t` across `lane_tile` splits, identical on all 3 ranks, and short-circuit bit-exactly when `row_scale[t] == 0.0f`.
3. **Pipelined pre-recorded packets (`ahead`):**
   - **Minimal safe v1:** Disable `ahead` whenever any active lane has `req_scale[l] != 0.0f` (`if (ahead && !use_mtp && !any_rdsm_enabled && !next.empty())`). When all lanes are `0.0f`, existing pipelined behavior is untouched.
   - **Defensive guard (even if `ahead` is later re-enabled):** Track `rec_scales` alongside `rec_rows`; call `drop_recorded()` in both `step()` and `step_rows()` if `rec_scales != row_scales` (and patch `row_scale` inline per recorded packet only if LoRA packets are unconditionally dispatched and kernel-gated on `scale != 0.0f`).
4. **Module hooks matching TP=3:**
   - Hook `L32,33,34,36,37` (`shared_in` + sharded `shared_w2`), `L38,39` (dense `shared_in`), skip `L35` (`ffn == '.'`), skip `L40` (MTP).
   - Avoid 3× double-counting of `shared_in` (rank 0 only before `X2`, or all ranks after `X2`). Slice `shared_w2` `lora_a` along `b.hs = {1376, 1376, 1344}` and replicate `lora_b` before `X2`.
   - Verify whether `s.hid2[0..b.hs)` holds FP32 `h_crelu2` on `fast_m` before hooking `shared_w2` (avoid silently reading quantized `s.fxq/s.fxd`).
   - Apply `readout` into a separate scratch FP32/Q8 buffer strictly for `record_argmax` (copying inactive rows verbatim from `s.headq`), leaving `s.hb[cur]`, `s.prev`, `s.headq`, and `lane_prev` untouched.
5. **Cache & protocol keys:**
   - While adapter is guaranteed `0.0f` during all prefills and only non-prefill generated tokens are excluded from `ResidentPrefix`/`PromptCache`/`SessionDisk`/`PrefixFile`, existing prompt-cache reuse between alternating `0.0` and `0.85` requests is safe — **enforce this invariant explicitly** (never save/capture/anchor decoded states produced with non-zero scale into any prompt cache).
   - If non-zero prefill or cached decoded turns are ever added, include `(adapter_fingerprint, mode, scale)` in `ResidentPrefix`, `PromptCache` `space`, `SessionDisk` identity (`session_build_key` must not rely only on `M5N_*` env vars), and `PrefixFile` binding.
   - Add adapter `(fingerprint, scale)` to `fast_bench`'s `greedy` map key (`m5n_fast_bench.inc:169-177`).
   - Fix `b.prior_rows` commit timing if `stride2` (`M5N_RADIX`) is ever combined with adapter toggling (or disable `stride2` across scale transitions).
   - Add an optional per-request field (e.g. `rdsm_scale`: `0.0` or `0.85`, validated in `parse_serve` and carried in `ServeRequest` / `Req` with `lanes > 1` allowlist update) while keeping `0.0` default.
