# Ornith q36 — MTP qualification, delivered state (session d40a54, 2026-11-15)

**This is a preliminary paired-comparison attempt, not a final qualification.** The paired comparison is
**INCOMPLETE**: one arm ran, the other did not. Nothing here is a 65 t/s claim, and the 36.1 t/s sampled-harness
figure from the closed tuning round is **not** OMP throughput.

## 1. COMPLETED (with evidence)

### Serving path fixed and proven

- Root cause: the `serve` package lives at `<engine tree>/engine/source/serve`, so `python -m serve.server` from
  the tree root fails with `ModuleNotFoundError`. Start it **from `engine/source`**.
- Proof (`smoke-serve.sh`, run `20261115T2040Z-d40a54-ornith-omp-mtp-qual`): `/v1/models` →
  `{"id":"ornith","n_ctx":262144,"status":{"value":"loaded"}}`; engine process `/proc/<pid>/exe` =
  `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4` → `BINARY OK`; one real request completed
  (21 prompt → 24 generated, correct answer); engine log line
  `prompt 21 tokens = 0 reused + 21 read in 170 ms (123.5 tok/s), 24 generated in 464 ms (51.8 tok/s)`; `SMOKE_PASS`.

### One real installed-OMP task session, depth 0 (mtp0), 8 completed requests

Client: the installed `createAgentSession` (tools `read`/`edit`/`bash`, no fallback, no MCP/LSP/extensions),
matched coding task, repo state reset from a pristine snapshot before the session, configured context 262144,
150 W caps read from sysfs before the arm (150/150), no intrusive diagnostic variables (asserted unset).

| # | prompt tokens | fresh | reused | prefill s | generated | decode s | t/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28,162 | 28,162 | 0 | 165.3 | 3,073 | 99.6 | 30.90 |
| 2 | 31,252 | 18 | 31,234 | 0.3 | 1,006 | 34.2 | 29.40 |
| 3 | 29,315 | 29,315 | 0 | 176.9 | 258 | 8.1 | 32.00 |
| 4 | 29,653 | 81 | 29,572 | 1.0 | 132 | 4.1 | 32.10 |
| 5 | 32,933 | 32,933 | 0 | 209.5 | 205 | 7.1 | 28.90 |
| 6 | 33,256 | 33,256 | 0 | 211.5 | 192 | 6.4 | 29.80 |
| 7 | 35,559 | 2,112 | 33,447 | 34.7 | 150 | 5.0 | 29.70 |
| 8 | 37,134 | 1,426 | 35,708 | 15.3 | 1,074 | 36.7 | 29.30 |

**Pooled decode throughput = 6,090 generated / 201.2 s inclusive decode = 30.26 t/s.** Prefill total 814.7 s
(fresh 127,303 tokens read, 129,961 reused). Draft counters: 0 of 0 (depth 0). **Actual depth confirmed by the
engine**: `MTP_SAMPLED inactive request=N reason=no_mtp_depth max_depth=0` on every request.

### Two findings that change how this must be read

1. **The effective request sampling was GREEDY.** Every request logged
   `temperature=0 top_k=20 top_p=0.949999988 min_p=0 repeat=1 freq=0 present=1.5 last_n=64 seed=0`. I did not
   force greedy; the OMP client sent `temperature=0`. Consequence: a depth-1 arm under this client would have
   been the *greedy* speculative path (`STRATA_Q36_MTP_SAMPLED` requires `needs_logits`), **not** the sampled
   path measured at 36.1 t/s. The sampled-vs-greedy distinction must be resolved before any MTP promotion.
2. **Thinking was not off.** The client requested `thinkingLevel: 'off'`, but reasoning tokens were produced and
   counted (`[strata] thinking: N of budget 3072/4096 …` in the serve log). This run is **thinking-enabled** and
   must not be described as non-thinking execution. The client→request→template mapping of `thinkingLevel` is an
   open issue (not investigated; do not assume it was dropped, unsupported or overridden).

### External source comparison (delivered separately)

`results/ornith-external-source-comparison-d40a54.md` — four repos cloned and pinned:
`mi50-vllm-lab` `eb3b1728` (Apache-2.0), `llamacpp-gfx906-furnace` `d2b95132` (MIT), `strata-gfx906` `4a11e311`,
`ornith-mtp-gfx906` `154e7e24` (**no LICENSE → no code may be copied**; it is also a 35B head and must not be
transplanted into the 122B model). Highest-value finding: `pth_dec` shares one K/V tile across R = QMAX·G query
rows, while our `q36_ordered::part` launches **one block per query row** — a source-based hypothesis, not a
measurement.

## 2. FAILED

- **The mtp0 task itself did not complete.** The repository file `tests/placement/test.cpp` is **byte-identical
  to the pristine snapshot** (2,297 B, sha256 `9423a5922a45…`) — no edit was made. The model issued four
  `read` calls against wrong paths under `$MNT/coding/projects/ornith-prefill-68222e/…` instead of
  `$MNT/coding/projects/ornith-mi50/…` (model error, not infrastructure), and one `bash` call.
  **By the user's own rule, a faster run that fails the coding task is not an accepted improvement** — and here
  there is no accepted task result at all, in either arm.
- **The session was cut, not finished.** I terminated it at the user's direction to hand the cards to session
  75cd8e (exit rc=143 after 8 completed requests), so it is not a full 3-turn task session.

## 3. NOT REPRODUCED

- **The prefill hang.** 10 instrumented attempts at the original 23.8K workload (3 configurations) all completed;
  the stall did not recur. It stays **UNRESOLVED** — see `.omp/diagnostics/q36-prefill-hang.md` for the decision
  table that makes the next occurrence diagnosable. Not a fix; not claimed as one.

## 4. NOT RUN

- **mtp1 arm**: not run. The user cancelled my GPU work and gave the cards to session 75cd8e before the second
  session started. There is therefore **no paired comparison and no measured MTP speedup in real OMP**.
- **Depth-1 profile** (draft / two-row verify / head / logit transfer / sync / commit): not run, per the user's
  instruction not to risk the completed work for it.
- **The K/V-sharing kernel change** (`ROWS=2` in `q36_ordered::part`): not implemented. It is a
  source-comparison finding only. It must not be attempted as a rushed port.
- **Wider correctness testing** (beyond one 128-token seed) for the MTP path: not run in this window. The earlier
  engine-level evidence stands on its own terms: depths 1/2/3 reproduced depth 0's 128 ids exactly at one seed.

## 5. Configurations and rollback

| | no-MTP fallback (preserved) | MTP candidate (NOT qualified) |
|---|---|---|
| binary | `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4` sha256 `13bd62a4…c07bc` | same |
| `--mtp` | **0** | 1 |
| env | `GQA_ORDERED=1` (g16/t16), `MOE_OUT_4K=1`, `MTP_SAMPLED=1`, `DENSE_MMQ=1`, `HSA_ENABLE_SDMA=0`; MMVQ_ROWS default | same |
| args | `--gpu 0,1 --layer-split 25 --max-context 262144 --chunk 1024 --vram-reserve 0.75,0.75` | same |
| config file | `configs/serve-mtp0.json` | `configs/serve-mtp1.json` |

Rollback: serve `serve-mtp0.json`; no rebuild needed. Previous binaries are preserved read-only and executable
(mode **555** — `chmod 444` makes them non-executable) in `run/immutable-binaries/`.

## 6. Engine-level numbers from the closed tuning round (NOT OMP)

| arm | decode | parity |
|---|---:|---|
| greedy, `MOE_OUT_4K=1`, 23.8K | 32.8 t/s | 128/128 |
| sampled request, depth 0 | 32.2 t/s | — |
| sampled request, depth 1 | 36.1 t/s (80.0 % acceptance) | 128/128 identical |
| sampled request, depth 2 / 3 | 32.8 / 30.8 t/s | 128/128 identical |

These are single-request engine measurements with a fixed seed. They are **not** what an OMP user gets, and the
real-OMP arm above shows 30.26 t/s pooled at greedy sampling on a task that did not complete.

## 7. Remaining limitations

- No paired real-OMP comparison exists; the depth-1 question is open on real OMP.
- The OMP client's effective sampling is greedy here, so the sampled MTP path was never exercised by the client.
- `thinkingLevel: 'off'` did not suppress reasoning; both arms would need the same (observed) behaviour.
- The task did not complete in the one arm that ran, so tool success is 1 of 5 tool calls succeeding in the sense
  of doing useful work (2 `read` failures + 2 more wrong-path reads; 1 `bash`).
- 65 t/s remains OPEN. No projection or external number is substituted for it.

## 8. Root cause of the thinking mismatch — found and fixed (CPU-only, end-to-end NOT verified)

**Symptom:** the client requested `thinkingLevel: 'off'`, yet reasoning was emitted
(`[strata] thinking: N of budget 3072` in the serve log) and each OMP turn spent ~3,000 thinking tokens, which is
what stretched a task session to ~13 minutes and sank the paired window.

**Cause, traced through all three layers:**
1. my driver declared `buildModel({ … reasoning: false … })` — with that flag OMP treats the model as
   non-reasoning and sends **no** effort field at all;
2. so the serve front end passed no template kwargs, and
   `serve/frontend.py` only produces `{"enable_thinking": False}` when a client *sends* a level
   (`EFFORT = {"none": None, "off": None, …}` → `effort_kwargs()`), which it never did;
3. the template's default is thinking **on**: `serve/chat_template.jinja:58`
   `{%- if enable_thinking is undefined or enable_thinking is true %}` injects the reasoning instructions, and only
   `enable_thinking is false` (line 178) emits the empty ` thinking\n\n</think>` block.

**Fix (one line):** `omp-qual.ts` now declares `reasoning: true`, so `thinkingLevel: 'off'` reaches the engine as
`enable_thinking: false`. Offline verification of the mapping (no GPU):
`serve.frontend.effort_kwargs('off')` → `{'enable_thinking': False}`; `'low'` → `{'reasoning_effort': 'low'}`;
`False` → `{'enable_thinking': False}`.

**Expected effect:** no reasoning tokens, so a task session should drop from ~13 min toward ~5-6 min and the paired
comparison fits one window. **NOT verified end-to-end** — that needs one GPU run, and both arms must use this same
driver. `bun build` cannot parse-check the file: the OMP package's own `omp-legacy-pi-modules` alias fails to
resolve for the *untouched* driver too (pre-existing), so the edit is verified only as a one-line change.

### Verification of the fix, server half (GPU-free, mock engine)

`serve.server --engine mock --port 8095`, two identical requests differing only in the effort field:

| request | observed |
|---|---|
| `{"max_tokens":16,"messages":[{"role":"user","content":"hi"[quote removed]"the reply reached max tokens while still thinking, so it has no answer"* — **thinking ON by default** |
| same + `"reasoning_effort":"none"` | `content: 'Thinking about i'` — the mock answered, no thinking-only stall — **thinking OFF** |

So the server chain is verified end-to-end without a GPU: an explicit effort of `none`/`off` reaches the template as
`enable_thinking: false` and removes the thinking block; omitting it leaves thinking on. Combined with the offline
`effort_kwargs('off') → {'enable_thinking': False}`, the only unverified link is whether OMP emits that field when
the model is declared `reasoning: true` — the one-line change in `omp-qual.ts`, still **NOT verified end-to-end**.

## 9. Depth-1 profile can now attribute PHASES (GPU-free edit, verified on a synthetic trace)

The profile harness previously reported per-kernel time only, which does not answer the question the objective
asks (draft generation vs two-row verification vs output head vs logit transfer vs commit). `analyze-mtp-profile.py`
now buckets each kernel into a phase by name — `draft/mtp-block`, `attention`, `dense-gemv`, `moe/expert`,
`head+sampling`, `recurrent-commit`, `norms/misc`, with anything unmatched listed as `other` rather than dropped —
and prints `ms/pass`, `ms/token` and share per phase.

Verified without a GPU on a synthetic trace (6 kernels × 10 launches, 10 windows, 8 tokens): the table printed
`dense-gemv 50.0 %, attention 25.0 %, moe/expert 15.0 %, head+sampling 5.0 %, recurrent-commit 3.3 %, norms 1.7 %`,
and a missing run directory now prints `no profile run at <dir> (run harnesses/profile-mtp.sh first)` instead of a
traceback.

Deliberately NOT done: adding phase timers inside `spec_step()`. That function carries cancellation, the device
chain and the sampled path; instrumenting it would be an unverifiable change in the engine's most delicate code
for a diagnostic the trace already answers. The engine stays byte-identical to the preserved build for speed runs.

## 10. Two correctness gaps and one comparison guard closed (GPU-free edits, syntax-verified)

**Cancellation and output limits were untested**, although the objective lists both ("preserve sampling
semantics, greedy parity, prefix reuse, recurrent state, cancellation and output limits"). `correctness-mtp.sh`
now adds, per depth, inside the same server:
- **B5 cancellation** — start a 400-token generation, send `STOP` mid-flight, then require the engine to serve a
  fresh request afterwards (a cancelled window must not corrupt recurrent state or the slot);
- **B6 output limit** — request exactly 7 tokens and assert the count is exactly 7, then the session continues.
Both feed the existing verdict pass (it now checks B1–B6 and counts any missing arm as a failure).

**The paired comparison could silently drift.** `run-omp-arms.sh` now asserts, right after generating the two
configs, that they differ **only** in `--mtp` and the log path, and refuses to run otherwise. Proven on the real
generator: `diff keys: ['args', 'log'] | beyond mtp/log: none | args prefix equal: True`. A config edit can no
longer turn the comparison into two different experiments without the run failing closed.

Neither change touches the engine; the preserved binary remains byte-identical for speed runs.

## 11. The client now sends a real sampling profile (GPU-free edit; effect to be confirmed from the engine log)

**Problem.** The last real-OMP run logged `temperature=0` on every request. Greedy sampling means
`STRATA_Q36_MTP_SAMPLED` cannot engage (`needs_logits` is false), so the depth-1 arm would have exercised the
*greedy* speculative path — not the sampled path that this whole qualification is about. The client sent no
temperature because none was configured.

**Fix.** `harnesses/omp-qual.ts` now sets, in `Settings.isolated({…})`:
`temperature: 0.6, topP: 0.95, topK: 20` (the same profile the engine-level sweep used).

**Why these exact keys.** `register({ id: "temperature" })` at
`@oh-my-pi/pi-coding-agent/src/session/settings.ts:538-539` gives the setting the bare id, and
`session/agent-session.ts:3275-3277` applies `sampling.temperature/topP/topK` to the agent, so the isolated keys are
`temperature` / `topP` / `topK` — **not** dotted (`"goal.statusInFooter"`-style ids contain the dot literally).
Both arms use this same driver; sampling is never shortened for one arm.

**VERIFIED at the client hop, 2026-11-15 ~21:3xZ, no GPU** (d40a54). `harnesses/mock-endpoint.py` is an
OpenAI-compatible endpoint on `127.0.0.1:8101` that records request bodies and answers with a minimal streamed
completion. The harness, run against it, put `temperature=0.6 top_p=0.95 top_k=20` on the wire on **all 3**
requests; a control run with the sampling keys removed (`temperature: -1`) put **none** of them on the wire — the
same silence that reached the engine as `temperature=0` last time. So the keys are right for this client version and
the fix is causally responsible. Evidence and the full source chain (settings.ts:539/559/579 → `n()` mapping
`-1`→omitted → agent-session.ts:3275-3277 → openai-completions.ts:2111-2122):
`$MNT/coding/projects/ornith-mtp-qual-d40a54/evidence/client-hop-sampling/README.md`. Run
`python3 harnesses/mock-endpoint.py --check <dir>` to reproduce; a mock calls no tools, so the harness itself is
expected to fail with "Missing actual read/edit/test behavior" — judge the bodies, not its exit code.

**Also verified in the same run:** with `reasoning: true` + `thinkingLevel: 'off'` the client sends
`reasoning_effort: "minimal"`, and `serve/frontend.py:133-169` maps `minimal` → `{"enable_thinking": False}`
(executed offline for both family tables). Both hops now agree; that the template honours it at generation time is
still a GPU-window observation.

**Still open (GPU only).** The engine's own `strata-q36 SAMPLING request=N … temperature=0.6 top_k=20 top_p=0.95`
line, and the absence of the `[strata] thinking: N of budget …` line, on the first real request of the next window.
Do not treat the client-hop result as engine-side proof, and do not fall back to the dotted form without evidence.
