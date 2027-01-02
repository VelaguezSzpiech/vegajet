---
name: readonly-perf-claim-evidence-audit
description: "Produce a read-only, provenance-pinned evidence package for a local inference engine's throughput/bandwidth claim (tok/s, GB/s, % of ceiling): date the binary via .ninja_log, pin source via git blob hashes, run the repo's own static gates, and reconstruct the bandwidth numerator/denominator from source."
---

# Read-only perf-claim evidence audit

Use when asked to justify or package a local engine's measured number ("134.03 tok/s", "742.9 GB/s", "45.7% of ceiling") for an independent reviewer, especially under a no-writes / no-GPU constraint.

## Rules
- Zero writes into the repo. Run every git command as `git --no-optional-locks …` (plain `git status`/`git diff` can refresh `.git/index` and collide with another session's lock).
- Deliver the report inline or to a fresh directory outside the repo; hand the archive commands over for the user to run.
- A repo with a live warm server is a moving target: re-check `git status --porcelain`, mtimes and artifact hashes during the audit and disclose every drift.
- Never launch GPU work, builds, reloads or FIFO commands to reproduce a number a log already contains.

## 1. Pin the source
```bash
git --no-optional-locks rev-parse HEAD 'HEAD^{tree}'
git --no-optional-locks status --porcelain
git --no-optional-locks diff | sha256sum          # hash of the dirty delta
git --no-optional-locks ls-files | wc -l          # confirm no weights/binaries tracked
```
For every cited file, prove the working tree equals the commit blob:
```bash
sha256sum F; git --no-optional-locks show <commit>:F | sha256sum
```
Equal -> cite line numbers freely (mtime churn with a clean git status is harmless). Unequal -> cite the blob only.

## 2. Date the binary that produced the number
`build-<cfg>/.ninja_log` fields are `start end mtime_ns output cmdhash`. Convert `mtime_ns/1e9` to a timestamp:
```bash
grep -aP "\t<binary-name>\t" build-gpu/.ninja_log | cut -f3,4,5 | while IFS=$'\t' read -r mt out h; do
  printf "%s  %s\n" "$(python3 -B -c "import datetime;print(datetime.datetime.fromtimestamp(int('$mt')/1e9).strftime('%H:%M:%S'))")" "$out"; done
```
A FIFO/daemon server keeps its mapped binary across relinks, so a run at T used the **last link before T**. If that link postdates the commit, the run exercised committed source. If the binary was relinked after the run, the executed object is gone — say so, and check whether the engine records any kernel hash (`grep -n 'sha256\|md5\|hash' core/kfd_runtime.cpp core/hsaco_gate.cpp`); usually it does not.

## 3. Frame the claim from the log
Extract: headline line, `disp/tok`, model path, ctx, KV type, printed shard plan, per-GPU VRAM, module-load line, and whether any `{"event":...}` `ready`/`reload` record exists. A log whose first line is already the bench plan still dates its own load (upload seconds before the first variant). Grep for `"event":"reload"` — hot reloads mean later variants ran a different code object.

## 4. Static ISA/resource report, read-only
Prefer the repo's own gates (stdout only, no LLVM needed):
```bash
./build-gpu/vj_hsaco_gate build-gpu/hsaco/<mod>.hsaco   # kernels, waived, max vgpr, max code, spill
./build-gpu/vj_isa_scan  build-gpu/hsaco/<mod>.hsaco    # kernels, instructions, text, lds_dword
```
`tools/hsaco_audit.py` gives per-kernel VGPR/LDS/.text/glc-slc counts plus a barrier-idiom verdict, but needs BOTH `llvm-objdump` and `llvm-readobj` on PATH or it fails "LLVM tool unavailable":
```bash
PATH=/opt/rocm/llvm/bin:$PATH python3 -B tools/hsaco_audit.py build-gpu/hsaco/<mod>.hsaco
```
Check whether the module mtime postdates the run before quoting it; label it "current object, not the baseline object".

## 5. Reconstruct the bandwidth figure
Claims of the form `eff_HBM2 = X GB/s (Y% of ceiling)` are usually a **static analytic byte model / wall clock**:
1. Read the emitting code (search `eff_hbm`, `real_bytes_per_tok`, the printf site).
2. Recompute the numerator per GPU from the same constants the code uses (per-shard rows, bytes/row from the layout helper, `8.0 * local_ff * <per-row>` for routed experts, state read+write terms).
3. Multiply by measured tok/s; divide by the **sum** of per-GPU calibrated ceilings; compare to the printed digits to the last decimal.
4. Then state scope: aggregate vs per-GPU, and every omitted term (KV, codebook/LDS preload, activations, collective payloads, cache pools).
Killer check: if an older, slower configuration printed the *same* bytes/token, the numerator is a carried-over analytic model, not a counter — say so, because it means the speedup came entirely from the time denominator.

## 6. Findings recheck with anchors
For each disputed item give `file:line` + one short verbatim snippet + a verdict (`active` / `fixed` / `irrelevant` / `guarded-inactive`). Grep first, then read narrow windows; large reads get elided. Watch for:
- guards that disable a feature by construction (e.g. a precondition `X_va == 0` makes the promoted-format path inactive),
- printed plans that diverge from loaded splits (hardcoded strides/head counts in the loader vs a planner's printed output, and golden/metadata writers that echo the plan),
- stages guarded by `if (wg < N)` or `blockIdx` caps -> quantify idle workgroups per stage,
- profiler switches that themselves disable the fused path (e.g. `prof_stage == 0u` in a `use_fused` predicate), so the stage table describes a different code path than the headline number,
- bounded spin/timeout barriers that fall through with no error (silent wrong result, not a hang).

## 7. Deliver
`RAW_DECODE_EVIDENCE.md`-style report: provenance table, call path with dispatch counts, kernel inventory, profiling evidence with an explicit "how stage times are collected / do waits overlap" section, the numerator derivation table, per-finding recheck, allocation table, a numbered **missing-data** list, and archive commands:
```bash
git --no-optional-locks archive --format=tar.gz --prefix=<repo>-<short>/ -o OUT/<repo>-<short>.src.tar.gz <commit>
git --no-optional-locks diff <commit> > OUT/<short>-uncommitted.patch
git --no-optional-locks ls-files -z | tar --null -T - -czf OUT/worktree-tracked.tgz
```
Remember untracked evidence docs are NOT in `git archive`; list them for manual copy. Restate each caveat where the number appears, not only in a footnote.
