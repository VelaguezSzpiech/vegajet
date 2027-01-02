---
name: read-only-benchmark-evidence-snapshot
description: "Build a read-only source + profiling evidence packet for an independent review of a local GPU engine's tok/s or bandwidth claim, on a repo another agent is actively building, without editing the repo or launching GPU work."
---

# Read-only benchmark evidence snapshot

Use when someone must independently review a local engine's performance claim (tok/s, GB/s, "% of roofline") and the constraint is **do not modify the tree, do not run GPU work**. Deliver a report + archive recipe; write nothing yourself.

## 0. Rules that keep you honest
- All git reads with `--no-optional-locks` (another session may hold `index.lock`).
- No redirects into the repo. If you already wrote a temp file before the read-only instruction, disclose it and leave deletion to the user.
- Never run the engine, profiler, or build. Reading existing logs, `.hsaco` gates and `python3 -B` static auditors is allowed.

## 1. Pin provenance before analysing
1. `git rev-parse HEAD`, `HEAD^{tree}`, `git log -1 --format='%H %ci %s'`.
2. `git status --porcelain` + `git diff --stat` + `git diff \| sha256sum` → name the uncommitted patch by hash. It will change under you.
3. Date the **executed binary**, not the source: `grep -P "\t<target>\t" build/.ninja_log | cut -f3` and convert field 3 as **nanoseconds since epoch**. Compare with the log's own timestamps. A time-ordered list of links tells you which build served the run; the object itself is usually overwritten and unrecoverable → say so.
4. Record `sha256sum` + mtime of every `.hsaco`/module and of the sources you cite. Expect mtimes to move (hot reload of kernels) while git reports clean; re-check hashes immediately before writing and state the drift.
5. Do NOT claim kernel hashes are recorded unless you grepped for it (`sha256|md5|hash` in the loader/gate). Usually they are not.

## 2. Cite immutably
Every `file:line` must come from `git --no-optional-locks show <sha>:<path> | grep -n …`, and the report must name that blob (path + sha256). Working-tree line numbers become wrong the moment a third party edits. Re-derive all anchors in one grep pass at the end.

## 3. Reconstruct the claim's arithmetic from source
Find the printf and read the expressions feeding it. Then recompute independently (one `eval` script) until your number matches the printed digits. Report: exact numerator terms, units, scope (per GPU vs aggregate), denominator and how it is calibrated, and what the numerator **omits** (KV, activations, codebook/LDS, P2P payloads, caches). A numerator that also appears in an older, differently-shaped configuration proves it is a static analytic model, not a counter — say that explicitly.

## 4. Separate the profilers
Engines usually have two: an isolated per-stage microbenchmark (enqueues one kernel class, submit+wait, host clock) and an in-situ device-stamp profile. Check the dispatch counter or a guard flag: a profiling variant often *disables* the fused path and silently measures the legacy one. State which path each table describes, whether the two GPUs' waits overlap, and whether stamps add measurable overhead (compare in-situ total vs uninstrumented wall time).

## 5. Recheck prior findings
For each claimed defect: grep the construct, read a short window, then classify **active / fixed / irrelevant**, with blob-anchored evidence and a magnitude (bytes/token, idle WG count, static instruction sites). Prefer a cheap quantification over adjectives (e.g. `192 WGs × 4 KiB × 48 layers = 37.7 MB/token`).

## 6. Static ISA/resource numbers
Prefer the repo's own gate/audit binaries (`build/vj_hsaco_gate`, `vj_isa_scan`) and `python3 -B tools/*audit*.py` (verify it has no write path first). Label the object's build time; if it postdates the run, it is not the audited kernel. Note tool warnings (e.g. "barrier lacks vmcnt(0)") as review items you did not settle.

## 7. Deliver
Report sections: provenance table, call path, kernel table, profiling (how collected, overlap, arithmetic reproduction), per-finding status, allocations incl. speculative/unused resident memory, explicit **MISSING** list, then an archive recipe the user runs:
```bash
git --no-optional-locks archive --format=tar.gz -o OUT/src.tar.gz <sha>
git --no-optional-locks diff <sha> > OUT/patch.diff && sha256sum OUT/patch.diff
git --no-optional-locks ls-files -z | tar --null -T - -czf OUT/worktree.tgz
```
Include untracked evidence (audit docs, logs) separately — `git archive` will not carry it.
