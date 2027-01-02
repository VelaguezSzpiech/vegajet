# Universal Adversarial Audit Lenses

Each worker in `vibe-panel-audit` operates strictly **read-only** (`read_file`, `grep`) under one of five orthogonal adversarial lenses. Workers must cite exact `file:line` evidence from files they actually read — never guess or fabricate line numbers or symbols.

---

## Required Finding Schema

Every worker MUST output a single JSON object (optionally wrapped in a ```json code block) conforming to this exact schema:

```json
{
  "lens": "<lens-id>",
  "summary": "1-3 sentence executive summary of what was inspected and overall risk.",
  "files_inspected": ["relative/path/a", "relative/path/b"],
  "findings": [
    {
      "id": "L1-01",
      "severity": "CRITICAL | HIGH | MEDIUM | LOW",
      "title": "Short, concrete defect title",
      "file_line": "path/to/file.ext:123-145",
      "evidence": "Exact code/symbol/data-flow proof observed via read_file/grep.",
      "impact": "Concrete failure mode (crash, data corruption, auth bypass, silent wrong result, leak).",
      "minimal_fix": "Smallest clean code/config change that eliminates the root cause.",
      "verification": "Exact test, assertion, or check that proves the fix works."
    }
  ]
}
```

### Severity Definitions
- **CRITICAL:** Data loss/corruption, security/auth bypass, irreversible destructive write, memory corruption/UB, race causing crash/deadlock, or broken core invariant in production paths.
- **HIGH:** Likely runtime failure on realistic inputs, silent wrong output, broken error recovery, unguarded resource leak, or misleading test/harness masking a broken production path.
- **MEDIUM:** Edge-case bug, maintainability/contract hazard, suboptimal error handling, performance cliff under load, or minor doc-vs-code mismatch.
- **LOW:** Minor hygiene issue, dead code, unclear comment, or non-blocking polish.

---

## Lens 1: `state-concurrency`
**Focus:** State integrity, memory & resource bounds, concurrency, caching, and lifecycle safety.
- Shared mutable state accessed across threads, async tasks, callbacks, signal/IRQ handlers, or processes without synchronization or atomic ordering.
- Race conditions: TOCTOU, check-then-act, lost updates, lock ordering / deadlock / re-entrancy hazards.
- Memory, buffer, queue, and arena bounds: off-by-one, unbounded growth, overlapping regions, use-after-free, double-free, or stale cache/stale read views.
- State machine transitions: illegal/stuck states, missing reset on retry/abort, partial mutation on failure.

## Lens 2: `logic-correctness`
**Focus:** Core algorithmic correctness, edge cases, types/ABI, numeric safety, and error paths.
- Boundary and edge cases: empty/null/zero inputs, max values, wrap-around, timezone/encoding quirks, off-by-one loops.
- Numeric and type bugs: integer overflow/underflow, signed/unsigned mismatch, truncation, division by zero, floating-point precision/NaN propagation.
- Control-flow defects: inverted conditions, short-circuit bugs, fallthroughs, unreachable branches, swallowed exceptions/errors, wrong return values.
- Low-level / ABI correctness (when applicable): calling conventions, alignment, struct packing/endianness, bitmask/shift errors.
- Idempotency and retry semantics: non-idempotent operations retried unsafely or partial side effects left behind.

## Lens 3: `interfaces-contracts`
**Focus:** External/internal boundaries, runtime context contracts, security inputs, and repo/PR hygiene.
- Caller/callee & runtime-context contracts: invoking blocking, allocating, or non-reentrant APIs from forbidden contexts (callbacks, event loops, hot paths, restricted threads).
- Input validation & boundary safety: untrusted data crossing trust boundaries, schema/type drift, injection vectors, path traversal, improper error propagation.
- External API, OS, VFS, DB, or protocol misuse: wrong flags, ignored return/status codes, partial reads/writes, missing timeouts.
- Backwards compatibility & breaking changes: undocumented wire/CLI/config/schema breaks.
- Repo & PR hygiene: hardcoded local machine paths, leaked secrets/artifacts, missing gitignore entries, violations of repository `AGENTS.md`/`CONTRIBUTING` rules.

## Lens 4: `test-honesty`
**Focus:** Adversarial audit of tests, harnesses, mocks, stubs, and documentation truthfulness.
- Weakened or tautological assertions: tests that hardcode `"pass": true`, assert on mock return values instead of real behavior, or swallow errors.
- Mocks/harnesses masking missing production wiring: code that only runs when manually invoked by a test harness rather than through real entrypoints.
- Unwired stubs and fake UI/status labels: placeholder functions, dead feature flags, or UI/logs claiming capabilities that are not actually implemented.
- Missing negative/failure-path tests: only happy-path tested; error, timeout, malformed input, and boundary cases untested.
- Doc-vs-code drift: README, comments, audit reports, or changelogs making claims contradicted by the actual source code or test artifacts.

## Lens 5: `blast-radius-ops`
**Focus:** Irreversible actions, rollback/bypass safety, performance/cost cliffs, and operational resilience.
- Irreversible writes & destructive operations: persistent storage/DB/flash/infra mutations lacking pre-flight validation, dry-run guards, backups, or explicit confirmation.
- Recovery & bypass paths: missing kill switches, unsafe fallbacks, inability to recover cleanly from partial failure or power/process interruption.
- Performance & resource budgets: O(N^2) hot loops, unbounded allocations/payloads, N+1 queries, missing pagination/rate limits, tight CPU/memory budgets exceeded.
- Operability & observability: silent failures, missing timeouts/watchdogs, unactionable error messages, or noisy/sensitive logging (secrets/PII in logs).
- Deployment & packaging integrity: broken build scripts, missing checksums/manifests, unpinned risky dependencies, or unsafe defaults on first boot/start.
