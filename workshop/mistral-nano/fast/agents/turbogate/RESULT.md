# Turbo CPU Gate Assessment (`assess.py`)

## Deliverables
- `/srv/dev-bulk/builds/m5n/fast/agents/turbogate/assess.py` — isolated offline CPU gate assessor taking `RESULTS_DIR` as its positional argument.
- `/srv/dev-bulk/builds/m5n/fast/agents/turbogate/test_assess.py` — offline CPU test suite using only existing precomputed references and logs.
- `/srv/dev-bulk/builds/m5n/fast/agents/turbogate/test_assess.log` — recorded test suite output.

## Implemented Behavior (`assess.py`)
- **Isolation**: Sets `sys.dont_write_bytecode = True` before importing `Tekken`, `TOKENIZER`, `answer_parts` from `/srv/dev/projects/m5n-fast/tools/m5n/fast_report.py` and `trace`, `passes_teacher` from `/srv/dev/projects/m5n-fast/tools/m5n/teacher_gate.py`. Writes nothing outside `--json` (if requested) and leaves `P/`, `B/`, and `R/` untouched.
- **Full-vocab logit trace gates (`{cap}.f32` for `cap` in `0, 50, 80, 100`)**:
  - Reads 4-stream x 160-token (`640` records) binary traces matching `teacher_gate.trace(..., lanes_count=4)` via memory-mapped 8-row streaming batches.
  - Compares CPU `0.f32` vs GPU reference (`/srv/dev-bulk/builds/m5n/fast/bench/249984-exact-scalar-d4.f32`) and each candidate (`50.f32`, `80.f32`, `100.f32`) vs both the GPU reference and CPU `0.f32`.
  - Reports overall and per-stream `top1`, `mean_KL`, `peak_KL`, `max_abs`, and evaluates the `630/640` and `mean_KL <= 0.005` gate (`passes_teacher(..., turbo=True, fast=True)`).
- **Greedy recall gates (`facts249984.{cap}.json`, `facts1047552.{cap}.json`)**:
  - Parses JSON lists of generated token ID lists in lane order, decodes visible text with `fast_report.answer_parts` and `Tekken`, extracts 6-digit codes with `(?<!\d)\d{6}(?!\d)`, and checks against `/srv/dev-bulk/builds/m5n/fast/pi-fixture/manifest.json`.
  - Requires all 3 facts per copy across all 4 manifest lanes.
- **Incomplete and missing inputs**:
  - Missing files print `MISSING` with no numeric or pass claims.
  - Partial `.f32` traces (`0 < records < 640`, optional trailing partial bytes) validate `(lane, step)` bounds/uniqueness, compare only overlapping valid positions, and report `INCOMPLETE` (or `FAIL` if the `630/640` or `mean_KL <= 0.005` threshold is already unreachable).
  - Partial recall JSON files (`< 4` copies), empty files, corrupt JSON, duplicate/out-of-range trace indices, and nonfinite logits are reported as `INCOMPLETE` or `INVALID [FAIL]` without crashing or extrapolating.
  - Exit code `0` only when all requested caps are complete and pass every logit and recall gate; `1` on any failure, incomplete artifact, or missing file; `2` on invalid CLI/reference setup.

## Verification (CPU-only, `VJ_ALLOW_GPU=0`, precomputed references only)
1. `VJ_ALLOW_GPU=0 python3 -B /srv/dev-bulk/builds/m5n/fast/agents/turbogate/test_assess.py` -> exited `0`, `ALL TESTS PASSED` (output logged in `test_assess.log`):
   - **Parity vs `teacher_gate.compare`** against `249984-exact-scalar-d4.f32`:
     - `249984-exact-batch-d4.f32`: `top1=640/640 mean_KL=0 gate=PASS`
     - `249984-diff-scalar-d4.f32`: `top1=624/640 mean_KL=0.00379964039 gate=FAIL`
     - `249984-control.f32`: `top1=623/640 mean_KL=0.00967282783 gate=FAIL`
   - **Complete PASS fixture** (precomputed `.f32` traces + real recall token lists from `/srv/dev-bulk/builds/m5n/fast/jointD5.log`): exited `0`, `OVERALL: PASS`.
   - **Mixed PASS/FAIL/MISSING fixture** (including failing recall from `/srv/dev-bulk/builds/m5n/fast/controls.log` and `jointD5.log`, and omitted `facts*.100.json`): exited `1`, `cap=0/50` `PASS`, `cap=80/100` `FAIL`, `facts249984.100.json: MISSING`, `facts1047552.100.json: MISSING`.
   - **Empty directory**: exited `1`, `OVERALL: MISSING`, all caps `MISSING`.
   - **Incomplete & malformed inputs**: truncated `320/640` + trailing bytes, `160/640` slice, 0-byte `.f32`, 2/4 recall copies (`facts249984` and `facts1047552`), empty `[]`, corrupt JSON `{bad json` -> exited `1`, handled without crashes or extrapolated claims.
   - **Corrupt `.f32` traces**: NaN logit, duplicate `(lane, step)`, out-of-range lane -> exited `1`, rejected cleanly as `invalid`.
2. Direct CLI invocation on empty dir: `VJ_ALLOW_GPU=0 python3 -B /srv/dev-bulk/builds/m5n/fast/agents/turbogate/assess.py ...` -> exited `1`, `OVERALL: MISSING`.
3. Read-only integrity check: `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256` -> `PROTECTED_OK=1737`; no `/srv/dev/projects/m5n-fast/tools/m5n/__pycache__` created.
