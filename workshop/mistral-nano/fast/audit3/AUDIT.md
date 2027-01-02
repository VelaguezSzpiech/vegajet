# Nano fast 6A — independent CPU pre-lease review

Scope: `/srv/dev/projects/m5n-fast` at `af2b8811` plus working changes, `../base-q8`, `../bench/baseline.plan` (SHA-256 `071634c437ba2536e4dae9b9ee0ec2a28ee2437ffcd9fb552173a3aa7cd80b77`), `../submit-bench`, `../bench-job`. Sections 3, 4 and 6A; incremental to audit2. No hardware run, queue access, ledger changes or deployment. All new outputs, TMPDIR and AI_WORK local to audit3. Synthetic results below are not model quality or speed measurements.

## P0

None found.

## P1 — correct before treating this as the baseline

1. **The 1M recall control marked exact still uses stacked selection on the question.** Plan line 234 has two 33-token questions (132 bytes each). `m5n_fast_bench.inc:63–64` sets `index_mode=exact` but unconditionally enables `fast_read`. `core/m5n_spec.hpp:229` splits these tails 32+1. `vj_m5n_engine.cpp:2607–2626` takes coarse selection and alternate-layer reuse on the first 32 rows, ignoring `index_mode`. Only the last row and subsequent decoding are exact. This is distinct from intentionally reusing the same frozen document. Disable fast read for the exact arm after restore and test the actual branches for both tails. Label the shared snapshot provenance. The fixed M=4 exact verification on line 235 does not have this prompt issue.
2. **The added MRI object does not pass the prescribed compiler gate.** Strict passes, but rerunning the release `irgate.py` on the three changed objects plus the stamp gives 4/5, `vj_kfd_stamp_realtime vm_waits >= 1`, actual 0 (`iron.log`). The prior 4/4 covers only the index objects. The stamp matches `../tags-q8`; `stamp.isa` shows scalar waits and a final global store immediately followed by `s_endpgm`, not an unconsumed vector load. This is a gate discrepancy, not evidence of device corruption. Resolve the drain finding or obtain a documented instrumentation disposition before counting the tagged bank as gated.

## P2

- `fast_report.py:108–119,152` checks split identity, not whether it is a near tie, and skips absent raw pairs. `checks.log` shows rank 95,000/gap 99 returned as an ordinary diff. Require explicit adjudication before accepting parity. `fast_score.evaluate` also scored an out-of-vocabulary ID and inconsistent k histogram; reuse the stricter report checks. Its separate proof gate is not exercised by baseline.plan (no FAST_VARIANT cohorts).
- `fast_mri.summarize` accepts a single-rank truncated trace as complete, filling both missing cards with zeros (`checks.log`). Require three ranks globally and complete tagged steps before allowing shard-specific omissions.
- `submit-bench` checks only requested endpoints, not all intermediate segments, existing capture outputs or token inputs; the job rechecks the bank, not the submission hashes. All five segments exist and no baseline output collisions were seen. Validate these before leasing; bind IDs and draft map too. `../base-q8.sources` initially matched, then `fast_drafts.py` changed during review (`sources.log`); not a host input. Refresh provenance before offline analysis.

## Evidence

- `df` initially 125 GiB root/52 GiB bulk free. PROTECTED check exit 0. Both launcher scripts pass `bash -n`; reviewed 175 W, 1,800 s batch, stop-on-disconnect, verify/monitor and isolated environment. No launcher executed. `args.cpp` stops the real parser before Engine construction, checks arena conditions and reads the real map: 65,536 entries, four lanes, 32 rows, k=2, topk 2048, retention and sharing. Five bad configurations rejected (`args.log`).
- Absolute `bash /srv/dev-bulk/builds/m5n/fast/host "$out" -DM5N_TAGS -DM5N_FAST_BENCH` from worktree: exit 0, same build log (17 warnings), byte-identical engine SHA-256 `73ac8e21c4b2f545a82f342ad729d57d7803314bc6945cfb2946bedb39f9fbd1`. All 118 entries verified (`objects.log`); 116 common code objects unchanged from read-q8, stamp added. Strict/ABI reruns: 35/48/20/6 VGPR for index kernels, stamp 3, zero scratch/MUL32 (`strict.log`, `stamp.log`).
- `tests.log`, `workflows.log`: arena, wide scheduling, segmented checkpoint corruption/identity, disk restore and six workflow tests passed. Reviewed 524,288 pitch, 20-bit position field, private 0/2 long slots versus 0–3 short, immutable saved GDP/MTP anchor and KV clones; appends begin at stop. Fixed runs commit all rows; large GDP reads intra-run history from projection. Worst fixed 1M end exclusive 1,048,302; 750/800 continuation IDs. No new snapshot format dependency on kernel hashes found.
- `bench_cpu.cpp` runs actual benchmark/offline includes against a simulated backend using copied inputs. All 232 arms completed (`synthetic.log`); all M=1–30 additionally exercised. `checks.log`: 29 ID files, nine MTP alignments, exact capacity accepted, +1 rejected, malformed shapes, short continuation and overwrite rejected. Four synthetic 640-row full-vocabulary traces used the real 87,392/87,392/87,360 shard layout, distinct position-dependent predictions and asserted teacher inputs. `teacher_gate.py --fast` matched widths 1/2/3 including remainders (`sim.log`); wrong layout, truth and NaN rejected.
- `capture.cpp` tests actual capture include with CPU copies: tap ordering 1–32 rows, two scratch parts M=1–30, overrun rejection and stable tied selections/masks at M=1,3,30 through the Python reader (`cap.log`). `mri.log`: extracted charge logic, distinct expert scaling, matrix dedup, timestamp conversion and alignment negatives. Wall law excludes first token (255/256), includes append and residual host gap; short/cache-miss cases rejected. Real device data, timing, thermals, recall, quality and 5% flatness remain unverified.

Large synthetic F32, index and tap test files were removed after verification; `sizes.log`, test sources and results remain. No measurement files were changed.

VERDICT: FAIL
