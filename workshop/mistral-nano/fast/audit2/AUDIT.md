# Nano fast 6A — independent CPU pre-lease audit

**Scope:** `/srv/dev/projects/m5n-fast` at `af2b8811` plus working changes, specifically `../read-q8` and the fixture launcher. No GPU, queue, live edits, installs, commits, downloads or subagents. This is not a hardware result, a speed proof, or completion of milestone 6A.

## P0

None found.

## P1

None found in the inspected build. Both audit1 blockers are resolved for CPU readiness:

- **Interleaved forks:** `vj_m5n_engine.cpp:3317,3362–3366` keeps a restored donor visible and publishes the 32-row checkpoint before yielding. `prefill_lane` flushes before switching. `m5n_retained.inc` can use the anchored recurrent/draft state and descendant KV with the physical slot stride. `probe.log` and `forks.log`: all four first slices hit 8,192 and 249,984 respectively, and lanes 0 and 2 both hit 1,047,552 using distinct Pi suffixes. These exercise the real pool and retention code with simulated prefill metadata, not device copies. Both sharing flags are present in `../fixture-job` and required by `segment`.
- **Mixed selection:** `vj_m5n_engine.cpp:1136–1170,2123–2151,2322–2338` splits by masked position, rebuilding contiguous run offsets even across 65,535/65,536. IQ, weights and selected output advance by the first row; scratch is reused per slice. Dense short rows need no IDs; other short rows use exact scoring. Long rows retain coarse/fine selection independently of short neighbours, with alternate-layer reuse. Both orderings passed the arena test. The prior probe also passed column bounds through 1,048,575 and parser admission at 1,048,576, rejecting 1,048,577. Dispatch reviewed statically; no claim about device outputs.

## P2

- `../fast-tests` sets `TMPDIR` but `test_m5n_fast_checkpoint.cpp` independently writes to `$AI_WORK/nano-fast`. My first invocation inherited `/srv/ai/work` and wrote the small `cpu.XXBBNCkg` test directory there, outside the requested audit boundary. I left it untouched. The isolated rerun set both variables to `audit2` and precreated `nano-fast/`. The wrapper should do this for isolated tests.
- `m5n_fast_checkpoint.inc` checks sharing flags in `segment`, not at entry to `fixture`. With missing flags and no saved segment, creation can process 8,192 rows before rejecting. Move the static guard ahead of prefill. The inspected job supplies both flags.

## Evidence

- Local CPU rebuild via `../host` matched `../read-q8/vj_m5n_engine` byte-for-byte, SHA-256 `f87bbfb16afc8dcee79a85d4d3b2a0d9d2ae7115d549e6c4ade8b1190bc7e81c`. Identical `host.log`, 17 warnings, exit 0. All 117 manifest entries verified; all 116 `.co` names and hashes match `../arena-q8` (`objects.log`, `arena.sha`). The three changed objects also match `../gates/work/changed` byte-for-byte. `current.diff` records the reviewed source; later `M5N_FAST_BENCH` wiring in `latest.diff` is not enabled in this host or covered by this verdict.
- Strict and ABI reruns (`strict.log`, `abi.log`) agree with `../gates/final.log`: packed coarse/fine 35/48 VGPR, block score/remap 20/6, zero scratch and MUL32. `iron.log` matches `../gates/work/ir.log` (4/4 compiler rules, no speed proof). `poll.log`: 19 polls, zero bad.
- `rerun.log` matches `../fast-tests.log` byte-for-byte: arena, 1–4 lane wide scheduler, segmented checkpoint negatives and ten-session disk restore passed. Session spill now distinguishes root and bulk reserves. `extra.log`: interleave, lane tiles, retention, COW, serve and request tests passed. No low-space fault injection.
- `document.log`: all 42 manifest digests matched; staged document identical. Repeated 8-grams 7.514%, 0.434%, 0.376%, 0.322%; four distinct questions and three unique codes per question at each prefix. One shared document. `fixture.cpp`/`fixture.log` exercised actual fixture orchestration and file I/O with real IDs, model identity, small synthetic planes and simulated 32-row prefill. Created to 249,984, resumed only the remainder to 1,047,552, reloaded all five stops without prefill, rejected missing sharing flags, changed ring and unknown stop. Full-size storage, live recurrent state and recall untested.
- `../fixture-job` syntax and host arguments checked. It verifies checksums, selects the staged document and uses creation mode. `../monitor.py` verifies grant parameters, samples VRAM and delegates clock, power, RAS and temperature checks; engine HeatGuard policy is 88/71 pause, 78/64 resume. `monitor.log` uses synthetic dependencies only: invalid grant prevents launch, simulated excess VRAM and telemetry errors terminate and reap the child, nonzero child status propagates. No real telemetry or lease checks performed.

VERDICT: PASS
