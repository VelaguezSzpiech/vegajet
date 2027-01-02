# VegaJet repository guidance

This is the single entry point for coding agents (`CLAUDE.md` and `GEMINI.md` point here).

## Authority order
When sources disagree, the higher one wins:
1. The owner's current instructions.
2. [`docs/RIG_POLICY.md`](docs/RIG_POLICY.md): hardware and safety policy (power caps, temperature stops, RAS, calibration).
3. This file.
4. [`docs/PERMANENT_DIRECTIVE.md`](docs/PERMANENT_DIRECTIVE.md) and the optimization specs in [`docs/specs/`](docs/specs/).
5. Dated status, plan and release notes: historical context only. Numbers in them hold for the conditions they state.

## Rules
- Use the [agent skills index](.agents/skills/README.md) to choose a parent guide, then follow its links to the references for your task.
  Treat skills as guidance, not permission to override rig policy or your assigned scope.
- Use [`docs/kb/`](docs/kb/) for measured ceilings, experiment history, and known dead ends.
- Run optimization work through `tools/vj_loop.py` ([LOOP](docs/kb/LOOP.md)); grade changes with `tools/vj_judge.py --tier N`.
- Keep execution model-agnostic: derive decisions from metadata and descriptors, not model names.
- Do not hardcode machine paths or PCI addresses; `tools/privacy_audit.sh` enforces repository hygiene.
- Keep `.hsaco` changes within the manifest VGPR limits, below 24,576 bytes per kernel, and free of private/SGPR spills and LDS-direct dword loads.
- Stop and report environment or hardware blockers as soon as they are found.

## Private session traces
- [Trace retention and local backup](docs/TRACE_RETENTION.md) applies to all harnesses. Preserve authorized completed exports, including failed runs. Never prune originals or change a provider’s retention settings automatically.
- When the owner configures a lane, use only its designated private outbox and run the documented `finish --lane … --id …` hook. Mark a trace backed up only after both verified receipts. If storage is unavailable, preserve the original and report backup pending; if export is not authorized or supported, report not captured.
- Raw sessions, mount paths, receipts and private exports never go in Git, the workshop, CI, Docker, external services, or public handoffs. Continue recording sanitized outcomes through the existing KB/judge workflow.

## Where to find X
| Need | Path |
|---|---|
| Testing without an MI50 (cloud agents) | [`docs/OFFLINE_TESTING.md`](docs/OFFLINE_TESTING.md), `tools/irongate/selftest.py` |
| What was already tried | `python3 tools/kb/search.py WORDS` |
| Working notes, logs and skills of the development machine | [vegajet-workshop](https://github.com/VelaguezSzpiech/vegajet-workshop), a separate repository |
| Repository layout | [`REPO_MAP.md`](REPO_MAP.md) |
| Build presets (CPU, ASan, gfx906/gfx908 GPU) | `CMakePresets.json` (`cpu-release`, `cpu-asan`, `gpu-gfx906`, ...) |
| C++ tests | `tests/`, registered with `vj_test(...)` in `CMakeLists.txt`; run `ctest` in a build dir |
| Python harness tests | `python3 -m unittest discover -s tests -p 'test_vj_*.py'` |
| Optimization loop / judge | `tools/vj_loop.py`, `tools/vj_judge.py` (tiers 0-3), `tools/vj_judge_rig.py`, [`docs/kb/LOOP.md`](docs/kb/LOOP.md) |
| Diagnostics (X-Ray roofline) | `tools/vj_xray.py` |
| Task packing / orchestration | `tools/vj_pack_task.py`, `tools/vj_orchestrate.py` |
| GPU access (serialized) | `tools/rig_queue.sh`; never run GPU work outside it |
| Optimization specs | [`docs/specs/`](docs/specs/) |
| Knowledge base | [`docs/kb/`](docs/kb/) |
| Rig policy and calibration | [`docs/RIG_POLICY.md`](docs/RIG_POLICY.md) |
| Code-object gates | `ops/kernels/hsaco_gates.txt` |
| Current status | [`docs/plan/STATUS.md`](docs/plan/STATUS.md) |
| Open owner decisions | [`docs/NEEDS_DECISION.md`](docs/NEEDS_DECISION.md) |
| Quickstart | [`docs/QUICKSTART.md`](docs/QUICKSTART.md) |
| CLI reference / operations | [`release/docs/CLI_REFERENCE.md`](release/docs/CLI_REFERENCE.md), [`release/docs/OPERATIONS.md`](release/docs/OPERATIONS.md) |
| Release gates | [`docs/release/GATES.md`](docs/release/GATES.md) |
| Contributing | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Superseded docs, old plans and handoffs | [`docs/archive/`](docs/archive/) |
