# Unified launcher CPU audit — 2027-01-01

Base: `0114a275b559f37c546d11670994c1a9346c5ffc`. Scope: public wrapper, model preflight, and CPU argument regression. No GPU lease or model weights were used.

## Reproduced before

- All five shipped profile names failed lookup (flat JSON vs nested-only loader).
- Documented Hy4.1 `--model` was discarded by the wrapper; fresh frontend staging did not verify required engine/runtime files.
- Nano 8/10-chat commands failed its parser (missing swarm flags). Turbo was an environment switch at launch although its row exchange implementation is compiled in.
- A freshly generated Day-0 entry caused `list` to throw `KeyError: 'speed'`.

## After

- Six CPU tests passed using the exact candidate Python source, with filesystem and GPU process access mocked. Tests invoke the unified launcher entry point, real Nano argument parser, and real onboarding generator. CTest already discovers `tests/test_cli_e2e*.py`.
- Flat and nested profile forms are accepted; explicit arguments take precedence where applicable and unsupported context/chat counts fail before card admission.
- Nano normal, packed Q8 and packed Turbo builds have separate output paths; requests choose the matching path and cap contexts against the selected build. Packed variant compilation and actual inference remain **unverified**.
- Hy4.1 preflight reports missing external runtime and model assets rather than appearing ready just because frontend scripts staged.
- Experimental catalog entries list safely without implying runnable support.

## Follow-up

On a CPU checkout run `python3 -B -m unittest discover -s tests -p test_cli_e2e_unified_launcher.py`, followed by the normal full CPU CMake/CTest and privacy gates. These full gates were not run during this isolated audit. On an authorized rig, rebuild packed variants, verify preflight and compare short/long-context quality and speed under the existing rig policy. No throughput change is claimed. No human DCO sign-off supplied by the agent; owner review and sign-off required before merge.

## Requalification against the published workshop (2027-01-02)

Integrated main `a0442d54` (PR #26) into the existing draft, retaining the native launchers and the new router, delegate and workload commands. The earlier six-test result above describes the old base, not qualification of this revision.

- Qwen4: the native server publishes `context_length` under `/v1/models`; `/health` has no context field. The router previously assumed 262,144 on missing fields, while the delegate rejected both named shapes. The router and delegate now read the actual model ID and context. A newly started but mismatched backend is not reported ready. The 16 × 262,144 and 30 × 122,880 flags have one shared definition; no-profile effort stays `xhigh`, while an explicit effort still wins.
- Nano: the packed bank physically has ten lanes. The checkout launcher can admit 5–10 requests without misrepresenting physical lanes; a real loopback test checks backpressure and recovery using a fake engine. Eight explicitly short lanes still work. Retail Fast banks, public short builds and packed builds are not substitutes: an incompatible Q8 service does not satisfy a pinned production swarm profile.
- HY4.1: the source frontend is single-active-chat, so a multi-chat request points to the installed swarm profile instead of being silently ignored. Model assets and optional overlay library are checked before admission.
- No kernel, quant, quality setting, GPU threshold or device state changed. The new KB and workshop were consulted for the two Qwen shapes and the distinction between Nano lane layouts. A kernel-speed forecast would not measure this change.

### CPU evidence and reproduction

1. `python3 -B -m unittest discover -s tests -p test_cli_e2e_unified_launcher.py`: **10/10 passed**. Includes subprocess invocations of the executable launcher using sparse size-only synthetic weights, the actual Nano parser, a real loopback request with a held fake engine, cold-start mismatch, profile identity, bounds, and CLI-over-profile precedence.
2. `python3 -B -m unittest discover -s tests -p test_swarm_workload.py`: **12/12 passed**. Initially three tests skipped because they looked for an operator-installed Nano loop. The suite now constructs a disposable home from the tracked workshop skill and delegates and exercises the real loop against fake HTTP backends. It checks 55-item batch parity, a failed item with retries and resumable work, and worker choice. The same suite is now registered as `test_swarm_workload` and passed through CTest on a clean CPU configuration. A sparse checkout must include `workshop/skills/nano-loop/scripts/`; missing inputs fail visibly instead of reducing coverage.
3. `for t in tools/iron_rule/tests/test_*.py; do PYTHONPATH=tools/iron_rule python3 -B "$t" || exit; done`: **120 passed, 9 skipped** across 11 modules.
4. `SIM_WORKERS=2 OMP_NUM_THREADS=1 python3 tools/irongate/selftest.py`: the unchanged simulator (`tools/irongate` tree `788698e2`) replayed 59 whole-kernel cases at 6.6% mean / 27.9% worst error. Two ISA-test commands failed because the unmodified simulator hardcodes a ROCm disassembler location absent on this CPU host. This is **not** an all-pass simulator result for this branch. See [CI portability draft #15](https://github.com/VelaguezSzpiech/vegajet/pull/15).
5. Compiled integration gates: configure CPU-only; build `vegajet`, `vj_mini_gguf`, and `vj_mock_serve`; then `ctest --output-on-failure -R '^(test_cli_e2e|test_swarm_router|test_swarm_workload)$'` in that build directory.

On an authorized rig, run the two Qwen profile dry-runs in the updated [Qwen guide](../models/QWEN4.md), the packed eight-request [Nano dry-run](../models/MISTRAL5_NANO.md), and check advertised model ID, context, physical lanes and admission limit before submitting real prompts. For named Qwen profiles the native metadata proves context, not achieved throughput or peak filled concurrency. No GPU compilation, real model download, private trace upload or hardware run was performed for this requalification.
