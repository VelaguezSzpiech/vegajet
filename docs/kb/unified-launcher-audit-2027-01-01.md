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
