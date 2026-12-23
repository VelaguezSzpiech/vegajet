# Tools map

Every VegaJet accessory tool, what it answers, and whether it needs the cards.

```mermaid
mindmap
  root((VegaJet speed))
    Find the loss
      X-Ray
      MRI
      Telemetry
      Kernel counters
    Decide what can work
      Iron Rule
      Simulators
      Measured lessons
    Build and screen
      Fast compile gate
      Autotune
      Card test daemons
      Twin pack
    Prove it
      Strict gate
      Judge and loop
      Hot swap A/B
      Quality tests
    Share the cards
      gpuq
      Rig policy
```

The Iron Rule is in [`tools/iron_rule/`](../tools/iron_rule/README.md). The screening tools (`fast_lab/`) are not part of this repository.

## Find the loss
| Tool | Answers | Cards |
|---|---|---|
| `tools/vj_xray.py` ([guide](VJ_XRAY.md)) | Which step phases and shapes are furthest from the memory floor. `run` captures; `analyze` and `diff` work on saved files | `run` only |
| `tools/vj_xray_shapes.py` | Turns a capture into ranked task cards | no |
| MRI stamps: `VJ_DS41_VERIFY_MRI`, `VJ_DSPARK_MRI`, `VJ_DS41_TAG_MRI` | Time per kernel and phase without added synchronization | yes |
| `tools/mri/fast_hot_bench.py` ([guide](../tools/mri/README.md)) | Parses saved bench runs into an MRI board; can also drive a live bench | `parse` no |
| `tools/vj_mri_kernel.py` | Hardware counters and stalls for one kernel | yes |
| `tools/vj_mri_diagnose.py` | One failed run to a short `DIAGNOSIS.md` | no |
| `scripts/full_telemetry.py` | Standard telemetry run to JSON and a summary | yes |
| `scripts/w16_telemetry.py`, `scripts/raw_diag_table.py` | Rank skew, reduction waits, raw-decode table from logs | no |
| `scripts/sysfs_sampler.py` | Clocks, power and temperature over time, read-only | no lease |
| `tools/universal_bench_report.py`, `tools/scorecard.py` | Scorecards from telemetry and bench logs | no |
| `core/power_telemetry.hpp`, `core/ds41_tag_mri.hpp`, `core/vm_xray_shape.hpp` | Where the engine records these values | |

## Decide what can work
| Tool | Answers | Cards |
|---|---|---|
| [Iron Rule](../.agents/skills/vegajet-iron-rule/SKILL.md) (`tools/iron_rule/iron-rule`) | Whether a proposal breaks a modeled limit | no |
| `tools/iron_rule/engine/formal_mi50_model.py`, `offload_model.py` | Step-time model; RAM and NVMe offload model | no |
| `tools/iron_rule/tools/hsaco_to_math_lifter.py` | Registers, LDS, waits and code size of a built object | no |
| `tools/iron_rule/tools/l2_lds_tile_optimizer.py` | Tile sizes for L2 and LDS | no |
| `tools/iron_rule/tools/iron_rule_compiler_gate.py` | Whether the compiled object matches the proposal | no |
| `$DEV_BULK/builds/vj-ds41-1214/calibrated_ds41_sim.py`, `calc_ds41_roofline.py` | Older DS4.1 step simulator and roofline, calibrated on December builds | no |
| `tools/vj_tp3_preflight.py`, `tools/vegajet_plan.py` | Memory and split planning | no |
| [Measured lessons](kb/MEASURED_LESSONS.md) | What already worked or failed on the cards | no |

## Build and screen
| Tool | Answers | Cards |
|---|---|---|
| `fast_lab/fast_compile_gate.py` | Compile one `.hip` and gate it in seconds | no |
| `fast_lab/autotune_hsaco.py`, `tools/vj_autotune.py` | Best unroll, grid and width | timing only |
| `fast_lab/vj_evo_search.py` | Evolutionary search on one kernel | timing only |
| `fast_lab/evald.py` + `eval_submit.py` | Queue card tests for one kernel | yes |
| `fast_lab/resident_benchd.py` | Card tests with the weights kept loaded | yes |
| `fast_lab/attach_preflight.py` | Sizes and shapes of a new pack | no |
| `fast_lab/build_twin2_pack.py`, `run_twin2_smoke.sh` | Two-layer test pack and its smoke run | smoke only |
| `fast_lab/semantic_diag.py` | Labels a kernel's likely bottleneck | no |

## Prove it
| Tool | Answers | Cards |
|---|---|---|
| `tools/vj_strict_gate.py` | ISA and occupancy limits. `--audit` alone does not fail a kernel | no |
| `tools/vj_judge.py` ([guide](kb/README.md)) | Tiers 0 to 3: gate, kernel test, CPU tests, live A/B | 1 and 3 |
| `tools/vj_loop.py`, `tools/vj_auto.py` ([guide](kb/LOOP.md)) | Runs spec to judged change automatically | tier 3 |
| `fast_lab/vj_hot_client.py` | Swaps code objects in a loaded engine: base, candidate, base | yes |
| `tools/mri/ab_promote_flags.py`, `release_gate.py`, `certify_giga_live.py` | Flag promotion, pack identity, certification | live modes |
| `tools/ds41_quality_eval.py`, `tools/vj_eval.py` | Quality of a lossy change | yes |
| `tools/token_compare.py`, `tools/vj_dump_diff.py` | First differing token or layer value | no |

## Share the cards
`gpuq` holds the leases (`the GPU queue guide`). `gpuq explain --cards 0,1,2` shows what blocks you, and `gpuq run` is the only way in. Limits are in the [rig policy](RIG_POLICY.md).

## Where the code lives
| Place | What |
|---|---|
| `vegajet` on GitHub | Public repository. Local checkout: `$DEV_PROJECTS/vegajet-universal`, branch `feat/universal-engine`, with the `native15/*` worktrees |
| `$DEV_BULK/vj-ds41-swarm/repo` | DS4.1 engine, private, no remote. Current branch `feat/ds41-w31-turbo`; lanes in `lane/w*` |
| `$DEV_PROJECTS/vegajet-m5n` | Mistral 5 Nano port, cloned from the DS4.1 repository |
| `$DEV_PROJECTS/vegajet-vllm-plugin` | vLLM plugin |
| `$DEV_PROJECTS/gpuq-coordinator` | GPU lease service and hold diagnosis |
| `$DEV_PROJECTS/mi50-*`, `vegajet-codex`, `vegajet-v011-integration`, `vegajet-release-prep` | Earlier engines and release work. History, not current code |
