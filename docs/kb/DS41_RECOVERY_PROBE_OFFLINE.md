<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# DS4.1: recovering from stale verifier costs (default off)

**Local A/B candidate, not an engine speedup claim.** Requalified on main `17340d34` (PRs #26/#27); `4172a03c` (#28) subsequently moved the workshop without changing the engine or these tests. See the [offline test handbook](../OFFLINE_TESTING.md). This changes the native DS4.1 controller only, not the HY4 serving path or its newly published qualification tools. This is not a port or a transfer of [Strata #13129](https://github.com/Niko1221/Strata/pull/13129)'s RX7900 XT result. It does not change any GPU kernel, default profile, token acceptance rule or KV commit.

**Current fleet impact: none as configured.** The ready [`deepseek-iq1m` catalog entry](../../engines/engines.json) uses the [IQ1_M HTTP wrapper](../../tools/swarm/ds41_iq1m_serve.py) and its separate `iq_serve`/merge4f binary, not `VmEngine::generate`. The [native live profile](../../engines/deepseek/live.env) also sets `VJ_DS41_DEPTH_GOV_RAW_STEP=1`, `VJ_DS41_DSPARK_SMART_EXIT=0` and `VJ_DS41_SMART_EXIT_V2=0`. Setting the new flag alone in either path will not change throughput. The recordings below motivate a controlled native test, not a result on the serving fallback. A port to the separate IQ1_M controller requires its own measurements and review; never change the fleet launcher to make this test pass.

## What the real recordings establish

The public [`data-20270102`](https://github.com/VelaguezSzpiech/vegajet-workshop/releases/tag/data-20270102) DS4.1 archive (`a38b261fe9b7b5471e5a65a9b1082ac0e3d0401362749436a44a331c0e7c7ddf`) contains ten timelines. In the four with an `S` summary, [`read.py`](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/ds41-iq1m/clprefill/work/steptrace/read.py) defines columns 5–9 as executed rows, committed tokens, drafted count, step µs and target µs. Count the observed actions, not hypothetical acceptances:

| Recording | Completed steps | One row, with drafts / all one-row | Two rows, both tokens kept / all two-row |
|---|---:|---:|---:|
| `look1h` | 239 | 122/126 | 29/45 |
| `look1m` | 240 | 111/115 | 33/60 |
| `short_mri1` | 205 | 88/89 | 31/45 |
| `steptrace1` | 237 | 117/122 | 27/44 |
| **Total** | **921** | **438/452** | **120/194** |

These are stamped historical steps, not 921 independent prompts. Paying for a proposal and keeping just the root is common **in these captures**. But two-row actions were selected, not assigned at random. They do not predict how often a discarded proposal would have been accepted. The recordings have observed target and total times, not the current VM's per-decision confidence, stale-bin age, eligible smart-v2 controller state, or an alternate verify for each discarded proposal. Do not replay `120/194` over `438` to estimate tokens/s.

The repository's [`targetrows2` coverage check](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/engine-notes/ds41-astra/r2/work/check_trace.py) passed both identical-control traces (64 complete steps each, all three cards). At 1,200 tokens their arm-0 / arm-1 median M2 begin-to-end times were 18.601 / 18.594 ms; at 1,047,856 tokens, 21.473 / 21.341 ms. The latter uses repeated real KV rows, not natural long-context quality. The [run manifest](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/engine-notes/ds41-astra/TRACES.md) puts `control1` M1 on a different build; **don't use that M1 and this M2 as a paired break-even result.** The six [tracked M1/M6 MRI files](https://github.com/VelaguezSzpiech/vegajet-workshop/tree/99e475aa4336ce03742db85c30f1273f42c58da2/mri/ds41-iq1m) describe a different set of step profiles as well. A [historical run](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/engine-notes/ds41-astra/HILL.md) with promising timings was correctly rejected when identical M1 controls drifted 0.5225 ms past the fixed 0.300 ms limit. Keep the controls.

Reproduce the counts using only the public data, without printing token IDs or prompts:

```sh
git clone https://github.com/VelaguezSzpiech/vegajet-workshop.git
git -C vegajet-workshop checkout --detach 99e475aa4336ce03742db85c30f1273f42c58da2
gh release download data-20270102 --repo VelaguezSzpiech/vegajet-workshop -p ds41-step-traces.tar.zst -p SHA256SUMS
grep '  ds41-step-traces.tar.zst$' SHA256SUMS | sha256sum -c -
for f in look1h look1m short_mri1 steptrace1; do
  tar --zstd -xOf ds41-step-traces.tar.zst "ds41-iq1m-clprefill/steptrace/$f.tsv" |
    awk -F '\t' -v f="$f" '$1=="S" {if(NF!=15 || $13!=0) bad++; n++; if($5==1){r++; paid+=($7>0)} if($5==2){v++; kept+=($6==2)}} END{if(bad || !n) exit 1; print f,n,paid,r,kept,v}' || exit 1
done
tar --zstd -xf ds41-step-traces.tar.zst --wildcards '*targetrows2.*.tsv'
python3 vegajet-workshop/engine-notes/ds41-astra/r2/work/check_trace.py ds41-iq1m-astra/r2/work/traces/targetrows2.*.tsv
```

## Native change and evidence

`VJ_DS41_DEPTH_GOV_RECOVERY=1` arms only the legacy **measured, linear, greedy smart-v2** path with a real M1 verify binding. After a scheduled proposal is already paid, if zero still wins, the first confidence is finite and in [0.8, 1], and M1 has a real sample, the governor can verify a stale/unmeasured prefix (one draft by default; ≤3; clamped by available room). It won't regrow this prefix with a phrase, splice or root rescue. Only a completed, same-width linear batch with finite positive verify and draft times can refresh the stale bin. A shortfall, fallback, missing timer or unprofitable result backs off further actual recovery probes, up to 256 decisions or the configured larger interval. Fixed-cost, scalar-raw and round-policy-v2 do not arm.

When enabled, the engine prints `ds41 recovery armed` and numeric per-request `attempted`, `measured`, `profitable` totals. An attempt is a forced override of a paid zero choice, **not** every neural probe; `measured` requires a comparable observation; `profitable` means that observation's draft+verify cost per actual committed token beat that governor's M1 estimate, **not** that the request ran faster. No prompts, token IDs or paths are needed. Do not publish raw `VJ_DS41_DSPARK_TRACE` output.

- GCC 14.2: focused native controller reported 2,746 suite checks with `-O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror` and with `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` (leak detection disabled). Synthetic cold/slow/recovery and persistently slow cases exercise forced probes. Shortened widths, serial fallback and invalid clocks cannot turn into successful refreshes. The 600 ms stale table in the stress test is deliberately synthetic.
- CPU-only native `generate`/verify/commit, three mocked ranks: off and on both matched **150/150** greedy-oracle IDs, crossing a 128-slot window wrap; on armed the real path. A healthy mock can report **zero** forced recoveries; it is not the stale-regime test. The separate scalar/batched fixture had failed even with the baseline engine: its invented `test_body` tag was outside the typed ABI allowlist. All eight focused CTests pass on the final base. The fixture now uses the real HC-pre three-pointer row layout for its synthetic body; no production allowlist or parity assertion was loosened. It passed the **32/32** M1/M2/M6 row-zero ID and FP32-body check and the **14/14** mixed-depth greedy check.
- IronGate at `17340d34` (its README moved links in #28), bundled self-test: **59** whole kernels, 6.6% mean absolute timing error, 27.9% worst. Used the official `IRONGATE_OBJDUMP` setting with LLVM 21; no source or Python shim. Iron Rule passed on `a0442d54` (11 scripts, 129 tests, nine skips); its **unchanged-on-this-PR** rerun on `17340d34` fails with `hw/3x_mi50_gfx906.json: size/raw/canonical SHA-256 mismatch` and `stale derived catalog inputs`. That main update changed the hardware spec without updating its derived catalog/lock. Do not waive or reseal it as part of this experiment. This is **simulator calibration**, not a forecast of the host policy. No HSACO changes or changed-ISA forecasts. Full archive calibration and production GPU throughput are not inferred from the bundled check.

CPU integration reproduction (on a clean checkout; the cloud integration build used `-O1 -DNDEBUG` for memory, not benchmarking):

```sh
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target test_spec_cascade test_spec_replay test_ds41_dspark_smart_exit test_depth_gov_raw_floor test_ds41_verify_vs_m1_parity test_ds41_dspark_e2e
ctest --test-dir build-cpu --output-on-failure -R '^test_(spec_cascade|spec_replay|ds41_dspark_smart_exit|ds41_verify_vs_m1_parity|ds41_smart_exit_v2_mock|ds41_recovery_linear_mock|depth_gov_raw_floor|ds41_round_policy_mock)$'
```

## Local qualification (owner's rig queue only)

1. Follow the [window qualification checklist](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/skills-omp/gpu-window-change-qualification/SKILL.md): record the exact engine/build, loaded runtime, launcher, weights and model profile; use only the brokered owner-approved window. Pin greedy prompts/seeds, token budget, short/long context, C=1 first; test C≥2 only if that exact native profile supports it (the catalogued IQ1_M tier is C=1). Use a matched legacy profile: `VJ_DS41_ROUND_POLICY_V2=0 VJ_DS41_DSPARK_SMART_EXIT=1 VJ_DS41_SMART_EXIT_V2=1 VJ_DS41_DEPTH_GOV=1 VJ_DS41_VERIFY_M1_K0=1 VJ_DS41_DEPTH_GOV_RAW_STEP=0 VJ_DS41_DEPTH_GOV_FIXED_COST=0`. Leave tree, co-pruning and other experiments out. This is **not** an optimization for another serving controller.
2. Alternate ABBA and repeat control-control to catch drift; change only `VJ_DS41_DEPTH_GOV_RECOVERY=0/1`. Keep steady code/prose plus cold/slow-to-normal cases, output parity and the applicable 32/32 and 129/129 gates. Include power, per-card arena limit, RAM/spill, thermal stops, per-chat decode, median and tails. A missing armed marker, zero measured recoveries, a changed fixture, or noisy controls means **no evidence of improvement**.
3. Keep default off unless a matched, reproducible end-to-end gain survives the stable and persistent-slow controls without quality or tail regressions. No physical MI50, full weights, power, heat, PCIe or speed result is claimed here.
