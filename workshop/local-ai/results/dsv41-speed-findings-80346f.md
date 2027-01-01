# DeepSeek-V4.1-Flash Coder on 2x MI50: what was changed and what each change bought

Session 80346f (Desktop continuation), 2026-11-13. Raw run logs: `strata-tp-work/src/GPU_RUNS.md` (DeepSeek section) and
`$HOME/local-ai/results/runs/*80346f-dsv41*`. Every number below is measured on this machine unless marked "estimate".

## Setup

- Model: ISTA DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder IQ2_XXS (6 shards, about 73 GB) plus the Engram table (IQ4_NL, 110.6 GB, read from disk on demand).
- Engine: `strata-dsv41`, the gfx906 (HIP/ROCm) port in `~/src/strata-dsv41-gfx906`; decode patches in the worktree `~/src/strata-dsv41-dec` (branch `dsv41-dec-80346f`).
- Hardware: 2x AMD MI50 32 GB (card `<pci-45>` behind a Gen3 x8 root port, `<pci-48>` behind Gen3 x16), Threadripper 1920X, 62 GiB RAM. The RTX 3070 drives the display only.
- Runtime: docker image `xxdoman/llama-mi50-rocm7.2:v5`, launcher `scripts/dsv41_run.sh`, every run under `run/gpu.lock`.
- Where the weights live (slim drafter loaded): dense weights 6.4 GB and 6,217 of 8,064 routed experts in VRAM (both cards full, under 600 MiB free each); the 1,847 coldest experts (15.9 GB) in RAM, computed by 12 CPU threads ("CPU lane").

## Two benchmarks

| Name | Prompt | Output | Used for |
|---|---|---|---|
| 64K | 65,008 tokens (`c64k`) | 256 tokens greedy | long-context prefill and decode |
| 4K | 3,945 tokens (`c4k`) | 256 tokens greedy | fast decode iteration, mid-size prefill |

"Pinned" means `--no-expert-cache`: expert placement is fixed for the run, which makes runs repeatable token for token.

## Where it started and where it is

| Benchmark | Start | Now | Config for "now" |
|---|---|---|---|
| 64K prefill | 148 tok/s (100 W) | 177.6 tok/s | 150 W |
| 64K decode | 16.8 tok/s without drafting, 29.4 with (100 W, Q8_0 drafter) | 35.2 tok/s | 150 W, IQ3_XXS drafter, baseline binary |
| 4K prefill | 94.2 tok/s | 119.7-120.8 tok/s | `--prefill-chunk 1024` |
| 4K decode | 24.8 tok/s | 32.3 tok/s | fast CPU lane + expert cache + graph capture |

SUPERSEDED 2026-11-13 by the 8122db continuation below: the 64K reruns are complete; neither integration nor cache showed a gain in one run each.

## Changes that helped, in the order they were found

### 1. DSpark speculative decoding: +75% decode, output identical
The DSpark drafter proposes up to 5 tokens a round; the main model verifies them in one pass.
- 64K, 100 W, pinned: 16.83 tok/s with the drafter loaded but never drafting, 29.36 / 29.43 tok/s drafting (two runs).
- All 256 tokens identical across both drafting runs and the no-draft control. Acceptance 185 of 227 drafts, 3.66 tokens a round.
- Switch: `--dspark on`.

### 2. Pinned placement makes runs repeatable
With the expert cache on, three repeats of the same config diverged from each other at tokens 33-109. With `--no-expert-cache` two repeats were identical. Use pinned runs for any A/B that compares tokens. Why cache moves change tokens is being audited by the original 80346f session (`results/dsv41-determinism-audit-80346f.md`, pending).

### 3. Power cap 100 W -> 150 W: +19.5% prefill, +10% decode
After the owner improved the cooling. 64K, pinned, Q8_0 drafter:
- 100 W: prefill 148.2, decode 29.4 tok/s, junction peak 65 C.
- 150 W: prefill 177.1, decode 32.3 tok/s, junction peak 80 C. Tokens the log shows are identical to the 100 W run.
- Six consecutive 64K runs at 150 W: peaks 78-80 C, no guard trip. Before the cooling change the fourth consecutive run tripped at 90 C.
- Later the blower was set to full speed (`mi50-fan-curve` stopped, PWM 255, about 3,480 RPM); short 4K runs then peaked at 61-63 C.

### 4. Slim drafter (IQ3_XXS, 5.95 GB instead of Q8_0, 8.5 GB): +9% decode at 64K
A smaller drafter leaves VRAM for about 230 more experts (CPU lane 2,073 -> 1,847 experts).
- Built by requantizing the drafter's experts (`run/dsv41-drafter-80346f/build.sh`), packed as `IQ2_XXS/maya-ds4-diq3` (`tools/dsv41/pack_gguf.py --drafter`, then the `dspark_*` geometry lines copied from the base pack).
- Short prompt, 256 tokens, 100 W, cache on: Q8_0 37.3, Q2_K 41.0, IQ3_XXS 41.6 tok/s. Acceptance per position 91-100%, not worse than Q8_0.
- 64K, 150 W, pinned: 35.24 tok/s (Q8_0: 32.27). Prefill unchanged (177.6).
- Not yet shown: token identity against a never-drafting run with this pack (the control was cancelled).

### 5. Fast CPU lane (AVX2 kernels for IQ1_M and IQ2_XS experts): +20.6% decode, output identical
The integration binary (`build-integ`, branch `dsv41-integ-80346f`) contains AVX2 row kernels for the expert formats that land on the CPU (`src/dsv41/ds4_iq_cpu.cpp`, notes in `CPU-IQ-80346f.md`). It had been built but never run on the GPUs.
- 4K, pinned, IQ3_XXS drafter, 150 W: baseline binary 24.81 tok/s, integration binary 29.92 tok/s.
- 256 of 256 tokens identical between the two binaries. Same CPU-lane pick count (6,140 of 77,445).
- Why it matters: the GPU pipeline waits in most layers for the CPU lane's answer. At 64K the old lane cost about 9.6 ms of a 31 ms token.

### 6. Smaller prefill chunks for mid-size prompts: +28% prefill at 4K
The engine reads prompts in chunks of 8,192 tokens and pipelines chunks across the two cards. A prompt that fits one chunk keeps one card idle at a time.
- 4K, pinned: default chunk 94.5 tok/s, `--prefill-chunk 1024` 120.8 tok/s.
- 64K: no gain (8192: 177.1, 4096: 174.1, 2048: 172.0 tok/s), so the chunk size should depend on prompt length, or accept about -3% at 64K.
- Caveat: the generated tokens differ from the 8,192-chunk run from token 21. Chunk size changes the numerics; quality impact not yet checked.

### 7. Expert cache + graph capture: +8% decode at 4K (combined run)
- Expert cache (the default without `--no-expert-cache`): moves hot experts into VRAM during the run. CPU-lane picks fell from 6,140 to 2,431 of about 78,000 (7.9% -> 3.1%).
- Graph capture: `ds4_decode_graph.hpp` only captured single-token steps in synchronous decode, so it never ran in practice (decode is async by default and DSpark rounds are multi-token). Patched in `~/src/strata-dsv41-dec`: `DS4_GRAPH=2` captures windows up to `kWin` rows with one graph per row count; `DS4_GRAPH_ASYNC=1` allows capture in the async path.
- 4K, all together (`DS4_GRAPH=2 DS4_GRAPH_ASYNC=1`, cache on, `--prefill-chunk 1024`): prefill 119.7, decode 32.31 tok/s.
- Runs that separate cache from graph capture: see "Sweep 3" below.

## Things tested that did not help

| Change | Result (64K, 150 W, pinned; baseline 177.1 / 32.3) |
|---|---|
| Device order `--gpus 1,0` (better-linked card first) | 177.2 / 32.1 tok/s |
| Pinned host expert copies `DS4_COPY_PIN=1` | 178.5 / 32.3 tok/s (within run-to-run spread) |
| `--prefill-chunk` 4096 / 2048 at 64K | 174.1 / 172.0 tok/s prefill |
| Graph capture as originally wired (`DS4_GRAPH=2`, sync only) | 29.97 vs 29.92 tok/s at 4K: never engaged |
| PCIe lane (`DS4_STREAM=1`) | from the code it serves MXFP4 experts only; this model's are IQ. Not run to completion |

- RTX 3070 as a prefill accelerator: study in `results/dsv41-3070-prefill-study-80346f.md`. Measured host<->3070 copies at 6.6 GB/s; moving one branch per layer would cost roughly 3-4 s of transfers per 8,192-token chunk (5-7% of today's chunk time) before any compute gain. Not built.
- llama.cpp flags from desk research (`-ub`, `-lm dio`, `--device`, HIP graphs build) do not apply: the llama.cpp-ds41 reference on this machine ran the short gate prompt at 3.0 tok/s prefill and 1.2 tok/s decode.
- `DS4_PROF=1` crashes the engine during the prompt (general protection fault), so there is no per-stage prefill profile.

## Sweep 3 (4K, 150 W, IQ3_XXS drafter, patched binary)

| Run | Prefill tok/s | Decode tok/s | CPU-lane picks |
|---|---|---|---|
| Baseline binary, pinned | 94.2 | 24.81 | 6,140 |
| Integration binary, pinned | 92.9 | 29.92 | 6,140 |
| All: graph capture + cache + chunk 1024 | 119.7 | 32.31 | 2,431 |
| Chunk 1024, pinned | 120.8 | 30.01 | 5,187 |
| Chunk 512, pinned | 131.5 | 30.98 | 4,917 |
| Graph capture only (`DS4_GRAPH=2 DS4_GRAPH_ASYNC=1`), pinned | 92.3 | 26.63 | 6,140 |
| Expert cache only | 88.9 | 32.06 | 3,369 |
| Look-ahead (`DS4_LOOKAHEAD=2`), pinned | 92.2 | 30.18 | 6,140 |

Rows 5-8 filled 2026-11-13 by OMP session 8122db (continuing 80346f) from `run/dsv41-dec3-80346f.console.log`. One run per config, so differences under about 1 tok/s are not separated from run-to-run spread.

What sweep 3 says (compare against "Integration binary, pinned", 29.92 tok/s):
- **Expert cache carries the section-7 gain**: cache alone 32.06 tok/s (+7.2%), the combined run 32.31.
- **Graph capture: no gain shown, probably a cost.** Alone, with the same placement and the same 6,140 CPU-lane picks as the reference, it was slower (26.63 tok/s, -11%; CPU-lane wait 14.1 ms a token instead of about 10.4). The combined run (32.31) cannot be compared with cache alone (32.06): the combined run also used 1,024-token chunks, which left more VRAM for experts (1,491 experts on the CPU lane instead of 1,866), so that placement gain may have hidden a graph-capture cost. Leave `DS4_GRAPH` unset. The clean run (cache + chunk 1024, no graph capture) is queued by 8122db.
- **Chunk size also changes placement**: CPU-lane experts were 1,826 at the default chunk, 1,451 at 1,024 and 1,424 at 512, so a smaller chunk helps 4K decode a little as well as prefill. At 64K it did not: decode was 32.27 (default), 31.24 (4096), 30.29 tok/s (2048) with the Q8_0 drafter.
- **Look-ahead**: 30.18 vs 29.92 tok/s, inside the spread. Not adopted.
- **Prefill chunk 512**: 131.5 tok/s on the 3.9K prompt (1024: 120.8, default: 94.2), decode 30.98. Same caveat as section 6: tokens differ from the default-chunk run.

## Service

- Unit `~/.config/systemd/user/strata-dsv41.service` (installed, not enabled): `serve.server` from the dsv41 tree under the strata-0.2.12 venv, wrapper `$HOME/local-ai/dsv41/wrapper.sh`, config `$HOME/local-ai/dsv41/strata-dsv41.json`, OpenAI-compatible on `127.0.0.1:8080`, loads in about 80 s.
- Soak 1 (9.2 min, 100 W, IQ3_XXS drafter, baseline binary, 5 requests of a fresh 7.9K-token prompt + 384 tokens): prefill 84.8 tok/s, decode 25.1 tok/s token-weighted, junction peak 55 C, no trip.
- The service still runs the baseline binary and settings; it has not been switched to the changes in sections 5-7.

## Quality evidence so far

- Short-prompt logits gate against llama.cpp-ds41 (from the earlier session): top-1 agreement 0.984, mean KL 0.0018, greedy 57 of 64 tokens identical.
- Token identity checks listed above (DSpark at 64K, fast CPU lane at 4K).
- Service test request returned a correct Fibonacci function; five soak answers coherent.
- Not done: the 4K gate against the reference (settings now known: `NCPU_MOE=20 ... ref --tensor-split 3,1`), slim-drafter exactness at 64K, chunk-size effect on quality.

## Safety notes

- `scripts/guard.py` does not kill `strata-dsv41` or stop `strata-dsv41.service` on a trip (the name is not in `LLAMA_PROCS`; the 04:36 CET trip logged "killed [none]"). A patch for review is in `run/guard-patch-80346f/`. Benchmark scripts carry their own stop at junction 88 C; the service does not.
- The NVIDIA display driver hung at about 09:30 CET (`nvidia-modeset` blocked, `nvidia-smi` does not return). Cause not established.

## How to reproduce the current best 4K run

```
cd $HOME/local-ai
PROMPT=c4k N=256 REPEATS=1 DSPARK=on \
PACK=$MNT/coding/models/dsv41-flash-1017-coder/IQ2_XXS/maya-ds4-diq3 \
BIN_DIR=$HOME/src/strata-dsv41-dec/build-integ \
DS4_GRAPH=2 DS4_GRAPH_ASYNC=1 \
BASELINE=20261113T0723Z-80346f-dsv41-bench-c64k-n256-pin-on-a-r1 \
scripts/dsv41_run.sh bench --prefill-chunk 1024
```
That bare command has no thermal stop of its own, and the guard does not kill this engine. Until `guard.py` is patched, run
benchmarks through a script that carries the stop, as the sweeps did: `run/dsv41-dec3-80346f.sh` is the template (a background
loop that, at junction >= 88 C or when `run/TRIPPED` appears, removes the `dsv41-80346f-*` containers and sets both caps to 100 W).
Edit its `run1` lines to choose the configs.

Build of the patched binary: `run/dsv41-build-80346f/build-dec.sh` (builder image `strata-gfx906-builder`, incremental, about 5 minutes).

## 8122db closeout — user parked tuning at ~35 tok/s (2026-11-13)

User requested stop and handoff, not further tuning or deployment. Retained measured reference: `20261113T0916Z-80346f-dsv41-bench-c64k-n256-pin-diq3-on-r1`: 177.6 prefill / 35.24 decode tok/s, baseline `~/src/strata-dsv41-gfx906/build-dsv41`, IQ3_XXS drafter pack `maya-ds4-diq3`, DSpark on, `--no-expert-cache`, default chunk, 150 W. This is a benchmark reference, NOT a verified 35 tok/s deployed service.

| Run ID | Prefill | Decode | Verdict |
|---|---:|---:|---|
| `20261113T0955Z-80346f-dsv41-bench-c64k-n256-8122db-integ-pin-r1` | 178.50 | 34.55 | No demonstrated gain; one run |
| `20261113T1002Z-80346f-dsv41-bench-c64k-n256-8122db-integ-cache-r1` | 177.77 | 33.64 | No demonstrated cache gain; one run |

Peaks reported by the sweep monitor: 76/77 C, no thermal trip. Single runs do not establish statistical equivalence or a noise bound. At equal 150 W the earlier slim-drafter change was 32.27→35.24 decode; 148→177 prefill was primarily 100→150 W, not software.

Safety caveat: card 45 UMC corrected errors increased during this session (345 at one observation, 352 later, 353 at closeout inspection); UE=0 and card48 CE=0. Cause unresolved. Do not call this sustained-stability validation or dismiss it as quantization noise. Resolve before more load. Guard still does not stop this engine; patch not applied. Service remains inactive/disabled; the untested integration-binary override was removed, restoring prior config semantics (wrapper default 100 W, cache enabled).

The queued clean 4K cache+1024 run was stopped on user closeout; inspect its final artifact rather than assume a complete measurement. Quick 1K harness, quality4 and soak2 scripts are staged only; no Ultron stack, saved-slot acceleration, 150 W service soak or new quality gate was completed.

Correction to ceiling discussion: the ~108 tok/s estimate in the earlier placement model is not a validated ceiling for this exact deployment. The `head wait` metric includes synchronization and is not proof that the output head itself costs 22 ms; CPU/GPU timings may overlap. Next session should first establish timer semantics and a workload-specific roofline, then test saved-context equivalence before using slots to shorten 64K experiments. Handoff: `~/.omp/handoffs/2026-11-13-8122db-dsv41.md`.

## 8122db research follow-up — why 35 is not comparable with 108 (2026-11-13)

User authorized renewed research, not new GPU load. Four bounded Luna agents independently audited timing, kernels, placement and speculation; main verified key source ranges, raw outputs and public primary sources. No engine changes or benchmarks in this phase.

### Confirmed corrections
- The 108 tok/s figure is layout d-fit in `results/dsv41-placement-model-80346f.md:147-171,209-214`: tensor parallel efficiency 2, every weight resident after roughly 7.2 GB trimming, no DSpark, assumed collective costs. Arithmetic 1000/(7.62/1458*1000+3.2+0.8)=108.39. It is NOT the ceiling of today's layer-split, CPU-expert, slim-drafter setup. Aggregate bandwidth of two cards does not become single-token bandwidth when layers execute dependently.
- Earlier additive timing explanation is withdrawn. `~/src/strata-dsv41-dec/src/dsv41/ds4_model.cu:13878-13894` times layer submission and a final stream synchronization; `head_ms` is queue drain, not isolated output-head compute. CPU work overlaps GPU work. `ds4_main.cpp:2804-2816` normalizes by processed model rows; verify submits n+1 rows (`ds4_model.cu:11709-11720`), including rejected drafts. These timers cannot be summed as accepted-token latency.
- Current CPU sources compare byte-identical across the two trees (`ds4_iq_cpu.cpp`, `ds4_gguf_cpu.cpp`, cmp=0). Baseline binary mtime precedes current CPU source mtime, so current source equality does not prove binaries use equal kernels. Build/object provenance is necessary before attributing the old 4K difference to a specific patch.
- Raw format benchmark explicitly says attention/shared coverage omitted (`results/runs/20261113T0138Z-80346f-dsv41-fmtbench-experts/output.log:1-2`). Its expert timings do NOT establish dense projection bottlenecks, nor uniquely distinguish launch overhead from dequantization/occupancy.

### Concrete candidates, not measured gains
1. Dense projections and verify-path kernels: batching exists, but projection/norm/attention/MoE stages remain separate. Measure real dense shapes at the actual verify row counts, not only isolated expert shapes.
2. CPU/GPU routing boundary: host routing, D2H IDs/activations, CPU expert work and event waits may serialize the critical path. Cache lowers CPU picks but did not improve the one 64K run; pick reduction is not equivalent to latency reduction. Trace overlap before further placement changes.
3. Speculation economics: measure draft time, verify time, rollback time and accepted outputs separately. High conditional acceptance alone is insufficient. Cumulative confidence is off by default outside gfx12 (`ds4_main.cpp:233-244`); changing it is a hypothesis for gfx906.
4. Graph eligibility differs between baseline-source and decoder trees; neither flag presence nor partial capture implies whole-token graph execution. Prior graph-only run was slower, so no blanket graph recommendation.
5. Split attention is opt-in and tightly gated, while full five-draft verification uses six rows. `ds4_kernels.cu:2610-2646` has separate unpack/attention fallback and warns about numerical changes. Verify actual dispatch coverage before enabling or extending it.

### Community comparison (primary sources re-read; external, not our measurements)
- Q1217/Q1220 reuse: https://github.com/lxe/dsx and https://github.com/lxe/dsx/blob/main/FINDINGS-AMD.md . The 41 tok/s two-3090 headline uses expert deferral (changes computation), optional FP8 projections and a 120-token run after 300 tokens. Not a matched 64K quality comparison. MI325X's ~114 tok/s uses gfx942, enormous resident HBM and different precision. Its useful lessons are per-stage profiling, grouped verification and reducing redundant routing/activation work, not copied speed expectations. That report also found graph replay did not accelerate its GPU-bound verification pass.
- Q1214 reuse: https://github.com/julianmb/ds4fa . Register codebooks, integer dot products and reuse across verify columns are useful techniques to audit; its 32 tok/s result is V4-0731 on gfx1151 unified memory, not this model/card/precision. Wave32 kernels are not drop-in gfx906 code.
- Q1221 reuse: https://github.com/lxe/dsx/blob/main/docs/placement.md . Adaptive placement has RAM-backing and PCIe costs; published role assignment and deferral differ from our layer split. These sources were reread to check applicability/benchmark conditions, not to redo the engine survey. No public query contained private context.

### Highest-information next steps
First resolve growing corrected-memory errors and engine guard coverage; no load before that. Then establish a verified build identity and add non-overlapping metrics: wall milliseconds per accepted output, draft/verify/commit costs, stream-local GPU events for dense/attention/MoE, CPU exposed wait and cross-device handoff. Old DS4_PROF prompt crash must not be blindly repeated.
For faster iteration at REAL 64K depth, validate saved-session cold-versus-restored logits/output with unchanged binary, pack, placement and chunk first. Slot identity currently uses version/geometry/file sizes, not content hashes (`ds4_model.cu:8020-8038`), so a cache hit does not prove experimental validity. Use per-configuration cache namespaces; count restored runs as warm decode, never cold prefill.
Conclusion: substantial optimization opportunities remain plausible, but neither the exact limiting stage nor an attainable numeric ceiling has been established. Instrumentation and a valid matched roofline precede another all-switches optimization stack.

## 8122db measurement preflight — BLOCKED (2026-11-13 10:25 UTC)

User requested actual bottleneck measurement with cheaper agents. Two Luna agents reviewed profiling eligibility and the safety gate. No model load or GPU profiler was run; there is no new bottleneck measurement.

- Live preflight: only searxng container; both GPUs nearly idle, junction 27/28 C, cap150 W; guard, vrmem1-watch and CoolerControl active with fresh heartbeat. No TRIPPED/NO-GPU-STOP file. Card45 UMC CE353/UE0, card48 CE0/UE0; GFX errors0 and bad-page lists empty. Idle readings do not establish load stability.
- Kernel journal confirms corrected-error increases during prior load: 343 at11:00:44 CET,344 at11:01:03,345 at11:01:58,347 at11:05:59,348 at11:06:18,349 at11:07:13,350 at11:07:31,352 at11:09:18,353 at11:12:28. Read via journalctl -k; no new load used to reproduce. Cause unresolved; not proof of damage or numerical corruption, but blocks an unchecked performance run.
- Offline mocked subprocess exercise of active guard: GUARD_ENGINE_TARGETED=False and GUARD_SERVICE_TARGETED=False. Four isolated existing KillLlamaTest/TripTest regressions pass, but do not establish missing engine coverage. Staged guard.py.new passes a mocked DeepSeek PID-target and service-target check; NOT deployed and no live kill/service calls.
- Source-confirmed profiling caveat: ds4_model.cu:1744 enables profiling only when DS4_PROF exists; :13463 enables prompt events unless DS4_PROF_SYNC also exists. DS4_PROF alone repeats the problematic prompt-event path; DS4_PROF_SYNC alone does not enable profiling. Together they skip prompt events and synchronize every T1 stage (:1812-1819), distorting overlap. T>1 verification is omitted by :13876. This is not a valid low-overhead profile of the 35tok/s speculative path.
- Next prerequisite: approval to deploy the reviewed engine/service guard fix, plus investigation/disposition of CE growth before load. Then add decode-only event instrumentation covering T1 and verify windows, preserve event device ownership and completion before reuse, and separately report accepted-token wall time. Do not infer the real critical path from the sync profiler or silently substitute no-draft timing for the requested speculative workload.

### Further offline preparation (same session; no load)
- Kernel history shows CE growth predates this continuation: card45 CE26 at2026-11-12 22:19:37 CET,56 at22:53:37,239 at2026-11-13 04:37:01. The later343→353 increments are not a newly invented baseline; both current mclk tables top out at1000MHz, but this alone cannot resolve historical cause.
- Concrete source defect: `ds4_model.cu:1869` declares `sample_ms[6]`, :1899 indexes `sample_ms[m.stage]`, while prompt markers :11902,:12068,:12080,:12091,:12143 emit stages6–10. This is an out-of-bounds hazard in the inspected source; it is a plausible, NOT proven, cause of the historical profiler crash (binary/source provenance differs).
- Luna offline implementation attempt did NOT produce a patch or test script. `run/dsv41-profile-8122db/BLOCKER.md` records its concerns: cross-device completion and verify-window lifecycle must be established, counters must be distinct, and dirty source preserved. Main's earlier statement that a staged instrumentation patch would exclude prompt events was a plan, not completed implementation.
- Instrumentation remains unimplemented/unverified; no benchmark restarted, no guard deployment, no hardware changes. Approval request for guard fix/RAS investigation remains pending.

### Recovered measured bottleneck: target verification forward (~85% of decode)
Existing raw output contains `dspark:` embedded mid-line among stdout token IDs. Searching only `^dspark:` missed it. All below are recorded past measurements, not new load:

| Run (full IDs above) | Decode wall ms | Verify forward ms | Share of wall |
|---|---:|---:|---:|
| 0916Z baseline pin-diq3-on | 7237 | 6140.3 | 84.85% |
| 0955Z integration pinned | 7380 | 6279.5 | 85.09% |
| 1002Z integration cache | 7581 | 6417.2 | 84.65% |

Sources: each run's output.log:13 (speculation timing) and :16 (decode wall). `ds4_model.cu:11718-11720` brackets the verification forward; unlike head_ms normalization, this is an aggregate wall duration comparable with decode wall time. This identifies the broad stage, NOT its internal hardware bottleneck: forward includes CPU/GPU expert work, attention, transfers and waits. It excludes later sampling/rollback work. Do not label the85% pure GPU arithmetic. `ds4_main.cpp:2794` prints a hardcoded zero windows, so that field is invalid; acceptance/round counts are separate.
The remaining time is1096.7/1100.5/1163.8ms respectively. Even eliminating all work outside verification would at most provide about1.18x under this fixed-workload decomposition; this is an Amdahl-style bound, not an attainable improvement. Next measurements should subdivide verification, not optimize already-small peripheral costs blindly.

### Offline collector preparation (not engine integration)
Luna delivered `run/dsv41-profile-8122db/decode_profile_collector.hpp` and `_test.cpp`; main reviewed and added rejection of handles already owned by pending windows. Host build with `c++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined` and fake-backend execution passed after that edit. Tests cover per-device intervals, deferred completion, once-only totals, invalid stages/handles, persistent query errors, elapsed errors and bounded queues. No HIP code or GPU workload ran.
This is a tested offline component only: engine integration, event production/cleanup lifecycle, actual decode boundary, bounded thermal/RAS runner and real runtime overhead remain unvalidated. No unified engine patch was delivered; source SHA256s unchanged. Do not deploy or call this a working profiler. Live profiling remains blocked by the safety prerequisites above; the85% verification share is recovered existing measurement, not a new profiling run.

### Offline integration delivered — supersedes component-only status above
A Sonnet low-cost implementation agent delivered `run/dsv41-profile-8122db/decode-profile-cli.patch`, baseline/staged snapshots, `INTEGRATION.md` and `check_integration_contract.py`. Patch is UNAPPLIED. Main confirmed all3 baseline source files still match, git apply --check passes, and source-contract check passes. Existing engine files/binaries unchanged.
New flag DS4_DECODE_PROFILE=1 enables CLI-only capture after prompt completion, with ordinary/verify windows and processed rows separately counted. Device-local events are queried before timing/reuse, retained if incomplete, bounded in count, and invalid stages rejected. No added stage synchronization; shutdown drains at teardown only. Timings are non-additive; head/drafter not separately instrumented.
Main compiled the actual staged session adapter against a fake CUDA runtime using C++17, -Wall -Wextra -Werror, address/undefined sanitizers. `<session>.cpp` passed: default-off and prompt exclusion, T1/T6 accounting, device-local pairing, once-only reporting, no end drain of pending samples, rejection of stage6, and safe teardown. Log `session-adapter-test.log` includes ADAPTER_OFFLINE_LIFECYCLE_PASS. This is NOT HIP runtime or full engine compilation.
Also added/tested offline-only `profile_safety.py` with4 unittest cases covering complete telemetry, each temperature boundary, missing/invalid telemetry, CE changes/resets, cap drift, hidden-VR threshold, stale guard/samples, stopped safety services, blower floor and360s load deadline. It is decision logic only, not a deployed stopping runner.
Remaining: full HIP build, real event/runtime parity and overhead checks, live runner stop-path verification, and GPU trace after guard/RAS prerequisites. No actual inner-stage bottleneck measured yet; recovered verification share remains the best measured broad-stage evidence.

## Guard repair and memory-error investigation — 2026-11-13 10:52 UTC
User explicitly authorized guard repair and memory-error investigation. SUPERSEDES earlier guard-gap statements: scripts/guard.py now targets strata-dsv41 and stops strata-coder, strata-dsv41 and strata-flash-next user supervisors. No thermal/clock/power thresholds changed. Updated stale docstring and low-tach test duration to the already-existing6s dwell (was a3s test against6s implementation).
All22 guard tests pass, including harmless child-process DeepSeek-name kill with bystander protection and mocked supervisor command coverage; log run/guard-repair-8122db-tests.log. Restarted mi50-guard at11:52:35 CET, PID512457, active, NRestarts0; fresh heartbeat1s old and startup logs discover both cards. Root user-manager route successfully reads all3 supervisors as loaded/inactive. No live thermal trip was triggered, no latch cleared, no inference launched.
Memory investigation with Luna and main verification: UMC corrected errors are isolated in current counters to card45 (CE353,UE0); card48 CE/UE0, both GFX0, both bad-page lists empty. Kernel report history26 at22:19CET and56 at22:53 onNov12 predates the documented1050/1100MHz experiments; GPU_RUNS records CE56 unchanged immediately after those short tests. A later239 report at04:37CET occurred during the interval when1100MHz had been configured, but timestamps are reporting times and do not prove the clock caused those errors. STATUS records the08:30CET revert to1000. CE343→353 reported11:00–11:12CET during subsequent150W runs, so the prior overclock alone is not an adequate explanation.
Current tables top at1000MHz; idle350MHz. CE stayed353 between10:24 and10:52UTC read-only snapshots (~28min idle). This establishes no observed idle increase in that interval, NOT load stability. HBM/board marginality, temperature/power sensitivity, or driver/reporting issues remain hypotheses. No physical damage or model numerical corruption is proven; corrected errors are not the same as uncorrectable errors. The memory issue is NOT fixed or root-caused.
Next discriminating work requires a separately bounded diagnostic with first-new-error stop, or a planned reboot/physical card-isolation check; do not silently restart the performance sweep. No clock/voltage/firmware/fan settings changed, no reset/reboot or GPU stress used in this investigation.

### Further authorized diagnosis, 11:07–11:15 UTC — memory cause still unresolved
- Correction: reboot is NOT required to observe counter deltas;353 is a valid diagnostic baseline. Main/cheapSonnet prepared exact-BDF HIP memory patterns (256MiB,15s,max30s supervisor), first-new-RAS stop,7 offline supervisor tests and a GPU-free build. Files: run/mi50-memory-8122db/. Added exact mi50-memcheck process to guard;23 guard tests pass. No clocks/caps/firmware changed.
- Recorded attempts: `20261113T1107Z-8122db-memory-control48` failed before patterns because runtime image HIP_VISIBLE_DEVICES=0 hid card48; launcher corrected to expose0,1 while binary still selects exactBDF. `20261113T1108Z-8122db-memory-control48-r2` refused before launch because hiddenVR sample17s old. No ECC deltas in either.
- Confirmed separate safety defect: vrmem1_watch.py used global @last sampling throttle across two hwmgr devices. A bounded read-only probe observed raw26 and91; Python rejects26, so its globally throttled samples could starve91 and leave old output. Restart alone did not fix freshness (22–47s stale). Fixed per-hwmgr throttle, per-device consecutive-high counts and recent3s maximum aggregation; unchanged40..250 plausibility/128raw cutoff/3samples. This does NOT calibrate the low-reading second sensor or prove full sensor equivalence. Backup run/vrmem1_watch.before-8122db.py.4 new pure watcher tests pass; live no-load8s test observed8updates,maxage0.2s (`run/mi50-memory-8122db/watcher-freshness.json`). Watcher restarted with repaired guard import.
- `20261113T1113Z-8122db-memory-control48-r3`: preflight passed, but diagnostic exited139 without completed-pass output. Kernel shows CPU segfault at address8 inside libamdhip64.so.7.2.70200. Container removed and lockfree verified; CE353/0,UE0 unchanged. Control failure means card45 was NOT tested; no retry. This is INCONCLUSIVE, not a memory-test pass or proof of defective GPU.
- Runtime library preserved as run/mi50-memory-8122db/libamdhip64.runtime.so for offline inspection. Symbolization is stripped and nearest exported symbol is misleading; no exact failing API or cause established. No core artifact found; coredumpctl unavailable. Diagnostic runtime/container compatibility requires debugging before further load.
- Existing CSV at CE report times shows card45 cap150W,busy100%,junction69–75C,HBM52–56C,blower3461–3479RPM; instantaneous mclk800MHz (guard nearby samples1000or800). Sampled VR_GFX44–55,VR_SOC42–53,VR_MEM33–36. These readings do not establish overheating; timestamps may batch errors and unexported/internal conditions remain unknown.
- RAS interface semantics reference: https://docs.kernel.org/gpu/amdgpu/ras.html (read-only counter/badpage interfaces; no reset, injection or RAS-disable operations performed). GPU ownership released to peer98c4fb with full failure/safety notice. Memory root cause remains open; next step is offline diagnosis of the test runtime crash, not another unguarded performance sweep.

### CPU-only launcher repair after user's no-GPU instruction
User explicitly restricted8122db to diagnostics/fixes and assigned GPU tests to the other session. No GPU tests since that instruction; own diagnostic process/container absence verified, peer98c4fb notified.
Found concrete container defect: readonly rootfs without writable/tmp. Reproduced EROFS with mktemp in a runc container WITHOUT GPU devices; added bounded128MiB tmpfs/tmp and TMPDIR/HOME=/tmp to diagnostic launcher, preserving readonlyroot/networknone/capdrop and exactBDF/RAS-stop policy. Seven mocked launcher tests and a no-GPU scratch-write check pass.
Q1400 primary reference https://github.com/ROCm/rocm-systems/issues/13831 explains COMGR scratch requirements, but concerns a different runtime/card. The139 crash cause and original memory-error cause remain UNPROVEN. Candidate fix sent to98c4fb; only that session may perform requested GPU validation.

## 8122db offline optimization candidate — 2026-11-13 (no GPU; nothing below is measured on the card)

User instruction: this session finds and implements optimizations offline with Fable and Opus subagents; the GPU, tests and hardware belong to the other session. No inference, service, cap, clock or fan action was taken. Everything is in `~/code/dsv41-offline-8122db`; hand-off file `HANDOFF.md` there; the engine tree `~/src/strata-dsv41-dec` is unchanged (per-file hashes compared after the last build).

**Who said what.** The first two agents fell back to `gpt-6.1-sol` after an errored first Claude request (the user noticed; transcripts confirm). Their output is labelled Sol below. The relaunched agents ran on `claude-fable-5-1` (76 requests) and `claude-opus-5-5` (95 requests) with no fallback. Main checked each implemented item in source.

### Where the verify time goes (inference from existing logs, not a profile)
- Opus, from run `0916Z` pin-diq3-on: 59 verify windows averaging 4.71 rows and about 104 ms each (6,140 ms), 10 single-token steps (about 0.45 s), drafting 616 ms.
- Opus: the CPU expert lane is busy 2.11 s, 29 % of the 64K decode. In the matched 4K pair `0927Z dec-base-r1` / `0929Z dec-integ-r1` (same tokens, same 6,140 CPU picks) the lane saving (about 1.8 s) equals the total saving (1.76 s), so lane time appears to carry almost 1:1 into wall time. Single runs from two binaries: evidence, not proof.
- Opus: allocations, transfers, syncs and repeated work in the verify path add up to at most about 2–2.5 ms of a 104 ms window. Coordination is not where the time is.
- Fable and Opus, from `20261113T0138Z-80346f-dsv41-fmtbench-experts`: cost per call jumps above 4 columns (Q5_K 37.2 → 71.8 µs from 4 to 8 columns, IQ2_XXS 35.0 → 61.4), also for Q8_0, which already has an 8-column kernel. Most verify windows, the drafter's 5 rows and the head passes are in that range.
- Fable: the earlier graph run was slower because `ds4_decode_graph.hpp` re-captures on every call and never replays; it says nothing about graph replay. Fable also estimates a marginal verify row at about 17–20 ms, which puts the fifth draft near break-even; main did not re-derive this.

### Ranked opportunities (bounds are upper bounds scaled from existing measurements, not forecasts)
| # | Opportunity | Bound | State |
|---|---|---|---|
| 1 | Measure how long the device waits for the CPU lane in verify windows (decides lane work vs kernel work) | none; it is the deciding measurement | Implemented in the profiler (stage 8); needs one GPU run |
| 2 | GEMV for 5–8 columns: two weight rows a warp, activations loaded once (`DS4_MV_R=2`, Opus) | ≤ about 7–9 % of decode | Implemented, compiles, host index model passes; bit identity and speed unmeasured |
| 3 | 8-column GEMV instantiation (`DS4_MV_NC8=1`, Fable and Sol) | Fable's model: 3–14 % of decode; Opus notes the Q8_0 path has this already and still jumps | Implemented, compiles; unmeasured |
| 4 | CPU lane exposure: placement, lane kernels | up to the lane's 29 % share, only as far as #1 shows it exposed | Not started; placement changes are not exact (changed tokens before) |
| 5 | Re-tune draft length / confidence after #2–#3 | unknown | No code; GPU sweep |
| 6 | Skip repeated selected-row unpack across layers (`DS4_ATTN_REUSE=1`, Sol lead, main verified the unconditional unpack at `ds4_kernels.cu:2633`) | small: Opus did not list it among measurable waste | Implemented, rule host-tested; unmeasured |
| 7 | Engram projection on a side stream (Opus) | ≤ about 1–1.7 % | Not implemented: new VRAM buffers may shift placement; gain depends on HIP hardware queues |

### Defects found and fixed in the candidate
- The staged profiler recorded no stage 3/4 in multi-row windows (`win_experts` is one fused call) and summed ordinary and verify windows into one array. Its `gate_up`/`cpu_wait` figures would have come only from single-token steps. Found independently by both Sol runs, Fable and Opus; main confirmed in source. Now: separate totals per window kind, grouped-path stages 6–9 with the lane wait on its own, legacy stages limited to 0–5.
- Profiler collection ran twice per window inside the timed forward (Fable); now only when ≥4 windows are pending, with its host time printed.
- Profiler teardown called a device synchronize after the CPU service had stopped (Opus, Sol); now bounded polling.
- Legacy `DS4_PROF`: `sample_ms[6]` indexed by prompt stages 6–10 (`ds4_model.cu:1869/1899` in the base). Now 16 entries with a bounds check. This is the plausible cause of the old profiler crash; still not proven against the old binary.

### Verification actually run
- Five host tests with `-Wall -Wextra -Werror`, address and undefined sanitizers, all passing on the final source: `collector_test`, `<session>`, `labels_test`, `attn_prep_test`, `mv_rows_model_test` (in `offline-tests/`).
- gfx906 HIP Release build in `strata-gfx906-builder` with `--network none` and no GPU devices: `build-offline/strata-dsv41` sha256 `8e872261142f4fb17095cd91171689169c63db4c3f568e350cdd80022c140df5`.
- `candidate-8122db.patch` sha256 `601723e34ee0a5278026eb84875fec0d4744afab12443c1050ca8762fb99c531`: `git apply --check -p1` on a clean copy of the base, then a recursive diff against the candidate: identical.
- Not run: any GPU, HIP runtime, parity, overhead or speed check. The 35.24 tok/s reference binary and config are untouched.

### Final user-requested global test — 2026-11-13 13:05Z
One64K/256 run with DS4_MV_R=2+DS4_ATTN_REUSE=1 completed35.84decode/175.86prefilltok/s (run20261113T1258Z-8122db-dsv41-bench-c64k-n256-fc-global-r1). Token IDs equal0955Z, but this is not a controlled base/candidate pair or a repeated gain: +1.7% over retained35.24 reference is only a single-run cross-binary observation. CE45 rose359->367,UE0,card48CE0; junction peaked75C,blower100% underload. Hardware stability remains unresolved. Tests stopped as requested after the one global run, VRAM unloaded and lockfree verified. Prior expectation of high30s is not demonstrated; measured endpoint is35.84tok/s.

### CPU/RAM tuning reports personally researched by main — 2026-11-13 (Q1401–Q1404)
No BIOS, RAM timings, CPU clocks, governor or huge-page reservation changed. User requested public examples, not another unsupported prediction.

| Recipe someone actually used | Their observed result | Rig/workload and limitation |
|---|---|---|
| Enable the RAM's XMP profile | Command-R generation 1.85 → 2.19 tok/s (+18.4%) | i3-12100F, Q5_K_M, 12 layers GPU offloaded. First-person: https://www.reddit.com/r/LocalLLaMA/comments/1c71e6h/psa_if_you_run_inference_on_the_cpu_make_sure/ . Not a Zen1 measurement, no guarantee mixed DIMMs support the same profile |
| Use optimized AVX2-compatible CPU kernels | GPT-OSS20B TG128 14.30 → 18.05 tok/s (+26.2%); PP512 56.82 → 91.91 (+61.8%) | Threadripper1950X capped3.6GHz,94GB, vanilla vs ik_llama, no NUMA for decode comparison. https://nikro.me/articles/professional/cpu-only-llm-inference/ . Same generation CPU as ours, different model/engine; our lane already has custom kernels. The 92tok/s headline is prefill, NOT decode |
| Separate the spinning CPU-expert coordinator from the GPU launcher's physical core | Hybrid DeepSeek12.5 → 20.3tok/s (+62.4%) | i7-12700K,128GBDDR4,two3090s,dsx. https://github.com/lxe/dsx/blob/main/FINDINGS.md section5. A real contention fix, not a generic gain for more affinity |
| Hugepage-backed host expert/staging arena | H2D13.5 → 24.6GB/s;3Kprefill426 → 529tok/s (+24.2%) | Same dsxrig,section8d above. Streamingprompt/PCIe gain; no demonstrated decodegain, and ourGen3linkceilings differ |
| Pin threads/memory sensibly rather than maximizing threadcount | Zen1vanilla14.30 → 15.55tok/s (+8.7%) withpinning, but ik build18.05 → 17.03 (−5.7%) | Same1950Xarticle. dsxphysicalcore-onlypinning was1–2% slower than7Pcores+SMT. Need workload-specific sweep; no blanket SMT-off prescription |
| Avoid cross-socket memory traffic | DeepSeek671BQ8 roughly4 → 6tok/s ononeEPYC9654socket vsboth | https://github.com/ggml-org/llama.cpp/discussions/11765#discussioncomment-12219486 . Anecdotal; this host reportsoneNUMAnode, so not directlyapplicable |

Local read-only check: all FOUR memory channels populated evenly at16GB/channel (A16,B16,C8+8,D8+8). SixDIMMsare notsixchannelsand do not prove missingchannel bandwidth. Firmware reports RAM speed Unknown, so neither XMP enabled nor disabled is established. THP=madvise, reservedhugepages0. Firstnextsteps if later authorized: verify actual DRAMrate/timings; profile launch/coordinatorcorecontention; CPUexpertthreadcount/SMT sweep; hugepages specifically for streamingprefill. Do not re-enable ISAfeatures unavailableonZen1(AVX512,VNNI). Public primary developer graphs support RAMfrequencydependence: https://johannesgaessler.github.io/llamacpp_performance . No claim that any external percentage multiplies our35.84tok/s.

### Fastest measured candidate added to OMP Local — 2026-11-13, 8122db
User explicitly requested adding the fastest DeepSeek to the existing Local provider. `Local/deepseek-v4.1-flash-coder` now points at `http://127.0.0.1:8081/v1`,64Kcontext/16384maxoutput. All three prior Local model objects are unchanged (nativecatalogbefore/aftercomparison). Model uses binary8e872261 and `DS4_MV_R=2 DS4_ATTN_REUSE=1 DS4_X=0 --no-expert-cache`, the single35.84tok/s64Kconfiguration. That speed is not guaranteed for arbitrary APIprompts.
Service `strata-dsv41.service` is running and intentionally resident, holding `run/gpu.lock`. It is not enabled at boot. Start/stop with `systemctl --user start|stop strata-dsv41`. Serverconfig `dsv41/strata-dsv41.json`; wrapper `dsv41/wrapper.sh` now validates existing150W/guard/fan/watch/VRAM/UE, makes no cap/clock/fan writes, refuses to replace unknowncontainers, and cleans up by immutablecontainerID. Sessioncache persists under `~/code/dsv41-offline-8122db/state/slots`. Peer70c381 released before load and was told about residentownership; endpoint8080andothermodelsunchanged.
Actual tests passed: loopback plain response, SSEstream, parsedaddtoolcall(2,3), tool-resultcontinuation; actual OMP SDK Localtransport returnedLOCAL_DEEPSEEK_READY; actual OMP CLI via `scripts/dsv41-omp.sh` returnedLOCAL_DEEPSEEK_READY (exit0). Logs `run/deepseek-local-api-check-8122db.log`, `run/deepseek-local-check-8122db.json`, `run/deepseek-omp-smoke-8122db.log`, `run/deepseek-omp-coding-smoke-8122db.log`. RecorderID in `run/local-dsv41-run-id-8122db`.
Practicalcontextlimit: normalOMPCLIattaches198MCPschemas evenwith`--no-tools`,making~101Kprompttokens (~89Kwithexistinglocal-leanhook);64Krejectsitwithouttruncation. Globaltools/ruleswerenotchanged. Explicitopt-inlauncher `scripts/dsv41-omp.sh` loads `dsv41/omp-coding-tools.ts` and notifiesthatthissessionuses8codingtools(read,bash,edit,write,grep,glob,web_search,ask),notMCP. Scopeunitcheckconfirmedothermodelsuntouched;actualCLIpassedwithnormalusercontext/rules. To retainall198MCPtools,needanothercontextconfigurationratherthanclaimingthis64Ksetupfits.
Hardwarewarning remains: card45CE367atstartupandgrewaftershortchecks,UE0/card48CE0;notstabilityvalidated. NoRAM/BIOS/timings/CPUgovernor/voltageschanged.

### Full native context requested — 2026-11-13, 8122db — BLOCKED by new RAS errors
Supersedes the preceding64Kconfiguration and eight-tool launcher instructions. Installed `ds4.txt` explicitly declares `max_position_embeddings1048576`, RoPEoriginal65536/factor16. Set server `--max-context1048576` and existing OMP Local model `contextWindow1048576`; all other provider/model settings preserved. `scripts/dsv41-omp.sh` now launches ordinaryOMP without the eight-tool extension, MCP suppression or context/policy removal.
Recorded run `20261113T1422Z-8122db-dsv41-full-context`: engine successfully loaded1,048,576context; caches0.58/0.54GB,CPUexperts17.1GB. OrdinaryOMP request started but did NOT finish: monitoring caught card45UMCCE370→412 at116.21s,UE0/card48CE0, no badpages/eventchange. Stop attempted immediately. Crucial cancellation defect: hostservice becameinactive and releasedgpu.lock while Dockerengine kept running; CEthen1528. Exact-ID emergencyinspection subsequently foundenginealreadyexited0; noKILLwasactuallyneededatthatpoint. Removed verified exitedcontainer. Final VRAM21204992/21184512bytes,card45CE1528/UE0,card48CE0/UE0;onlysearxngrunning,lockfree. No blind GPUretry.
Fixed cancellation at actual serviceboundary: wrapper labels container `local-ai.service=strata-dsv41`; unit ExecStop runs `dsv41/stop.py` to refuse unownedcontainers and KILL the exact inspected immutableID before hostprocess/lease teardown. Real GPU-free Docker+transientsystemdtest passed: unownedcontainerrefused, ownedcontainerexit137 afterExecStop, dummyremoved. This fixes cancellation, NOT the GPUerrorcause.
Created model-specific `run/DSV41-MEMORY-STOP` and startupgates in unit/wrapper; verified startup refusal with no GPU work. Service intentionallyOFF, model remains registered at1M but is NOT currently usable. Resolve/isolate memoryerror source and explicitly authorize new guarded test before restart. 1Mreservation is NOT populated1Mperformance/correctness validation; no successful full-toolOMPresult claimed. No cap/clock/fan/firmware/RAM changes. Evidence `run/full-context-8122db.jsonl`, `run/full-context-omp-8122db.log`, `run/full-context-console-8122db.log`.

### Memory fault isolated with independent patterned test — 8122db, 2026-11-13
User authorized fixing memoryerrors. Repaired diagnostic/tmpfs nowruns: control48 `20261113T1446Z-8122db-memory-control48-tmpfix` passed16889cycles;45 `20261113T1447Z-8122db-memory-suspect45-tmpfix` passed16852cycles. Both256MiB15s,zero mismatches/RASdelta;notfullVRAMvalidation. Expandedchecker to24GiBwith64bitindices/counters/highaddresspatterns;GPU-freeboundaryselftestand7supervisortestspass. BinarySHA3896d409a18fd0a32328a1ae0858a10eee06ea6171a0d0dfed759ff2cc382aff.
Matchedwidecontrol `20261113T1452Z-8122db-memory-wide48` passed84cycles/15s,zero mismatch/CE. `20261113T1452Z-8122db-memory-wide45` stoppedwithin~1s ofkernelactivity on CE1528→1530,UE0;samplejunction43/HBM39C, no badpages/events. Independentfill/checkkernels, noDeepSeek: faultislocalizedtocard45memory/controller/driverpathandlargeaddresscoverage;exactphysicalcomponentanddrivercontributionNOTproven. No inference-kernel-specific explanation suffices. Exactdiagnosticcontainerremoved,VRAMreleased,lockfree. NoGPUretry.
Nextmaterialchoice: approvedtestofexisting800MHzmemoryDPMceilingon45(currenttable350/800/1000),orhealthy48+CPUisolationwithperformancetradeoff. Usercancelledapprovalform;nooptionapproved,noclock/voltage/firmware/coolingchangesmade. Full1M+normalOMPconfigurationpreserved,endpointOFF/faultlatchpreserved. RepairandusableOMPacceptance remainBLOCKEDpendingauthorization/physicalremedy;donotclaimfixed.

### Full1MOMP restored under explicit corrected-ECC acceptance — 8122db, 2026-11-13
SUPERSEDES the preceding endpoint-OFF/repair-approval-blocker state. User explicitly: "[quote removed]" CorrectedECCnowwarningsfornormalserving;noECCfeaturedisabled,nocounterreset,noclock/voltage/firmware/cap/fanchanges. ArchivedONLYmodel-specificCEstopwithquote in `run/cleared/DSV41-MEMORY-STOP-8122db-user-accepts-corrected-20261113`;globalTRIPPED/NO-GPU-STOPuntouched.
Persistentguard nowchecks allavailableRASblocks: UE/deferredfatal,badpages/poisonfatal,missing/malformedRASfailclosed. CEallowedandstillcounted/loggedbydriver. Addedhelper/mainloopregressions;26guardtestsPASS,guardrestart/liveRASreadbackpassed. Allpreexistingthermal/fan/watchdogthresholdsunchanged.
`Local/deepseek-v4.1-flash-coder` andengine both1048576context;serviceACTIVEon8081,holdsGPUlock,notbootenabled. Ordinarylaunch `scripts/dsv41-omp.sh` has no8toolprofile/nopolicy/MCPsuppression. Actualrun `20261113T1511Z-8122db-full1m-user-accepted-ce` returnedplainAPIREADYandordinaryOMPFULL_CONTEXT_READY. Its initialteststatusfailedbecauseauditwronglyrequiredallauxiliaryrequests>8tools: mainturn10,helper4. This was an audit-assumption bug, not inferencefailure; correctednonmutatingauditregressionpassed.
Stronger actualtooluse `20261113T1521Z-8122db-full1m-omp-mcp` PASS(exit0,211.33s): ordinaryOMPcalledread(xd://),nonmutatingtool-resultobserverconfirmed167mountedMCProutes,thenmodelrepliedexactFULL_CONTEXT_READY. Toolcounts10directmain/4auxiliaryare nativeOMPmounting/discovery,NOTan8toolrestriction. Log `run/full1m-omp-mcp-8122db.log`. Earlier198-direct-schemaexpectationwaswrongfornormalnativeOMP;actualmountedtooluseisacceptanceevidence.
Afterverification:loadedhealthmax_context1048576,guard/watch/fanactive,CE45=9662/UE0/DE0,CE48=0/UE0/DE0,noTRIPPED. Serviceleftresidentperuserrequest. Underlyingcard45faultNOTfixed;corrected-errorriskexplicitlyaccepted. No populatedmillion-tokenperformance/correctness or sustainedhardware-stabilityclaim.


## 2026-11-16 review (01a1e483) — on-disk deployment verified, and the doc contradictions it exposes

Read-only check of what DeepSeek actually is on this machine right now. Research log Q1918.

- **Weights:** `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS`, 192 of 384 routed experts, 5 shards,
  **72.12 GB on disk** at `$MNT/ai-test/dsv41-coder/IQ2_XXS`, byte sizes identical to the upstream repo
  (ISTA-DASLab/…-Coder-GGUF). `download.log` says the last shard "sha256 verified", "ALL DONE"; there are
  **no `.ok` markers** on the five shards, so S5 makes them log-verified, not marker-verified.
- **Engram:** `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` **110.60 GB** at `$MNT/coding/models/dsv41-flash-1017-coder` **with `.ok`**. `$MNT/coding` has 68 GB free of 234 GB — re-check before any further copy there.
- **Pack:** `$MNT/ai-test/dsv41-coder/IQ2_XXS/maya-ds4-diq3`, `PACK_DONE`, 25,486 tensors, mixed expert formats
  (IQ1_M / IQ2_XS / IQ2_XXS / MXFP4 / Q5_K / Q8_0), Engram 2 layers × 24 hash columns, DSpark drafter 3 blocks.
  `ds4.txt`: 40 layers, 192 experts, top-6, hidden 5120, 1 M positions, sliding window 128, engram layers 1 and 14.
- **Serve config:** `dsv41/strata-dsv41.json` — arch `deepseek41`, `--gpus 0,1`, `--dspark on`,
  `--max-context 1048576`, `--no-expert-cache`, expert profile read-only, port 8081, aliases `deepseek`/`dsv41`.
  Unit `~/.config/systemd/user/strata-dsv41.service` is **inactive and not boot-enabled**; it holds
  `run/gpu.lock` for its lifetime and refuses to start unless guard/vrmem1-watch/vifted are active, both caps
  read 150 W, both cards are idle, and no uncorrectable errors are present.
- **Measured, unchanged:** 35.24 t/s decode / 177.6 prefill @64K (`20261113T0916Z-80346f-dsv41-bench-c64k-n256-pin-diq3-on-r1`); 35.84 t/s in the later global run (`20261113T1258Z-8122db-…`), a single-run cross-binary difference, not an established gain; 1 M-context OMP session functional (`20261113T1521Z-8122db-full1m-omp-mcp`).

**Contradictions found while checking (not edited in place, per D3):**

1. `FINDINGS.md` §DeepSeek ("`strata-dsv41` has no gfx906 port") and `START-HERE.md` row "DeepSeek-V4.1-Flash —
   never run here" are **stale**: the gfx906 port was built and benchmarked on 2026-11-13. Newer dated evidence
   wins.
2. `GOLDEN.md` G-NO-12 ("DeepSeek-V4.1 has run here → Never") is only true of the **full 384-expert model**. The
   **Coder 192/384 pruned build** is the artifact that ran and is deployed. The row should say which artifact it
   means; the claim as written will keep misleading sessions.
3. Quality figures in one place are vendor numbers and must be quoted that way: SWE-V 77.0 (full 81.2),
   LCB v6 88.57 (full 89.71), Strata KL 0.397 / top-1 76.4 % overall (code 0.23, agent 0.20, English 0.48,
   multilingual 0.78), against KL 0.170 for the unpruned full-model IQ2_XXS. Pruning costs about 2.3× the KL of
   the 2-bit quant itself — that is the dominant quality cost in this deployment, not the bitrate.
