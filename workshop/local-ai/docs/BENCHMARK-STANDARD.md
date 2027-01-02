# Benchmark and run standard (mandatory since 2026-11-09)

> **CURRENT RIG STATE — 2026-12-11:** 1200 W PSU; 200 W per MI50; 1140 MHz HBM on all cards; MaxVoltageGfx 4100 and stock HBM timings. Agent/harness HBM hard stop 75 °C; guard kill 80 °C HBM/edge/VR and 90 °C junction; 0 UE/DE. Warm HBM read 841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s (0c/45/48), TP=3 33.38/33.33/33.29%. Older conflicting policy and rig-state statements below are historical and superseded; see `$HOME/local-ai/RIG-POLICY.md`.

This applies to every benchmark, config test, correctness gate, soak and long-running measurement on this box, in every
session. A number that was not recorded this way does not enter `results/benchmarks.md`, `FINDINGS.md` or a
user-facing claim as "measured".

## 0. Real-use policy (user, 2026-11-15 — binding)

**THE GOAL: OMP RUNNING AT 60-65 t/s AT FULL CONTEXT (262144). EVERY FUTURE SESSION TESTS INSIDE OMP AT FULL CONTEXT. NO EXCEPTIONS.**

**A speed claim about a served model must come from a real OMP agent session at full context.** The benchmark
harnesses below (`benchC`, `benchP`, `benchD`) stay, but they are **regression harnesses**: they produce a number
comparable to the recorded baseline, not a real-use number.

1. **Real thing.** Drive the installed `createAgentSession` (or a real client against the served endpoint) with
   real tools and real prompts. Never present a synthetic-token-list figure as what a user gets.
2. **Full context configured.** Start the engine at the model's full context (`--max-context 262144` for Ornith).
   The request need not populate it; the configuration must be full.
3. **Both numbers, labelled.** Benchmark figure and real OMP figure, side by side, each named for what it is.
   Worked example (2026-11-15): benchC 67.8 t/s (synthetic, 98 % MTP acceptance) vs a real OMP turn at
   21,683-token context decoding at **23.9 t/s**. Both true; only the second is real use.
4. **Record** prompt tokens read, prefill t/s, decode t/s, MTP acceptance and the context actually used.
5. **Parity gate.** A faster arm that changes the greedy token ids is a bug, not an improvement.

## 1. Use the recorder

`scripts/bench_record.py` creates `results/runs/<run-id>/` and indexes it in `results/RUNS.md` (generated).

**Wrapper mode**, for commands that end on their own (llama-bench, request scripts, gates):

```bash
python3 scripts/bench_record.py run \
  --id 20261109T1400Z-32eab2-ornith-64k-mtp1 --session 32eab2 \
  --purpose "Does MTP n=1 lift 64K decode on the AD-IQ3_XXS file?" \
  --kind benchmark --hypothesis "+15-30 % decode at 64K" --baseline 20261109T1330Z-32eab2-ornith-64k-mtp0 \
  --model $HOME/LocalAI-models/ornith122b-ad-iq3xxs-iq2s/Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S.gguf \
  --engine ~/src/llama.cpp/build/bin/llama-server --image xxdoman/llama-mi50-rocm7.2:v5 \
  --config my-config.json --context 65536 -- <command ...>
```

**Start/finish mode**, for servers and multi-step sessions you drive yourself:

```bash
python3 scripts/bench_record.py start --id … --session … --purpose … --command-text "<the server command, verbatim>"
#   … run the requests …
python3 scripts/bench_record.py finish --id … --exit 0
```

**Then record results and a verdict** (the audit fails without a verdict):

```bash
python3 scripts/bench_record.py result --id … decode_tps=41.2 prefill_tps=310 ctx_populated=65536 \
  mtp_accept=0.71 --correctness "greedy tokens identical to ref run <id> for 1024 tokens" \
  --verdict "KEEP: +18 % decode vs baseline, same output"
python3 scripts/bench_record.py audit      # must print RUNS CLEAN before you report
```

Run id: `<UTC yyyymmddThhmmZ>-<session id>-<slug>`. Never reuse an id. A failed or aborted run keeps its directory,
because it is evidence. That covers a missing command, a crash, Ctrl-C, SIGTERM and SIGHUP: the wrapper stops the
child's process group and records `failed`/`aborted`. A missing `--config` file is rejected before anything is
created. `finish` refuses to close a run twice unless you pass `--force`.

**Refusals and notes** (applied at start for GPU runs; `--no-gpu` skips them, so use it only for runs that never
touch a GPU):

| Condition | Action |
|---|---|
| `run/NO-GPU-STOP` present | refuse |
| MI50 cap unreadable | refuse (fail closed) unless `--cap-approved` |
| Cap above policy (200 W) | refuse unless `--cap-approved "[quote removed]"`; the run dir is removed |
| Soaks and bursts at policy cap | same 200 W cap; follow current thermal and bounded-run safeguards |
| **SUPERSEDED 2026-12-11** | Historical 100 W soak / 150 W three-minute burst rules no longer apply |
| Guard inactive, heartbeat older than 120 s, or `run/TRIPPED` present | note a WARNING (clear the cause first; see `AGENTS.md` B2) |
| Cap changed during the run | note, comparing start and end values |

`results/RUNS.md` is regenerated on `finish`, `result` and `index`, not at `start`.

## 2. What is captured automatically

| File | Contents |
|---|---|
| `manifest.json` | id, session, purpose, kind, hypothesis, baseline run, command, model/engine/image/config **paths**, context, status (`running/done/failed/aborted/tripped`), duration, exit code, the cap at start, results, correctness, verdict, notes, telemetry summary (min/median/max per column). Identity data (sha256, sizes, git commit, image id) is in `env-before.json` |
| `env-before.json`, `env-after.json` | **every component's state**. CPU: model, governor, boost, MHz spread, Tdie/Tctl/Tccd, load, SMT. RAM: total/available/swap, THP, memlock, DIMM size/speed via `sudo -n dmidecode`. Each AMD GPU: VBIOS, DPM level, sclk/mclk/fclk/socclk/PCIe DPM tables with the active level, power profile, power, cap and cap max, temperatures, VRAM/GTT, busy. **The PCIe link of the device and of every upstream bridge**: the narrowest hop is the real link; the MI50 endpoint reports 16 GT/s but its root port runs at Gen3 8 GT/s x16. The NVIDIA GPU: clocks, power/limit, P-state, PCIe gen/width, utilisation. Every board fan (RPM, PWM, enable mode). Services: guard, fan curves, heartbeat age, TRIPPED, stop flag, GPU lease. Storage of each model file: size, mtime, `.ok` marker, block device model, filesystem, scheduler, read-ahead, free space. Engine binaries: sha256 and git commit/dirty. Container image ids. Top CPU processes. Kernel, ROCm and driver versions |
| `telemetry.csv` | 1 s samples. Per AMD GPU: sclk, mclk, power, cap, edge/junction/HBM °C, busy %, VRAM, plus the `gpu_metrics` activity counters `gfx_act_pct` and `umc_pct`. These are what separate issue-bound from memory-bound work; `mm_pct` and `sock_power_w` are always empty on the MI50. All fan RPMs. CPU: average/max MHz, busy %, Tdie. RAM and swap used. Per disk (`nvme*`, `sd*`): read/write MB/s. 3070: SM/mem MHz, power, temperature, utilisation, memory, P-state |
| `output.log` | Combined stdout/stderr (wrapper mode; undecodable bytes are replaced, never fatal). `parse` extracts llama-bench rows, including the depth (`pp512@d4096`, `pp512+tg128`), llama-server `eval time … tokens per second` and `decode/prefill t/s:` lines |
| `configs/` | copies of every `--config` file, exactly as used |

**Not captured automatically:**
- PCIe traffic: the amdgpu `pcie_bw` read sleeps 1 s in the kernel.
- Per-kernel GPU timing: `rocprofv3` aborts inside the ROCm container with `ring_buffer: mmap failed`
  (`results/benchmarks.md`, a74857 2026-11-09). Use `scripts/clock_trace.sh` and put its output in the run
  directory.
- The container's own ROCm version (the snapshot records the host's).
- The engine's sibling backend `.so` files: only the named binary is hashed.
- DIMM speed: firmware reports "Unknown" on this board.

## 3. What you must add by hand

- **Results**, as `key=value` with units in the key name:
  - `decode_tps`, `prefill_tps`;
  - `ttft_s`;
  - `ctx_populated` (actual tokens in context, not the reserved size);
  - `turn` (cold, warm, or follow-up);
  - `mtp_accept`;
  - `vram_peak_mib`;
  - `cpu_threads`.
  Record every repeat, not only the best: `decode_tps_r1=…`, `decode_tps_r2=…`.
- **Correctness:** what was compared, against which reference run, and the result. A speed row without a
  correctness check for a new engine, patch or quant is labelled `UNGATED` in its verdict.
- **Verdict:** `KEEP` / `REJECT` / `INCONCLUSIVE` / `BASELINE` / `SMOKE`, plus one line why. **Convention, not
  enforced:** the audit only requires a non-empty verdict on final runs. Reviewers check the vocabulary,
  `correctness` and `UNGATED`.
  - A/B: cite the baseline run id (`--baseline`). `scripts/ab_compare.py` only reads the older `mi50-flash-test.py`
    files. Identical flags have differed by 27.8 % here (G-MS-01).
- **Large outputs** (rocprof traces, token dumps, request transcripts): put them in the run directory.

## 4. Where the number goes afterwards

1. **`results/RUNS.md`:** regenerated automatically. Never edit it by hand.
2. **`results/benchmarks.md`:** one section per experiment, headed `<session> <UTC time> — <topic>`. Each section
   needs:
   - the hypothesis;
   - the run ids;
   - the table of results;
   - the verdict;
   - what follows from it.

   Every number in it cites its run id.
3. **`FINDINGS.md` / `START-HERE.md`:** update a conclusion or the "best measured" table only if the run changes it.
   Mark the old claim superseded and link the run.

## 5. Rules for long runs

- **Launching:**
  - Run long jobs as a named background service, or with `start`/`finish`. Never only in a terminal that may close.
  - Logs go to the run directory, never only to `/tmp`.
  - The manifest's `status` stays `running` until `finish`. The audit flags runs still `running` 12 h after
    `started_utc` (`--stale-h`). In start mode the sampler keeps writing until `finish`, so never leave one open.
- **If a session ends mid-run:**
  - add a note to the manifest (`result --id … --note "…"`);
  - add the run to `STATUS.md` → "Open runs and long jobs", so the next session can finish or abort it.
- **Guard trips:** the run ends as `tripped` when `run/TRIPPED` is newer than the run's start. Another session's
  trip in the same window is attributed too, so check `journalctl -u mi50-guard` for the killed pid. Note the trip
  line, and **read the junction temperature from the journal, not the 1 s telemetry maxima**.
- **Safety:** a tripped run is a safety event, not a benchmark result. Do not retry at a higher cap without user
  approval.

## 6. Historical data

- **Runs before 2026-11-09:** in `results/benchmarks.md`, `results/*.log`, `results/*.json` and `run/*/`. They stay
  where they are.
- **Re-measuring an old row:** do it under this standard and link the old section from the new one.
