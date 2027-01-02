# Three-card admission incident on 29 December 2026

**Three devices returned after a power-off.** The owner confirmed all three MI50s should be present. HY41 used no GPU reservation during the restarts. Two earlier boots lacked the PCIe branch that served Card 48. During that condition a fresh scalar watcher reading reflected only the two remaining cards.

All times below are local CET. The archived evidence is in `/srv/dev-bulk/builds/hy41/cert-1229-1229/reboot-1420`. Run `sha256sum --quiet -c snapshot.sha256` there to check the original records. Probe outputs are evidence of conditions at acquisition only.

| Time | Observation | Source |
|---|---|---|
| 13:07 | Earlier installed run reached raw VrMem1 128. Its trip was subsequently archived outside this campaign. | Original RESULTS.md, owner archive |
| 14:13–14:18 | Other work owned the three cards. During the final Qwen job the watcher reached raw 130. At 14:17:57 the last preserved Card 48 guard line records HBM 70 °C and junction 80 °C. These readings were taken at different times. | `../other-thermal/watch2` records 129, contemporaneous terminal reading 130, `guards.txt` |
| 14:18–14:21 | The prior journal ends at 14:18. The subsequent restart is recorded as unexpected. Six machine-check records appear on boot, two on bank 22 and four on bank 5. | `boot-list.txt`, `bus-0.log` |
| 14:42–14:53 | The two remaining GPU functions are <pci-0c> and <pci-45>. The earlier 40:03.1 → <pci-46> → <pci-47> → <pci-48> path is absent, including the root port. The per-device watcher file lacks UID `<machine-id>`. | `bus--1.log`, `bus-0.log`, `mi50.txt`, `telemetry.txt` |
| 14:42–14:53 | Admission is closed. Recovery refused the empty latch. The authorized diagnostic failed to read Card 48's clock sysfs path. The fault guard lists no hung device to reset. The thermal guard fails on missing BDF. Vifte reports fallback airflow. | `preview.json`, `recover.txt`, `diagnose.txt`, `card-status.txt`, `guard-failure.txt`, `fallback.txt`, `admission.txt` |
| 14:55–14:57 | Filesystem sync and shutdown were logged. Boot f4e0cb7e at 14:56:11 still lacks 40:03.1 and <pci-48>. Bus numbers 46 and 47 now refer to other platform functions. The new filtered boot record has no additional machine-check event. The watcher still has only two UIDs. | `../reboot-1456/{boots.txt,shutdown.txt,bus-0.log,mi50.txt,telemetry.txt}` |
| 14:57–15:03 | Empty safety latch refused again. Authorized diagnosis returned `could-not-check` with ENOENT on `/sys/bus/pci/devices/<pci-48>/pp_dpm_sclk`. Subsequent admission check still closed, with no jobs. | `../reboot-1456/{queue.json,preview.json,recover.txt,diagnose.txt,snapshot.sha256}` |
| 15:07–15:17 | The previous journal ends with poweroff.target. Boot 04ff02e6 at 15:11:15 shows all three GPUs, including the original branch and UID. Guard, safety, Vifte and watcher services are active. Admission is managed. Another project owns the cards. Card 48 rose from raw 118 to 121 during these checks. | `../reboot-1511/{boots.txt,shutdown.txt,bus-0.log,mi50.txt,services.txt,telemetry.txt,queue.json,snapshot.sha256}` |

The [Linux kernel documentation](https://docs.kernel.org/arch/x86/x86_64/machinecheck.html) explains what a machine check reports. These six records do not establish which component caused the restart or whether temperature, power or the PCIe link contributed. No threshold increase, force-clear, PCIe rescan, hardware reset or reboot was performed by this campaign.

## Gate for any later run

1. Have the missing device and upstream path inspected with the workstation powered off. Follow [AMD handling guidance](https://www.amd.com/en/resources/support-articles/faqs/GPU-58.html) and the system manufacturer's instructions. Confirm enumeration as described by [AMD Instinct health checks](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/common/health-checks.html).
2. Require three MI50s, exact telemetry inventory, a working guard and safety monitor, valid clocks, links and RAS, no armed stop, a managed queue, project gates and a new approved TP3 reservation. Do not clear a thermal trip. `gpuq explain` grants no ownership.
3. The workstation's owner-set independent watcher is configured for raw 133. The HY41 campaign pauses at raw 122, resumes at or below 116 and stops at 126. Its HBM and junction stop limits remain 72 °C and 81 °C. The missing-device regression checks both the two-device and three-device sysfs cases.
4. Restart with short supervised stock and historical-overlay canaries after cooldown. The interrupted CPU build `raw5b` is excluded. Post-boot rebuild `raw5c` reproduced the entire 224-file runtime manifest of `raw5`.

Enumeration alone proves neither stable operation nor the cause of the earlier failure. No smaller-card surrogate, capacity reduction, simulated throughput or model score is credited.

## What ran after power returned

The following paths are relative to `/srv/dev-bulk/builds/hy41/cert-1229-1229`. All three reservations used the approved TP3 project route, stock target and draft assets with draft proposals disabled. The third run also selected the historical partial overlay. Temporary queue-managed cooling returned to automatic control after the diagnostics.

| Evidence directory | Reservation | Input and output tokens | Peak HBM °C / junction °C / VrMem1 raw | Outcome |
|---|---|---|---|---|
| `afterpower1` | `646e79d951b344c39cb4916cca54447c` | 128 → 1 | 52 / 61 / 116 | ID 219 and rank-best bits agreed with `tiny1`. Q8 cache with 262144 allocated. 15702 checked launches and 52 hardware samples. |
| `n5stock` | `55bb1f70a00f41d699492c28f5b0e146` | 8192 → 12 | 61 / 76 / 115 | Q5 cache with 1048576 allocated. All IDs, 36 rank-best values and reader checkpoints agreed with `n8stock`. See `raw8-cross.json`. 14130 checked launches and 70 hardware samples. |
| `n5over` | `96cf8bc278db460dab8a4e1f97fdc47d` | 8192 requested → no completion | 58 / 76 / 115 | Guard refusal during prefill. Last progress 7296. Native exit 75, HTTP 502 and clean reservation drain. Excluded from all throughput and parity comparisons. |

The 8192-token stock read took 18.233 s. Eleven timed raw commits took 102.5 ms after the first token. The similar earlier control took 19.884 s to read. These two small traced controls test repeatability, with no speed credit against drafted forecasts. A 1048576 allocation alone does not demonstrate a full read.

The earlier heartbeat failure did not identify a cause. The CPU review in `audit_n5over/REPORT.md` reproduced the same refusal under independent acquisition, publication and reader stalls and an interrupted read. No logged reading establishes a new over-temperature event in that run. The old records do not distinguish these explanations.

## Safety fixes evaluated offline

* `raw6b` and `raw6c` produced the same runtime. Both were withheld. `audit_pulse1/REPORT.md` found a launch race with stop flags, acceptance before publication validation and delayed exit on a blocked diagnostic stream.
* `raw6d` and `raw6f` also matched across 224 runtime files. `pulse-tests3.log` and `audit_pulse2/REPORT.md` confirm the three reproductions now refuse safely. The second review held these builds because a 560 ms delayed owner could return an earlier cool sample after the watchdog had observed raw 122 and a pause.
* `thermal-v3` refuses time reversal, never dispatches from a superseded descriptor and keeps the original age and stop bounds. `pulse-tests4.log` includes the delayed owner with and without a watchdog, a valid cool replacement, a stale reader, blocked output, watcher failure and 100000 concurrent frame checks. `pulse-attest2.log` covers 38 evidence rejections and the three retained stock receipts. These are CPU checks.
* At 15:45 CET a separate Qwen reservation coincided with raw 126 and blower speed 3443 RPM at 100%. See `reboot-1511/observed-1545.log`. No HY41 workload was active. HY41 admission still requires cooldown and a new successful preflight.
* The separate reservation reached raw 130 at 15:47 with the blower still at 100%. The queue became available again and Card 48 cooled to raw 115 before the next HY41 launch. See `reboot-1511/observed-1547.log` and `hyper1548.log`.

## Confirmed publication and controlled return to TP3

`audit_pulse3/REPORT.md` records three reproductions in which the paused gate waited for an actual 64/72/116 resume frame. The review found no remaining P0 or P1 for the guarded one-token diagnostic. `audit_lifecycle21/REPORT.md` verified the archived launch seal, two 224-file runtime manifests, 234 sealed components and the retained-evidence checks. Deleting the end of either telemetry series now invalidates the run. Both observers must cover the last request through its response. The collector also rejects duplicate JSON keys and nonfinite numbers.

The matching `raw6g` and `raw6h` builds yielded host `359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098`. The rehearsal exchanged the isolated campaign stage from live5 to live6, verified rollback to live5 and restored live6. Records are `swap-5-6.jsonl`, `rollback-6-5.jsonl` and `restore-5-6.jsonl`. No installed release changed.

| Evidence and job | Work | Supervisor frames | Longest publication / coverage gap | HBM / junction / raw peaks |
|---|---|---:|---|---|
| `afterpulse1` • `3f956c8be34a4430a06789177a31c6cc` | Stock 128 → 1. ID 219 and rank bits reproduced. | 332 | 13.60 / 163.67 ms | 49 / 57 / 115 |
| `n6stock` • `c79f75de11d541388240e724a6a4ad2d` | Stock 8192 → 12. Read 17.975 s. IDs, rank bits and reader checkpoints reproduced. | 441 | 5.82 / 157.61 ms | 64 / 76 / 115 |
| `n6over` • `2d5eec2ad62140cbbd9c33883cb569e3` | Historical partial overlay 8192 → 12. Read 18.584 s. Completed the previously interrupted request. | 440 | 37.08 / 187.10 ms | 65 / 76 / 116 |

These are separate cleanly drained, raw, traced controls. No pause was observed. See `tiny5-6.json` and `raw8-cross56.json` for like-for-like checks. The successful overlay retry does not explain the earlier heartbeat failure. It does not validate the full-head overlay or stability under sustained load.

## Native trace integrity and the order rerun

The first five-prompt attempt `n6order` (job `0d2b8501a6474a029029deb087b9af0d`) drained without a device error. The log was torn in the middle of a native checksum by a heartbeat and hardware record. See lines 1855–1857 and the broken prompt timing near line 1428. The first attempt remains INCOMPLETE. No repaired evidence was used.

The 6j supervisor separated the observer and stderr from native output, appended length- and SHA-256-bound streams after process exit, and retained the original streams outside the staging tree. `audit_channels1` exercised interleaved writes with a scripted child. `swap-6-6j.jsonl`, `rollback-6j-6.jsonl` and `restore-6-6j.jsonl` record the reversible exchange. At 16:05 CET a separate Qwen lease reached raw 126 at full blower (`reboot-1511/observed-1605.log`). The displayed reading continued to 127. HY41 waited for the other lease to drain, the readings to cool and a fresh managed admission.

| Directory | Job | Work | Supervisor frames | Peak HBM / junction / raw |
|---|---|---|---:|---|
| `afterchan1` | `3a2b793c21d24871939c98ee1897a53c` | 128 → 1. ID 219 and all three score records matched the original control. | 310 | 51 / 60 / 116 |
| `n6jorder` | `2bfd372aca4843e8ba59b86f46c7fa2f` | 2633, 3497, 2633, 2048, 3497 → 12 each. Stock Q8, reset enabled, raw, no cache. | 588 | 65 / 77 / 117 |

Both jobs drained with exit 0. Both `.receipt.sha256` files bind the job report to the two original streams. The order run had 88 independent hardware samples, a longest supervisor coverage interval of 190.31 ms, no pause and 14130 checked launches. Each of the two repeated inputs matched both historical controls in `r2633b` and `r3497b`. All eight alignments matched 12 IDs, 36 rank-best values, reader state, 252 tile records and selected IDs. See `n6jorder-historical.json`. These are diagnostic results. Neither 6j run recorded the separate health-observation or child-launch clock required by the 6k certification gate.

## Tighter collection boundary

The 6k package adds a bracket around the real supervised child launch using the same native binary and stop limits. `channels-review4/launch.log` records the actual CPU child under simulated telemetry, including refusal of a stop sample and reaping on late launch or short write. `audit_timed1` identified missing eligibility checks at submission and on replay. `channels-review6` and `channels-review7` test the corrections, including stale, missing, reordered, rehashed or foreign evidence, exact age boundaries, dropped turn hashes, stage substitution and interruption after cooling. The legacy traces remain separate. Results from these CPU fixtures never enter the throughput tables.

## Timed supervisor on the restored TP3 host

The 6k stage (SHA-256 `1b549b9ef1877014a855568728276865d6fba61fcadf7521ca8116de3e54bd0c`) brackets the actual child launch. It retains the reset-far-padding flag, 122/116/126 campaign pulse limits and the card-bound watcher. Independent CPU re-audit `audit_timed2/REPORT.md` closed the two P1s. Each job below used a dedicated gpuq reservation, preserved both observer streams and drained successfully. External digests are in `RUN.receipt.sha256`. The control stage was rolled back to 6j and restored before this series. The stock native host and tuned device modules are unchanged across these two stages.

| Local time (CET) | Run and job | Real work | Pulse frames | Peak HBM / junction / raw |
|---|---|---|---:|---|
| 16:24 | `aftertime1` • `8288568b41774cb2a1e24942e59da992` | 128 input, ID 219 and rank bits reproduced. Sample to after spawn 2.998 ms. | 339 | 47 / 57 / 108 |
| 16:25 | `n6korder` • `93bcd65c354c4c00ab5d3eb3989c6848` | 2633, 3497, 2633, 2048, 3497. Sixty commits in five requests. | 568 | 65 / 77 / 114 |
| 16:26 | `dfly6k1` • `03e963cb91e24d988274cc9da6ed1189` | Short coding continuation, Q8 allocation 262144. Off/on/off. | 361 | 56 / 63 / 113 |

The order test matched eight previous raw-reference alignments, each covering 252 checkpoints. Cross-check against the entire 6j order run matched 9/9 comparisons including 2142 checkpoints. See `n6korder-historical.json` and `n6jkorder-cross.json`. The five 12-token diagnostics ranged from 113.6 to 118.5 tok/s.

For `dfly6k1` the 80-token Python prefix gave three identical 64-token continuations including all three ranks’ best-logit bits. Off, on, off rates were 144.5, 186.6 and 143.5 tok/s over 63 post-prefill commits (436.0, 337.7, 438.9 ms). Copy accepted 15 of 21 and DFly accepted 15 of 18 in the middle turn. The middle HTTP call including prefill took 0.634 seconds. The complete lease including startup, three calls and drain took 55.272 seconds. This is a one-block diagnostic with tracing, not a 512-token result or solved task. `initial-serial-01.csv` is the derived per-turn export. Each row represents one serial turn, never an active slot.

## Child logger isolation

Attempt `dfly6k2`, job `a6d311f17b604981993b4bd4b989f73a`, remains **INCOMPLETE**. A 1M-allocation short continuation completed three requests. In `server.log` lines 580–581, pulse 24 interrupted a digest printed by the KFD loader. The outer job drained with exit 0. No result or speed from this lease enters the measurements. The original receipt and streams were retained byte for byte.

Revision 6l routes child stderr to a separate file descriptor before the first publish and delivers the framed stream after wait. Raw telemetry, hardware safety settings and tuned kernels are unchanged. `split-review1/launch.log` includes partial writes, stopped child and reaping checks. The first audit `audit_split1/REPORT.md` found a P1. `split-review2/audit.log` and `audit_split2/closure.log` show rejection after binding the KFD records to the exact module digest and registration order for each of three ranks. Ordinary 6l registers 182 decode and 15 prefill modules per rank. One unused prompt module (`pmod/vj_hy41_far.hsaco`) remains in the 198-file pack. The D02 arm must load its additional companion exactly once per rank. No GPU dispatch is inferred from this loader check. The independent re-review has zero P0 and P1 in scope.

The new staged seal is `75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74`. The isolated exchange, rollback and restoration are recorded in `swap-6k-6l.jsonl`, `rollback-6l-6k.jsonl` and `restore-6k-6l.jsonl`. Historical guards cannot start a new job through the collector. Keep 6l's instrumentation and reset active on all fresh controls.

## Split-channel stock controls and prefix diagnosis

These are supervised TP3 observations with far-padding reset. Each retained folder has a matching `.receipt.sha256` file covering live.json and both observer streams. A peak lists HBM and junction in °C, then the raw VrMem1 reading.

| Folder and gpuq ID | Evidence | Peaks |
| --- | --- | --- |
| `aftersplit1` `2a2d7d9bc3e348c1a74e7e1a173d3604` | 128 input, ID 219, 262144 allocated. 355 pulses and 591 module records validated. | 50 / 58 / 111 |
| `dfly6l2` `9d8606966ab244a7830869fc54e7d99e` | 80 input with 1048576 allocated. Three 64-ID continuations at 143.9 raw, 187.4 drafted, 144.0 raw tok/s. All IDs and winner bits agree. Decode times 437.9, 336.1, 437.5 ms for the 63 IDs after prefill. Prefill times 392, 290, 288 ms. | 52 / 60 / 109 |
| `prefix6l1` `30f3f9e39d504126acdd63c1a99303e4` | **HOLD_DRIFT** on prompt 2633. All 12 IDs still matched. Rank 0 changed from 419ed4c8 to 419e10ee, selected count at 43 changed from 47 to 48. Last two requests used RAM 2624 and live 2632. Reading times were 5544, 5711, 2616 (1024 displacement), 174, 55 ms. No speed credit. | 62 / 73 / 111 |
| `cold2633n0` `1480da1ac1aa413f98f0706a90e4e533` | Cache off, 3×12 IDs. All six alignments with r2633b passed including 1512 matching intermediate checks. | 64 / 76 / 112 |
| `cold3497n0` `0d226d4be3fc4f898fc83d3ae710eeae` | Cache off, 3×12 IDs. All six alignments with r3497b passed including 1512 matching intermediate checks. | 65 / 76 / 113 |

`cold2633n0-cross.json` and `cold3497n0-cross.json` contain the pair details. At 2633 the cold path reads 128-token pairs before the final verifier. Short reuse tails instead pick row execution because the unconsumed portion is under 512. The 2624 seam also bisects the cold 2560 block. A candidate must restore an identical completed read frontier and rerun the same final tile. Reuse is held pending exact comparisons.

The selector review in `audit_grams6l/REPORT.md` subsequently found one P1 in replay of a modified receipt. A conflicting D02 selector could admit a mismatched loader inventory on G and R03. Hold these arms for a separate fix. All listed stock runs loaded the base inventory only.

## Pair acquisition after the 8192 coding warm-up abort

Job `d24789ed2c734b728b7e6afc295556eb`, folder `code8b0`, remains INCOMPLETE. The 6l guard refused [0,0,0] after 372 good pulses. This is the sentinel before the C++ binding can produce peaks. The last valid frame was 48 / 57 / 107. Maximum prior values were 50 / 57 / 108. The server returned 75 and gpuq drained. No 8192 data or timing credit. See `refusal8/input.sha256`. No thermal latch was cleared.

A separate read-only capture `refusal8/observed.jsonl` polled the two root-owned watcher files 109456 times over 241 seconds. The 1053 change records include 28 mismatched updates. The scalar and per-device values disagreed for 88 polls with no stale timestamps. Agreement returned 4.33–11.11 ms later at this polling resolution. The watcher writes the device table, then the scalar for a watched event, each by fsync and rename. This reproduces a reason to refuse a sample, without proving the cause of the earlier failure.

The 6m prototype is retired without device use. The independent `audit_pair1/rename.log` showed that opening the device table first could miss another card reaching raw 126 during the sample. Revision 6n now acquires the scalar first, compares the pre-read identities with both opened file descriptors, repeats the checks after each read, and rejects any changed file or pending writer at the end. It only waits on metadata before sampling. The 80 ms bound includes that wait, the normal 500 ms publication and 750 ms continuity limits remain, and a failed sensor read is terminal. Audit `audit_pair2b/REPORT.md` passes with 0 P0 and 0 P1. The original failing interleaving now produces no frame. See `pair-check2/rename2.log`, `paired.log`, `profiles.log`, and `inputs.sha256`.

Stage `c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c` preserves the 6g native host, 198 tuned HSACOs, assets, reset and TP3 topology. Rehearsal used `swap-6l-6n.jsonl`, `rollback-6n-6l.jsonl` and `restore-6l-6n.jsonl`. No public model installation or fleet guard was changed.

## Paired 6n stock evidence

These three leases drained through the workstation broker. Each reported 197 module registrations per rank with unchanged device identities and RAS counters. See the three .receipt.sha256 files, pair-run3.csv and the individual turn records. No default dispatch decision is based on these observations.

| Folder and gpuq ID | Observation | HBM / junction / VrMem1 raw |
| --- | --- | --- |
| `afterpaired1a` `1e779434450c4a44b66a0bb2e0284675` | 262144 allocated, 128 input, ID 219 with the reference rank bits. 337 heartbeats. Ready 49.57 s, complete 51.68 s. | 48 / 56 / 110 |
| `code8b0r1` `f9cb3df145df49a6bf44c50d89c8c9aa` | Q5, 1048576 allocated, 8192 actual input, coding seed 9487, 3 warm-ups then BAB. Ready 52.09 s, complete 145.42 s, 960 heartbeats. All 512 committed IDs and rank winners, including score bits, equal in all three measured traces. | 67 / 78 / 117 |
| `serialfour1a` `ed0c32abeb394fe49b5f7306940c3277` | Q8, 262144 allocated. Four distinct 12-ID output sequences, forward then reverse, 814 heartbeats. Matched all four reverse comparisons. Ready 54.80 s, complete 123.56 s. These were eight **serial** requests. | 67 / 76 / 117 |

The first two serial prompts at 2633 and 3497 tokens align with the earlier r2633b and r3497b. Each matched four comparisons across leases including 1008 common tile checks per length, see serialfour1a-2633.json and serialfour1a-3497.json. The other controls use 2177 and 2306 tokens.

| 8192 block 0 | Read ms | Decode ms | Decode tok/s | Draft taken / offered | Request s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft | 18204 | 3070.0 | 166.4 | 319 / 389 | 21.41 |
| Raw | 26543 | 4425.8 | 115.5 | 0 / 0 | 30.98 |
| Draft | 32129 | 4130.8 | 123.7 | 319 / 390 | 36.27 |

Read and decode costs vary within the lease. The final decode ran approximately from monotonic 6680.373 to 6684.506 s. A pause at 6681.724 s ended at 6682.625 s. The measured 4130.8 ms includes that interval. No pause was subtracted. The two drafts combined deliver 1022 / 7.2008 = 141.93 tok/s after first tokens and 17.76 tok/s including prompt and HTTP, compared with 115.46 and 16.53 raw. The 8192 forecast is a different warm, pause-free scenario. This single traced bracket does not estimate p95, statistical confidence, solved/hour or deep-context throughput.

Two intact adapter timing JSON lines interrupt a buffered native Engram diagnostic. The immutable log and per-turn HTTP results are retained. The diagnostic exporter recognizes that form only if the two native parts rejoin exactly, the intervening record is unique between END and the next BEGIN and all fields agree with the corresponding HTTP turn. The split is recorded in the CSV. See prefix-health2/verify-measure.log for 59 negative tests. The first legacy strict export failed and left empty pair-run1.csv and coding8192-block0.json files. Never use them as measurements.

## Additional 8192 inputs and exact reader reuse

### Stock 6n paired coding screen

| Folder and gpuq ID | Seed and order | Prompt reads in ms | Decode ms | Decode tok/s | Peaks |
| --- | --- | --- | --- | --- | --- |
| `code8b1` `dcf2f7ffea224322a9ef24039f73b573` | 34019 BAB | 18125 / 26793 / 32455 | 3139.1 / 4566.6 / 8149.8 | 162.8 / 111.9 / 62.7 | 69 / 78 / 117 |
| `code8b2` `5c96026c61f64831b0b55d787762c77d` | 56081 ABA | 19447 / 30361 / 34953 | 4431.6 / 3181.3 / 24257.0 | 115.3 / 160.6 / 21.1 | 68 / 77 / 120 |

A is raw and B is existing adaptive drafting. Both new leases drained and each matched all three warmups and 512-token trials within the bracket. Both allocated Q5 1048576 and disabled prefix reuse. Native throughput counts the 511 visible tokens after prefill. The final drafted decode in block 1 included a 4.954 s pause, and the final raw decode in block 2 included 19.813 s. These pauses are in the results. They are distinct from a hard thermal stop.

`coding8192-3blocks-01.json` reports median bracket rates of 111.90 raw and 141.93 drafted. Median paired cost reduction is 18.65%, bootstrap 95% interval −23.60% to 77.82% with three whole brackets and 10000 draws. Median output rates including prefill are 16.32 and 16.53 per second. Significant variation with late thermal pauses precludes a speed decision. Three prompts do not support p95. No coding task score is inferred from fixed token completions.

### C02 aligned reader canary

The sealed private candidate `335c6adaadcbc4c1212abefca4beb7d3b2e04f11eaef92e6b67d27a6280a22de` uses the ordinary target verifier. It saves a complete 128-token reader boundary, restores at 2560, and recomputes 73 prompt tokens for the 2633 fixture. The guard, target and tuned modules are unchanged. `audit_prefix3/REPORT.md` passes with 0 P0 and 0 P1. Its one scratch-location comment is addressed in `raw/boot1511/replay-evidence-6n-v6.log`. No permission to use this trial for other inputs follows from that audit.

Job `c40fe85a6b7d4d719054e25766841dda`, folder `prefixn1`, Q8 262144 stock, peaks 62 / 75 / 115, drained with five 12-ID completions. `prefixn1-delta.json` replays the independently pinned live receipt `a7c4181523c3f487b9da69ecd634966b1a997e87b083c5a0126d064e4e49e975`. All four 2633 controls agree with the historical cold path including each of 36 rank winners and FP32 bit patterns, 252 tile checks, reader and selections. The 1024-token unrelated input agrees with its own historical displacement control. The earlier unaligned paths remain rejected.

| Phase | Prefix source | Reused tokens | Read ms | Request s |
| --- | --- | ---: | ---: | ---: |
| Cache disabled | miss | 0 | 5468 | 5.67 |
| Save checkpoint | miss | 0 | 5775 | 5.87 |
| Unrelated 1024 | miss | 0 | 2662 | 2.84 |
| Restore session p1 | ram | 2560 | 1225 | 1.33 |
| Repeat session p1 | snapshot | 2560 | 1068 | 1.17 |

`prefixn1-traces.csv` retains timing and proposal counters. The replay answered a specific correctness objection. It is an exploratory observation on a patterned prompt. A repeated multi-length workload, cold controls, tenant isolation, eviction, interruption and long-run memory accounting remain necessary. The private stage returned to 6n by `prefn1-return.jsonl` after verification.

### T03 tool integrity and cancellation, 17:20–17:29 CET

The paired numeric package `e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7` ran stock Q8, 262144 allocated, reset enabled. These requests exercise a serialized engine. The first stream invocation lacked explicit live consent and the second hit the freshness check after tokenizer preparation. Neither entered inference. Moved tokenizer construction before the fresh admission sample and repeated the source checks. The time bound was unchanged.

* `t03-stream-03` job `f555e7a5d0ad42dca1724418d969d521` recorded 88/88 expected outcomes, 77/77 exact aligned comparisons and 44 streamed requests. Each combination of direct/router, messages/chat-completions and buffered/streaming had 11 requests. 48 returned one call, 16 two calls, 24 no call. 80 distinct call IDs, zero tools executed and zero retry tokens. The regeneration path did not fire here. 252.86 s including first load and shutdown. HBM/junction/VrMem1 peaks 66/76/119. All 284 listed evidence digests rechecked.
* `t03-cancel-01` job `e6a0e2e3bfac4fafbf3aaa3d80f5cb10` disconnected once on each route, two cancellations in six requests. All three comparisons passed, including the succeeding request. 58.80 s and 52/59/108 peaks. 26 listed evidence files rechecked.

Both owners exited zero and drained. The sibling `.receipt.sha256` files pin live, hardware and diagnostic logs. These results cover tool formatting and disconnect recovery only. They give no independent slot count above one.

### B03 worker serialization, 17:29–17:32 CET

`t03-burst-01` ran stock numeric 6n, same digest as the cancellation run. Job `37b73fddbe074f18abe0d2ed2d1b9394`, 174.72 s, 67/76/119 peaks. 168 traced HTTP requests at 24 output budget, 42 streams, 156 exact comparisons. No invalid response or overlap recorded. The three ABA/BAB blocks per route and width compare one caller issuing all requests sequentially against the same requests released in parallel. Medians and percentile intervals resample complete blocks 10,000 times. All published queue times are medians across the parallel arm and exclude the separate stream audit. No p95 claim.

|Clients|Direct serial/parallel wall, 95% interval|Router serial/parallel wall, 95% interval|Direct engine queue ms|Proxy queue ms|
|---|---|---|---:|---:|
|1|1.0105 [0.9992,1.2151]|0.9984 [0.9983,0.9985]|0.00|0.00|
|2|0.9982 [0.9773,1.0038]|0.9983 [0.9904,1.0101]|222.34|224.36|
|4|1.0033 [1.0006,1.0040]|1.0001 [0.9357,1.0074]|670.05|736.63|

Both four-caller ratios missed the 1% minimum. The direct configuration queues inside the server and the proxy queues before forwarding. All 230 listed files checked. This is a queueing baseline, with one active target slot.

### Offline regrade and private actions on T03 outputs

The separate replay `tools/boot1511/realStream03.json` confirms all 88 native/wire pairs and the four expected HTTP 400 rejections, 27,304 prompt tokens, 1,256 visible tokens plus 88 EOS and zero discarded. The 80 proposed calls were subsequently replayed under the isolated local fixture, using 64 file reads and 16 lookups. The consumer executed exactly 80 actions and suppressed all 80 duplicate concurrent deliveries and all 80 redeliveries after restart. See `tools/boot1511/actions01/{race,restart}.json`. Five negative controls per phase. It had no access to the owner's working files.

Independent regrade `tools/boot1511/realCancel01.json` shows post-first-token cancellation after three direct and five routed commits. The succeeding 24-ID controls finished 412.006 ms and 424.867 ms after client disconnect. Prefill cancellation remains a different test.

### Evidence integrity and local save

`audit_weight7/REPORT.md` and `audit_slots8/REPORT.md` independently report 0 P0 and 0 P1 for the serial classification and replay and the two-row admission and receipt scopes, respectively. Prior contradictions include an omitted 8K reader record, inconsistent reported finish, impossible address-check counters and a reported end after native teardown. `prefix-health5` and `check_deep-split1.log` retain the regression runs.

The installed `vj save --help` unexpectedly performed a local save. Prior default behavior in save.py recorded a fixed coauthor string regardless of the actual caller. The local commits were hy41-flash c05528a, gpuq-coordinator 6d4a63f (existing documentation delta) and vegajet-ops c8518ab (one existing accuracy row). No files were pushed. The tool now parses options before any repository action, permits restricting saves to a single registered project and omits the stock coauthor for scoped saves. The local repair is vegajet-ops 8039ddc. The four regression cases, real help and scoped listing ran without making another save. Evidence is under `vj-save`.

### T04 rendering and tokenization, 17:32–17:44 CET

Job `84b6e14d0a844651afd9c3a815a8cfc8` (`t04-template-02`) used the same stock numeric host. 194 requests and 180 exact comparisons across the direct and proxy routes, zero invalid outputs. 678.68 s including cold start, cooldown and closure. Peaks 66/75/121. All 284 listed files checked. Three paired blocks used template hits against full rendering. The first block included ticket substitution, tool permutation and changed schema as miss probes. A hit reused 317 template IDs out of 347. No KV was shared and there was one active target slot.

|Clients|Direct host ratio, 95% block interval|Routed host ratio, 95% block interval|Direct full vs hit batch median s|Routed full vs hit batch median s|
|---|---|---|---|---|
|1|2.448 [2.186,2.483]|2.577 [2.360,2.709]|1.3444 vs 1.3394|1.3482 vs 1.3575|
|2|3.962 [2.188,5.343]|2.345 [2.307,2.415]|2.6997 vs 2.6909|2.6961 vs 2.6958|
|4|3.454 [1.222,4.677]|2.334 [2.177,2.408]|5.3664 vs 5.3906|5.3894 vs 5.3980|

The paired ratio covers rendering plus tokenization only. Batch wall medians here describe all observations per arm, four or five batches. Fast preprocessing did not consistently accelerate HTTP response. No end-to-end promotion.

### P01 native pair, 17:45 CET

Job `24806ec7bcae4c339234ed543b570b00`, `slots2a1`, returned BOUNDED_RAW_MATCH with outer drain verified. The direct exact route allocated two private 262,144-token histories and ran serial prefill on distinct 2,633 and 3,497 token prompts. Both rows participated in 12 common raw target passes. A second implementation checked the complete event bytes against two serial recordings per request. Each matched the reader, 252 tiles, 96 selection fragments, IDs and rank words on all three devices. No speculative verification, replay cache or overlay. Each prompt occupies only part of its allocation.

There were 4,917 address checks, 123 walk16 launches and 0 walk8, 424 RAS scans, 423 thermal pulses and 76 external samples. Peaks were 63 °C HBM, 76 °C junction and 115 raw on Card 48. Receipt SHA-256 `4b8fcfe5e41b2a2ad0ba85396aaa4f8b4e68d8f7960fb8f2e053e3c9bc868144`. The 57 entries in `slots2a1-proof1/index.json` verified under SHA-256 `ec8a61fbda81e1ea84ba3441f40555ea26cf1a76d0c3a04d3f774abc18f0842d`. Independent check in `q08-eval/slots-receipts/PAIR.md`. This small diagnostic establishes native overlap on two rows. It supplies no promoted throughput, HTTP concurrency, or filled-context result.

Independent T04 regrade `tools/boot1511/realTemplate01.json` verified 67,366 input IDs, 4,656 delivered, 60 ticket hits and 19,020 IDs reused. None of the six measured comparisons improved median end-to-end time by 1%.

### RAS evidence and rollback, 18:01 CET

The outer observer originally accepted a repeated kernel counter with the last value winning. No such input was observed on the machine. The strict reader now requires the exact UE, CE and (on UMC) DE set, unsigned 64-bit counts, the three expected BDF/UID pairs and unique thermal channels. This leaves gpuq, guard limits, kernel code and weights unchanged. On the previous pair an independent replay matched all 76 external samples, 424 internal scans and the admission frame. The raw original sysfs text is unavailable retrospectively. Evidence remains scoped to what was recorded.

`ras-check1.log` and `audit_ras1/REPORT.md` cover 121 local negative controls and 510 independently tested malformed cases plus 30 UE or DE failures. All failed before a process could be started. The independent pass applies only to the corrected external observer. `ras-builds/num7r-{a,b}` use parent e87958e5 with only telemetry.py and live.sha256 changed. They produce identical manifests d6f15984b240019dfa5300b7af6e8593879ed376c61d75a98711fa350ef5bbc9. Verified change, rollback and return in the three num7r JSONL stage logs. `ras-builds/raw6r-{a,b}` use the same change on c5f976dd and share digest 0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf.

### T01 and T03 direct versus router pilot, 18:02–18:05 CET

The initial direct submission was refused before its lease because the prior exact pair needed its diagnostic RESULT entered in the project ledger. The result was recorded with no speed credit before the next request.

|Lease|Job|Calls|Pilot passes|Peak HBM / junction / raw|Elapsed including setup and drain|
|---|---|---:|---:|---|---:|
|num7r-diag-direct-02|0819c885073e4410b751ae1e1522ea06|8|7|61 / 73 / 111|74.91 s|
|num7r-diag-router-01|7b14084248104e89bfb3b8bf365b48dd|8|7|62 / 75 / 113|71.53 s|

One high-mode codec answer exhausted 512 generated tokens. All four tool turns over the two routes passed. Pilot-only scoring has zero production task credit. The first comparator classified seven pairs as HOLD_DRIFT solely because different steps were slowest. The pinned host sorts the duration samples and reports only the five slowest positions (`tools/hy41_engine_rows.inc`, rows 557–561 on the baseline). `tools/num7r-route-check01-before.py` and `tools/route-delta1.json` preserve the prior logic and discrepancies.

The current comparator retains both timing lists, both full hashes and separate exact work hashes. Both sets must fit the actual step count together. With at most five draft steps, only order may differ. All eight pairs match IDs, full rank words, end reasons, output, tool payloads and deterministic work counters. Evidence in `tools/num7r-route-check03`, `tools/route-fixture-r3` and independent replay `tools/boot1511/rr7_01`. The latter reproduced the timing separation before adding the joint position bound. These pilots do not estimate task throughput.

### Full direct diagnostic and native serving controls, 18:05–18:21 CET

`num7r-diag-direct-04` used job `758f73bfd7854b33b544a5bb92bc52f0`. Job drained, service exit 0. The external receipt is `07e7ae35c28169d94a523bdd12749af3709a88b1d64bd7a8d879ce0b8fce99bf`. The external observer logged 551 samples with at most 1.082 s between samples. Peak HBM, junction and raw VrMem1 were 68, 79 and 120. Two pause/resume intervals totaled 13.360 s. All waiting counts against elapsed times.

|Denominator|Numerator|Time|Rate|
|---|---:|---:|---:|
|Native decode after first commit, including EOS|19,228|104.3952 s|184.18 tok/s|
|Sum of HTTP request intervals|19,241 emitted|302.175 s|63.68 tok/s|
|First start through last response with admission waits|19,241 emitted|521.828 s|36.87 tok/s|
|Lease, setup, collection and drain|19,241 emitted|576.988 s|33.35 tok/s|

The 60 paired prompts comprised 60,218 total input tokens over 120 turns with a 512-token generation cap. The request latency median was 1.561 s and p95 was 7.655 s. The structural grader passed 47/60 high and 49/60 no_think. Of these 36 passed both modes. All 24 weather calls passed. High hit the length limit on all 12 codec prompts. No_think passed only 3 of 12 reasoning prompts. Resampling paired prompts 10,000 times gave a no_think advantage of 3.33 percentage points with a 95% interval from −11.67 to +20.00. These results neither select a mode nor count toward natural task completion. See `tools/boot1511/diagFull01.json` and `tools/boot1511/diagFull01-accounting.json`.

`audit_serve1/REPORT.md` found a normal shutdown signal could skip the native DRAIN. A new private owner sends a one-use drain frame on its inherited pipe. Interrupts retain the guard's immediate group stop. Two independent builds at `slots/serve/sealed-tag-{a3,b3}` produced identical inventory aa2fda20 and runtime a6357e39. The unchanged pulse supervisor remains ab376b29. `slots/serve/control-1.json` tests 20 synthetic process lifetimes, 28 CLI selections and seven malformed keys or descriptor cases. `slots/serve/http-test-5/result.json` records 30 real loopback responses and 92 refusals, backed by an explicitly synthetic CPU rank driver. This has no GPU speed or capacity credit. Independent reviews `audit_slots11` and `audit_stripe3` held the four-way probe at v2j pending checks of startup durations, slab checkpoint records and outer observation ordering.

### Full router comparison, 18:16–18:27 CET

`num7r-diag-router-02` completed all 120 turns on job `5f16fcfa4a53431fb6100bdc9a62609b`. Lease ended drained, service exit 0. External receipt 2ae813a2571d05c6497f9e5f2cdaff83f9b20151a3b0dc863739e94dd1b63a3e, 579 hardware measurements, worst gap 1.0841 s, peaks 67/77/120. The guard published zero pause frames. Admission cooling between requests still consumed time.

The paired checker `tools/num7r-route-full01/summary.json` (8e5a8b3889d2c273151bdceaf04497e41ab4d6567ad2f1827a4f206a31ad308e) and independent `tools/boot1511/rr7_IndependentFull01.json` matched all 120 deterministic traces and outputs. The slowest five draft timings changed order in 95 turns and membership in 73. Both lists are preserved separately. There were 24/24 valid calls, 47/60 high and 49/60 no_think. Native decode produced 19,228 after-first commitments in 97.2382 s, or 197.74 tok/s. The service emitted 19,241 IDs in 283.963 s of HTTP calls (67.76 tok/s). The elapsed interval from first start to last response was 553.652 s and total time 608.052 s (31.64 emitted tok/s). Median request time was 1.548 s and p95 was 7.167 s. Timing differences between these two individual leases do not support release or routing selection.

After the native close fix an independent CPU reviewer reproduced an incomplete body with a delayed HTTP consumer in A3. A4/B4 now hold request admission through the last response flush and latch direct adapter interruption. Both assembled to cce020a878f98a50072985d7964c2172fcfea2d09402530ae333208d5600d576. The controls `slots/serve/{control-2.json,delivery-1.out,http-test-6/result.json,bind-1.log,policy-2.log}` include 20 process cases, 28 CLI selections, eight delayed or interrupted deliveries, 30 response streams, 92 refusals, 450 altered wire receipts and 286 command/selector changes. `audit_serve3/REPORT.md` found zero P0/P1 on the private handler. Two P2 limitations remain for that profile. A TCP write-half shutdown counts as a disconnect. A late interrupt sent solely to the guard after the adapter exits may escape detection. Neither closed synthetic service trials nor those transport checks establish physical GPU overlap.

## Repeated raw read at 65,536 on RAS observer 6R

Lease `edcae1c04ed448178bc52d722088c6b4` completed and drained. Receipt `raw64r1/live.json` has SHA-256 `9928a00d047fe272bd5514dbc6f71d91071b9d5d375110de1910c0c620158cf2`. The two independent cache misses produced all 24 IDs and 72 rank-best words exactly on a repeating prompt in the 1,048,576 allocation. No drafts. Each run timed the 23 intervals after the first token. The cold and repeat reads took 237.597 and 293.701 seconds (275.8 and 223.1 input tokens/s). Decode took 215.8 and 207.3 ms (106.6 and 111.0 tokens/s). See `raw64r1-metric.csv`. The 596.822 s lease included 3,968 high-rate thermal records with 282 marked paused and 571 outer readings. Peaks were 64 °C HBM, 77 °C junction, Card 48 raw 122. The second read was slower. These timings describe a short repetitive control only. A 65,536-token coding benchmark requires different prompts and sustained generation.

## Paired timing cross-check and stock checkpoint canary

The high-rate producer waits at least 2 ms between the two metadata observations of a sensor pair. `tools/hy41/campaign/paired_clock.py` checks this minimum, possible 150 ms poll schedules, the initial admission frame, transition records, exact streams, receipts and the external observer files. `clock-proof-1/check.json` regraded 25,671 samples over 16 completed leases. The shortest publication took 3,624,730 ns. `clock-proof-2/test.log` records 125 rejected counterexamples. These checks supplement the live hardware and queue gates.

The pause signal in `raw64r1` was asserted for 42.3249 to 42.3301 seconds during the repeat. This bound follows from the sample and publication timestamps on both transitions. It measures the guard state, without attributing every nanosecond to a lost GPU launch. No price or throughput calculation subtracts it.

`g7r-probe1` used TP3, stock Q8, 262,144 allocated tokens, reset enabled, two uncached controls and two session turns replicated on the paired G pack. The B prompt reused exactly 1,024 of 1,405 tokens. Its read fell from 3,051 to 1,564 ms including the restore. The A prompt took 3,009 ms uncached and 3,289 ms including two captures. All four outputs had eight IDs. Both comparisons passed, peak readings 59/71/111, no pauses. The scope was a short deterministic control. The verified job `4890066d47a34f6d9ecb03997e4dd0ce` completed and drained in 65.951 s. The external receipt is `c14bb708b67073f7914ff745e58712c30161cf721208a5866a69a15ccd00e013`. `g7r-probe1-gate.json` and `g7r-probe1-archive2-gate.json` match byte for byte. `g7r-reader-v2/reader.sha256` has SHA-256 `28f21fe5089e0fe2397d4af59462ff0280fda9622f9b0c4e8f41689703d6ea39`. The reader verifies the original path inventory and hashes the archived acquisition scripts. Its first relocation test in v1 failed on the absolute path to live.py. The acquisition files were kept intact.

## G session checks in both orders

With drafting disabled, the 27-turn forward run `82d7a1a301624863a6ba01c31bfda0b5` and 27-turn reverse run `5432d4cf6e4b4bdf98e309801cabdd42` both drained. The full sequence, including the initial four-turn probe, passed all 52 comparison records in the independent replay. Each full run had 21 within-run comparisons. The nine prompts cover continuation, rewind, edit, branching, isolation, cache disabled, normal reuse and forced misses. The 1,342–3,499 token inputs have eight-token budgets. This verifies short Q8 session restoration in one process. It leaves large stripe boundaries, drafted replay and encrypted process restarts open.

The full orders restored 11,008 and 7,936 rows. Across 18 session turns, 14 were hits. They loaded 2,825,699,328 bytes in 1.192 s and captured 4,018,747,392 bytes in 3.422 s. Total client times across 18 turns per mode were 155.59 s uncached, 124.93 s in session mode and 208.47 s with forced misses. The two leases took 311.97 and 359.34 seconds, with guard pause intervals of about 15.31 and 47.58 seconds respectively. Peaks were 68/77/120 and 68/76/120. The fixed mode order and differing pauses preclude a speed claim.

External hashes for `g7r-all1/live.json` and `g7r-reverse1/live.json` are `ccf37d803c762d92699937b36e050743fe95860a3d771327841bea893345de47` and `feefaa7a2a770052f30d4fe3afa6151f6f69f0fe7f5ad7118a5922da1df13132`. The pinned v2 replay wrote `g7r-both1-gate.json` with SHA-256 `d8866ba852fef13ba717e29c8c11b9ed715c5b34b2e2cc829b7f05a3efc60115`. `campaign/g_costs.py` wrote `g7r-both1-stats1/costs.json` with SHA-256 `5bb215b86e91ed03598a1698765f1c7fc7d0cdcc2a3b5282170e7ecca34a742a`.

## P02 four independent histories in a single TP3 target pass

Job `b3d6fd6f2e0d42c38b30c63473805e8e` (`slots4a1`) was an IronGate exactness probe. It used the real stock Q8 host, four private 262,144-token reservations and four different prompts of lengths 2,306, 2,177, 3,497 and 2,633 in reverse order. All four clients advanced together on 12 of 12 target steps. Every one of the 48 committed token IDs, 144 rank-best score words, and the complete normalized trace of tiles and selections matched both serial reference orders. The 36 extra striped allocations, 12 per rank at 154,497,024 bytes each, were all released. The minimum free space beyond the 200 MiB reserve was 188,492,800 bytes (179.76 MiB). There were 17,571 checked launches, 123 walk16 and zero walk8 transfers. All 517 paired publications, 518 RAS records and 90 outer readings survived validation. Peak HBM, junction and raw readings were 66/76/116.

The reads were serialized, taking 4.492, 4.246, 7.285 and 6.616 s. The interval from first to last shared completion spanned 675.404 ms for 44 more committed IDs (65.15 aggregate IDs/s, 16.29 per row). W2 gave 120.12 aggregate over 22 IDs after the first step. These rates are direct trace diagnostics with different workloads and address checks. Neither the speed target nor the full-length service test is satisfied. See `slots/serve/full/anchor-v2.json` (SHA-256 `55e169bbf687fb2284df9821eb633d70dbb6ad8c3dd1c5977a048d6bca2e9948`). The independent reader bound both complete archives. The receipt digest is `10d70f4da1a346d0b30430129e07834e0570a5831c9bae60ab07f69c8028ebbd`, the 74-entry index digest `c9fb52a7d48b90f98c68d59184e945598506e04915b026b0783f41d7a7f02246`.

## Incomplete 258,048-token historical depth read

`stock262depth1`, job `d03d9052b8e141aebbdfda705ee8911f`, used current stock Q8 with drafting, the 262,144 allocation and a 4,096-token output budget. At 19:00:47 CET the paired watcher explicitly refused a change in the observed files or writer markers during acquisition. No successful completion, score or speed. The final successful pulse was number 1740. Reported maxima before the refusal were 64/76/121. The native supervisor returned 75 and the queue confirmed drainage at 262.414 s wall. The missing shutdown record and disconnected client are recorded as failures. No thermal limit or monitor was changed. The incomplete receipt SHA-256 is `8d9b1a0ab686147084751a7bbc95a36aa6f2825bcf5a3c95b03de86ef07feb65`. The two independent watcher files are published using successive renames. The supplementary trace `refusal262/metadata-1.jsonl` records only passive publication metadata from a later interval and cannot identify the precise interleaving in this run.

Worktree checkpoints `3bb090a5af3c0afb38da535748df18527a0973d9` and `cb026d3ba394432c0458c83db844857a4fb9d395` preserve the pre-integration acquisition sources and the bounded private HTTP collector with strict observer checks. Neither checkpoint modifies the release checkout.

## P01 and P02 via separate HTTP clients

Both jobs used the A4 private service on the TP3 target. Four distinct Q8 prompts of 2,177–3,497 tokens each had 12-token budgets. Drafting was off. One two-client job used A/B then D/C. One four-client job used A/B/C/D then D/C/B/A. The independent timeline in `q08-eval/slothttp/native-check-1.json` (SHA-256 `0383a6f7ec46384a525a48442c89b381032ef2bfa25875ad730383e390e20280`) matched all 4,356 native records after normalizing case tags against **both** serial orders. It checked the 144 output IDs and 432 rank-best records and placed every full-width target pass inside the intersection of its HTTP calls. These are shared target passes in the native host. They do not measure separate GPU kernel timelines.

| Callers | Job | HTTP overlap per wave, s | Full-width passes | Joint commits / span, ms | Aggregate IDs/s during full-width passes | Peak HBM/junction/raw |
|---|---|---|---|---|---|---|
| 2 | `8ac2be9353084abf885db95015df8fdf` | 13.0266, 11.9819 | 11 + 11 | 44 / 375.305 | 117.24 | 64/76/113 |
| 4 | `32ab736beebc406a9598839758f82575` | 26.0396, 40.0734 | 9 + 9 | 72 / 911.145 | 79.02 | 66/77/117 |

The output rate column excludes serialized prompt reads, other partial-width passes, setup and drain. The two-client and four-client jobs took 79.489 and 119.455 seconds including setup and drain, producing 48 and 96 IDs. The second job loaded twice as many prompts. Neither observation is a fixed-work comparison, a filled 262,144-token run, or eligible for speed credit. Address checks numbered 17,946 and 89,970 and walk checks 246 and 1,230. The four-client owner released all 36 striped allocations. No high-rate publications indicated a pause. Both owners and HTTP servers drained normally. The two sidecar receipt hashes are `d57767f30741567ce8d9e935cc3c4d483ae06f0e85fe3612b28f17163a3ffc16` and `0ff41f9d5fd41a3a77d1dda5d1acd5e42bc475a69c5fd9285f7a388adb443925`.

The original request journal records typed payloads, received response bytes and call spans. It has no separate send-return timestamp. Initial replay could accept a contradictory queue duration if all corresponding hashes were regenerated. A stronger regrade now checks a common feasible ordering for writer, queue, native acceptance, first-token and caller clocks, UUIDs, startup epoch and idle completion identity. The same originals passed. 52 coordinated mutations failed, including 40 that formerly passed. The added CPU tests cover 5,005 rounding windows and 5,000 clock schedules. See `slots/serve/causal-1` and `q08-eval/slothttp/causal`. The two model jobs used the original pinned acquisition code.

## T02 real two-tool workflow and T01 code sentry

The two T02 jobs replayed the same predeclared tool task in strip, preserve, strip order. All six workflows completed both actions and passed the final receipt. All nine model turns matched between routes, including native rank-best scores and state. Preserving reasoning input is a quality-path change. It raised total input from 1,038 to 1,442 tokens while reducing generated output from 426 to 325. It was slower than the mean of the two surrounding controls by 8.91% direct and 10.35% routed on this one task. No workflow was retried.

| Route | Strip s | Preserve s | Strip s | Supervised s | Peak HBM/junction/raw |
|---|---|---|---|---|---|
| Direct | 5.999686 | 6.342490 | 5.647982 | 70.289 | 64/74/118 |
| Router | 5.993663 | 6.419023 | 5.640831 | 71.513 | 63/74/117 |

The physical jobs `d2e965ec880349dfbf6ee9c35a7e0dc1` and `37ec497ffc5c45d6aa8475ee11675955` had 460 and 468 paired records and no pauses. Live receipt hashes `4ae059a2e438823fd0c33731e70fa3652787170f699aeba664479156a2b6439a` and `87dc33807d6bfcbe81cab625db32a75a2e3fc1a51f21b5fa091a62391e5633ea` bind the direct and routed runs. The independent regrade `tools/boot1511/reasoningReviewLive02.json` has SHA-256 `21d3d24fa6b3571192b98851fda0b9fe014607f226a6ac3d5062317b2ea09fb1`. Its accounting is in `tools/boot1511/t02RealRates01.json` with SHA-256 `51dd09bfd665fa8f8a9c6003414421022cdaf74f0b813f0bacffc48e9e15be01`.

`num7r-fix-direct-01`, job `d5390f942ce8450e959502d2b107665a`, passed all 11 executable checks in each of the three predeclared trials of one fix. The two high-reasoning controls emitted 1,299 IDs each in 8.361 and 8.007 seconds. The no-thinking arm used 42 IDs in 0.896 s. All answers were graded. The two high controls matched. One selected ID cannot support a quality or solved-per-hour conclusion. The lease took 71.592 seconds with peaks 64/73/118. The receipt and summary SHA-256 are `ebaaae2c7e6fd0ff225be24f94bb0a90d967fd08e210034148a8718387ca82bb` and `245f01842bf41b9a3068c8c76c33d529c15e823ce0e8fc05d3b0889df4dee915`. The held-out confirmation is separate.

## Offline guard, stage and build evidence after the 258048 interruption

The hardware run `stock262depth1` remains incomplete. The file watcher can publish its two files across a read transaction. No missing or mixed temperature can authorize further launches. The alternative in `tools/hy41/thermal/quiet.py` left 18 potentially inconsistent reads among 96,859 passive timing probes (`refusal262/quiet-1.log`). Timing hints alone cannot close this window. This alternative stays off.

The separate C++20 reader in `tools/hy41/thermal/acquire.cpp` uses directory metadata, two scans separated by 2 ms and an 80 ms bound on acquisition. Only a version change or pending temporary before opening a file can defer the start of acquisition. It reads through two verified, no-follow descriptors and checks sizes, identities, contents and final versions. A changed input after opening, stale data or other failure stops the run. The existing watcher, raw 122 pause, raw 116 resume, raw 126 stop and freshness deadlines remain in force. The native reader and generated supervisor have SHA-256 `048ad282a027ed33432868767676f6ae120d945bebd22c6125883527c5962b6d` and `2736f094a991ea165805bfec4e3f14a5c96aa701de82af63323f1a97e1645de0`.

* Optimized and sanitizer tests rejected 148 injected faults apiece with no partial delivery or descriptor leaks in `refusal262/tests-1/`. The independent review in `audit_6u1/REPORT.md` found zero P0 or P1 defects in this change. A brief frame visibility interval at the publication deadline remains a limitation. The native launch check is separate.
* In 360 seconds of file-only observation, `refusal262/pair-1.jsonl` contains 103,005 independent probes. There were 103,001 accepted pairs, 495 extra 2 ms waits before opening and four terminal refusals at stages 5 and 8. None of the accepted values disagreed or was stale. Native acquisition median was 38.63 microseconds and p99 was 127.493 microseconds. The probe count describes independent file observations. It does not give a guarantee for a lease lasting hours.
* The raw and numeric candidate manifest hashes are `61f152b32fd95d8dd93a7f360a6e3b0c7633925b74a4141e8eb1f8e89a8c5dc7` and `882a44c1941fe0d292943d2dc6254820b66420108c54a96bc6f4eaf8916cdec8`. Only the supervisor, reader and their manifests changed from the corresponding strict RAS packages. `refusal262/variant-a-b.json` (SHA-256 `f73a5e0707aa6fa2d5f81eb1b10e94f83af37a4df046d1c39e2da0758228c9f4`) records fourteen additional offline package pairs with identical corresponding manifests. Only named candidates with dedicated admission checks may run.
* Activation now permits only owner-only 0700 direct `*-candidate` copies under the private campaign directory and a separate new log. Writing over the historical inventories or exchanging a 0500 archive was rejected. Inverse exchange now validates both restored packages on postcheck failure. The first and second reviews identified the read-only and writable archive hazards. `refusal262/activation-3.log` passed 30 refusals, marker preservation, rollback and a double exchange. `audit_uadmit3/REPORT.md` found zero P0 or P1 in this scope and independently rejected 22 writable archive fixtures.

### Reproducing the unified baseline

Run `python3 -IB tools/hy41/campaign/unified_build.py LABEL` twice with distinct fresh labels in the isolated VegaJet checkout, then `python3 -IB tools/hy41/campaign/check_unified_build.py LABEL_A LABEL_B`. Both builds use the offline single-job C++20 Spine and HY41 paths through `vegajet-run`, the pinned target and ROCm toolchain, and the same deterministic padding and instrumented heat controls as the strict RAS stock package. The 198 existing tuned HSACOs were retained byte for byte in the two kernel directories. The two additional inventory files are also identical. The normal native loader registers 197 modules per rank.

Two unpinned clean builds (`unified-a1`, `unified-b1`) differed only in the inspected shared indexer artifact. Removing the HIP compilation identifier changed read-only data. Giving this single translation unit its source digest prefix `5405031a02301d11` preserved both the device instructions and read-only data of the unpinned builds. The first regrade passed the HIP bundle to llvm-objcopy directly, which rejected the format. The corrected regrade extracts the gfx906 ELF first. It compared all four builds, verified both manifests of every HY41 archive and checked the two Spine test results.

The new pair `unified-a2`, `unified-b2` matched in the archive seal, native host, 200 inventory files, both Spine test executables, static library and bundled gfx906 indexer. Both clean builds passed all five Spine v2 groups. The combined check with `--prior a1 b1` replayed identically with SHA-256 `40a3fae5d8a9997b4088e81ff6f2b4a06fed65cf13cb572782725c90acbd3e13` for `unified-proof-2.json`. The HY41 stock seal is `0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf`. The indexer SHA-256 is `790cf596f76ef977b0175dbe1832487598decf3843077e9ebccb98197c062bb7`. This comparison establishes offline build reproducibility. No speed or capacity credit follows from it.

### HTTP evidence

The independent regrade in `q08-eval/slothttp/REPORT.md` (SHA-256 `b6d8ad5a563c5fdcb8995d6a46842fd476542b29b819b93978db42a258783ce5`) accepted the two archived short sessions. It rejected 237 native and 52 coordinated HTTP evidence mutations. The prospective outbound send journal was added after those sessions. The new CPU tests under `slots/serve/delivery-1/` exercised real loopback clients, recorded header and POST timings and checked the subsequent regrade. They rejected 132 corruptions in the send journal, 192 group errors, 484 HTTP mutations, 300 outer evidence mutations and 56 handler counterexamples. These stricter prospective criteria apply only to new receipts. Earlier receipts retain their own regrade code and limits.

## Final authorized stock pilot and shutdown, 19:13–19:58 CET

The owner limited device work to the pilot in progress. The direct stock Q8 pilot `num7r-primary-direct-01` completed all 60 tasks on TP3. Job `f6d68899bf4245ff8936aaa9ddbb7705` returned zero, the server exited zero, and the queue recorded drain. The receipt and two external observer channels passed SHA-256 verification against `num7r-primary-direct-01.receipt.sha256`. All 10 recorded evidence files matched. The observed HBM, junction and Card 48 VrMem1 maxima were 68 °C, 78 °C and raw 122. The observer produced 2516 hardware samples with maximum gap 1.099 s rounded upward. Paired timing checks covered 17526 guard pulses. Pause coverage was bounded at 466.61–466.75 s. Admission cooling totaled 252.08 s. The two measurements can overlap.

The [pilot report](PILOT.md) records 56/60 solved, 20/24 code, 24 valid tool actions and all four failures. The official regrade in `final-1837/primary-summary-01.json` used the original pinned NUM7R package before restoring the stage. There were no repeated arms, so `tasks/collect.py` required `OBSERVATION_ONLY`. The initial supplemental rate reader rejected this valid standalone status in `final-1837/rates-01.log`. Local commit `d926465a` corrected the reporter only. Standalone records must have zero pairs, zero parity checks, no intact brackets and no eligibility for confirmation. Paired records still require matching control data. Regression checks passed on two earlier leases, 105 refusals, nine excluded rosters and known interval controls. `final-1837/rates-02.json` yielded 27.24 verified coding solves/hour over 2643.022 s. An independent sum using the original CPU start and final nanosecond stamps reproduced the rates. The earlier coding-window field of 95.21 solves/hour excludes the other 36 tasks and overhead. Keep that separate from the complete workload. No GPU rerun, grade alteration or promotion occurred.

After regrade, `num7r-primary-restore.jsonl` verified both seals. Private staging returned to the previous stock package `0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf`. The NUM7R package is retained in `raw6r-candidate` with the original pilot seal. The campaign blower override returned to auto via gpuq, recorded in `final-1837/hyper-restore.log`. A separate Qwen reservation took the queue after HY41. The Pi readiness check reported no HY41 listener. No further HY41 work was queued, scheduled or served.

## Evening sprint: `Serve::Brake` fix, `175 W` vs `200 W` power-cap comparison (20:10–21:05 CET)

Root-cause profiling (`HY41_PRE_INTERVALS=1`) proved that the 477 → 237–256 tok/s prefill drop was caused by `Serve::Brake` (`core/hy41_serve.hpp`): `chip=75 °C`, `up=4/down=1`, `rest=0`, and a `2×` (`prompt_rows/64`) multiplier in `prompt.breathe` accumulated ~250 ms/batch of `sleep_for` while pure GPU `fence_us` stayed flat at `269–288 ms/batch` (`444–476 tok/s`) from 8K through 64K.

Aligned thermal thresholds in the private worktree (`watch.cpp`, `heat_frame.hpp`, `guarded.py`, `hy41_serve.py`, `patch_heat.py`, `pi/hy41.mjs`): Junction `88/78/95 °C`, HBM `71/64/75 °C`, internal `VrMem1` `131/126/133` (right under the untouched root `133` watcher), `Serve::Brake` `chip=84 / memory=69 / vrmem=135` (`up=2/down=2/rest=5`, removed `2×` multiplier, retained `62/66 °C` HBM repack cooldown in `warm()`/`switch_ms()`).

| Power cap & build | Workload | Prefill | Decode | Peak HBM / jct / VrMem1 | Outcome (ECC) |
|---|---|---:|---:|---|---|
| `200 W` (`hy41-brakefix-v2`) | 8K cold (7,935 tok) | `463.6 tok/s` (`17.1 s`) | `207.4 tok/s` | `65 / 74 / 117` | Pass (`0 UE / 0 DE`) |
| `200 W` (`hy41-brakefix-v2`) | 32K cold (32,151 tok) | `269 ms/batch` `fence_us` | — | `75 / 85 / 123` | Hit `75 °C` HBM stop on weight-repack (`0 UE / 0 DE`) |
| `175 W` (`hy41-brakefix-v3`) | 8K cold (7,935 tok) | `441.5 tok/s` (`17.97 s`) | `203.7 tok/s` | `63 / 71 / 117` | Pass (`0 UE / 0 DE`) |
| `175 W` (`hy41-brakefix-v3`) | 32K cold (`pilot-document-00`) | `358.6 tok/s` (`89.6 s`, +38.2% vs baseline) | `172.0 tok/s` | `70 / 78 / 123` | `solved=True` (`0 UE / 0 DE`) |
| `175 W` (`hy41-brakefix` live cache) | 8K / 32K / 64K warm repeat | `52 / 78 / 51 ms` (`152.6K / 412.2K / 1.26M eff tok/s`) | `156.9–175.6 tok/s` | `62–67 / 71–76 / 112–121` | Pass (`0 UE / 0 DE`) |

**Decision:** Keep HY4.1 Flash at **`175 W`** (`gpuq --power-cap 175`) for now. `200 W` offers only ~2.8% faster raw GPU compute while running HBM 8–11 °C hotter into the `75 °C` HBM ceiling. Once workstation cooling is upgraded, wattage can be raised back toward `200 W+`.

### Final `power175_v3` 64K Verification & Active Promotion (2026-12-29 21:11 CET)
- **`power175_v3` (`hy41-brakefix-v3`, `hy41_flash` SHA-256 `29639f29ecdc7f14e65d394a5c711a1b71d89ccca1d6fca8d6ee8f64e8e32069`, `175 W`):**
  - `8K_cold` (7,935 tok, 0 cached): **441.5 tok/s** prefill (`17.97 s`), **203.7 tok/s** decode, temp `[63, 71, 117]`
  - `32K_doc0_cold` (32,151 tok, 0 cached): **358.6 tok/s** prefill (`89.65 s`, **+38.2%** vs 124.0 s baseline), **172.0 tok/s** decode, `solved=True`, temp `[70, 78, 123]`
  - `32K_doc0_warm` (32,151 tok, 0 cached): **307.0 tok/s** prefill (`104.7 s`), **166.3 tok/s** decode, `solved=True`, temp `[69, 79, 125]`
  - `64K_cold` (64,330 tok, 0 cached): **298.8 tok/s** prefill (`215.3 s`), **172.8 tok/s** decode, temp `[66, 75, 124]`
  - `64K_warm` (64,330 tok, 0 cached): **298.2 tok/s** prefill (`215.7 s`), **173.5 tok/s** decode, temp `[66, 75, 125]`
  - Peak across full run: HBM **70 °C**, Junction **84 °C**, `VrMem1` raw **126**; `address check: 14130 launches PASS`, `0 UE / 0 DE`, `engine ended with 0`.
- **Promoted as active HY4.1 Flash build:** `/srv/dev/opt/vegajet-hy41/current -> hy41-brakefix-v3` (`vegajet-hy41 --dry-run` PASS, `card.sh live` locked to `--power-cap ${HY41_POWER_CAP:-175}`, live prefix cache enabled, `reasoning_effort=max` default + live effort toggle).
