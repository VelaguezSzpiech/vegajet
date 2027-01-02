# IronGate loop: reference (read a section when its step needs it)

## Forecast every kernel on the CPU first (any model, new on 2026-12-25)
`/srv/dev/projects/irongate/sim/forecast PROGRAM ARGS...` runs your probe unchanged on a simulated MI50: the real .hsaco, instruction by instruction, with real weights. It prints the time of every kernel, which part of the card limits it, and the probe's own exactness checks. No card, no queue, usually seconds to two minutes.
- Newest version: last line of `sim/VERSIONS` (3d90b9a1ce3b on 2026-12-25: also reports bad addresses and missing waits). New forecasts need it, the gate refuses older ones.
- Accuracy (measured with 8a40d2d72d96): 6 to 8 % mean error on cases left out of the choice of constants. Still too fast by 15 to 30 % for one-row gate/up Q1_0, IQ1_S and the output head. Differences between two versions: within about 3 % of the kernel's time.
- This replaces trying variants on the cards. Build ten variants, forecast all, send only the best one.
- Read `busy` before inventing: the largest share limits the kernel. When two parts are near 90 %, a change must relieve both.
- Gate: run it for the current and the new kernel with `SUMMARY=lane/work/base.json` / `new.json`, then in the proof part `"now_us": measured per layer, "simulated": {"base": {"log": "lane/work/base.json", "kernels": {"NAME@GROUPS": launches}}, "new": {...}}`. It books the simulated share of now_us minus 3 %, instead of the rules by kind of change below.
- A forecast is not a measurement. The card run still decides; put its number next to the forecast in TRIALS.md, and report every miss above 15 %.
- Costs found by measurement: 8-byte loads from card memory cost as much as 16-byte loads; an 8- or 16-byte local read at an unaligned address costs 64 cycles instead of 4 or 8; swizzle 2.2, bpermute 6.1. Table and limits: `/srv/dev/projects/irongate/sim/README.md`.
- Not covered: exchange between cards, host time, PCIe, heat. For those use the trace of the whole step.
- Pause long simulations while a three-card run holds the cards: they disturb its timing.

## What a change is worth (any model on these cards, measured on three engines, 2026-12-25)
Calculate, never claim. `ram-prove` only subtracts the claim from the baseline: `PROVED` is no forecast.
- Dense kernel: `us = 3.1 per launch + bytes / 897 GB/s + 0.45 per M weights to unpack Q4_K, Q5_K, Q6_K`, and for every further row `0.7 + 0.39 per M weights` with FP32 products or `0.15` with int8 dot products. On a model it has never seen: one row 6 to 12 % mean error, several rows 25 to 52 %.
- Expert kernel: `3.1 + weights x rows / speed of the format` (IQ1_S 0.65, IQ2_S 1.0, IQ2_XXS 1.05, IQ3 1.0, IQ4_XS 1.2 T weights/s). Kernel left out: 9 % mean error. Transfer to another model is untested.
- Before writing any kernel: `python3 /srv/dev/projects/irongate/judge.py KIND NOW_US COUNT '{"bytes":N,"weights":N,"format":"Q5_K","rows":1}'`. It gives the most that is reachable and what may be booked.
- Tools in `/srv/dev/projects/ds41-iq1m/gate/math_engine`: `python3 -m engine.kernel_model time FORMAT WEIGHTS BYTES ROWS`, `... saving '{"launches": 2}'`. A new format or model: print `COST class=q8_dense format=Q5_K weights=N bytes=N rows=1 launches=1 us=X name=t` in one card log, then `tools/build_kernel_obs.py` and `engine.kernel_model fit`.

| Kind of change | Measured / claimed | Rule |
|---|---|---|
| same work, fewer instructions, tables, look-ahead | about 0 in 6 of 6 | no credit by kind; credit only through `simulated` base and new, or an own card measurement (Q1_0 tables did win: 248 -> 90 us) |
| dependent launches fused, groups wait inside | -1.2 to 0.75, median below 0 | no credit by kind; credit only through `simulated` base and new, or an own card measurement. Newer: two stages in one launch 26.7 -> 21.3 us (ovl1), prompt launches joined 124.8 forecast, 116.6 ms measured (side1) |
| independent launches share one | 1.2 (one case) | launches x 2.9 us |
| second hardware queue | 0.75 to 1.0 on a slow base, 0 on the fast build | only while a trace shows idle time it can fill |

What 110 changes on Qwen4, Nano, DeepSeek and Hy4.1 did (`python3 -m engine.outcomes`, data in `catalogs/OUTCOMES.json`; faster = more than 1 %):

| Kind | Faster | Median | Rule |
|---|---|---|---|
| one thread, group or pass per row made parallel | 7 of 7 | +82 % | look for these first |
| value computed once instead of per group, row or layer | 5 of 5 | +27 % | look for these first |
| fewer bytes read or sent | 5 of 6 | +15 % | yes |
| code, arguments in card memory | 3 of 4 | +1 %, up to +12 % | yes, once |
| several outputs or rows share one read | 10 of 16 | +14 %, worst 6.6 times slower | measure it alone first |
| other number of groups or waves | 5 of 9 | +2 % | measure it alone first |
| reads requested earlier, deeper pipeline | 7 of 15 | 0 % | measure; often slower with 16 or more rows |
| overlap, early sends | 4 of 9 | 0 % | measure |
| dependent launches fused | 3 of 14 | -2 % | no |
| work split into more passes | 0 of 7 | -6 % | no |
| same reads, fewer instructions, tables | 2 of 9 | -7 % | no |

Judged only by the other engines, the clear yes/no answers were right in 36 of 49 cases; 61 of 110 cases stayed open. So a yes is a reason to build, never a measured gain. Add every new before/after pair to `tools/build_outcomes.py`, also the failures.

A CPU check of a rewritten model proves nothing about the kernel: compile the new kernel source for the CPU, real weights, bit for bit, same `-ffp-contract`.
A switch that cannot be activated must stop the program. Update these numbers when a run contradicts them.

## Start for any model: time from its own weights
`python3 /srv/dev/projects/irongate/plan.py MODEL_DIR [--rows N] [--measured MS]` reads the GGUF or safetensors header and lists what every matrix costs on the three MI50, largest first. No model is built in.
Compare each kernel of your profile with its line: far above it = the block to work on. The part "not explained by the matrices" is attention, exchange, norms, host and waiting: no weight kernel can save it.
Qwen4: gates and QKV 391 us (measured 392). Several rows: experts are counted as if every row used others (upper bound). `?` marks formats without an own timing; time one and add it. Weights in RAM are not covered. It assumes one launch per matrix and an even split over the cards.

## Traps that cost runs
| Trap | Prevention |
|---|---|
| kernel not in the table compiled into the program (at least 13 runs in two projects, the most frequent real fault) | regenerate `hsaco_gates.inc` whenever `hsaco_gates.txt` is newer; keep `obj/` beside the program |
| wrong or missing file, module without a helper kernel (`kfd_memcpy_u32`) | check the exact file list on the CPU; every exit prints its reason |
| state left over from the previous arm of the same load (draft2: drafter not reset, "commit is not contiguous") | the CPU test runs two arms after each other through the same objects |
| the same wrong number again (1.4114e-02 in three runs, 8.588e-02 in two) | it is a fixed error in code or probe: reproduce it on the CPU, no further run |
| run queued before a check existed (s16_1200b) | run `preflight.py` on waiting jobs again after every new check |
| pause or limit inherited from a run at another position (6 s at 1,200, minimum 45 s) | set them for each position, dry run with exactly these values |
| alarm of the measuring code itself (number fields read as addresses, KFD stats on one card) | prove the check on known good and known bad input first |
| switch set after setup, silently without effect | the program refuses late changes and prints the active switches |
| check that skips layers and still says PASS | missing data is a failure |
| before and after in different loads | alternate both arms in one process, 41 repetitions |
| exact at 16 tokens only | check 1,200 as well, with one and six rows |
| everything wrong by the same amount (relL2 = 1.0) | empty output or probe fault, not rounding |
| search from `/` or `~` | project folders only, `-xdev`; `$MNT/g` is a failing disk |

## Leading agents
- One owner per block, with a time target in ms. Structural ideas, not 2 percent.
- Short brief: block, measured time, floor, dead ends, files, finish line. Send results to the owner, not to everyone.
- At most two waiting jobs per agent; the combined run goes first.
- Loading takes over a minute: put many switches into one load.
- Agents work on the CPU while they wait. A finished agent's background commands must be ended and checked.
- Speed counts only as MEASURED in the whole step, with conditions. Label the rest DERIVED or ESTIMATE.

## Proven `gfx906` `M=8/12` Multi-Session Rules & Dead-Ends (HY4.1 Phase 6–8, 2026-12-30)
- **NEVER stage Q8 GEMV weights in `12 KB` LDS with per-record `__syncthreads()`:** `64–96` barriers/GEMV made `rows_q8s16_m12` `2.1×` slower (`1.72 -> 3.62 ms`) even at `25–40 VGPR` and `0` spills. **Winning pattern:** direct HBM2→VGPR streaming, `<= 36–40 VGPR`, `<= 4 KB` LDS (final reduction only), `block=1024`, and **adjacent quartet workgroups** (`col_group = blockIdx.x / row_tiles`, `row_tile = blockIdx.x % row_tiles`) so the 4 MB L2 cache shares weights across rows with zero staging barriers (`rmq_m12 -30%`, `rmi_in4_m12 -36%`, `split_first2_walk4_m12 3.66 -> 2.06 ms`).
- **NEVER put `const volatile` or `sched_barrier(0)` inside inner activation loops:** forced `s_waitcnt` stalls (`rmi_in4_m12` `2.6×` slower until removed).
- **NEVER serialize `M` tokens in 1 workgroup:** scaling `split_pick2_m12` to `gx = M` WGs flipped it from `2.8×` slower (`3.15 ms`) to `-39% / -57%` faster (`0.68 ms`).
- **NEVER reload Q twice to save KV planes (`6c` 9-plane `rmpi`):** regressed `+0.726 ms` on silicon.
- **Amortize fixed BAR0 sync latency & CU underfill:** fusing `site4_rows64_relay_m12` (`158/211 -> 79` launches, `-0.77/-1.58 ms`), batching attention via `gy = C` (`rmc_win_wide` + `rmpi_sp_wide`, `-0.89/-1.33 ms`), and cutting `down_rt_m12` static `s_waitcnt` (`111->77`, `-1.35 ms`) were pure lossless wins.
- **Multi-entry LRU plan cache (64 entries) + Peer-aware `spec_conf` (`HY41_WIDE_PEER_FILL=1`):** a 1-entry cache missed on every `k_s` shift (`2.5–5.3 ms` CPU rebuild); 64-entry LRU cut `lists_us` to `21–43 µs`, and `HY41_WIDE_PEER_FILL=1` eliminated partial-width Edit/Copy churn (`+24%` end-to-end wall decode @ C=2 & C=3).
- **Phase 9 `gfx906` Silicon Proofs (2026-12-30):**
  - Batching all 6 `far_*` kernels across `gy = C` (`VJ_HY41_WIDE_FAR=1`, `144/216 → 72` launches) saved `-1.24 ms` @ C=2 / `-2.49 ms` @ C=3 at 3K and **`-1.61 ms` @ C=2 / `-4.63 ms` @ C=3 at 64K** (`100%` bit-exact).
  - Do NOT rewrite a kernel that already streams weights into VGPRs and uses 12 KB LDS only as a 1-barrier partial mailbox (`rows_lane8_m12` 4 KB / 6-barrier rewrite regressed `+0.202 ms` @ C=2).
  - **INT8 BAR0 AllReduce (`VJ_HY41_WIDE_INT8_AR=1`)** and **AcceptMoE draft-row pruning (`VJ_HY41_ACCEPT_MOE=1`)** both failed HY4.1's 200-token Edit/Copy coherence gate (and INT8 BAR0 was `+0.058 ms` slower at `M=8` because BAR0 is PCIe sync-latency bound). Keep both OFF on HY4.1.
  - **Phase 10 Final (`HY41_WIDE_DFLY_BAR0_BATCH=1`, `afe4cbb`):** Batching DFly2.1 BAR0 collectives across `gy = N` with private per-slot P2P inboxes cut `3 DFly` `bind_us` by `-1.03 ms` at 64K (`5,537 → 4,505 µs`) and pushed C=3 to `82.36 /chat` Gen / `71.90 /chat` Edit / `64.56 /chat` 64K (`100%` bit-exact). Never add an alternate kernel name (`rmc_win_wide_c2`) without updating `--code-list` / engine checks (silently regressed C=2 by `+8.9 ms` until reverted).
- **Operational traps:** keep `sleep 4` between back-to-back `hy41_flash` runs in one `gpuq` script (KFD VRAM reclaim); match `results.json` parity by `(wave, idx)` (slots finish out of order); `pi` Astra uses `env HOME=$HOME pi -p --no-session --model openai-codex-2/gpt-6.3-astra`. Full log: `/srv/dev-bulk/builds/hy41/multi-opt/LESSONS-AND-PLAYBOOK.md`.

