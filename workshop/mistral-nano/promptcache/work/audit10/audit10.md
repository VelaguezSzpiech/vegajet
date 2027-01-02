# Round 10 — `f149a22`

**Four P0 findings.** The measured token parity is credible, but the final candidate is not safe for general local use.

## Ranked findings

### P0-1 — Switching variants can write before the draft cache

**High confidence; reproduced with the actual scheduler and extracted `set_lane()` on CPU. Card fault not exercised.**

`tools/m5n/vj_m5n_engine.cpp:765–784,2184–2190,2957–2970`  
`tools/m5n/m5n_spec_engine.inc:148–160`

A raw variant can finish with `lane != 0`. Its lane switches move the trunk pointers but not the MTP pointers. The next variant enables MTP before returning to lane zero.

Two lanes, requests generating two and three tokens respectively, reproduced:

- Raw finishes on lane 1.
- Next MTP warm-up: KV offset **−8,650,752 bytes**, index-key offset **−2,162,688 bytes**, relative to their allocations.

`clear_cells()` does not reset the lane. This can corrupt unrelated device memory. Return to lane zero before changing `use_mtp`.

### P0-2 — A normal client can terminate the multi-chat server

**High confidence; reproduced offline in both schedulers.**

`tools/m5n/m5n_lane_sched.hpp:68–83,94–107,184–191`

If every newly admitted request finishes during prefill, the scheduler returns instead of waiting for another arrival. A lone `max_new:1` request suffices. So does EOS on the first token.

All four CPU cases (raw/MTP × length/EOS) returned after one of two sequential arrivals.

### P0-3 — Python server can deadlock on its engine pipes

**High confidence; reproduced with real pipes and the actual Python `Engine` methods.**

`tools/m5n/nano.py:73–104,182–184`

`run()` holds the response-map lock across blocking stdin writes. The stdout reader needs that same lock to deliver a result. Under backpressure, the engine can block writing stdout while Python blocks writing stdin.

Reproduced with both 65,536-byte pipes full. The first response remained undelivered until I manually drained stdin. Neither request waiting nor shutdown has a deadline.

### P0-4 — Variant output can destroy an input file

**High confidence; static, conditional on a pathname collision.**

`tools/m5n/vj_m5n_engine.cpp:2822–2826,2882–2884,2965`

Variant logs are opened with `"w"` before reading the prompt file or completing validation. For example, `--prompts raw.log --variants raw=none` with the default output directory truncates the input. Existing symlinks are followed too.

### P1-1 — Bad-line isolation and long-running service are incomplete

**High confidence.**

- `m5n_serve.hpp:28–55`: exceeding the 8 MiB buffer limit permanently ends input rather than discarding one line. Reproduced with a reduced limit.
- `m5n_serve.hpp:80–86`, `m5n_request.hpp:12–22`: invalid JSON IDs `01` and `"\q"` are accepted and echoed verbatim. Reproduced.
- `vj_m5n_engine.cpp:2493–2508,2520`; `m5n_lane_sched.hpp:29–43`: completed requests, prompt vectors and step timings accumulate indefinitely. Unbounded input draining can also starve active chats.
- `nano.py:73–87,136–148,172–178`: no reader-exception cleanup, request deadline, concurrency bound or origin/Host authorization. Loopback binding is correct, but it is not authentication.

### P1-2 — Cache qualification can falsely pass

**High confidence; static.**

`m5n_cache_engine.inc:38–42`; `vj_m5n_engine.cpp:3077–3090`; `../chk.sh:6–17`; `../block2.sh:7–12`

Insufficient cache memory silently disables caching. `--cache-check` can then pass cold versus cold. Detected mismatches print `FAIL` without failing the process. The queued wrapper does not enforce lane parity, complete lane results, actual cache hits, or successful real-cache qualification.

### P1-3 — Signal shutdown is not bounded

**High confidence for blocking; card fault theoretical.**

`vj_m5n_engine.cpp:2413–2417,2455–2467,2603–2608,2935–2938,3136`

The handler only sets a flag, which is correct for device safety. But `SA_RESTART` and blocking output allow SIGTERM to remain pending indefinitely against a stalled consumer. The separate cooldown loop can delay shutdown another 60 seconds. SIGPIPE can bypass ordered release.

## Verdicts

**1. Audit 9 — PARTIAL PASS.**

- **P1-1:** Ordinary engine/checker failures are now enforced in `batch/work/chain.sh:5–7` and `batch2/work/var5.sh:10–18`. Missing status output fails closed. Remaining weaknesses: status pipelines ignore the producer's exit status, variant completeness is inferred from existing logs, and the two 90-second EOS jobs remain shorter than the heat timeout.
- **P1-2:** Closed for driver-bound cards in PCI domain `0000`. Missing sensors count as hot. The heat test passed. `m5n_heat.hpp:24` still excludes other domains; a synthetic domain-1 card without sensors reproduced `cards=2 hot=0` with three devices present.
- **P1-3:** The fabricated aggregate counts and ordinary zero-verification cases now fail. `lane_requests.py:85–93` intentionally permits zero verifications under `--draft-check`. Those runs establish draft comparison, not speculative verification.

**2. Decode kernels and variants — FAIL on integration; arithmetic passes offline review.**

No changed reduction order, consequential FMA contraction, tile-count error or exchange-layout mismatch found in the new launches. The split router preserves pick order and tie-breaking; compiled ISA contains the expected store drains, barrier, atomic and acquire invalidation. Wide latents use the appropriate tile and thread mapping.

Selected CPU emulator runs, including split routing, mixed sparse positions, one-chat comparisons and router ties: **1,776 comparisons, zero failures**. Compiled polling check: **17 polls, zero bad**.

No behavior-changing remnants of the four removed experiments found. The existing prefill pushes are unrelated. Variant state isolation fails P0-1.

**3. Card evidence — PASS for the recorded configurations only.**

I reran the current checker against the raw logs, including EOS ID `185693`, and checked the raw request manifests. I also compared the single-chat results directly against the corresponding t5 raw prefixes.

| Evidence | Logs | Requests | Matching generated IDs |
|---|---:|---:|---:|
| t5 | 26 | 584 | 42,996 |
| w_* | 30 | 550 | 78,036 |
| x_* | 28 | 572 | 59,528 |
| Single small and real | 2 | 54 | 7,992 |
| **Total** | **86** | **1,760** | **188,552** |

**Zero ID mismatches.** Six synthetic `s_*` runs verified zero drafts. Real prompts reached at most 298 total positions; synthetic prompts reached 2,136. No near-capacity qualification.

These runs do not establish final-candidate parity, arbitrary raw/MTP variant transitions, long real sparse attention, signal recovery or items 6–8. In particular, c3's `rows8.co` differs from both t11a and t13a.

**4. Ordered release — PARTIAL FAIL.**

`m5n_hsa.hpp:355–366,416–438`: the closing barrier and completion signal precede queue destruction and pool frees. A stuck queue or failed destruction prevents explicit memory release. The mocked release test passed all seven cases. I found no normal-path premature free.

Shutdown remains vulnerable to P0-3 and P1-3. Exceptional driver recovery remains theoretical and unqualified.

**5. Strict policy — FAIL, separate from output correctness.**

Independently confirmed on c3:

- `vj_m5n_ar.hiph:36,105`: two prohibited inline-assembly load sites.
- `vj_m5n_moe.hip:9`: two flat loads, ISA `0x3c10` and `0x3c68`.
- `hsaco_gates.txt:1184,1206,1238–1239`: four stream-register waivers, **62, 67, 58 and 62 VGPR** respectively.

Manifest with waivers: **32/32 objects, 129 kernel entries passed**. LDS scanner passed. No new strict-policy violation identified.

**6. Prefill launch ordering — STATIC PASS; card tests pending.**

`vj_m5n_engine.cpp:1626–1699,1759–1820`: no overlapping conflicting writes found. Routing has independent projections, plan buffers and `sk_part2`. The shared-up reduction and latent receive write disjoint, 32-aligned columns of the same Q8 planes.

Require baseline/router/receive/both/repeated-baseline comparisons, identical final hidden bytes and generated IDs, covering full and partial chunks and sparse transitions on both models.

**7. Prompt cache — CONDITIONAL STATIC PASS; card tests pending.**

`m5n_prompt_cache.hpp:43–106,155–188`; `m5n_cache_engine.inc:55–105`; `vj_m5n_engine.cpp:2270–2322`.

The planner test passed. Checkpoint state slot zero, convolution slots 4–7, hidden predecessor, KV/index pages, draft-block separation and copy extents agree with the kernels. No independent stale-page, early-stop or table-reuse defect found. P0-1 still compromises mixed variants.

Require actual nonzero hits, zero differing state bytes and identical IDs against fresh execution, including forced eviction, branching, interrupted background saves, chunk boundaries, draft on/off, lane refill and near-capacity contexts. Enforce failures, not just printed comparisons.

**8. Standard input and local server — FAIL.**

P0-2, P0-3 and P1-1 apply. The normal parser restricts requests to the intended fields; I found no stdin route to dump files, tuning or model selection. Python-generated IDs correctly associate ordinary out-of-order results.

Require sequential one-token and first-EOS arrivals followed by more requests, malformed/oversized-line recovery, concurrent long requests under pipe backpressure, disconnects, bounded memory, interrupted idle caching and SIGTERM during loading, decoding and idle waits. Every completed answer must match its own old-launch raw reference.

No GPU access or model execution performed.

LOCAL USE: FAIL

RELEASE: FAIL
