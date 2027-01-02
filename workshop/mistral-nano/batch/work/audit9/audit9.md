## Ranked findings

**P1-1 — Queue scripts still mask failures. High confidence, reproduced offline.**

- `../syn_k.sh:5–6`, `../spk.sh:5–6`, `../real_run.sh:3`, `../lanes_spec_real.sh:4–5`: engine failures become successful `echo` commands.
- `../go2.sh:8–12`, `../go3.sh:6,11–14`: synthetic verdict counts catch missing or failed comparisons, but real-weight checks are not enforced. Phase 2 accepts a nonempty `r_1.log` without requiring successful real-weight parity.
- Both queue functions at line 2 can accept a failed status query as absence of HOLD.

With simulated timeouts and missing results, both real-weight checker wrappers returned **0**. Synthetic timeouts remain shorter than the heat guard's 120-second wait.

**P1-2 — Heat discovery is not fail-closed. High confidence; overheating theoretical.**

`tools/m5n/m5n_heat.hpp:20–24,52–60`; `tools/m5n/vj_m5n_engine.cpp:2585`

Discovery counts directories rather than matching sensors to selected devices. An unreadable name does not necessarily count as hot, contrary to the comment. Reproduced with two AMD sensors and one unidentified sensor: `cards=3 hot=0 wait=1`.

The previously identified draft-pack, refill-entry and individual-draft checks are now present. Thermal excursion between samples remains unqualified.

**P1-3 — Checker coverage remains incomplete. High confidence, reproduced.**

`tests/m5n_fast_emu/lane_requests.py:58–59,84–89`

The original false-positive fixture now fails. However, zero verified drafts remain informational outside `--draft-test`, and aggregate drafted/accepted counts are not reconciled against individual results. Fabricated `--draft-test` totals claiming two verified and one accepted, with zero drafts in every request, passed.

## Verdicts

**1. Integration — PARTIAL FAIL.** Round-8 P1-1 and P1-2 closed (`vj_m5n_engine.cpp:2496–2497,2561`). P1-3 and P1-4 partially closed. No pause-subtraction regression found: `core/m5n_spec.hpp:172–208` uses clock differences, so prior cumulative pauses cancel. All 200 injected-pause CPU comparisons preserved tokens and depth statistics.

**2. Valid-option correctness — PASS, offline only.** No confirmed P0. Scheduler tests passed across raw widths 1–8 and speculative widths 2–4 at depths 1–3, with and without EOS. Additional eight-row emulator case: **69 comparisons, zero failures**. All 26 code objects match `t3`. No card verdicts or `.check` files were available at final inspection.

**3. Strict policy — FAIL.** Independently reproduced:

- `ops/kernels/m5n/vj_m5n_ar.hiph:36,105` — two prohibited inline-assembly load sites.
- `ops/kernels/m5n/vj_m5n_moe.hip:9` — two flat loads.
- `ops/kernels/hsaco_gates.txt:1180,1202,1229–1230` — four stream-register waivers.

These are release-policy failures, not demonstrated wrong output.

LOCAL USE: FAIL

RELEASE: FAIL
