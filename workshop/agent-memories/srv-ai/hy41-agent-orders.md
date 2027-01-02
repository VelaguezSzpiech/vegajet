---
name: hy41-agent-orders
description: "[quote removed]"
metadata:
  node_type: memory
  type: feedback
  originSessionId: <uuid>
  modified: 2026-12-25T23:56:15.658Z
---

For the [[hy41-flash-engine]].

**Current:**
- 2026-12-25 19:35: "just focus on getting the raw decode up as much as possible with simple smart sessions looping and racing for the fastest speeds". Short briefs, two racers with different ideas per target, coordinator does the combined card runs. Board: `/srv/dev/projects/hy41-flash/RAW-RACE.md`. Replaces "drafts first".
- 2026-12-26 00:49: "get the astra agents to do real hillclimbing autonomous tasks in fast mode". Lanes `astra` (experts), `astra2` (attention output, core), `astra3` (drafted passes); order in `CLIMB.md`, log in `LANE/work/CLIMB.tsv`, start `lane-start.sh astra LANE` (PI_CODEX_FAST=1). CPU only; coordinator measures READY entries together.

**Standing:**
- A request for more racers adds agents; never stop running lanes unless the user says stop ("[quote removed]").
- Parked by the user: PM4, L2 preload, engram2, 6-bit weights, clock changes. Never tune clocks, caps or fans from this session; log them beside a plain baseline.
- Approved: 8-bit or 16-bit math in prefill products only ([[hy41-prefill-int8-ok]]); Q8_0 weights for the draft model only ([[hy41-draft-q8-ok]]). Any other decode precision change needs the user.
- Technical questions: decide and report ([[decide-technical-questions]]). Neon: [[neon-two-at-most]].

**State 2026-12-26 08:54 (MEASURED, exact):** raw 147 to 149 tok/s short text, 143.1 from position 1200, ceiling about 151 (DERIVED). Drafts, 240-token answers: code 217.7, English 194.6 (climb81, bundle decode3/climb8, entry 3); the version before was exact on five texts incl. German 175.2, tool calls 204.8, from position 1200 181.7. The earlier 217 on code was a shorter, easier answer: do not quote it. Prefill: 208 tok/s at 32 rows; 64 rows and more not approved yet, because the correctness test missed planted errors and is being replaced by a layer-by-layer check. Load with VJ_HY41_LOAD=fast (31 s instead of 131).

**Lessons:** joining launches with groups that poll inside a launch loses time on the cards (260 us to 1.55 ms a step) although the simulator promises gains, measured three times; fewer dependent memory trips did gain. The simulator does not charge for cold code. A 16-byte asm store needs one free step (`tools/hy41_hazard_check.py` on every module). After swapping a module update hash and size in SHA256SUMS. Add times per card, not the slowest card per part. SPREAD tails (finished waves share the code blocks of the next kernels) gave 100 us. The start-up fault (card 0, argument ring - 2 MiB, before any kernel) also happens with the VA slide on.
- Kernel changes that only reorder waves, groups or reads gain nothing on the cards although the simulator pays for them (seven forms: -201 us simulated, -13 measured, 2026-12-26). Real gains: fewer launches, work moved into an earlier launch, hidden link time. The climbers' score v2 (tools/hy41_score_v2.py) filters this.
- A correctness test counts only after errors planted in the real weights are caught; whole-model output tests missed 1e-3 errors (2026-12-26).
- Score v2 is a filter with misses: it gave 0 for the wide bounds (measured -22 to -31 us) and 0.31 us for downsl (measured 1.44 a launch). For work saved inside a launch use card time x simulated ratio (expert down in tiles: v2 66, ratio 246, measured 269 us a round). Judge the draft step by median or by the mean without long steps.

Prefill, state 2026-12-26 08:54: 64 tokens at once approved (engine_v13, all three texts, 297 tok/s; 32 gave 208). For tool calls only under the corrected rule A (written after 3 of 130 changed tokens were known; plain decoding with one flipped bit changes up to 7). 128 finally NOT approved at 09:20: tool changes 8 best tokens, largest of sixteen nudges 7 (de, code and the layer check passed); never retry that series, a new one needs a changed engine and rules fixed before. v15-b64-arms (12-26 09:33): new sites + savings bit-equal, approved, 329 tok/s steady at 64 rows; dense saves 270 us a token (unjudged), full combination all64 MEASURED 363 tok/s steady (v15-b64-arms2), UNJUDGED; new latents only 20 us at positions 0-383, retest over 1920 positions with a fixed rule of 30; relay exchange KEEP (relay64a): 238 us a token MEASURED, bit-equal; v16-b64-arms1920 (12-26 noon): exact64 (sites, savings, relay) APPROVED, 348.6 tok/s steady over 1920 positions; latents KEEP 48 us; all64 386.5 UNJUDGED; full64 (all parts, engine_v17) 403.4 tok/s steady over 1920 positions, UNJUDGED; wide64a: experts with wide loads of x bit-equal, 188 us a token MEASURED in the whole engine (wen1920b): "wide" APPROVED, 373.9 tok/s steady at 64 rows over 1920 positions; fullwide 433.8 UNJUDGED (waits for the verdict of full64, chain18.sh); tiles of 16 and even values OUT at 64. engine_v15 with new dense products (one-card run diag1: -19 to -32 %), sites, savings, later the relay exchange; the old forecast of 460 to 500 at 128 is WITHDRAWN (simulated kernel gain times measured part failed twice on the cards, forecasts from card probes held). Works only up to position 2048; docking at 1M needs the balanced weight cut and only the Q8 form of the draft model.
**How to apply:** give the remark on the rule with every tool-call result; files that every start reads belong on the NVMe, not on /srv/dev-bulk.
- **Prefill trace 12-26 (trace64a):** 2250 us a token at 64 rows, floor 832 to 901, so the ceiling in full precision is about 1,100 to 1,200 tok/s (DERIVED); largest gaps experts 503, attend 124, sites 98, small launches 106.
- **Prefill approved 12-26 afternoon:** way 19 sites2, 382.9 tok/s steady at 64 rows (bit-equal, commit 43db17a8, run sites1920a). Small launches 88 us a token less on one card (small64a, eac65895), engine arm next. Forecasts from card times held today (50 -> 68, 85 -> 88), from simulated gains often not.
- **Prefill approved 12-26, newest:** way 24 same8, 435.8 tok/s steady at 64 rows, bit-equal (commit 929d4c54, run same1920a): full64's kernel with today's piece lengths. Verdict series of full64 parked, not judged. Base for all lanes: 929d4c54.
- **Prefill release version 12-26:** engine_v20 (7c0e84d7, branch hy41/prefill-v20), same8 by default, `--exact64` is the way back; PASS end to end with text ends (v20-ends-a). Prefill + drafts in one program: decision A, repack weights on the cards between the two (weights order differs, no room for both).
- **128 rows, new attempt 12-26:** way 29 rows128 keeps the sums of 64 rows (fixed piece lengths, own plan for IQ4_XS), must be bit-equal, forecast 487 to 516 tok/s (DERIVED). v13/v14 stay refused.
- **Prefill approved 12-26, newest:** way 22 attend, 443.6 tok/s steady (commit 0eae4920 on engine_v20, run attend1920a, 40 to 43 us instead of 65 forecast). Card limit per run is 180 s (card.sh).
- **Prefill approved 12-26, newest:** way 20 same8small, 451.4 tok/s steady (eea37985, run small1920a); attend (way 22) approved beside it, merge = way 30, about 460 (DERIVED). one64a (experts in one launch) OUT with 46 of 60, one changed form allowed.
- **Repack for prefill + drafts in one program (12-26):** repack-a KEEP, whole card 0.142 s to decode order, 0.185 s back (DERIVED from 85 measured parts), break-even about 500 tokens (corrected: decode reads in groups of 4 at 3.08 ms a token; 1,000 tokens 3.08 -> 2.60 s DERIVED); merged program still to be built (lane prefill, branch hy41/prefill-draft).
- **Prefill approved 12-26 evening:** way 30 attsmall (attend + small) 459.3 tok/s steady (523d4287, run bundle1920a); way 26 bundle 469.3 measured and bit-equal, approval waits for a card run of partly filled batches from position 128 on.
- **128 rows at once (12-26 evening):** way 29 rows128, sums of 64 rows, KEEP: 517.7 tok/s steady, bit-equal (a1b85eba, run rows1920a); approval waits for partly filled ends. Next: merge with way 26 (way 31), 256 rows on paper.
- **Way 26 bundle approved 12-26 evening** at 469.3 tok/s after ends26a (22 of 22 lengths bit-equal). Text-end runs heat more than speed runs (81 C junction with PAUSE=12): fewer lengths a run, longer pauses.
- **Prefill limit with exact sums (12-26, DERIVED):** realistic ceiling about 650 tok/s, pure floor about 1,150; arithmetic sets the floor. 1,000 or 1,500 would need 8/16-bit math in prefill, which the user parked on 12-25.
- **APPROVED PREFILL (12-26 evening, newest):** way 31 rows128all, 541.4 tok/s steady, bit-equal, 128 rows (ae26812a, runs rows128all1920a and rows-ends31a). Closed on paper: read-once experts, tiles of 16, exchange beside calculation, lists handed in ahead. Cards have 32,752 MiB each. Verdict scripts must be tested on real card logs.
- **DRAFT BUILD ACCEPTED (12-26, climb91):** 1e9e7784 with @walk8 (stays, -33.9 us a round, 4 of 4 texts): code 217.7, en 194.9, de 177.6, tool 207.2 tok/s, text equal to plain decoding. Joint program prefill+drafts: load A crashed on 12-26 (prefill buffers never zeroed, proven); stand-ins must fill memory with junk, not zeros.

**PARKED 2026-12-26 about 18:15.** User: "[quote removed]", then "[quote removed]". Do not resume unasked.
**How to apply:** start with /srv/dev/projects/hy41-flash/HANDOFF.md. Current builds are the links in /srv/dev/projects/hy41-flash/current: decode with drafts 177.6 to 217.7 tok/s, prefill engine_v21 541.4 tok/s (short prompts not yet compared on the cards). Joint program blocked after a crash, fix committed, not tested.
