---
name: mi50-lead
description: How one session leads optimization work on the shared MI50 workstation - worker limit, briefs, what may enter gpuq, build drive, ledgers, parallel sessions. Use when starting, directing or stopping subagents for an engine, when filling or cleaning the GPU queue, or when several model sessions share the machine.
---

# Leading an engine session on the MI50 workstation

For HY4.1 Flash, check the current owner rules and distinguish the Pi client from a GPU lease. See [Pi setup and measured results](../vegajet/references/hy41.md).

One supervisor per session. The work itself follows the skill `irongate-loop`; this page is about people, queue and disk.
Limits a user gave to one session apply to that session only. If the project's HANDOFF.md says otherwise, it wins.

## Workers
- Lanes that must survive quota stops, crashes and reboots run under `hillclimb/scripts/supervise.py` (skill `hillclimb`).
- At most 3 at a time (Opus), each on its own files and one of the top 2 to 3 measured buckets. No races, no permanent roles, no spare workers.
- One extra architect only if a bucket is 3 times its floor or more, or two attempts failed on the card. It delivers a design, then it is dismissed. It counts towards the 3.
- Sweeps of tiles, waves, constants: `/srv/dev-bulk/vj-ds41-swarm/fast_lab/autotune_hsaco.py --offline-only`, never a worker. Glue code: DeepSeek lanes if the quota gets tight.
- Brief, at most 250 words: bucket and MEASURED time, floor, files it owns, files it must not touch, base commit, matching lines of DEAD_ENDS.md, the first card screen, finish line in ms, "commit, end your background programs, report in 80 words".
- Only the supervisor merges, submits three-card runs and writes the ledgers. Workers submit their one-card screen through the gate.

## What may enter the queue
All four, for every job:
1. Gate passed: strict kernel limits, bits equal on the CPU, and for three cards an exact and faster run ALONE on one card.
2. Worth it: a multi-millisecond win, a milestone of the whole engine, or a required exactness or stability check. Nothing under 1 ms, no bundles of untested switches.
3. Current: after each merge or failure look at your waiting jobs and cancel the ones on an old base (`gpuq cancel ID`).
4. Safe: settle time and thermal stops stay on (memory 75, junction 82 C), no heavy build while a model loads on three cards.
Within that, keep a next job waiting so the cards do not idle. An empty queue is better than a job without a decision.

## Build drive
`/srv/dev-bulk` is small: keep 40 GB free. No full CMake tree per worker; one shared object folder, single kernels straight to `.hsaco`. A worker deletes its temporary files when it finishes; look before you delete what others made. Large traces: keep the newest per base.

## Ledgers
`HANDOFF.md` (state, numbers, next step, under 600 words) and `DEAD_ENDS.md` (one line per refuted idea with its number). Update both after every merge, before the next workers start. Everything else is archive.

## Other sessions on the machine
They run in parallel. Do not pause, drain or stop them, and do not ask them to. Agree on queue order by message, tell them about clocks, resets and reboots. Before a measurement check 1,725 / 1,140 MHz and 200 W per card: another session may sweep clocks.

## Report to the user
One screen, plain words, measured speeds first, the largest remaining buckets, open yes/no questions last. No telemetry.
