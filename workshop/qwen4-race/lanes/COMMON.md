# Qwen4 swarm lanes: shared brief (2026-12-26). Read all of it first.
Goal (owner): 16 to 30 chats at once with 118,000 tokens each, at least 70 and if possible 100 tok/s per chat, on three MI50 (tensor parallel over all three). 4 to 8 chats with drafts stay fast too.
Judge speed as if cooling were solved: time without heat pauses at 1,725 / 1,140 MHz. The heat guard and its limits stay in every program.
Measured now (split compressed cache, all new kernels): 30 chats 32 tok/s each, step 31 ms (29.6 ms on the cards); 16 chats 49; with 3 drafts 8 chats 85, 6 chats 104, 4 chats 132.
What it needs: 70 tok/s at 30 chats is 14.3 ms per plain step, or fewer steps per token through drafts.

## Where the 29.6 ms go (30 chats, 118K, us per step on the slowest path; [least time to read the data once])
experts up 4,009, experts down 2,918, index scan 2,750 [1,356], linear state 2,167, exchange after attention 1,964, exchange after experts 1,962, mix in before attention 1,763 [105], mix in before experts 1,724 [105],
values 1,512, linear in 1,458 [351], router 1,443 [49], scores 1,173, head 1,140 [161], full in 1,074 [132], linear out 962 [116], n-gram 665, select 385, full out 317 [52], full store 131.
Card 1 (<pci-45>, PCIe x8, 192 of 512 of the expert width, no K/V heads) waits about 7 ms per step at the ten full-attention layers.
All numbers per layer, kernel, card and number of chats: /srv/dev/projects/qwen4-race/swarm/mri/{trace_parts,trace_layers,trace_launches,steps,runs}.csv. History and refuted ideas: /srv/dev/projects/qwen4-race/swarm/TRIALS.md, LEARNINGS.md and DEAD_ENDS.md in this folder (lanes/).

## Engine
Base commit c4c4d9c3, branch qwen4/swarm-attn. Engine: tools/q4/*.hpp (runtime: q4_runtime.hpp), kernels ops/kernels/q4/*.hip, launch arguments q4_abi.hpp. Model facts: /srv/dev/projects/qwen4-race/COMMON.md (its race, lane and card-job rules are outdated).
Already there, do not build again: 8-bit keys and index keys with 4-bit values (VJ_Q4_CACHE_PACKED), K/V heads 1/0/1 (VJ_Q4_KV_SPLIT), a shared start read once and copied into every chat (PrefixCache::pin), shared attention reads, wide select, dense rows, mixer rows, packed exchange with its own cells, head for 16.
Benchmark: /srv/dev/projects/qwen4-race/swarm/vj_q4_swarm.cpp (the coordinator's, read only). Example probes: swarm-probe/*.cpp.

## How you work
- Your worktree is lanes/LANE/src (branch qwen4/l-LANE). Write only there, in lanes/LANE/work and in /srv/dev-bulk/builds/qwen4-swarm/lanes/LANE. Everything else on this machine is read only. Other sessions (Hy4.1, DeepSeek) work here too: never touch their files, programs or jobs.
- Conflicts: put new kernels in a NEW file ops/kernels/q4/vj_q4_LANE.hip, new arguments in a new header q4_abi_LANE.hpp, new host code in tools/q4/q4_LANE.hpp. In existing files change only the functions your task names, with the smallest hook. Do not reformat.
- Every new path has a switch (getenv, VJ_Q4_...), off by default. With the switch off the launches stay exactly as they are.
- Card access: read lanes/ACCESS.md. You run your own card jobs through `gpuq`, one at a time over all lanes. Prove on the CPU first. The coordinator merges.
- Kernels: `lanes/kbuild.sh LANE vj_q4_LANE` builds and gates (at most 40 vector registers for 6 waves, 48 is the hard limit, 0 spills, no scratch). `lanes/hbuild.sh LANE` proves that the engine compiles.
- CPU check: the emulator (#define Q4_EMU style, see swarm-probe/packed.cpp and batch.cpp): bits equal to the present kernel, for 9, 16, 17, 30 and 32 rows, with uneven rows.
- Forecast: `SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast PROBE ARGS` runs the real .hsaco without a card (swarm-probe/build.sh shows how to build a probe). Always forecast old AND new. It is about 5 to 20 % too fast; it does not know s_set_gpr_idx_on; it undercounts kernels whose waves end before a barrier; it does not cover the exchange between cards.
- Loop: measure (csv) -> cheapest proof that the idea can work -> build -> CPU equal -> forecast -> commit. An idea under 0.35 ms per step at 30 chats is parked with its number. Two misses on one idea: another structure. Parameter sweeps by a small script, not by hand.
- Lossless changes give the same bits. Changes that alter numbers (sharing indices, fewer experts, coarser exchange, 4-bit weights) are allowed ONLY as an extra switch, named so in the report; the coordinator runs the quality test.
- An exchange must never be able to take old data: memory with tags and memory without tags stay separate (this bug cost a day, TRIALS.md section 28).
- Machine: at most 3 threads, nice 19, no job above 8 GB of memory, no full CMake tree, no copies of models, no search over whole disks. Delete your temporary builds at the end. No downloads, no web, no push, no merge, no clock or fan change, no sudo, no change to installed programs.
- Commits: small, on your branch, with the existing author of the branch (`export GIT_AUTHOR_NAME="$(git log -1 --format=%an)" GIT_AUTHOR_EMAIL="$(git log -1 --format=%ae)" GIT_COMMITTER_NAME="$(git log -1 --format=%an)" GIT_COMMITTER_EMAIL="$(git log -1 --format=%ae)"`), no model names in messages.
- Numbers are labelled MEASURED (cards), FORECAST (simulator) or DERIVED (calculated). Never present a forecast as measured.

## End of a round
Write lanes/LANE/work/REPORT.md, at most 60 lines: what is built (commit, switch), proof (command and its last line), forecast old and new in us per step at 16 and 30 chats, what failed and why with its number, what is next. Then lanes/LANE/work/STATUS with one line: READY (something for the cards), CONTINUE (more CPU work needed) or BLOCKED reason.
Work autonomously, do not ask questions. Finish one thing completely before the next.
