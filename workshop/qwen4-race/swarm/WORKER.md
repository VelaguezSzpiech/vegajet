# Rules for swarm workers (read once)
Goal: 20 to 30 chats decode at once on TP=3. Step at 30 rows is 34.1 ms (profile swarm/log/prof.log, card 0/1/2 columns, us per step). Target 14 to 18 ms.
Prior attempts and dead ends: ../COMMON.md (search the kernel name first), swarm/TRIALS.md.
- Work only in your own worktree and files. New kernel under a NEW name beside the old one, behind a switch, off by default. Numerics must stay bit-equal to the current kernel: same rounding, same order of every float sum.
- CPU first: read /srv/dev/projects/irongate/sim/README.md; forecast current AND new kernel with real weights at 16, 20, 24 and 30 rows (`sim/forecast PROGRAM ARGS`, `bounds.sh` for addresses). Exact comparison old against new on real weights and random inputs.
- `python3 tools/vj_strict_gate.py` must pass: at most 40 VGPR, no scratch, no missing waits. gfx906 facts: below about 240 waves streaming kernels lose memory parallelism; above 40 VGPR occupancy drops; int8 dot4 exists; 16-byte loads cost 4 address slots.
- Compile single .hip files straight to .hsaco with nice, no full build trees. Output under /srv/dev-bulk/builds/qwen4-swarm/<lane>/, keep it small, delete your own temporary files at the end.
- No card runs, no gpuq, no sudo, no pushes, no merges, no downloads. The supervisor runs the cards. Never touch the live install, other worktrees or other projects.
- Forecasts are labelled ESTIMATE. A refuted idea is a result: name its number and try another structure.
- At the end: commit in your worktree (trailer `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`), stop your background programs, report in 80 words.
