<!-- 2026-12-28: `vj run qwen4 LANE NAME ...` (skill vegajet) is the shared way for single runs: checks, queue, log and run list in one. ab.sh stays the way to compare switches. -->
# Card access (owner, 2026-12-26). This replaces "YOU HAVE NO CARDS" and "[quote removed]".
- You may run card jobs yourself: `gpuq run --cards 0 --wait 7200 --max-sec N --stop-on-disconnect --purpose qwen4-LANE --desc "what this run decides" -- CMD` (three cards: `--exclusive`). Use plain `gpuq` from your PATH: it lets one job of our five lanes run or wait at a time. Do not go around it with /usr/local/bin/gpuq.
- Before a run: the kernel gate passed and the CPU check shows equal bits (or the change is a named lossy switch). No small tests: a run must decide something worth 0.35 ms per step or more. Bundle your variants into one run.
- Whole model at 118K: see swarm/real120.sh and swarm/mri.sh (read only, copy them into your work folder). Loading takes 1 to 3 minutes, the long start 4 more.
- The heat guard stays in every program and its limits stay as they are. No clock, power or fan changes, no device resets, no removing of holds. After a page fault or hang: find the cause without the cards first (/etc/workstation/GPUQ.md, card fault guard).
- The other sessions' jobs, files and programs are not yours. No push, no merge.
- Results from cards are MEASURED: put the command, the log path and the number into REPORT.md.

Several variants in one load, also for switches that are on by default: `./arms.sh LANE "what it decides" "SWITCHES base" "SWITCHES arm1" ...` (2026-12-28).
