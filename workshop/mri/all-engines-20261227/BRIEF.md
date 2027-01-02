# Live MRI, atomic level, all models (owner's order, 2026-12-27)
Owner's words: [quote removed].
This lifts "parked, do not resume" for MEASURING ONLY. No speed work, no tuning, no merges, no push, no change to a parked branch,
build or live install (work from copies / new folders under /srv/dev-bulk/mri-20261227/<model>/).

Read: $HOME/.agents/skills/mri-export/SKILL.md, /etc/workstation/GPUQ.md, your model's handoff (start: skill vegajet).

Deliver in /srv/ai/mri-2026-12-27/<model>/:
- LIVE: a fresh whole-model trace on 3 cards of the current version of today, one named text per trace, short AND long context
  where the engine can, plain decode and (if it has them) drafts and prompt reading. Old logs are only the "before".
  Also the same step without stamps (plain_us), so stamp cost is known.
- mri.html (the skill's page; extend as the model needs) with extended tables: parts, all layers, every launch of every card in
  order (start, end, us, wait, grid, bytes, floor, gap), experts, per-card imbalance.
- atomic level: `python3 -B /srv/ai/mri-2026-12-27/isa.py OUT <the hsaco folders this run loaded>` gives kernels_isa.csv and
  isa.csv.gz (every instruction). Join kernel names into the launch table so each launch links to its registers, LDS and
  instruction counts. If the runtime can give anything finer per launch (stamps inside kernels, counters), use it; else say not available.
- mri-data.zip (csv, config, raw log), SUMMARY.md (at most 25 lines: speeds with conditions, 3 to 5 largest gaps in us a token,
  change since the last trace, limits of the trace). Mark MEASURED / DERIVED / SIMULATED. Every step's numbers add up or say why not.

Cards: only through gpuq, every run with a plain --desc; no small tests; heat stops stay on; never nest. Before timing check
clocks 1725/1140 MHz, 200 W. Other agents share the queue: no heavy build while a 3-card job runs (check `gpuq status`).
Hold or card fault: follow GPUQ.md (gpuq recover, hold_diagnose.py --release, faultguard), never reset or rm yourself.
Disk: /srv/dev-bulk has 45 GB free, keep 40: gzip traces, at most 1.5 GB for you. Do not touch $MNT/g.
If an engine cannot stamp something, adding stamps in a copy is fine; prove output unchanged on the CPU or in the same run.
End: stop your background programs, report in under 120 words. Do not send files to the user; the lead does.
