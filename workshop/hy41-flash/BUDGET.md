# USAGE BUDGET (owner, 2026-12-25 11:46: 80 % of the current window used, new window at 13:00)
**12-25 12:40: over at 13:02. From then on RACE.md counts.**
All Claude agents share one budget. Until 13:00:
1. Work on: synth (cause of the gu64 result), split (hand split_q over), draft (r3 bundle to the cards). Few, large steps; no long file reads, no polling.
2. All other Opus lanes: finish the current step, commit, write state and next step into NOTES.md, start what runs for a long time WITHOUT you (simulations, accuracy runs, compiles through sim.sh / heavy.sh / light.sh) with setsid nohup and a log file, then end your turn with a report of at most three lines. This is a pause, not an end: the coordinator resumes every lane shortly after 13:00.
3. A card run already in the queue may run; its log is read after 13:00.
4. Neon has its own budget and goes on normally.
- 11:5x TO DO for the coordinator at 13:02: review plain2 gap probe d6d2582e (kfd_pm4*.hpp, kfd_runtime.cpp, kfd_ahead.hpp, hy41_gap.*, gap.sh); card 2, two runs, agree the moment with the DeepSeek session; not started.
- Agreed with the DeepSeek session for the gap probe: all three cards reserved for it alone, time agreed beforehand, all agents have saved. Run 2 (PM4) only after the owner knows that a hang may need a PC restart, and has said yes to the run.
