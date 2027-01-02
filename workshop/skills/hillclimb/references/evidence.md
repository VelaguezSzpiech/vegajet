# Why the hillclimb rules

- **Batches behind switches, one integrator:** Mistral Nano went from 138 to 208 tok/s raw in two hours and Qwen4 from 134 to 212 in under a day this way (their COMMON.md updates, 2026-12-22). Both were far from the hardware floor, where gains are cheap.
- **CPU check before cards:** about a fifth of recorded DeepSeek and Hy4.1 card runs never ran or failed on setup.
- **Aim at kernel rewrites:** 22 of 27 reached at least half their forecast; launch fusion 6 of 16.
- **Fresh rounds:** one published kernel study found restarting on the same workspace beat one long goal loop by 13.9 %.
- **Guarded score program:** published agent kernels have faked speed with output caches and uninitialised memory.
- **Neon:** strong on Nano prefill; three of its DeepSeek kernels were 15-44 % slower and one was wrong, so its work is measured like anyone's.

Full reports with sources: `/srv/ai/hillclimb-research/` (`history.md`, `literature.md`, `tools.md`).
