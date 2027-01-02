---
name: vegajet-offline-testing
description: Test VegaJet ideas, kernels and changes on a computer without an MI50 (cloud agents, CI, laptops). Use before opening a pull request, to look up what was already tried, to forecast a kernel, or to study real MRI timings.
---

# Work on VegaJet without an MI50

1. **Was it tried?** `python3 tools/kb/search.py WORDS` searches 467 recorded wins, dead ends and failure causes.
2. **Can it pay?** Find the part in a real trace ([MRI data](../../../docs/OFFLINE_TESTING.md#real-timings)), then check the idea with [Iron Rule](../vegajet-iron-rule/SKILL.md).
3. **Does this copy of the simulator work?** `python3 tools/irongate/selftest.py` must end with `ALL PASS`.
4. **Forecast.** Compile for `gfx906`, run `tools/irongate/kernel.py` on the old and the new kernel with the same arguments. Under 3 % is a tie.
5. **Correct?** CPU build and `ctest`; compare results of old and new kernel bit for bit, or state the error.
6. **Pull request.** Give commit, commands, simulator version, old and new forecast, tests run, and what was not tested. Write "simulated", never "measured". The maintainer runs the cards.

Details and commands: [docs/OFFLINE_TESTING.md](../../../docs/OFFLINE_TESTING.md).
