# Fans on this PC (workstation)

Updated 2026-12-27, after the owner identified the fans by ear.

## Wiring
| Header (it8686) | Vifte control | What is on it | Speed |
|---|---|---|---|
| channel 1 | `control/0` | CPU cooler | 18 % floor, about 255 RPM idle |
| channel 3, **left** of the two top-right ports | `control/2` | PC case fans | 12 % (about 520 RPM), up to 40 % |
| channel 4, **right** of the two top-right ports | `control/3` | **MI50 GPU blower** (one blower for all three cards) | follows the GPUs, up to 100 % (about 3,400 RPM) |
| channel 5 | `control/4` | "Case-fan bank": no speed signal, nothing heard at 100 % | 5 % floor |

## Rules (owner)
- Case fans never follow GPU temperature. They follow CPU temperature only: 12 % up to 65 °C, 40 % at 75 °C.
- Case fans never above 40 %, also in the fail-safe.
- Only the blower follows the GPUs.

## Where it is set
- Curves: Vifte configuration `Live cooling` (`/var/lib/vifte/Configurations/Live cooling.json`).
- Hard floors, which no curve can override: `/opt/vifte/vifte/live_safety.py` (`BLOWER_CH`, `FRONT_CH`, `FRONT_MIN`, `FRONT_MAX`).
- Fail-safe at service stop or start: `/opt/vifte/vifte/live_failsafe.py` (blower 100 %, case fans 40 %).
- GPU guard, which trips below 300 RPM: `$HOME/local-ai/scripts/guard.py` (`BLOWER_CH`).
- Queue fan boost: `/srv/dev/projects/gpuq-hyper/hyper.py` (`FANS`).

The `/opt/vifte` changes are in the installed copy only. A Vifte reinstall or update can undo them: check the three files after one.
Files from before the change end in `.bak-20261227-swap`.

## What was wrong
The software had channels 3 and 4 swapped. The guard's log shows the speed it read as "blower" topping out near 2,480 RPM
from 2026-12-04 to 2026-12-27, which is what the case fans read today, so the swap most likely dates from the 2026-12-04 rewire. During that time:
- the GPU blower was driven as "front intake": 20 % to 40 % at most (about 1,840 RPM);
- the case fans were driven as the blower, up to 100 %;
- the guard's blower stall check and the queue fan boost watched and drove the case fans, not the blower.

**Speeds measured under long GPU load between 2026-12-04 and 2026-12-27 may have been limited by heat.**

## Changing services without surprises
GPU jobs are bound to `gpuq-safety`, which latches a HOLD if `vifted`, `mi50-guard` or `mi50-vrmem1-watch` goes down.
So first let running jobs end (or agree with their owner), then:
`sudo systemctl stop gpuq-safety` → restart the services → `sudo systemctl start gpuq-safety` → `gpuq status`.

## Checking which fan is which
Change one output at a time with the cards idle and ask someone at the PC. A software name is not proof of wiring.
