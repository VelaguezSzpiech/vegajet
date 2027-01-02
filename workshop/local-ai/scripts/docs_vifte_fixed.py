#!/usr/bin/env python3
"""Replace the 2026-11-26 vifte 'open gap' text in the docs with the fixed + verified state."""
import re
fixed_setup = '''- **3-card coverage (fixed and verified 2026-11-26, user-approved):** vifte numbers amdgpu chips by device path, so
  `/gpu-amd/0` = <pci-0c>, `/gpu-amd/1` = <pci-45>, `/gpu-amd/2` = <pci-48>. Before the fix the blower curve's
  "MI50 hottest junction" mix read only 0c + 45 (the new card **48 was missing**), and the daemon's hard safety floor
  (`/opt/vifte/vifte/live_safety.py` `BDFS`: HBM minimum-airflow curve, 82 °C junction / 76 °C VR emergency) read only
  45 + 48 (**0c was missing**). Now: the mix reads all three junctions (`/var/lib/vifte/Configurations/Live cooling.json`),
  `BDFS` lists all three, and the startup sensor wait (`/etc/systemd/system/vifted.service.d/sensor-ready.conf`) waits
  for all three. Backups: `*.pre-3gpu-20261126-170934`. Script: `~/local-ai/scripts/vifte_add_third_mi50.py`.
  Verified by heating one card at a time (solo HBM soak, gpuq): blower 49 % → **100 %** for each of 48, 0c and 45,
  ~2,160 → ~3,400 RPM, back to ~49 % after cooling (log `mi50-clean/logs/blower_react_20261126.csv`).
  `gpu-slots.json` placement labels are cosmetic and accept only Top/Bottom; 0c has no label (physical slot not recorded).
'''
p1s = ['$HOME/Downloads/workstation-mi50-system-setup.md', '$HOME/local-ai/docs/system/workstation-mi50-system-setup.md']
for p in p1s:
    s = open(p).read()
    s = re.sub(r"- \*\*⚠ Open gap \(found 2026-11-26, not fixed\).*?user decision\)\.\n", fixed_setup, s, flags=re.S)
    s = s.replace("| **MI50 blower** (all three cards share the airflow; curve input covers only 2 cards, see below) |",
                  "| **MI50 blower** (all three cards share the airflow; curve and safety floor cover all 3 cards) |")
    s = s.replace("| Fan control (see §6). Config covers only 45 and 48 (2-card era) — see the open gap in §6. |",
                  "| Fan control (see §6). Covers all three MI50s since 2026-11-26 (curve mix, safety floor, startup wait). |")
    open(p, 'w').write(s)
p2s = ['$HOME/Downloads/vegajet-status-2026-11-26.md', '$HOME/local-ai/docs/system/vegajet-status-2026-11-26.md']
for p in p2s:
    s = open(p).read()
    s = re.sub(r"- \*\*vifte blower curve reads only two MI50 junctions.*?Fix before long TP runs\.\n",
               "- vifte blower coverage: fixed 2026-11-26 — curve mix, safety floor and startup wait cover all three MI50s; verified per card (49 % → 100 %).\n", s, flags=re.S)
    open(p, 'w').write(s)
rule = '$HOME/.omp/agent/rules/pc-operations.md'
s = open(rule).read()
s = re.sub(r"Open gap: the blower curve in .*?Fixing needs user approval and a vifted restart\.",
           "3-card coverage fixed 2026-11-26: `/gpu-amd/0,1,2` = 0c, 45, 48 (vifte sorts by device path); the \"MI50 hottest junction\" mix in `/var/lib/vifte/Configurations/Live cooling.json` reads all three, `/opt/vifte/vifte/live_safety.py` `BDFS` lists all three, and `vifted.service.d/sensor-ready.conf` waits for all three. Verified per card (blower 49 % -> 100 %). If a card is added or moved, update all three places.", s, flags=re.S)
open(rule, 'w').write(s)
agents = '$HOME/.omp/agent/AGENTS.md'
s = open(agents).read()
s = s.replace("- MI50 blower (it8686 pwm4) is owned by **vifted**; CoolerControl and mi50-fan-curve are disabled.",
              "- MI50 blower (it8686 pwm4) is owned by **vifted**, which covers all three cards since 2026-11-26 (curve mix, `live_safety.py` BDFS, startup wait); CoolerControl and mi50-fan-curve are disabled.")
open(agents, 'w').write(s)
for p in p1s + p2s + [rule, agents]:
    t = open(p).read()
    print(p.split('/')[-1], 'gap-text-left' if ('Open gap' in t or 'very likely' in t.lower() or 'likely 0c' in t) else 'ok')
