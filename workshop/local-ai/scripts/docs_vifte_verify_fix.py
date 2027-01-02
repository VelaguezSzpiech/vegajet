#!/usr/bin/env python3
"""Make the vifte verification statement precise (which mechanism each test exercised)."""
old = '''  Verified by heating one card at a time (solo HBM soak, gpuq): blower 49 % → **100 %** for each of 48, 0c and 45,
  ~2,160 → ~3,400 RPM, back to ~49 % after cooling (log `mi50-clean/logs/blower_react_20261126.csv`).'''
new = '''  Verified per mechanism: (1) heating one card at a time (solo HBM soak, gpuq) drove the blower 49 % → **100 %** for each
  of 48, 0c and 45 — that is the `live_safety.py` HBM floor (HBM ≥ 55 °C ⇒ 100 %), so it proves the floor covers all
  three, including 0c (log `mi50-clean/logs/blower_react_20261126.csv`); (2) the junction-curve mix was read from
  vifted's socket during a 48-only soak: mix value = 48's junction (46–47 °C vs 36–37 °C on the others) and the
  curve command rose accordingly (log `mi50-clean/logs/phase2_48_1080.csv`), so 48 steers the curve.'''
for p in ['$HOME/Downloads/workstation-mi50-system-setup.md', '$HOME/local-ai/docs/system/workstation-mi50-system-setup.md']:
    s = open(p).read()
    assert old in s, p
    open(p, 'w').write(s.replace(old, new))
for p in ['$HOME/Downloads/vegajet-status-2026-11-26.md', '$HOME/local-ai/docs/system/vegajet-status-2026-11-26.md']:
    s = open(p).read()
    s = s.replace("verified per card (49 % → 100 %).", "safety floor verified per card by soak; 48's curve input verified via vifted's mix value.")
    open(p, 'w').write(s)
r = '$HOME/.omp/agent/rules/pc-operations.md'
s = open(r).read().replace("Verified per card (blower 49 % -> 100 %).", "Verified: soak per card drives the HBM safety floor to 100 % (all three); vifted's mix value tracked 48's junction while 48 was hottest.")
open(r, 'w').write(s)
print("ok")
