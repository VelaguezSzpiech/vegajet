#!/usr/bin/env python3
"""Record Phase 2 (<pci-48> MCLK step) in the worktree README, the system docs, AGENTS.md and pc-operations."""
import shutil
V = '$MNT/coding/projects/vegajet-v011-integration'
R = V + '/results/tp2x16.dhRzWe'
B = V + '/tp-x16/bench/tp2-x16'
shutil.copy('$HOME/.config/vegajet/hw_profile.json', B + '/hw_profile.phase2-48-1140.json')

phase2 = '''
## Phase 2: <pci-48> MCLK step (2026-11-26, stock timings, 1,025 mV, 150 W)

| <pci-48> MCLK | HBM soak (solo, `--soak`, 256 MiB fill) | TP=2 raw tg128 / tg512 | Parity | RAS 0c / 48 | Verdict |
|---|---|---|---|---|---|
| 1000 | 769 / 747 GB/s, 8.3 s, peak TMem 55 C | 146.95 / 143.43 (split 837/747) | 129/129, 32/32 | 0/0/+0 | baseline |
| 1080 | 801 GB/s, 2.0 s (stopped by >150 W x2 rule), TMem 53 C | 149.74 / 146.18 | 129/129, 32/32 | 0/0/+0 | pass (screened: short soak) |
| **1140** | **830-841 GB/s, 16.0 s, 6 runs, TMem 58 C (< 60)** | **151.74 / 147.80** (split 837/747) | 129/129, 32/32 | 0/0/+0 | **pass, locked** |
| 1140, profile 837/836 | - | 117.51* / 144.66, repeat **151.84 / 148.28** | 129/129, 32/32 | 0/0/+0 | *one-off outlier; repeat matches |

Bench HBM exposure per window is about 4-5 s of decode at the cap; the soak supplies the longer memory stress.
Locked: `MI50_MCLK_BDF_OVERRIDES=<pci-45>=1000,<pci-48>=1140` (0c at the 1140 default).
`~/.config/vegajet/hw_profile.json` now has 48 = 836 GB/s @ 1140 MHz (replaces the 747 GB/s checkpoint value);
copy: `hw_profile.phase2-48-1140.json`. Gain over the 1000 MHz baseline: +3.3 % tg128, +3.4 % tg512.
vifted check during the 48 soak: its "MI50 hottest junction" mix equalled 48's junction, so 48 steers the blower curve.
'''
p = B + '/README.md'
s = open(p).read()
if '## Phase 2:' not in s:
    s += phase2
open(p, 'w').write(s)

for p in ['$HOME/Downloads/workstation-mi50-system-setup.md', '$HOME/local-ai/docs/system/workstation-mi50-system-setup.md']:
    s = open(p).read()
    s = s.replace('| HBM2 MCLK (Uclk/2,3) | **1140 MHz** | **1000 MHz** (stock) | **1000 MHz** (stock) |',
                  '| HBM2 MCLK (Uclk/2,3) | **1140 MHz** | **1000 MHz** (stock) | **1140 MHz** (Phase 2, 2026-11-26) |')
    s = s.replace('`MI50_MCLK_BDF_OVERRIDES=<pci-45>=1000,<pci-48>=1000` (0c uses the 1140 MHz default)',
                  '`MI50_MCLK_BDF_OVERRIDES=<pci-45>=1000,<pci-48>=1140` (0c uses the 1140 MHz default)')
    s = s.replace('45 and 48 @1000 ≈ 769 /745 GB/s.', '45 @1000 ≈ 769 / 745 GB/s; 48 @1140 ≈ 830–841 GB/s full arena (48 @1000 was ≈ 747).')
    open(p, 'w').write(s)
for p in ['$HOME/Downloads/vegajet-status-2026-11-26.md', '$HOME/local-ai/docs/system/vegajet-status-2026-11-26.md']:
    s = open(p).read()
    s = s.replace('### TP=2 on the x16 pair <pci-0c> (1140 MHz) + <pci-48> (1000 MHz), 150 W/card, 2026-11-26 — **current baseline**',
                  '### Phase 2 result (current): <pci-48> raised to 1140 MHz\ntg128 / tg512 **151.84 / 148.28 tok/s**, 129/129 + 32/32, 0 UE/DE/+0 CE on 0c and 48 (48 soak at 1140: 16 s, TMem 58 °C).\nProfile 837/836 GB/s. Details: `tp-x16/bench/tp2-x16/README.md`.\n\n### TP=2 on the x16 pair <pci-0c> (1140 MHz) + <pci-48> (1000 MHz), 150 W/card, 2026-11-26 — checkpoint before Phase 2')
    s = s.replace('- **Phase 2 (x16 pair, ≤ 150 W)**: step <pci-48> MCLK 1000 → 1080 → 1140 with a guarded soak at each step (stop\n  guard and vifted around pp_table writes); apply',
                  '- **Phase 2 (x16 pair, ≤ 150 W)**: ~~step <pci-48> MCLK 1000 → 1080 → 1140~~ **done, locked 1140**; still to do: apply')
    s = s.replace('Current file: 0c 837, 45 745, 48 747 GB/s.', 'Current file: 0c 837, 45 745, 48 836 GB/s (48 at 1140 MHz).')
    open(p, 'w').write(s)
for p, old, new in [
    ('$HOME/.omp/agent/AGENTS.md', '`<pci-48>` = <machine-id> (new, x16, 1000 MHz, clean)', '`<pci-48>` = <machine-id> (new, x16, 1140 MHz since Phase 2, clean)'),
    ('$HOME/.omp/agent/AGENTS.md', 'TP=2 on 0c+48 via `VJ_GPU_DEVICES=0,2` = 146.95 tok/s raw, 129/129.', 'TP=2 on 0c+48 via `VJ_GPU_DEVICES=0,2` = 151.84 tok/s raw (48 at 1140 MHz), 129/129.'),
    ('$HOME/.omp/agent/rules/pc-operations.md', '`<pci-48>` <machine-id> (new, Gen3 x16, 1000 MHz, clean)', '`<pci-48>` <machine-id> (new, Gen3 x16, 1140 MHz since Phase 2, clean)'),
    ('$HOME/.omp/agent/rules/pc-operations.md', 'MCLK 0c 1140 / 45 1000 / 48 1000', 'MCLK 0c 1140 / 45 1000 / 48 1140'),
]:
    s = open(p).read()
    if old in s:
        open(p, 'w').write(s.replace(old, new))
    else:
        print('not found in', p.split('/')[-1], ':', old[:50])
print('done')
