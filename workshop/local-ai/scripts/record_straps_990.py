#!/usr/bin/env python3
"""Record the strap and 990 mV results (2026-11-26) in the worktree README, the three docs and agent context."""
import shutil
V = '$MNT/coding/projects/vegajet-v011-integration'
D = '$HOME/Downloads/'; L = '$HOME/local-ai/docs/system/'

table = '''
## Phase 2b: straps and 990 mV (2026-11-26, 150 W, 48 at 1140 MHz)

Strap set (0c's verified Hynix set): REF 32000, RFC 249, RC 36, RAS 23, RP 12, RCDRD 13. Stock on these cards is
RAS 29, RCDRD 16, RC 45, RP 16, REF 3900, RFC 350 (so RCDRD 13 is a tightening; REF 32000 is ~8x the stock interval).
Applied per card with `~/local-ai/scripts/straps_card.sh apply|revert IDX` (amdmemtweak --gpu 0=0c, 2=48), **runtime only**.

| Config | Solo HBM soak | TP=2 raw tg128 / tg512 | Prefill pp512 / pp2048 | Parity | CE 0c / 48 | Verdict |
|---|---|---|---|---|---|---|
| 0c strapped, 48 stock, 1025 mV | 0c: 15.7 s, ~871 GB/s (stock ~838), TMem 58 C | 152.34 / 148.37 | - | 129/129, 32/32 | +0 / +0 | pass |
| 48 strapped (1140 MHz) | 48: **+169 UMC CE in 13 s** (UE/DE 0), 863-877 GB/s | - | - | - | - / +169 | **fail, reverted to stock** (re-check 16 s +0 CE) |
| 0c strapped + 48 stock, **990 mV** (MaxVoltageGfx 3960 on 0c+48, 45 stays 4100) | 0c 7.0 s, 48 4.7 s (power rule), TMem 58/55 C | 152.15 / 148.18 | 1449.93 / 1528.75 (first tok 314/9338 PASS) | 129/129, 32/32 | +0 / +0 | pass, no speed change |

Prefill mean SCLK 0c/48: 1243/1172 MHz at 1025 mV vs 1336/1547 at 990 mV (6 guard samples each, low confidence);
pp tok/s unchanged, so prefill at 150 W is not limited by that SCLK. Raw decode is memory-bound (no change).
'''
p = V + '/tp-x16/bench/tp2-x16/README.md'
s = open(p).read()
if '## Phase 2b' not in s:
    open(p, 'w').write(s + table)

state_rows = {
    '| pp_table `MaxVoltageGfx` | **4100 (1,025 mV)** | 4100 | 4100 |':
    '| pp_table `MaxVoltageGfx` | **3960 (990 mV)** | 4100 (1,025 mV) | **3960 (990 mV)** |',
    '| HBM2 timings | stock VBIOS | stock VBIOS | stock VBIOS |':
    '| HBM2 timings | **strapped, runtime only** (REF 32000 RFC 249 RC 36 RAS 23 RP 12 RCDRD 13; lost at reboot) | stock VBIOS | stock VBIOS (strapped set failed: +169 CE) |',
}
changelog_rows = '''| 31 | 17:28 | Full stock timing blocks saved for all cards | `~/local-ai/backups/straps-20261126T172746/` | — |
| 32 | 17:33 | **Straps on 0c** via `straps_card.sh apply 0` (runtime only) | readback; soak 15.7 s +0 CE ~871 GB/s; TP=2 152.34 / 148.37, 129/129 | `straps_card.sh revert 0` |
| 33 | 17:37 | Straps on 48 → **+169 UMC CE in 13 s** (UE/DE 0) → reverted to saved stock | revert readback = saved; stock re-soak 16 s +0 CE | — |
| 34 | 17:40 | `mi50-autosetup.sh`: per-BDF `MI50_VMAX_BDF_OVERRIDES` (values < 3840 refused) | dry run: 45 stays 4100 | `.bak-vmaxbdf-*` |
| 35 | 17:42 | **990 mV**: drop-in `MI50_VMAX_BDF_OVERRIDES=<pci-0c>=3960,<pci-48>=3960` (`set_vmax_990.sh`) | readback 3960/4100/3960; 0c straps survived the pp_table write | `sudo set_vmax_990.sh revert` |
| 36 | 17:45–17:50 | 990 mV gates: soaks 0c/48 +0 CE; TP=2 raw 152.15 / 148.18 129/129; prefill 1449.93 / 1528.75 PASS | bench logs `tp2x16.dhRzWe/v990_*` | — |
| 37 | 17:5x | GPUs handed off (kfd idle, gpuq free) | `gpuq status` | — |
'''
findings = '''
**F15 — Straps are per card.** 0c's verified Hynix set is clean on 0c (+4 % HBM bandwidth, +0.3 % tok/s) but throws a CE
storm on 48 at 1140 MHz. Keep 48 (and 45) on stock timings. Strap writes are runtime only (amdmemtweak); a reboot returns
0c to stock timings. Persisting them needs a per-BDF strap override in autosetup (not implemented; `MI50_HBM_STRAPS=1`
would apply a different set to every card).

**F16 — 990 mV is clean but gives no throughput at 150 W.** Raw and prefill tok/s unchanged; prefill SCLK appeared
higher. It is persisted for 0c and 48 via the drop-in (boot), 45 stays at 1,025 mV. Note: `/run/mi50/topology.env`
still prints the global `MI50_MAX_VOLTAGE_GFX=4100`; per-card truth is the pp_table readback.
'''
for base in (D, L):
    p = base + 'workstation-mi50-system-setup.md'; s = open(p).read()
    for a, b in state_rows.items():
        s = s.replace(a, b)
    s = s.replace('`MI50_MAX_VOLTAGE_GFX=4100`, `MI50_HBM_STRAPS=0`,', '`MI50_MAX_VOLTAGE_GFX=4100`, `MI50_VMAX_BDF_OVERRIDES=<pci-0c>=3960,<pci-48>=3960`, `MI50_HBM_STRAPS=0`,')
    open(p, 'w').write(s)
    p = base + 'mi50-changelog-and-findings-2026-11-26.md'; s = open(p).read()
    if '| 31 |' not in s:
        s = s.replace("| 30 | 17:3x | Strap step **started, nothing applied**: read current timings only (see §C) | — | — |\n",
                      "| 30 | 17:3x | Strap step started: read current timings (see §C) | — | — |\n" + changelog_rows)
        s = s.replace('\n---\n\n## C. Strap step', findings + '\n---\n\n## C. Strap step')
        s = s.replace('## C. Strap step — prepared, not applied (paused by user at 17:3x)', '## C. Strap step — plan and outcome (applied 17:33; see A31–A36, F15, F16)')
    open(p, 'w').write(s)
    p = base + 'vegajet-status-2026-11-26.md'; s = open(p).read()
    s = s.replace('### Phase 2 result (current): <pci-48> raised to 1140 MHz\n',
                  '### Current state (end of 2026-11-26)\n0c: 1140 MHz, strapped (runtime only), 990 mV. 48: 1140 MHz, stock timings, 990 mV. 45: excluded, 1000 MHz, 1,025 mV.\nTP=2 raw **152.15 / 148.18 tok/s**, prefill 1449.93 / 1528.75, 129/129, +0 CE. Straps/990 mV gave no meaningful speed-up.\n\n### Phase 2 result: <pci-48> raised to 1140 MHz\n')
    s = s.replace('still to do (prepared, not applied — see changelog §C): apply', 'straps + 990 mV **done** (changelog A31–A36): straps clean on 0c only; 990 mV clean, no speed change. Original plan text: apply')
    open(p, 'w').write(s)
for p, old, new in [
    ('$HOME/.omp/agent/AGENTS.md', 'MaxVoltageGfx 4100 (1,025 mV), stock HBM2 timings;',
     'MaxVoltageGfx 3960 (990 mV) on 0c+48 and 4100 on 45 (per-BDF `MI50_VMAX_BDF_OVERRIDES`), stock HBM2 timings except 0c strapped at runtime only (lost at reboot);'),
    ('$HOME/.omp/agent/rules/pc-operations.md', '`MI50_MAX_VOLTAGE_GFX=4100` (1,025 mV; the N>=3 default 3700 = 925 mV is overridden)',
     '`MI50_MAX_VOLTAGE_GFX=4100` (1,025 mV; the N>=3 default 3700 = 925 mV is overridden) plus per-BDF `MI50_VMAX_BDF_OVERRIDES=<pci-0c>=3960,<pci-48>=3960` (990 mV; values < 3840 refused); 0c straps runtime-only via `~/local-ai/scripts/straps_card.sh` (failed on 48)'),
]:
    s = open(p).read()
    if old in s:
        open(p, 'w').write(s.replace(old, new, 1))
    else:
        print('not found:', p.split('/')[-1], old[:40])
print('ok')
