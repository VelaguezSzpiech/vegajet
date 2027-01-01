# MI50 clock collapse — cause, fix and operations

> **CURRENT RIG STATE — 2026-12-11:** 1200 W PSU; 200 W per MI50; 1140 MHz HBM on all cards; MaxVoltageGfx 4100 and stock HBM timings. Agent/harness HBM hard stop 75 °C; guard kill 80 °C HBM/edge/VR and 90 °C junction; 0 UE/DE. Warm HBM read 841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s (0c/45/48), TP=3 33.38/33.33/33.29%. Older conflicting policy and rig-state statements below are historical and superseded; see `$HOME/local-ai/RIG-POLICY.md`.

Complete reference for the sustained-load clock collapse on the MI50 and the software fix installed on
2026-11-12. Written by session 1371ca (Claude Code), continuing session 427498.

- Proven facts live in `GOLDEN.md` (rows named below). Narrative and raw detail: `FINDINGS.md`, section
  "2026-11-12 — Clock collapse traced to hidden TemperatureVrMem1" and Addenda 1–5.
- Times are UTC unless marked CET. Run ids are directories under `results/runs/`.
- Card: AMD Radeon Instinct MI50 32 GB (Vega20, `1002:66a1`, `<pci-0b>`), stock server VBIOS
  `113-D1631711-100`, in-tree `amdgpu`, Ubuntu kernel 7.0.0-42.

## 1. Summary

| | |
|---|---|
| Symptom | Under sustained 150 W load on the quiet fan curve the card dropped to ≈922 MHz sclk / 350 MHz mclk after about 4.5 minutes, with every visible temperature moderate |
| Cause | Two firmware protections on one regulator sensor that Linux does not export (`TemperatureVrMem1`). It reads about 50 units higher than the visible memory-regulator temperature, so both protections fire on a cool card |
| Fix | Raise the firmware limit for that sensor from 115 to 135 and switch off the firmware's reaction to the regulator's VR-hot line. Both are runtime settings in the card's RAM; nothing is flashed |
| Result | 606.8 s at 150 W on the quiet curve with full clocks; hidden sensor levelled at 116–117 (G-MS-09) |
| Installed | `mi50-vrmem-fix.service` (applies the fix at boot) and `mi50-vrmem1-watch.service` (stops inference if the hidden sensor reaches 128) |
| Not yet proven | The boot-time write path (first reboot), runs longer than 10 minutes, the real temperature of that regulator |

## 2. Symptom

- Clocks fall to the lowest power level: sclk ≈ 922–930 MHz, mclk 350 MHz, socclk 309 MHz, about 50–80 W,
  while `gpu_busy_percent` stays at 100 %.
- It happened under `auto`, `high` and `profile_peak`, with different engines and fresh processes, and with
  no driver-to-firmware message at onset. Workload causes (page faults, VRAM spill, scheduling, request
  phase) were ruled out from existing run data (FINDINGS, main section).
- Time to collapse depended only on how warm the card was at load start: 28–36 s from a 44 °C edge start,
  234–284 s from a 28–31 °C start (25 runs).
- At onset the visible sensors read: edge ≈ 55 °C, junction ≈ 72 °C, HBM ≈ 58 °C, VrGfx ≈ 60, VrSoc ≈ 58,
  VrMem0 42. Limits for those are 100 / 100 / 94 / 115 / 115 / 115.

## 3. The hidden sensor

- The firmware's metrics table (`SmuMetrics_t`, `smu11_driver_if.h`) has two memory-regulator
  temperatures: `TemperatureVrMem0` at offset 48 and **`TemperatureVrMem1` at offset 50**. The kernel's
  `gpu_metrics` exports only VrMem0. No tool shows VrMem1 (`sensors`, `rocm-smi`, `amd-smi`, MangoHud).
- It is read with `scripts/smu_metrics_raw.bt`, a read-only bpftrace kretprobe on
  `vega20_get_metrics_table` that prints the whole table. Other offsets: VrGfx 44, VrSoc 46, Liquid 52,
  Plx 54, ThrottlerStatus 56.
- Readings (G-HW-14, G-HW-16): 89–90 at cold idle (15 W, everything else 24–28 °C); 99–102 at VrMem0 34;
  106–109 at 38; 113–115 at 42; 116–117 at 43–44.
- Relationship to the visible sensors, least squares over 2,637 samples from four runs:

  | visible sensor | slope | offset | R² | worst error |
  |---|---|---|---|---|
  | VrMem0 | 1.57 | 47.8 | 0.978 | 2.9 |
  | VrGfx | 0.70 | 71.2 | 0.982 | 2.7 |
  | VrSoc | 0.74 | 70.9 | 0.976 | 3.4 |
  | HBM | 0.75 | 69.2 | 0.713 | 9.5 |
  | edge | 0.74 | 72.1 | 0.696 | 10.0 |
  | junction | 0.39 | 82.6 | 0.422 | 12.0 |

  Working rule: **raw VrMem1 ≈ 1.5 × VrMem0 + 50**. It is not a doubled copy of any visible sensor
  (a plain 2× is off by 34–42 for every one).
- **Its real temperature is not known.** The values are raw units; never show them as °C. A reading of 90
  on a 15 W idle card whose die and other regulators are near room temperature is the reason it is treated
  as mis-scaled. Nobody has measured the board. The fit excludes a separately cooled sensor; it does not
  exclude a hot part sitting next to the mem0 regulator.

## 4. The two trips

Both watch raw VrMem1. They are one unit apart, so removing one exposes the other.

| Trip | Fires at raw | What the card does | ThrottlerStatus | Controlled by |
|---|---|---|---|---|
| VR-hot reaction | ≈ 114 | All clocks to the lowest level (925 / 350 / 309 MHz), ≈ 50–80 W | 0 | `pp_features` bits 20 and 21 (VR0HOT, VR1HOT) |
| Thermal limit | 115 | sclk ≈ 930 MHz, mclk moving between 350 / 800 / 1000 MHz, ≈ 74 W | bit 7 (`TEMP_VR_MEM1`) | `Tvr_memLimit` in the PowerPlay table |

ThrottlerStatus bit 13 (0x2000) is PPT, the 150 W power cap; it is set during normal load and is not a fault.

## 5. Evidence: the runs

All at 150 W with the same harness (`run/thermal-background-203a98.py`, model `flash-next-coder`) unless noted.

| Run | Fan | `Tvr_memLimit` | VR-hot | Outcome |
|---|---|---|---|---|
| quiet baselines (2026-11-11/12, e.g. `20261112T0037Z-d89da8-global`) | quiet | 115 | on | Collapse at 278 s and 284 s from cold |
| `20261112T0104Z-427498-fullblower` | fixed 100 % | 115 | on | 609 s, no collapse; raw VrMem1 plateau 107–108 |
| `20261112T0130Z-427498-quiet-vrmem160` | (100 % by mistake) | 160 | on | Invalid: `coolercontrold` re-applied the loud profile (G-SF-11) |
| `20261112T0234Z-427498-quiet-vrmem160-r2` | quiet | 160 | on | Collapse at ≈219 s (warm start) at raw 114, no throttle bit (G-NO-14) |
| `20261112T0300Z-427498-idle-limit85-probe` | — | 85 (idle) | on | Table write crashed the kernel, PC rebooted (G-SF-12) |
| `20261112T0158Z-1371ca-quiet-vrhot-off` | quiet | 115 | **off** | 59 s at raw 114 with full clocks, then bit 7 at 291 s (raw 115); throttled to the end (G-MS-08, G-NO-15) |
| `20261112T0214Z-1371ca-quiet-vrhot-off-vrmem135` | quiet | **135** | **off** | **Held 606.8 s.** No sample below 1000 MHz sclk, never bit 7 (G-MS-09) |

Detail of the run that held:
- 967 busy tracer samples: sclk never below 1000 MHz; mclk 1000 MHz (942) or 800 MHz (25).
- Raw VrMem1 passed 114 at 211 s, 115 at 275 s, 116 at 298 s, 117 at 445 s. One-minute means from 300 s:
  115.1, 115.9, 116.0, 116.4, 116.3.
- 8 requests at 72.3–74.8 s each. In the VR-hot-off-only run the last three took 82, 107 and 110 s.
- Peaks: edge 56, junction 75, HBM 60, VrGfx 65, VrSoc 62, VrMem0 44. Fan 46 → 75 % (1634 → 3358 RPM).

What the last two runs established:
- The firmware honours a runtime `pp_features` change (VR-hot off removed the unflagged collapse).
- The firmware honours a runtime `Tvr_memLimit` (330 s at or above the stock limit without bit 7).
- The limit-160 run failed only because VR-hot was still on.

## 6. The fix

Three settings, all in the card's RAM. A reboot returns the card to stock; the boot unit re-applies them.

1. **PowerPlay table:** the stock table with one change, `Tvr_memLimit` 115 → 135. That is a 16-bit value
   at file offset 522 (PPTable offset 48, table start 474). Stock copy:
   `backups/pptable/pp_table-stock-20261112.bin` (1,730 bytes, sha256 `26ccc802…cc48a`). Modified copy:
   `backups/pptable/pp_table-vrmem135-1371ca.bin` (sha256 `8bd2034e…c273e`). Decoder:
   `scripts/pptable_decode.c`, built against
   `$MNT/coding/projects/mi50-kernel-research-20261112/src/ubuntu/linux-7.0/drivers/gpu/drm/amd/pm/powerplay/inc`.
2. **Power cap 150 W**, because a table write resets it to 225 W.
3. **`pp_features` = 0x18c0e2cf**, which is the stock value 0x18f0e2cf with VR0HOT and VR1HOT off. A table
   write switches them back on (it leaves 0x18f0e2ff), so this comes last.

Order: table → cap → features (G-SF-14).

Why 135: by the working rule it corresponds to a visible VrMem0 of about 55 °C, against a tested maximum of
44 °C. That is an extrapolation beyond the measured range (VrMem0 26–44). 160 was not used because it
leaves less firmware protection.

What still protects the card:
- Firmware: all other thermal limits (edge 100, hotspot 100, HBM 94, VrGfx 115, VrSoc 115), the memory
  regulator limit at 135, and the emergency shutdown (FW_CTF).
- `mi50-guard`: edge/HBM ≥ 80 °C, junction ≥ 90 °C, any visible VR temperature ≥ 80 °C, blower stall,
  telemetry loss.
- `mi50-vrmem1-watch`: hidden sensor ≥ 128.

What was given up: the firmware no longer reacts to the regulator's VR-hot line. If that line is an honest
alarm from a part that really runs hot, only the 135 limit and the 128 cutoff stand behind it. A physical
measurement (section 10) is the way to close that.

## 7. What is installed

| Piece | Where | Purpose |
|---|---|---|
| `mi50-vrmem-fix.service` | `/etc/systemd/system/` (enabled) | Runs `/usr/local/sbin/mi50-vrmem-fix 150` once at boot |
| `/usr/local/sbin/mi50-vrmem-fix` | source: `scripts/mi50-vrmem-fix.sh` | The boot script |
| `/usr/local/share/mi50/pp_table-vrmem135.bin` + `.sha256` | copy of the modified table | Written to the card |
| `/var/lib/mi50-vrmem-fix/attempt` | exists only during a write | Crash-loop marker |
| `mi50-vrmem1-watch.service` | `/etc/systemd/system/` (enabled) | Runs `scripts/vrmem1_watch.py --trip 128` |
| `run/vrmem1` | written every second | Latest raw value and its time |

Boot order: `mi50-vrmem-fix` → `mi50-power-cap` → `coolercontrold`, `mi50-guard`, display manager →
`mi50-vrmem1-watch`. The fix runs first so that nothing reads the card's sensors during the table write.

What the boot script does, in order:
1. Finds the MI50 and waits up to 60 s for `amdgpu` power management.
2. Checks its table file against the stored checksum.
3. Compares the live table: already the fix → skip the write; neither stock nor the fix → fail, touch nothing.
4. If the marker exists → fail, leave the card stock (an earlier boot died during the write).
5. Refuses to write if `mi50-guard` or `coolercontrold` is running.
6. Writes the marker, writes the table, waits 3 s, checks the kernel log for firmware errors, reads the
   table back, removes the marker.
7. Sets the cap, checks it; checks `pp_features` is one of the four expected values, writes 0x18c0e2cf,
   checks it.
8. Selects the CoolerControl fan4 profile: "MI50 blower quiet" on success, "MI50 blower load-max" on any
   failure (a stock card on the quiet curve collapses). It only edits the config while `coolercontrold` is
   stopped.

The watcher reads raw VrMem1 about once a second (the guard's own sensor reads make the probe fire). Three
consecutive readings ≥ 128 call the guard's `trip()`: latch `run/TRIPPED`, inference service stopped,
engine processes killed. It ignores values outside 40–250. If bpftrace or the kernel symbol
`vega20_get_metrics_table` is missing, the service restarts every 5 s and logs the error.

Tested so far: the "table already applied" path of the boot script on the live card; the watcher's trip
decision with the trip action mocked. Not tested: the write path at boot; a real trip.

## 8. Operating it

**After every reboot** (the first one is the first real test of the boot path):

```bash
systemctl status mi50-vrmem-fix --no-pager          # expect: active (exited)
journalctl -b -u mi50-vrmem-fix --no-pager          # expect: "pp_table written", "cap 150 W, pp_features ...18c0e2cf"
head -1 /sys/class/drm/card*/device/pp_features     # expect: 0x0000000018c0e2cf
cat ~/local-ai/run/vrmem1                           # expect: about 90-100 at idle, fresh timestamp
journalctl -b -u coolercontrold | grep fan4         # expect: Profile: MI50 blower quiet
```

**If `mi50-vrmem-fix` shows failed:** the card is stock and the fan is on the loud profile. Nothing is
harmed. Read the journal line starting `mi50-vrmem-fix: FAILED:`.
- "marker … present": an earlier boot died during the write. Look at `journalctl -b -1 -k | grep amdgpu`
  before retrying. Retry with `sudo rm /var/lib/mi50-vrmem-fix/attempt` and a reboot.
- "live pp_table is neither stock nor the fix": the VBIOS or driver changed the table. The modified file
  must be rebuilt from the new stock table (section 9).
- "unexpected pp_features": a driver update changed the feature mask. Compare with the four values in the
  script before changing anything.

**If the guard trips with "hidden VrMem1":** the sensor reached 128 for three seconds. Do not just delete
the latch. Check the blower (RPM, dust, profile), the room temperature and the load, then clear
`run/TRIPPED` as for any other trip.

**Watching the sensor during work:** `watch -n1 cat ~/local-ai/run/vrmem1`. Full table:
`sudo bpftrace ~/local-ai/scripts/smu_metrics_raw.bt`.

**Undo completely:**

```bash
sudo systemctl disable --now mi50-vrmem1-watch
sudo systemctl disable mi50-vrmem-fix
sudo reboot
```

After that reboot the card is stock, but `/etc/coolercontrol/config.toml` still selects the quiet profile.
Switch fan4 to load-max with the daemon stopped (G-SF-11), or the collapse returns.

**After a kernel update:** check that the watcher still runs (`systemctl status mi50-vrmem1-watch`) and
that `pp_features` still reads 0x…18c0e2cf after boot.

## 9. Rules for anyone writing the table again

- A table write with sensor readers running crashed the kernel once (G-SF-12: firmware stopped answering,
  then a NULL dereference in `vega20_get_metrics_table` from a temperature read; the PC rebooted). The
  value written then was 85, below the sensor's idle reading; which of the two caused it is not known.
- Before any write: stop `mi50-guard`, `mi50-vrmem1-watch`, `coolercontrold`, the inference service and
  any desktop sensor panel (`sysmon-panel` reads the card every second).
- After the write and before restarting any reader: check `journalctl -k` for `Failed to send message` or
  `Failed to setup`. If either appears, do not start the readers; reboot.
- Read the table back and compare it with the file.
- Re-apply the cap and `pp_features` afterwards (G-SF-14).
- Never write a limit below the sensor's current reading.
- `coolercontrold` rewrites its config when it stops: edit profiles only while it is stopped and confirm
  the journal line `Successfully applied:: it8686 | fan4 | Profile: …` (G-SF-11).

## 10. Open items

- **Long runs.** Ten minutes is the longest tested. The sensor was levelling at 116–117; a 30–60 minute
  soak on the quiet curve would confirm the plateau. It needs the user's approval as a long run above 100 W.
- **Real temperature.** An IR thermometer or probe on the memory-regulator end of the board at idle, where
  the hidden sensor claims about 90. A cool reading confirms the mis-scale; a hot one means that area needs
  airflow or a heatsink and the limits should go back to stock.
- **Above 150 W.** Not tested with the fix.
- **The high-pitched whine** the user heard around the 02:42 CET crash and earlier when overheating:
  unexplained.
- **`ThrottlerStatus` stays 0 during the VR-hot collapse.** Consistent with VR-hot being a separate
  feature from the thermal throttler, not confirmed from firmware documentation.
- **Where the 114 threshold lives** (table, firmware or the regulator chip): unknown.

## 11. Alternatives considered

| Option | Verdict |
|---|---|
| Keep the loud fan profile (100 % from 52 °C junction) | Works (609 s, no collapse), loud. It remains the fallback the boot script selects on failure |
| Raise `Tvr_memLimit` alone | Does not work (G-NO-14) |
| Switch VR-hot off alone | Does not work (G-NO-15) |
| Lower the cap to 100 W | Held for over 12 minutes earlier; costs speed |
| Edit and flash the VBIOS | Not possible in practice: only signed images pass the card's check |
| Crossflash another official image (`113-D1631700-111`, Apple Pro VII `113-D163A1XT-045`, V420 `113-D1640200-043`) | Not needed for this fault; no source says it changes this sensor; no dual BIOS, and one user needed an SPI programmer to recover. External sources only (FINDINGS Addendum 5) |
| Heatsink or airflow on the regulator area | Only useful if the measurement in section 10 shows a real hot part |

External research on public reports: `$HOME/Desktop/mi50-vrmem1-research-2026-11-12.md` (peer
session). No public report of this sensor or of a thermal-limit edit on this card was found.

## 12. User decisions (session 1371ca, 2026-11-12)

1. Approved one VR-hot test (RAM-only, quiet curve, 150 W, 10 min).
2. Approved one combined test (`pp_table` limit 135 + VR-hot off).
3. Chose "boot unit + guard cutoff" for the permanent setup.

Recorded in `docs/DECISIONS.md`.

## Resolution on the 3-card rig (2026-12-11)
On VBIOS 113-D1631700-111 the affected card is <pci-48> (uid `<machine-id>`): its VrMem1 (SMU metrics +50) idles at
~111 raw against `Tvr_memLimit` 115 and pinned the card at ~923 / 350 MHz after ~20 s of load. Boot-time fix keyed by
unique_id: `Tvr_memLimit` 135, `pp_features` 0x18f0e2ff -> 0x18c0e2ff, `mi50-vrmem1-watch` trip at raw >= 128,
`amdgpu.cwsr_enable=0`. Verified: 200 s continuous Hy4 TP=3 decode at 1140 MHz memory clock, ThrottlerStatus 0x0,
VrMem1 peak 118, RAS 0. The other two cards read ~37 and keep the stock table.
