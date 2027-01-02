---
name: mi50-mclk-step-qualification
description: "Step one MI50's HBM memory clock (e.g. 1000→1080→1140 MHz) on the 3x MI50 box and qualify each step with a guarded soak plus a VegaJet TP=2 parity bench, 150 W cap."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# MI50 per-card MCLK step qualification (workstation, 3x MI50)

Use when the user approves raising or lowering one card's HBM2 memory clock. Never step without approval.

## Preconditions
- `ls /sys/class/kfd/kfd/proc` empty, `gpuq status` = FREE, no `~/local-ai/run/TRIPPED`.
- Card IDs by sysfs `unique_id`; KFD scan positions 0=0c, 1=45, 2=48 (check `vegajet doctor --gpu list`).

## 1. Set the clock (G-SF-12)
`sudo ~/local-ai/scripts/set_mclk_48.sh <1000|1080|1140>`
- Edits `MI50_MCLK_BDF_OVERRIDES` in `/etc/systemd/system/mi50-autosetup.service.d/10-first-3card-boot.conf` (backup first).
- Stops vifted and mi50-guard (the blower drops to full airflow), reruns `mi50-autosetup`, restarts both services in a trap, then reads back MCLK, 150 W cap and MaxVoltageGfx 4100 on all cards.
- For another card, copy the script and change the BDF.

## 2. Screen: guarded HBM soak (gpuq)
`gpuq run --purpose ... --max-sec 300 -- bash $MNT/coding/projects/mi50-clean/scripts/phase2_soak48.sh <tag>`
- Uses `char3_loop.py --tmem-stop 60` with `hbm2_arena_soak --soak --device N --fill-chunk-mib 256`.
- Never SIGKILLs on power, temperature or CE; kills only on UE, DE or a real amdgpu fault line.
- At 150 W the soak usually stops after 1–2 runs (~2 s) on the rule of 2 consecutive samples >150 W. That is a **screen**, not a qualification.
- Samples vifted's "MI50 hottest junction" mix every second (`vifte_mix_sample.py`) into `logs/phase2_48_<tag>.csv`.

## 3. Gate: VegaJet TP=2 raw bench (main qualification)
`cd .../vegajet-v011-integration/results && gpuq run --purpose ... --max-sec 1500 --loads 1 -- bash tp2x16-window.sh <name> raw`
- `VJ_GPU_DEVICES=0,2`; `arm.py` enforces 150 W, rolling ≤155/160 W, CE limit (0,0) on both ranks (soft SIGINT drain), UE/DE hard stop, and that 45 stays idle.
- Pass = tg128 129/129 (first_diff -1), 32/32, 0 UE/DE, +0 CE, TMem < 60 °C. Add a `prefill` window for heavier HBM load.
- The rc=1 from gpuq's `_finish` StateLock TimeoutError is harmless; read bench.log.

## 4. Report per step
MCLK | soak seconds + bench seconds | GB/s | tg128/tg512 | parity | peak W | peak TMem / VR_MEM | 6-block RAS delta. Mark it "screened" if only the short soak ran. Lock the highest clean step; revert with step 1 at the previous value on any CE, UE/DE, parity diff or TMem ≥ 60 °C.

## Gotchas
- The secret-scrub hook blocks heredocs and pipes that read files: write scripts with the write tool and run them as files.
- vifte `/gpu-amd/N` order follows the device path: 0=0c, 1=45, 2=48.
- <pci-45> logs ~+10 UMC CE per HBM soak run even at stock 1000 MHz (known card weakness), so keep it out of MCLK tests.
