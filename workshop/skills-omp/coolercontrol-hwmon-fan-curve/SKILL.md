---
name: coolercontrol-hwmon-fan-curve
description: "Bind a motherboard hwmon fan channel to a GPU/other temperature with a quiet CoolerControl graph profile, including blower start-threshold and config-edit gotchas."
---

# CoolerControl fan curve on an hwmon channel

Use when a fan header (e.g. `it8686 fan4`) must follow a GPU sensor (e.g. amdgpu `temp2` = junction) and must be quiet.

## Steps

1. Map the channel and its owner first: read `/sys/class/hwmon/hwmon*/name`, `pwmN`, `pwmN_enable`, `fanN_input`. `pwmN_enable=2` is BIOS auto; `1` is manual.
2. Remove every other writer of that channel (systemd units, scripts). Two writers fight; CoolerControl only writes when its computed duty changes, so a 20 Hz daemon wins.
3. Measure the fan before designing the curve: sweep duty 0/30/60/90/120/255 for ~5 s each, logging `pwmN` and `fanN_input`. Note the cold-start threshold (many blowers need ~20 % and 5–10 s) and stall band.
4. Measure the load temperature realistically: prefer the real workload (LLM/inference) over a synthetic burn. A compute-only burn can trip safety guards that watch for low-clock spin states.
5. Edit `/etc/coolercontrol/config.toml` while the daemon is stopped, then start it:
   - `[device-settings.<device_uid>]` → `fanN = { profile_uid = "<uid>" }`
   - `[[profiles]] p_type = "Graph"`, `speed_profile = [[temp, duty], ...]`, `temp_source = { temp_name = "temp2", device_uid = "<gpu_uid>" }`
   - use `function_uid = "0"` (Identity). The built-in "Standard" function ramps duty only ~2–3 %/s and can leave a blower stalled through a load step.
6. Confirm in the journal: `Successfully applied:: <device> | fanN | Profile: <name>`.
7. Verify: idle stays silent (0 rpm) with no on/off cycling; under load duty tracks the curve and `pwmN` holds its value (no EC stomp); clean daemon stop behaviour (`pwmN_enable` goes back to 2).

## Design notes

- Quiet blower: dead zone (0 %) up to a few °C above the passive idle equilibrium, then a single steep step to ≥ the start threshold; gentle ramp 55–70 °C, steep top end (86 % by 80 °C, 100 % by 86 °C).
- Low duty on a blower often cools no better than fan-off (duct restricts convection) — do not park it at 10–25 %.
- Warn about lost protections when replacing a custom daemon: no stall→100 % or high-temp override unless kept elsewhere.
