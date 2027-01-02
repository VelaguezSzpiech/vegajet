---
name: firmware-sensor-plausibility-audit
description: "Judge whether an unexported vendor firmware sensor reading is a reporting defect or a real physical condition, using only existing logs plus bounded public research"
---

# Firmware sensor plausibility audit

Use when a device throttles, faults or misbehaves while every *exported* sensor looks fine, and a vendor-internal sensor value is suspected (GPU SMU metrics, EC tables, BMC telemetry).

## 1. Find the value and prove it is unexported
- Locate the field in the vendor/firmware header (e.g. `smu11_driver_if.h`) and confirm the driver's export path only reads a different field (e.g. `vega20_hwmgr.c`: `temperature_vrmem = metrics.TemperatureVrMem0`).
- State plainly that standard tools cannot show it. Absence of public reports is then explained by absence of visibility, not rarity — say that instead of implying uniqueness.

## 2. Get per-condition fits from logs you already have
- Parse every raw trace you already recorded; **do not design a new run first**.
- Fit the hidden value against a well-behaved exported one, separately per condition (different fan curve, different power cap, different load).
- Report slope, intercept and the fit *domain* for each condition.

## 3. Interpret the fit correctly — this is where analyses go wrong
- **Stable line across conditions with different cooling** proves only that the sensor is *not separately cooled*. It does **not** distinguish a reporting defect from a real hot node co-located with the reference sensor: the same fan cools both and the same load heats both.
- The decisive evidence for a mis-scale is a physically impossible reading at low power — e.g. 90 °C at 15 W idle while the die and every other sensor sit at ambient.
- A pure unit error gives slope 2, intercept 0; a pure offset gives slope 1. A slope far from both with a large intercept means a derived value or a different channel plus a bias — corroboration only.

## 4. Check the protection path before proposing a fix
- Identify every trip that acts on the value. Vendor firmware often stacks two: an alarm/GPIO reaction at N and a configured limit at N+1. Disabling or raising one leaves the other armed — a run that still trips at N proves nothing about whether an N+1 write applied.
- Confirm the software guard actually watches this value; if it does not, a raised firmware limit hands protection to nothing.
- Flag every extrapolation beyond the measured fit domain explicitly, and prefer a limit that keeps the firmware bound binding rather than pushing the guard past its own threshold.

## 5. Research the fix path, but separate mechanism from board precedent
- Mechanism precedent (a tool that writes the table at runtime, documented kernel interface) does not transfer across board variants or VBIOS images. Say "same mechanism, different table".
- Record zero-result searches *with their scope*: issue/PR search is not code search; rate-limited or blocked engines (Reddit, grep.app, Brave, DuckDuckGo) must be named as gaps.

## 6. Verify claims against real output
- Never assert a file's size or line count from memory; run `wc -lc` and quote it.
- When a proof expectation includes a number, re-derive it from the command's actual output before declaring, and re-declare if the file changed after the last edit.
