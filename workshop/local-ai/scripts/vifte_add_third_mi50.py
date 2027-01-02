#!/usr/bin/env python3
"""2026-11-26 (user-approved): make vifte cover all three MI50s. Run with sudo. Backs up every file it edits.
- Live cooling.json: add /gpu-amd/2 (<pci-48>) junction to "Mix/MI50 hottest junction"; add its sensor entries.
- live_safety.py: BDFS include <pci-0c> (safety floor / emergency / HBM minimum airflow).
- vifted.service ExecStartPre: wait for all three cards' sensors.
"""
import json, shutil, time

ts = time.strftime("%Y%m%d-%H%M%S")
cfg = "/var/lib/vifte/Configurations/Live cooling.json"
safety = "/opt/vifte/vifte/live_safety.py"
unit = "/etc/systemd/system/vifted.service"
for p in (cfg, safety, unit):
    shutil.copy2(p, f"{p}.pre-3gpu-{ts}")

doc = json.load(open(cfg))
d = doc["FanControl"]
mix = next(x for x in d["CustomSensors"] if x["Identifier"] == "Mix/MI50 hottest junction")
if "/gpu-amd/2/temperature/1" not in [s["Identifier"] for s in mix["SelectedSensors"]]:
    mix["SelectedSensors"].append({"Identifier": "/gpu-amd/2/temperature/1"})
have = {t["Identifier"] for t in d["TemperatureSensors"]}
for key, nick in (("0", "edge"), ("1", "junction"), ("2", "mem"), ("vr_gfx", "VR_GFX"), ("vr_soc", "VR_SOC"), ("vr_mem", "VR_MEM")):
    ident = f"/gpu-amd/2/temperature/{key}"
    if ident not in have:
        d["TemperatureSensors"].append({"Identifier": ident, "IsHidden": False, "NickName": nick})
with open(cfg, "w") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False)
print("mix:", [s["Identifier"] for s in mix["SelectedSensors"]])

s = open(safety).read()
old = 'BDFS = ("<pci-45>", "<pci-48>")'
if old in s:
    s = s.replace(old, 'BDFS = ("<pci-0c>", "<pci-45>", "<pci-48>")  # 2026-11-26: third MI50')
    open(safety, "w").write(s)
print("safety BDFS line:", [l for l in s.splitlines() if l.startswith("BDFS")])

u = open(unit).read()
old = "for b in ('<pci-45>','<pci-48>')"
if old in u:
    u = u.replace(old, "for b in ('<pci-0c>','<pci-45>','<pci-48>')")
    open(unit, "w").write(u)
print("unit waits for 0c:", "<pci-0c>','<pci-45>','<pci-48>'" in u)
print("backup suffix: .pre-3gpu-" + ts)
