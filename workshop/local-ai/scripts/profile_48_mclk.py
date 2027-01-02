#!/usr/bin/env python3
"""Set <pci-48> mclk_mhz to 1140 in ~/.config/vegajet/hw_profile.json (48 now runs 1140 MHz); print entries."""
import json, os
p = os.path.expanduser("~/.config/vegajet/hw_profile.json")
d = json.load(open(p))
for g in d["gpus"]:
    if g["bdf"] == "<pci-48>":
        g["mclk_mhz"] = 1140
s = "{\n  \"gpus\": [\n" + ",\n".join("    " + json.dumps(g) for g in d["gpus"]) + "\n  ]\n}\n"
open(p, "w").write(s)
print([(g["bdf"], g["bw_hbm_gbs"], g["mclk_mhz"]) for g in d["gpus"]])
