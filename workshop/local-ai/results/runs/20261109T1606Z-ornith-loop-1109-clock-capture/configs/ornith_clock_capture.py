#!/usr/bin/env python3
"""Read-only bounded MI50 clock incident capture; never loads a GPU or changes policy.

Preserve the complete versioned gpu_metrics blob for later analysis. In particular,
do not guess temperature units or field offsets for an unfamiliar metrics version.
This supplements bench_record and the existing guard; it is not another guard.
"""
import argparse
import datetime
import json
from pathlib import Path
import time


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def sample(device):
    if read(device / "vendor") != "0x1002" or read(device / "device") != "0x66a1":
        raise ValueError("selected PCI device is not the expected MI50")
    blob = (device / "gpu_metrics").read_bytes()
    if len(blob) < 4 or int.from_bytes(blob[:2], "little") != len(blob):
        raise ValueError("gpu_metrics header length differs from captured payload")
    sensors = {}
    for directory in sorted((device / "hwmon").glob("hwmon*")):
        sensors[directory.name] = {
            path.name: read(path)
            for pattern in ("temp*_input", "temp*_label", "temp*_crit",
                            "power1_*", "freq*_input")
            for path in sorted(directory.glob(pattern))
        }
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "monotonic_ns": time.monotonic_ns(),
        "pci_bdf": device.name,
        "gpu_metrics_header": {"size": len(blob), "format": blob[2], "content": blob[3]},
        "gpu_metrics_hex": blob.hex(),
        "sysfs": {name: read(device / name) for name in (
            "power_dpm_force_performance_level", "pp_dpm_sclk", "pp_dpm_mclk",
            "gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total")},
        "hwmon_raw": sensors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", default="<pci-0b>")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if not 1 <= args.samples <= 3600 or not 0.1 <= args.interval <= 60:
        parser.error("require 1..3600 samples and 0.1..60 seconds between samples")
    if "/" in args.pci or args.pci in (".", ".."):
        parser.error("--pci must be a PCI BDF, not a path")
    device = Path("/sys/bus/pci/devices") / args.pci
    for index in range(args.samples):
        print(json.dumps(sample(device), sort_keys=True), flush=True)
        if index + 1 < args.samples:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
