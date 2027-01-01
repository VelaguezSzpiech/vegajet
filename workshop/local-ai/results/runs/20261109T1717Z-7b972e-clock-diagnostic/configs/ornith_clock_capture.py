#!/usr/bin/env python3
r"""Read-only bounded MI50 clock incident capture; never loads a GPU or changes policy.

Preserve the complete versioned gpu_metrics blob for later analysis and decode the
v1.0 clock/temperature/throttle subset at exact offsets taken from the running
kernel's own type information for the module that publishes the blob:

    bpftool btf dump file /sys/kernel/btf/amdgpu format raw \
        | sed -n '/STRUCT .gpu_metrics_v1_0/,/^\[/p'

gpu_metrics_v1_0 (BTF type id 201458, size 80, kernel 7.0.0-42-generic) is a 4-byte
metrics_table_header (structure_size u16, format_revision u8, content_revision u8),
four padding bytes, then system_clock_counter u64 at 8, six uint16 temperatures in
C at 16..26, average_socket_power u16 at 34, energy_accumulator u32 at 36, seven
uint16 average clocks in MHz at 40..52, seven uint16 current clocks in MHz at
54..66, throttle_status u32 at 68, current_fan_speed u16 at 72, pcie_link_width u8
at 74 and pcie_link_speed u8 at 75. Field order, units and the "Temperature in C" /
clocks-in-MHz statements also match /opt/rocm/include/amd_smi/amdsmi.h v1.0 notes.

Only v1.0 is decoded. Any other format/content revision or structure size keeps the
raw blob and reports status "unsupported": offsets are never guessed. All-ones
uint16/uint32 field sentinels are reported as None, matching the local ROCm amdsmi
wrapper (amdsmi_interface.py _validate_if_max_uint). The local headers define no
throttle_status bit meanings, so only the raw mask and its set bit positions are
recorded.

This supplements bench_record and the existing guard; it is not another guard.
"""
import argparse
import datetime
import json
from pathlib import Path
import struct
import time

GPU_METRICS_V1_0_SIZE = 80
GPU_METRICS_V1_0_FORMAT_REVISION = 1
GPU_METRICS_V1_0_CONTENT_REVISION = 0

_METRICS_HEADER = struct.Struct("<HBB")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U16_UNAVAILABLE = 0xFFFF
_U32_UNAVAILABLE = 0xFFFFFFFF

_THROTTLE_STATUS_OFFSET = 68

_TEMPERATURE_OFFSETS = (
    ("edge", 16),
    ("hotspot", 18),
    ("mem", 20),
    ("vrgfx", 22),
    ("vrsoc", 24),
    ("vrmem", 26),
)

_AVERAGE_CLOCK_OFFSETS = (
    ("gfxclk", 40),
    ("socclk", 42),
    ("uclk", 44),
    ("vclk0", 46),
    ("dclk0", 48),
    ("vclk1", 50),
    ("dclk1", 52),
)

_CURRENT_CLOCK_OFFSETS = (
    ("gfxclk", 54),
    ("socclk", 56),
    ("uclk", 58),
    ("vclk0", 60),
    ("dclk0", 62),
    ("vclk1", 64),
    ("dclk1", 66),
)


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _u16_field(blob, offset):
    value = _U16.unpack_from(blob, offset)[0]
    return None if value == _U16_UNAVAILABLE else value


def _decode_throttle_status(blob):
    raw = _U32.unpack_from(blob, _THROTTLE_STATUS_OFFSET)[0]
    if raw == _U32_UNAVAILABLE:
        return {"raw": raw, "active": None, "bits_set": None}
    return {"raw": raw, "active": bool(raw),
            "bits_set": [bit for bit in range(32) if raw & (1 << bit)]}


def decode_gpu_metrics(blob):
    """Decode the v1.0 clock/temperature/throttle subset without guessing offsets."""
    size = len(blob)
    decoded = {"size": size}
    if size < _METRICS_HEADER.size:
        decoded.update(status="truncated",
                       reason="captured bytes shorter than the 4-byte metrics_table_header")
        return decoded
    structure_size, format_revision, content_revision = _METRICS_HEADER.unpack_from(blob, 0)
    decoded["header"] = {"structure_size": structure_size,
                         "format_revision": format_revision,
                         "content_revision": content_revision}
    if size < structure_size:
        decoded.update(status="truncated",
                       reason=f"header declares {structure_size} bytes but {size} were captured")
        return decoded
    if ((format_revision, content_revision) !=
            (GPU_METRICS_V1_0_FORMAT_REVISION, GPU_METRICS_V1_0_CONTENT_REVISION) or
            structure_size != GPU_METRICS_V1_0_SIZE):
        decoded.update(status="unsupported",
                       reason="only gpu_metrics v1.0 (format 1, content 0, 80 bytes) "
                              "has verified offsets; raw blob preserved")
        return decoded
    extra_bytes = size - GPU_METRICS_V1_0_SIZE
    if extra_bytes:
        decoded["extra_bytes"] = extra_bytes
    decoded["status"] = "decoded"
    decoded["abi"] = "gpu_metrics_v1_0"
    decoded["fields"] = {
        "temperature_c": {
            name: _u16_field(blob, offset) for name, offset in _TEMPERATURE_OFFSETS},
        "average_clock_mhz": {
            name: _u16_field(blob, offset) for name, offset in _AVERAGE_CLOCK_OFFSETS},
        "current_clock_mhz": {
            name: _u16_field(blob, offset) for name, offset in _CURRENT_CLOCK_OFFSETS},
        "throttle_status": _decode_throttle_status(blob),
    }
    return decoded


def sample(device):
    vendor, device_id = read(device / "vendor"), read(device / "device")
    if vendor is None or device_id is None:
        blob = None
        decoded = {"status": "device_unreadable", "reason": "PCI identity files unavailable"}
    elif vendor != "0x1002" or device_id != "0x66a1":
        raise ValueError("selected PCI device is not the expected MI50")
    else:
        try:
            blob = (device / "gpu_metrics").read_bytes()
        except OSError as error:
            blob = None
            decoded = {"status": "unreadable", "reason": type(error).__name__}
        else:
            decoded = decode_gpu_metrics(blob)
    header = decoded.get("header")
    legacy_header = None
    if blob is not None and header is not None:
        legacy_header = {"size": len(blob), "format": header["format_revision"],
                         "content": header["content_revision"]}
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
        "gpu_metrics_header": legacy_header,
        "gpu_metrics_hex": None if blob is None else blob.hex(),
        "gpu_metrics_decoded": decoded,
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
    if not 1 <= args.samples <= 12000 or not 0.1 <= args.interval <= 60:
        parser.error("require 1..12000 samples and 0.1..60 seconds between samples")
    if "/" in args.pci or args.pci in (".", ".."):
        parser.error("--pci must be a PCI BDF, not a path")
    device = Path("/sys/bus/pci/devices") / args.pci
    for index in range(args.samples):
        print(json.dumps(sample(device), sort_keys=True), flush=True)
        if index + 1 < args.samples:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
