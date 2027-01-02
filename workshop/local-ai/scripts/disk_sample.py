#!/usr/bin/env python3
"""Sample block-device read throughput, to separate RAM/page-cache hits from NVMe pulls.

The MoE decode path with --moe-cache-mib 0 serves non-resident experts out of the mmap'd
GGUF. If those pages are in page cache the read costs nothing; if not, it costs NVMe.
This meter makes that difference visible instead of inferred.

Usage: python3 scripts/disk_sample.py --out results/x.csv --seconds 900 [--device nvme2n1]
"""
import argparse
import csv
import re
import time
from pathlib import Path


def read_diskstats(device: str):
    """Return (read_sectors, read_ms) for the whole device, else None."""
    try:
        lines = Path("/proc/diskstats").read_text().splitlines()
    except OSError:
        return None
    for ln in lines:
        f = ln.split()
        if len(f) < 14:
            continue
        if f[2] == device:
            # f[5] sectors read, f[6] ms reading
            return int(f[5]), int(f[6])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/disk-sample.csv")
    ap.add_argument("--seconds", type=int, default=900)
    ap.add_argument("--device", default=None, help="whole-device name, e.g. nvme2n1")
    a = ap.parse_args()

    dev = a.device
    if dev is None:
        # /dev/nvme2n1p3 -> nvme2n1
        for part in Path("/proc/mounts").read_text().splitlines():
            f = part.split()
            if len(f) > 1 and f[1] == "$MNT/d":
                m = re.match(r"/dev/(\w+)", f[0])
                if m:
                    dev = re.sub(r"p\d+$", "", m.group(1))
                break
    if not dev:
        print("could not determine device")
        return 2

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev = read_diskstats(dev)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "elapsed_s", "read_mib_s", "read_mib_total", "await_ms"])
        total = 0.0
        while time.time() - t0 < a.seconds:
            time.sleep(1.0)
            cur = read_diskstats(dev)
            if not cur or not prev:
                prev = cur
                continue
            d_sect = cur[0] - prev[0]
            d_ms = cur[1] - prev[1]
            mib = d_sect * 512 / 2**20
            total += mib
            await_ms = (d_ms / max(1, d_sect / 8)) if d_sect else 0.0
            w.writerow([f"{time.time():.3f}", f"{time.time()-t0:.1f}",
                        f"{mib:.2f}", f"{total:.1f}", f"{await_ms:.2f}"])
            fh.flush()
            prev = cur
    print(f"wrote {out} device={dev} total_read={total:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
