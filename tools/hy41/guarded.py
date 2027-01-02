#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone HY4 thermal supervisor; do not share its process group with the caller."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# The staged server keeps the helper next to guarded.py.
try:
    from thermal_process import monitor, publish_heat, invalidate_heat, read_millidegrees, required_sensors
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.thermal_process import monitor, publish_heat, invalidate_heat, read_millidegrees, required_sensors


def main():
    cards = []
    for path in sorted(Path("/sys/bus/pci/drivers/amdgpu").glob("*:*")):
        if (path / "device").read_text().strip() in ("0x66a0", "0x66a1"):
            cards.append(path)
    if len(cards) != 3:
        sys.exit("REFUSE: expected three Vega 20 cards")
    def sensor(card, label):
        return [f.with_name(f.name[:-5] + "input") for f in card.glob("hwmon/hwmon*/temp*_label")
                if f.read_text().strip().lower() == label]
    files = required_sensors(cards, sensor)
    limits = {'mem': int(os.getenv('GUARD_MEM', 72)), 'junction': int(os.getenv('GUARD_JUNCTION', 90))}
    if not (0 < limits['mem'] <= 72 and 0 < limits['junction'] <= 90):
        sys.exit('REFUSE: guard limits exceed the local safety envelope')
    heat = os.getenv('HY41_HEAT')
    peak_file = os.getenv('GUARD_PEAKS')
    t0 = time.monotonic()
    peaks = {k: [0] * len(cards) for k in files}

    def readings():
        return {k: [read_millidegrees(f) for f in fs] for k, fs in files.items()}

    def sample():
        t = readings()
        for k in peaks:
            peaks[k] = [max(a, b) for a, b in zip(peaks[k], t[k])]
        if peak_file:
            with open(peak_file, 'w') as f:
                f.write(f"{time.monotonic()-t0:.0f} s, peak memory C {peaks['mem']} junction C {peaks['junction']}\n")
        hot = [f"{k} temperature {t[k]}" for k in limits if max(t[k]) >= limits[k]]
        return hot, max(t['mem']), max(t['junction'])

    invalidate_heat(heat)
    while True:
        hot, mem, junction = sample()
        if mem <= 56 and not hot:
            break
        if time.monotonic() - t0 >= 120:
            print('not cool enough to start', file=sys.stderr)
            return 76
        time.sleep(1)

    asked = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: asked.append(1))
    publish_heat(heat, mem, junction)
    try:
        proc = subprocess.Popen(sys.argv[1:], start_new_session=True)
        return monitor(proc, sample, lambda: bool(asked), heat)
    finally:
        invalidate_heat(heat)
        print('peak memory C', peaks['mem'], 'junction C', peaks['junction'], file=sys.stderr)


if __name__ == '__main__':
    sys.exit(main())
