#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vegajet-ds41-iq1m: start DeepSeek V4.1 Flash IQ1_M (42f812a1) on http://127.0.0.1:8110/v1 under gpuq."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

SERVE_PY = str(Path(__file__).resolve().parent / "ds41_iq1m_serve.py")


def ras_snapshot():
    parts = []
    for dev in sorted(d.name for d in Path("/sys/bus/pci/drivers/amdgpu").glob("*:*")):
        for blk in ("umc", "gfx", "sdma", "mmhub"):
            p = Path(f"/sys/bus/pci/devices/{dev}/ras/{blk}_err_count")
            if p.exists():
                parts.append(p.read_text().strip().replace(" ", "").replace("\n", ","))
    return ";".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(prog="vegajet-ds41-iq1m", description=__doc__)
    p.add_argument("--port", type=int, default=8110)
    p.add_argument("--slots", choices=("36", "auto"), default="36")
    p.add_argument("--hours", type=float, default=0.5, help="gpuq lease hours (default 0.5, max 6)")
    p.add_argument("--power-cap", type=int, default=175, help="per-card gpuq power cap in W, 160..200 (default 175)")
    p.add_argument("--wait", type=int, default=30, help="gpuq wait seconds")
    p.add_argument("--dry-run", action="store_true", help="check assets, SHA-256, and host RAM without cards")
    a = p.parse_args(argv)
    if a.dry_run:
        return subprocess.call([sys.executable, "-B", SERVE_PY, "--dry-run", "--slots", a.slots])
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", a.port))
        except OSError:
            sys.exit(f"REFUSE: port {a.port} is in use")
    sec = max(60, int(a.hours * 3600))
    before_ras = ras_snapshot()
    cmd = [
        "gpuq", "run", "--exclusive", "--power-cap", str(a.power_cap), "--wait", str(a.wait), "--max-sec", str(sec), "--stop-on-disconnect",
        *(["--campaign", "--reason", "ds41-iq1m-live"] if sec > 1800 else []),
        "--purpose", "ds41-iq1m-live",
        "--desc", "Serve DeepSeek V4.1 Flash IQ1_M (42f812a1) on 127.0.0.1:8110 (C=1, untouched kernels)",
        "--", sys.executable, "-B", SERVE_PY, "--port", str(a.port), "--slots", a.slots,
    ]
    c = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        if c.poll() is None:
            try:
                os.killpg(c.pid, signal.SIGINT)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    rc = c.wait()
    after_ras = ras_snapshot()
    if before_ras != after_ras:
        print("MEMORY ERROR COUNTERS CHANGED during ds41-iq1m!", file=sys.stderr)
        return 9
    return 0 if stopping and rc in (0, 1, 130, -2) else rc


if __name__ == "__main__":
    sys.exit(main())
