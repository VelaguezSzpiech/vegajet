#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Thermal supervisors own an isolated Linux process group, never the caller's."""
import os
from pathlib import Path
import signal
import sys
import time


def publish_heat(path, mem, junction):
    """Keep the legacy two-number format; atomically replace a complete sample."""
    if path:
        target = Path(path)
        tmp = target.with_name(target.name + ".new")
        tmp.write_text(f"{mem} {junction}\n")
        os.replace(tmp, target)


def invalidate_heat(path):
    if path:
        Path(path).unlink(missing_ok=True)


def stop_group(proc, graceful=3.0, terminate=2.0):
    """Signal only the group created with start_new_session=True, then reap the leader.

    The leader may exit before a child. Do not equate its poll() with group exit.
    SIGKILL is a last resort; a kernel-stuck process can still resist reaping.
    """
    pgid = proc.pid

    def send(sig):
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False

    def wait_group(seconds):
        deadline = time.monotonic() + seconds
        while True:
            proc.poll()
            if not send(0):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))

    for sig, seconds in ((signal.SIGINT, graceful), (signal.SIGTERM, terminate)):
        if not send(sig) or wait_group(seconds):
            proc.wait(timeout=1)
            return
    send(signal.SIGKILL)
    proc.wait(timeout=2)


def monitor(proc, sample, requested_stop, heat=None, interval=0.2):
    """Return 75 on heat/telemetry failure; never leave an owned child on exceptions.

    sample returns (hot descriptions, memory, junction). A failed sample is
    invalidated immediately and initiates bounded shutdown; no stale cool value
    is published. Both thermal faults and cancellation get bounded shutdown;
    a long unmonitored cleanup grace would itself be unsafe.
    """
    code = None
    try:
        while proc.poll() is None:
            try:
                hot, mem, junction = sample()
                publish_heat(heat, mem, junction)
            except (OSError, ValueError):
                hot = ["thermal telemetry unavailable"]
            if hot:
                print("STOPPED: " + ", ".join(hot), file=sys.stderr)
                code = 75
                break
            if requested_stop():
                code = 0
                break
            time.sleep(interval)
        if code is None:
            code = proc.returncode
        return code
    finally:
        try:
            invalidate_heat(heat)
        finally:
            stop_group(proc)
