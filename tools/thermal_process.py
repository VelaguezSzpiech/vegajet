#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Thermal supervisors own an isolated Linux process group, never the caller's."""
import os
from pathlib import Path
import stat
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


def read_millidegrees(path):
    value = int(Path(path).read_text())
    if value < 1000:
        raise ValueError("invalid powered-card temperature")
    return value // 1000


def required_sensors(cards, lookup):
    """The count is per card: duplicate labels cannot stand in for a missing card."""
    watches = {"mem": [], "junction": []}
    for card in cards:
        for label, inputs in watches.items():
            found = lookup(card, label)
            if len(found) != 1:
                raise ValueError("expected one " + label + " temperature sensor per card")
            inputs.append(found[0])
    return watches


def read_heat(path):
    """Public status uses the same two positive readings and 2 s heartbeat as the engine."""
    if not path:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if not (stat.S_ISREG(st.st_mode) and 0 < st.st_size < 64 and
                    0 <= time.time_ns() - st.st_mtime_ns <= 2_000_000_000):
                return None
            raw = os.read(fd, 64)
        finally:
            os.close(fd)
        words = raw.split()
        if len(raw) != st.st_size or len(words) != 2 or not all(
                w.isdigit() and len(w) <= 3 and int(w) > 0 for w in words):
            return None
        return [int(w) for w in words]
    except (OSError, ValueError):
        return None


def read_hy41_frame(path):
    """Match the pinned non-pulse engine's five-field monotonic safety contract."""
    if not path:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st = os.fstat(fd)
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid()
                    or st.st_mode & 0o022 or not 0 < st.st_size < 96):
                return None
            raw = os.read(fd, 96)
            final = os.fstat(fd)
            if (len(raw) != st.st_size or final.st_size != st.st_size or
                    final.st_mtime_ns != st.st_mtime_ns or final.st_mode != st.st_mode or
                    final.st_uid != st.st_uid):
                return None
        finally:
            os.close(fd)
        words = raw.removesuffix(b"\n").split(b" ")
        if len(words) != 5 or any(not w.isdigit() or (w.startswith(b"0") and len(w)>1) for w in words):
            return None
        m,j,vr,p,t = map(int, words)
        if (0 < m < 75 and 0 < j < 95 and 0 < vr < 133 and p in (0,1)
                and t > 0 and 0 <= time.monotonic_ns() - t <= 750_000_000):
            return [m,j,vr,p,t]
    except (OSError, ValueError):
        pass
    return None


def invalidate_heat(path):
    if path:
        Path(path).unlink(missing_ok=True)


def stop_group(proc, graceful=3.0, terminate=2.0, kill_wait=2.0, immediate=False):
    """Signal only the group created with start_new_session=True, then reap the leader.

    The leader may exit before a child. Do not equate its poll() with group exit.
    SIGKILL is a last resort; a kernel-stuck process can still resist reaping.
    """
    pgid = proc.pid
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("refusing to signal a non-isolated process group")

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

    for sig, seconds in (() if immediate else ((signal.SIGINT, graceful), (signal.SIGTERM, terminate))):
        if not send(sig) or wait_group(seconds):
            proc.wait(timeout=1)
            return
    send(signal.SIGKILL)
    # A launcher can exit while its worker is still alive. killpg(0) also sees
    # dead, unreaped orphan zombies; only those may be ignored on Linux.
    deadline = time.monotonic() + kill_wait
    while True:
        proc.poll()
        if not send(0):
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            return
        saw_zombie, unknown, live = False, False, False
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                fields = Path("/proc", pid, "stat").read_bytes().rsplit(b") ", 1)[1].split()
                if int(fields[2]) != pgid:
                    continue
                if fields[0] in (b"Z", b"X"):
                    saw_zombie = True
                else:
                    live = True
            except (FileNotFoundError, ProcessLookupError):
                continue
            except (OSError, ValueError, IndexError):
                unknown = True
        if proc.returncode is not None and saw_zombie and not live and not unknown:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("thermal shutdown could not verify the owned group stopped after SIGKILL")
        time.sleep(0.02)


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
