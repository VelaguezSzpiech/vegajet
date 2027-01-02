#!/usr/bin/env python3
"""MI50 Linux thermal/health guard — Linux port of ~/LocalAI/mi50/guard.py.

Reads the amdgpu hwmon/sysfs surface directly (no GPU API calls), so a GPU device
loss cannot crash the supervisor. Run BEFORE any MI50 load and keep it running.

Sensors (auto-detected: the AMD card whose PCI device id is 0x66a1 == MI50 / Vega 20):
  temp1 = edge (C), temp2 = junction (C), temp3 = mem/HBM (C)
  power1_input (W), freq1_input = sclk (Hz), freq2_input = mclk (Hz)
  gpu_busy_percent (%)

Trip conditions (all thresholds configurable):
  - edge or mem (HBM) temp >= 80 C
  - telemetry loss: 3 consecutive failed sensor reads, or the hwmon dir disappears
  - clock pin: gpu_busy >= 90% while sclk <= 1000 MHz and mclk <= 400 MHz for 5 s
    (the 925/350 MHz pin that preceded both Windows device losses)

Kills only inference processes (llama-server / llama-bench / llama-cli / llama-run / strata).
Writes: heartbeat (epoch s, only while healthy), TRIPPED (fsynced, reason text),
log.csv (one CSV sample per second). Delete TRIPPED after reading + addressing the cause.
"""
import argparse
import glob
import os
import signal
import pwd
from pathlib import Path
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(HERE, "..", "run")
LOG = os.path.join(RUN_DIR, "log.csv")
HEARTBEAT = os.path.join(RUN_DIR, "heartbeat")
TRIPPED = os.path.join(RUN_DIR, "TRIPPED")

MI50_DEVICE_ID = "0x66a1"
LLAMA_PROCS = ("llama-server", "llama-bench", "llama-cli", "llama-run", "llama-server-mtp", "strata", "strata-host")
STRATA_EXE = "$HOME/src/strata-0.2.12/build-gfx906/strata"


def has_native_watchdog(pid, proc_root="/proc"):
    """Only this deployed engine with a live, bounded progress watchdog qualifies."""
    proc = Path(proc_root) / str(pid)
    try:
        if not os.path.samefile(proc / "exe", STRATA_EXE):
            return False
        env = dict(item.split(b"=", 1) for item in (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
        limit = int(env.get(b"STRATA_WATCHDOG_S", b"0"))
        io_limit = int(env.get(b"STRATA_WATCHDOG_IO_S", b"0"))
        if not (0 < limit <= 60 and b"STRATA_WATCHDOG_IO_S" in env and 0 <= io_limit <= 120):
            return False
        for task in (proc / "task").iterdir():
            if (task / "comm").read_text().strip() != "strata-watchdog":
                continue
            state = next(line.split()[1] for line in (task / "status").read_text().splitlines() if line.startswith("State:"))
            return state in ("R", "S")
    except (OSError, ValueError, StopIteration):
        pass
    return False


def native_progress_protected():
    """Never waive the clock heuristic for unknown or concurrently unprotected engines."""
    try:
        result = subprocess.run(["pgrep", "-x", "|".join(LLAMA_PROCS)],
                                capture_output=True, text=True, timeout=2)
        pids = result.stdout.split()
        return result.returncode == 0 and bool(pids) and all(has_native_watchdog(pid) for pid in pids)
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_mi50():
    """Return (hwmon_dir, device_dir) for the MI50, or (None, None)."""
    for card in sorted(glob.glob("/sys/class/drm/card*")):
        dev = os.path.join(card, "device", "device")
        try:
            with open(dev) as f:
                if f.read().strip().lower() == MI50_DEVICE_ID:
                    hwmons = glob.glob(os.path.join(card, "device", "hwmon", "hwmon*"))
                    if hwmons:
                        return sorted(hwmons)[-1], os.path.join(card, "device")
        except OSError:
            continue
    return None, None


def rd(path):
    with open(path) as f:
        return f.read().strip()


def read_sample(hwmon, devdir):
    """Return (edge_c, mem_c, power_w, sclk_mhz, mclk_mhz, busy_pct) or None on any failure."""
    try:
        edge = int(rd(os.path.join(hwmon, "temp1_input"))) / 1000.0
        junction = int(rd(os.path.join(hwmon, "temp2_input"))) / 1000.0
        mem = int(rd(os.path.join(hwmon, "temp3_input"))) / 1000.0
        power = int(rd(os.path.join(hwmon, "power1_input"))) / 1e6
        sclk = int(rd(os.path.join(hwmon, "freq1_input"))) / 1e6
        mclk = int(rd(os.path.join(hwmon, "freq2_input"))) / 1e6
        busy = int(rd(os.path.join(devdir, "gpu_busy_percent")))
        return edge, junction, mem, power, sclk, mclk, busy
    except (OSError, ValueError):
        return None


def kill_llama():
    out = []
    for name in LLAMA_PROCS:
        try:
            pids = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True).stdout.split()
        except FileNotFoundError:
            pids = []
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGKILL)
                out.append(f"{name}:{pid}")
            except (OSError, ValueError):
                pass
    return ",".join(out) or "none"


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def stop_inference_service():
    """Stop the supervisor too: killing its child alone permits a restart."""
    owner = pwd.getpwuid(os.stat(HERE).st_uid).pw_name
    command = ["systemctl", "--user"]
    if os.geteuid() == 0:
        command.append(f"--machine={owner}@.host")
    try:
        result = subprocess.run(command + ["--no-block", "stop", "strata-coder.service"],
                                capture_output=True, text=True, timeout=5)
        if result.returncode:
            print(f"guard: service stop failed: {result.stderr.strip()}", flush=True)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"guard: service stop failed: {exc}", flush=True)


def trip(reason):
    write_atomic(TRIPPED, f"{time.time():.0f} {reason}\n")
    try:
        stop_inference_service()
    except (OSError, KeyError) as exc:
        print(f"guard: service owner lookup failed: {exc}", flush=True)
    killed = kill_llama()
    print(f"!!! {time.strftime('%H:%M:%S')} TRIPPED: {reason} -> killed [{killed}]", flush=True)


def main():
    ap = argparse.ArgumentParser(description="MI50 Linux thermal/health guard")
    ap.add_argument("--kill", type=float, default=80.0, help="temp trip threshold C (edge/HBM)")
    ap.add_argument("--warn", type=float, default=75.0, help="warning threshold C")
    ap.add_argument("--busy", type=int, default=90, help="gpu_busy %% for clock-pin detection")
    ap.add_argument("--sclk-pin", type=float, default=1000.0, help="sclk MHz at/below which counts as pinned")
    ap.add_argument("--mclk-pin", type=float, default=400.0, help="mclk MHz at/below which counts as pinned")
    ap.add_argument("--pin-secs", type=float, default=5.0, help="clock pin duration to trip (s)")
    ap.add_argument("--interval", type=float, default=2.0, help="sample interval (s)")
    ap.add_argument("--jct", type=float, default=90.0, help="junction trip threshold C")
    a = ap.parse_args()

    os.makedirs(RUN_DIR, exist_ok=True)
    hwmon, devdir = find_mi50()
    if not hwmon:
        print("FATAL: MI50 (0x66a1) hwmon not found", flush=True)
        sys.exit(1)
    print(f"guard: MI50 hwmon={hwmon} kill={a.kill}C warn={a.warn}C junction={a.jct}C", flush=True)

    fail = 0
    pin_since = None
    while True:
        s = read_sample(hwmon, devdir)
        now = time.time()
        if s is None:
            fail += 1
            if fail >= 3:
                trip(f"telemetry loss ({fail} consecutive failed reads)")
                fail = 0
            time.sleep(a.interval)
            continue
        fail = 0
        edge, junction, mem, power, sclk, mclk, busy = s

        with open(LOG, "a") as f:
            f.write(f"{now:.0f},{edge:.1f},{junction:.1f},{mem:.1f},{power:.1f},"
                    f"{sclk:.0f},{mclk:.0f},{busy}\n")

        # GPU spin waits on host work are busy at low clocks without being stalled.
        if busy >= a.busy and sclk <= a.sclk_pin and mclk <= a.mclk_pin:
            if pin_since is None:
                pin_since = now
            elif now - pin_since >= a.pin_secs:
                if native_progress_protected():
                    print(f"clock wait: sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}% - native progress watchdog active", flush=True)
                else:
                    trip(f"clock pin sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}% for {now-pin_since:.0f}s")
                pin_since = now
        else:
            pin_since = None

        if edge >= a.kill or mem >= a.kill or junction >= a.jct:
            trip(f"temp edge={edge:.1f} mem={mem:.1f} junction={junction:.1f} "
                 f"(limits edge/mem {a.kill}C, junction {a.jct}C)")
        elif edge >= a.warn or mem >= a.warn or junction >= a.jct - 10:
            print(f"warn: edge={edge:.1f} mem={mem:.1f} junc={junction:.1f} "
                  f"{power:.0f}W sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}%", flush=True)

        write_atomic(HEARTBEAT, f"{now:.0f}\n")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
