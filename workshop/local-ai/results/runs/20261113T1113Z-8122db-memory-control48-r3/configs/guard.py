#!/usr/bin/env python3
"""MI50 Linux thermal/health guard — Linux port of ~/LocalAI/mi50/guard.py.

Reads the amdgpu hwmon/sysfs surface directly (no GPU API calls), so a GPU device
loss cannot crash the supervisor. Run BEFORE any MI50 load and keep it running.

Sensors (auto-detected: the AMD card whose PCI device id is 0x66a1 == MI50 / Vega 20):
  temp1 = edge (C), temp2 = junction (C), temp3 = mem/HBM (C)
  power1_input (W), freq1_input = sclk (Hz), freq2_input = mclk (Hz)
  gpu_busy_percent (%)
  gpu_metrics v1.0: graphics/SoC/memory VR temperatures; it8686 fan4: blower RPM

Trip conditions (all thresholds configurable):
  - edge or mem (HBM) temp >= 80 C
  - any VR temperature >= 80 C, or blower below 300 RPM for 6 s after 15 s startup grace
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
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(HERE, "..", "run")
LOG = os.path.join(RUN_DIR, "log.csv")
HEARTBEAT = os.path.join(RUN_DIR, "heartbeat")
TRIPPED = os.path.join(RUN_DIR, "TRIPPED")

MI50_DEVICE_ID = "0x66a1"
LLAMA_PROCS = ("llama-server", "llama-bench", "llama-cli", "llama-run", "llama-server-mtp", "strata", "strata-host", "strata-split-2", "strata-dsv41", "mi50-memcheck")
INFERENCE_UNITS = ("strata-coder.service", "strata-dsv41.service", "strata-flash-next.service")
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


EXPECTED_BDFS = ("<pci-45>", "<pci-48>")   # both MI50s must be present at startup


def find_cards():
    """Return [(bdf, hwmon_dir, device_dir)] for every MI50 (PCI 1002:66a1), sorted by BDF."""
    cards = []
    for dev in sorted(glob.glob("/sys/bus/pci/devices/*")):
        try:
            if rd(os.path.join(dev, "vendor")).lower() != "0x1002" or rd(os.path.join(dev, "device")).lower() != MI50_DEVICE_ID:
                continue
        except OSError:
            continue
        hwmons = glob.glob(os.path.join(dev, "hwmon", "hwmon*"))
        if hwmons:
            cards.append((os.path.basename(dev), sorted(hwmons)[-1], dev))
    return cards


def find_mi50():
    """Compat wrapper: (hwmon_dir, device_dir) of the first MI50, or (None, None)."""
    cards = find_cards()
    return (cards[0][1], cards[0][2]) if cards else (None, None)


def rd(path):
    with open(path) as f:
        return f.read().strip()


def read_vr_temperatures(devdir):
    """Vega20 x86_64 metrics v1.0; reject unknown layouts and invalid sensors."""
    data = (Path(devdir) / "gpu_metrics").read_bytes()
    if len(data) != 80 or struct.unpack_from("<HBB", data) != (80, 1, 0):
        raise ValueError("unsupported GPU metrics layout")
    temperatures = struct.unpack_from("<6H", data, 16)
    if not all(0 < value < 150 for value in temperatures):
        raise ValueError("invalid GPU temperature")
    return temperatures[3:]


def read_blower_rpm():
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        if (hw / "name").read_text().strip() == "it8686":
            return int((hw / "fan4_input").read_text())
    raise ValueError("MI50 external blower hwmon missing")


def read_sample(hwmon, devdir):
    """Return edge/junction/HBM, power, clocks, busy, three VR temps and RPM."""
    try:
        edge = int(rd(os.path.join(hwmon, "temp1_input"))) / 1000.0
        junction = int(rd(os.path.join(hwmon, "temp2_input"))) / 1000.0
        mem = int(rd(os.path.join(hwmon, "temp3_input"))) / 1000.0
        power = int(rd(os.path.join(hwmon, "power1_input"))) / 1e6
        sclk = int(rd(os.path.join(hwmon, "freq1_input"))) / 1e6
        mclk = int(rd(os.path.join(hwmon, "freq2_input"))) / 1e6
        busy = int(rd(os.path.join(devdir, "gpu_busy_percent")))
        vr = read_vr_temperatures(devdir)
        rpm = read_blower_rpm()
        if not all(0 < value < 150 for value in (edge, junction, mem)) or rpm < 0:
            raise ValueError("invalid temperature or fan reading")
        return edge, junction, mem, power, sclk, mclk, busy, *vr, rpm
    except (OSError, ValueError, struct.error):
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
        result = subprocess.run(command + ["--no-block", "stop", *INFERENCE_UNITS],
                                capture_output=True, text=True, timeout=5)
        if result.returncode:
            print(f"guard: service stop failed: {result.stderr.strip()}", flush=True)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"guard: service stop failed: {exc}", flush=True)


def trip(reason):
    # One latch, first cause preserved: never overwrite an existing TRIPPED. Stop + kill still run every trip.
    if os.path.exists(TRIPPED):
        print(f"guard: latch already set, first cause preserved; this trip: {reason}", flush=True)
    else:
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
    ap.add_argument("--vr", type=float, default=80.0, help="conservative VR temperature trip C")
    a = ap.parse_args()

    os.makedirs(RUN_DIR, exist_ok=True)
    cards = find_cards()
    missing = [b for b in EXPECTED_BDFS if b not in {c[0] for c in cards}]
    if not cards or missing:
        print(f"FATAL: MI50 not found / expected BDF missing: {missing or 'none found'}", flush=True)
        sys.exit(1)
    for bdf, hwmon, _ in cards:
        print(f"guard: MI50 {bdf} hwmon={hwmon} kill={a.kill}C warn={a.warn}C junction={a.jct}C", flush=True)

    def log_path(index, bdf):
        # first card keeps the historical run/log.csv (12 columns); the others get run/log-<bdf>.csv
        return LOG if index == 0 else os.path.join(os.path.dirname(LOG), f"log-{bdf.replace(':', '_')}.csv")

    fail = {c[0]: 0 for c in cards}
    pin_since = {c[0]: None for c in cards}
    fan_grace_until = time.monotonic() + 15
    fan_low_since = None
    while True:
        now = time.time()
        healthy = True           # heartbeat only when every card and the airflow pass
        rpm = None
        for index, (bdf, hwmon, devdir) in enumerate(cards):
            s = read_sample(hwmon, devdir)
            if s is None:
                healthy = False
                fail[bdf] += 1
                if fail[bdf] >= 3:
                    trip(f"[{bdf}] telemetry loss ({fail[bdf]} consecutive failed reads)")
                    fail[bdf] = 0
                continue
            fail[bdf] = 0
            edge, junction, mem, power, sclk, mclk, busy, vrgfx, vrsoc, vrmem, card_rpm = s
            rpm = card_rpm if rpm is None else min(rpm, card_rpm)

            with open(log_path(index, bdf), "a") as f:
                f.write(f"{now:.0f},{edge:.1f},{junction:.1f},{mem:.1f},{power:.1f},"
                        f"{sclk:.0f},{mclk:.0f},{busy},{vrgfx},{vrsoc},{vrmem},{card_rpm}\n")

            if max(vrgfx, vrsoc, vrmem) >= a.vr:
                healthy = False
                trip(f"[{bdf}] VR temperature gfx={vrgfx} soc={vrsoc} mem={vrmem} limit={a.vr}C")
                continue

            # GPU spin waits on host work are busy at low clocks without being stalled.
            if busy >= a.busy and sclk <= a.sclk_pin and mclk <= a.mclk_pin:
                if pin_since[bdf] is None:
                    pin_since[bdf] = now
                elif now - pin_since[bdf] >= a.pin_secs:
                    if native_progress_protected():
                        print(f"[{bdf}] clock wait: sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}% - native progress watchdog active", flush=True)
                    else:
                        healthy = False
                        trip(f"[{bdf}] clock pin sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}% for {now-pin_since[bdf]:.0f}s")
                        continue
                    pin_since[bdf] = now
            else:
                pin_since[bdf] = None

            if edge >= a.kill or mem >= a.kill or junction >= a.jct:
                healthy = False
                trip(f"[{bdf}] temp edge={edge:.1f} mem={mem:.1f} junction={junction:.1f} "
                     f"(limits edge/mem {a.kill}C, junction {a.jct}C)")
                continue
            elif edge >= a.warn or mem >= a.warn or junction >= a.jct - 10:
                print(f"warn: [{bdf}] edge={edge:.1f} mem={mem:.1f} junc={junction:.1f} "
                      f"{power:.0f}W sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}%", flush=True)

        # The one blower serves both cards: shared tach timing, worst (lowest) tach among valid samples.
        if rpm is not None:
            fan_now = time.monotonic()
            if fan_now >= fan_grace_until and rpm < 300:
                if fan_low_since is None:
                    fan_low_since = fan_now
                    print(f"warn: low external blower tach: {rpm} RPM; confirming for 6s", flush=True)
                elif fan_now - fan_low_since >= 6:   # 2026-11-12: it8686 tach glitches (53-72 RPM for 1-4 samples, then >1500) tripped the 3 s rule; temps still kill at 80 C
                    healthy = False
                    trip(f"external blower stalled: {rpm} RPM for {fan_now-fan_low_since:.1f}s")
            else:
                fan_low_since = None

        # Do not advertise healthy airflow while a suspicious tach sample is pending.
        if healthy and fan_low_since is None:
            write_atomic(HEARTBEAT, f"{now:.0f}\n")
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
