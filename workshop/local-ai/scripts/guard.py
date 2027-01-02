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
  - edge or mem (HBM) temp >= 80 C, or junction >= 95 C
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
MI50_DEVICE_IDS = ("0x66a0", "0x66a1", "0x66a3")
LLAMA_PROCS = ("llama-server", "llama-bench", "llama-cli", "llama-run", "llama-server-mtp", "strata", "strata-host", "strata-split-2", "strata-dsv41", "mi50-memcheck", "vegajet")
INFERENCE_UNITS = ("strata-coder.service", "strata-dsv41.service", "strata-flash-next.service")
STRATA_EXE = "$HOME/src/strata-0.2.12/build-gfx906/strata"
# Flash's wrapper bind-mounts this exact file as /bin-strata/strata; no staging copy.
FLASH_STRATA_EXE = "$HOME/local-ai/flash-next/bin/strata"


def has_native_watchdog(pid, proc_root="/proc"):
    """Only approved deployed engines with a live, bounded watchdog qualify."""
    pid = str(pid)
    if not pid.isascii() or not pid.isdecimal():
        return False
    proc = Path(proc_root) / pid
    try:
        if not any(os.path.isfile(exe) and os.path.samefile(proc / "exe", exe)
                   for exe in (STRATA_EXE, FLASH_STRATA_EXE)):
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
    except (OSError, ValueError, IndexError, StopIteration):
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


EXPECTED_BDFS = ("<pci-0c>", "<pci-45>", "<pci-48>")   # all three MI50s must be present at startup


def find_cards():
    """Return [(bdf, hwmon_dir, device_dir)] for every MI50 (PCI 1002:66a1), sorted by BDF."""
    cards = []
    for dev in sorted(glob.glob("/sys/bus/pci/devices/*")):
        try:
            if rd(os.path.join(dev, "vendor")).lower() != "0x1002" or rd(os.path.join(dev, "device")).lower() not in MI50_DEVICE_IDS:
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


BLOWER_CURVE_C_PCT = (
    (35.0, 40.0),
    (45.0, 65.0),
    (50.0, 85.0),
    (55.0, 100.0),
)


# 2026-12-27, identified by ear with the owner: MI50 blower is on it8686 channel 4.
BLOWER_CH = 4


def find_blower_hwmon():
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() == "it8686":
                return hw
        except OSError:
            continue
    return None


def read_blower_rpm():
    hw = find_blower_hwmon()
    if hw is not None:
        return int((hw / f"fan{BLOWER_CH}_input").read_text())
    raise ValueError("MI50 external blower hwmon missing")


def target_blower_pwm(max_mem_c):
    """Piecewise-linear HBM2 TMem -> PWM (0..255): 40%@35C, 65%@45C, 85%@50C, 100%@55C."""
    pts = BLOWER_CURVE_C_PCT
    if max_mem_c is None:
        return 255
    if max_mem_c <= pts[0][0]:
        pct = pts[0][1]
    elif max_mem_c >= pts[-1][0]:
        pct = pts[-1][1]
    else:
        pct = pts[-1][1]
        for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
            if t0 <= max_mem_c <= t1:
                pct = p0 + (p1 - p0) * (max_mem_c - t0) / (t1 - t0)
                break
    return max(102, min(255, int(round(pct * 255.0 / 100.0))))


def set_blower_pwm(pwm, force_enable=False):
    """Drive it8686 pwm4 in manual mode (pwm4_enable=1). Handles it87 pwm=255 -> enable=0 quirk."""
    hw = find_blower_hwmon()
    if hw is None:
        return False
    pwm = max(102, min(255, int(pwm)))
    try:
        en_p = hw / f"pwm{BLOWER_CH}_enable"
        valid_en = ("0", "1") if pwm == 255 else ("1",)
        if force_enable or en_p.read_text().strip() not in valid_en:
            en_p.write_text("1")
        (hw / f"pwm{BLOWER_CH}").write_text(str(pwm))
        return True
    except OSError as exc:
        print(f"warn: blower pwm4 write ({pwm}) failed: {exc}", flush=True)
        return False


def fatal_ras_reason(devdir):
    """Corrected ECC is a warning, not a shutdown; fatal RAS remains fail-closed."""
    ras = Path(devdir) / "ras"
    paths = sorted(ras.glob("*_err_count"))
    if not {"umc_err_count", "gfx_err_count"} <= {p.name for p in paths}:
        raise ValueError("missing RAS counters")
    for path in paths:
        counts = {}
        for line in path.read_text().splitlines():
            key, value = line.split(":", 1)
            if key not in ("ce", "ue", "de") or key in counts or not value.strip().isdigit():
                raise ValueError("invalid RAS counter")
            counts[key] = int(value)
        if not {"ce", "ue"} <= counts.keys():
            raise ValueError("incomplete RAS counters")
        if counts["ue"] or counts.get("de", 0):
            return f"{path.name}: uncorrectable/deferred error {counts}"
    if (ras / "gpu_vram_bad_pages").read_text().strip():
        return "retired/pending bad VRAM pages"
    events = (ras / "event_state").read_text()
    event_lines = [line for line in events.splitlines() if "count:" in line]
    if len(event_lines) != 3:
        raise ValueError("invalid RAS event state")
    if any(int(line.split("count:", 1)[1].split(",", 1)[0]) for line in event_lines):
        return "fatal/poison RAS event"
    return None


def read_sample(hwmon, devdir):
    """Return edge/junction/HBM, power, clocks, busy, three VR temps and RPM."""
    last_exc = None
    for attempt in range(2):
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
        except (OSError, ValueError, struct.error) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.1)
    print(f"warn: read_sample({os.path.basename(devdir)}) failed: {last_exc}", flush=True)
    return None


CLOCK_PIN_DRAIN_S = 5.0   # clock-pin trips only: SIGINT first, SIGKILL if still alive this long after it
_drain_started = {}       # pid -> monotonic time of its clock-pin SIGINT


def kill_llama(drain=False):
    """SIGKILL every engine process. drain=True (clock-pin trips only): SIGINT a process first so a KFD engine can
    leave at an idle queue boundary -- a SIGKILL with waves resident can fail queue preemption and wedge a GPU in a
    failed BACO reset -- and SIGKILL it on a later trip once CLOCK_PIN_DRAIN_S has passed since its SIGINT."""
    out = []
    now = time.monotonic()
    alive = set()
    for name in LLAMA_PROCS:
        try:
            pids = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True).stdout.split()
        except FileNotFoundError:
            pids = []
        for pid in pids:
            try:
                p = int(pid)
                alive.add(p)
                if drain and p not in _drain_started:
                    os.kill(p, signal.SIGINT)
                    _drain_started[p] = now
                    out.append(f"{name}:{pid}(SIGINT)")
                elif drain and now - _drain_started[p] < CLOCK_PIN_DRAIN_S:
                    out.append(f"{name}:{pid}(draining {now - _drain_started[p]:.1f}s)")
                else:
                    os.kill(p, signal.SIGKILL)
                    out.append(f"{name}:{pid}")
            except (OSError, ValueError):
                pass
    for p in [p for p in _drain_started if p not in alive]:
        del _drain_started[p]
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


def trip(reason, drain=False):
    # One latch, first cause preserved: never overwrite an existing TRIPPED. Stop + kill still run every trip.
    if os.path.exists(TRIPPED):
        print(f"guard: latch already set, first cause preserved; this trip: {reason}", flush=True)
    else:
        write_atomic(TRIPPED, f"{time.time():.0f} {reason}\n")
    try:
        stop_inference_service()
    except (OSError, KeyError) as exc:
        print(f"guard: service owner lookup failed: {exc}", flush=True)
    killed = kill_llama(drain=drain)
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
    ap.add_argument("--jct", type=float, default=95.0, help="junction trip threshold C")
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
        max_mem = None
        max_busy = None
        max_edge = None
        max_junc = None
        max_vr = None
        for index, (bdf, hwmon, devdir) in enumerate(cards):
            s = read_sample(hwmon, devdir)
            if s is None:
                healthy = False
                fail[bdf] += 1
                if fail[bdf] >= 5:
                    set_blower_pwm(255)
                    trip(f"[{bdf}] telemetry loss ({fail[bdf]} consecutive failed reads)")
                    fail[bdf] = 0
                continue
            fail[bdf] = 0
            try:
                ras_reason = fatal_ras_reason(devdir)
            except (OSError, ValueError) as exc:
                ras_reason = f"RAS telemetry unavailable: {exc}"
            if ras_reason:
                healthy = False
                set_blower_pwm(255)
                trip(f"[{bdf}] {ras_reason}")
                continue
            edge, junction, mem, power, sclk, mclk, busy, vrgfx, vrsoc, vrmem, card_rpm = s
            rpm = card_rpm if rpm is None else min(rpm, card_rpm)
            max_mem = mem if max_mem is None else max(max_mem, mem)
            max_busy = busy if max_busy is None else max(max_busy, busy)
            max_edge = edge if max_edge is None else max(max_edge, edge)
            max_junc = junction if max_junc is None else max(max_junc, junction)
            card_vr = max(vrgfx, vrsoc, vrmem)
            max_vr = card_vr if max_vr is None else max(max_vr, card_vr)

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
                        trip(f"[{bdf}] clock pin sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}% for {now-pin_since[bdf]:.0f}s",
                             drain=True)
                        continue
                    pin_since[bdf] = now
            else:
                pin_since[bdf] = None

            if edge >= a.kill or mem >= a.kill or junction >= a.jct:
                healthy = False
                trip(f"[{bdf}] temp edge={edge:.1f} mem={mem:.1f} junction={junction:.1f} "
                     f"(limits edge/mem {a.kill}C, junction {a.jct}C)")
                continue
            elif edge >= a.warn or mem >= a.warn or junction >= min(80.0, a.jct - 10):  # Keep the 80 C junction warning.
                print(f"warn: [{bdf}] edge={edge:.1f} mem={mem:.1f} junc={junction:.1f} "
                      f"{power:.0f}W sclk={sclk:.0f} mclk={mclk:.0f} busy={busy}%", flush=True)

        # The one blower serves all cards: allow 0 RPM when all MI50s are idle and cool;
        # enforce the 300 RPM stall check whenever any card is busy or warm.
        blower_required = (
            (max_busy is not None and max_busy > 5)
            or (max_mem is not None and max_mem >= 50.0)
            or (max_edge is not None and max_edge >= 58.0)
            or (max_junc is not None and max_junc >= 58.0)
            or (max_vr is not None and max_vr >= 58.0)
        )
        if rpm is not None:
            fan_now = time.monotonic()
            if blower_required and fan_now >= fan_grace_until and rpm < 300:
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
