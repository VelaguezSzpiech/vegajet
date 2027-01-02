#!/usr/bin/env python3
"""heat_guard.py: Unified shared thermal guard across all VegaJet engines.

Watches all three MI50 cards (0000:0c, 0000:45, 0000:48) for:
  - HBM (`mem`) temperature (default pause >= 71 C, resume <= 64 C, hard stop >= 72 C)
  - Junction (`junction`) temperature (default pause >= 88 C, resume <= 78 C, hard stop >= 90 C)
  - Card 48 hidden `VrMem1` raw reading from `$HOME/local-ai/run/vrmem1`
    (default pause >= 122, resume <= 116, hard stop >= 126; hardware latch trips at 128)

Writes atomic `<max_mem> <max_junction> <vrmem1_raw> <pause_0_or_1>` to `VJ_HEAT_FILE`
(or `HY41_HEAT` for backward compatibility) so any VegaJet engine can pause cleanly before
tripping the hardware VrMem1 or thermal guard.

Usage:
  vj heat-guard --status [--json]       # one-shot CPU telemetry snapshot (no GPU lease needed)
  vj heat-guard --check-cool            # exit 0 if cool enough to start, 76 otherwise
  vj heat-guard -- CMD [ARGS...]        # run child command under unified thermal guard
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

DEFAULT_BDFS = ("0c", "45", "48")
DEFAULT_VRMEM1_FILE = __import__('os').path.expandvars("$HOME/local-ai/run/vrmem1")

# Hard safety ceilings matching /etc/workstation/GPUQ.md & llm-thermal.conf
MAX_MEM_STOP = 72
MAX_JUNCTION_STOP = 90
MAX_VRMEM1_STOP = 126


@dataclass(frozen=True)
class GuardLimits:
    mem_start: int = 56
    mem_pause: int = 71
    mem_resume: int = 64
    mem_stop: int = 72
    junction_pause: int = 88
    junction_resume: int = 78
    junction_stop: int = 90
    vrmem1_start: int = 120
    vrmem1_pause: int = 122
    vrmem1_resume: int = 116
    vrmem1_stop: int = 126
    vrmem1_max_age_sec: float = 15.0

    def validate(self) -> None:
        if not (0 < self.mem_stop <= MAX_MEM_STOP):
            raise ValueError(f"mem_stop={self.mem_stop} exceeds safety envelope (<= {MAX_MEM_STOP})")
        if not (0 < self.junction_stop <= MAX_JUNCTION_STOP):
            raise ValueError(
                f"junction_stop={self.junction_stop} exceeds safety envelope (<= {MAX_JUNCTION_STOP})"
            )
        if not (0 < self.vrmem1_stop <= MAX_VRMEM1_STOP):
            raise ValueError(
                f"vrmem1_stop={self.vrmem1_stop} exceeds safety envelope (<= {MAX_VRMEM1_STOP})"
            )


def discover_hwmon_sensors(
    pci_root: str = "/sys/bus/pci/devices", bdfs: tuple[str, ...] = DEFAULT_BDFS
) -> dict[str, list[str]]:
    dirs = []
    for b in bdfs:
        matches = glob.glob(os.path.join(pci_root, f"0000:{b}:00.0", "hwmon", "hwmon*"))
        if not matches:
            raise FileNotFoundError(f"Missing hwmon for MI50 0000:{b}:00.0 under {pci_root}")
        dirs.append(matches[0])
    out: dict[str, list[str]] = {}
    for label in ("mem", "junction"):
        found = []
        for d in dirs:
            for lf in sorted(glob.glob(os.path.join(d, "temp*_label"))):
                if open(lf, encoding="utf-8").read().strip() == label:
                    found.append(lf[:-5] + "input")
                    break
        if len(found) != len(dirs):
            raise FileNotFoundError(f"Missing {label!r} sensor on one or more MI50 cards")
        out[label] = found
    return out


def read_vrmem1(
    path: str = DEFAULT_VRMEM1_FILE, *, now: float | None = None, max_age_sec: float = 15.0
) -> dict:
    """Read `$HOME/local-ai/run/vrmem1` (`<raw> <epoch>`)."""
    now_ts = time.time() if now is None else now
    if not os.path.isfile(path):
        return {"raw": None, "age_sec": None, "fresh": False, "error": "missing"}
    try:
        with open(path, encoding="utf-8") as fh:
            parts = fh.read().strip().split()
        raw = int(parts[0])
        stamp = float(parts[1]) if len(parts) > 1 else os.path.getmtime(path)
        age = max(0.0, now_ts - stamp)
        return {"raw": raw, "age_sec": round(age, 2), "fresh": age <= max_age_sec, "error": None}
    except (OSError, ValueError, IndexError) as exc:
        return {"raw": None, "age_sec": None, "fresh": False, "error": str(exc)}


def read_telemetry(
    sensors: dict[str, list[str]] | None = None,
    *,
    vrmem1_path: str = DEFAULT_VRMEM1_FILE,
    max_age_sec: float = 15.0,
) -> dict:
    s = sensors if sensors is not None else discover_hwmon_sensors()
    mem = [int(open(f, encoding="utf-8").read().strip()) // 1000 for f in s["mem"]]
    junc = [int(open(f, encoding="utf-8").read().strip()) // 1000 for f in s["junction"]]
    vr = read_vrmem1(vrmem1_path, max_age_sec=max_age_sec)
    return {
        "mem_c": mem,
        "max_mem_c": max(mem),
        "junction_c": junc,
        "max_junction_c": max(junc),
        "vrmem1": vr,
    }


def evaluate_state(
    telemetry: dict, limits: GuardLimits, *, currently_paused: bool = False
) -> dict:
    """Pure state-machine transition for pause/resume/hard-stop."""
    max_mem = int(telemetry["max_mem_c"])
    max_junc = int(telemetry["max_junction_c"])
    vr = telemetry.get("vrmem1") or {}
    vr_raw = vr.get("raw") if vr.get("fresh") else None

    stop_reasons = []
    if max_mem >= limits.mem_stop:
        stop_reasons.append(f"mem={max_mem}C>={limits.mem_stop}C")
    if max_junc >= limits.junction_stop:
        stop_reasons.append(f"junction={max_junc}C>={limits.junction_stop}C")
    if vr_raw is not None and vr_raw >= limits.vrmem1_stop:
        stop_reasons.append(f"vrmem1={vr_raw}>={limits.vrmem1_stop}")

    pause_reasons = []
    if max_mem >= limits.mem_pause:
        pause_reasons.append(f"mem={max_mem}C>={limits.mem_pause}C")
    if max_junc >= limits.junction_pause:
        pause_reasons.append(f"junction={max_junc}C>={limits.junction_pause}C")
    if vr_raw is not None and vr_raw >= limits.vrmem1_pause:
        pause_reasons.append(f"vrmem1={vr_raw}>={limits.vrmem1_pause}")

    if stop_reasons:
        paused = True
    elif pause_reasons:
        paused = True
    elif currently_paused:
        cool_mem = max_mem <= limits.mem_resume
        cool_junc = max_junc <= limits.junction_resume
        cool_vr = vr_raw is None or vr_raw <= limits.vrmem1_resume
        paused = not (cool_mem and cool_junc and cool_vr)
    else:
        paused = False

    cool_to_start = max_mem <= limits.mem_start and (
        vr_raw is None or vr_raw <= limits.vrmem1_start
    )
    return {
        "hard_stop": bool(stop_reasons),
        "stop_reasons": stop_reasons,
        "paused": paused,
        "pause_reasons": pause_reasons,
        "cool_to_start": cool_to_start,
        "vrmem1_stale": not bool(vr.get("fresh")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified MI50 mem + junction + VrMem1 heat guard")
    ap.add_argument("--status", action="store_true", help="Print current telemetry snapshot and exit")
    ap.add_argument("--check-cool", action="store_true", help="Exit 0 if cool enough to start, 76 otherwise")
    ap.add_argument("--json", action="store_true", help="JSON output for --status")
    ap.add_argument("--vrmem1-file", default=os.getenv("VJ_VRMEM1_FILE", DEFAULT_VRMEM1_FILE))
    ap.add_argument("--heat-file", default=os.getenv("VJ_HEAT_FILE") or os.getenv("HY41_HEAT"))
    ap.add_argument("--wait-cool-sec", type=int, default=120)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- CMD [ARGS...]")
    a = ap.parse_args(argv)

    limits = GuardLimits(
        mem_stop=int(os.getenv("GUARD_MEM", 72)),
        junction_stop=int(os.getenv("GUARD_JUNCTION", 90)),
        vrmem1_stop=int(os.getenv("GUARD_VRMEM1", 126)),
        vrmem1_pause=int(os.getenv("GUARD_VRMEM1_PAUSE", 122)),
    )
    try:
        limits.validate()
    except ValueError as exc:
        print(f"REFUSE: {exc}", file=sys.stderr)
        return 2

    sensors = discover_hwmon_sensors()
    tel = read_telemetry(sensors, vrmem1_path=a.vrmem1_file, max_age_sec=limits.vrmem1_max_age_sec)
    st = evaluate_state(tel, limits)

    if a.status:
        payload = {"telemetry": tel, "state": st}
        if a.json:
            print(json.dumps(payload, indent=2))
        else:
            vr = tel["vrmem1"]
            vr_s = f"{vr['raw']} (age {vr['age_sec']}s)" if vr["raw"] is not None else f"UNAVAILABLE ({vr['error']})"
            print(
                f"MI50 heat: mem={tel['mem_c']}C junction={tel['junction_c']}C "
                f"card48_vrmem1={vr_s} | cool_to_start={st['cool_to_start']} paused={st['paused']}"
            )
        return 0

    if a.check_cool:
        return 0 if st["cool_to_start"] else 76

    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("Provide --status, --check-cool, or -- CMD [ARGS...]")

    t0 = time.time()
    while not st["cool_to_start"] and time.time() - t0 < a.wait_cool_sec:
        time.sleep(1.0)
        tel = read_telemetry(sensors, vrmem1_path=a.vrmem1_file, max_age_sec=limits.vrmem1_max_age_sec)
        st = evaluate_state(tel, limits)
    if not st["cool_to_start"]:
        print(f"not cool enough to start: {tel}", file=sys.stderr)
        return 76

    proc = subprocess.Popen(cmd, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
    asked: list[float] = []
    signal.signal(signal.SIGINT, lambda *_: asked.append(time.time()))
    paused = False
    peak_mem = [0, 0, 0]
    peak_junc = [0, 0, 0]
    peak_vr = 0

    while proc.poll() is None:
        try:
            tel = read_telemetry(sensors, vrmem1_path=a.vrmem1_file, max_age_sec=limits.vrmem1_max_age_sec)
        except OSError:
            time.sleep(0.1)
            continue
        st = evaluate_state(tel, limits, currently_paused=paused)
        paused = st["paused"]
        peak_mem = [max(x, y) for x, y in zip(peak_mem, tel["mem_c"])]
        peak_junc = [max(x, y) for x, y in zip(peak_junc, tel["junction_c"])]
        vr_raw = tel["vrmem1"]["raw"] or 0
        peak_vr = max(peak_vr, vr_raw)

        if a.heat_file:
            tmp = a.heat_file + ".new"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(f"{tel['max_mem_c']} {tel['max_junction_c']} {vr_raw} {int(paused)}\n")
            os.replace(tmp, a.heat_file)

        if asked and time.time() - asked[0] > 3.0:
            asked[0] = float("inf")
            proc.send_signal(signal.SIGINT)

        if st["hard_stop"]:
            print("STOPPED by heat_guard:", ", ".join(st["stop_reasons"]), file=sys.stderr)
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.terminate()
            print(
                f"peak mem={peak_mem}C junction={peak_junc}C card48_vrmem1={peak_vr}",
                file=sys.stderr,
            )
            return 75
        time.sleep(0.2)

    print(
        f"peak mem={peak_mem}C junction={peak_junc}C card48_vrmem1={peak_vr}",
        file=sys.stderr,
    )
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
