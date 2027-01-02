#!/usr/bin/env python3
"""Mandatory recorder for every benchmark, config test and long run on this box.

Each run gets results/runs/<run-id>/ with:
  manifest.json    who/why/what: session, purpose, command, model/engine/config identity, status, results, verdict
  env-before.json  full component snapshot before the run (CPU, RAM, every GPU, PCIe chain, fans, disks, services)
  env-after.json   the same snapshot after the run
  telemetry.csv    1 s samples: GPU clocks/power/temps/busy/VRAM, fan RPM, CPU MHz/busy/Tdie, RAM, disk MB/s, 3070
  output.log       combined stdout/stderr of the command (wrapper mode)
  configs/         copies of every --config file

Subcommands (see docs/BENCHMARK-STANDARD.md):
  run      --id ID --session S --purpose TEXT [identity flags] -- CMD ...   wrap a command end to end
  start    --id ID --session S --purpose TEXT [identity flags]              begin a run you drive yourself
  finish   --id ID [--exit N] [--status S]                                  end a started run
  result   --id ID key=value ... [--verdict T] [--correctness T] [--note T] record results
  parse    --id ID                                                          pull t/s figures from output.log
  snapshot                                                                  print a component snapshot
  index                                                                     regenerate results/RUNS.md
  audit                                                                     validate every manifest; exit 1 if dirty
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
POLICY_BURST_W = next((int(l.split("=")[1]) for l in open("/etc/workstation/gpu-power.conf")
                       if l.startswith("MI50_POWER_CAP_W=")), 200)  # owner cap, gpu-power.conf (200 W since 2026-12-05)
POLICY_LONG_W = POLICY_BURST_W  # one cap for long runs and bursts since 2026-12-01 (was 100 W long / 150 W burst)
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
INDEX = ROOT / "results" / "RUNS.md"
STOP_FLAG = ROOT / "run" / "NO-GPU-STOP"
TRIPPED = ROOT / "run" / "TRIPPED"
HEARTBEAT = ROOT / "run" / "heartbeat"
LEASE = Path.home() / ".omp" / "run" / "leases" / "gpu.json"
SERVICES = ("mi50-guard", "mi50-fan-curve", "fan-quiet")
FINAL = {"done", "failed", "aborted", "tripped"}
REQUIRED = ("id", "session", "purpose", "kind", "status", "started_utc", "host")
ID_RE = re.compile(r"^\d{8}T\d{4}Z-[a-z0-9]+-[a-z0-9][a-z0-9._-]*$")


# ---------- small helpers ----------

def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rd(p, default=None):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return default


def num(p, scale=1.0):
    v = rd(p)
    try:
        return round(int(v) / scale, 2)
    except (TypeError, ValueError):
        return None


def sh(cmd: list[str], timeout=10) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def hwmons() -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for h in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        out.setdefault(rd(h / "name", "?"), []).append(h)
    return out


# ---------- component discovery ----------

def gpu_devices() -> list[Path]:
    devs = []
    for d in sorted(Path("/sys/bus/pci/devices").iterdir()):
        cls = rd(d / "class", "")
        if cls.startswith("0x03"):  # display controllers (VGA 0300, 3D 0302, display 0380)
            devs.append(d)
    return devs


def pcie_chain(dev: Path) -> list[dict]:
    """Link speed/width for the device and every upstream bridge: the narrowest hop is the real link."""
    chain = []
    for part in Path(os.path.realpath(dev)).parts:
        if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", part):
            p = Path("/sys/bus/pci/devices") / part
            chain.append({
                "bdf": part,
                "cur_speed": rd(p / "current_link_speed"), "cur_width": rd(p / "current_link_width"),
                "max_speed": rd(p / "max_link_speed"), "max_width": rd(p / "max_link_width"),
            })
    return chain


def dpm_table(path: Path):
    t = rd(path)
    if t is None:
        return None
    active = [l for l in t.splitlines() if l.rstrip().endswith("*")]
    return {"active": active[0].strip() if active else None, "levels": t.splitlines()}


def amd_gpu(dev: Path) -> dict:
    hw = next(iter(sorted(dev.glob("hwmon/hwmon*"))), None)
    g = {
        "bdf": dev.name, "vendor_device": f"{rd(dev/'vendor')}:{rd(dev/'device')}", "driver": "amdgpu",
        "vbios": rd(dev / "vbios_version"), "pcie": pcie_chain(dev),
        "dpm_level": rd(dev / "power_dpm_force_performance_level"),
        "sclk": dpm_table(dev / "pp_dpm_sclk"), "mclk": dpm_table(dev / "pp_dpm_mclk"),
        "fclk": dpm_table(dev / "pp_dpm_fclk"), "socclk": dpm_table(dev / "pp_dpm_socclk"),
        "pcie_dpm": dpm_table(dev / "pp_dpm_pcie"),
        "power_profile": next((l.strip() for l in (rd(dev / "pp_power_profile_mode", "") or "").splitlines()
                               if "*" in l), None),
        "vram_total_mib": num(dev / "mem_info_vram_total", 1 << 20),
        "vram_used_mib": num(dev / "mem_info_vram_used", 1 << 20),
        "gtt_used_mib": num(dev / "mem_info_gtt_used", 1 << 20),
        "busy_pct": num(dev / "gpu_busy_percent"),
    }
    if hw:
        temps = {}
        for f in sorted(hw.glob("temp*_input")):
            temps[rd(str(f).replace("_input", "_label"), f.name)] = num(f, 1000)
        g.update({
            "hwmon": hw.name, "temps_c": temps,
            "power_w": num(hw / "power1_average", 1e6) or num(hw / "power1_input", 1e6),
            "power_cap_w": num(hw / "power1_cap", 1e6), "power_cap_max_w": num(hw / "power1_cap_max", 1e6),
            "sclk_mhz": num(hw / "freq1_input", 1e6), "mclk_mhz": num(hw / "freq2_input", 1e6),
        })
    # gpu_metrics (amdgpu, 80-byte v1_x): temperatures are u16 at 16,18,20,22,24,26; the activity
    # counters are u16 at 28 (gfx), 30 (umc/HBM), 32 (mm, 0xFFFF = not reported). This struct exposes
    # no socket power on this card, so sock_power_w stays None rather than a bogus 0.
    try:
        blob = (dev / "gpu_metrics").read_bytes()
        if len(blob) >= 36:
            u16 = lambda off: int.from_bytes(blob[off:off + 2], "little")
            g["gfx_act_pct"] = u16(28)
            g["umc_pct"] = u16(30)
            g["mm_pct"] = None if u16(32) == 0xFFFF else u16(32)
            g["sock_power_w"] = None
    except OSError:
        pass
    return g


NV_FIELDS = ("name,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,"
             "power.limit,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,"
             "pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,fan.speed")


def nvidia_gpus() -> list[dict]:
    out = sh(["nvidia-smi", f"--query-gpu={NV_FIELDS}", "--format=csv,noheader,nounits"])
    if not out:
        return []
    keys = NV_FIELDS.split(",")
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in out.splitlines()]


def fans() -> dict:
    out = {}
    for name, hs in hwmons().items():
        if name.startswith("it8"):
            for h in hs:
                for f in sorted(h.glob("fan*_input")):
                    pwm = h / f.name.replace("fan", "pwm").replace("_input", "")
                    out[f"{name}.{f.name[:-6]}"] = {"rpm": num(f), "pwm": num(pwm),
                                                     "pwm_enable": rd(str(pwm) + "_enable")}
    return out


def cpu() -> dict:
    info = rd("/proc/cpuinfo", "")
    model = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), None)
    freqs = [num(p, 1000) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")]
    freqs = [f for f in freqs if f]
    temps = {}
    for i, h in enumerate(hwmons().get("k10temp", [])):
        for f in sorted(h.glob("temp*_input")):
            temps[f"k10temp{i}.{rd(str(f).replace('_input', '_label'), f.name)}"] = num(f, 1000)
    return {
        "model": model, "threads": os.cpu_count(),
        "governors": sorted({rd(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")}),
        "driver": rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver"),
        "boost": rd("/sys/devices/system/cpu/cpufreq/boost"),
        "mhz_min_med_max": [min(freqs), round(statistics.median(freqs)), max(freqs)] if freqs else None,
        "temps_c": temps, "loadavg": rd("/proc/loadavg"),
        "smt": rd("/sys/devices/system/cpu/smt/control"),
    }


def meminfo() -> dict:
    m = {}
    for l in (rd("/proc/meminfo", "") or "").splitlines():
        k, v = l.split(":", 1)
        m[k] = int(v.split()[0])
    dimms = []
    dmi = sh(["sudo", "-n", "dmidecode", "-t", "17"])
    if dmi:
        for blk in dmi.split("\n\n"):
            d = dict(re.findall(r"^\s+(Size|Speed|Configured Memory Speed|Locator|Part Number|Type):\s*(.+)$", blk, re.M))
            if d.get("Size") and "No Module" not in d["Size"]:
                dimms.append(d)
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return {
        "total_gib": round(m.get("MemTotal", 0) / 2**20, 2), "available_gib": round(m.get("MemAvailable", 0) / 2**20, 2),
        "swap_used_gib": round((m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 2**20, 2),
        "hugepages_total": m.get("HugePages_Total"), "thp": rd("/sys/kernel/mm/transparent_hugepage/enabled"),
        "memlock_soft": soft, "memlock_hard": hard,
        "dimms": dimms or "dmidecode unavailable without sudo; DIMM speed reported 'Unknown' by firmware on 2026-11-09",
    }


def storage(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        p = Path(p).expanduser()
        e = {"path": str(p), "exists": p.exists()}
        if p.exists():
            st = p.stat()
            e.update({"bytes": st.st_size if p.is_file() else None,
                      "mtime": dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
                      "verified_marker": Path(str(p) + ".ok").exists()})
            src = sh(["findmnt", "-no", "SOURCE,TARGET,FSTYPE", "-T", str(p)])
            e["mount"] = src
            dev = (src or "").split()[0] if src else ""
            blk = re.sub(r"p?\d+$", "", Path(dev).name) if dev.startswith("/dev/") else None
            if blk and Path(f"/sys/block/{blk}").exists():
                b = Path(f"/sys/block/{blk}")
                e.update({"block": blk, "model": rd(b / "device/model"), "rotational": rd(b / "queue/rotational"),
                          "scheduler": rd(b / "queue/scheduler"), "read_ahead_kb": rd(b / "queue/read_ahead_kb")})
            du = shutil.disk_usage(p if p.is_dir() else p.parent)
            e["fs_free_gib"] = round(du.free / 2**30, 1)
        out.append(e)
    return out


def engines(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        p = Path(p).expanduser()
        e = {"path": str(p), "exists": p.exists()}
        if p.is_file():
            e.update({"sha256": sha256(p), "bytes": p.stat().st_size})
        top = p if p.is_dir() else p.parent
        commit = sh(["git", "-C", str(top), "rev-parse", "HEAD"])
        if commit:
            e["git_commit"] = commit
            e["git_dirty"] = bool(sh(["git", "-C", str(top), "status", "--porcelain", "--untracked-files=no"]))
        out.append(e)
    return out


def images(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        iid = sh(["docker", "image", "inspect", "--format", "{{.Id}}", n]) or \
              sh(["sudo", "-n", "docker", "image", "inspect", "--format", "{{.Id}}", n])
        out.append({"image": n, "id": iid})
    return out


def services() -> dict:
    s = {n: sh(["systemctl", "is-active", n]) or "inactive" for n in SERVICES}
    hb = HEARTBEAT.stat().st_mtime if HEARTBEAT.exists() else None
    s["guard_heartbeat_age_s"] = round(time.time() - hb, 1) if hb else None
    s["tripped"] = {"mtime": dt.datetime.fromtimestamp(TRIPPED.stat().st_mtime, dt.timezone.utc).isoformat(),
                    "text": rd(TRIPPED)} if TRIPPED.exists() else None
    s["no_gpu_stop"] = STOP_FLAG.exists()
    s["gpu_lease"] = rd(LEASE)
    return s


def snapshot(models=(), bins=(), imgs=()) -> dict:
    gpus = [amd_gpu(d) for d in gpu_devices() if rd(d / "vendor") == "0x1002"]
    return {
        "time_utc": now(), "host": socket.gethostname(), "kernel": os.uname().release,
        "os": next((l.split("=", 1)[1].strip('"') for l in (rd("/etc/os-release", "") or "").splitlines()
                    if l.startswith("PRETTY_NAME")), None),
        "uptime_s": float((rd("/proc/uptime", "0") or "0").split()[0]),
        "rocm": rd("/opt/rocm/.info/version"), "amdgpu_module": rd("/sys/module/amdgpu/version"),
        "cpu": cpu(), "memory": meminfo(), "amd_gpus": gpus,
        "nvidia_gpus": nvidia_gpus(), "nvidia_pcie": [pcie_chain(d) for d in gpu_devices() if rd(d / "vendor") == "0x10de"],
        "fans": fans(), "services": services(), "storage": storage(list(models)), "engines": engines(list(bins)),
        "images": images(list(imgs)),
        "top_cpu": sh(["ps", "-eo", "pid,pcpu,rss,comm", "--sort=-pcpu", "--no-headers"]).splitlines()[:6]
        if sh(["ps", "-eo", "pid,pcpu,rss,comm", "--sort=-pcpu", "--no-headers"]) else None,
    }


# ---------- telemetry ----------

class Sampler:
    """Samples every component once per interval into telemetry.csv until stop() or the stop file appears."""

    def __init__(self, path: Path, interval: float):
        self.path, self.interval = path, interval
        self.amd = [d for d in gpu_devices() if rd(d / "vendor") == "0x1002"]
        self.fans = [f for n, hs in hwmons().items() if n.startswith("it8") for h in hs
                     for f in sorted(h.glob("fan*_input"))]  # include stopped fans: the MI50 fan idles at 0 RPM
        self.fan_names = [f"{rd(f.parent / 'name')}.{f.name[:-6]}" for f in self.fans]
        self.k10 = next((f for h in hwmons().get("k10temp", []) for f in h.glob("temp*_input")
                         if rd(str(f).replace("_input", "_label")) == "Tdie"), None)
        self.disks = sorted(p.name for p in Path("/sys/block").iterdir()
                            if re.fullmatch(r"nvme\d+n\d+|sd[a-z]+", p.name))
        self.nv = bool(nvidia_gpus())
        self._ev = threading.Event()

    def cols(self):
        c = ["t_utc", "t_s"]
        for i, _ in enumerate(self.amd):
            c += [f"amd{i}_{k}" for k in ("sclk_mhz", "mclk_mhz", "power_w", "cap_w", "edge_c", "junction_c",
                                         "mem_c", "busy_pct", "vram_used_mib", "gfx_act_pct", "umc_pct",
                                         "mm_pct", "sock_power_w")]
        c += [f"fan_{n}_rpm" for n in self.fan_names]
        c += ["cpu_mhz_avg", "cpu_mhz_max", "cpu_busy_pct", "cpu_tdie_c", "ram_used_gib", "swap_used_gib"]
        c += [f"{d}_{k}" for d in self.disks for k in ("read_mbs", "write_mbs")]
        if self.nv:
            c += ["nv_sm_mhz", "nv_mem_mhz", "nv_power_w", "nv_temp_c", "nv_util_pct", "nv_mem_used_mib", "nv_pstate"]
        return c

    @staticmethod
    def _cpustat():
        v = list(map(int, (rd("/proc/stat") or "").splitlines()[0].split()[1:]))
        return sum(v), v[3] + v[4]

    @staticmethod
    def _diskstat():
        out = {}
        for l in (rd("/proc/diskstats") or "").splitlines():
            f = l.split()
            out[f[2]] = (int(f[5]), int(f[9]))
        return out

    def row(self, t0, prev):
        r = [now(), round(time.time() - t0, 1)]
        for d in self.amd:
            hw = next(iter(sorted(d.glob("hwmon/hwmon*"))), None)
            temps = {rd(str(f).replace("_input", "_label")): num(f, 1000) for f in sorted(hw.glob("temp*_input"))} if hw else {}
            r += [num(hw / "freq1_input", 1e6), num(hw / "freq2_input", 1e6),
                  num(hw / "power1_average", 1e6) or num(hw / "power1_input", 1e6), num(hw / "power1_cap", 1e6),
                  temps.get("edge"), temps.get("junction"), temps.get("mem"), num(d / "gpu_busy_percent"),
                  num(d / "mem_info_vram_used", 1 << 20)]
            # gpu_metrics u16 fields: temperatures are u16 at 16,18,20,22,24,26; the activity
            # counters are u16 at 28 (gfx), 30 (umc/HBM), 32 (mm); socket power is not exposed.
            try:
                b = (d / "gpu_metrics").read_bytes()
                r += [int.from_bytes(b[28:30], "little"), int.from_bytes(b[30:32], "little"),
                      None if int.from_bytes(b[32:34], "little") == 0xFFFF else int.from_bytes(b[32:34], "little"),
                      None]
            except OSError:
                r += [None, None, None, None]
        r += [num(f) for f in self.fans]
        freqs = [num(p, 1000) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")]
        freqs = [f for f in freqs if f]
        tot, idle = self._cpustat()
        busy = round(100 * (1 - (idle - prev["idle"]) / max(1, tot - prev["tot"])), 1)
        prev["tot"], prev["idle"] = tot, idle
        m = {l.split(":")[0]: int(l.split()[1]) for l in (rd("/proc/meminfo") or "").splitlines()}
        r += [round(statistics.mean(freqs)) if freqs else None, max(freqs) if freqs else None, busy,
              num(self.k10, 1000) if self.k10 else None,
              round((m["MemTotal"] - m["MemAvailable"]) / 2**20, 2), round((m["SwapTotal"] - m["SwapFree"]) / 2**20, 2)]
        ds, dtm = self._diskstat(), time.time()
        span = max(1e-3, dtm - prev["dt"])
        for d in self.disks:
            a, b = ds.get(d, (0, 0)), prev["disk"].get(d, (0, 0))
            r += [round((a[0] - b[0]) * 512 / span / 1e6, 1), round((a[1] - b[1]) * 512 / span / 1e6, 1)]
        prev["disk"], prev["dt"] = ds, dtm
        if self.nv:
            n = sh(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,"
                    "memory.used,pstate", "--format=csv,noheader,nounits"], timeout=3)
            r += [v.strip() for v in n.splitlines()[0].split(",")] if n else [None] * 7
        return r

    def loop(self, stop_file: Path | None = None):
        t0 = time.time()
        tot, idle = self._cpustat()
        prev = {"tot": tot, "idle": idle, "disk": self._diskstat(), "dt": time.time()}
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.cols())
            while not self._ev.is_set() and not (stop_file and stop_file.exists()):
                self._ev.wait(self.interval)
                try:
                    w.writerow(self.row(t0, prev))
                    f.flush()
                except Exception as e:  # never kill a run because one sample failed
                    w.writerow([now(), f"sample error: {e}"])

    def stop(self):
        self._ev.set()


def summarize(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    out = {"samples": len(rows)}
    if not rows:
        return out
    for k in rows[0]:
        if k in ("t_utc", "nv_pstate"):
            continue
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                pass
        if vals:
            out[k] = {"min": min(vals), "median": round(statistics.median(vals), 2), "max": max(vals)}
    return out


# ---------- manifest ----------

def mpath(rid: str) -> Path:
    return RUNS / rid / "manifest.json"


def load(rid: str) -> dict:
    p = mpath(rid)
    if not p.exists():
        sys.exit(f"no run {rid} (expected {p})")
    return json.loads(p.read_text())


def save(m: dict):
    p = mpath(m["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=2, sort_keys=False) + "\n")
    tmp.replace(p)


def new_run(a, kind: str) -> tuple[dict, Path]:
    if not ID_RE.match(a.id):
        sys.exit(f"bad run id {a.id!r}: use <UTCyyyymmddThhmmZ>-<session>-<slug>, e.g. "
                 f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%MZ}-{a.session}-ornith-64k-mtp1")
    d = RUNS / a.id
    if d.exists():
        sys.exit(f"run dir exists: {d} (run ids are never reused)")
    gpu = not a.no_gpu
    if gpu and STOP_FLAG.exists() and not a.dry:
        sys.exit(f"REFUSED: {STOP_FLAG} present (user stop). Clear only on an explicit user go.")
    for c in a.config or []:  # check before creating anything: a bad path must not burn the id
        if not Path(c).is_file():
            sys.exit(f"config not found: {c}")
    d.mkdir(parents=True)
    (d / "configs").mkdir()
    for c in a.config or []:
        shutil.copy2(c, d / "configs" / Path(c).name)
    m = {
        "id": a.id, "session": a.session, "purpose": a.purpose, "kind": a.kind, "uses_gpu": gpu,
        "hypothesis": a.hypothesis, "baseline_run": a.baseline, "model": a.model or [], "engine": a.engine or [],
        "image": a.image or [], "configs": [Path(c).name for c in a.config or []], "context_tokens": a.context,
        "flags_note": a.flags, "mode": kind, "status": "running", "started_utc": now(), "finished_utc": None,
        "duration_s": None, "exit_code": None, "host": socket.gethostname(), "command": None,
        "results": {}, "correctness": None, "verdict": None, "notes": [],
    }
    save(m)
    (d / "env-before.json").write_text(json.dumps(snapshot(m["model"], m["engine"], m["image"]), indent=1))
    snap = json.loads((d / "env-before.json").read_text())
    pre = snap["services"]
    if gpu and (pre["mi50-guard"] != "active" or (pre["guard_heartbeat_age_s"] or 1e9) > 120):
        m["notes"].append("WARNING: guard inactive or heartbeat stale at start")
    if gpu and pre["tripped"]:
        m["notes"].append(f"WARNING: guard TRIPPED latch present at start: {pre['tripped']['text']}")
    caps = [g.get("power_cap_w") for g in snap["amd_gpus"]]
    m["power_cap_w_at_start"] = caps
    if gpu and (not caps or any(c is None for c in caps)) and not a.cap_approved:
        shutil.rmtree(d)
        sys.exit("REFUSED: could not read the MI50 power cap (fail closed). Fix sysfs access or pass --cap-approved.")
    cap = max((c for c in caps if c is not None), default=0)
    if gpu and cap > POLICY_BURST_W and not a.cap_approved:
        shutil.rmtree(d)
        sys.exit(f"REFUSED: MI50 power cap {cap} W exceeds the {POLICY_BURST_W} W burst policy. Set the cap to "
                 f"{POLICY_LONG_W} W (long) or <= {POLICY_BURST_W} W (bursts of 3 min or less), or pass "
                 f"--cap-approved '<user approval, date>'.")
    if gpu and cap > POLICY_LONG_W and a.kind == "soak" and not a.cap_approved:
        shutil.rmtree(d)
        sys.exit(f"REFUSED: a soak is a long run and the long-run policy is {POLICY_LONG_W} W (cap is {cap} W).")
    if gpu and cap > POLICY_LONG_W:
        m["notes"].append(f"POLICY: cap {cap} W is above {POLICY_LONG_W} W: burst of 3 min or less only, "
                          f"or approved: {a.cap_approved}")
    save(m)
    return m, d


def close_run(m: dict, d: Path, code: int | None, status: str | None = None):
    m["finished_utc"] = now()
    t0 = dt.datetime.strptime(m["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    m["duration_s"] = round((dt.datetime.now(dt.timezone.utc) - t0).total_seconds(), 1)
    m["exit_code"] = code
    tripped = TRIPPED.exists() and TRIPPED.stat().st_mtime >= t0.timestamp()
    m["status"] = status or ("tripped" if tripped else "done" if code == 0 else "failed")
    if tripped:
        m["notes"].append(f"guard TRIPPED during run: {rd(TRIPPED)}")
    after = snapshot(m["model"], m["engine"], m["image"])
    (d / "env-after.json").write_text(json.dumps(after, indent=1))
    caps_after = [g.get("power_cap_w") for g in after["amd_gpus"]]
    if caps_after != m.get("power_cap_w_at_start"):
        m["notes"].append(f"POLICY: power cap changed during the run: {m.get('power_cap_w_at_start')} -> {caps_after}")
    m["telemetry_summary"] = summarize(d / "telemetry.csv")
    save(m)
    index()


# ---------- subcommands ----------

def cmd_run(a):
    if not a.cmd:
        sys.exit("give the command after --")
    cmdv = a.cmd[1:] if a.cmd[0] == "--" else a.cmd
    m, d = new_run(a, "wrapped")
    m["command"] = cmdv
    save(m)
    s = Sampler(d / "telemetry.csv", a.interval)
    th = threading.Thread(target=s.loop, daemon=True)
    th.start()
    code, status, p = None, None, None

    def _term(signum, frame):  # SIGTERM/SIGHUP: stop the child, then close the run normally
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    try:
        with open(d / "output.log", "w", buffering=1, encoding="utf-8") as log:
            p = subprocess.Popen(cmdv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                 encoding="utf-8", errors="replace", start_new_session=True)
            m["pid"] = p.pid
            save(m)
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
            code = p.wait()
    except KeyboardInterrupt:
        status = "aborted"
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try:
                code = p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                code = p.wait()
    except Exception as e:  # e.g. the command does not exist: record the failure instead of stranding the run
        status = "failed"
        m["notes"].append(f"wrapper error: {type(e).__name__}: {e}")
    finally:
        s.stop()
        th.join(5)
        close_run(m, d, code, status)
    if not a.no_parse:
        parse(m["id"])
    print(f"[bench_record] {m['id']}: {load(m['id'])['status']} -> {d}")
    return 0 if code == 0 and status is None else (code or 1)


def cmd_start(a):
    m, d = new_run(a, "started")
    m["command"] = a.command_text
    stop_file = d / ".stop-sampler"
    p = subprocess.Popen([sys.executable, __file__, "_sample", str(d / "telemetry.csv"), str(a.interval), str(stop_file)],
                         stdout=subprocess.DEVNULL, stderr=open(d / "sampler.err", "w"), start_new_session=True)
    m["sampler_pid"] = p.pid
    save(m)
    print(f"[bench_record] started {a.id}; telemetry pid {p.pid}; end with: bench_record.py finish --id {a.id} --exit N")


def cmd_finish(a):
    m = load(a.id)
    d = RUNS / a.id
    if m.get("status") != "running" and not a.force:
        sys.exit(f"run {a.id} is already '{m.get('status')}'; refusing to finish it again (use --force to override)")
    (d / ".stop-sampler").touch()
    for _ in range(50):
        if not Path(f"/proc/{m.get('sampler_pid', 0)}").exists():
            break
        time.sleep(0.2)
    close_run(m, d, a.exit, a.status)
    print(f"[bench_record] {a.id}: {load(a.id)['status']}")


def cmd_result(a):
    m = load(a.id)
    for kv in a.kv:
        k, sep, v = kv.partition("=")
        if not sep or not k or k != k.strip() or " " in k or k in ("parsed",):
            sys.exit(f"bad result {kv!r}: use key=value with no spaces (e.g. decode_tps=41.2); 'parsed' is reserved")
        try:
            v = float(v)
        except ValueError:
            pass
        m["results"][k] = v
    if a.verdict:
        m["verdict"] = a.verdict
    if a.correctness:
        m["correctness"] = a.correctness
    if a.note:
        m["notes"].append(a.note)
    save(m)
    index()
    print(json.dumps({"results": m["results"], "correctness": m["correctness"], "verdict": m["verdict"]}, indent=1))


def parse(rid: str):
    """Pull throughput lines (llama-bench tables, llama-server/strata timing lines) into results.parsed."""
    log = RUNS / rid / "output.log"
    if not log.exists():
        return
    text = log.read_text(errors="replace")
    found = []
    for m in re.finditer(r"^\|.*\|\s*((?:pp\d+\+tg\d+|pp\d+|tg\d+)(?:\s*@\s*d\d+)?)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|",
                         text, re.M):
        found.append({"test": re.sub(r"\s+", "", m.group(1)), "tps": float(m.group(2)), "sd": float(m.group(3))})
    for m in re.finditer(r"(prompt eval time|eval time)\s*=.*?([\d.]+)\s*tokens per second", text):
        found.append({"test": m.group(1), "tps": float(m.group(2))})
    for m in re.finditer(r"\b(decode|prefill|tg|pp)[ _]?(?:t/s|tok/s|tps)\s*[=:]\s*([\d.]+)", text, re.I):
        found.append({"test": m.group(1).lower(), "tps": float(m.group(2))})
    if found:
        mm = load(rid)
        mm["results"]["parsed"] = found
        save(mm)


def cmd_parse(a):
    parse(a.id)
    print(json.dumps(load(a.id)["results"].get("parsed"), indent=1))


def index():
    rows = []
    for p in sorted(RUNS.glob("*/manifest.json")):
        try:
            m = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        res = {k: v for k, v in m.get("results", {}).items() if k != "parsed"}
        if not res and m.get("results", {}).get("parsed"):
            res = {f"{r['test']}#{i}": r["tps"] for i, r in enumerate(m["results"]["parsed"][:6])}
        tel = m.get("telemetry_summary", {})
        peak = []
        for k, lab in (("amd0_junction_c", "Tj"), ("amd0_power_w", "W"), ("amd0_sclk_mhz", "sclk")):
            if k in tel:
                peak.append(f"{lab} {tel[k]['max']:g}")
        model = ", ".join(Path(x).name for x in m.get("model", [])) or "-"
        rows.append(f"| [`{m.get('id', p.parent.name)}`](runs/{p.parent.name}/manifest.json) | {m.get('session', '?')} "
                    f"| {m.get('kind', '?')} | {m.get('status', '?')} "
                    f"| {model} | {m.get('context_tokens') or '-'} | "
                    f"{'; '.join(f'{k}={v}' for k, v in res.items()) or '-'} | {', '.join(peak) or '-'} "
                    f"| {(m.get('verdict') or '-').replace('|', '/')} |")
    INDEX.write_text(
        "# Run index (generated — do not edit by hand)\n\n"
        "Regenerate: `python3 scripts/bench_record.py index`. Standard: `docs/BENCHMARK-STANDARD.md`.\n"
        "Every row links to a run directory with the full manifest, component snapshots, telemetry and output.\n"
        "Runs before 2026-11-09 are not here; they live in `results/benchmarks.md` and `run/`.\n\n"
        "| Run | Session | Kind | Status | Model | Ctx | Results | Peaks | Verdict |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def cmd_audit(a):
    problems = []
    for p in sorted(RUNS.glob("*/manifest.json")):
        rid = p.parent.name
        try:
            m = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            problems.append((rid, f"bad json: {e}"))
            continue
        if a.session and m.get("session") != a.session:
            continue
        for k in REQUIRED:
            if not m.get(k):
                problems.append((rid, f"missing {k}"))
        if not ID_RE.match(rid):
            problems.append((rid, "id does not follow <UTC>-<session>-<slug>"))
        for f in ("env-before.json", "telemetry.csv"):
            if not (p.parent / f).exists():
                problems.append((rid, f"missing {f}"))
        st = m.get("status")
        if st not in FINAL | {"running"}:
            problems.append((rid, f"bad status {st}"))
        if st == "running":
            try:
                t0 = dt.datetime.strptime(m["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
                age = time.time() - t0.timestamp()
            except (KeyError, ValueError):
                age = time.time() - p.stat().st_mtime
            if age > a.stale_h * 3600:
                problems.append((rid, f"still 'running' {age/3600:.1f} h after start: finish or mark aborted"))
        if st in FINAL and not (p.parent / "env-after.json").exists():
            problems.append((rid, "missing env-after.json"))
        if st == "done" and m.get("kind") in ("benchmark", "config-test") and not m.get("results"):
            problems.append((rid, "done but no results"))
        if st in FINAL and not m.get("verdict"):
            problems.append((rid, "no verdict (bench_record.py result --verdict ...)"))
    for rid, msg in problems:
        print(f"RUN {rid}: {msg}")
    print("RUNS CLEAN" if not problems else f"RUNS DIRTY ({len(problems)})")
    return 0 if not problems else 1


def add_identity(p):
    p.add_argument("--id", required=True, help="<UTCyyyymmddThhmmZ>-<session>-<slug>")
    p.add_argument("--session", required=True, help="OMP session id that owns the run")
    p.add_argument("--purpose", required=True, help="one line: what question this run answers")
    p.add_argument("--kind", default="benchmark", choices=["benchmark", "config-test", "correctness", "soak", "build", "probe"])
    p.add_argument("--hypothesis")
    p.add_argument("--baseline", help="run id of the baseline this compares against")
    p.add_argument("--model", action="append", help="model file(s); size, mtime, disk and .ok marker are recorded")
    p.add_argument("--engine", action="append", help="engine binary or source dir; sha256 / git commit recorded")
    p.add_argument("--image", action="append", help="container image(s); image id recorded")
    p.add_argument("--config", action="append", help="config file(s) copied into the run dir")
    p.add_argument("--context", type=int, help="populated context tokens")
    p.add_argument("--flags", help="free text: the flags that matter, if not obvious from the command")
    p.add_argument("--interval", type=float, default=1.0, help="telemetry interval seconds")
    p.add_argument("--no-gpu", action="store_true", help="run does not touch any GPU (skips the stop-flag refusal)")
    p.add_argument("--cap-approved", help="user approval text for a power cap above the policy cap (gpu-power.conf, 200 W)")
    p.add_argument("--dry", action="store_true", help=argparse.SUPPRESS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="sub", required=True)
    r = sub.add_parser("run")
    add_identity(r)
    r.add_argument("--no-parse", action="store_true")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("start")
    add_identity(s)
    s.add_argument("--command-text", help="the command/server you are driving, verbatim")
    f = sub.add_parser("finish")
    f.add_argument("--id", required=True)
    f.add_argument("--exit", type=int, default=0)
    f.add_argument("--status", choices=sorted(FINAL))
    f.add_argument("--force", action="store_true", help="re-finish a run that is no longer 'running'")
    res = sub.add_parser("result")
    res.add_argument("--id", required=True)
    res.add_argument("kv", nargs="*", help="key=value, e.g. decode_tps=17.04 prefill_tps=227.2 ctx_populated=65536")
    res.add_argument("--verdict")
    res.add_argument("--correctness")
    res.add_argument("--note")
    pa = sub.add_parser("parse")
    pa.add_argument("--id", required=True)
    sn = sub.add_parser("snapshot")
    sn.add_argument("--model", action="append", default=[])
    sn.add_argument("--engine", action="append", default=[])
    sub.add_parser("index")
    au = sub.add_parser("audit")
    au.add_argument("--stale-h", type=float, default=12.0)
    au.add_argument("--session", help="audit only runs owned by this session (default: all)")
    smp = sub.add_parser("_sample")
    smp.add_argument("csv")
    smp.add_argument("interval", type=float)
    smp.add_argument("stop")
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.sub == "run":
        return cmd_run(a)
    if a.sub == "start":
        return cmd_start(a)
    if a.sub == "finish":
        return cmd_finish(a)
    if a.sub == "result":
        return cmd_result(a)
    if a.sub == "parse":
        return cmd_parse(a)
    if a.sub == "snapshot":
        print(json.dumps(snapshot(a.model, a.engine), indent=1))
        return 0
    if a.sub == "index":
        index()
        print(f"wrote {INDEX}")
        return 0
    if a.sub == "audit":
        return cmd_audit(a)
    if a.sub == "_sample":
        Sampler(Path(a.csv), a.interval).loop(Path(a.stop))
        return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
