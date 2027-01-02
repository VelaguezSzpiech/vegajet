#!/usr/bin/env python3
"""Drain-safe looped soak runner for 3x MI50 (2026-11-26).
usage: char3_loop.py --bdf <pci-0c> --secs 14 -- <cmd...>
- Re-launches <cmd> (a short 2-4 s run) until --secs of wall time have elapsed.
- TMem >= 65 C or power > 150 W on 2 consecutive samples: stop launching new runs; the running one drains on its own (never killed).
- UMC UE/DE > 0 or a new amdgpu/KFD kernel fault: SIGKILL (card already in trouble).
- Sensor read error: stop launching; let the running invocation finish.
Records peaks for all three cards and 6-block RAS deltas."""
import argparse, os, re, signal, struct, subprocess, sys, time

BDFS = ["<pci-0c>", "<pci-45>", "<pci-48>"]
FAULT = re.compile(r"(amdgpu|kfd|\[drm\]).*(PERMISSION|ATHUB|uncorrect|BACO|reset|hang|evict|hws|timeout|preempt|VM_L2|retry|page fault|error|fail)", re.I)
CE_ONLY = re.compile(r"\b\d+ correctable hardware errors detected", re.I)   # CE: record via RAS delta, never kill

def dev(b): return f"/sys/bus/pci/devices/{b}"
def hw(b):
    d = dev(b) + "/hwmon"; return d + "/" + os.listdir(d)[0]

def ras(b):
    out = {}
    for f in sorted(os.listdir(dev(b) + "/ras")):
        if f.endswith("_err_count"):
            out[f[:-10]] = {k: int(v) for k, v in re.findall(r"(\w+): (\d+)", open(dev(b) + "/ras/" + f).read())}
    return out

def kfaults():
    txt = subprocess.run(["sudo", "-n", "dmesg"], capture_output=True, text=True).stdout
    return sum(1 for l in txt.splitlines() if FAULT.search(l) and "apparmor" not in l and not CE_ONLY.search(l))

def sample(b):
    h = hw(b)
    pf = h + "/power1_average" if os.path.exists(h + "/power1_average") else h + "/power1_input"
    p = int(open(pf).read()) / 1e6
    t = int(open(h + "/temp3_input").read()) / 1000
    v = struct.unpack_from("<6H", open(dev(b) + "/gpu_metrics", "rb").read(), 16)[5]
    return p, t, v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", required=True)
    ap.add_argument("--secs", type=float, default=14)
    ap.add_argument("--tmem-stop", type=float, default=65.0, help="stop launching runs at this TMem (C)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    r0 = {b: ras(b) for b in BDFS}; f0 = kfaults()
    peak = {b: [0.0, 0.0, 0] for b in BDFS}
    over = {b: 0 for b in BDFS}
    stop_launch = kill_reason = None
    runs, rcs, t_start = 0, [], time.monotonic()
    while stop_launch is None and kill_reason is None and time.monotonic() - t_start < a.secs:
        proc = subprocess.Popen(cmd, start_new_session=True)
        runs += 1
        last_f = 0.0
        while proc.poll() is None:
            try:
                for b in BDFS:
                    p, t, v = sample(b)
                    pk = peak[b]; pk[0] = max(pk[0], p); pk[1] = max(pk[1], t); pk[2] = max(pk[2], v)
                    if t >= a.tmem_stop: stop_launch = stop_launch or f"{b} TMem {t} >= {a.tmem_stop:g}"
                    over[b] = over[b] + 1 if p > 150.5 else 0   # user rule 2026-11-26: 2 consecutive samples > 150 W
                    if over[b] >= 2: stop_launch = stop_launch or f"{b} power > 150 W on 2 consecutive samples (last {p:.0f} W)"
                    u = ras(b)["umc"]
                    if u.get("ce", 0) - r0[b]["umc"].get("ce", 0) > 100:   # agent judgment (not user gate): CE storm -> stop launching, never kill
                        stop_launch = stop_launch or f"{b} UMC CE storm (+{u['ce'] - r0[b]['umc'].get('ce', 0)})"
                    if u.get("ue", 0) or u.get("de", 0): kill_reason = f"{b} UMC {u}"
                if time.monotonic() - last_f > 1.0:
                    last_f = time.monotonic()
                    if kfaults() > f0: kill_reason = "new amdgpu/KFD kernel message matching fault pattern"
            except Exception as exc:  # sensor problem: no new launches, let this run drain
                stop_launch = stop_launch or f"sensor error: {exc!r}"
            if kill_reason:
                os.killpg(proc.pid, signal.SIGKILL)
                break
            time.sleep(0.2)
        proc.wait(); rcs.append(proc.returncode)
        print(f"[LOOP] run {runs} rc={proc.returncode} t={time.monotonic()-t_start:.1f}s {a.bdf} UMC CE so far +{ras(a.bdf)['umc'].get('ce',0) - r0[a.bdf]['umc'].get('ce',0)}", flush=True)
        if proc.returncode != 0 and not kill_reason:
            stop_launch = stop_launch or f"run {runs} exited rc={proc.returncode}"
    print(f"[LOOP] target={a.bdf} runs={runs} rcs={rcs} wall={time.monotonic()-t_start:.1f}s"
          f" stop={stop_launch or '-'} kill={kill_reason or '-'}")
    for b in BDFS:
        r1 = ras(b)
        delta = " ".join(f"{blk}:" + "/".join(f"{k}{r1[blk][k]-r0[b][blk].get(k,0):+d}" for k in r1[blk]) for blk in r1)
        print(f"[LOOP] {b} peak_W={peak[b][0]:.0f} peak_TMem={peak[b][1]:.0f}C peak_VR_MEM={peak[b][2]}C | RAS delta {delta}")
    print(f"[LOOP] kernel fault-pattern lines new: {kfaults() - f0}")
    sys.exit(3 if kill_reason else (1 if any(rcs) else 0))

if __name__ == "__main__":
    main()
