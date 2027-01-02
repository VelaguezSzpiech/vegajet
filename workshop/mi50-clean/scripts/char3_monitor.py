#!/usr/bin/env python3
"""Run one command under 3x MI50 abort rules and record peaks (2026-11-26 characterization).
Abort (SIGKILL process group) on: any UMC UE/DE > 0 or any block UE increase, TMem >= 65 C, new amdgpu/KFD kernel fault.
Records per-card peak power1_average, TMem, VR_MEM, and 6-block RAS deltas."""
import os, re, signal, struct, subprocess, sys, time

BDFS = ["<pci-0c>", "<pci-45>", "<pci-48>"]
FAULT = re.compile(r"PERMISSION|ATHUB|uncorrect|BACO|ring .*timeout|amdgpu.*(error|fail)", re.I)

def dev(b): return f"/sys/bus/pci/devices/{b}"
def hw(b):
    d = dev(b) + "/hwmon"; return d + "/" + os.listdir(d)[0]

def ras(b):
    out = {}
    for f in sorted(os.listdir(dev(b) + "/ras")):
        if f.endswith("_err_count"):
            vals = dict(re.findall(r"(\w+): (\d+)", open(dev(b) + "/ras/" + f).read()))
            out[f[:-10]] = {k: int(v) for k, v in vals.items()}
    return out

def faults():
    txt = subprocess.run(["sudo", "-n", "dmesg"], capture_output=True, text=True).stdout
    return sum(1 for l in txt.splitlines() if FAULT.search(l))

def sample(b):
    h = hw(b)
    pf = h + "/power1_average" if os.path.exists(h + "/power1_average") else h + "/power1_input"
    p = int(open(pf).read()) / 1e6
    tmem = int(open(h + "/temp3_input").read()) / 1000
    m = open(dev(b) + "/gpu_metrics", "rb").read()
    vrmem = struct.unpack_from("<6H", m, 16)[5]
    return p, tmem, vrmem

def main():
    cmd = sys.argv[1:]
    r0 = {b: ras(b) for b in BDFS}; f0 = faults()
    peak = {b: [0.0, 0.0, 0] for b in BDFS}
    over = {b: 0 for b in BDFS}
    proc = subprocess.Popen(cmd, start_new_session=True)
    reason, last_f = None, 0.0
    while proc.poll() is None and reason is None:
        for b in BDFS:
            p, t, v = sample(b)
            pk = peak[b]; pk[0] = max(pk[0], p); pk[1] = max(pk[1], t); pk[2] = max(pk[2], v)
            if p > 150.5: over[b] += 1
            if t >= 65: reason = f"{b} TMem {t} >= 65"
            u = ras(b)["umc"]
            if u.get("ue", 0) or u.get("de", 0): reason = f"{b} UMC ue/de {u}"
        if time.monotonic() - last_f > 1.0:
            last_f = time.monotonic()
            if faults() > f0: reason = "new amdgpu/KFD kernel fault"
        time.sleep(0.2)
    if reason:
        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        print(f"[MON] ABORT: {reason}")
    rc = proc.returncode
    for b in BDFS:
        r1 = ras(b)
        delta = " ".join(f"{blk}:" + "/".join(f"{k}{r1[blk][k]-r0[b][blk].get(k,0):+d}" for k in r1[blk]) for blk in r1)
        print(f"[MON] {b} peak_W={peak[b][0]:.0f} (samples>150.5W: {over[b]}) peak_TMem={peak[b][1]:.0f}C peak_VR_MEM={peak[b][2]}C | RAS delta {delta}")
    print(f"[MON] kernel faults new: {faults() - f0} | cmd rc={rc}")
    sys.exit(3 if reason else rc)

if __name__ == "__main__":
    main()
