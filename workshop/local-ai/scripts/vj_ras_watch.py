#!/usr/bin/env python3
"""RAS / fault watcher for a supervised VegaJet rig window (session hermes-vj-1201, 2026-12-01).

Polls every MI50's ras/*_err_count and gpu_vram_bad_pages, plus the kernel journal for amdgpu faults.
- Any UE or DE increase, any new bad page, or an amdgpu page fault / ring timeout / GPU reset:
  SIGINT the watched process group (graceful drain), then SIGTERM after 60 s, write STOP to the log, exit 3.
- CE increases are logged only (user decision for this window: "stop on any UE/DE, log CEs").
Never touches power, clocks, fans or the guard. Usage:
  vj_ras_watch.py --pgid <pgid> --log <file> [--interval 2]
"""
import argparse, glob, os, re, signal, subprocess, sys, time

FAULT = re.compile(r"amdgpu.*(page fault|VM_L2_PROTECTION_FAULT|ring \S+ timeout|GPU reset|soft recovery|"
                   r"uncorrectable|ATHUB)", re.I)


def cards():
    out = []
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        try:
            if open(f"{d}/vendor").read().strip() == "0x1002" and open(f"{d}/device").read().strip() == "0x66a1":
                out.append(d)
        except OSError:
            pass
    return out


def snapshot():
    s = {}
    for d in cards():
        bdf = os.path.basename(d)
        for f in glob.glob(f"{d}/ras/*_err_count"):
            blk = os.path.basename(f)[:-len("_err_count")]
            try:
                txt = open(f).read()
            except OSError:
                continue
            for k, v in re.findall(r"(ue|ce|de):\s*(\d+)", txt):
                s[(bdf, blk, k)] = int(v)
        try:
            s[(bdf, "vram", "bad_pages")] = sum(1 for l in open(f"{d}/ras/gpu_vram_bad_pages") if l.strip())
        except OSError:
            pass
    return s


SEEN_GROUPS = set()  # every process group ever seen in the step's tree (sticky)


def tree_pids(pgid):
    """Every live process in group pgid plus all of their descendants (children may start new groups).

    Groups are remembered: `timeout` starts its own process group, and when its child (e.g. `vegajet qualify`)
    dies first, a grandchild (the `vegajet soak` it forked) is reparented to init and is no longer anybody's
    descendant. It still sits in the remembered group, so it is still found (2026-12-01: an orphaned soak kept
    /dev/kfd after a fault and the next step, J2, was refused)."""
    ppid, grp = {}, {}
    for st in glob.glob("/proc/[0-9]*/stat"):
        try:
            f = open(st).read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        pid = int(st.split("/")[2])
        if f[0] != "Z":
            ppid[pid], grp[pid] = int(f[1]), int(f[2])
    SEEN_GROUPS.add(pgid)
    while True:
        out = {p for p, g in grp.items() if g in SEEN_GROUPS}
        grew = True
        while grew:
            new = {p for p, pp in ppid.items() if pp in out and p not in out}
            out |= new
            grew = bool(new)
        out.discard(os.getpid())
        groups = {grp[p] for p in out} - {grp.get(os.getpid())}
        if groups <= SEEN_GROUPS:
            return out
        SEEN_GROUPS.update(groups)


def group_alive(pgid):
    """True while any non-zombie process of the step's tree lives: group pgid, its descendants, or any group seen
    in that tree before (orphans reparented to init). tree_pids() skips zombies (killpg(.., 0) succeeds on them)."""
    return bool(tree_pids(pgid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgid", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--selftest", action="store_true", help="inject one fake UE after the first poll (tests the stop path)")
    a = ap.parse_args()
    log = open(a.log, "a", buffering=1)
    w = lambda m: log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {m}\n")
    base = snapshot()
    w(f"START pgid={a.pgid} cards={len(cards())} counters={len(base)} nonzero="
      f"{ {'/'.join(k): v for k, v in base.items() if v} }")
    jr = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso"], stdout=subprocess.PIPE,
                          text=True)
    os.set_blocking(jr.stdout.fileno(), False)
    prev = dict(base)

    def stop(reason):
        w(f"STOP {reason}")
        for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 10), (signal.SIGKILL, 0)):
            pids = tree_pids(a.pgid)
            if not pids:
                break
            for p in pids:
                try:
                    os.kill(p, sig)
                except ProcessLookupError:
                    pass
            for _ in range(wait):
                time.sleep(1)
                if not tree_pids(a.pgid):
                    break
        jr.terminate()
        sys.exit(3)

    while True:
        if not group_alive(a.pgid):
            cur = snapshot()
            d = {'/'.join(k): cur[k] - base.get(k, 0) for k in cur if cur[k] != base.get(k, 0)}
            w(f"END watched group exited; total deltas={d}")
            jr.terminate()
            return 0
        while True:
            line = jr.stdout.readline()
            if not line:
                break
            if FAULT.search(line) and "NVRM" not in line:
                stop(f"kernel: {line.strip()}")
        cur = snapshot()
        if a.selftest:
            cur[("selftest", "umc", "ue")] = 1
        for k, v in cur.items():
            dv = v - prev.get(k, 0)
            if dv > 0:
                if k[2] in ("ue", "de") or k[2] == "bad_pages":
                    stop(f"{'/'.join(k)} +{dv} (now {v})")
                w(f"CE {'/'.join(k)} +{dv} (now {v})")
        prev = cur
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
