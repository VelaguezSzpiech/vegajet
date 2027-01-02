#!/usr/bin/env python3
"""Hidden-sensor cutoff for the MI50 (session 1371ca, 2026-11-12; scoped by unique_id 2026-12-11).

The firmware's TemperatureVrMem1 is not exported by Linux; this reads it with a read-only
bpftrace kretprobe on vega20_get_metrics_table (the guard's own 1 s sensor reads make the
probe fire) and trips the guard's latch when the watched card stays at or above --trip.
Raw units, not degrees: see GOLDEN G-HW-14/16. Runtime firmware limit after the fix: 135.

Cards are identified by sysfs unique_id, never by BDF: the probe reports an opaque SMU handle,
so each handle is matched to a PCI device by comparing the metrics table's edge / hotspot / HBM
temperatures with each device's hwmon readings. Only the handle mapped to a --uid card can trip.
Until every handle has an unambiguous match the watcher is fail-safe: any handle may trip
(cards whose sensor reads ~28-31 cannot reach the trip value, so they never cause a false trip).
Writes run/vrmem1 (latest raw value of the watched card and epoch) once per sample.
"""
import argparse, glob, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard

PROG = r'''
kprobe:vega20_get_metrics_table { @p[tid]=arg1; @h[tid]=arg0; }
kretprobe:vega20_get_metrics_table /@p[tid]/ {
  $m=@p[tid]; $h=@h[tid]; delete(@p[tid]); delete(@h[tid]);
  if (nsecs - @last[$h] > 900000000) { @last[$h] = nsecs;
    printf("%llu %u %u %u %u\n", $h, *(uint16*)($m+50), *(uint16*)($m+38), *(uint16*)($m+40), *(uint16*)($m+42)); }
}
'''
MATCH_SAMPLES = 8      # samples per handle before a mapping is trusted
MATCH_MAX_ERR = 2.0    # mean absolute error (C, summed over edge/hot/hbm) of the best device
MATCH_MARGIN = 1.5     # second-best device must be at least this much worse


def parse(line):
    """'handle vrmem1 edge hot hbm' -> (handle, vrmem1, (edge, hot, hbm)) or None."""
    parts = line.split()
    if len(parts) != 5 or not all(p.isdigit() for p in parts):
        return None
    value = int(parts[1])
    if not 0 < value <= 250:
        return None
    return parts[0], value, tuple(int(p) for p in parts[2:])


def read_devices(root="/sys/bus/pci/devices"):
    """{bdf: (unique_id, (edge, hot, hbm) in C)} for every MI50 with readable hwmon temps."""
    out = {}
    for dev in sorted(glob.glob(os.path.join(root, "*"))):
        try:
            if open(os.path.join(dev, "vendor")).read().strip() != "0x1002" or \
               open(os.path.join(dev, "device")).read().strip() != "0x66a1":
                continue
            uid = open(os.path.join(dev, "unique_id")).read().strip().lower()
            hw = glob.glob(os.path.join(dev, "hwmon", "hwmon*"))[0]
            temps = tuple(int(open(os.path.join(hw, f"temp{i}_input")).read()) / 1000.0 for i in (1, 2, 3))
        except (OSError, IndexError, ValueError):
            continue
        out[os.path.basename(dev)] = (uid, temps)
    return out


class Mapper:
    """Accumulates per-handle temperature errors against every device and resolves handle -> unique_id."""
    def __init__(self):
        self.err, self.n = {}, {}

    def observe(self, handle, temps, devices):
        errs = self.err.setdefault(handle, {})
        for bdf, (uid, dev_temps) in devices.items():
            errs[uid] = errs.get(uid, 0.0) + sum(abs(a - b) for a, b in zip(temps, dev_temps))
        self.n[handle] = self.n.get(handle, 0) + 1

    def uid_of(self, handle):
        n = self.n.get(handle, 0)
        if n < MATCH_SAMPLES:
            return None
        ranked = sorted((e / n, uid) for uid, e in self.err[handle].items())
        if not ranked or ranked[0][0] > MATCH_MAX_ERR:
            return None
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < MATCH_MARGIN:
            return None
        return ranked[0][1]

    def resolved(self, handles):
        uids = [self.uid_of(h) for h in handles]
        return all(uids) and len(set(uids)) == len(uids)


def update_sample(handle, value, latest, high, now, threshold, count, watched):
    """watched(handle) -> bool. Keep devices independent; return (recent max of watched, this handle's trip)."""
    latest[handle] = (value, now)
    if not watched(handle):
        high[handle] = 0
        return None
    high[handle] = high.get(handle, 0) + 1 if value >= threshold else 0
    recent = [v for h, (v, stamp) in latest.items() if watched(h) and 0 <= now - stamp < 3]
    return max(recent), high[handle] >= count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trip", type=int, default=128, help="raw VrMem1 trip value")
    ap.add_argument("--count", type=int, default=3, help="consecutive samples needed")
    ap.add_argument("--uid", action="append", default=None,
                    help="sysfs unique_id of a card to watch (repeatable; default <machine-id>)")
    a = ap.parse_args()
    uids = {u.lower() for u in (a.uid or ["<machine-id>"])}
    out = os.path.join(guard.RUN_DIR, "vrmem1")
    p = subprocess.Popen(["bpftrace", "-B", "line", "-e", PROG], stdout=subprocess.PIPE, text=True, bufsize=1)
    print(f"vrmem1-watch: trip at raw >= {a.trip} for {a.count} samples on unique_id {sorted(uids)}", flush=True)
    high, latest, mapper, announced = {}, {}, Mapper(), {}
    start, warned = time.monotonic(), False

    def watched(handle):
        if not mapper.resolved(list(latest)):
            return True                      # fail-safe until every handle maps to a distinct card
        return mapper.uid_of(handle) in uids

    for line in p.stdout:
        rec = parse(line)
        if rec is None:
            continue
        handle, value, temps = rec
        mapper.observe(handle, temps, read_devices())
        uid = mapper.uid_of(handle)
        if uid and announced.get(handle) != uid:
            announced[handle] = uid
            print(f"vrmem1-watch: smu handle {handle} -> unique_id {uid}{' (watched)' if uid in uids else ''}",
                  flush=True)
        now = time.monotonic()
        sample = update_sample(handle, value, latest, high, now, a.trip, a.count, watched)
        if not warned and now - start > 60 and not mapper.resolved(list(latest)):
            warned = True
            print("vrmem1-watch: WARNING handles not resolved to unique_id after 60 s; tripping on any card",
                  flush=True)
        per_dev = " ".join(f"{announced.get(h, h)}={v}" for h, (v, t) in sorted(latest.items()) if now - t < 3)
        guard.write_atomic(out + ".devices", f"{time.time():.0f} {per_dev}\n")
        if sample is None:
            continue
        top, tripped = sample
        guard.write_atomic(out, f"{top} {time.time():.0f}\n")
        if tripped and not os.path.exists(guard.TRIPPED):
            guard.trip(f"hidden VrMem1 raw={top} limit={a.trip} uid={announced.get(handle, 'unmapped')} (vrmem1-watch)")
    sys.exit(p.wait() or 1)             # bpftrace ended: let systemd restart us


if __name__ == "__main__":
    main()
