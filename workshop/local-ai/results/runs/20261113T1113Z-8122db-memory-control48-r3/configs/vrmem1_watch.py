#!/usr/bin/env python3
"""Hidden-sensor cutoff for the MI50 (session 1371ca, 2026-11-12).

The firmware's TemperatureVrMem1 is not exported by Linux; this reads it with a read-only
bpftrace kretprobe on vega20_get_metrics_table (the guard's own 1 s sensor reads make the
probe fire) and trips the guard's latch when it stays at or above --trip.
Raw units, not degrees: see GOLDEN G-HW-14/16. Tested maximum on the quiet curve at 150 W
is 117 (G-MS-09); the runtime firmware limit is 135.
Writes run/vrmem1 (latest raw value and epoch) once per sample.
"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard

PROG = r'''
kprobe:vega20_get_metrics_table { @p[tid]=arg1; @h[tid]=arg0; }
kretprobe:vega20_get_metrics_table /@p[tid]/ {
  $m=@p[tid]; $h=@h[tid]; delete(@p[tid]); delete(@h[tid]);
  if (nsecs - @last[$h] > 900000000) { @last[$h] = nsecs; printf("%llu %u\n", $h, *(uint16*)($m+50)); }
}
'''

def update_sample(line, latest, high, now, threshold, count):
    """Keep devices independent; return recent maximum and this device's trip."""
    parts = line.split()
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    key, value = parts[0], int(parts[1])
    if not 40 <= value <= 250:
        return None  # retain the established plausibility range, no fake heartbeat
    latest[key] = (value, now)
    high[key] = high.get(key, 0) + 1 if value >= threshold else 0
    recent = [v for v, stamp in latest.values() if 0 <= now - stamp < 3]
    return max(recent), high[key] >= count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trip", type=int, default=128, help="raw VrMem1 trip value")
    ap.add_argument("--count", type=int, default=3, help="consecutive samples needed")
    a = ap.parse_args()
    out = os.path.join(guard.RUN_DIR, "vrmem1")
    p = subprocess.Popen(["bpftrace", "-B", "line", "-e", PROG], stdout=subprocess.PIPE, text=True, bufsize=1)
    print(f"vrmem1-watch: trip at raw >= {a.trip} for {a.count} samples", flush=True)
    high, latest = {}, {}
    for line in p.stdout:
        sample = update_sample(line, latest, high, time.monotonic(), a.trip, a.count)
        if sample is None:
            continue
        value, tripped = sample
        guard.write_atomic(out, f"{value} {time.time():.0f}\n")
        if tripped and not os.path.exists(guard.TRIPPED):
            guard.trip(f"hidden VrMem1 raw={value} limit={a.trip} (vrmem1-watch)")
    sys.exit(p.wait() or 1)             # bpftrace ended: let systemd restart us

if __name__ == "__main__":
    main()
