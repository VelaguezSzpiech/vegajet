"""MI50 thermal/health guard: kills MI50 LLM processes on overheat, clock collapse or lost telemetry.

Run it BEFORE any MI50 load and keep it running:
  E:\\LocalAI\\mi50\\venv\\Scripts\\python.exe -u E:\\LocalAI\\mi50\\guard.py [--kill 80] [--warn 75]

Two processes, because a GPU device loss can crash the native ADL/D3DKMT calls:
- the sensor child (`guard.py --probe`) does ALL GPU calls and prints one CSV sample per second;
- this supervisor makes no GPU calls. It trips when the child exits, stops sending samples, reports
  no temperature 3x, exceeds edge/HBM limits, or shows the firmware clock pin (GFX ~923 / HBM ~350 MHz
  under load) that preceded both device losses. After a trip it restarts the child and keeps going.
- Kills only processes whose path is under E:\\LocalAI\\mi50\\ AND whose name starts with "llama"
  (production Ornith runs from E:\\LocalAI\\Qwen3.6 and is never touched).
- Writes guard\\heartbeat (epoch seconds) only while healthy samples arrive; bench/server scripts refuse
  to start without a fresh heartbeat. Writes guard\\TRIPPED (fsynced) with the reason; delete to acknowledge.
- Logs every sample (D3DKMT temp/power% + raw ADL PMLog sensors) to guard\\log.csv.
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KILL_PS = ("Get-Process | Where-Object { $_.Path -like 'E:\\LocalAI\\mi50\\*' -and $_.Name -like 'llama*' } "
           "| ForEach-Object { \"killing $($_.Id) $($_.Name)\"; Stop-Process -Id $_.Id -Force }")


def probe(interval):
    """Sensor child: prints `epoch,temp,power,raw` per sample; exits nonzero if the MI50 is gone."""
    sys.path.insert(0, HERE)
    import mi50_telemetry as tel
    h, name = tel.mi50_handle()
    if h is None:
        print("ERR MI50 (0x66A1) not found in D3DKMT adapters", flush=True)
        sys.exit(2)
    try:
        import adl as adlmod
        adl = adlmod.ADL()
        adl_idx, _ = adl.mi50_index()
    except Exception as e:  # PMLog is extra data; the D3DKMT temperature alone still guards
        print(f"INFO ADL PMLog unavailable ({e})", flush=True)
        adl = None
    print(f"INFO probing {name}", flush=True)
    while True:
        temp, power, _ = tel.read(h)
        if temp is None:  # a GPU reset invalidates the handle
            h2, _ = tel.mi50_handle()
            h = h2 if h2 is not None else h
        raw = ""
        if adl is not None:
            try:
                raw = " ".join(f"{k}={v}" for k, v in adl.sensors(adl_idx).items())
            except Exception:
                raw = "pmlog_err"
        print(f"{time.time():.0f},{temp},{power},{raw}", flush=True)
        time.sleep(interval)


def parse(line):
    """`epoch,temp,power,raw` -> (temp or None, {pmlog index: float})."""
    parts = line.split(",", 3)
    temp = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "None") else None
    pm = {}
    for kv in (parts[3].split() if len(parts) > 3 else []):
        k, _, v = kv.partition("=")
        try:
            pm[int(k)] = float(v)
        except ValueError:
            pass
    return temp, pm


def is_clock_pin(pm):
    # Observed before device losses: GFX 836-923 (DPM0 = 925), HBM 349-351, memory activity [19] >= 90 %.
    # Idle is GFX ~28 MHz, so a loaded card sitting at ~900 MHz is never normal operation.
    return 800 <= pm.get(1, 0) <= 1000 and pm.get(2, 999) <= 400 and pm.get(19, 0) >= 90


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Guard:
    def __init__(self, a):
        self.a = a
        self.last_trip = 0.0

    def trip(self, reason):
        now = time.time()
        if now - self.last_trip < 10:
            return
        self.last_trip = now
        # Kill first: the file write must never delay stopping the load. Nothing here may crash the guard.
        try:
            killed = subprocess.run(["powershell", "-NoProfile", "-Command", KILL_PS],
                                    capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:
            killed = f"KILL FAILED: {e}"
        msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {reason}\n{killed}\n"
        try:
            write_atomic(os.path.join(self.a.dir, "TRIPPED"), msg)
        except OSError as e:
            print(f"could not write TRIPPED: {e}", flush=True)
        print(f"!!! TRIP: {msg}", flush=True)

    def start_child(self):
        cmd = self.a.probe_cmd.split() if self.a.probe_cmd else \
            [sys.executable, "-u", os.path.abspath(__file__), "--probe", "--interval", str(self.a.interval)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        q = queue.Queue()

        def reader():
            for l in p.stdout:
                q.put(l.rstrip("\n"))
            q.put(None)  # EOF = child exited
        threading.Thread(target=reader, daemon=True).start()
        return p, q

    def run(self):
        a = self.a
        os.makedirs(a.dir, exist_ok=True)
        log = open(os.path.join(a.dir, "log.csv"), "a", encoding="utf-8")
        print(f"guard: warn {a.warn} C, kill {a.kill} C, HBM kill {a.hbm_kill} C, "
              f"clock-pin trip after {a.pin_secs} s, stale after {a.stale} s", flush=True)
        while True:
            p, q = self.start_child()
            fails = pin = 0
            peak = 0.0
            last_sample = time.time()
            while True:
                try:
                    line = q.get(timeout=0.5)
                except queue.Empty:
                    line = ""
                now = time.time()
                if line is None:  # child exited: crash, MI50 gone, or killed
                    rc = p.wait()
                    self.trip(f"sensor process exited (rc={rc}); MI50 telemetry lost")
                    break
                if not line:
                    if now - last_sample > a.stale:
                        self.trip(f"no sensor sample for {now - last_sample:.0f} s (sensor hung)")
                        p.kill()
                        break
                    continue
                if not line[:1].isdigit():
                    print(line, flush=True)  # INFO/ERR from the child
                    continue
                last_sample = now
                log.write(line + "\n")
                log.flush()
                temp, pm = parse(line)
                fails = fails + 1 if temp is None else 0
                pin = pin + 1 if is_clock_pin(pm) else 0
                hbm = pm.get(9)
                if fails >= 3:
                    self.trip("telemetry lost (3 failed temperature reads)")
                elif temp is not None and temp >= a.kill:
                    self.trip(f"temperature {temp} C >= kill {a.kill} C")
                elif hbm is not None and hbm >= a.hbm_kill:
                    self.trip(f"HBM temperature {hbm} C >= {a.hbm_kill} C")
                elif a.pin_secs > 0 and pin >= a.pin_secs:
                    self.trip(f"clock pin GFX {pm.get(1)} / HBM {pm.get(2)} MHz under load for {pin} s "
                              f"(edge {temp} C) - precedes device loss")
                else:
                    try:
                        write_atomic(os.path.join(a.dir, "heartbeat"), f"{now:.0f}")
                    except OSError:  # a reader (require-guard.ps1) may hold the file; retry next sample
                        pass
                    if temp is not None:
                        peak = max(peak, temp)
                        if temp >= a.warn:
                            print(f"{time.strftime('%H:%M:%S')} WARN {temp} C (peak {peak})", flush=True)
            time.sleep(2)  # then restart the sensor child; heartbeat stays stale until samples resume


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kill", type=float, default=80.0)  # user decision 2026-11-05
    ap.add_argument("--warn", type=float, default=75.0)
    ap.add_argument("--hbm-kill", type=float, default=80.0, help="trip on PMLog index 9 (HBM temp C)")
    ap.add_argument("--pin-secs", type=int, default=5, help="trip after N loaded samples at the 923/350 clock pin; 0=off")
    ap.add_argument("--stale", type=float, default=5.0, help="trip when no sample arrives for N seconds")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--dir", default=os.path.join(HERE, "guard"))
    ap.add_argument("--probe-cmd", default="", help="test hook: replace the sensor child command")
    ap.add_argument("--probe", action="store_true", help="internal: run as the sensor child")
    a = ap.parse_args()
    if a.probe:
        probe(a.interval)
    else:
        Guard(a).run()


if __name__ == "__main__":
    main()
