"""Second safety layer during long MI50 runs: watches guard.py itself (no GPU calls here).
Every 2 s: heartbeat age, TRIPPED, latest sensor row. Kills MI50 llama processes if the guard heartbeat
is older than 6 s. Prints a status line every 10 s. Stop with Ctrl+C.
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, r"E:\LocalAI\mi50")
from guard import KILL_PS, parse  # noqa: E402

G = r"E:\LocalAI\mi50\guard"


def last_row():
    with open(os.path.join(G, "log.csv"), "rb") as f:
        f.seek(max(0, os.path.getsize(f.name) - 600))
        return f.read().decode("utf-8", "ignore").strip().splitlines()[-1]


n = 0
while True:
    try:
        hb_age = time.time() - float(open(os.path.join(G, "heartbeat")).read())
    except (OSError, ValueError):
        hb_age = 999.0
    tripped = os.path.exists(os.path.join(G, "TRIPPED"))
    _, pm = parse(last_row())
    if hb_age > 6:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", KILL_PS], capture_output=True, text=True)
        print(f"!!! {time.strftime('%H:%M:%S')} WATCHDOG: guard heartbeat {hb_age:.0f} s old -> {out.stdout.strip() or 'no llama running'}", flush=True)
    if n % 5 == 0 or tripped:
        print(f"{time.strftime('%H:%M:%S')} hb {hb_age:.1f}s trip={tripped} GFX {pm.get(1)} HBM {pm.get(2)} MHz "
              f"edge {pm.get(8)} HBM {pm.get(9)} hot {pm.get(27)} C {pm.get(23)} W", flush=True)
    n += 1
    time.sleep(2)
