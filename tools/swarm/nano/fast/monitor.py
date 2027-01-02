"""Verify the GPUQ grant and stop the private server if telemetry becomes unsafe."""
import json
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time

sys.path.insert(0, __import__('os').path.expandvars("$HOME/local-ai/staged/gpuq-thermal-policy"))
import monitor as guard

thermal = runpy.run_path(str(Path(__file__).resolve().with_name("early-vrmem")))


def stop(*args):
    raise InterruptedError("stop requested")


def check_swap(pid):
    pending = [pid]
    while pending:
        root = Path("/proc", str(pending.pop()))
        try:
            status = (root / "status").read_text().splitlines()
            guard.require(all(int(x.split()[1]) == 0 for x in status if x.startswith("VmSwap:")),
                          "Nano job started swapping")
            pending.extend(map(int, (root / "task" / root.name / "children").read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue


def sample(log, vrlog, child=None):
    if child is not None:
        check_swap(child.pid)
    vr = thermal["raw"]()
    # The workstation monitor also verifies every RAS counter and the 1140 MHz lock.
    values = guard.telemetry(175)
    vram = []
    for bus in guard.BDFS:
        dev = Path(f"/sys/bus/pci/devices/0000:{bus}:00.0")
        vram.append(int(guard.read(dev / "mem_info_vram_used")) / 2**30)
    now = time.time()
    print(now, vr, file=vrlog, flush=True)
    print(json.dumps([now, vram, values]), file=log, flush=True)
    guard.require(max(vram) <= 30.2, "VRAM ceiling")


def main():
    job = guard.gpuq("verify")["job"]
    guard.require(job["cards"] == [0, 1, 2] and job["power_cap"] == 175 and job["mclk_mhz"] == 1140,
                  "wrong grant")
    print("GRANT", job, flush=True)
    signal.signal(signal.SIGTERM, stop)
    thermal["start"]()
    with open(sys.argv[1], "x") as log, open(sys.argv[1] + ".vr", "x") as vrlog:
        sample(log, vrlog)
        child = subprocess.Popen(sys.argv[2:])
        try:
            while child.poll() is None:
                sample(log, vrlog, child)
                time.sleep(.5)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        sample(log, vrlog)
        return child.returncode


if __name__ == "__main__":
    sys.exit(main())
