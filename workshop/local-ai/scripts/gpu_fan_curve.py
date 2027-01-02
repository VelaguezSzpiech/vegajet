#!/usr/bin/env python3
"""gpu_fan_curve.py — two-state thermal fan control for the MI50's chassis fan.

The board supervisor re-asserts its own duty every 1-2 s, so fine-grained manual duty is not
reliable. Instead this uses two authoritative states:

  cool  (junction < 52 °C, edge < 58 °C, HBM < 62 °C):  manual duty 45 %  -> quiet idle
  warm  (junction >= 55 °C or edge >= 60 °C or HBM >= 65 °C): enable=0  -> hardware FULL SPEED

Switching to mode 0 makes the Super-I/O run the fan at maximum and cannot be overridden by the
supervisor's duty writes, which is what matters under load. Hysteresis prevents flapping.
On exit it always leaves the channel in mode 0 (full speed).
"""
import signal
import sys
import time
from pathlib import Path

POLL = 1.0
QUIET_DUTY = 115          # 45 %
COOL_ON = (48.0, 52.0, 56.0)   # junction, edge, hbm -> go quiet (7 C below WARM_OFF)
WARM_OFF = (55.0, 60.0, 65.0)  # junction, edge, hbm -> full speed


def hwmon(name):
    for p in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (p / "name").read_text().strip() == name:
                return p
        except OSError:
            continue
    raise SystemExit(f"hwmon {name} not found")


def rd(path, default=0):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return default


def wr(path, value):
    try:
        Path(path).write_text(str(value))
        return True
    except OSError:
        return False


def main():
    gpu = hwmon("amdgpu")
    fan = hwmon("it8792")
    enable = fan / "pwm2_enable"
    pwm = fan / "pwm2"
    tach = fan / "fan2_input"

    def restore(*_):
        wr(enable, 0)
        print("gpu_fan_curve: exit -> hardware full speed", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, restore)
    signal.signal(signal.SIGINT, restore)

    quiet = True
    while True:
        edge = rd(gpu / "temp1_input") / 1000
        jct = rd(gpu / "temp2_input") / 1000
        hbm = rd(gpu / "temp3_input") / 1000

        if quiet and (jct >= WARM_OFF[0] or edge >= WARM_OFF[1] or hbm >= WARM_OFF[2]):
            wr(enable, 0)  # hardware full speed; supervisor cannot slow it below this
            quiet = False
            print(f"gpu_fan_curve: WARM jct={jct:.0f} edge={edge:.0f} hbm={hbm:.0f} -> full speed "
                  f"rpm={rd(tach)}", flush=True)
        elif not quiet and (jct <= COOL_ON[0] and edge <= COOL_ON[1] and hbm <= COOL_ON[2]):
            wr(enable, 1)
            wr(pwm, QUIET_DUTY)
            quiet = True
            print(f"gpu_fan_curve: COOL jct={jct:.0f} edge={edge:.0f} hbm={hbm:.0f} -> 45 % "
                  f"rpm={rd(tach)}", flush=True)
        elif quiet:
            # keep asserting quiet duty; the supervisor may have overwritten it
            if rd(enable) != 1 or rd(pwm) > QUIET_DUTY + 20:
                wr(enable, 1)
                wr(pwm, QUIET_DUTY)
                print(f"gpu_fan_curve: QUIET jct={jct:.0f} edge={edge:.0f} hbm={hbm:.0f} -> 45 % "
                      f"rpm={rd(tach)}", flush=True)
        time.sleep(POLL)


if __name__ == "__main__":
    main()
