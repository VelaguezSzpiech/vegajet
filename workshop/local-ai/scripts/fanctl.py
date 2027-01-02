#!/usr/bin/env python3
"""fanctl.py — terminal fan control UI for workstation.

Exposes every writable hwmon PWM channel (ite it8686/it8792 Super I/O and the
amdgpu MI50 channel).  All writes go through `sudo tee` (passwordless sudo is
configured), so the TUI itself runs unprivileged.

Keys:  up/down select channel   left/right or -/+ adjust duty 5%
       [ / ] jump -25% / +25%   0..9 set 0%..90%   m max (100%)
       a toggle auto/manual for the selected channel
       q quit

Manual settings PERSIST on quit — the board does not take the channels back.
Pass --restore-auto to return channels this session switched to manual back
to board-automatic (pwm*_enable=2) on exit.
"""
import argparse
import curses
import glob
import os
import subprocess
import time

HWMON = "/sys/class/hwmon"


def sh_sudo_write(path, value):
    subprocess.run(["sudo", "-n", "tee", path], input=str(value).encode(),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return "?"


def discover():
    """Return list of channel dicts: chip, label, idx, pwm, enable, tach."""
    chans = []
    for h in sorted(glob.glob(os.path.join(HWMON, "hwmon*"))):
        name = read(os.path.join(h, "name"))
        if name not in ("it8686", "it8792", "amdgpu"):
            continue
        for p in sorted(glob.glob(os.path.join(h, "pwm[0-9]"))):
            idx = os.path.basename(p)[3:]
            enable = os.path.join(h, f"pwm{idx}_enable")
            tach = os.path.join(h, f"fan{idx}_input")
            if not os.path.exists(enable):
                enable = None
            chans.append(dict(chip=name, hwmon=h, idx=idx, pwm=p,
                              enable=enable, tach=tach if os.path.exists(tach) else None,
                              changed_by_us=False))
    return chans


def temps():
    out = []
    for h in sorted(glob.glob(os.path.join(HWMON, "hwmon*"))):
        name = read(os.path.join(h, "name"))
        if name == "k10temp":
            out.append(f"CPU Tctl {int(read(os.path.join(h,'temp1_input')) or 0)/1000:.0f}C")
        elif name == "amdgpu":
            e = int(read(os.path.join(h, "temp1_input")) or 0) / 1000
            j = int(read(os.path.join(h, "temp2_input")) or 0) / 1000
            m = int(read(os.path.join(h, "temp3_input")) or 0) / 1000
            out.append(f"MI50 edge {e:.0f}C jct {j:.0f}C mem {m:.0f}C")
        elif name == "nvme":
            t = int(read(os.path.join(h, "temp1_input")) or 0) / 1000
            out.append(f"nvme {t:.0f}C")
    return "  |  ".join(out)


def set_duty(ch, pct):
    pct = max(0, min(100, pct))
    # ensure manual mode before forcing duty
    if ch["enable"] and read(ch["enable"]) != "1":
        sh_sudo_write(ch["enable"], 1)
        ch["changed_by_us"] = True
    sh_sudo_write(ch["pwm"], round(pct * 255 / 100))


def toggle_auto(ch):
    if not ch["enable"]:
        return
    cur = read(ch["enable"])
    if cur == "1":
        sh_sudo_write(ch["enable"], 2)  # automatic
    else:
        sh_sudo_write(ch["enable"], 1)  # manual
        ch["changed_by_us"] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore-auto", action="store_true",
                    help="on exit, return channels this session switched to "
                         "manual back to board-automatic mode")
    args = ap.parse_args()

    chans = discover()
    if not chans:
        print("No controllable fan channels found."); return

    def draw(stdscr):
        sel = 0
        curses.curs_set(0)
        stdscr.nodelay(True)
        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            stdscr.addnstr(0, 0, "fanctl — PC fan control (sudo writes)", w - 1, curses.A_BOLD)
            stdscr.addnstr(1, 0, temps(), w - 1)
            stdscr.addnstr(2, 0, "up/down select  left/right duty  a auto/manual  q quit", w - 1)
            for i, ch in enumerate(chans):
                duty = int(read(ch["pwm"]) or 0)
                pct = round(duty * 100 / 255)
                en = read(ch["enable"]) if ch["enable"] else "-"
                mode = { "0": "full", "1": "manual", "2": "auto" }.get(en, en)
                rpm = read(ch["tach"]) if ch["tach"] else "n/a"
                bar = "#" * (pct // 4) + "-" * (25 - pct // 4)
                line = f"{ch['chip']:7s} pwm{ch['idx']}  [{bar}] {pct:3d}%  {mode:6s}  {rpm} rpm"
                attr = curses.A_REVERSE if i == sel else 0
                stdscr.addnstr(4 + i, 0, line, w - 1, attr)
            stdscr.refresh()

            t0 = time.time()
            while time.time() - t0 < 1.0:  # refresh RPM each second
                key = stdscr.getch()
                if key == -1:
                    time.sleep(0.05); continue
                if key in (ord("q"), 27):
                    if args.restore_auto:
                        for ch in chans:
                            if ch["changed_by_us"] and ch["enable"]:
                                sh_sudo_write(ch["enable"], 2)
                    return
                ch = chans[sel]
                duty = int(read(ch["pwm"]) or 0)
                pct = round(duty * 100 / 255)
                if key in (curses.KEY_UP, ord("k")):
                    sel = (sel - 1) % len(chans)
                elif key in (curses.KEY_DOWN, ord("j")):
                    sel = (sel + 1) % len(chans)
                elif key in (curses.KEY_LEFT, ord("-")):
                    set_duty(ch, pct - 5)
                elif key in (curses.KEY_RIGHT, ord("+"), ord("=")):
                    set_duty(ch, pct + 5)
                elif key == ord("["):
                    set_duty(ch, pct - 25)
                elif key == ord("]"):
                    set_duty(ch, pct + 25)
                elif key == ord("m"):
                    set_duty(ch, 100)
                elif ord("0") <= key <= ord("9"):
                    set_duty(ch, (key - ord("0")) * 10)
                elif key == ord("a"):
                    toggle_auto(ch)
                break

    curses.wrapper(draw)


if __name__ == "__main__":
    main()
