#!/usr/bin/env python3
"""Freeze this project's CPU work (test programs and compilers under builds/m5n, never the engine or the queue scripts) while
the named job of another session is on the cards. freeze.py PURPOSE.. ; ends after 6 h; always thaws at the end."""
import fnmatch, json, os, signal, subprocess, sys, time
B = "/srv/dev-bulk/builds/m5n/"; names = set(sys.argv[1:]); held = {}
def start(p):
    try: return open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[19]
    except OSError: return None
def mine():
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            if os.stat("/proc/" + p).st_uid != os.getuid(): continue
            exe = os.readlink(f"/proc/{p}/exe"); base = os.path.basename(exe)
            if exe.startswith(B): ok = "vj_m5n_engine" not in base
            else: ok = (base.startswith(("clang", "cc1", "lld", "ld", "g++", "x86_64-linux-gnu-g++"))) and (os.readlink(f"/proc/{p}/cwd") + "/").startswith(B)
            if ok: yield int(p)
        except OSError: pass
def on_card():
    try: jobs = json.loads(subprocess.run(["gpuq", "status"], capture_output=True, text=True, timeout=10).stdout)["jobs"]
    except Exception: return None
    return any(j["state"] != "waiting" and any(fnmatch.fnmatch(j.get("purpose") or "", n) for n in names) for j in jobs)
def thaw():
    for p, s in held.items():
        if start(p) == s:
            try: os.kill(p, signal.SIGCONT)
            except OSError: pass
    held.clear()
def end(*_): thaw(); sys.exit(0)
signal.signal(signal.SIGTERM, end); signal.signal(signal.SIGINT, end)
t0 = time.time(); busy = False
while time.time() - t0 < 6 * 3600:
    b = on_card()
    if b is not None:
        if b != busy: print(time.strftime("%T"), "freeze" if b else "thaw", flush=True)
        busy = b
    if busy:
        for p in mine():
            if p not in held:
                held[p] = start(p)
                try: os.kill(p, signal.SIGSTOP)
                except OSError: pass
    elif held: thaw()
    time.sleep(0.3)
end()
