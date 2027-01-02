#!/usr/bin/env python3
"""CPU etiquette of the Qwen4 race, agreed with the DeepSeek session on 2026-12-22: compilers, tests and python of this folder
run on physical cores 8-11 only (CPUs 8-11, 20-23), nice 19, and stop while one of its timing jobs (dfly2-engine*, dspark*, final22*, prefill23*)
is reserved or running. Agent programs, shells and everything inside a GPU job are left alone. Everything continues on exit."""
import json, os, signal, subprocess, sys, time
ROOT = os.path.realpath("/srv/dev/projects/qwen4-race")
TOOLS = ("clang", "cc1plus", "ld", "lld", "ld.lld", "as", "python3", "python", "opt", "llc", "clang-offload")
frozen, pinned = {}, {}
CORES = {8, 9, 10, 11, 20, 21, 22, 23}
TIMING = ("dfly2-engine", "dspark", "final22", "prefill23", "fused-base")
start = lambda p: open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[19]

def heavy():
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.stat(f"/proc/{p}").st_uid != os.getuid() or int(p) == os.getpid():
                continue
            exe, cwd = os.readlink(f"/proc/{p}/exe"), os.readlink(f"/proc/{p}/cwd")
            args = open(f"/proc/{p}/cmdline").read()
            name = os.path.basename(exe)
            if "gpuq" in open(f"/proc/{p}/cgroup").read():
                continue
            mine = exe.startswith(ROOT + "/")
            tool = name.startswith(TOOLS) and (cwd.startswith(ROOT + "/") or "qwen4-race" in args)
            if (mine or tool) and "gpuq" not in args and "/agy" not in args and not args.split("\0")[0].endswith("/pi") and name != "pi" and "node" not in name:
                yield int(p), start(p), name
        except (OSError, IndexError):
            pass

def foreign():
    try:
        j = json.loads(subprocess.run(["gpuq", "status"], capture_output=True, timeout=20).stdout)["jobs"]
        return any(x["state"] != "waiting" and (x.get("purpose", "").startswith(TIMING) or ("timing" in x.get("purpose", "") and not x["purpose"].startswith("q4-"))) for x in j)
    except Exception:
        return False

def pin(p, s):
    if pinned.get(p) == s:
        return
    pinned[p] = s
    for t in os.listdir(f"/proc/{p}/task"):
        os.sched_setaffinity(int(t), CORES)
        if os.getpriority(os.PRIO_PROCESS, int(t)) < 19:
            os.setpriority(os.PRIO_PROCESS, int(t), 19)

def thaw():
    for p, (s, _) in list(frozen.items()):
        try:
            if start(p) == s:
                os.kill(p, signal.SIGCONT)
        except OSError:
            pass
    frozen.clear()

for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, lambda *_: (thaw(), sys.exit(0)))
try:
    while True:
        for p, s, n in heavy():
            try:
                pin(p, s)
            except OSError:
                pass
        if foreign():
            for p, s, n in heavy():
                if p not in frozen:
                    try:
                        os.kill(p, signal.SIGSTOP); frozen[p] = (s, n)
                        print(time.strftime("%T"), "frozen", p, n, flush=True)
                    except OSError:
                        pass
            time.sleep(.3)
        else:
            if frozen:
                print(time.strftime("%T"), "continued", len(frozen), flush=True)
            thaw(); time.sleep(1)
finally:
    thaw()
