#!/usr/bin/env python3
"""quiet.py   Keeps the machine quiet for timed card runs (coordinator, 2026-12-25). Touches only OUR busy processes (folder ds41-iq1m or irongate, nice >= 5 or compilers).
1. always: they may not use the processors 9-11 and 21-23, which belong to the engine on the cards
2. while a speed run of ours (card.sh -p) measures, after its kernels are loaded, they stand still, at most 150 s per run
Never agents, shells or programs that hold the cards. File QUIET_OFF beside this script switches part 2 off."""
import glob, json, os, re, signal, subprocess, sys, time
R = '/srv/dev/projects/ds41-iq1m'; HERE = os.path.dirname(os.path.realpath(__file__)); UID = os.getuid(); OK = set(range(0, 9)) | set(range(12, 21))
ROOTS = ('$MNT/coding/projects/ds41-iq1m', '/srv/dev-bulk/builds/ds41-iq1m-', '$MNT/coding/projects/irongate', '/srv/dev-bulk/irongate')
SKIP = re.compile(r'^(agy|claude|node|pi|bash|sh|tail|sleep|timeout|gpuq|systemd|dbus.*|tmux.*|ssh|git|grep|nice|ionice|taskset|flock|gnome.*|tee|time|.*\.sh)$')
stopped = {}
MINE, HYS = '/srv/dev-bulk/irongate/MEASURING', '/srv/dev-bulk/irongate/MEASURING-HY41'   # agreed with the Hy4.1 session: each side stands still for both
def hys():
    try: return time.time()-os.stat(HYS).st_mtime < 150
    except OSError: return False
def flag(on, name=''):
    if on: open(MINE, 'w').write(name+'\n')
    elif os.path.exists(MINE) and FLAG: os.remove(MINE)
    FLAG[:] = [1] if on else []
FLAG = []
def rd(p):
    try: return open(p, 'rb').read().decode('utf8', 'replace')
    except OSError: return ''
def ours():
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == os.getpid(): continue
        try:
            if os.stat('/proc/'+d).st_uid != UID: continue
            cwd = os.path.realpath(os.readlink(f'/proc/{d}/cwd'))
        except OSError: continue
        s = rd(f'/proc/{d}/stat')
        if not cwd.startswith(ROOTS) or ')' not in s: continue
        comm = s[s.index('(')+1:s.rindex(')')]; f = s[s.rindex(')')+2:].split()
        if SKIP.match(comm) or 'gpuq' in rd(f'/proc/{d}/cmdline') or 'overnight/' in rd(f'/proc/{d}/cmdline'): continue
        try: kfd = any(os.readlink(x) == '/dev/kfd' for x in glob.glob(f'/proc/{d}/fd/*'))
        except OSError: kfd = True
        if kfd or 'gpuq-job' in rd(f'/proc/{d}/cgroup'): continue
        if int(f[16]) < 5 and not re.match(r'cc1plus|clang|lld|ld|as|g\+\+|hipcc', comm): continue
        yield int(d), comm, f[19], int(f[11])+int(f[12])                     # start time: a pid may be used again
def cont():
    for p, st in list(stopped.items()):
        s = rd(f'/proc/{p}/stat')
        if s and s[s.rindex(')')+2:].split()[19] == st:
            try: os.kill(p, signal.SIGCONT)
            except OSError: pass
        del stopped[p]
def measuring():
    """(name, kind is speed) of our run on the cards whose kernels are loaded"""
    try: j = json.loads(subprocess.run(['gpuq', 'status'], capture_output=True, text=True, timeout=10).stdout)['jobs']
    except Exception: return None
    for x in j:
        m = re.match(r'lane-([a-z0-9]+)-(.+)$', x.get('purpose', ''))
        if x.get('state') in ('waiting',) or not m: continue
        t = rd(f'{R}/{m[1]}/work/cards/{m[2]}.log')
        live = re.search(r'^gpuq-batch: live log (/run/user/\S+)', t, re.M)       # a batch run writes there until it ends (missed until 12:11)
        if live: t += rd(live[1])
        last = [l.split('\t') for l in rd(f'{R}/GATE-PASSES.tsv').splitlines() if f'\t{m[1]}\t{m[2]}\t' in l]
        if last and not re.match(r'(trace|exact|load|fix):', last[-1][3]) and ('phase load_kernels_s' in t or 'identical arm=' in t) and 'phase work_s' not in t: return m[2]+' '+str(t.count('heat pause'))   # every cooling pause starts the 150 s again
def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); run, since, seen, begun, rest, frozen = None, 0, {}, 0, 0, False
    try:
        while True:
            own = measuring(); r = own or ('a run of Hy4.1' if hys() else None); now = time.time()
            if r != run: run, since = r, now
            on = bool(own) and now-since < 150
            if on != bool(FLAG): flag(on, own or '')
            if frozen and now-begun > 300: rest = now+60               # runs back to back: let the work go on for a minute
            if now < rest: r = None
            quiet = bool(r) and now-since < 150 and not os.path.exists(HERE+'/QUIET_OFF')
            if quiet and not frozen: begun = now
            if quiet != frozen: print(time.strftime('%H:%M:%S'), 'quiet for '+str(r) if quiet else 'continue', len(stopped), flush=True)
            frozen = quiet
            for p, comm, st, cpu in ours():
                was = seen.get((p, st)); seen[p, st] = (now, cpu); busy = was and (cpu-was[1])/100 > .25*(now-was[0]) or re.match(r'cc1plus|clang|lld', comm)
                try:
                    if not os.sched_getaffinity(p) <= OK: os.sched_setaffinity(p, OK)
                    if quiet and busy and p not in stopped: os.kill(p, signal.SIGSTOP); stopped[p] = st
                except OSError: pass
            if not quiet and stopped: cont()
            if len(seen) > 5000: seen.clear()
            time.sleep(1 if quiet else 2)
    finally: cont(); flag(False)
if __name__ == '__main__':
    if sys.argv[1:] == ['--list']: [print(*x) for x in ours()]
    else: main()
