#!/usr/bin/env python3
"""Keeps headless agent lanes alive through crashes, hangs, quota stops and reboots.

  supervise.py add NAME --cwd DIR --cmd CMD [--cmd FALLBACK ...] [--timeout SEC]
  supervise.py remove NAME | list
  supervise.py tick      start every listed lane that is not running (run by climb-supervise.timer)
  supervise.py lane NAME one lane: rounds of CMD until DIR/DONE or DIR/STOP exists
  supervise.py install   write and enable the user timer

Each CMD is a shell command for one round. The first is preferred; later ones take over on a quota stop.
"""
import argparse, fcntl, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import maintain

HOME = Path(os.environ.get('CLIMB_HOME', __import__('os').path.expandvars('$HOME/.local/state/climb')))
LANES = HOME / 'lanes.json'
UNITS = Path(__import__('os').path.expandvars('$HOME/.config/systemd/user'))
QUOTA = re.compile(r'rate.?limit|quota|usage limit|hit your (session|weekly|usage) limit|\b429\b|insufficient balance|resets? (in|at)\b', re.I)
SHORT = 60
MIN_FREE_GB = 10
STALL = 8


def load():
    try:
        return json.loads(LANES.read_text())
    except FileNotFoundError:
        return {}


def store(d):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = LANES.with_suffix('.tmp')
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, LANES)


def lock(name):
    HOME.mkdir(parents=True, exist_ok=True)
    f = open(HOME / f'{name}.lock', 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def beat(name, **kv):
    (HOME / f'{name}.status').write_text(json.dumps({'ts': time.strftime('%F %T'), **kv}) + '\n')


def reset_seconds(text):
    """Seconds until the quota returns ('resets in 2h 5m', 'resets 6pm', 'resets at 18:00'); None if not stated."""
    m = re.search(r'(?:resets?|retry|try again)\s*(?:in|after)\s*((?:\d+\s*(?:d|h|m|s|days?|hours?|hrs?|minutes?|mins?|seconds?|secs?)\b[\s,]*(?:and\s+)?)+)', text, re.I)
    if not m:
        c = re.search(r'resets?\s+(?:at\s+)?(\d{1,2})(?::(\d\d))?\s*(am|pm)\b|resets?\s+(?:at\s+)?(\d{1,2}):(\d\d)', text, re.I)
        if not c:
            return None
        h, mn = int(c.group(1) or c.group(4)), int(c.group(2) or c.group(5) or 0)
        if c.group(3):
            h = h % 12 + (12 if c.group(3).lower() == 'pm' else 0)
        now = time.localtime()
        return ((h * 60 + mn) - (now.tm_hour * 60 + now.tm_min)) % 1440 * 60
    unit = {'d': 86400, 'h': 3600, 'm': 60, 's': 1}
    return sum(int(n) * unit[u[0].lower()] for n, u in re.findall(r'(\d+)\s*([a-z]+)', m.group(1), re.I))


def one_round(cmd, cwd, log, timeout):
    with open(log, 'w') as f:
        p = subprocess.Popen(['bash', '-c', cmd], cwd=cwd, stdin=subprocess.DEVNULL, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            return 124


def lane(name):
    held = lock(name)
    if not held:
        return print(f'{name} is already running')
    blocked_until = {}
    bad = rounds = 0
    while True:
        cfg = load().get(name)
        if not cfg:
            return beat(name, state='removed')
        cwd = Path(cfg['cwd'])
        if (cwd / 'DONE').exists() or (cwd / 'STOP').exists():
            return beat(name, state='finished')
        if shutil.disk_usage(cwd).free < MIN_FREE_GB * 1e9:
            beat(name, state='waiting: disk full')
            time.sleep(600)
            continue
        cmds = cfg['cmd']
        ready = [i for i in range(len(cmds)) if blocked_until.get(i, 0) <= time.time()]
        if not ready:
            wake = min(blocked_until.values())
            beat(name, state='waiting: quota', until=time.strftime('%F %T', time.localtime(wake)))
            time.sleep(min(600, max(30, wake - time.time())))
            continue
        i = ready[0]
        rounds += 1
        log = HOME / f'{name}.round{rounds % 20}.log'
        beat(name, state='running', round=rounds, engine=i, log=str(log))
        start = time.time()
        rc = one_round(cmds[i], cwd, log, cfg.get('timeout', 5400))
        sec = time.time() - start
        if (cwd / 'DONE').exists() or (cwd / 'STOP').exists():
            continue
        tail = log.read_text(errors='replace')[-2000:]
        # A successful long round may merely mention a limit, so only failed or very short rounds count.
        if (rc != 0 or sec < SHORT) and QUOTA.search(tail):
            wait = reset_seconds(tail)
            blocked_until[i] = time.time() + (wait + 60 if wait else 900)
            if wait and wait > 3600:
                maintain.emit(f'lane {name}: engine {i} out of quota for {wait // 3600} h: {cmds[i][:200]}', cwd)
            continue
        if rc != 0 or sec < SHORT:
            bad += 1
            if bad == 1:
                doctor(name, cwd, f'{bad} rounds in a row crashed or ended within a minute (rc={rc})', log)
            pause = min(3600, 60 * 2 ** min(bad, 6))       # back off, never give up for good
            beat(name, state=f'backing off after {bad} bad rounds (rc={rc})', seconds=pause, log=str(log))
            time.sleep(pause)
        else:
            bad = 0
            if stalled(cwd) >= STALL:
                doctor(name, cwd, f'{stalled(cwd)} tries without a gain', log)


def stalled(cwd):
    """Scored tries since the last kept one, from the lane's climb ledger."""
    n = 0
    try:
        lines = (cwd / 'flow/log.jsonl').read_text(errors='replace').splitlines()
    except OSError:
        return 0
    for line in reversed(lines):
        try:
            v = json.loads(line).get('verdict')
        except ValueError:
            continue
        if v == 'kept':
            break
        n += v in ('rejected', 'screened out', 'wrong')
    return n


def doctor(name, cwd, why, log):
    mark = HOME / f'{name}.doctor'
    if mark.exists() and time.time() - mark.stat().st_mtime < 3600:
        return
    mark.touch()
    beat(name, state='doctor: ' + why)
    prompt = (f'An agent lane needs a second look: {why}. Its folder is {cwd}. Read the last round log {log}, '
              f'then brief.md and flow/log.jsonl in the folder if they exist. Change nothing. Answer in under 150 words: '
              'the most likely cause with the file and line that shows it, and the one next thing to try (for a stall, '
              'a different structure, not another setting). Say if you are unsure. If the runner, ledger or brief '
              'caused this, add one line starting LOOP: with the change you propose.')
    answer, engine, errors = maintain.answer_from(cwd, prompt)
    if not answer:                                # the doctor never blocks the lane, but says why it failed
        beat(name, state='doctor failed', errors=errors)
        return mark.unlink(missing_ok=True)
    maintain.emit(f'lane {name}: {why}. Doctor ({engine}): {answer}', cwd, urgent=True)
    stamp = time.strftime('%F %T')
    with open(cwd / 'DOCTOR.md', 'a') as f:
        f.write(f'## {stamp}: {why} ({engine})\n{answer}\n\n')
    if (cwd / 'flow').is_dir():
        with open(cwd / 'flow/notes.md', 'a') as f:
            f.write('doctor (unverified): ' + ' '.join(answer.split())[:600] + '\n')
    for line in answer.splitlines():
        if line.startswith('LOOP:'):
            with open(HOME / 'proposals.md', 'a') as f:
                f.write(f'{stamp} {name}: {line[5:].strip()}\n')


def tick():
    if maintain.pending():
        maintain.kick()
    for name, cfg in load().items():
        cwd = Path(cfg['cwd'])
        if (cwd / 'DONE').exists() or (cwd / 'STOP').exists():
            continue
        held = lock(name)
        if not held:
            continue
        held.close()
        subprocess.run(['systemctl', '--user', 'reset-failed', f'climb-{name}.service'], capture_output=True)
        r = subprocess.run(['systemd-run', '--user', '--collect', f'--unit=climb-{name}', '-p', 'MemoryMax=8G',
                            f'--setenv=PATH={os.environ["PATH"]}', sys.executable, str(Path(__file__).resolve()), 'lane', name],
                           capture_output=True, text=True)
        print(f'{name}: ' + ('started' if r.returncode == 0 else r.stderr.strip()))


def install():
    UNITS.mkdir(parents=True, exist_ok=True)
    me = Path(__file__).resolve()
    path = __import__('os').path.expandvars('$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin')
    (UNITS / 'climb-supervise.service').write_text(
        f'[Unit]\nDescription=Restart listed agent lanes\n\n[Service]\nType=oneshot\nEnvironment=PATH={path}\nExecStart=/usr/bin/python3 {me} tick\n')
    (UNITS / 'climb-supervise.timer').write_text(
        '[Unit]\nDescription=Restart listed agent lanes\n\n[Timer]\nOnStartupSec=3min\nOnUnitActiveSec=3min\n\n[Install]\nWantedBy=timers.target\n')
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', '--now', 'climb-supervise.timer'], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='op', required=True)
    a = sub.add_parser('add')
    a.add_argument('name'); a.add_argument('--cwd', required=True); a.add_argument('--cmd', action='append', required=True)
    a.add_argument('--timeout', type=int, default=5400)
    for n in ('remove', 'lane'):
        sub.add_parser(n).add_argument('name')
    for n in ('list', 'tick', 'install'):
        sub.add_parser(n)
    args = p.parse_args()
    if args.op in ('add', 'remove'):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
            sys.exit('lane names use letters, digits, - and _')
        d = load()
        if args.op == 'add':
            if not Path(args.cwd).is_dir():
                sys.exit(f'{args.cwd} is not a folder')
            d[args.name] = {'cwd': str(Path(args.cwd).resolve()), 'cmd': args.cmd, 'timeout': args.timeout}
        else:
            d.pop(args.name, None)
        store(d)
    elif args.op == 'list':
        for name in load():
            s = HOME / f'{name}.status'
            held = lock(name)
            alive = not held
            if held:
                held.close()
            print(f'{name}: {"alive" if alive else "not running"}  {s.read_text().strip() if s.exists() else ""}')
    elif args.op == 'lane':
        lane(args.name)
    elif args.op == 'tick':
        tick()
    else:
        install()


if __name__ == '__main__':
    main()
