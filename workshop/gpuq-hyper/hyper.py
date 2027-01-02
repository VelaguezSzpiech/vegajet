#!/usr/bin/python3
"""gpuq-hyper: run the MI50 cooling fans flat out while the GPU queue is busy.

  gpuq-hyper status | auto | on | off | set ON OFF | run (service)

auto  full fans once ON jobs are in the queue (running or waiting), back to the normal curves at OFF or fewer
on    full fans regardless of the queue      off  never; normal curves

These are the owner's settings and stay until changed. Agents use `gpuq hyper` instead:

  gpuq hyper status | auto | off --reason TEXT [--minutes N] | on --reason TEXT [--minutes N]

An agent's off or on ends by itself (60 minutes by default, at most 480) and never
replaces an on or off set by the owner.

It only sets a fixed value through Vifte. vifted still applies its own safety floor on
top, so this can raise airflow but never lower it. The other fans keep their own curves.
If this service dies the fans stay at full until it returns; if vifted restarts it
loads its normal curves and this service applies full speed again.
"""
import argparse, json, os, socket, subprocess, sys, time
from pathlib import Path

CONF = Path(os.environ.get('GPUQ_HYPER_CONF', Path.home() / '.config/gpuq-hyper.json'))
STATE = Path(os.environ.get('GPUQ_HYPER_STATE', Path.home() / '.local/state/gpuq-hyper.json'))
SOCK = '/run/vifte/vifte.sock'
# Only the blower that cools the cards. Vifte does not let an agent give the front intake and the case
# fans their own curves back (one never reaches 100 %, the other starts below the 12 % floor), so they are left alone.
FANS = {'/lpc/it8686e/control/3': 'MI50 blower'}
DEFAULT = {'mode': 'auto', 'on_at': 3, 'off_at': 0, 'until': None, 'reason': ''}
MIN_ON = 120  # seconds; avoids audible flapping


def load(path, default):
    try:
        return {**default, **json.loads(path.read_text())}
    except (OSError, ValueError):
        return dict(default)


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data) + '\n')
    tmp.replace(path)


def vifte(name, **args):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(5)
        s.connect(SOCK)
        with s.makefile('rwb') as f:
            f.write(json.dumps({'cmd': 'mcp_call', 'name': name, 'args': args}).encode() + b'\n')
            f.flush()
            r = json.loads(f.readline())
    if not r.get('ok'):
        raise RuntimeError(r.get('error', 'vifte error'))
    return r['result']


def in_queue():
    """Running and waiting jobs: the fans must not drop while the last job still heats the cards."""
    r = subprocess.run(['/usr/local/bin/gpuq', 'status'], capture_output=True, text=True, timeout=20)
    return sum(j['state'] in ('waiting', 'reserved') for j in json.loads(r.stdout)['jobs'])


def current(conf, now):
    """An agent's setting that has run out counts as auto."""
    return {**conf, 'mode': 'auto', 'until': None, 'reason': ''} if conf['until'] and now >= conf['until'] else conf


def agent(a, now):
    """gpuq hyper ...: returns the new config, or None for status only."""
    p = argparse.ArgumentParser(prog='gpuq hyper', description='Full MI50 fans while the queue is busy. Safety limits and the normal fan curves stay in force.')
    p.add_argument('mode', nargs='?', default='status', choices=['status', 'auto', 'on', 'off'])
    p.add_argument('--reason', default='', help='why, one plain sentence; needed for on and off, shown to the user and all agents')
    p.add_argument('--minutes', type=int, default=60, help='back to auto after this time, 1 to 480, default 60')
    a = p.parse_args(a)
    if a.mode == 'status':
        return None
    conf, reason = current(load(CONF, DEFAULT), now), ' '.join(a.reason.split())
    if conf['mode'] != 'auto' and not conf['until']:
        sys.exit(f"gpuq hyper: the owner has set this to {conf['mode']}; only the owner changes it (gpuq-hyper auto)")
    if conf['reason'] and conf['mode'] != a.mode:
        print(f"replaces {conf['mode']}: {conf['reason']}")
    if a.mode == 'auto':
        return {**conf, 'mode': 'auto', 'until': None, 'reason': ''}
    if not 10 <= len(reason) <= 200 or not 1 <= a.minutes <= 480:
        p.error('on and off need --reason (10 to 200 characters) and --minutes 1 to 480')
    return {**conf, 'mode': a.mode, 'until': now + a.minutes * 60, 'reason': reason}


def decide(conf, active, since, queued, now):
    """Wanted state. queued=None means unknown: keep what we have."""
    if conf['mode'] != 'auto':
        return conf['mode'] == 'on'
    if queued is None:
        return active
    if active:
        return queued > conf['off_at'] or now - since < MIN_ON
    return queued >= conf['on_at']


def apply(want, active, call=vifte):
    """Bring fans to the wanted state. A fixed value we did not set is the user's: leave it."""
    now, failed = {c['id']: c['manual'] for c in call('get_status')['controls']}, []
    for fan in FANS:
        try:
            if want and now[fan] is None:
                call('configure_control', control=fan, manual=100)
            elif not want and active and now[fan] == 100:
                call('configure_control', control=fan, manual=None)
        except Exception as e:          # one refused fan must not keep the others from switching
            failed.append(f'{FANS[fan]}: {e}')
    if failed:
        raise RuntimeError('; '.join(failed))


def tick():
    conf, st = current(load(CONF, DEFAULT), time.time()), load(STATE, {'active': False, 'since': 0})
    try:
        queued = in_queue()
    except Exception as e:
        print('queue unknown:', e, flush=True)
        queued = None
    want = decide(conf, st['active'], st['since'], queued, time.time())
    if want and not st['active']:
        store(STATE, {'active': True, 'since': time.time()})  # record before touching fans
    apply(want, st['active'])
    if want != st['active']:
        if not want:
            store(STATE, {'active': False, 'since': time.time()})
        print(('FULL FANS' if want else 'normal curves'), 'in queue =', queued, 'mode =', conf['mode'], flush=True)


def main(a):
    if a == ['run']:
        while True:
            try:
                tick()
            except Exception as e:
                print('retrying:', e, flush=True)
            time.sleep(10)
    if a[:1] == ['agent']:
        new = agent(a[1:], time.time())
        if new:
            store(CONF, new)
            print('mode', new['mode'], *(['until', time.strftime('%H:%M', time.localtime(new['until']))] if new['until'] else []), '(takes effect within 10 s)')
            return
        a = ['status']
    conf = current(load(CONF, DEFAULT), time.time())
    if a in (['auto'], ['on'], ['off']):
        store(CONF, {**conf, 'mode': a[0], 'until': None, 'reason': ''})
        print('mode', a[0], '(takes effect within 10 s)')
    elif len(a) == 3 and a[0] == 'set' and a[1].isdigit() and a[2].isdigit() and int(a[1]) > int(a[2]):
        store(CONF, {**conf, 'on_at': int(a[1]), 'off_at': int(a[2])})
        print(f'full fans at {a[1]} in the queue, normal at {a[2]}')
    elif a == ['status']:
        st = load(STATE, {'active': False})
        print('mode', conf['mode'], '| full fans', 'ON' if st['active'] else 'off', '| in queue', in_queue(),
              f"| on at {conf['on_at']}, off at {conf['off_at']}")
        if conf['until']:
            print(f"  set by an agent until {time.strftime('%H:%M', time.localtime(conf['until']))}: {conf['reason']}")
        for c in vifte('get_status')['controls']:
            if c['id'] in FANS:
                print(f"  {FANS[c['id']]}: {c['output_percent']} %, {c['rpm']} RPM")
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
