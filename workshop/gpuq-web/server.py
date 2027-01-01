#!/usr/bin/python3
"""gpuq-web: read-only page showing the GPU queue with ETAs. Local only: http://127.0.0.1:7799

It samples the gpuq broker, remembers how long finished jobs ran, and replays the broker's
rule (a job starts once no earlier job on any of its cards is left) to estimate start times.
"""
import collections, glob, json, os, re, socket, statistics, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
HIST = Path.home() / '.local/state/gpuq-web/history.jsonl'
HYPER = Path.home() / '.local/state/gpuq-hyper.json'
PORT = 7799
BDFS = ('0c', '45', '48')

sys.path.insert(0, '/usr/local/libexec/gpuq')
try:
    from broker import startable  # the live queue rule, including one-card jobs moving up
except ImportError:
    def startable(rows, now, grouping=True):
        ready, seen = set(), 0
        for r in rows:
            if r['state'] == 'reserved':
                seen |= r['mask']
        for r in rows:
            if r['state'] == 'waiting':
                if not r['mask'] & seen:
                    ready.add(r['id'])
                seen |= r['mask']
        return ready, set()

state = {'error': 'starting'}
beat = time.monotonic()  # last completed sampling round, also when the broker is down


def broker(op):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(20)
        s.connect('/run/gpuq/control')
        s.sendall(json.dumps({'op': op}).encode() + b'\n')
        with s.makefile('rb') as f:
            r = json.loads(f.readline(1 << 22))
    if 'error' in r:
        raise RuntimeError(r['error'])
    return r


def lane(purpose):
    """'lane-clstep-op16b' -> 'lane-clstep', 'hy41-attn-sw1' -> 'hy41-attn'"""
    return '-'.join((purpose or '').split('-')[:2])


def estimate(job, hist, elapsed=0):
    """Typical total run time: this lane's recent runs with as many cards, else all such runs."""
    n, limit = len(job['cards']), job.get('max_sec', 600)
    same = [h['sec'] for h in hist if h['n'] == n]
    own = [h['sec'] for h in hist if h['n'] == n and h['lane'] == lane(job.get('purpose'))]
    for pool in (own[-8:], same[-40:]):
        pool = [min(s, limit) for s in pool if s > elapsed]
        if len(pool) >= 3:
            return max(statistics.median(pool), elapsed)
    return limit if elapsed else limit / 2


def schedule(jobs, hist, now, worst=False):
    """Replay the queue and fill eta_start/eta_end (or worst_*); returns when it is empty."""
    key = 'worst' if worst else 'eta'
    grouping = not os.path.exists('/etc/gpuq/no-grouping')
    length = lambda j, elapsed=0: j.get('max_sec', 600) if worst else estimate(j, hist, elapsed)
    rows, t = [dict(j, n=n) for n, j in enumerate(jobs)], now
    for r in rows:
        if r['state'] == 'reserved':
            r['start'], r['end'] = r['changed'], max(now + 1, r['changed'] + length(r, now - r['changed']))
    last = now
    while rows:
        ready, held = startable(rows, t, grouping)
        for r in rows:
            if r['id'] in held:
                r.setdefault('overtaken_at', t)
            if r['id'] in ready:
                r.update(state='reserved', start=t, end=t + length(r))
        t = min(r['end'] for r in rows if r['state'] == 'reserved')
        for r in [r for r in rows if r['state'] == 'reserved' and r['end'] <= t]:
            jobs[r['n']][key + '_start'], jobs[r['n']][key + '_end'] = r['start'], r['end']
            rows.remove(r)
        last = t
    return last


def expiry(j):
    w = j.get('wait')
    return None if w is None else j['created'] + (3600 if w == -1 else w)


def read(path):
    try:
        return int(Path(path).read_text())
    except (OSError, ValueError):
        return None


def cards():
    out = []
    for i, b in enumerate(BDFS):
        dev = f'/sys/bus/pci/devices/0000:{b}:00.0'
        hw = (glob.glob(dev + '/hwmon/hwmon*') or [''])[0]
        v = [read(hw + f'/temp{k}_input') for k in (2, 3)]
        used = read(dev + '/mem_info_vram_used')
        out.append({'id': i, 'junction': v[0] and v[0] // 1000, 'memory': v[1] and v[1] // 1000,
                    'vram_gb': None if used is None else round(used / 2**30, 1)})
    return out


def fans():
    """Set while an agent (or the owner) has taken the fans out of automatic mode."""
    try:
        c = json.loads((Path.home() / '.config/gpuq-hyper.json').read_text())
    except (OSError, ValueError):
        return None
    if c.get('mode', 'auto') == 'auto' or c.get('until') and time.time() >= c['until']:
        return None
    return {'mode': c['mode'], 'until': c.get('until'), 'reason': c.get('reason', '')}


def hyper():
    try:
        return bool(json.loads(HYPER.read_text())['active'])
    except (OSError, ValueError, KeyError):
        return None


def from_journal():
    """Run times of the last 6 hours, so estimates work right after installation."""
    out = subprocess.run(['journalctl', '--since', '-6 hours', '--no-pager', '-o', 'short-unix', '-t', 'systemd'],
                         capture_output=True, text=True, timeout=60).stdout
    names = {j['id']: j for j in broker('ledger')['jobs']}
    begun, hist = {}, []
    for m in re.finditer(r'^(\d+)\.\d+ .*?gpuq-job-(\d)-([0-9a-f]{32})\.service(.*)$', out, re.M):
        t, mask, key = int(m[1]), int(m[2]), m[3]
        if 'Started' in m[0]:
            begun.setdefault(key, t)
        elif key in begun and ('Deactivated' in m[4] or 'Failed with' in m[4]):
            j = names.get(key, {})
            hist.append({'id': key, 'end': t, 'sec': t - begun.pop(key), 'n': bin(mask).count('1'),
                         'cards': [i for i in range(3) if mask >> i & 1], 'purpose': j.get('purpose', ''),
                         'lane': lane(j.get('purpose')), 'desc': j.get('session', ''),
                         'timeout': "'timeout'" in m[4]})
    return hist


def load_history():
    try:
        rows = [json.loads(l) for l in HIST.read_text().splitlines()]
    except OSError:
        rows = []
    known = {r['id'] for r in rows}
    try:
        rows += [h for h in from_journal() if h['id'] not in known]
    except Exception as e:
        print('journal:', e, flush=True)
    rows.sort(key=lambda r: r['end'])
    rows = rows[-500:]
    HIST.parent.mkdir(parents=True, exist_ok=True)
    HIST.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return collections.deque(rows, maxlen=500)


def batch(job):
    """Tests that share one loaded model inside this job (written by gpuq-batch)."""
    try:
        with open(f'/run/user/{os.getuid()}/gpuq-batch/batch.json') as f:
            b = json.load(f)
        if b['job'] == job['id']:
            return [{k: t.get(k) for k in ('desc', 'purpose', 'started', 'ended', 'rc', 'repeat')} for t in b['tests']]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return []


def snapshot(raw, hist, now):
    jobs = raw['jobs']
    end = schedule(jobs, hist, now)
    worst = schedule(jobs, hist, now, worst=True)
    view = []
    for j in jobs:
        x = expiry(j)
        view.append({k: j.get(k) for k in ('id', 'state', 'cards', 'purpose', 'max_sec', 'created', 'changed',
                                           'eta_start', 'eta_end', 'worst_start', 'worst_end')}
                    | {'desc': j.get('session', ''), 'lane': lane(j.get('purpose')), 'expires': x,
                       'moved_up': bool(j.get('moved_up')), 'overtaken': bool(j.get('overtaken_at')),
                       'batch': batch(j) if j['state'] == 'reserved' else [],
                       'at_risk': j['state'] == 'waiting' and x is not None and j['eta_start'] > x})
    view.sort(key=lambda j: j['eta_start'])
    return {'now': now, 'mode': raw['mode'], 'jobs': view, 'clear_at': end, 'worst_clear_at': worst,
            'cards': cards(), 'hyper': hyper(), 'fans': fans(), 'recent': list(hist)[-12:][::-1]}


def sampler():
    global state, beat
    hist, running = load_history(), {}
    while True:
        try:
            now = time.time()
            raw = broker('status')
            live = {j['id']: j for j in raw['jobs'] if j['state'] == 'reserved'}
            for key in set(running) - set(live):
                j = running[key]
                sec = round(now - j['changed'])
                row = {'id': key, 'end': round(now), 'sec': sec, 'n': len(j['cards']), 'cards': j['cards'],
                       'purpose': j.get('purpose', ''), 'lane': lane(j.get('purpose')), 'desc': j.get('session', ''),
                       'timeout': sec >= j.get('max_sec', 1e9)}
                hist.append(row)
                with HIST.open('a') as f:
                    f.write(json.dumps(row) + '\n')
            running = live
            state = snapshot(raw, hist, now)
        except Exception as e:
            print('sample:', repr(e), flush=True)
            state = {**state, 'error': str(e) or repr(e)}
        beat = time.monotonic()
        time.sleep(4)


class Web(BaseHTTPRequestHandler):
    def do_GET(self):
        # Refuse other host names, so a web site cannot read this page through DNS rebinding.
        if self.headers.get('Host') not in (f'127.0.0.1:{PORT}', f'localhost:{PORT}'):
            return self.send_error(403)
        if self.path == '/api':
            body, kind = json.dumps(state).encode(), 'application/json'
        elif self.path == '/':
            body, kind = (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8'
        else:
            return self.send_error(404)
        self.send_response(200)
        for k, v in (('Content-Type', kind), ('Content-Length', str(len(body))), ('Cache-Control', 'no-store'),
                     ('X-Content-Type-Options', 'nosniff'), ('X-Frame-Options', 'SAMEORIGIN')):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    # If the web side ever stops, or sampling dies or hangs, exit so systemd starts a fresh copy.
    web = ThreadingHTTPServer(('127.0.0.1', PORT), Web)
    threads = [threading.Thread(target=f, daemon=True) for f in (sampler, web.serve_forever)]
    for t in threads:
        t.start()
    while all(t.is_alive() for t in threads) and time.monotonic() - beat < 180:
        time.sleep(2)
    os._exit(1)
