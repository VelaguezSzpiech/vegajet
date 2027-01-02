# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-process CPU admission and count-only telemetry for local inference."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

WORKER_PROMPT = 'Choose your own approach to the goal. Question assumptions when evidence warrants it, adapt to setbacks and flag important uncertainty. Respect explicit constraints and the requested output format.'


def capacity(name, info):
    if name == 'nano':
        m = (info.get('data') or [info])[0]
        limit = 4 if str(m.get('profile','')).startswith('fast') else 10
        return max(1,min(limit,int(m.get('lanes') or limit),int(m.get('max_concurrent_requests') or limit)))
    if name == 'hy41':
        return max(1,min(4,int(info.get('slot_width') or info.get('active_slots') or 1)))
    if name == 'qwen4':
        m = info.get('health') or info
        return max(1,min(16,int(m.get('max_concurrent_requests') or 16)))
    return 1


def connect():
    base = Path(os.environ.get('DEV_BULK') or Path.home()/'.local/state')
    root = Path(os.environ.get('SWARM_STATE_DIR') or base/'swarm-work'/('metrics-'+str(os.getuid())))
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    db = sqlite3.connect(root/'admission.sqlite',timeout=10)
    # Every call commits three times. WAL keeps the file consistent without a disk flush per commit, which on a
    # busy disk took longer than the calls and let only one run at a time.
    db.execute('pragma journal_mode=wal')
    db.execute('pragma synchronous=normal')
    db.executescript("""
        create table if not exists jobs(id text primary key, engine text, pid int, birth text,
            queued real, started real, size int, prefix text);
        create table if not exists feedback(engine text primary key, ceiling int, good int, updated real);
        create table if not exists events(at real, engine text, metrics text);
        create index if not exists events_at on events(at);
    """)
    return db


def birth(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except (OSError,IndexError):
        return None


def busy(engine):
    with contextlib.closing(connect()) as db:
        return any(birth(pid)==stamp for pid,stamp in db.execute(
            "select distinct pid,birth from jobs where engine=?",(engine,)))


def select_job(rows, now, cap):
    active = [r for r in rows if r[2] is not None]
    waiting = [r for r in rows if r[2] is None]
    if len(active)>=cap or not waiting:
        return None
    # Bound simultaneous cold starts while older calls are still ingesting input.
    large = 16384
    reading = sum(size>=large and now-start<min(10,size/4000) for _,_,start,size,_ in active)
    prefixes = {r[4] for r in active}
    def rank(r):
        _, queued, _, size, prefix = r
        if now-queued>=5:
            return (0,queued)
        return (1,size>=large,prefix not in prefixes,queued)
    row = min(waiting,key=rank)
    if row[3]>=large and reading>=max(1,cap//3) and now-row[1]<5:
        return None
    return row[0]


def metrics(data, engine, queue, elapsed):
    usage = data.get('usage') if isinstance(data.get('usage'),dict) else {}
    times = data.get('timings') if isinstance(data.get('timings'),dict) else {}
    details = usage.get('prompt_tokens_details') if isinstance(usage.get('prompt_tokens_details'),dict) else {}
    def number(x):
        return x if type(x) in (float,int) and 0<=x<1e18 else None
    p = number(usage.get('prompt_tokens'))
    n = number(usage.get('completion_tokens'))
    c = number(details.get('cached_tokens',usage.get('cached_tokens')))
    pre = number(times.get('prefill_ms',times.get('prompt_ms')))
    dec = number(times.get('decode_ms',times.get('predicted_ms')))
    fresh = p-c if c is not None and p is not None and p>=c else None
    count = number(times.get('predicted_n',times.get('decode_tokens')))
    if engine=='nano' and n and count is None:
        count = n-1
    return dict(queue_ms=round(queue,3),service_ms=round(elapsed,3),prompt_tokens=p,
                generated=n,cached=c,uncached=fresh,prefill_ms=pre,decode_ms=dec,
                decode_tps=count*1000/dec if dec and count is not None else number(times.get('decode_tok_per_s')),
                prefill_tps=fresh*1000/pre if pre and fresh is not None else None,
                paused_ms=number(times.get('paused_ms',times.get('heat_pause_ms'))))


@contextlib.contextmanager
def admission(engine, limit, payload, timeout=1800):
    # Admission only. Hardware safety remains the engine and GPUQ's responsibility.
    for values in sensors().values():
        if ((values['free_mib'] is not None and values['free_mib'] < 300)
                or (values['hbm'] or 0)>=71 or (values['junction'] or 0)>=88):
            limit = max(1,limit//2)
            break
    raw = json.dumps(payload.get('messages',payload.get('prompt','')),ensure_ascii=False,sort_keys=True).encode()
    prefix = hashlib.blake2s(raw[:512],digest_size=12).hexdigest()
    token, pid = uuid.uuid4().hex, os.getpid()
    queued = time.monotonic()
    with contextlib.closing(connect()) as db:
        with db:
            db.execute('insert into jobs values(?,?,?,?,?,null,?,?)',
                       (token,engine,pid,birth(pid),queued,len(raw),prefix))
        result = {}
        started = None
        try:
            while True:
                with db:
                    db.execute('begin immediate')
                    now = time.monotonic()
                    for owner,stamp in db.execute('select distinct pid,birth from jobs where engine=?',(engine,)).fetchall():
                        if birth(owner)!=stamp:
                            db.execute('delete from jobs where pid=? and birth=?',(owner,stamp))
                    feedback = db.execute('select ceiling,good,updated from feedback where engine=?',(engine,)).fetchone()
                    cap = min(limit,feedback[0]) if feedback and 0<=now-feedback[2]<60 else limit
                    rows = db.execute('select id,queued,started,size,prefix from jobs where engine=? order by queued',(engine,)).fetchall()
                    if select_job(rows,now,cap)==token:
                        started = now
                        db.execute('update jobs set started=? where id=?',(now,token))
                        break
                if now-queued>timeout:
                    raise TimeoutError('local swarm admission timed out')
                time.sleep(.025)
            result.update(queue_ms=(started-queued)*1000,cap=cap)
            yield result
        finally:
            with db:
                db.execute('delete from jobs where id=?',(token,))
                if started is not None:
                    now = time.monotonic()
                    stat = metrics(result.get('response',{}),engine,result['queue_ms'],(now-started)*1000)
                    status = result.get('status',0)
                    stat.update(status=status,cap=cap)
                    db.execute('insert into events values(?,?,?)',(time.time(),engine,json.dumps(stat)))
                    db.execute('delete from events where at<?',(time.time()-86400,))
                    old = db.execute('select ceiling,good,updated from feedback where engine=?',(engine,)).fetchone()
                    ceiling,good = old[:2] if old and 0<=now-old[2]<60 else (limit,0)
                    if status in (429,503) or (stat['paused_ms'] or 0)>0.1*stat['service_ms']:
                        ceiling,good = max(1,min(cap,ceiling)-1),0
                    elif status==200:
                        good += 1
                        if good>=max(2,ceiling):
                            ceiling,good = min(limit,ceiling+1),0
                    db.execute('insert or replace into feedback values(?,?,?,?)',(engine,ceiling,good,now))
                    result['metrics'] = stat


def report(seconds=300):
    now = time.time()
    with contextlib.closing(connect()) as db:
        engines = {}
        inflight = {}
        for engine,pid,stamp,started in db.execute('select engine,pid,birth,started from jobs'):
            if birth(pid)==stamp:
                inflight.setdefault(engine,dict(waiting=0,active=0))['waiting' if started is None else 'active'] += 1
        for name,raw in db.execute('select engine,metrics from events where at between ? and ?',(now-seconds,now)):
            engines.setdefault(name,[]).append(json.loads(raw))
    out = {}
    for name,rows in engines.items():
        def mean(key):
            values = [r[key] for r in rows if r.get(key) is not None]
            return round(sum(values)/len(values),3) if values else None
        hits = [r for r in rows if r['uncached'] is not None]
        total = sum(r['prompt_tokens'] for r in hits)
        generated = sum(r['generated'] or 0 for r in rows)
        out[name] = dict(calls=len(rows),window_output_tps=generated/seconds if any(r['generated'] is not None for r in rows) else None,errors=sum(r['status']!=200 for r in rows),
                         queue_ms=mean('queue_ms'),service_ms=mean('service_ms'),
                         mean_decode_tps=mean('decode_tps'),mean_prefill_tps=mean('prefill_tps'),
                         mean_paused_ms=mean('paused_ms'),cache_fraction=sum(r['cached'] for r in hits)/total if total else None,
                         generated=sum(r['generated'] or 0 for r in rows),usage_samples=sum(r['generated'] is not None for r in rows))
    return dict(window_seconds=seconds,engines=out,inflight=inflight,cards=sensors())


def post(engine, info, root, path, payload, headers, limit, timeout):
    import http.client
    routed = os.environ.get('SWARM_USE_ROUTER')=='1'
    if routed:
        root = ('127.0.0.1',int(os.environ.get('SWARM_ROUTER_PORT','8150')))
    gate = contextlib.nullcontext({}) if routed else admission(engine,capacity(engine,info),payload)
    start = time.monotonic()
    with gate as sample:
        with contextlib.closing(http.client.HTTPConnection(*root,timeout=timeout)) as conn:
            conn.request('POST',path,json.dumps(payload,ensure_ascii=False).encode(),headers)
            response = conn.getresponse()
            raw = response.read(limit+1)
            sample['status'] = response.status
            if len(raw)>limit:
                raise ValueError('Unexpected response size')
            if response.status!=200:
                try:
                    reason = json.loads(raw)['error']['message']
                except (KeyError,TypeError,ValueError):
                    reason = response.reason
                raise RuntimeError(f'HTTP {response.status}: {str(reason)[:400]}')
            data = json.loads(raw)
            sample['response'] = data
    if routed:
        queue = response.getheader('X-Swarm-Queue-Ms')
        if queue is not None:
            data['swarm_metrics'] = metrics(data,engine,float(queue),max(0,(time.monotonic()-start)*1000-float(queue)))
    else:
        data['swarm_metrics'] = sample['metrics']
    return data


def sensors():
    cards = {}
    for h in Path('/sys/class/drm').glob('card[0-9]*/device/hwmon/hwmon*'):
        d = h.parent.parent
        if not (d/'gpu_busy_percent').exists():
            continue
        def read(p,scale=1):
            try:
                return int(p.read_text())/scale
            except (OSError,ValueError):
                return None
        total, used = read(d/'mem_info_vram_total'), read(d/'mem_info_vram_used')
        cards[d.resolve().name] = dict(busy=read(d/'gpu_busy_percent'),watts=read(h/'power1_input',1e6),
            junction=read(h/'temp2_input',1000),hbm=read(h/'temp3_input',1000),
            free_mib=(total-used)/2**20 if total and used is not None else None)
    return cards


class Monitor:
    """Integrate observed whole-board power over a workflow, including shared activity."""
    def __init__(self):
        import threading
        self.stop = threading.Event()
        self.start = time.monotonic()
        self.samples = 0
        self.energy = 0
        self.previous = None
        self.peaks = {}
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def sample(self):
        cards = sensors()
        now = time.monotonic()
        self.samples += 1
        for device,values in cards.items():
            peak = self.peaks.setdefault(device,{})
            for name,value in values.items():
                if value is not None:
                    combine = min if name=='free_mib' else max
                    peak[name] = combine(value,peak.get(name,value))
        if not cards or any(v['watts'] is None for v in cards.values()):
            self.energy = None
        elif self.energy is not None:
            watts = sum(v['watts'] for v in cards.values())
            if self.previous:
                t,w = self.previous
                self.energy += (watts+w)*(now-t)/2
            self.previous = now,watts

    def run(self):
        self.sample()
        while not self.stop.wait(1):
            self.sample()

    def finish(self, verified=None):
        self.stop.set()
        self.thread.join()
        self.sample()
        seconds = time.monotonic()-self.start
        return dict(seconds=seconds,verified=verified,
                    verified_per_board_hour=verified*3600/(seconds*len(self.peaks)) if verified is not None and self.peaks else None,
                    verified_per_min=verified*60/seconds if verified is not None else None,
                    board_joules=self.energy,board_joules_per_verified=self.energy/verified if verified and self.energy is not None else None,
                    samples=self.samples,peaks_and_min_free_mib=self.peaks)


def grouped_prompt(head,items,indices):
    rows = [dict(id=i,item=items[i]) for i in indices]
    return (head+'\nProcess each item independently. Return only a JSON array, one object per input '
            'in input order, with exactly "id" (the supplied integer) and "answer" (the result '
            'string without answer tags).\n'+json.dumps(rows,ensure_ascii=False))


def grouped_answers(text,indices):
    def unique(pairs):
        if len(set(k for k,_ in pairs)) != len(pairs):
            raise ValueError('duplicate key')
        return dict(pairs)
    try:
        rows = json.loads(text or '',object_pairs_hook=unique)
    except (ValueError,RecursionError):
        return None
    if not isinstance(rows,list) or len(rows)!=len(indices):
        return None
    answers = {}
    for i,r in zip(indices,rows):
        if (not isinstance(r,dict) or set(r)!={'id','answer'} or type(r['id']) is not int
                or r['id']!=i or not isinstance(r['answer'],str) or not r['answer'].strip()):
            return None
        answers[i] = r['answer'].rstrip()+'\n'
    return answers


def batch_trial(head,items,indices,size,call,pool,baseline,single_seconds,verify):
    """Compare exact answers against 50 independently checked first passes."""
    if len(indices)!=50 or any(not baseline[str(i)]['ok'] or baseline[str(i)]['tries']!=1 for i in indices):
        return dict(enabled=False,reason='need 50 verified first passes')
    groups = [indices[i:i+size] for i in range(0,len(indices),size)]
    start = time.monotonic()
    def compare(group):
        answers = grouped_answers(call(grouped_prompt(head,items,group)),group)
        return sum(answers[i]==baseline[str(i)]['answer'] and verify(i,answers[i]) for i in group) if answers else 0
    matches = sum(pool.map(compare,groups))
    seconds = time.monotonic()-start
    return dict(enabled=matches==50 and seconds<single_seconds,matched=matches,
                single_seconds=single_seconds,batch_seconds=seconds,size=size)
