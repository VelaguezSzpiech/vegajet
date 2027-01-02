#!/usr/bin/env python3
"""HTTP checks of the live Qwen4 server.
  check.py PORT exact GROUPS    the 118K prompts of the certified run, GROUPS at once (e.g. 1,4,8,16,30), text against ex/ref_N
  check.py PORT talk OUT.json   6 chats of ~10K tokens, 3 turns (turn 3 all at once); writes the texts
  check.py PORT long OUT.json   two different 118K chats, then each goes on; writes the texts
  check.py diff REF.json NEW.json
"""
import json, os, sys, threading, time, urllib.request
D = os.path.dirname(os.path.abspath(__file__)) + '/ex/'
SYSTEM = 'You are a software engineering sub-agent. Work alone, be precise, and finish your task completely.'
def read(name): return open(D + name, 'rb').read().decode('utf-8', 'replace')

def chat(port, msgs, n, timeout=1800):
    q = dict(model='qwen4-35b-a3b', messages=msgs, max_tokens=n, temperature=0, stream=True, stream_options=dict(include_usage=True))
    r = dict(think='', text='', fin=None, usage={}, t0=time.monotonic(), first=None, last=None)
    with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(q).encode(), {'Content-Type': 'application/json'}), timeout=timeout) as f:
        for l in f:
            if not l.startswith(b'data: ') or b'[DONE]' in l: continue
            d = json.loads(l[6:]); r['usage'] = d.get('usage') or r['usage']
            for c in d.get('choices', []):
                x = c.get('delta') or {}; a, b = x.get('content') or '', x.get('reasoning_content') or ''
                if a or b: r['last'] = time.monotonic(); r['first'] = r['first'] or r['last']
                r['text'] += a; r['think'] += b; r['fin'] = c.get('finish_reason') or r['fin']
    return r

def together(port, jobs):
    out = [None] * len(jobs); err = [None] * len(jobs)
    def run(i):
        try: out[i] = chat(port, *jobs[i])
        except Exception as e: err[i] = repr(e)
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]; [t.start() for t in th]; [t.join() for t in th]
    for i, e in enumerate(err):
        if e: print(f'ERROR request {i}: {e}', flush=True)
    return out

def speed(rs):
    k = [r['usage'].get('completion_tokens', 0) for r in rs]; first = min(r['first'] for r in rs); last = max(r['last'] for r in rs)
    each = [(k[i] - 1) / (r['last'] - r['first']) for i, r in enumerate(rs) if r['last'] > r['first']]
    common = max(r['first'] for r in rs)
    return f"each {sum(each) / len(each):.1f} (slowest {min(each):.1f}) tok/s, together {sum(k) / (last - first):.0f} tok/s, all started after {common - min(r['t0'] for r in rs):.1f} s"

def exact(port, groups):
    bad = compared = 0
    for g in groups:
        jobs = [([dict(role='system', content=SYSTEM), dict(role='user', content=read(f'user_{i}'))], int(read(f'n_{i}'))) for i in range(g)]
        rs = together(port, jobs)
        d = 0
        for i, r in enumerate(rs):
            if r is None: d += 1; continue
            ref = read(f'ref_{i}'); think, _, text = ref.partition('</think>')
            compared += r['usage'].get('completion_tokens', 0)
            if (r['think'].strip(), r['text'].strip()) != (think.strip(), text.strip()):
                d += 1
                a, b = think.strip() + '\x00' + text.strip(), r['think'].strip() + '\x00' + r['text'].strip()
                at = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                print(f'  chat {i} differs at character {at} of {len(a)} / {len(b)}: {a[at - 40:at + 40]!r} | {b[at - 40:at + 40]!r}', flush=True)
        bad += d
        ok = [r for r in rs if r]
        print(f"EXACT {g} at once: {d} differ, prompt {ok[0]['usage'].get('prompt_tokens')}, {speed(ok)}", flush=True)
    print(f'EXACT total: {compared} tokens compared, {bad} chats differ', flush=True)
    return bad

def doc(k, chars):
    body = read('user_%d' % (k % 8))
    return f'Document {k}.\n' + body[1000 + 3000 * k:1000 + 3000 * k + chars]

ASK = ['Summarise the three most important functions in this document.', 'Which of them is the riskiest to change, and why?', 'Write a short test for it.']
N = 200
def msgs(k, answers, chars):
    m = [dict(role='system', content=SYSTEM), dict(role='user', content=doc(k, chars) + '\n\n' + ASK[0])]
    for t, a in enumerate(answers): m += [dict(role='assistant', content=a), dict(role='user', content=ASK[t + 1])]
    return m

def talk(port, out):
    got = {k: [] for k in range(6)}
    def one(k, r, label):
        got[k].append([r['think'], r['text']])
        print(f"{label} chat {k}: prompt {r['usage'].get('prompt_tokens')}, first text after {r['first'] - r['t0']:.2f} s", flush=True)
    for turn in (0, 1):
        for k in range(6):
            one(k, chat(port, msgs(k, [a[1] for a in got[k]], 30000), N), f'turn {turn + 1}')
    for k, r in enumerate(together(port, [(msgs(k, [a[1] for a in got[k]], 30000), N) for k in range(6)])): one(k, r, 'turn 3 (together)')
    json.dump(got, open(out, 'w'))

def long(port, out):
    got = {}
    for k in (0, 1):
        r = chat(port, msgs(k, [], 600000) if k == 0 else msgs(1, [], 600000), N)
        got[k] = [[r['think'], r['text']]]; print(f"long chat {k} turn 1: prompt {r['usage'].get('prompt_tokens')}, first text after {r['first'] - r['t0']:.2f} s", flush=True)
    time.sleep(8)
    for k in (0, 1):
        r = chat(port, msgs(k, [got[k][0][1]], 600000), N)
        got[k].append([r['think'], r['text']]); print(f"long chat {k} turn 2: prompt {r['usage'].get('prompt_tokens')}, first text after {r['first'] - r['t0']:.2f} s", flush=True)
    json.dump(got, open(out, 'w'))

def diff(a, b):
    x, y = json.load(open(a)), json.load(open(b)); bad = sum(t != u for k in x for t, u in zip(x[k], y[k])) + sum(len(x[k]) != len(y[k]) for k in x)
    print(f"DIFF {os.path.basename(a)} {os.path.basename(b)}: {sum(len(v) for v in x.values())} answers, {bad} differ", flush=True)
    return bad

if sys.argv[1] == 'diff': sys.exit(diff(sys.argv[2], sys.argv[3]) > 0)
port, what, arg = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if what == 'exact': sys.exit(exact(port, [int(g) for g in arg.split(',')]) > 0)
{'talk': talk, 'long': long}[what](port, arg)
