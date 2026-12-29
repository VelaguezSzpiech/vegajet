#!/usr/bin/env python3
"""live_test.py [PORT]: real requests against the running live server (needs at least 4 chats). About two minutes. Ends with PASS or FAIL."""
import json, sys, threading, time, urllib.error, urllib.request
B = f'http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 8090}'; bad = 0
def check(ok, what):
    global bad
    print(('ok    ' if ok else 'WRONG ') + what, flush=True); bad += not ok
def post(path, q, timeout=280):
    return urllib.request.urlopen(urllib.request.Request(B + path, json.dumps(q).encode(), {'Content-Type': 'application/json'}), timeout=timeout)
def chat(msgs, n=300, **kw):
    if isinstance(msgs, str): msgs = [dict(role='user', content=msgs)]
    t0 = time.monotonic(); first = last = None; r = dict(text='', think='', tools=[], fin=None, usage={})
    with post('/v1/chat/completions', dict(model='qwen4-35b-a3b', messages=msgs, max_tokens=n, temperature=0, stream=True, stream_options=dict(include_usage=True), **kw)) as f:
        for l in f:
            if not l.startswith(b'data: ') or b'[DONE]' in l: continue
            d = json.loads(l[6:]); r['usage'] = d.get('usage') or r['usage']
            for c in d.get('choices', []):
                x = c.get('delta') or {}; a, b = x.get('content') or '', x.get('reasoning_content') or ''
                if a or b or x.get('tool_calls'): last = time.monotonic(); first = first or last
                r['text'] += a; r['think'] += b; r['tools'] += x.get('tool_calls') or []; r['fin'] = c.get('finish_reason') or r['fin']
    k = r['usage'].get('completion_tokens') or 0; r['first'] = (first or time.monotonic()) - t0; r['k'] = k; r['speed'] = (k - 1) / (last - first) if first and last > first else 0
    return r
def show(name, r): print(f"      {name}: prompt {r['usage'].get('prompt_tokens')}, first text {r['first']:.2f} s, {r['k']} tokens at {r['speed']:.0f} tok/s, finish {r['fin']}, thinking {len(r['think'])} characters: {(r['text'] or r['think'])[:110]!r}", flush=True)

model = json.load(urllib.request.urlopen(B + '/v1/models'))['data'][0]; CTX = model.get('context_length') or 32768
check(model['id'] == 'qwen4-35b-a3b', 'model list')
check(b'<html' in urllib.request.urlopen(B + '/').read().lower(), 'chat page')
Q = ['Explain in about 150 words how a heat pump works.', 'Write a Python function that parses an ISO date without libraries.', 'Erkläre in drei Sätzen, warum der Himmel blau ist.', 'What are three differences between TCP and UDP?']
one = [chat(q) for q in Q]
for q, r in zip(Q, one): show(q[:30], r)
check(all(r['k'] > 20 for r in one), 'four chats one after the other')
many = [None] * 4
def run(i): many[i] = chat(Q[i])
th = [threading.Thread(target=run, args=(i,)) for i in range(4)]; t = time.monotonic(); [x.start() for x in th]; [x.join() for x in th]; t = time.monotonic() - t
check(all(b and (a['text'], a['think']) == (b['text'], b['think']) for a, b in zip(one, many)), f"four at once give the same texts, {sum(r['k'] for r in many if r) / t:.0f} tok/s in all")
r = chat('A train leaves at 14:35 and arrives at 17:10. It stops for 12 minutes on the way. How long was it moving?', 3000); show('train', r)
check(r['fin'] == 'stop' and ('143' in r['text'] or '2 hours' in r['text']), 'answer after thinking')
h = [dict(role='user', content='My cat is called Mimi. Remember that.')]; r = chat(h, 1500); h += [dict(role='assistant', content=r['text']), dict(role='user', content='What is my cat called?')]
r = chat(h, 1500); show('second turn', r); check('Mimi' in r['text'], 'second turn knows the first')
W = 'The harbour log of day {} lists {} boats, {} crates of fish and a wind from the north. '; n = 0; doc = ''
while len(doc) < 98000:
    n += 1; doc += W.format(n, n * 7 % 31, n * 13 % 97)
    if n == 500: doc += 'The code word of the harbour is WALRUS-42. '
long = doc + '\n\nWhat is the code word of the harbour? Answer with the code word only.'
for name in ('long prompt', 'long prompt again'):
    r = chat(long, 1500); show(name, r); check('WALRUS-42' in r['text'], name)
check(r['usage'].get('prompt_tokens', 0) > 20000 and r['first'] < 2, 'long prompt came from the cache')
tool = [dict(type='function', function=dict(name='get_weather', description='Current weather of a city', parameters=dict(type='object', properties=dict(city=dict(type='string')), required=['city'])))]
r = chat('What is the weather in Berlin right now?', 1500, tools=tool); show('tool', r)
check(r['fin'] == 'tool_calls' and 'Berlin' in json.dumps(r['tools']), 'tool call')
try: post('/v1/chat/completions', dict(model='x', messages=[dict(role='user', content=doc * (3 * -(-CTX // 32768)))], max_tokens=10)).read(); check(False, 'a prompt that is too long is refused')
except urllib.error.HTTPError as e: check(400 <= e.code < 500, f'a prompt that is too long is refused ({e.code})')
with post('/v1/chat/completions', dict(model='x', messages=[dict(role='user', content='Count to 500.')], max_tokens=2000, stream=True)) as f: [f.readline() for _ in range(20)]
r = chat(Q[0]); check((r['text'], r['think']) == (one[0]['text'], one[0]['think']), 'the server goes on after a client has left')
with post('/v1/messages', dict(model='qwen4-35b-a3b', max_tokens=1500, messages=[dict(role='user', content=Q[3])])) as f: m = json.load(f)
check(m['type'] == 'message' and any(b['type'] == 'text' and len(b['text']) > 40 for b in m['content']), 'Anthropic style')
with post('/v1/messages', dict(model='qwen4-35b-a3b', max_tokens=1500, stream=True, messages=[dict(role='user', content=Q[3])])) as f: ev = f.read().decode()
check('event: message_start' in ev and 'event: content_block_delta' in ev and 'event: message_stop' in ev, 'Anthropic style streamed')
with post('/v1/messages', dict(model='qwen4-35b-a3b', max_tokens=1500, messages=[dict(role='user', content='What is the weather in Berlin right now?')],
          tools=[dict(name='get_weather', description='Current weather of a city', input_schema=tool[0]['function']['parameters'])])) as f: m = json.load(f)
check(m['stop_reason'] == 'tool_use' and any(b['type'] == 'tool_use' and b['input'].get('city') == 'Berlin' for b in m['content']), 'Anthropic style tool call')
with post('/v1/completions', dict(model='qwen4-35b-a3b', prompt='The capital of France is', max_tokens=20)) as f: m = json.load(f)
check('Paris' in m['choices'][0]['text'], 'plain completion')
print('PASS' if not bad else f'FAIL: {bad}'); sys.exit(bad > 0)
