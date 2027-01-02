#!/usr/bin/env python3
"""live_test.py [port]: real requests against the running live server. Prints one line each."""
import json, sys, time, glob, urllib.request
B = f'http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 8080}'
W = '/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w22_final/'
TF = [glob.glob(f'/sys/bus/pci/devices/0000:{b}:00.0/hwmon/hwmon*/temp{i}_input')[0] for b in ('0c', '45', '48') for i in (2, 3)]
temp = lambda: [int(open(f).read()) // 1000 for f in TF]
def chat(name, msgs, n=300, path='/v1/chat/completions', show=160, **kw):
    while max(temp()[1::2]) > 54: time.sleep(.5)
    q = dict(model='ds41', max_tokens=n, temperature=0, stream=True, stream_options=dict(include_usage=True), **kw)
    q.update(messages=msgs) if path.endswith('chat/completions') else q.update(prompt=msgs)
    r = urllib.request.Request(B + path, json.dumps(q).encode(), {'Content-Type': 'application/json'}); t0 = time.monotonic(); first = last = None; txt = think = ''; u = {}; fin = None; tools = []; chunks = 0
    try:
        with urllib.request.urlopen(r, timeout=300) as f:
            for l in f:
                l = l.decode().strip()
                if not l.startswith('data: ') or l == 'data: [DONE]': continue
                d = json.loads(l[6:]); u = d.get('usage') or u
                for c in d.get('choices', []):
                    x = c.get('delta') or {}; a = x.get('content') or c.get('text') or ''; b = x.get('reasoning_content') or ''
                    tools += x.get('tool_calls') or []; fin = c.get('finish_reason') or fin
                    if a or b: last = time.monotonic(); first = first or last; chunks += 1
                    txt += a; think += b
    except Exception as e:
        print(f'FAIL {name}: {e!r} {getattr(e, "read", lambda: b"")()[:300]}', flush=True); return ''
    k = u.get('completion_tokens') or 0; dt = (last - first) if first else 0
    print(f"{name}: prompt {u.get('prompt_tokens')} new {k} first {((first or time.monotonic()) - t0):.2f} s, {((k - 1) / dt if dt else 0):.1f} tok/s, finish {fin}, thinking {len(think)} chars, junction/mem {temp()}"
          + (f' tools {json.dumps(tools)[:300]}' if tools else '') + f"\n    {(txt or think)[:show]!r}", flush=True)
    return txt
known = {j['name']: bytes.fromhex(j['finish_hex']).decode(errors='replace') for j in map(json.loads, open(W + 'live/final_wide_check/results.jsonl')) if j.get('finish_hex')}
F = {q['name']: q['prompt'] for q in json.load(open(W + 'final.json'))}
U = lambda s: [dict(role='user', content=s)]
if __name__ == '__main__':
    print(json.load(urllib.request.urlopen(B + '/v1/models'))['data'][0]); chat('warm', U('Say hello.'), 16)
    for g in ('prose_sleep', 'code_csv', 'code_sql'):
        t = chat(g, U(F[g]), 300); k = known.get(g + '_policy', ''); same = 0
        while same < min(len(t), len(k)) and t[same] == k[same]: same += 1
        print(f'    against the final test: {"IDENTICAL" if t == k else f"differs at {same} of {len(k)}"}')
    a = chat('think', U('A train leaves at 14:35 and arrives at 17:10. It stops for 12 minutes on the way. How long was it moving?'), 600)
    chat('german turn 1', U('Erkläre in drei Sätzen, warum der Himmel blau ist.'), 500); m = U('Give me three names for a cat.')
    b = chat('turn 1', m, 400); chat('turn 2', m + [dict(role='assistant', content=b)] + U('Which one is the shortest?'), 400)
    doc = open(W + 'merge/work/CHANGELOG.md').read(); L = 'The project code word is HARBOUR-42.\n'
    for size in (6000, 36000): 
        s = doc[:size // 2] + '\n' + L + doc[size // 2:size]
        for k in ('new', 'again'): chat(f'{size} characters, {k}', U(s + '\n\nWhat is the project code word? Answer with the word only.'), 300)
    chat('tool', U('What is the weather in Berlin right now?'), 400, tools=[dict(type='function', function=dict(name='get_weather', description='Current weather of a city', parameters=dict(type='object', properties=dict(city=dict(type='string')), required=['city'])))])
