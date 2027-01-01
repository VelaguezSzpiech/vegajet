"""live_try.py PORT   requests against the server on the CPU stand-in: flow, reuse, cancel, errors"""
import json, sys, time, urllib.request, urllib.error, http.client
P = int(sys.argv[1]); U = f'http://127.0.0.1:{P}'
def post(b, path='/v1/chat/completions'):
    try: return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=200))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
for _ in range(200):
    try: h = json.load(urllib.request.urlopen(U + '/health')); break
    except Exception: time.sleep(1)
print(h)
long = 'The harbour log says that nothing happened today. ' * 700
r = post({'messages': [{'role': 'user', 'content': 'Hello!'}], 'max_tokens': 9}); print(r['choices'], r['usage'], r['timings'])
r2 = post({'messages': [{'role': 'user', 'content': 'Hello!'}, {'role': 'assistant', 'content': '!!!!!!!!!'}, {'role': 'user', 'content': 'Again'}], 'max_tokens': 6}); print(r2['usage'], r2['timings'])
r3 = post({'messages': [{'role': 'user', 'content': long}], 'max_tokens': 700}); print(r3['usage'], r3['timings'])
r4 = post({'messages': [{'role': 'user', 'content': long}, {'role': 'assistant', 'content': 'x'}, {'role': 'user', 'content': 'And now?'}], 'max_tokens': 5}); print(r4['usage'], r4['timings'])
r5 = post({'messages': [{'role': 'user', 'content': long}, {'role': 'assistant', 'content': 'x'}, {'role': 'user', 'content': 'And now? ' + long[:9000]}], 'max_tokens': 5}); print(r5['usage'], r5['timings'])
q = 'Y' + long + long[:9900]; r6 = post({'messages': [{'role': 'user', 'content': q}], 'max_tokens': 900}); print(r6['usage'], r6['timings'])      # over 8192 and back
r7 = post({'messages': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': 'x'}, {'role': 'user', 'content': 'And now?'}], 'max_tokens': 900}); print(r7['usage'], r7['timings'])
c = http.client.HTTPConnection('127.0.0.1', P); c.request('POST', '/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': 'Z' + long * 3}], 'stream': True, 'max_tokens': 50})); q = c.getresponse(); print(q.status, q.read(200)); time.sleep(1); c.close(); q.close(); time.sleep(3)
print(post({'messages': []}), post({'prompt': 'x' * 10, 'max_tokens': 3}, '/v1/completions'))
print(json.load(urllib.request.urlopen(U + '/health')))
