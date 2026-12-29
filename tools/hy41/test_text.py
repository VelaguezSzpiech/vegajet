"""test_text.py GOLDEN_DIR   tokenizer and template against Tencent's, and the parser."""
import json, random, sys, time
from hy41_text import Chat, Parser, Tokenizer
G = sys.argv[1]; bad = 0; t0 = time.time(); T = Tokenizer(); C = Chat(); print('loaded in %.1f s' % (time.time() - t0))
for l in open(G + '/golden_tokens.jsonl'):
    j = json.loads(l)
    if T.encode(j['text']) != j['ids']: bad += 1; print('FAIL tokens', repr(j['text'][:60]))
for l in open(G + '/golden_prompts.jsonl'):
    j = json.loads(l); k = dict(j['kwargs']); effort = k.pop('reasoning_effort', 'high')
    if not j['add_generation_prompt']: continue
    try: p = C.render(j['messages'], j['tools'], effort, **k)
    except Exception as e: p = repr(e)
    if p != j['prompt']: bad += 1; print('FAIL prompt', j['name'], p[:200])
    elif T.encode(p) != j['ids']: bad += 1; print('FAIL ids', j['name'])
X = ':opensource'; tools = [{'type': 'function', 'function': {'name': 'w', 'parameters': {'properties': {'city': {'type': 'string'}, 'n': {'type': 'integer'}}}}}]
s = f'Grüße 🙂 denke</think{X}>Antwort 稀疏 🙂<tool_calls{X}><tool_call{X}>w<arg_key{X}>city</arg_key{X}><arg_value{X}>12</arg_value{X}><arg_key{X}>n</arg_key{X}><arg_value{X}>3</arg_value{X}></tool_call{X}><tool_call{X}>w</tool_call{X}></tool_calls{X}>'
P = Parser(T, True, tools); out = [x for i in T.encode(s) for x in P.feed(i)] + P.end(); text = {k: ''.join(v for a, v in out if a == k) for k in ('reasoning', 'content')}; calls = [v['function'] for a, v in out if a == 'tool']
if text != {'reasoning': 'Grüße 🙂 denke', 'content': 'Antwort 稀疏 🙂'} or calls != [{'name': 'w', 'arguments': '{"city": "12", "n": 3}'}, {'name': 'w', 'arguments': '{}'}]: bad += 1; print('FAIL parser', text, calls)
r = random.Random(3); big = ' '.join(r.choice(['harbour', 'Straße', 'x_%d' % r.randrange(9999), '稀疏', '\n\n', 'the', 'of', '3.14']) for _ in range(200000)); t0 = time.time(); n = len(T.encode(big)); print('%d tokens in %.1f s' % (n, time.time() - t0))
print('PASS' if not bad else 'FAIL %d' % bad); sys.exit(bad != 0)
