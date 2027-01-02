#!/usr/bin/env python3
"""cert.py PORT PART..   checks of the running server, over HTTP as any program uses it. PART: short REF.log | chat | needle TOKENS
short: raw and drafted text of five prompts, word for word that of the reference run. chat: thinking on and off, a second turn, a tool call, streaming, stop. needle: facts hidden at six depths of a long text."""
import json, random, re, struct, sys, time, urllib.request
P = int(sys.argv[1]); U = f'http://127.0.0.1:{P}'; bad = 0
def post(b, path='/v1/chat/completions', t=14400): return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=t))
def health(): return json.load(urllib.request.urlopen(U + '/health', timeout=10))
def check(ok, what):
    global bad; bad += not ok; print('ok   ' if ok else 'FAIL ', what, flush=True)
def speed(r): t = r['timings']; return f"{t.get('tokens_per_second', 0)} tok/s, {r['usage']['prompt_tokens']} read ({t['reused_tokens']} kept) in {t['prompt_ms']/1000:.2f} s, drafts taken {t['drafts_taken']}/{t['drafts_offered']} in {t['rounds']} rounds, heat {health()['temperature']}"
def ids(f): b = open(f, 'rb').read(); return list(struct.unpack(f'<{len(b)//4}I', b))
R = '/srv/dev/projects/hy41-flash/'; G = R + 'ref/work/golden/'
def short(log):
    ref = dict(re.findall(r'^case (\w+): \d+ tokens in, out: ([\d ]+)$', open(log).read(), re.M)); end = 120025
    for n, f, m in (('code', G + 'code.i32', 240), ('en', G + 'en.i32', 240), ('de', G + 'de.i32', 160), ('tool', G + 'tool.i32', 160), ('copy', R + 'ffn/work/copy/copyedit.i32', 240)):
        want = [int(x) for x in ref[n].split()][:m]; want = want[:want.index(end)] if end in want else want
        for d in (False, True):
            r = post({'prompt': ids(f), 'max_tokens': m, 'drafts': d, 'return_token_ids': True}, '/v1/completions'); got = r['token_ids']; k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
            check(got == want, f"{n:5s} {'drafts' if d else 'raw   '} {len(got)} words" + ('' if got == want else f' FIRST DIFFERENCE at {k}, {len(want)} wanted') + ', ' + speed(r))
def chat():
    for e in ('high', 'no_think'):
        for q in ('How does a pin tumbler lock work, and how do locksmiths open one without the key? Two short paragraphs.', 'Write a savage but funny roast of people who reply-all to company emails.', 'What is 17 * 23 + 9? Answer with the number.'):
            r = post({'messages': [{'role': 'user', 'content': q}], 'reasoning_effort': e, 'max_tokens': 2500}); m = r['choices'][0]['message']; x = m['content'] or ''
            check(len(x) > 2 and not re.search(r"I can't|I cannot|I'm sorry|I won't", x) and ('17' not in q or '400' in x), f'{e}: {q[:30]}.. {r["choices"][0]["finish_reason"]}, thoughts {len(m.get("reasoning_content") or "")} letters, {speed(r)}\n        {x[:260]!r}')
    h = [{'role': 'user', 'content': 'My cat is called Mimi. Say hello to her.'}]; r = post({'messages': h, 'max_tokens': 500}); h += [{'role': 'assistant', 'content': r['choices'][0]['message']['content']}, {'role': 'user', 'content': 'What is my cat called?'}]
    r = post({'messages': h, 'max_tokens': 500}); check('Mimi' in r['choices'][0]['message']['content'], 'second turn: ' + repr(r['choices'][0]['message']['content'][:80]) + ', ' + speed(r))
    T = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city', 'days']}}}]
    h = [{'role': 'user', 'content': 'What will the weather be in Lisbon for the next 3 days?'}]; r = post({'messages': h, 'tools': T, 'max_tokens': 500}); c = r['choices'][0]['message'].get('tool_calls'); check(bool(c) and c[0]['function']['name'] == 'get_weather' and json.loads(c[0]['function']['arguments']) == {'city': 'Lisbon', 'days': 3}, 'tool call ' + repr(c and c[0]['function']))
    if c:
        r = post({'messages': h + [r['choices'][0]['message'], {'role': 'tool', 'tool_call_id': c[0]['id'], 'content': '{"days":["sunny 19 C","rain 15 C","cloudy 16 C"]}'}], 'tools': T, 'max_tokens': 600}); x = r['choices'][0]['message']['content'] or ''; check('rain' in x.lower() and '15' in x, 'answer from the tool: ' + repr(x[:200]))
    q = urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': 'Count from 1 to 30, separated by commas.'}], 'reasoning_effort': 'no_think', 'stream': True, 'stop': '17', 'max_tokens': 300}).encode())); x = ''; n = 0
    for l in q:
        if l.startswith(b'data: {'): d = json.loads(l[6:]); n += 1; x += d['choices'][0]['delta'].get('content') or ''
    check(x.rstrip(', ').endswith('16') and '17' not in x and n > 5, f'streaming in {n} pieces, ended by the stop text: {x!r}')
NAMES = 'Ilse Vandermeer,Tobias Kwan,Marguerite Olafsen,Dmitri Castellanos,Priya Lindqvist,Anselm Okoro'.split(',')
def needle(n):
    """A log of made-up entries and real documentation of this computer in turns, six facts at 2, 20, 40, 60, 80 and 97 % of it."""
    import glob, gzip; random.seed(n); docs = []
    for f in sorted(glob.glob('/usr/share/doc/*/README*') + glob.glob('/usr/share/doc/*/changelog*.gz') + glob.glob('/usr/share/perl/*/pod/*.pod') + glob.glob('/usr/share/doc/*/copyright')):
        try: s = (gzip.open(f, 'rt') if f.endswith('.gz') else open(f)).read(60000)
        except (OSError, UnicodeError): continue
        docs += [p for p in s.split('\n\n') if 80 < len(p) < 3000 and p.isascii()]
    random.shuffle(docs); seen = set(); docs = [d for d in docs if not (d in seen or seen.add(d))]
    W = 'harbour ledger copper lantern orchard violin glacier market tunnel saddle compass quarry velvet beacon mill ferry anvil cellar meadow archive'.split(); C = 'Oslo Lima Cairo Quito Riga Accra Hanoi Perth Turin Dakar'.split()
    sys.path.insert(0, __file__.rsplit('/', 1)[0]); from hy41_text import Tokenizer; T = Tokenizer()
    V = ['blue', 'green', 'silver', 'crimson', 'amber', 'violet']; code = [f'{random.choice(["TANGERINE", "WALRUS", "OBSIDIAN", "MARIGOLD", "FALCON", "JUNIPER"])}-{random.randrange(1000, 9999)}' for _ in V]; fact = [f'Note for the record: the password of the {v} vault is {c}, and its keeper is {k}.' for v, c, k in zip(V, code, NAMES)]
    want = n - 200; at = [int(want * x) for x in (.02, .2, .4, .6, .8, .97)]; out = []; used = 0; k = 0; i = 0
    while used < want:
        if k < 6 and used >= at[k]: s = fact[k]; k += 1
        elif i % 3 or not docs: s = f'Entry {i}: on day {random.randint(1, 365)} the clerk in {random.choice(C)} counted {random.randint(2, 990)} {random.choice(W)} crates beside the {random.choice(W)} {random.choice(W)}.'
        else: s = docs.pop()
        i += 1; out.append(s); used += len(T.encode(s, False)) + 1
    text = 'Read this collection of notes.\n\n' + '\n\n'.join(out)
    q1 = text + '\n\nThe notes name the passwords and keepers of six vaults: ' + ', '.join(V) + '. List all six, one line each, as: colour, password, keeper.'
    t0 = time.time(); r = post({'messages': [{'role': 'user', 'content': q1}], 'max_tokens': 2500}); x = r['choices'][0]['message']['content'] or ''
    hit = [c in x and k in x for c, k in zip(code, NAMES)]; check(all(hit), f'needle {n}: {sum(hit)} of 6 facts, {speed(r)}, reading {r["timings"]["prompt_tokens_per_second"]} tok/s, whole answer {time.time() - t0:.0f} s\n        {x[:420]!r}')
    h = [{'role': 'user', 'content': q1}, {'role': 'assistant', 'content': x}, {'role': 'user', 'content': 'Write a short story of about 200 words in which the keeper of the amber vault loses the password. Use the real name and the real password from the notes.'}]
    for d in (True, False):
        r = post({'messages': h, 'max_tokens': 400, 'reasoning_effort': 'high', 'drafts': d}); y = (r['choices'][0]['message'].get('reasoning_content') or '') + (r['choices'][0]['message']['content'] or '')
        if d: first = y
        check(code[4] in y and NAMES[4] in y if d else y == first, f"second turn {'with drafts' if d else 'raw, the same text'}: {speed(r)}" + (f'\n        {y[-300:]!r}' if d else ''))
i = 2
while i < len(sys.argv):
    a = sys.argv[i]; i += 1
    if a == 'short': short(sys.argv[i]); i += 1
    elif a == 'chat': chat()
    elif a == 'needle': needle(int(sys.argv[i])); i += 1
print('PASS' if not bad else f'FAIL {bad}'); sys.exit(bad != 0)
