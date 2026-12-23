#!/usr/bin/env python3
"""Eval50: deterministic pass@1 smoke test. Original tasks unless --bench-dir is supplied."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import sys
import sysconfig
import tempfile
from urllib.parse import urlsplit

from eval50_tasks import suite

WORK = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8080/v1/chat/completions'
LABELS = {'D':'Recipe D', 'E':'Recipe E', 'GIGA':'GIGA'}
LIMITS = {'Python':384, 'Math':128, 'JSON':192, 'DSML':256}
MAX_RESPONSE = 1 << 20


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def loads(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=lambda _: check(False, 'invalid JSON number'))


def request(task, model, bench, caps):
    domain = task['domain']
    schemas = compact([t['function'] for t in task.get('tools', [])])
    directive = {
        'Python':'Return only a complete Python 3 program using stdin and stdout, no explanations. Standard library only.',
        'Math':'Return only the exact answer as one integer or fraction p/q. No units or explanation.',
        'JSON':'Only return a JSON array of {"name":string,"arguments":object} calls. No prose. Available functions: '+schemas,
        'DSML':('Use the available functions. Return only tool calls, no prose.' if not bench else
                'Return only a DSML block. Format: <｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n'
                '<｜DSML｜ parameter name="KEY" string="true">VALUE</｜DSML｜ parameter>\n'
                '</｜DSML｜ invoke>\n</｜DSML｜ calls>\nRepeat invoke and parameter as needed; string="false" for non-string JSON. Functions: '+schemas),
    }[domain]
    prompt = directive+'\n'+task['prompt']
    if bench:
        return dict(cmd='eval', s3='text', sweep=1, n=caps[domain], prompt=prompt)
    data = dict(model=model, messages=[dict(role='user', content=prompt)], temperature=0,
                seed=1214, max_tokens=caps[domain], stream=False)
    if domain=='DSML':
        data.update(tools=task['tools'], tool_choice='auto', parallel_tool_calls=True)
    return data


def fetch(data, endpoint, bench, timeout, require_model=False):
    body = compact(data).encode()
    if bench:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(timeout)
            sock.connect(str(endpoint))
            sock.sendall(body+b'\n')
            with sock.makefile('rb') as stream:
                raw = stream.readline(MAX_RESPONSE+1)
        check(raw.endswith(b'\n') and len(raw)<=MAX_RESPONSE, 'incomplete/oversize socket reply')
        r = loads(raw)
        check(r.get('ok') is True, 'bench refused: '+str(r.get('error','unknown error'))[:256])
        check(r.get('s3')=='text', 'need S3 text-enabled bench socket')
        out = bytes.fromhex(r['output_hex'])
        check(r['output_bytes']==len(out) and r['output_sha256']==sha(out), 'bench bytes/hash mismatch')
        return {'content':out.decode('utf-8',errors='replace')}
    url = urlsplit(endpoint)
    check(url.scheme=='http' and url.hostname in ('127.0.0.1','localhost','::1') and not url.query and not url.fragment,
          'expected a local HTTP chat completions URL')
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        conn.request('POST',url.path,body,{'Content-Type':'application/json'})
        resp = conn.getresponse()
        check(resp.status==200, f'HTTP {resp.status} {resp.reason}')
        raw = resp.read(MAX_RESPONSE+1)
        check(len(raw)<=MAX_RESPONSE,'oversize HTTP response')
    finally:
        conn.close()
    result = loads(raw)
    if require_model:
        check(result.get('model')==data['model'], 'model ID mismatch; use --recipe for a single resident pack')
    check(len(result['choices'])==1,'expected one completion')
    choice = result['choices'][0]
    msg = choice['message']
    check(isinstance(msg,dict) and ('content' in msg or 'tool_calls' in msg), 'missing message')
    if choice.get('finish_reason') in ('length','content_filter'):
        return {'content':'','incomplete':True}
    return msg


# Execute untrusted Python only inside a fresh, read-only bubblewrap namespace.
# No model, home, work, devices, /proc, network, other processes or expected output exposed.
BOX = ['bwrap','--unshare-all','--unshare-user','--disable-userns','--die-with-parent','--new-session',
       '--cap-drop','ALL','--clearenv','--setenv','PYTHONHASHSEED','0']
# Bind only the system interpreter, its standard library and runtime libraries.
# Neither the active virtual environment nor its site packages enter the sandbox.
python = Path('/usr/bin/python3').resolve()
arch = sysconfig.get_config_var('MULTIARCH') or 'unsupported'
for system_path in (str(python), '/usr/bin/prlimit', '/usr/lib/'+python.name, '/usr/lib/'+arch):
    BOX.extend(['--ro-bind',system_path,system_path])
if Path('/usr/lib64').is_dir():
    BOX += ['--ro-bind','/usr/lib64','/usr/lib64','--symlink','usr/lib64','/lib64']
BOX += ['--symlink','usr/lib','/lib','--remount-ro','/','--','/usr/bin/prlimit','--nproc=0','--cpu=2',
        '--as=268435456','--core=0','--fsize=65536','--nofile=32',str(python),'-BSsP','-c']


def python_test(code, cases):
    check(0<len(code.encode())<=32768 and '\0' not in code,'empty/invalid program')
    for i,(stdin,expected) in enumerate(cases,1):
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            p = subprocess.run(BOX+[code], input=stdin.encode(), stdout=out, stderr=err, timeout=4)
            err.seek(0)
            problem = err.read(256)
            if p.returncode and problem.startswith((b'bwrap:', b'prlimit:')):
                raise RuntimeError('sandbox unavailable: '+problem.decode(errors='replace'))
            check(not p.returncode,f'case {i}: program exit {p.returncode}')
            out.seek(0)
            got = out.read(65537)
            check(len(got)<65536 and got.split()==expected.encode().split(),f'case {i}: wrong output')


def exact(text):
    check(len(text)<=180, 'answer too long')
    for left,right in (('$$','$$'),('$','$'),('\\[','\\]'),('\\(','\\)'),('\\boxed{','}')):
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
    text = re.sub(r'^([+-]?)\\(?:d|t)?frac\{([+-]?\d+)\}\{(\d+)\}$', r'\1\2/\3',text)
    check(re.fullmatch(r'[+-]?(?:[0-9]+(?:\s*/\s*[0-9]+|\.[0-9]*)?|\.[0-9]+)',text), 'not one exact rational')
    return Fraction(re.sub(r'\s','',text))


def dsml(text):
    # Full consumption, including closing tags. No XML entities or parser side effects.
    marker = r'｜\s*DSML\s*｜\s*'
    def tag(tail, end=False):
        return r'<\s*'+(r'/\s*' if end else '')+marker+tail+r'\s*>'

    pos = 0
    def take(pattern):
        nonlocal pos
        match = re.compile(r'\s*'+pattern).match(text,pos)
        check(match,'malformed DSML')
        pos = match.end()
        return match.groups()

    outer, = take(tag('(calls|function_calls)'))
    calls = []
    while not re.compile(r'\s*</').match(text,pos):
        name, = take(tag(r'invoke\s+name="(\w+)"'))
        args = {}
        while not re.compile(r'\s*</').match(text,pos):
            key, string = take(tag(r'parameter\s+name="(\w+)"\s+string="(true|false)"'))
            check(key not in args,'duplicate DSML key')
            end = text.find('<',pos)
            check(end>=0,'unclosed DSML parameter')
            value = text[pos:end]
            pos = end
            take(tag('parameter',True))
            args[key] = value if string=='true' else loads(value)
            check((string=='true')==isinstance(args[key],str),'wrong DSML string flag')
        take(tag('invoke',True))
        calls.append(dict(name=name,arguments=args))
    take(tag(outer,True))
    check(pos==len(text),'trailing DSML content')
    return calls


def tool_calls(msg, text, domain):
    if msg.get('tool_calls'):
        check(domain=='DSML' and not text and isinstance(msg['tool_calls'],list),'unexpected native calls')
        calls = []
        for item in msg['tool_calls']:
            check(item['type']=='function','not a function call')
            fn = item['function']
            args = fn['arguments']
            calls.append(dict(name=fn['name'],arguments=loads(args) if isinstance(args,str) else args))
        return calls
    return dsml(text) if domain=='DSML' else loads(text)


def grade(task, msg):
    try:
        check(not msg.get('incomplete'), 'incomplete completion')
        raw = msg.get('content')
        check(raw is None or isinstance(raw,str),'non-text completion')
        text = (raw or '').rsplit('</think>',1)[-1].strip().removesuffix('<｜end▁of▁sentence｜>').strip()
        check(len(text)<=32768 and '<think>' not in text,'oversize/unfinished answer')
        domain = task['domain']
        check(domain=='DSML' or not msg.get('tool_calls'), 'unexpected tool calls')
        if domain=='Python':
            fence = re.fullmatch(r'```(?:python3?|py)?[ \t]*\r?\n(.*?)\r?\n```',text,re.I|re.S)
            python_test(fence[1] if fence else text,task['tests'])
        elif domain=='Math':
            check(exact(text)==Fraction(task['answer']),'wrong value')
        else:
            calls = tool_calls(msg,text,domain)
            check(isinstance(calls,list) and Counter(map(canonical,calls))==Counter(map(canonical,task['calls'])),
                  'wrong call names, arguments, types or multiplicity')
        return 'pass'
    except subprocess.TimeoutExpired:
        return 'program timeout'
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,ZeroDivisionError,OverflowError) as e:
        return str(e)[:120] or 'invalid answer'


def evaluate(tasks, label, model, endpoint, bench, timeout, caps, source, require_model):
    rows = []
    for task in tasks:
        try:
            msg = fetch(request(task,model,bench,caps),endpoint,bench,timeout,require_model)
            verdict = grade(task,msg)
        except Exception as e:
            # Never keep issuing requests after a refusal, or count an outage as a model failure.
            raise RuntimeError(f'{label} {task["id"]}: {e}') from e
        rows.append(dict(id=task['id'],domain=task['domain'],passed=verdict=='pass',verdict=verdict,
                         response_sha256=sha(canonical(msg).encode())))
    return dict(recipe=label,model=model,transport='bench' if bench else 'http',source=source,
                suite_sha256=sha(canonical(tasks).encode()),judge_sha256=sha(Path(__file__).read_bytes()),
                max_tokens=caps,rows=rows)


def table(runs):
    runs = sorted(runs,key=lambda r:list(LABELS).index(r['recipe']))
    first = runs[0]
    ids = [(r['id'],r['domain']) for r in first['rows']]
    check(len({i for i,_ in ids})==50 and [d for _,d in ids]==['Python']*20+['Math']*20+['JSON']*5+['DSML']*5,
          'wrong task list')
    check(len({r['recipe'] for r in runs})==len(runs),'repeated recipe')
    for r in runs:
        check(all(r[k]==first[k] for k in ('source','suite_sha256','judge_sha256','max_tokens','transport')),
              'incompatible suites, judges, token budgets or transports')
        check([(x['id'],x['domain']) for x in r['rows']]==ids and all(type(x['passed']) is bool and
              x['passed']==(x['verdict']=='pass') for x in r['rows']),'incomplete or inconsistent rows')
    print(first['source']+' | '+first['transport']+' | pass@1')
    print(f'{"Domain":<12}'+''.join(f'{LABELS[r["recipe"]]:>17}' for r in runs))
    for domain in [*LIMITS,'Tools','Overall']:
        line = f'{domain:<12}'
        for r in runs:
            scores = [x['passed'] for x in r['rows'] if domain in ('Overall',x['domain']) or
                      (domain=='Tools' and x['domain'] in ('JSON','DSML'))]
            n,k = len(scores),sum(scores)
            line += f'  {k:3}/{n:<2} {k/n:8.1%}'
        print(line.rstrip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--recipe',choices=LABELS,help='one already-loaded recipe; saves a report for later comparison')
    mode.add_argument('--models',nargs=3,metavar=('D_ID','E_ID','GIGA_ID'),help='only for a server that routes by model ID')
    mode.add_argument('--compare',nargs=3,type=Path,metavar=('D_JSON','E_JSON','GIGA_JSON'))
    mode.add_argument('--self-test',action='store_true')
    target = p.add_mutually_exclusive_group()
    target.add_argument('--url',default=URL)
    target.add_argument('--serve-socket',metavar='PATH',help='VegaJet bench S3 Unix socket, not HTTP over UDS')
    p.add_argument('--model',help='HTTP model ID for --recipe (default: recipe label)')
    p.add_argument('--out',type=Path,help='new report file (single) or new directory (three models)')
    p.add_argument('--bench-dir',type=Path,help='local livecodebench.jsonl and math500.jsonl exports')
    p.add_argument('--timeout',type=float,default=180,help='per request I/O timeout in seconds')
    p.add_argument('--max-tokens',type=int,help='override all per-domain budgets (1..4096)')
    a = p.parse_args()
    if a.self_test:
        from eval50_mock import self_test
        self_test(sys.modules[__name__])
        return
    if a.compare:
        table([loads(path.read_bytes()) for path in a.compare])
        return
    check(math.isfinite(a.timeout) and a.timeout>0, 'bad timeout')
    check(a.max_tokens is None or 1<=a.max_tokens<=4096,'bad max tokens')
    check(not a.models or (not a.serve_socket and not a.model and len(set(a.models))==3),'--models needs distinct HTTP IDs')
    check(not (a.serve_socket and a.model),'bench uses the resident model')
    tasks = suite(a.bench_dir)
    source = 'Local LCB/MATH-500 subsets + original tools' if a.bench_dir else 'Original Eval50 (not official LCB/MATH-500)'
    caps = {d:a.max_tokens or cap for d,cap in LIMITS.items()}
    jobs = list(zip(LABELS,a.models)) if a.models else [(a.recipe,a.model or a.recipe)]
    output = a.out or Path('eval50-results' if a.models else f'eval50-{a.recipe}.json')
    check(not output.exists(),f'refusing to overwrite {output}')
    python_test('print(input())',[('ready\n','ready')])
    if a.models:
        output.mkdir()
    runs = []
    for label,model in jobs:
        report = evaluate(tasks,label,model,a.serve_socket or a.url,bool(a.serve_socket),a.timeout,caps,source,bool(a.models))
        with (output/f'{label}.json' if a.models else output).open('x') as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write('\n')
        runs.append(report)
    table(runs)


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,subprocess.TimeoutExpired) as e:
        sys.exit(f'eval50: {e}')
