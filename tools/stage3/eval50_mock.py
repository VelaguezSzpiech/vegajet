"""CPU-only CLI/integration tests. Start only ephemeral mocks, never an inference engine."""
from contextlib import chdir, contextmanager
from fractions import Fraction as F
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import product
import json
from math import comb, factorial, isqrt
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def math_oracle():
    dice = [a+b for a,b in product(range(1,7),repeat=2) if (a+b)%2==0]
    return {
        'paths': comb(10,4)-comb(5,2)**2,
        'series': sum(3*2**i for i in range(12)),
        'dice': F(sum(x>=10 for x in dice),len(dice)),
        'triangle': isqrt(21*8*7*6),
        'abs': sum(x for i in range(-60,61) if abs(2*(x:=F(i,3))-5)+abs(x+1)==14),
        'coeff': comb(6,4)*2**4*(-3)**2,
        'digits': comb(9,4),
        'rates': 1/(F(1,6)+F(1,8)-F(1,12)),
        'tangent': 144//4,
        'poly': 6**3-3*6*9+3*2,
        'urn': F(4*3*2,comb(9,3)),
        'arrange': (factorial(7)//2-factorial(6))//2,
        'factorial': len(str(factorial(250)))-len(str(factorial(250)).rstrip('0')),
        'average': 3/(F(1,45)+F(1,60)+F(1,90)),
        'integer': sum(abs(x)+abs(y)<=7 for x,y in product(range(-7,8),repeat=2)),
        'quadratic': -7-min(3*x*x-12*x for x in range(-8,9)),
        'floor': sum(i//4 for i in range(1,32)),
        'recurrence': (3**6+1)//2,
        'polygon': next(n for n in range(3,78) if n*(n-3)==154),
        'clock': abs(6*40-(30*3+40//2)),
    }


MATH_ORACLE = math_oracle()


def raw_dsml(calls):
    lines = ['<｜DSML｜ calls>']
    for call in reversed(calls):
        lines.append('<｜DSML｜ invoke name="'+call['name']+'">')
        for k,v in call['arguments'].items():
            flag, value = ('true',v) if isinstance(v,str) else ('false',json.dumps(v))
            lines.append(f'<｜DSML｜ parameter name="{k}" string="{flag}">{value}</｜DSML｜ parameter>')
        lines.append('</｜DSML｜ invoke>')
    return '\n'.join(lines+['</｜DSML｜ calls>'])


def reply(t, label):
    domain = t['domain']
    if domain=='Python':
        code = t['mock']
        if label=='E' and t['id']=='code-rob':
            code = 'print(0)'
        return {'content':f'```python\n{code}\n```'}
    if domain=='Math':
        answer = str(MATH_ORACLE[t['id'].removeprefix('math-')])
        if label in ('E','GIGA') and t['id']=='math-dice':
            answer = '1/9'
        return {'content':'<think>mock</think>\\boxed{'+answer+'}'}
    calls = t['calls']
    if domain=='JSON':
        if label=='E' and t['id']=='json-reserve':
            return {'content':json.dumps(calls).replace('false','0')}
        return {'content':json.dumps(calls[::-1])}
    if label in ('E','GIGA') and len(calls)>1 and t['id']=='dsml-tag':
        calls = calls[:1]
    if label=='socket' or t['id']=='dsml-translate':
        return {'content':raw_dsml(calls)}
    return dict(content=None,tool_calls=[dict(id=f'call_{i}',type='function',function=dict(
        name=c['name'],arguments=json.dumps(c['arguments']))) for i,c in enumerate(reversed(calls))])


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever,args=(0.02,),daemon=True)
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join()


def self_test(e):
    tasks = e.suite()
    seen = []
    prompts = {e.request(t,'',False,e.LIMITS)['messages'][0]['content']:t for t in tasks}
    socket_prompts = {e.request(t,'',True,e.LIMITS)['prompt']:t for t in tasks}

    class HTTP(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_POST(self):
            require(self.path=='/v1/chat/completions','wrong URL')
            req = json.loads(self.rfile.read(int(self.headers['content-length'])))
            t = prompts[req['messages'][0]['content']]
            label = req['model']
            require(req['temperature']==0 and req['seed']==1214 and not req['stream'],'sampling')
            require(('tools' in req)==(t['domain']=='DSML'),'wrong tools')
            seen.append((label,t['id']))
            out = json.dumps({'model':label,'choices':[dict(message=reply(t,label),finish_reason='stop')]}).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    class Unix(socketserver.StreamRequestHandler):
        def handle(self):
            req = json.loads(self.rfile.readline())
            if req['prompt']=='refuse':
                self.wfile.write(b'{"ok":false,"error":"mock refusal"}\n')
                return
            if req['prompt']=='bad-hash':
                self.wfile.write(b'{"ok":true,"s3":"text","output_hex":"30","output_bytes":1,"output_sha256":"bad"}\n')
                return
            require(req['cmd']=='eval' and req['s3']=='text' and req['sweep']==1,'wrong socket protocol')
            t = socket_prompts[req['prompt']]
            seen.append(('socket',t['id']))
            text = (reply(t,'socket')['content']+'<｜end▁of▁sentence｜>').encode()
            result = dict(ok=True,s3='text',output_hex=text.hex(),output_bytes=len(text),output_sha256=e.sha(text))
            self.wfile.write(json.dumps(result).encode()+b'\n')

    def cli(*args):
        result = subprocess.run([sys.executable,'-B',str(e.WORK/'eval50_openai.py'),*map(str,args)],
                                cwd=e.WORK,text=True,capture_output=True,timeout=60)
        require(result.returncode==0,result.stderr)
        return result.stdout

    def rejects(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('negative control incorrectly accepted')

    with chdir(e.WORK), tempfile.TemporaryDirectory(dir=e.WORK) as d:
        tmp = Path(d)
        output = tmp/'runs'
        with running(HTTPServer(('127.0.0.1',0),HTTP)) as (host,port):
            text = cli('--models','D','E','GIGA','--url',f'http://{host}:{port}/v1/chat/completions','--out',output)
        paths = [output/(k+'.json') for k in e.LABELS]
        results = [json.loads(p.read_bytes()) for p in paths]
        failures = [{r['id'] for r in run['rows'] if not r['passed']} for run in results]
        require(failures==[set(),{'code-rob','math-dice','json-reserve','dsml-tag'}, {'math-dice','dsml-tag'}],failures)
        require(text==cli('--compare',*reversed(paths)),'report replay mismatch')
        require('50/50' in text and '46/50' in text and '48/50' in text,'incorrect totals')
        print('MOCK ONLY — intentional errors, not model scores')
        print(text,end='')
        results[1]['suite_sha256']='bad'
        rejects(lambda:e.table(results))
        # Short relative path for AF_UNIX's 108-byte limit, confined to this workspace.
        address = str((tmp/'bench.sock').relative_to(e.WORK))
        with running(socketserver.UnixStreamServer(address,Unix)):
            cli('--recipe','D','--serve-socket',address,'--out',tmp/'socket.json')
            for bad in ('refuse','bad-hash'):
                rejects(lambda:e.fetch({'prompt':bad},address,True,3))
        socket_rows = json.loads((tmp/'socket.json').read_bytes())['rows']
        require(len(socket_rows)==50 and all(r['passed'] for r in socket_rows),'socket grading mismatch')
        require(seen==[(label,t['id']) for label in ('D','E','GIGA','socket') for t in tasks],'request order')
        # Exercise the optional JSONL adapter using locally fabricated rows, not public data.
        cases = [{'testtype':'stdin','input':'2\n','output':'2\n'}]
        with (tmp/'livecodebench.jsonl').open('w') as f, (tmp/'math500.jsonl').open('w') as g:
            for i in range(20):
                print(json.dumps(dict(question_id=i,question_content=f'echo {i}',public_test_cases=json.dumps(cases),private_test_cases=cases)),file=f)
                print(json.dumps(dict(unique_id=i,problem=f'compute {i}',answer=str(i))),file=g)
        local = e.suite(tmp)
        require(len(local)==50 and len(local[0]['tests'])==2 and local[39]['answer']=='19','local manifest')

    require(e.exact(r'$\boxed{\frac{4}{18}}$')==e.exact('2/9'),'fraction parsing')
    require(e.exact('0.125')==e.exact('1/8'),'exact decimal')
    for invalid in ('2/9 or 3/9','2/0','1e9999999','2 + 3'):
        require(e.grade(tasks[22],{'content':invalid})!='pass','malformed math')
    for invalid in ('[]','[{"name":"x","name":"y"}]',json.dumps(tasks[40]['calls']*2)):
        require(e.grade(tasks[40],{'content':invalid})!='pass','malformed JSON calls')
    spaced = raw_dsml(tasks[-1]['calls']).replace('｜DSML｜',' ｜ DSML ｜ ')
    require(e.grade(tasks[-1],{'content':spaced})=='pass','spaced DSML')
    for invalid in (spaced+' junk',spaced[:-1],spaced.replace('string="true"','string="false"')):
        require(e.grade(tasks[-1],{'content':invalid})!='pass','malformed DSML')
    require(e.grade(tasks[0],{'content':'raise SystemExit(1)'})!='pass','bad program')
    e.python_test('import os,socket\nprint(os.path.exists("/proc"),os.path.exists("/root"),socket.if_nameindex())',
                  [('',"False False [(1, 'lo')]")])
    print('PASS HTTP 150/150 verdicts; replay identical; bench socket 50/50; refusal, integrity, parser, sandbox and JSONL controls')
