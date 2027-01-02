"""CPU checks for shared admission, API transport and telemetry."""
import concurrent.futures as cf
import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/swarm'))
import workload as w
import swarm_wave_router as router


@contextlib.contextmanager
def serve(handler):
    with ThreadingHTTPServer(('127.0.0.1',0),handler) as server:
        thread=threading.Thread(target=server.serve_forever,args=(.01,))
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join()


class Backend(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def send(self,data):
        body=json.dumps(data).encode()
        self.send_response(200)
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(dict(status='ok',model=self.server.model,active_slots=2,data=[
            dict(id=self.server.model,lanes=10,context_length=250880,profile='q8',independent=True)]))

    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.server.calls.append(data)
        if data.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: {"usage":{"completion_tokens":9}}\n\ndata: [DONE]\n\n')
            return
        text = 'OK'
        if getattr(self.server,'group_test',False):
            prompt=data['messages'][-1]['content']
            if 'JSON array' in prompt:
                text=json.dumps([dict(id=x['id'],answer=x['item']) for x in json.loads(prompt.splitlines()[-1])])
            else:
                text='<answer>'+prompt.splitlines()[-1]+'</answer>'
        if getattr(self.server,'map_test',False):
            prompt=data['messages'][-1]['content']
            if 'ANSWER TO CHECK' in prompt:
                text='VERDICT: PASS' if 'rejectme' not in prompt else 'VERDICT: FAIL missing evidence'
            else:
                text='<answer>OK</answer>'
        self.send(dict(model=data['model'],choices=[dict(message=dict(content=text),finish_reason='stop')],
            usage=dict(prompt_tokens=20,completion_tokens=5,prompt_tokens_details=dict(cached_tokens=10)),
            timings=dict(prefill_ms=10,decode_ms=40,decode_tokens=4)))


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # The workshop is a separate repository. No network or installed
        # operator commands are accessed by these tests. An explicitly
        # supplied workshop checkout opts into the three integration cases.
        home = Path(self.tmp.name)/"home"
        self.bin = home/".local/bin"
        self.bin.mkdir(parents=True)
        self.loop = self.bin/"nano-loop"
        workshop = os.environ.get("VEGAJET_WORKSHOP_DIR")
        self.have_workshop = workshop is not None
        if self.have_workshop:
            scripts = Path(workshop).expanduser().resolve()/"skills/nano-loop/scripts"
            self.assertTrue((scripts/"nano_loop.py").is_file() and (scripts/"flow.py").is_file(),
                            "VEGAJET_WORKSHOP_DIR must contain skills/nano-loop/scripts")
            self.loop.symlink_to(scripts/"nano_loop.py")
        for model in ("swarm", "hy41", "qwen4", "ds41"):
            (self.bin/(model+"-delegate")).symlink_to(ROOT/"tools/swarm"/(model+"_delegate.py"))
        (self.bin/"nano-delegate").symlink_to(ROOT/"tools/m5n/nano_delegate.py")
        env=patch.dict(os.environ, HOME=str(home), NANO_BIN=str(self.bin),
                       NANO_LOOP_PAUSE="0.1", PYTHONDONTWRITEBYTECODE="1",
                       SWARM_STATE_DIR=self.tmp.name, SWARM_USE_ROUTER="0")
        env.start()
        self.addCleanup(env.stop)
        sensor=patch.object(w,'sensors',return_value={})
        sensor.start()
        self.addCleanup(sensor.stop)

    def test_capacity(self):
        self.assertEqual(w.capacity('hy41',dict(slot_width=3)),3)
        self.assertEqual(w.capacity('nano',dict(profile='fast-turbo')),4)
        self.assertEqual(w.capacity('nano',dict(data=[dict(lanes=10)])),10)
        self.assertEqual(w.capacity('nano',dict(lanes=10,max_concurrent_requests=6)),6)
        self.assertEqual(w.capacity('ds41',{}),1)
        self.assertEqual(w.capacity('qwen4',{}),16)

    def test_priority_and_aging(self):
        rows=[('large',0,None,30000,'a'),('tiny',1,None,20,'b')]
        self.assertEqual(w.select_job(rows,2,2),'tiny')
        self.assertEqual(w.select_job(rows,6,2),'large')
        rows.append(('running',0,1,40000,'b'))
        self.assertIsNone(w.select_job(rows[::2],2,2))
        self.assertEqual(w.select_job(rows,2,2),'tiny')

    def test_concurrent(self):
        lock=threading.Lock()
        count=peak=0
        def call(i):
            nonlocal count,peak
            with w.admission('nano',3,dict(prompt='private raw data')):
                with lock:
                    count+=1
                    peak=max(peak,count)
                time.sleep(.05)
                with lock: count-=1
        with cf.ThreadPoolExecutor(12) as pool:
            list(pool.map(call,range(12)))
        self.assertEqual(peak,3)
        self.assertEqual(w.report()['engines']['nano']['calls'],12)
        self.assertNotIn(b'private raw data',(Path(self.tmp.name)/'admission.sqlite').read_bytes())

    def test_dead_process(self):
        with contextlib.closing(w.connect()) as db,db:
            db.execute("insert into jobs values('dead','nano',-1,'stale',0,1,1,'')")
        with w.admission('nano',1,{},timeout=.1):
            self.assertTrue(w.busy('nano'))
        self.assertFalse(w.busy('nano'))

    def test_backpressure(self):
        with w.admission('nano',4,{}) as sample:
            sample['status']=503
        with w.admission('nano',4,{}) as sample:
            self.assertEqual(sample['cap'],3)

    def test_http(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Backend) as server:
            server.calls=[]
            t=threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
            t.start()
            try:
                for engine in router.BACKENDS:
                    mgr=router.WaveManager()
                    spec=router.BACKENDS[engine]
                    server.model=spec['model_id']
                    with patch.dict(spec,port=server.server_port),serve(router.make_handler(mgr)) as addr:
                        for routed in ('0','1'):
                            with patch.dict(os.environ,SWARM_USE_ROUTER=routed,SWARM_ROUTER_PORT=str(addr[1])):
                                data=w.post(engine,{},server.server_address,'/v1/chat/completions',
                                    dict(model=server.model,messages=[dict(role='user',content='private')]),{},65536,5)
                                self.assertEqual(data['swarm_metrics']['decode_tps'],100)
                                self.assertEqual(data['swarm_metrics']['prefill_tps'],1000)
                        with contextlib.closing(http.client.HTTPConnection(*addr,timeout=5)) as conn:
                            conn.request('POST','/v1/chat/completions',json.dumps(dict(model=server.model,stream=True)))
                            self.assertIn(b'[DONE]',conn.getresponse().read())
                        deadline=time.monotonic()+2
                        while w.report()['engines'][engine]['calls']<3 and time.monotonic()<deadline:
                            time.sleep(.01)
                        self.assertEqual(w.report()['engines'][engine]['calls'],3)
                        self.assertEqual(w.report()['engines'][engine]['generated'],19)
                        self.assertEqual(server.calls[-1]['model'],server.model)
            finally:
                server.shutdown()
                t.join()

    def test_relay(self):
        cmd=[sys.executable,str(ROOT/'tools/swarm/swarm_cli.py'),'relay','--task','test',
             '--out',self.tmp.name,'--legs','8','--runner','cmd','--worker-cmd','echo nope','--verify','false']
        result=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,SWARM_WORK_ROOT=self.tmp.name))
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['legs']),3)
        self.assertTrue((Path(self.tmp.name)/'failures.jsonl').stat().st_size)

    def test_clients(self):
        with ThreadingHTTPServer(('127.0.0.1',0),Backend) as server:
            server.calls=[]
            t=threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
            t.start()
            try:
                for engine in router.BACKENDS:
                    server.model=router.BACKENDS[engine]['model_id']
                    source=ROOT/('tools/m5n/nano_delegate.py' if engine=='nano' else 'tools/swarm/'+engine+'_delegate.py')
                    cmd=[sys.executable,'-B','-c',
                         "import runpy; main=runpy.run_path("+repr(str(source))+")['main']; main.__globals__['ROOT']="+repr(server.server_address)+"; raise SystemExit(main(['--json','--effort','high','test']))"]
                    r=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
                    self.assertEqual(r.returncode,0,(engine,r.stdout,r.stderr))
                    reply=json.loads(r.stdout)['replies'][0]
                    self.assertEqual(reply['swarm_metrics']['decode_tps'],100)
                    self.assertEqual(reply['text'],'OK')
                    self.assertEqual(server.calls[-1]['messages'][0]['content'],w.WORKER_PROMPT)
                    self.assertIn('Choose your own approach',w.WORKER_PROMPT)
            finally:
                server.shutdown()
                t.join()

    def test_installed_loop(self):
        if not self.have_workshop:
            self.skipTest("set VEGAJET_WORKSHOP_DIR to a local vegajet-workshop checkout to run the published Nano skill")
        d=Path(self.tmp.name)
        (d/'task').write_text('Respond OK')
        (d/'items').write_text('a\nb\nrejectme\nc\n')
        with ThreadingHTTPServer(('127.0.0.1',0),Backend) as server:
            server.calls=[]
            server.model=router.BACKENDS['hy41']['model_id']
            server.map_test=True
            t=threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
            t.start()
            try:
                cmd=[str(self.loop),'map',str(d/'run'),'--backend','hy41',
                     '--lanes','3','--task',str(d/'task'),'--items',str(d/'items'),'--effort','auto']
                env=dict(os.environ,HY41_PORT=str(server.server_port))
                r=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=30)
                self.assertEqual(r.returncode,1,(r.stdout,r.stderr))
                self.assertTrue((d/'run/results.jsonl').exists(),(r.stdout,r.stderr))
                rows=[json.loads(line) for line in (d/'run/results.jsonl').read_text().splitlines()]
                self.assertEqual([x['tries'] for x in rows],[1,1,3,1])
                self.assertEqual(len(server.calls),12)
                self.assertEqual(len((d/'run/failures.jsonl').read_text().splitlines()),1)
                r=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=30)
                self.assertEqual(len(server.calls),12)
            finally:
                server.shutdown()
                t.join()

    def test_batch_parity(self):
        items = [str(x) for x in range(50)]
        baseline = {i:dict(ok=True,tries=1,answer=i+'\n') for i in items}
        def call(prompt):
            return json.dumps([dict(id=x['id'],answer=x['item']) for x in json.loads(prompt.splitlines()[-1])])
        with cf.ThreadPoolExecutor(4) as pool:
            args=('head',items,list(range(50)),5,call,pool,baseline,10)
            self.assertTrue(w.batch_trial(*args,lambda i,t:True)['enabled'])
            self.assertFalse(w.batch_trial(*args,lambda i,t:i!=0)['enabled'])
            baseline['2']['answer']='different'
            self.assertFalse(w.batch_trial(*args,lambda i,t:True)['enabled'])
        for bad in ('[{"id":1,"id":2,"answer":"yes"}]','[]','[{"id":1,"answer":"yes"}]'):
            self.assertIsNone(w.grouped_answers(bad,[2]))

    def test_checked_groups(self):
        if not self.have_workshop:
            self.skipTest("set VEGAJET_WORKSHOP_DIR to a local vegajet-workshop checkout to run the published Nano skill")
        d=Path(self.tmp.name)
        (d/'task').write_text('Copy each input')
        (d/'items').write_text(''.join(f'{i}\n' for i in range(55)))
        with ThreadingHTTPServer(('127.0.0.1',0),Backend) as server:
            server.calls=[]
            server.model=router.BACKENDS['hy41']['model_id']
            server.group_test=True
            t=threading.Thread(target=server.serve_forever,args=(.01,),daemon=True)
            t.start()
            try:
                cmd=[str(self.loop),'map',str(d/'run'),'--backend','hy41',
                     '--lanes','3','--task',str(d/'task'),'--items',str(d/'items'),'--effort','auto',
                     '--expected',str(d/'items'),'--batch-size','5']
                r=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,HY41_PORT=str(server.server_port)),timeout=60)
                self.assertEqual(r.returncode,0,(r.stdout[-700:],r.stderr[-700:]))
                trial=json.loads((d/'run/batch-trial.json').read_text())
                self.assertEqual(trial['matched'],50)
                self.assertEqual(len(server.calls),61 if trial['enabled'] else 65)
                self.assertEqual(json.loads((d/'run/summary.json').read_text())['passed'],55)
            finally:
                server.shutdown()
                t.join()

    def test_worker_choice(self):
        if not self.have_workshop:
            self.skipTest("set VEGAJET_WORKSHOP_DIR to a local vegajet-workshop checkout to run the published Nano skill")
        import runpy
        from types import SimpleNamespace
        ns=runpy.run_path(str(self.loop))
        loop=object.__new__(ns['Loop'])
        loop.a=SimpleNamespace(lanes=1,focus=None)
        loop.spec=dict(criteria=None,material=[])
        loop.s=dict(best='draft',second='',notes='',score=None,lessons=[],ways={k:[1,2] for k in ns['WAYS']},
                    dry=0,round=0,found=[],refused=[])
        prompts=[]
        loop.ask=lambda batch: prompts.extend(batch) or [None]*len(batch)
        loop.head=lambda: 'goal'
        loop.log=lambda *args: None
        loop.dir=Path(self.tmp.name)
        loop.improve_round()
        self.assertIn('Choose your own method',prompts[0])
        self.assertNotIn('Optional starting point',prompts[0])
        loop.find_round()
        self.assertIn('Choose the most important question',prompts[-1])
        loop.a.focus='Check dimensions'
        loop.find_round()
        self.assertIn('Check dimensions',prompts[-1])
