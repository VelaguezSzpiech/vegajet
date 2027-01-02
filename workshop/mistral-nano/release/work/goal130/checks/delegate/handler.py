"""Exercise real CLI -> server handler -> Tekken, no socket or GPU work."""
import sys,pathlib,io,contextlib,json,threading,socket
from types import SimpleNamespace
from unittest.mock import patch
T=pathlib.Path(__file__).resolve().parents[4]/'src/tools/m5n'
sys.path.insert(0,str(T))
import nano,nano_delegate as client
def denied(*a,**kw):raise AssertionError('no network')
socket.create_connection=denied;socket.socket.connect=denied;socket.socket.bind=denied
class DummyEngine:
 def __init__(self,a):
  global engine
  engine=self
  self.t=a.tok
  self.room=250880
  self.archive=None
  self.lock=threading.Lock();self.wait={}
  self.p=SimpleNamespace(stdin=io.StringIO(),wait=lambda **kw:0,poll=lambda:0)
  self.calls=[]
 def run(self,ids,n):
  self.calls.append((ids,n))
  out=[self.t.special['[THINK]']]+self.t.encode('invisible')+[self.t.special['[/THINK]']]+self.t.encode('ok')+[self.t.eos]
  return dict(ids=out[:n],id=len(self.calls),cached_tokens=0,decode_ms=11.2,prefill_ms=2.4,drafted=4,accepted=2)
class MockServer:
 def __init__(self,address,cls):
  global Handler
  assert address==('127.0.0.1',8137)
  Handler=cls
 def __enter__(self):return self
 def __exit__(self,*args):return False
 def shutdown(self):pass
 def serve_forever(self):raise KeyboardInterrupt
class Request:
 def __init__(self,host,port,timeout):
  assert (host,port)==('127.0.0.1',8137)
 def close(self):pass
 def request(self,verb,uri,body,headers):
  out=[]
  h=Handler.__new__(Handler); h.path=uri
  h.headers={'Host':'127.0.0.1:8137','Content-Length':len(body or b''),**headers}
  h.send=lambda status,resp:out.append((status,resp))
  h.rfile=io.BytesIO(body or b'')
  getattr(h,'do_'+verb)()
  assert len(out)==1
  self.status,resp=out[0]
  self.data=json.dumps(resp).encode();self.reason='fixture'
 def read(self,n):return self.data[:n]
 def getresponse(self):return self
def handler(profile,legacy=False):
 global srv
 argv=['nano.py','serve','--swarm','--model','dummy','--depth','2','--wide-verify','--retain-two','--draft-map','fixture']
 if not legacy:argv+=['--independent','--profile',profile]
 original=nano.serve
 def gather(a):
  global srv
  srv=a;return original(a)
 with patch.object(sys,'argv',argv),patch.object(nano,'serve',side_effect=gather),patch.object(nano,'Engine',DummyEngine),patch.object(nano.http.server,'ThreadingHTTPServer',MockServer),patch.object(nano.signal,'signal'),contextlib.redirect_stdout(io.StringIO()):
  nano.main()
def bad(f,err):
 try:f()
 except RuntimeError as e:assert err in str(e),e
 else:raise AssertionError('wanted failure '+err)
with patch.object(client.http.client,'HTTPConnection',Request):
 for profile in ('q8','turbo'):
  handler(profile)
  assert client.ready()=={'id':'mistral-5-nano','lanes':10,'profile':profile,'context_length':250880}
  assert srv.lanes==10 and srv.independent
  prompt='Résumé 𝛂\n';shared='abcdefgh\n'*2000+'\n'
  t=client.worker(dict(lane=10,prompt=prompt),None,shared,300,profile)
  assert t['text']=='ok' and t['finish_reason']=='stop' and t['lane']==10 and t['timings']['prefill_ms']==2.4
  assert not any(w in json.dumps(t) for w in ('reasoning','invisible','token_ids'))
  x=engine.calls[-1];assert x[1]==300 and t['usage']['prompt_tokens']==len(x[0])
  assert engine.t.decode(x[0]).count(shared+prompt)==1
  # The unmodified provider payload (no nano_profile) is still accepted.
  msg={'model':client.MODEL,'messages':[dict(role='user',content='a')],'max_completion_tokens':30}
  assert client.request('/v1/chat/completions',msg)['choices'][0]['message']['content']=='ok'
  n=len(engine.calls)
  wrong='turbo' if profile=='q8' else 'q8'
  bad(lambda:client.request('/v1/chat/completions',dict(msg,nano_profile=wrong)),'HTTP 400')
  assert len(engine.calls)==n
  for hdr in ({'Host':'example.invalid'},{'Origin':'https://example.invalid'}):
   q=Request('127.0.0.1',8137,4);q.request('GET','/v1/models',None,hdr);assert q.status==403
  print('PASS',profile,'actual GET, POST, full Tekken, reply projection, compatibility, two host/origin refusals, profile swap refused before engine.run')
 handler('q8',legacy=True)
 assert not srv.independent and srv.lanes==8
 bad(client.ready,'does not advertise')
 print('PASS legacy eight-lane discovery refused')

