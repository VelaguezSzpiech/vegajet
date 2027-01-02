"""Fixture-only CLI transport. In-memory, whitelist GET & POST. No sockets."""
import http.client,json,socket,os,sys,threading,io,contextlib,time
from pathlib import Path
def disabled(*a,**kw):
 raise AssertionError("offline test forbids network")
socket.create_connection=disabled
socket.socket.connect=disabled
socket.socket.connect_ex=disabled
socket.socket.bind=disabled
profile=os.environ.get('FIXTURE_PROFILE','q8')
mode=os.environ.get('FIXTURE_MODE','normal')
path=Path(os.environ['FIXTURE_LOG'])
mutex=threading.Lock(); group=threading.Barrier(int(os.environ.get("FIXTURE_THREADS","1")), timeout=5)
N=0
def emit(event):
 with mutex:
  with path.open('a') as f:f.write(json.dumps(event)+'\n')
def response(body,status=200,reason="failure"):
 class Resp:
  def read(self,n=None):
   assert n==(16<<20)+1
   return body[:n] if isinstance(body,bytes) else json.dumps(body).encode()[:n]
 r=Resp();r.status=status;r.reason=reason
 return r
class Local:
 def __init__(self,host,port,timeout):
  assert host=='127.0.0.1' and port==8137
  self.timeout=timeout
 def close(self):pass
 def request(self,verb,uri,body,headers):
  assert headers.get('Content-Type')=='application/json'
  assert (verb,uri) in [('GET','/v1/models'),('POST','/v1/chat/completions')]
  assert self.timeout==(4 if verb=='GET' else 1800)
  self.uri=uri;self.payload=json.loads(body) if body else None
  emit([verb,uri,self.payload])
 def getresponse(self):
  global N
  if self.uri=='/v1/models':
   N+=1
   if mode=='offline' or mode=='delay' and N==1:raise ConnectionRefusedError()
   if mode=='old':return response({'data':[{'id':'mistral-5-nano','context_length':250880}]})
   if mode=='redirect':return response({},302,"redirect")
   if mode=='bad-json':return response(b'{')
   return response({'data':[dict(id='mistral-5-nano',context_length=250880,lanes=10,independent=True,profile=profile)]})
  q=self.payload
  group.wait()
  assert q['nano_profile']==profile and q['model']=='mistral-5-nano' and q['reasoning_effort']=='low'
  assert q['messages'][0]['role']=='system' and q['messages'][-1]['role']=='user'
  assert all(set(m)=={'role','content'} and m['role']==('assistant','user')[i%2] for i,m in enumerate(q['messages']) if i)
  prompt=q['messages'][-1]['content'].split('\n')[-1]
  if prompt=='server-fail':return response({'error':{'message':'fixture HTTP refusal'}},503)
  if prompt=='redirect':return response({},307,'no redirect')
  if prompt=='disconnect':raise http.client.RemoteDisconnected('fixture disconnect')
  if prompt=='oversize':return response(b'x'*((16<<20)+1))
  if prompt=='broken':return response({'choices':[]})
  if prompt=='bad-json':return response(b'{')
  if prompt=='delayed':time.sleep(.35)
  text='' if prompt=='blank' else 'output-'+prompt
  finish='length' if prompt in ('blank','clipped') else 'stop'
  m={'content':text,'role':'assistant','reasoning_content':'HIDDEN-REASONING','token_ids':[457389]}
  if prompt=='wrong-model':return response({'choices':[{'message':m,'finish_reason':finish}],'model':'unknown'})
  return response({'model':q['model'],'choices':[{'index':0,'message':m,'finish_reason':finish}],'usage':{'prompt_tokens':46,'completion_tokens':26,'total_tokens':72},'timings':{'prefill_ms':1,'decode_ms':30}})
http.client.HTTPConnection=Local
emit(['fixture-installed'])

