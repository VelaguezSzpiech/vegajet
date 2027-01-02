"""Loopback relay for coordinator's read-only OMP task. Only the local Hy41 provider."""
from omp_capture import b,env,cmd,ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import sys,os,json,urllib.request,time,threading,subprocess
port=int(sys.argv[1]); run=b/sys.argv[2]; run.mkdir(); tools=[]; requests=[]; failures=[]
allowed={str(p.resolve()) for p in (b/'task').glob('*.py')} | {str((b/'task').resolve())}
class Relay(BaseHTTPRequestHandler):
 def do_POST(self):
  if self.path!='/v1/chat/completions' or len(requests)>=5:
   self.send_error(400,'task bound');return
  q=json.loads(self.rfile.read(int(self.headers['content-length'])))
  if q.get('model')!='hy4.1-flash' or not q.get('stream') or [t['function']['name'] for t in q['tools']]!=['read']:
   self.send_error(400,'unexpected task');return
  q['temperature']=0.6
  n=len(requests);requests.append(n); (run/f'request-{n}.json').write_text(json.dumps(q,ensure_ascii=False))
  start=time.monotonic(); first=None; chunks=[]; calls={}; report={}
  try:
   with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:'+str(port)+self.path,json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=100) as resp:
    for line in resp:
     chunks.append(line)
     if not line.startswith(b'data: {'):continue
     msg=json.loads(line[6:]);delta=msg['choices'][0]['delta']
     if first is None and (delta.get('content') or delta.get('reasoning_content') or delta.get('tool_calls')):first=round((time.monotonic()-start)*1000,1)
     for call in delta.get('tool_calls',[]):
      i=call.get('index',0); fn=call['function']; a=calls.setdefault(i,['','']);a[0]+=fn.get('name','');a[1]+=fn.get('arguments','')
     if 'timings' in msg:report=dict(usage=msg['usage'],timings=msg['timings'])
   for name,args in calls.values():
    p=json.loads(args)['path'];resolved=str((b/'task'/p).resolve())
    if name!='read' or resolved not in allowed:raise ValueError('tool path or name out of bounds')
    tools.append(p)
   if not report or first is None:raise ValueError('no timings or output')
   print('OMP_REQUEST',n,'temp=0.6 ignored',first,'ms to first SSE content at relay',json.dumps(report),calls,flush=True)
   self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers();self.wfile.writelines(chunks)
  except Exception as e:
   failures.append(str(e));self.send_error(400,'local benchmark failure')
t0=time.monotonic()
with ThreadingHTTPServer(('127.0.0.1',8100),Relay) as server:
 threading.Thread(target=server.serve_forever,daemon=True).start()
 with (run/'events.jsonl').open('x') as f:proc=subprocess.run(cmd,cwd=b/'task',env=env,stdout=f,stderr=f,timeout=78)
 server.shutdown()
print('OMP_RESULT',round(time.monotonic()-t0,2),'seconds wall including tool safety buffering; tools',tools,'failures',failures,'rc',proc.returncode,flush=True)
if failures or proc.returncode or not requests:sys.exit(1)
