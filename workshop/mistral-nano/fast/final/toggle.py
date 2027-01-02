"""One resident service, explicit opt-in, reject mismatched profiles and models."""
import http.client,json,subprocess,re,sys,time,os
from pathlib import Path
w=Path(__file__).absolute().parent
profile,weights,base=sys.argv[1:4];base=float(base)
alias={'swarm-stage':'swarm-concise','swarm-stage-turbo':'swarm-turbo-concise'}.get(profile,profile+'-concise')
def req(body=None,want=200):
 c=http.client.HTTPConnection('127.0.0.1',8137,timeout=60)
 try:
  if body is None:c.request("GET","/v1/models")
  else:c.request('POST','/v1/chat/completions',json.dumps(body),{'Content-Type':'application/json'})
  r=c.getresponse();d=json.loads(r.read())
  if r.status!=want:raise RuntimeError((want,r.status,str(d)[:140]))
  return d
 finally:c.close()
info=req()['data'][0];print(info,flush=True)
assert info['profile']==profile and info['weights']==weights and info['concise']['default_scale']==base
assert info['concise']['fingerprint']=='96f2893034c59200'
common=dict(model='mistral-5-nano',nano_profile=profile,nano_weights=weights,reasoning_effort='low',max_completion_tokens=640,messages=[{'role':'user','content':'What is 17 plus 2? Give digits only.'}])
for mod in [dict(nano_profile='swarm-stage' if profile.startswith('fast') else 'fast'),dict(nano_weights='heretic'if weights=='original'else 'original'),dict(concise_scale=-1),dict(concise_scale=1.1)]:
 assert 'error' in req(common|mod,400)
if weights=='heretic':assert 'error'in req({k:v for k,v in common.items() if k!='nano_weights'},400)
for mod,x in [({},base),({'nano_profile':alias},.85),({'nano_profile':alias,'concise_scale':0},0),({'concise_scale':.625},.625)]:
 d=req(common|mod)
 assert d['concise_scale']==x
 q=d['choices'][0]
 print('MEASURED',d['id'],x,d['usage']['completion_tokens'],q['finish_reason'],flush=True)
 assert q['finish_reason']=='stop' and re.findall(r'\d+',q['message']['content'])==['19']
assert req()['data'][0]==info
sel=['--heretic']if weights=='heretic'else []
args=['$HOME/.local/bin/nano-delegate','--profile',alias,*sel]
ans=subprocess.run(args+['--json','What is 17 plus 2? Give digits only.'],capture_output=True,check=True,text=True,timeout=120)
r=json.loads(ans.stdout)
assert r['profile']==profile and re.findall(r'\d+',r['replies'][0]['text'])==['19']
print('PASS HTTP alias',alias,'CLI pinned',profile,weights)
