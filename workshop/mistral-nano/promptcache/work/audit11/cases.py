import subprocess as sp,json,os,signal,time,fcntl,pathlib as pl,select,sys
signal.alarm(16)
for n,lens in [(2,[2,3]),(3,[r['max_new'] for r in map(json.loads,open('../lanes_v.jsonl'))])]:
 sp.run(['./probe','variant',str(n)],input=' '.join(map(str,lens)),text=True,stdout=sp.DEVNULL,check=True)
for kind in ['direct','hard','gguf','symlink']:
 d=pl.Path(kind);d.mkdir(exist_ok=True);p=d/'prompts';p.write_text('INTACT');r=d/'raw.log'
 if not r.exists():
  if kind=='symlink':r.symlink_to('prompts')
  else:r.hardlink_to(p)
 k=sp.run(['../probe','path',{'direct':'raw.log','hard':'prompts'}.get(kind,'other'),'prompts' if kind=='gguf' else 'other'],cwd=d);print(kind,k.returncode,p.read_text());assert k.returncode==1 and p.read_text()=='INTACT'
def q(i,first,n):return (json.dumps(dict(id=i,ids=[first-1],max_new=n))+'\n').encode()
for mode in ('raw','spec'):
 p=sp.Popen(['./probe',mode],stdin=sp.PIPE,stdout=sp.PIPE)
 for i,f,n in ((1,9,1),(2,2,7),(3,10,5)):
  p.stdin.write(q(i,f,n));p.stdin.flush();res=json.loads(p.stdout.readline().split(b' ',1)[1]);print(mode,i,res['ids']);assert res['id']==i and res['ids']==list(range(f,f+(1 if f==2 else n)))
 assert not select.select([p.stdout],[],[],.25)[0];p.stdin.close();assert p.wait(2)==0
 N=400;ns=[1+(i*19)%72 for i in range(N)];data=b''.join(q(i,10+i,n) for i,n in enumerate(ns));p=sp.run(['./probe',mode],input=data.rstrip(),capture_output=True,check=True);R=[json.loads(l.split(b' ',1)[1]) for l in p.stdout.splitlines() if l.startswith(b'VJ_M5N_RESULT')];assert len(R)==N and {r['id']:r['ids'] for r in R}=={i:list(range(10+i,10+i+n)) for i,n in enumerate(ns)};print(mode,'bulk ok',p.stderr.decode())
line=q(1,9,1);N=8<<20
for pad in (1,90000):
 r=sp.run(['./probe','line',str(N)],input=b' '*(N+pad-len(line)+1)+line+line,capture_output=True,check=True);print('limit+',pad,r.stdout)
for text in (b'{"id":01,"ids":[1],"max_new":1}',b'{"id":"\\q","ids":[1],"max_new":1}',b'{"id":1,"ids":[01],"max_new":01}'):
 print(text,sp.run(['./probe','line','512'],input=text,capture_output=True).stdout)
for case in ('idle','full','closed','final'):
 p=sp.Popen(['./probe','raw'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE);time.sleep(.03)
 if case=='idle':p.terminate()
 if case=='full':
  p.stdin.write(q(1,10,16000));p.stdin.flush();assert select.select([p.stdout],[],[],3)[0];time.sleep(.07);p.terminate();time.sleep(.25);print('after SIGTERM stalled output',p.poll());
 if case in ('closed','final'):
  p.stdout.close();p.stdout=None;p.stdin.write(q(1,9,1) if case=='closed' else q(1,9,1).rstrip());p.stdin.close();p.stdin=None
 out,err=p.communicate(timeout=3);print(case,p.returncode,err)
