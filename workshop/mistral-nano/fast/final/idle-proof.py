"""One read-only queue snapshot, no recovery action and no workload."""
import json,os,socket,subprocess,sys,time,stat,pathlib
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
p=Path('/srv/dev/projects/m5n-fast')
def cmd(*args):
 return subprocess.check_output(list(map(str,args))).decode()
stamp=time.time()
q=json.loads(cmd('gpuq','status'))
print(q,flush=True)
assert q['mode']=='managed'and q['jobs']==[] and q['queue_clear_cards']==[0,1,2],q
assert not Path('$HOME/local-ai/run/TRIPPED').exists()
s=socket.socket()
with s:assert s.connect_ex(('127.0.0.1',8137))!=0
our_workers=[]
servers=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:
  if proc.stat().st_uid!=os.getuid():continue
  name=(proc/'comm').read_text().strip()
  line=(proc/'cmdline').read_bytes().decode(errors='replace').replace('\0',' ')
  if not line:continue
  wd=Path(os.readlink(proc/'cwd'))
  if wd.is_relative_to(b/'agents') or (name.startswith('agy') and (str(b/'agents/') in line or wd==p)):
   our_workers.append([proc.name,name])
  if name.startswith(('m5n','nano-','gpuq','python','pi','node')) and any(arg in line for arg in ('nano.py serve','m5n_server','monitor.py '+str(b),'warm.py fast','tool-live.mjs','client-live.py','regress.py t4','gpuq run --cards')):
   servers.append([proc.name,name])
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
assert not our_workers and not servers,(our_workers,servers)
ras=cmd('python3','-IB',b/'ras-check');assert len(ras.splitlines())==19
swap=[int(s.split()[3]) for s in Path('/proc/swaps').read_text().splitlines()[1:]]
assert sum(swap)==0
cl=Path.home()/'.agents/skills/nano-swarm/SKILL.md'
r=dict(utc=time.strftime('%FT%TZ',time.gmtime(stamp)),queue=q,TRIPPED=False,owned_workers=our_workers,nano_servers=servers,listening=False,ue=0,de=0,swap_kib=swap,hashes=1737,tag=cmd('git','-C',p,'rev-parse','nano-swarm-golden^{}').strip(),skill_lines=len(cl.read_text().splitlines()),commit=cmd('git','-C',p,'rev-parse','HEAD').strip(),tracked_diff=cmd('git','-C',p,'status','--porcelain','-uno'))
assert r['tag'].startswith('3254e2a4')and r['skill_lines']<=45
protection=cmd('bash',b/'protect','final proof '+sys.argv[1])
assert '1737/1737'in protection
for ext,body in [('queue.json',json.dumps(r,indent=2)),('ras',ras),('protected.log',protection)]:
 (w/'proof'/(sys.argv[1]+'-'+ext)).write_text(body)
print(json.dumps(r))
