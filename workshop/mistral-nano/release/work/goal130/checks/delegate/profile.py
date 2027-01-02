"""Offline launch argument and binary audit. Stop before GPUQ, engine and network."""
import sys,os,shlex,subprocess,pathlib,shutil,hashlib
from unittest.mock import patch
from types import SimpleNamespace
Path=pathlib.Path
W=Path(__file__).resolve().parents[2]
src=W.parents[1]/'src'
T=src/'tools/m5n'
sys.path.insert(0,str(T))
import nano
production=W.parent/'production'
def args(script,name,*params):
 return subprocess.check_output(['bash','-ec',script,name,*params],cwd=production).decode().split('\0')[:-1]
class Stop(Exception):pass
for name,bank,session in [('nano-swarm','n32sparse','sessions'),('nano-swarm-turbo','n32sparse-i8','sessions-turbo')]:
 launch=Path(shutil.which(name) if '--installed' in sys.argv else Path(__file__).parent/name)
 if '--installed' in sys.argv:assert launch.resolve()==(T/'nano-swarm').resolve()
 s=launch.read_text()
 assert 'gpuq explain --cards 0,1,2' in s
 pre=s[:s.index('mkdir -p')];line=s[s.index('exec gpuq run')+len('exec '):]
 assert 'gpuq ' not in pre and 'gpuq run' in line
 parts=args(pre+r"""printf '%s\0' """+line,str(launch))
 assert '--wait' in parts and parts[parts.index('--wait')+1]=='30'
 assert parts[:6]==['gpuq','run','--cards','0,1,2','--power-cap','175']
 assert '--stop-on-disconnect' in parts
 i=parts.index('--'); assert parts[i+1:i+3]==['bash','-ec']
 profile = 'q8' if bank=='n32sparse' else 'turbo'
 assert parts[i+4:]==['--',bank,session,profile]
 script=parts[i+3];assert script.startswith('gpuq verify >&2\n')
 script=script.split('\n',1)[1]
 assert 'unset M5N_PRIVATE M5N_MEASURE M5N_REPLAY M5N_REST_INT8 COLD_START' in script
 cmd=args(script.replace('exec python3 -B ',r"""printf '%s\0' "$M5N_SESSION_DIR" "$M5N_STACKED" "$M5N_FAST_READ" """),*parts[i+4:])
 assert cmd[:3]==[str(production/session),'1','1']
 argv=cmd[3:]; assert (production/argv[0]).resolve()==(T/'nano.py').resolve()
 def dry(a):
  assert a.profile==profile and a.swarm and a.independent and a.metrics and a.wide_verify and a.lanes==10 and a.depth==2
  a.tok=SimpleNamespace(eos=2)
  with patch.object(nano.subprocess,'Popen',side_effect=Stop) as p:
   try:nano.Engine(a)
   except Stop:pass
   v=p.call_args.args[0]
   host=Path(v[0]).resolve()
   assert host==(W.parent/bank/'vj_m5n_engine').resolve()
   assert host.read_bytes()==(W/'checks/sparse'/bank).read_bytes()
   assert v[v.index('--lanes')+1]=='10' and v[v.index('--max-k')+1]=='2'
   assert '--wide-verify' in v and '--retain-two' in v and '--share-prefix' in v
   draft=(production/v[v.index('--draft-map')+1]).resolve();ids=list(map(int,draft.read_text().split()))
   assert len(ids)==len(set(ids))==65536 and 0==min(ids) and max(ids)<262144
   print(name,'passed',profile,host,cmd[0],draft,hashlib.sha256(draft.read_bytes()).hexdigest())
 with patch.object(sys,'argv',argv),patch.object(nano,'serve',side_effect=dry):nano.main()
