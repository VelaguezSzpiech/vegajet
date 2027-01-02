"""Use the protected launcher's own command on the staged thermal monitor."""
import os,sys,shlex,subprocess,socket
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
m=b.parent
r=m/'release'
p=Path('/srv/dev/projects/m5n-fast/tools/m5n')
mode=sys.argv[1]
assert mode in ('q8','turbo')
l=Path('$HOME/.local/bin')/('nano-swarm-turbo' if mode=='turbo' else 'nano-swarm')
ref=l.read_text()
bank='n32sparse-i8' if mode=='turbo' else 'n32sparse'
session='sessions-turbo' if mode=='turbo' else 'sessions'
assert f'bank={bank};'in ref and session in ref and f'profile={mode}'in ref
assert (m/l.name).read_bytes()==l.read_bytes()
def call(*args,**kwargs):subprocess.run(args,check=True,**kwargs)
call('bash',b/'protect','before golden '+mode)
call('sha256sum','-c','--quiet','SHA256SUMS',cwd=r/'work'/bank)
start=ref.index('exec gpuq run ')
args=shlex.split(ref[start:].replace(chr(92)+'\n',' '))[1:]
assert args[0:2]==['gpuq','run'] and args[-4:]==['--','$bank','$sessions','$profile']
assert args[args.index('--cards')+1]=='0,1,2' and args[args.index('--power-cap')+1]=='175'
assert args[args.index('--max-sec')+1]=='1800' and '--stop-on-disconnect'in args
pos=args.index('--')+1
assert args[pos:pos+2]==['bash','-ec'] and 'gpuq verify' in args[pos+2] and '../../src/tools/m5n/nano.py' in args[pos+2]
args[-3:]=[bank,session,mode]
args[args.index('--desc')+1]=f'Golden Nano {mode} regression, ten slots, three cards and guarded live clients.'
session_dir=r/'work/production'/session
assert session_dir.is_dir()
path=w/'proof'/('golden-'+mode+'.jsonl')
assert not path.exists()
args[pos:pos]=['$HOME/.local/bin/vj','heat-guard','--','python3','-IB',str(p/'fast_ops/monitor.py'),str(path)]
os.chdir(r/'work/production')
print('Exact protected argv and additional monitoring',shlex.join(map(str,args)),flush=True)
if sys.argv[2:]==['--plan']:sys.exit(0)
assert sys.argv[2:]==['--live'] and not os.getenv('VJ_ALLOW_GPU')=='0'
with socket.socket() as sock:
 sock.settimeout(1)
 if sock.connect_ex(('127.0.0.1',8137))==0:sys.exit('Port busy')
call('gpuq','explain','--cards','0,1,2')
call('python3','-IB',b/'ras-check')
call('python3','-IB',b/'early-vrmem')
os.execv('/usr/local/bin/gpuq',args)
