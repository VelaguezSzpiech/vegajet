"""Parse the live launcher's argument list, with no child process or network access."""
import os,sys,shlex,shutil,pathlib
from unittest.mock import patch
from types import SimpleNamespace
W=pathlib.Path(__file__).resolve().parents[2]
S=W.parents[1]/'src';T=S/'tools/m5n'
sys.path.insert(0,str(T))
import nano
launch=pathlib.Path(shutil.which('nano-swarm')).resolve()
assert launch==(T/'nano-swarm').resolve()
line=launch.read_text().split('exec python3 -B ',1)[1].replace('\\\n',' ').strip().rstrip("'")
production=(W/'../production').resolve()
argv=shlex.split(line.replace('$PWD',str(production)))
assert (production/argv[0]).resolve()==(T/'nano.py').resolve()
class Stop(Exception):pass
def dry(a):
 a.tok=SimpleNamespace(eos=2)
 with patch.object(nano.subprocess,'Popen',side_effect=Stop) as p:
  try:nano.Engine(a)
  except Stop:pass
  args=p.call_args.args[0]
  host=pathlib.Path(args[0]).resolve()
  assert host.is_file()
  assert args[args.index('--lanes')+1]=='10' and args[args.index('--max-k')+1]=='2'
  assert '--wide-verify' in args and '--retain-two' in args and '--share-prefix' in args
  assert (production/args[args.index('--draft-map')+1]).is_file()
  print('Production PATH',launch,'host',host)
  print('Final flags',' '.join(args[3:]))
  import hashlib
  h=hashlib.sha256(host.read_bytes()).hexdigest()
  if h=='8605e4760acc662cf768bf6a87b6b18959f1b14754bcc1e6553680cd280f8051':
   print('Verified n32fused host and K=2 policy 5')
  elif host.parent.name=='n32bank':
   print('Original n32bank host and K=2 baseline scheduler')
  else:
   raise ValueError(f'Additional release requires host symbol and scheduler review: {host}, SHA256 {h}')
with patch.object(sys,'argv',argv),patch.object(nano,'serve',side_effect=dry):nano.main()
