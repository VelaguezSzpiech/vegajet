"""One isolated Card-0 lease. Watch swap, RAS and total physical HBM."""
import os,signal,subprocess,sys,time,json,runpy
from pathlib import Path
w=Path(__file__).absolute().parent
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor as guard
guard.BDFS=(guard.BDFS[0],)
require=guard.require
j=guard.gpuq("verify")["job"]
require(j['cards']==[0] and j['power_cap']==175 and j['mclk_mhz']==1140,'allocation')
print('GRANT',j,flush=True)
os.chdir(w)
os.environ.update(B=str(w.parent),A='/srv/ai/work/nano-fast',P='/srv/dev/projects/m5n-fast',VJ_HEAT_FILE=str(w/'qat.heat'))
tr=runpy.run_path(str(w.parent/'early-vrmem'))
tr['start']()
def swap(pid):
 try:
  root=Path('/proc')/str(pid)
  s=sum(int(l.split()[1])for l in (root/'status').read_text().splitlines()if l.startswith('VmSwap:'))
  return s+sum(swap(int(x)) for x in (root/'task'/str(pid)/'children').read_text().split())
 except (FileNotFoundError,ProcessLookupError):
  return 0
def sample(pid=0):
 reading=guard.telemetry(175)
 vr=tr['raw']()
 use=int(guard.read(Path('/sys/bus/pci/devices/<pci-0c>/mem_info_vram_used')))/2**30
 sw=swap(pid)if pid else 0
 heat=w/'qat.heat'
 mem,junc,raw,pause=map(float,heat.read_text().split())
 require(0<=time.time()-heat.stat().st_mtime<3,'missing or stale heat signal')
 print(json.dumps([time.time(),use,reading,vr,sw,pause]),file=out,flush=True)
 require(use<1.8 and not sw,'training exceeded 1.8 GiB or swapped')
 require(mem<72 and junc<90 and 0<raw<126,'hardware stop')
 return vr,pause
def stop(*args):
 raise InterruptedError('guarded stop')
signal.signal(signal.SIGTERM,stop)
with open('qat.jsonl','x')as out:
 for i in range(60):
  if (w/'qat.heat').exists():break
  time.sleep(.1)
 require(sample()[1]==0,'heat not cleared')
 subprocess.run(['sha256sum','-c','--quiet','qat.inputs'],check=True)
 start=time.monotonic()
 with open('training.json','x')as results,open('training.stderr','x')as logs:
  child=subprocess.Popen(['bash',w/'native','live'],stdout=results,stderr=logs,start_new_session=True)
  paused=False
  try:
   while child.poll() is None:
    require(time.monotonic()-start<1650,'training deadline')
    _,hold=sample(child.pid)
    if paused != bool(hold):
     os.killpg(child.pid,signal.SIGSTOP if hold else signal.SIGCONT)
     paused=bool(hold)
    time.sleep(.12)
  finally:
   if child.poll()is None:
    os.killpg(child.pid,signal.SIGTERM)
    if paused:os.killpg(child.pid,signal.SIGCONT)
    try:child.wait(timeout=4)
    except subprocess.TimeoutExpired:
     os.killpg(child.pid,signal.SIGKILL)
     child.wait()
  sample()
  print('training subprocess seconds',time.monotonic()-start,flush=True)
  sys.exit(child.returncode)
