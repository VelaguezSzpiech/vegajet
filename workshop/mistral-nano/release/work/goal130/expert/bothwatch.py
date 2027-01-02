import os,sys,subprocess,time
from pathlib import Path
sys.path.insert(0,'$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor
job=monitor.gpuq('verify')['job']
if job['power_cap']!=175 or job['mclk_mhz']!=1140 or job['cards']!=[0]:raise ValueError('wrong lease')
monitor.BDFS=('0c',)
monitor.telemetry(175)
model,=Path('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4').glob('*.gguf')
p=subprocess.Popen(['./bothbench',str(model),'../../ten100.xSt4H2/blk10.bin','--screen'])
peak=[0.0,0.0,0.0]
try:
 while p.poll() is None:
  j,m=monitor.telemetry(175)['0c']
  v=int(monitor.read(Path('/sys/bus/pci/devices/<pci-0c>/mem_info_vram_used')))/2**30
  if j>=88 or m>=71 or v>30.2:raise RuntimeError('temperature or memory limit')
  peak=[max(a,b) for a,b in zip(peak,[j,m,v])]
  time.sleep(.1)
 print('peak j/hbm/GiB',peak,flush=True)
 monitor.telemetry(175)
 sys.exit(p.returncode)
finally:
 if p.poll() is None:p.terminate();p.wait()
