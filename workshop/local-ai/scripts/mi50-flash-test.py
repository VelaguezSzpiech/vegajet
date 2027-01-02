#!/usr/bin/env python3
import argparse, csv, json, os, socket, statistics, subprocess, threading, time
import urllib.request, urllib.error
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['bench','server'],required=True)
ap.add_argument('--label',required=True)
ap.add_argument('--mixed',action='store_true')
ap.add_argument('--ncmoe',type=int,default=10)
ap.add_argument('--split',default='42,6')
ap.add_argument('--threads',type=int,default=16)
ap.add_argument('--depth',default='4096')   # comma list is passed straight to llama-bench -d
ap.add_argument('--request',default='results/flash-20261108-114215-server64k.request.json')
ap.add_argument('--extra',default='')
ap.add_argument('--cap',type=int,default=200)
ap.add_argument('--tjct',type=float,default=90)
ap.add_argument('--tedge',type=float,default=80)
ap.add_argument('--pbench',type=int,default=512)
ap.add_argument('--nbench',type=int,default=128)
ap.add_argument('--reps',type=int,default=1)
ap.add_argument('--dev',default=None)
ap.add_argument('--model',default=None)
ap.add_argument('--host',action='store_true')
ap.add_argument('--hostbin',default='$HOME/src/llama.cpp/build/bin')
ap.add_argument('--ctx',default='65536')
a=ap.parse_args()
root=Path('$HOME/local-ai')
dev=None; gpu=None
for d in sorted(Path('/sys/class/drm').glob('card*/device')):
 if d.joinpath('vendor').exists() and d.joinpath('vendor').read_text().strip()=='0x1002':
  hs=[p for p in (d/'hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='amdgpu'] if (d/'hwmon').exists() else []
  if hs: dev, gpu = d, hs[0]; break
if gpu is None: raise SystemExit('no amdgpu hwmon found')
fan=next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='it8792')
image='sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c'
model='$AI_MODELS/flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf'
stamp=time.strftime('%Y%m%d-%H%M%S',time.gmtime())
prefix=root/'results'/f'flash-{stamp}-{a.label}'
name=f'mi50-flash-{stamp}-{a.label}'
state={'outcome':'running','phase':'startup'}
rows=[]; turns=[]; stop=threading.Event()
nv={}; nv_updated=0

def sample():
 global nv,nv_updated
 now=time.time()
 if a.mixed and now-nv_updated>=5:
  out=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,memory.used,clocks.gr,clocks.mem,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5)
  vals=[float(x.strip()) for x in out.strip().split(',')]
  nv=dict(zip(['nv_temp_c','nv_power_w','nv_vram_mib','nv_core_mhz','nv_mem_mhz','nv_busy_pct'],vals)); nv_updated=now
 # gpu_metrics v1.0: 6 u16 temps @16 (edge,hotspot,mem,vrgfx,vrsoc,vrmem), 3 u16 activities @28,
 # u16 socket power @34, u32 throttle_status @68 (audit round 5)
 gm={}
 try:
  blob=(dev/'gpu_metrics').read_bytes()   # lives in the PCI device dir, not under hwmon/
  if len(blob)>=72:
   u16=lambda off: int.from_bytes(blob[off:off+2],'little')
   gm={'vrgfx_c':u16(22)/1000,'vrsoc_c':u16(24)/1000,'vrmem_c':u16(26)/1000,
       'gfx_act_pct':u16(28),'umc_pct':u16(30),'mm_pct':u16(32),
       'sock_power_w':u16(34)/1000,'throttle':int.from_bytes(blob[68:72],'little')}
 except OSError:
  pass
 s={'epoch':now,'phase':state['phase'],'edge_c':int((gpu/'temp1_input').read_text())/1000,'junction_c':int((gpu/'temp2_input').read_text())/1000,'hbm_c':int((gpu/'temp3_input').read_text())/1000,'power_w':int((gpu/'power1_input').read_text())/1e6,'sclk_mhz':int((gpu/'freq1_input').read_text())/1e6,'mclk_mhz':int((gpu/'freq2_input').read_text())/1e6,'busy_pct':int((dev/'gpu_busy_percent').read_text()),'vram_mib':int((dev/'mem_info_vram_used').read_text())/2**20,'fan_mode':int((fan/'pwm2_enable').read_text()),'fan_rpm':int((fan/'fan2_input').read_text()),'cap_w':int((gpu/'power1_cap').read_text())/1e6,'guard_age':now-float((root/'run/heartbeat').read_text())}
 s.update(gm)
 s.update(nv)
 return s

def fan_curve_owned():
 # mi50-fan-curve now owns it8792 pwm2 and deliberately leaves the fan stopped below a 43 C junction start
 # threshold (AGENTS.md, MI50 permanent cooling), so 0 RPM at idle is the healthy state, not a fault.
 try:
  return subprocess.run(['systemctl','is-active','--quiet','mi50-fan-curve'],
                        capture_output=True, timeout=5).returncode == 0
 except Exception:
  return False

def safety(s):
 if s['fan_mode'] not in (0,1) or (s['fan_rpm']<800 and not fan_curve_owned()): return 'fan safety stop'
 if s['cap_w']!=a.cap: return 'power cap changed'
 if s['guard_age']>5: return 'guard heartbeat stale'
 if s['edge_c']>=a.tedge or s['hbm_c']>=75 or s['junction_c']>=a.tjct: return 'MI50 thermal stop'
 if a.mixed and s['nv_temp_c']>=80: return '3070 thermal stop'
 return None

pre=sample()
assert safety(pre) is None,pre
assert max(pre[k] for k in ['edge_c','junction_c','hbm_c'])<60,pre
if a.mode=='server':
 with socket.socket() as sock: assert sock.connect_ex(('127.0.0.1',18110))!=0,'Test port busy'
cmd=['sudo','-n','docker','run','--rm','--name',name,'--network','host' if a.mode=='server' else 'none','--user',f'{os.getuid()}:{os.getgid()}','--group-add','992','--group-add','44','--device=/dev/kfd','--device=/dev/dri','-v','$HOME/src/llama.cpp/build/bin:/bin-llama:ro','-v','$MNT/d/LocalAI/models:/models:ro']
ld='/bin-llama:/opt/rocm-6.4.4/lib'
if a.mixed:
 cmd+=['--device=/dev/nvidia0','--device=/dev/nvidiactl','--device=/dev/nvidia-uvm','-v','/usr/local/cuda:/usr/local/cuda:ro','-v','/usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/driver/libcuda.so.1:ro','-v','/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.615.71.09:/driver/libnvidia-ptxjitcompiler.so.1:ro']
 ld+=':/usr/local/cuda/targets/x86_64-linux/lib:/driver'
devs=a.dev or (('ROCm0/CUDA0' if a.mode=='bench' else 'ROCm0,CUDA0') if a.mixed else 'ROCm0')
cmd+=['-e','LD_LIBRARY_PATH='+ld]
for _kv in filter(None, os.environ.get('MI50_ENV','').split(';')):
 cmd+=['-e',_kv]
cmd+=['--entrypoint','/bin-llama/llama-'+('bench' if a.mode=='bench' else 'server'),image,'-m',(a.model or model),'-dev',devs,'-ngl','99','-ncmoe',str(a.ncmoe),'-lm','mmap','-lzm','on','-fa','on','-t',str(a.threads),'-b','2048','-ub','512']
if a.mixed: cmd+=['-sm','layer','-ts',a.split.replace(',','/') if a.mode=='bench' else a.split]
if a.mode=='bench': cmd+=['-r',str(a.reps),'-o','json','-p',str(a.pbench),'-n',str(a.nbench),'-d',str(a.depth)]
else: cmd+=['-tb',str(a.threads),'-c',a.ctx,'-np','1','--fit','off','--jinja','--host','127.0.0.1','--port','18110']
import shlex
cmd+=shlex.split(a.extra)
if a.host:
 hostcmd=[a.hostbin+'/llama-'+('bench' if a.mode=='bench' else 'server'),'-m',(a.model or model),'-dev',devs,'-ngl','99','-ncmoe',str(a.ncmoe),'-lm','mmap','-lzm','on','-fa','on','-t',str(a.threads),'-b','2048','-ub','512']
 if a.mixed: hostcmd+=['-sm','layer','-ts',a.split.replace(',','/') if a.mode=='bench' else a.split]
 if a.mode=='bench': hostcmd+=['-r',str(a.reps),'-o','json','-p',str(a.pbench),'-n',str(a.nbench),'-d',str(a.depth)]
 else: hostcmd+=['-tb',str(a.threads),'-c',a.ctx,'-np','1','--fit','off','--jinja','--host','127.0.0.1','--port','18110']
 hostcmd+=shlex.split(a.extra); cmd=hostcmd
Path(str(prefix)+'.command.json').write_text(json.dumps(cmd,indent=2)+'\n')
start=time.time()
log=open(str(prefix)+'.log','w')
out=open(str(prefix)+'.bench.json','w') if a.mode=='bench' else log
proc=subprocess.Popen(cmd,stdout=out,stderr=log)

def kill_test():
 if a.host: proc.kill()
 else: subprocess.run(['sudo','-n','docker','kill',name],capture_output=True,timeout=20)

def monitor():
 pin_start=None
 with open(str(prefix)+'.csv','w') as f:
  writer=None
  while not stop.is_set():
   try:
    s=sample(); rows.append(s)
    if writer is None: writer=csv.DictWriter(f,fieldnames=list(s)); writer.writeheader()
    writer.writerow(s); f.flush(); why=safety(s)
    if s['busy_pct']>=90 and s['sclk_mhz']<=1000 and s['mclk_mhz']<=400:
     if pin_start is None: pin_start=time.time()
     elif time.time()-pin_start>=5: why='clock pin stop'
    else: pin_start=None
    if time.time()-start>1500: why='1500s deadline'
   except Exception as ex: why='telemetry failure: '+str(ex)
   if why:
    state['outcome']=why; kill_test(); return
   stop.wait(1)
thread=threading.Thread(target=monitor,daemon=True); thread.start()

def api(path,body=None,timeout=1200):
 req=urllib.request.Request('http://127.0.0.1:18110'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)
try:
 if a.mode=='bench':
  rc=proc.wait(timeout=1520)
  if state['outcome']=='running': state['outcome']='completed' if rc==0 else 'process failed'
 else:
  deadline=time.time()+240
  while True:
   if proc.poll() is not None: raise RuntimeError('server exited before readiness')
   if state['outcome']!='running': raise RuntimeError(state['outcome'])
   try:
    if api('/health',timeout=2).get('status')=='ok': break
   except (urllib.error.URLError,TimeoutError): pass
   if time.time()>deadline: raise TimeoutError('server readiness deadline')
   time.sleep(1)
  request=json.loads((root/a.request).read_text())
  messages=request['messages']
  print('READY',name,'context='+a.ctx+' prompt_tokens='+str(api('/v1/chat/completions/input_tokens',request)['input_tokens']),flush=True)
  for turn in range(3):
   state['phase']=f'turn{turn+1}'; t0=time.time()
   response=api('/v1/chat/completions',request)
   record={'turn':turn+1,'wall_s':round(time.time()-t0,2),'response':response}; turns.append(record)
   Path(str(prefix)+f'.turn{turn+1}.json').write_text(json.dumps(record,indent=2)+'\n')
   print('TURN',turn+1,'timings',response.get('timings'),'usage',response.get('usage'),'finish',response['choices'][0]['finish_reason'],flush=True)
   message=response['choices'][0]['message']; print('ANSWER',message.get('content'),flush=True)
   messages.append(message)
   if turn==0:
    messages.append({'role':'user','content':'Write a compact runnable unittest suite for the corrected page function: empty input, zero size, full page, short last page, start past end, and each negative argument. Use concrete expected lists and exception assertions. State both configuration constants again.'})
    request['max_tokens']=1536
   elif turn==1:
    messages.append({'role':'user','content':'Give only JSON with keys max_retries, queue_capacity, full_page, partial_page, zero_size. For full_page evaluate corrected page([10,20,30,40,50],1,3); partial_page uses start=4,size=3; zero_size uses start=1,size=0. Use the original configuration constants.'})
    request['max_tokens']=768
  state['outcome']='completed'
except Exception as ex:
 if state['outcome']=='running': state['outcome']=repr(ex)
 print('RUN_FAILURE',repr(ex),flush=True)
finally:
 if proc.poll() is None:
  (proc.terminate() if a.host else subprocess.run(['sudo','-n','docker','stop','-t','5',name],capture_output=True,timeout=20))
 try: rc=proc.wait(timeout=20)
 except subprocess.TimeoutExpired: kill_test(); proc.kill(); rc=proc.wait()
 stop.set(); thread.join(timeout=6); log.close()
 if out is not log: out.close()
loaded=[s for s in rows if s['busy_pct']>=10]
summary={'label':a.label,'command':cmd,'elapsed_s':round(time.time()-start,1),'outcome':state['outcome'],'returncode':rc,'samples':len(rows),'turns_completed':len(turns),'peaks':{k:max(s[k] for s in rows) for k in ['edge_c','junction_c','hbm_c','power_w','vram_mib']},'fan_modes':sorted(set(s['fan_mode'] for s in rows)),'fan_rpm_range':[min(s['fan_rpm'] for s in rows),max(s['fan_rpm'] for s in rows)],'loaded_clock_ranges':{k:[min(s[k] for s in loaded),statistics.median(s[k] for s in loaded),max(s[k] for s in loaded)] if loaded else [] for k in ['sclk_mhz','mclk_mhz']},'evidence_prefix':str(prefix)}
if a.mixed: summary['nvidia_peaks']={k:max(s[k] for s in rows) for k in nv}
Path(str(prefix)+'.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('FLASH_RESULT',json.dumps(summary),flush=True)
if a.mode=='bench' and rc==0:
 for row in json.loads(Path(str(prefix)+'.bench.json').read_text()): print('RATE',row['n_prompt'],row['n_gen'],row['n_depth'],row['avg_ts'],flush=True)
if state['outcome']!='completed': print(Path(str(prefix)+'.log').read_text()[-6000:],flush=True)
raise SystemExit(0 if state['outcome']=='completed' else 1)
