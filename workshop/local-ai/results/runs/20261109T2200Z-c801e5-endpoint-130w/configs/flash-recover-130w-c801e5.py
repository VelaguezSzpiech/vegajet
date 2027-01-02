import json, subprocess, threading, time, urllib.request
from pathlib import Path
root=Path('$HOME/local-ai')
dev=Path('/sys/bus/pci/devices/<pci-0b>')
hw=next((dev/'hwmon').glob('hwmon*'))
for service in ('mi50-guard','mi50-fan-curve'):
    subprocess.run(['systemctl','is-active','--quiet',service],check=True)
assert not (root/'run/TRIPPED').exists()
assert not (root/'run/NO-GPU-STOP').exists()
assert time.time()-(root/'run/heartbeat').stat().st_mtime<120
assert int((hw/'power1_cap').read_text())==130000000
subprocess.run(['systemctl','--user','start','strata-coder'],check=True)
started=time.monotonic()
while time.monotonic()-started<100:
    if (root/'run/TRIPPED').exists(): raise RuntimeError('guard tripped during startup')
    try:
        with urllib.request.urlopen('http://127.0.0.1:8080/v1/models',timeout=2) as r:
            models=json.load(r)
        print('ENDPOINT_READY '+json.dumps(models),flush=True)
        break
    except (OSError,ValueError): time.sleep(1)
else:
    subprocess.run(['systemctl','--user','stop','strata-coder'])
    raise RuntimeError('endpoint startup timeout')
response={}; errors=[]
def request():
    try:
        payload={'model':'flash-next-coder','messages':[{'role':'user','content':'Write a Python function that implements binary search and explain its bounds and termination.'}],'max_tokens':256,'temperature':0,'stream':False,'reasoning_effort':'none'}
        req=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=90) as r: response.update(json.load(r))
    except Exception as exc: errors.append(str(exc))
worker=threading.Thread(target=request,daemon=True); worker.start()
samples=[]
while worker.is_alive():
    if (root/'run/TRIPPED').exists():
        subprocess.run(['systemctl','--user','stop','strata-coder'])
        raise RuntimeError('guard tripped; no automatic retry')
    samples.append({'sclk_mhz':int((hw/'freq1_input').read_text())/1e6,'mclk_mhz':int((hw/'freq2_input').read_text())/1e6,'junction_c':int((hw/'temp2_input').read_text())/1000,'busy_pct':int((dev/'gpu_busy_percent').read_text())})
    time.sleep(.5)
assert not errors,errors
assert not (root/'run/TRIPPED').exists(),'guard latched'
assert response.get('choices'),response
(root/'run/flash-recover-130w-c801e5-response.json').write_text(json.dumps(response,indent=2))
(root/'run/flash-recover-130w-c801e5-clocks.json').write_text(json.dumps(samples,indent=2))
print('GENERATION_OK '+json.dumps({'usage':response.get('usage'),'finish':response['choices'][0].get('finish_reason'),'max_sclk_mhz':max(s['sclk_mhz'] for s in samples),'max_mclk_mhz':max(s['mclk_mhz'] for s in samples),'peak_junction_c':max(s['junction_c'] for s in samples),'content_prefix':response['choices'][0]['message'].get('content','')[:160]}),flush=True)
print('LEFT_ONLINE_FOR_OMP cap=130W guard=active latch=absent',flush=True)
