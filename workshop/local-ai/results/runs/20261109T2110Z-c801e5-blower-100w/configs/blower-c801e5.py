import json, time, threading, urllib.request, subprocess
from pathlib import Path
ROOT=Path('$HOME/local-ai')
OUT=ROOT/'run/blower-c801e5'
OUT.mkdir(exist_ok=True)
dev=Path('/sys/bus/pci/devices/<pci-0b>')
hw=next((dev/'hwmon').glob('hwmon*'))
fan=next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='it8792')
stop=threading.Event(); responses=[]; errors=[]
def worker():
    while not stop.is_set():
        try:
            with urllib.request.urlopen('http://127.0.0.1:8080/v1/models',timeout=2) as r:
                if r.status==200: break
        except Exception:
            time.sleep(1)
    n=0
    while not stop.is_set():
        n+=1
        prompt=f'Write a detailed Python implementation and explanation of a bounded LRU cache, including concurrency, expiration and tests. Variation {n}: use integer keys and discuss all failure cases. Continue until the implementation and explanations are complete.'
        payload={'model':'flash-next-coder','messages':[{'role':'user','content':prompt}], 'max_tokens':2048,'temperature':0,'stream':False}
        t=time.monotonic()
        try:
            req=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=180) as r: data=json.load(r)
            responses.append({'round':n,'elapsed_s':time.monotonic()-t,'response':data})
            (OUT/'responses.json').write_text(json.dumps(responses,indent=2))
        except Exception as e:
            errors.append(str(e));stop.set();break
start=time.monotonic(); reason='180-second bound'; samples=[]; low_since=None
try:
    assert not (ROOT/'run/NO-GPU-STOP').exists()
    assert not (ROOT/'run/TRIPPED').exists()
    assert int((hw/'power1_cap').read_text())==100000000
    subprocess.run(['systemctl','--user','start','strata-coder'],check=True)
    thread=threading.Thread(target=worker,daemon=True);thread.start()
    with (OUT/'safety.jsonl').open('w') as log:
        while time.monotonic()-start<180:
            now=time.monotonic()
            s={'elapsed_s':now-start,'edge':int((hw/'temp1_input').read_text())/1000,'junction':int((hw/'temp2_input').read_text())/1000,'hbm':int((hw/'temp3_input').read_text())/1000,'rpm':int((fan/'fan2_input').read_text()),'pwm':int((fan/'pwm2').read_text()),'power_w':int((hw/'power1_input').read_text())/1e6,'busy':int((dev/'gpu_busy_percent').read_text())}
            for key,file in [('sclk','pp_dpm_sclk'),('mclk','pp_dpm_mclk')]:
                active=next(x for x in (dev/file).read_text().splitlines() if '*' in x)
                s[key]=int(active.split()[1].lower().replace('mhz',''))
            samples.append(s);log.write(json.dumps(s)+'\n');log.flush()
            low=s['busy']>=90 and s['sclk']<=1000 and s['mclk']<=400
            low_since=(low_since or now) if low else None
            if s['junction']>=80 or max(s['edge'],s['hbm'])>=75: reason='conservative thermal stop';break
            if low_since and now-low_since>=2: reason='clock precursor';break
            if (ROOT/'run/TRIPPED').exists(): reason='guard latch';break
            if time.time()-(ROOT/'run/heartbeat').stat().st_mtime>10: reason='stale guard';break
            if int((hw/'power1_cap').read_text())!=100000000: reason='cap changed';break
            if s['busy']>=8 and s['rpm']==0 and now-start>5: reason='fan tach zero';break
            if stop.is_set(): reason='request failed';break
            time.sleep(0.5)
except Exception:
    reason='diagnostic exception'
    raise
finally:
    stop.set()
    cleanup=subprocess.run(['systemctl','--user','stop','strata-coder'],capture_output=True,text=True)
    result={'reason':reason,'duration_s':time.monotonic()-start,'completed_requests':len(responses),'errors':errors,'service_stop_exit':cleanup.returncode,'samples':len(samples)}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if reason!='180-second bound': raise SystemExit(2)
