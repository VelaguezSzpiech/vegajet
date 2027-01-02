import json, time, urllib.request, subprocess
from pathlib import Path
root=Path('$HOME/local-ai')
fan=next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='it8686')
assert (fan/'pwm4_enable').read_text().strip()=='1'
assert not (root/'run/TRIPPED').exists()
for service in ('mi50-fan-curve','mi50-guard'):
    subprocess.run(['systemctl','is-active','--quiet',service],check=True)
req=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=json.dumps({'model':'flash-next-coder','messages':[{'role':'user','content':'Write a short Python binary search function.'}],'max_tokens':64,'temperature':0,'reasoning_effort':'none'}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=60) as response: body=json.load(response)
assert body['choices'][0]['message'].get('content'),body
rpm=0
for _ in range(16):
    rpm=int((fan/'fan4_input').read_text())
    if rpm>0: break
    time.sleep(.25)
assert rpm>0,'GPU fan4 did not report rotation after generation'
assert not (root/'run/TRIPPED').exists(),'guard trip'
print('FAN4_ENDPOINT_SMOKE_PASS',json.dumps({'fan4_rpm':rpm,'pwm4':int((fan/'pwm4').read_text()),'usage':body.get('usage'),'reply':body['choices'][0]['message']['content'][:120]}),flush=True)
