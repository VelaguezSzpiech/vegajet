# waits while a program holds two or more cards (simulations pause then); at most 15 s since 26 Dec 04:23 (coordinator: cards are busy without a break, the check starved; nice 19 and own cores stay)
import json,subprocess,time
end=time.time()+15
while time.time()<end:
    j=json.loads(subprocess.run(['gpuq','status'],capture_output=True,text=True).stdout or '{}').get('jobs',[])
    if not any(x.get('state') not in ('waiting','done','finished','failed','cancelled') and len(x.get('cards') or [])>1 for x in j): break
    time.sleep(5)
