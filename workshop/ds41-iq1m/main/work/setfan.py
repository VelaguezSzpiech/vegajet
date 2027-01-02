# Waits (read only) for the user's own Vifte switch, then changes one curve through Vifte's Claude interface.
import sys,time,json,glob
sys.path.insert(0,'/opt/vifte')
from vifte.client import Client
end=time.time()+12*3600
while not json.load(open('/var/lib/vifte/state.json')).get('mcp_enabled'):
    if time.time()>end: sys.exit('switch still off after 12 h, nothing changed')
    time.sleep(3)
c=Client(); call=lambda n,**a: c.call('mcp_call',name=n,args=a)['result']
name='MI50 shared blower · hottest GPU'
print('before',json.dumps(call('get_curve',name=name),ensure_ascii=False)[:600])
call('update_curve',name=name,temperature_source='Mix/MI50 hottest junction',points=[[20,30],[48,30],[55,60],[62,100]],
     hysteresis=dict(up=1,down=2,response_up=1,response_down=4,ignore_at_limits=True))
time.sleep(12)
base=[p for p in glob.glob('/sys/class/hwmon/hwmon*') if open(p+'/name').read().strip()=='it8686'][0]
rpm=int(open(base+'/fan3_input').read())
print('after',json.dumps(call('get_curve',name=name),ensure_ascii=False)[:600]); print('blower rpm',rpm)
if rpm<300: call('undo'); sys.exit('blower did not spin up, change undone')
print(call('save_configuration'))
