import sys,types,subprocess,signal,time,contextlib,io
from pathlib import Path
# No process, sysfs, telemetry or queue calls: synthetic dependency only.
script=compile(Path('../monitor.py').read_text(),'../monitor.py','exec')
for case in ['ok','badgrant','excess','ras','exit']:
    events=[]
    def require(test,why):
        if not test:raise RuntimeError(why)
    def telemetry(watts):
        events.append('sample'); assert watts==175
        if case=='ras' and 'launch' in events:raise RuntimeError('RAS')
        return {}
    def read(path):return str((31 if case=='excess' and 'launch' in events else 30)*2**30)
    sys.modules['monitor']=types.SimpleNamespace(require=require,telemetry=telemetry,read=read,BDFS=['0c','45','48'],gpuq=lambda op:{'job':{'cards':[0,1,2],'power_cap':170 if case=='badgrant' else 175,'mclk_mhz':1140}})
    class Child:
        returncode=None
        def __init__(self,args):events.append('launch')
        def poll(self):
            if events.count('sample')>=2 and 'stop' not in events and case in ('ok','exit'):self.returncode=6 if case=='exit' else 0
            return self.returncode
        def terminate(self):events.append('stop')
        def wait(self):events.append('wait')
    subprocess.Popen=Child;time.sleep=lambda x:None
    sys.argv=['monitor.py',case+'.jsonl','not-an-engine']
    try:
        with contextlib.redirect_stdout(io.StringIO()):exec(script,{})
    except RuntimeError as err:
        assert str(err)=={'badgrant':'wrong grant','excess':'VRAM ceiling','ras':'RAS'}[case]
        if case=='badgrant':assert not events
        else:assert events[-2:]==['stop','wait']
    except SystemExit as result:assert result.code=={'ok':0,'exit':6}[case]
    else:raise AssertionError()
    print(case,events)
