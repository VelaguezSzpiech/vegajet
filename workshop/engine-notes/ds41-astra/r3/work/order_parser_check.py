import os,subprocess
from pathlib import Path
b=Path(__file__).parent/'b/order1/iq'
base=os.environ.copy();base.update(VJ_ALLOW_GPU='0',VJ_IQ_SWEEP_OPTS='0x5f597ffe,0x5f597ffe',VJ_FLOW_ARMS='1')
cmd=[str(b),'--dry','missing.gguf','missing.place','missing-modules','missing.in','1200']
for setting,expected in [(None,'too few VJ_FLOW_ARMS'),('0,1','too few VJ_FLOW_ARMS'),('1,0','too few VJ_FLOW_ARMS'),('','one entry'),('1','one entry'),('0,1,1','one entry'),('0,','empty'),('2,0','comma-separated'),('10,0','comma-separated'),('1,,0','comma-separated'),('1;0','comma-separated')]:
 env=base.copy();env.pop('VJ_IQ_SWEEP_EXPERT_ORDER',None)
 if setting is not None:env['VJ_IQ_SWEEP_EXPERT_ORDER']=setting
 p=subprocess.run(cmd,env=env,text=True,capture_output=True)
 assert p.returncode==2 and expected in p.stderr,(setting,p.returncode,p.stderr)
 print('PASS',repr(setting),p.stderr.strip())
print('PASS all 11 parser admission cases before any device or model access')
