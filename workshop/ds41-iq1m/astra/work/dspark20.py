from ram_t1_weights import *
import math,subprocess
root=next(Path('/srv/ai/work').glob('*iq1m'))
require((root/'VERIFIED').is_file() and not list(root.glob('*.aria2')),'unverified')
with next(root.glob('dspark*.gguf')).open('rb') as r:
 ts=list(header(r));print('MEASURED metadata tensors',len(ts),'header_end',r.tell())
experts=dense=0
for name,(p,sh,kind,off) in ts:
 if kind==39:
  assert '_exps.weight' in name and sh[0]==128
  experts+=math.prod(sh)//128*44//32*17
 else:dense+=math.prod(sh)*{0:4,30:2}[kind]
print('DERIVED experts44 MXFP4',experts,'dense as stored',dense)
for n in (263,273,275):
 cfg={'cards_experts_per_layer':n,'extra_bytes':[experts//3]*3}
 f=Path(f'dspark44-{n}.json');f.write_text(json.dumps(cfg))
 result=subprocess.run(['../../gate/math_engine/iron-rule','ram','--model','ds41_iq1m_tp3','--config',str(f)],text=True,capture_output=True)
 assert result.returncode in (0,2)
 Path(str(f)+'.log').write_text(result.stdout)
 o=json.loads(result.stdout);m=o['memory'];print('DERIVED experts only',n,'aggregate headroom',3*m['card_limit_bytes']-sum(m['cards_bytes']),o['status'],o['reject_reasons'])
