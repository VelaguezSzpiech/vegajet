from pathlib import Path
import struct,hashlib,subprocess,sys,os,json
w=Path(__file__).absolute().parent
os.chdir(w)
assert os.environ.get('VJ_ALLOW_GPU')=='0'
b=w.parent
r=b.parent/'release/work'
g=r/'n32sparse'
stage=w/'stage-bench'
def match(a,b):
 assert a.read_bytes()==b.read_bytes(),(a,b)
arm=sys.argv[1]
assert arm in ('q8','turbo','turbo0','max')
assert 'CPU cases passed' in Path('test.log').read_text()
assert '21 polls, 0 bad' in Path('poll-bench.log').read_text()
assert len(json.loads(Path('dispatch.json').read_bytes())['lookup'])==37
assert Path('gate/wide.log').read_text().startswith('1 of 1 functions')
assert 'TERMINAL_DRAIN' not in Path('tile/test/v000.gate').read_text()
assert 'PASS(<=40' in Path('tile/test/v000.gate').read_text()
for f in g.glob('*.co'):
 match(f,stage/f.name)
i=r/'n32sparse-i8'
for f in i.glob('*.co'):
 remap={'long20_vj_m5n_i8down4.co':'long20_golden_down4.co','long20_vj_m5n_i8down8.co':'long20_golden_down8.co','long20_vj_m5n_row_mix_i8.co':'long20_golden_mix.co'}
 match(f,stage/remap.get(f.name,f.name))
for f in (b/'path-a/turbo-max').glob('*.co'):
 if f.name not in ('long20_vj_m5n_r30_7.co','long20_vj_m5n_packed_score_coarse.co','long20_vj_m5n_packed_score_fine.co'):match(f,stage/f.name)
match(stage/'long20_swarm_strip.co',w/'tile/test/v000.hsaco')
match(stage/"long20_vj_m5n_stamp.co",b/"bench-path-a/long20_vj_m5n_stamp.co")
assert {f.name for f in (b/"bench-path-a").glob("*.co")}<={f.name for f in stage.glob("*.co")}
match(Path('batch/truth.i32'),r/'ten100.xSt4H2/truth.i32')
assert len(Path('batch/truth.i32').read_bytes())==2560
prefix=249984
arms=0;turns=0;key=None
for line in Path('live.plan').read_text().splitlines():
 if line=='short':
  assert prefix==249984
  prefix=8160;key=None;continue
 if line.startswith('variant '):
  v,t,key=line.split();assert key in ('base','turbo0','q8','turbo','max');arms+=1;continue
 rec,op,label,c,k,n,scale=line.split();c,k,n=map(int,(c,k,n));turns+=1
 assert key and rec=='measure' and 0<c<=10 and float(scale) in (0,.85)
 if op in ('step','tags','teacher','native'):
  assert prefix==249984
  continue
 for i in range(c):
  x=Path('inputs',label+'.'+str(i)+'.ids').read_bytes()
  assert len(x)>0 and not len(x)%4 and len(x)//4+prefix+n<=250880
  assert max(struct.unpack('%dI'%(len(x)//4),x))<262144
print(arm,arms,turns,'PASS')
