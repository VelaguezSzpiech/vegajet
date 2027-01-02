import sys, subprocess, numpy as np, os, json
from pathlib import Path
sys.path[:0]=['src/tools/m5n','src/tests']
import teacher_gate as tg, fast_report as fr, fast_score as fs, fast_mri as fm
from test_m5n_fast_workflows import sample
D=Path('synthetic')
def run(plan,ok=False):
 p=D/'probe.plan';p.write_text(plan+'\n');r=subprocess.run(['./bench_cpu',p],capture_output=True,text=True);assert r.returncode==(0 if ok else 2),(r.returncode,r.stderr[-250:]);print(plan.replace('\n',';')[:64],r.returncode,r.stderr.splitlines()[-1])
for m in range(1,31):
 run('load 1047552\nverify fixed 1 %d 24 0'%m,True)
for p in ['verify fixed 1 1 1 0','load 7','load 8192\nverify fixed 1 31 1 0','load 8192\nverify fixed 4 3 2 0','load 1047552\nverify fixed 4 4 1 0','load 1047552\nverify fixed 1 1 256 2','load 8192\ncapture fixed 1 1 1 0','load 8192\ndecode prose 1 4 256 0','load 8192\nfeatures prose 1 6 256 0','load 249984\nteacher fail 4 1 159 0','load 249984\ntruth control 4 1 160 0','load 1047552\ndecode prose 1 0 992 0','load 8192\nverify fixed 1 30 26 0']:
 run(p)
run('load 1047552\ndecode prose 1 0 991 0',True)
for p in D.glob('*.ids'):
 v=np.fromfile(p,'<i4');assert len(v) and v.min()>=0 and v.max()<262144
print('IDs checked',len(list(D.glob('*.ids'))))
for f in D.glob('*.mtp'):
 t=np.loadtxt(f);assert t.shape==(255,24) and np.all(t[:-1,-1]==t[1:,1]);assert t[0,0]==int(f.stem.split('-')[0])+(D/(f.stem.split('-')[1]+'.1.ids')).stat().st_size//4
print('MTP alignment OK',len(list(D.glob('*.mtp'))))
ref=tg.trace(D/'249984-control.f32',4);truth=np.fromfile(D/'truth.i32','<i4');other=tg.trace(D/'249984-q8w3.f32',4)
def rejects(fn):
 try:fn()
 except ValueError as ex:print('rejected',ex);return
 raise AssertionError('not rejected')
rejects(lambda:tg.trace(D/'249984-control.f32',10)); wrong=truth.copy();wrong[0]+=1;rejects(lambda:tg.compare(ref,other,wrong))
f=D/'249984-q8w3.f32';a=np.memmap(f,mode='c',dtype=np.dtype([('i','<i4'),('t','<i4'),('x','<f4',(262144,))]));a['x'][0,-1]=np.nan;rejects(lambda:tg.compare(ref,(a['x'],other[1]),truth))
log=D/'malformed.log';log.write_text(sample());raw,=fr.parse(log);test,=fr.parse(log);test['results'][0]['ids'][7]=100;test['splits'][0]=dict(at=7,raw=7,choice=100,rank=95000,gap=99.0);print('non-near split compare returns:',fr.compare(raw,test))
log.write_text(''.join(sample(k).replace('"accepted": 127','"accepted": 127').replace('"k_hist": [1, 127]','"k_hist": [0, 0]').replace('"ids": [0,','"ids": [999999,') for k in ('prose','code','edit')));print('bad scorer result',fs.evaluate(log,dict(width=1,contexts=[8192])))
ref=dict(stop=8192,m=2,steps=[(1.,(3,4))],ms=2.,span=1.5);tags=[dict(rank=0,layer=2,kernel='vj_m5n_idx_select',names='-',ms=1.6,count=1.,weights=862000)];print('single rank partial MRI result:',fm.summarize(ref,dict(ref,tags=tags),862)[1]);
