"""Full-vocabulary scalar exact against the same histories the original score used."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from teacher_gate import trace,compare,passes_teacher
w=Path(__file__).resolve().parent
b=w.parent
def data(tag):return trace(b/'bench'/('249984-'+tag+'.f32'),4)
def evaluate(ref,names):
    teacher=data(ref)
    scores,order=teacher
    truth=np.argmax(scores,axis=1)[order].astype('<i4')
    assert truth.shape==(640,)
    path=w/(ref+'-top.i32')
    if not path.exists():truth.tofile(path)
    assert np.array_equal(truth,np.fromfile(path,dtype='<i4'))
    report={}
    for name in names:
        a=compare(teacher,data(name),truth)
        report[name]=dict(zip(('top1','kl','peak','max_abs'),a))
        report[name]['q8']=bool(passes_teacher(*a[:2],fast=True))
        print(ref,name,f'top1={a[0]}/640 KL={a[1]:.9g} peak={a[2]:.9g} max_abs={a[3]:.9g}',"PASS" if report[name]['q8'] else "FAIL",flush=True)
    return report
if __name__=='__main__':
    if len(sys.argv)>1:
        evaluate(sys.argv[1],sys.argv[2:])
    else:
        arms=['joint-j1w'+str(i) for i in range(1,5)]
        r={'exact':evaluate('exact-j1',['ib1wide','frozen-j1','batch-j1','exact-batch-j1']+arms),
           'frozen':evaluate('frozen-j1',['batch-j1']+arms)}
        (w/'quality.json').write_text(json.dumps(r,indent=2))
