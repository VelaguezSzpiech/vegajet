"""Compare tokens/step of two draft-row files (old/new) against cap greedy tokens; CPU only.
usage: hits_compare.py CAP ANCHOR_DIR OLD_X NEW_X [CPU_X]"""
import sys, runpy, numpy as np, torch
from pathlib import Path
sys.argv_save = list(sys.argv)
capf, adir, oldf, newf = sys.argv[1:5]
cpuf = sys.argv[5] if len(sys.argv) > 5 else None
sys.path[:0] = ['/srv/dev/projects/ds41-iq1m/', '/srv/dev/projects/ornith-prefill-68222e/ornith-mi50-engine-68222e/engine/source/tools/dsv41']
sys.argv = ['score.py', 'dspark']
g = runpy.run_path('/srv/dev/projects/ds41-iq1m/draft/score.py', run_name='lib')
import dspark_ref as ref
n, p, d = g['cap'](capf)
a = torch.from_numpy(np.fromfile(Path(adir) / 'anchor.bin', np.int32)).long()
ck = ref.Ckpt(Path('$MNT/e/models-test/deepseek-v4.1-flash-1214'))
nw = ck.get('mtp.2.norm.weight'); me = ck.get('mtp.2.markov_head.embed.weight'); mh = ck.get('mtp.2.markov_head.head.weight')
pos = a[:, None] + torch.arange(5)
e = me[d['ids'][pos].flatten().long()]
def rows(f):
    return torch.from_numpy(np.fromfile(f, np.float32)).view(-1, 5120)
def tok(x):
    t = g['head'](ref.rms(x, nw, 1e-20), lambda i, m: e @ mh[i:i+m].T).view(-1, 5)
    ok = (t == d['ids'][pos + 1]).long().cumprod(1)
    return t, 1 + ok.sum(1).float()
t_old, s_old = tok(rows(oldf))
t_new, s_new = tok(rows(newf))
t_cpu = s_cpu = None
if cpuf and Path(cpuf).exists():
    t_cpu, s_cpu = tok(rows(cpuf))
def stat(v):
    v = v.double(); return '%.3f +- %.3f (sd %.3f, min %.0f, max %.0f)' % (v.mean(), v.std(unbiased=True) / np.sqrt(len(v)), v.std(unbiased=True), v.min(), v.max())
dlt = s_new.double() - s_old.double()
nz = int((dlt != 0).sum())
print('MEASURED', Path(capf).stem, 'anchors', len(a),
      '| old', stat(s_old), '| new', stat(s_new),
      '| new-old %.4f +- %.4f (sd %.3f, %d nonzero, pos %d neg %d)' % (dlt.mean(), dlt.std(unbiased=True)/np.sqrt(len(dlt)), dlt.std(unbiased=True), nz, int((dlt>0).sum()), int((dlt<0).sum())),
      '| same token old-vs-new %.4f' % (t_old == t_new).float().mean())
if s_cpu is not None:
    dc = s_new.double() - s_cpu.double(); do = s_old.double() - s_cpu.double()
    print('MEASURED', Path(capf).stem, 'CPU', stat(s_cpu),
          '| old-cpu %.4f +- %.4f | new-cpu %.4f +- %.4f' % (do.mean(), do.std(unbiased=True)/np.sqrt(len(do)), dc.mean(), dc.std(unbiased=True)/np.sqrt(len(dc))))
