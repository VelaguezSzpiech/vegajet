# Keep only the screen-positive arm as a patch against the lane base.
from pathlib import Path
import difflib
w=Path(__file__).absolute().parent
kern='ops/kernels/q4/vj_q4_mix.hip';rt='tools/q4/q4_runtime.hpp';probe='swarm-probe/mix_twins.cpp'
a=(w/'r8-combo.hip').read_text().split('// A whole normalization group')[0].rstrip()+'\n'
b=(w/'r8-runtime.hpp').read_text().replace('hc_five, hc_ahead, hc_twins8','hc_twins8').replace(' || std::getenv("VJ_Q4_MIX_LOCAL")','')
b=''.join(l for l in b.splitlines(True) if not l.strip().startswith(('hc_five =','hc_ahead =','const char* local = R.k.mix_duo_')))
i=b.index('            if (local && std::atoi(local)'); j=b.index('R.q.dispatch(R.k.hc_down_quarter[k]',i)
b=b[:i]+'            '+b[j:]
with (w/'twins8.patch').open('w') as f:
 for path,text in [(kern,a),(rt,b),(probe,(w/'r8-final.cpp').read_text())]:
  old=(w.parent/'src'/path); before=old.read_text() if old.exists() else ''
  f.writelines(difflib.unified_diff(before.splitlines(True),text.splitlines(True),'a/'+path if before else '/dev/null','b/'+path))
