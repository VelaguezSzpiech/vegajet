from pathlib import Path
import os
p=Path(os.environ['P'])/'ops/kernels/m5n/vj_m5n_quick_row.hip'
s=p.read_text()
a=Path('../../agents/cquick/quick.hip').read_text()
i=s.index('extern "C"')
j=s.index('    const unsigned g=',i)
s=s[:i]+'''#ifdef M5N_TAIL_QUICK
#include "vj_m5n_mass.hiph"
struct TailQuick { Stage1LanesKA a; unsigned cap; };
static_assert(sizeof(TailQuick) == 576 && __builtin_offsetof(TailQuick, cap) == 568);
extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_tail_quick(const TailQuick) {
    const auto* pkt=VJ_KERNARG(TailQuick);
    const auto* k=&pkt->a;
#else
'''+s[i:j]+'''#endif
'''+s[j:]
i=s.index('        if(l<10) {')
j=s.index('    } else if (w<=12)')
body=a[a.index('        float mw ='):a.index('    } else if (w <= 12)')].replace('m5n::prune_tail_wave(mw, l, k->cap)','m5ntail::prune_tail_wave(mw, l, pkt->cap)')
s=s[:i]+'#ifdef M5N_TAIL_QUICK\n'+body+'#else\n'+s[i:j]+'#endif\n'+s[j:]
p.write_text(s)
