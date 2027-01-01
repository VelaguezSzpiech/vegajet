from pathlib import Path
import os
p=Path(os.environ['P']);k=p/'ops/kernels/m5n'
def edit(path,*rs):
 s=path.read_text()
 for a,b in rs:
  assert s.count(a)==1,(a,path)
  s=s.replace(a,b)
 path.write_text(s)
(k/'vj_m5n_mass_abi.hpp').write_text('''// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
namespace m5ntail {
// Outside all partials for 32 rows, 10 items, 4 item slots and 4 chunks.
// A dropped expert must never read another session's data, even at weight 0.
inline constexpr unsigned zero_ref = 32 * 10 * 4 * 4;
}
''')
edit(k/'vj_m5n_mass.hiph',('#pragma once','#pragma once\n#include "vj_m5n_mass_abi.hpp"'))
edit(k/'vj_m5n_route.hip',('#define M5N_TAIL_ROUTE','#define M5N_TAIL_ROUTE\n#if defined(M5N_TAIL_DIRECT) && (!defined(M5N_DIRECT_ONLY) || !M5N_DIRECT_GROUPED12)\n#error Tail direct route requires the grouped scan\n#endif'),('Point them to an initialized, live expert.', 'Use the dedicated all-zero partial.'),('a.tokref[fi] = 0; continue;', 'a.tokref[fi] = m5ntail::zero_ref; continue;'),('r.tokref[row * 10 + l] = 0;', 'r.tokref[row * 10 + l] = m5ntail::zero_ref;'))
edit(k/'vj_m5n_quick_row.hip',('r.tokref[l] = 0u;', 'r.tokref[l] = m5ntail::zero_ref;'))
edit(p/'tools/m5n/vj_m5n_engine.cpp',('#include <map>','#include <map>\n#ifdef M5N_TURBO_MAX\n#include "ops/kernels/m5n/vj_m5n_mass_abi.hpp"\n#endif'),('        if(!M || M>30 || !lane_rows.runs', '        if(down_chunks()!=1)die("compact tail requires one partial per expert");\n        if(!M || M>30 || !lane_rows.runs'),('            s.mpart = f(s, items * 4 * kChunk * vm::kLatentDim);','''#ifdef M5N_TURBO_MAX
            if (items * 4 * kChunk > m5ntail::zero_ref) die("expert partial capacity");
            s.mpart = f(s, (m5ntail::zero_ref + 1) * vm::kLatentDim);
            const float zero[vm::kLatentDim]{};
            sys.to_device(s.mpart + m5ntail::zero_ref * vm::kLatentDim, zero, sizeof zero);
#else
            s.mpart = f(s, items * 4 * kChunk * vm::kLatentDim);
#endif'''))
d=Path(os.environ['B'])/'path-c/bench'
edit(d/'mass.cpp',('#include "pre.hpp"','#include "pre.hpp"\n#include "ops/kernels/m5n/vj_m5n_mass_abi.hpp"'),('result.ref[k]==0)', 'result.ref[k]==m5ntail::zero_ref)'))
edit(d/'one.cpp',('r.ref[i]==0,','r.ref[i]==m5ntail::zero_ref,'))
