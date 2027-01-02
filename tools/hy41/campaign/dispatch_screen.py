#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run vj dispatch-gate on paired diagnostic medians without promoting any arm."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import measure_coding as coding
from live import require,sha,write

OPS=Path('/srv/dev/projects/vegajet-ops')

def generate(out,name,rows):
    data=out/(name+'.json')
    header=out/(name+'.hpp')
    table=out/(name+'-table.json')
    write(data,rows)
    subprocess.run(['vj','dispatch-gate','--measurements',data,'--json-out',table,
                    '--header-out',header],timeout=30,check=True)
    parsed=coding.ms.data(table)
    return parsed['entries']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('pins',nargs='+')
    a=parser.parse_args()
    require(shutil.which('vj') and Path(shutil.which('vj')).samefile(OPS/'vj'),'unqualified vj')
    candidates=[]
    evidence=[]
    for arg in a.pins:
        name,pin=arg.split('=')
        require(re.fullmatch('[a-z0-9][a-z0-9_-]{1,63}',name) and re.fullmatch('[a-f0-9]{64}',pin),
                'untrusted input')
        evidence.append(coding.block(a.base/name,pin))
    stats=coding.report(evidence)
    require(stats['screen_blocks_complete'] and stats['all_exact'] and not stats['timing_credit']
            and all(b['rank_bits'] and b['ids'] for b in evidence),'complete exact screen required')
    sample=evidence[0]
    shape='hy41.tp3.stock.q{kv}.{corpus}.{prompt}.ctx{context}.new{budget}'.format(**sample)
    # This is the width in independent sequences. It is not a GPU tile dimension.
    # A single aggregate per algorithm avoids selecting a lucky minimum.
    for arm,key in [('raw','raw_tps'),('dfly_k4','draft_tps')]:
        candidates.append(dict(shape_key=shape,M=1,kernel_name=arm,us=1e6/stats['paired'][key]['median']))
    out=a.out
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    before={n:sha(OPS/n) for n in ('vj','dispatch_gate.py')}
    entries=generate(out,'screen',candidates)
    require(len(entries)==1 and entries[0]['shape_key']==shape and entries[0]['M']==1 and
            entries[0]['kernel']==min(candidates,key=lambda row:row['us'])['kernel_name'],
            'dispatch result disagrees with median cost')
    require(not generate(out,'eligible',[]),'unexpected promotion')
    for test in ('screen','eligible'):
        name='test_'+test
        cpp=out/(name+'.cpp')
        match=('vj_dispatch_streq(vj_dispatch_lookup(key,1),"'+entries[0]['kernel']+'")'
               if test=='screen' else 'vj_dispatch_lookup(key,1)==nullptr')
        cpp.write_text(f'''#include "{test}.hpp"
constexpr char key[]="{shape}";
static_assert({match});
static_assert(!vj_dispatch_lookup(key,2));
static_assert(!vj_dispatch_lookup("other",1));
int main(){{return {match}?0:1;}}
''')
        subprocess.run(['c++','-std=c++20','-Wall','-Wextra','-Werror','-O2',cpp,'-o',out/name],
                       timeout=30,check=True)
        subprocess.run([out/name],check=True,timeout=10)
    require(before=={n:sha(OPS/n) for n in before},'changed generator')
    full=dict(scope='observed sequence-level diagnostic, no kernel timing or production selection',
        algorithm=entries[0]['kernel'],shape=shape,n=len(evidence),
        timing_credit=False,eligible=[],measurements=candidates,paired=stats['paired'],
        exact=True,tool=before,source=sha(Path(__file__)),
        live={b['folder']:b['pin'] for b in evidence})
    write(out/'conclusion.json',full)
    print(json.dumps({k:full[k] for k in ('n','shape','algorithm','eligible','measurements')}))

if __name__=='__main__':main()
