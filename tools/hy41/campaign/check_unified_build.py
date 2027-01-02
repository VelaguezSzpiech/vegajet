#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay two pinned clean builds, allowing only CUID metadata in older controls."""
import argparse
from pathlib import Path
import tempfile
import json
import re
import sys
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unified_build as u

def inspect(out):
    u.need(out==out.resolve() and out.is_dir(),'noncanonical build root')
    products=u.products(out)
    with (out/'spine.log').open() as f:
        lines=f.read().splitlines()
    for test in ('ALL_SPINE_TESTS_PASS','PASS: 5/5 Spine test groups'):
        u.need(lines.count(test)==1,'missing or repeated '+test)
    pack=out/'pack'
    subprocess.run(['sha256sum','-c','--strict','--quiet','live.sha256'],cwd=pack,check=True)
    subprocess.run(['sha256sum','-c','--strict','--quiet','runtime.sha256'],
                   cwd=pack/'build/engines/hy41',check=True)
    kernel=out/'build/engines/spine/hsaco/coarse_fine_indexer.hsaco'
    with tempfile.TemporaryDirectory(dir=u.ROOT) as temp:
        td=Path(temp)
        sections={}
        elf=td/'gfx906.elf'
        subprocess.run([u.TOOLCHAIN/'llvm/bin/clang-offload-bundler','--unbundle',
                        '--targets=hipv4-amdgcn-amd-amdhsa--gfx906','--type=o',
                        f'--input={kernel}',f'--output={elf}'],check=True)
        for section in ('text','rodata'):
            dump=td/section
            subprocess.run([u.TOOLCHAIN/'llvm/bin/llvm-objcopy','--dump-section',
                            '.'+section+'='+str(dump),elf,td/('copy-'+section)],check=True)
            u.need(dump.stat().st_size>0,'empty '+section)
            sections[section]=u.sha(dump)
        return products,sections

def compare(labels,prior):
    u.need(len(set(labels+prior))==len(labels+prior),'cannot reuse a build')
    summary={}
    common=None
    sections=None
    commits=set()
    for i,ident in enumerate(labels+prior):
        u.need(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,62}',ident),'bad label')
        out=u.ROOT/('unified-'+ident)
        products,parts=inspect(out)
        pinned=i<len(labels)
        if pinned:
            p=out/'reproduced.json'
            record=json.loads(p.read_bytes())
            u.need(record['schema']==1 and record['hardware'] is record['promotion'] is False
                   and record['parent']==u.PARENT and record['rocm']==str(u.TOOLCHAIN)
                   and record['inputs']==u.inputs() and record['cuid']==u.sha(u.REPO/u.KERNEL)[:16]
                   and record['finished_ns']>record['started_ns']>0
                   and all(record[k]==v for k,v in products.items()),'stale or changed proof '+ident)
            commits.add(record['commit'])
        if common is None:
            common=products
            sections=parts
        else:
            u.need(parts==sections,'kernel instruction or data drift')
            for k,v in common.items():
                if k!='products':u.need(products[k]==v,'inventory difference '+k)
            changed={k for k in common['products'] if products['products'].get(k)!=common['products'][k]}
            possible=set() if pinned else {'spine/hsaco/coarse_fine_indexer.hsaco'}
            u.need(changed<=possible,'artifact difference '+str(changed))
        summary[ident]=dict(reproducible_input=pinned,
               proof=u.sha(p) if pinned else None,spine_log=u.sha(out/'spine.log'),
               hy41_log=u.sha(out/'hy41.log'),seal_log=u.sha(out/'seal.log'),
               spine_kernel=products['products']['spine/hsaco/coarse_fine_indexer.hsaco'])
    u.need(len(commits)==1,'different checkouts')
    return dict(schema=1,hardware=False,scope='offline TP3 control',complete_pairs=[labels],
                build_inputs=u.inputs(),commit=commits.pop(),evidence=summary,
                products=common['products'],tuned_files=common['tuned_files'],
                tuned_code_objects=common['tuned_code_objects'],kernel_sections=sections)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('labels',nargs=2)
    p.add_argument('--prior',nargs='*',default=[])
    a=p.parse_args()
    print(json.dumps(compare(a.labels,a.prior),sort_keys=True,allow_nan=False,indent=2))
