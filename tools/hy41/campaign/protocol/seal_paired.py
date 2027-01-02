#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check guard-after-serializer and serializer-after-guard releases, offline only."""
import argparse
import json
from pathlib import Path
import stat
import subprocess
import sys
from seal_numeric import B, MAN, REL, RUN, TEXT, apply, create, files, require, sha

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'thermal'))
import launch

D=B/'tools/boot1511'
G=REL/'guarded.py'
PAIRED='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
OLD={'baseline':'05698e2d99e4f63a0f6e7e67b36e9058d3fcf4f900c42131d33afd1b03b91d78',
     'cancel':'6133ae28d11032ece59d8726d3b24adb154ca7066cb4c140b4191bbd2768125d'}
RAW={'baseline':'c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c',
     'cancel':'83c7d6e29dd660937c52ecf6b2ae4bf8ce1495c814b4a79f5783d09b31b25377'}


def replace_guard(src,out,seal):
    before=files(src,seal)
    guard=launch.paired()
    require(sha(guard)==PAIRED and launch.split()==before[G])
    runtime=apply(before[RUN],G.name,before[G],guard)
    live=apply(before[MAN],G,before[G],guard)
    live=apply(live,RUN,before[RUN],runtime)
    data={**before,G:guard,RUN:runtime,MAN:live}
    out.mkdir(mode=0o700)
    for path,body in data.items():
        dest=out/path
        dest.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
        with dest.open('xb') as f:
            f.write(body)
        dest.chmod(stat.S_IMODE((src/path).stat().st_mode))
    for folder in [out,*(p for p in out.rglob('*') if p.is_dir())]:
        folder.chmod(0o500)
    after=files(out,sha(live))
    changed=[str(path) for path in sorted(after) if after[path]!=before[path]]
    require(after==data and set(changed)==set(map(str,(G,RUN,MAN))))
    subprocess.run([out/'serve.sh','check'],check=True)
    return dict(parent_sha256=seal,pin=sha(live),runtime=sha(runtime),text=sha(after[TEXT]),
                adapter=sha(after[REL/'hy41_serve.py']),host=sha(after[REL/'hy41_flash']),
                guard=sha(after[G]),files=len(after),changed=changed)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--order',choices=('guard-last','serializer-last'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--compare',type=Path)
    a=parser.parse_args()
    require(a.out.resolve().parent==D and a.out.absolute()==a.out.resolve())
    if a.order=='guard-last':
        require(not a.compare)
        source,inputs,fn=D/'num1-a',OLD,replace_guard
    else:
        require(a.compare and a.compare.resolve().parent==D)
        source,inputs,fn=B/'raw/boot1511/channels5-b',RAW,create
    a.out.mkdir(mode=0o700)
    proof={name:fn(source/name,a.out/name,seal) for name,seal in inputs.items()}
    for name,p in proof.items():
        require(p['guard']==PAIRED)
        if a.compare:
            left=files(a.compare/name,p['pin'])
            right=files(a.out/name,p['pin'])
            require(left==right and all((a.compare/name/k).stat().st_mode==(a.out/name/k).stat().st_mode
                                        for k in left))
            p['identical_files']=len(left)
    text=json.dumps(proof,indent=2,sort_keys=True)+'\n'
    path=a.out/'proof.json'
    with path.open('x') as f:
        f.write(text)
    path.chmod(0o400)
    a.out.chmod(0o500)
    print(text,end='')


if __name__=='__main__':
    main()
