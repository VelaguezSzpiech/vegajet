#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Read synthetic Q5 emulator fixtures and check topology and payload integrity."""
import copy
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare import read_trace, require

MIRROR=47616
EMPTY='0'*16


def owners(case):
    b=case['begin']
    n=b['prompt']
    require(n>2048 and b['kv']==5 and b['context']==1048576 and b['detail']==1 and
            case['reader'] is not None,'expected a detailed 1M Q5 reader trace')
    own=(n-1)//4
    done=n//4-1
    cards=list(range(3)) if done<MIRROR else [(done-MIRROR)%3]
    counts={}
    for phase in ('reader','verify'):
        limit=((n-1)|63)//4 if phase=='reader' else own
        seq=case['selections'][phase,0]
        require(len(seq)==len(set(seq))==512 and seq[-1]==own and max(seq)==own and min(seq)>=0 and
                all(case['selections'][phase,c]==seq for c in (1,2)),'bad or inconsistent selections')
        ranks=[(p-MIRROR)%3 if p>=MIRROR else (3*(p+1)-1)//min(limit,MIRROR) for p in seq[:-1]]
        require(ranks==sorted(ranks),'selected pool crosses a rank partition')
        if phase=='verify':
            require(list(zip(ranks,seq))==sorted(zip(ranks,seq)),'verify tiles out of order')
        counts[phase]=[ranks.count(c) for c in range(3)]
        for l in range(42):
            tiles=[case['tiles'][phase,l,c] for c in range(3)]
            require(all(t['data']==tiles[0]['data'] and t['data']!=EMPTY and
                        t['raw']==tiles[0]['raw'] for t in tiles),'window, packed pool or raw disagreement')
            sparse=l==0 or l%4==1
            require((tiles[0]['raw']!=EMPTY)==sparse,'wrong raw presence')
            for k in ('key','screen'):
                held=[c for c,t in enumerate(tiles) if t[k]!=EMPTY]
                require(held==(cards if sparse else []) and
                        len({tiles[c][k] for c in held})<=1,'wrong key or screen rank')
    return dict(prompt=n,key_pool=done,key_ranks=cards,partitions=counts,
                identical_order=case['selections']['reader',0]==case['selections']['verify',0])


def main(p):
    text=p.read_text()
    require(text.startswith('CPU FIXTURE ONLY.') and text.endswith('for 44 prompts\n'),'wrong fixture')
    data=read_trace(text.splitlines(True))
    summary=re.findall('^CPU-Q5 n=(\\d+) differences=([01]) reader=([0-9a-f]{16}) verify=([0-9a-f]{16}) image=([0-9a-f]{16})$',text,re.M)
    require(len(summary)==len(data)==44,'missing Q5 samples')
    rows=[]
    for n,d,r,v,img in summary:
        case=data['cpu-q5-'+n]
        entry=owners(case)
        require(int(n)==entry['prompt'] and entry['identical_order']==(d=='0')==(r==v),
                'ordering and image digests disagree')
        require(all(t['data']==img for (_,l,_),t in case['tiles'].items() if l==0 or l%4==1),
                'wrong Q5 data digest')
        require(set(case['selections']['reader',0])==set(case['selections']['verify',0]),'oracle set mismatch')
        rows.append(entry)
    for field in ('key','screen','data','raw','selection'):
        changed=copy.deepcopy(data['cpu-q5-190468'])
        if field=='selection':
            for rank in range(3):
                x=changed['selections']['verify',rank]
                x[1],x[0]=x[0],x[1]
        else:
            changed['tiles']['verify',41,1][field]='1'*16
        try:
            owners(changed)
        except ValueError:
            continue
        raise ValueError('mutation accepted '+field)
    print(json.dumps(dict(evidence='CPU synthetic only',prompts=len(rows),
                    gather_bytes=len(rows)*2*512*4*576*2,rows=rows),indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
