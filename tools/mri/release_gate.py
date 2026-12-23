#!/usr/bin/env python3
"""Read-only coordinator preflight for cert / serve. Checks identity and layout, not accuracy or admission."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess as sp

import sys
from vj_paths import REPO, SOURCE, ENGRAM, MASK

DATA = REPO/'tests/data'
SHORT = '9f593e907aa974106dd6b934c2c5d3f22c05c86e8a7ccf013c2a78ecac7bb01f'
TABLES = 'e938a7733e7757195f6be1384230c57fd0c599e61471aef906d4a0e034be5459'

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def need(ok, what):
    if not ok: raise ValueError(what)

def manifest(base):
    seen=set()
    for line in (base/'SHA256SUMS').read_text().splitlines():
        if not line.strip() or line.startswith('#'): continue
        digest,size,name=line.split()
        p=base/name
        need(name==p.name and name.endswith('.hsaco') and name not in seen and not p.is_symlink() and
             int(size)==p.stat().st_size and sha(p)==digest,'bad manifest row '+name)
        seen.add(name)
    need(seen and seen=={p.name for p in base.glob('*.hsaco')},'manifest coverage')
    return len(seen)

def index(raw, extent, fitq):
    magic,version,count,size=struct.unpack_from('<8sIQQ',raw)
    need((magic,version,size)==(b'VJIDX001',1,extent),'bad index header')
    pos,end=28,0
    routed=set()
    names=set()
    unit=struct.unpack('<I',struct.pack('<f',0.02089974470436573))[0]
    for _ in range(count):
        n,=struct.unpack_from('<I',raw,pos); pos+=4
        key=raw[pos:pos+n].decode(); pos+=n
        offset,length,rows,cols,group,fmt,disk,flags=struct.unpack_from('<4Q4I',raw,pos); pos+=48
        need(n and key not in names and offset==end and length>0,'bad index entry '+key)
        names.add(key); end+=length
        m=re.fullmatch(r'layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight',key)
        if not m: continue
        if fitq:
            need((fmt,group,disk,flags)==(0x4651000c,0x10080,unit,2),'not signed FITQ T3: '+key)
        else:
            need((fmt,group,flags)==(5,64,2),'not Q3 g64: '+key)
        routed.add(tuple(map(int,m.groups())))
    need(pos==len(raw) and end==size and routed,'short/extra index or no routed weights')
    return routed

def inspect(pack,base,binary,fitq):
    meta=json.loads((pack/'pack.json').read_bytes())
    need(meta['arch']=='deepseek_v41','wrong architecture')
    need(sha(DATA/'dspark_shortlist_32k.bin')==SHORT and sha(DATA/'engram_hash_tables.bin')==TABLES,'asset hash')
    payload=(pack/'pack-0000.vjdata').stat().st_size
    need(payload==meta['data']['bytes'],'payload/manifest extent')
    entries=index((pack/'pack.idx').read_bytes(),payload,fitq)
    layers=meta['prune']['layers']
    need([i for i,_ in layers]==list(range(40)) and entries=={(i,e,j) for i,ids in layers for e in range(len(ids)) for j in (1,2,3)},'prune/index mismatch')
    if fitq:
        mask=MASK
        need(sha(mask)=='d7fb5ed9d07eef9c815ee55d9360a65988dc09db20bcbe61e4daf844c179f492' and
             layers==[[r['layer'],r['keep']] for r in json.loads(mask.read_bytes())['layers']], 'not pinned GIGA 6248')
    sp.run([sys.executable,'-B',REPO/'tools/stage3/check_pack.py',pack,SOURCE,
            ENGRAM,DATA/'engram_hash_tables.bin'],check=True)
    return dict(binary=sha(binary),hsacos=manifest(base),manifest=sha(base/'SHA256SUMS'),
                pack_json=sha(pack/'pack.json'),index=sha(pack/'pack.idx'),experts=len(entries)//3,payload_bytes=payload)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('pack','base','binary'): p.add_argument(arg,type=Path)
    p.add_argument('fmt',choices=['q3','fitq-t3'])
    a=p.parse_args()
    print(json.dumps(inspect(a.pack,a.base,a.binary,a.fmt=='fitq-t3')))
