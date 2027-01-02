#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare upstream tensor manifests with the pinned HY41 layout. No downloads."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from vegajet_onboard import parse_gguf_header

def compare(folder, manifest):
    info = json.loads((folder/'ista.json').read_text())
    sizes = {f['rfilename']:f for f in info['siblings']}
    types = {0:'F32',1:'F16',8:'Q8_0',16:'IQ2_XXS',18:'IQ3_XXS',20:'IQ4_NL',
             21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',30:'BF16'}
    base = {}
    for entry in manifest.read_text().splitlines()[:2]:
        source = Path(entry.split(maxsplit=1)[1])
        directory = {}
        parse_gguf_header(source, directory=directory)
        for name, (_, kind, _) in directory['names'].items():
            if name in base: raise ValueError('duplicate tensor')
            base[name] = types[kind]
    free = shutil.disk_usage(source.parent.parent).free
    for i, quant in enumerate(('IQ2_XXS','IQ2_S','Q2_K_XL','Q3_K_S'),1):
        prefix = 'Hy4.1-flash-GSQ-RCO-'+quant
        filename = prefix+'.rco-allocation.txt'
        data = (folder/filename).read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=sizes['tensor-allocation/'+filename]['blobId']:
            raise ValueError('allocation digest mismatch')
        other = {}
        for line in data.decode().splitlines():
            if not line or line.startswith('#'): continue
            key, value = line.split(': ')
            if key in other: raise ValueError('duplicate manifest entry')
            other[key] = value
        need = sizes[prefix+'.gguf']['size']+sizes['Hy4.1-flash-Engram-BF16.gguf']['size']
        changes = {k:(base.get(k),other.get(k)) for k in sorted(set(base)|set(other)) if base.get(k)!=other.get(k)}
        yield dict(id='Q0'+str(i),revision=info['sha'],quant=quant,tensors=len(other),changed=len(changes),
                   missing=sorted(set(base)-set(other)),extra=sorted(set(other)-set(base)),
                   unsupported=dict(collections.Counter(v for v in other.values() if v not in types.values())),
                   expert_changes=sum('_exps.' in k for k in changes),table=other['per_layer_token_embd.weight'],
                   installed_table=base['per_layer_token_embd.weight'],required_bytes=need,free_bytes=free,
                   fit=need<=free,changes=changes)

if __name__=='__main__':
    print(json.dumps(list(compare(*map(Path,sys.argv[1:]))), indent=2))
