#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare GGUF tensor bytes, packed bytes and actual native DirectFile reads, offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE))
import layout as L
from layout import require, sha, file_sha, strict_json

TRUST = {
    'overlay.bin': 'c7902111b18717391e24a12bea873b00955570f2307922900895f3eb9a1789a2',
    'overlay.tsv': 'ecf12ea855a6926cb9ef84c181e7e0726bf92ae9aa1dd5efe23fe01b35843148',
    'receipt.json': '195732bd974b0d8c73d59328bfdc6a1325bc9e0e69fee87a3c152275e343b88c',
    'pins.json': '4c065a9cda1334420c9b3a19909abee0862ae2df0375d25a7b6ef9911d0533e7',
    'identity.json': '11113f8cf01504495000eaca3f62a90806d55e3d33fd4b952ba02ed106b95906',
}
LOADER = '2775571fe153d6856721fc410d02dda0b43d62afe95de48e6b5442fc6df4a4d8'
CONSUMER = '03a29f1dd026ae666de5b1e1b0d584bc21f811d3c5876061ad0afff587412b4a'
DIRS = '1b1749b5cb9ca0fad302efa0bfbd15ab7325fd2e9ae6286a0105c1956105e813'
HISTORICAL = '0a76a5b0875d3ea57f5533b3e5ec78289d36044d9d701b00a908aab1bbfb1f26'
START = 'OVERLAY on: 339 tensors, 3783942144 bytes'
END = 'OVERLAY exact: 3783942144 of 3783942144 bytes, COMPLETE'
N = 3783942144


def fingerprint(file):
    s = file.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino]


def write(p, data):
    with p.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def dump(p, data):
    write(p, (json.dumps(data, sort_keys=True, allow_nan=False, indent=2)+'\n').encode())


def frozen(file, digest):
    require(file.is_file() and not file.is_symlink() and file.stat().st_size < 8<<20,
            'not a small regular file '+str(file))
    data = file.read_bytes()
    require(sha(data) == digest, 'identity mismatch '+str(file))
    return data


def identify(lib):
    sums = ''.join(v+'  '+k+'\n' for k,v in TRUST.items()).encode()
    require((lib/'SHA256SUMS').read_bytes() == sums, 'library inventory')
    require((lib/'overlay.bin').stat().st_size == N and not (lib/'overlay.bin').is_symlink(),
            'payload size or type')
    for key in list(TRUST)[1:]:
        frozen(lib/key, TRUST[key])
    return {str(p):fingerprint(p) for p in (L.BASE, *(lib/k for k in TRUST))}


def view(build,lib):
    # The canonical family entry is itself a symlink. Open the directory
    # beneath it, leaving the loader's final-component O_NOFOLLOW intact.
    return dict(LD_PRELOAD=str(build/'exact.so'), HY41_OVERLAY_BASE=str(L.BASE),
                HY41_OVERLAY_DIR=str(lib)+'/.', HY41_OVERLAY_NEED='1',
                HY41_OVERLAY_BIN_SHA256=TRUST['overlay.bin'],
                HY41_OVERLAY_TSV_SHA256=TRUST['overlay.tsv'])


def instructions(rows):
    # Per-plane first, then a second overlapping pass over whole tensors.
    return ''.join(f"{r['base']} {r['size']} {r['shape'][0]//32*34} {r[field]}\n"
                   for field in ('prefix','size') for r in rows).encode()


def probe(root,lib,out):
    old=root/'overlay2'
    build=root/'q08-eval/build'
    frozen(build/'consumer',CONSUMER)
    frozen(build/'exact.so',LOADER)
    files=identify(lib)
    rows=strict_json(frozen(old/'verified.json',DIRS))['rows']
    plan=instructions(rows)
    write(out/'request.txt',plan)
    env=view(build,lib)
    cmd=[str(build/'consumer'),'probe',str(L.BASE),'-']
    start=time.monotonic_ns()
    dump(out/'plan.json',dict(files=files,cmd=cmd,env=env,plan=sha(plan),consumer=CONSUMER,
                               loader=LOADER,epoch=time.time(),start=start))
    for label,settings,code in [('wrong-table',dict(env,HY41_OVERLAY_TSV_SHA256='0'*64),97),
                               ('wrong-payload',dict(env,HY41_OVERLAY_BIN_SHA256='0'*64),97),
                               ('native',env,0)]:
        t=time.monotonic_ns()
        with (out/(label+'.stdout')).open('xb') as stdout, (out/(label+'.stderr')).open('xb') as stderr:
            c=subprocess.run(cmd,input=plan,stdout=stdout,stderr=stderr,env=settings,timeout=420)
        dump(out/(label+'.json'),dict(returncode=c.returncode,start=t,end=time.monotonic_ns(),
                                      env=settings,command=cmd))
        err=(out/(label+'.stderr')).read_text()
        print(label,c.returncode,err.strip(),flush=True)
        require(c.returncode==code and err==('OVERLAY FATAL: SHA-256 mismatch\n'
                if code else START+'\n'+END+'\n'),'wrong loader result')
        if code:require((out/(label+'.stdout')).stat().st_size==0,'unexpected payload')
    require(identify(lib)==files,'file changed during direct reads')
    dump(out/'probe.json',dict(files=files,cmd=cmd,env=env,start=start,end=time.monotonic_ns(),
                               digests={p.name:file_sha(p) for p in sorted(out.iterdir())}))


def validate_sources(root,src):
    receipts=root/'q08-eval/sources'
    expected=[]
    paths=[]
    for shard in L.SHARDS:
        p=src/Path(shard['path']).name
        require(not p.is_symlink() and p.stat().st_nlink==1 and p.stat().st_size==shard['size'],
                'wrong source shard identity')
        paths.append(p)
        expected.append(shard['sha256']+'  '+str(p)+'\n')
    require((receipts/'SHARDS.sha256').read_text()==''.join(expected) and
            (receipts/'check.out').read_text()==''.join(str(p)+': OK\n' for p in paths)
            and (receipts/'rc').read_text()=='0\n', 'missing separate whole-shard validation')
    # Recheck the device, inode, size, mtimes and ctimes used for the whole-file pass.
    current=subprocess.check_output(['stat','-c','%d %i %s %y %z %n',*map(str,paths)])
    require(current==(receipts/'before.txt').read_bytes()==(receipts/'after.txt').read_bytes(),
            'source changed since full pass')
    return paths


def geometry(paths,pins,table):
    # Parse real files independently of the archived slicing plan.
    base=L.directory(L.BASE,72238177280)
    src={}
    for i,(p,spec) in enumerate(zip(paths,L.SHARDS,strict=True)):
        with p.open('rb') as f:
            require(sha(f.read(24<<20))==spec['header_sha256'],'foreign source header')
        for name,value in L.directory(p,spec['size']).items():
            require(name not in src,'duplicate source tensor')
            src[name]=(i,*value)
    require(src.keys()==base.keys(),'different source inventory')
    names=set()
    rows=[]
    offset=0
    for line in table.splitlines():
        dst,n,at,digest,name=line.split('\t')
        require(name not in names and pins[name]==digest,'unbound tensor')
        names.add(name)
        shape,kind,bstart,size=base[name]
        shard,dims,ty,start,span=src[name]
        x,y,h,batch=shape
        unit=x//32*34
        plane=unit*y
        require(kind==ty==8 and dims==shape and x%32==0 and batch==1 and
                size==span==plane*h and offset%4096==0 and
                (str(bstart),str(span),str(offset))==(dst,n,at),'unexpected tensor geometry')
        if h>1:
            layer,part=name.split('.')[1:3]
            expected=32 if int(layer)==0 or int(layer)%4==1 else 64
            require(h==expected and (part,x,y) in (('attn_k_b',192,512),('attn_v_b',512,256)),
                    'head shape error')
        rows.append(dict(name=name,shape=shape,base=bstart,size=size,offset=offset,
                         shard=shard+1,source=start,prefix=plane))
        offset+=size
    require(len(names)==339 and names==pins.keys() and offset==N,'wrong tensor count')
    return rows


def check_direct(proof,meta,env,cmd,plan):
    inventory=meta['digests']
    expected={'request.txt','plan.json'} | {k+'.'+ext for k in ('wrong-table','wrong-payload','native')
                                          for ext in ('json','stdout','stderr')}
    require(set(inventory)==expected,'wrong probe files')
    for key in inventory:
        require(file_sha(proof/key)==inventory[key],'changed probe record '+key)
    require(meta['env']==env and meta['cmd']==cmd and (proof/'request.txt').read_bytes()==plan,
            'unexpected DirectFile controls')
    for label,setting,rc in (('native',None,0),('wrong-table','HY41_OVERLAY_TSV_SHA256',97),
                             ('wrong-payload','HY41_OVERLAY_BIN_SHA256',97)):
        rec=strict_json((proof/(label+'.json')).read_bytes())
        req=env if not setting else {**env,setting:'0'*64}
        require(rec['command']==cmd and rec['env']==req and rec['returncode']==rc and
                meta['start']<rec['start']<rec['end']<meta['end'],'unbound probe child')
        require((proof/(label+'.stderr')).read_bytes()==(
            'OVERLAY FATAL: SHA-256 mismatch\n' if rc else START+'\n'+END+'\n').encode(),
            'missing final complete coverage')
        if rc:require(not (proof/(label+'.stdout')).read_bytes(),'unexpected output after rejection')


def verify(root,src,lib,out):
    old=root/'overlay2'
    build=root/'q08-eval/build'
    proof=root/'q08-eval/probe/direct'
    frozen(build/'consumer',CONSUMER)
    frozen(build/'exact.so',LOADER)
    files=identify(lib)
    meta=strict_json((proof/'probe.json').read_bytes())
    require(files==meta['files'],'published files changed')
    paths=validate_sources(root,src)
    pins=strict_json((lib/'pins.json').read_bytes())
    require(pins['revision']==L.REV and pins['shards']==L.SHARDS,'untrusted metadata')
    rows=geometry(paths,pins['tensors'],(lib/'overlay.tsv').read_text())
    plan=instructions(rows)
    cmd=[str(build/'consumer'),'probe',str(L.BASE),'-']
    check_direct(proof,meta,view(build,lib),cmd,plan)
    hashes=(proof/'native.stdout').read_text().splitlines()
    require(len(hashes)==4863+339,'missing DirectFile digest')
    # Read the unchanged base with a fresh loader process, no active overlay.
    stock=subprocess.run(cmd,env={},input=plan,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
    require(stock.returncode==0 and not stock.stderr,'stock restoration refused')
    write(out/'stock.stdout',stock.stdout)
    baseline=stock.stdout.decode().splitlines()
    history=[strict_json(l) for l in frozen(old/'coverage.jsonl',HISTORICAL).splitlines()]
    require(len(history)==4863 and len(baseline)==len(hashes),'incorrect stock observations')
    packed=hashlib.sha256()
    start=time.monotonic_ns()
    at=extra=prefix=new_heads=restored=multiplane=0
    with paths[0].open('rb') as a, paths[1].open('rb') as b, (lib/'overlay.bin').open('rb') as flat, \
            (out/'planes.jsonl').open('x') as planes, (out/'tensors.jsonl').open('x') as tensors:
        for i,r in enumerate(rows):
            take=(a,b)[r['shard']-1]
            take.seek(r['source'])
            require(flat.tell()==r['offset'],'unexpected packed offset')
            full=hashlib.sha256()
            k=r['shape'][2]
            multiplane+=int(k>1)
            for head in range(k):
                layer=hashlib.sha256()
                left=r['prefix']
                while left:
                    m=min(left,1<<20)
                    data=take.read(m)
                    require(len(data)==m and flat.read(m)==data,'source and packed plane differ')
                    layer.update(data)
                    full.update(data)
                    packed.update(data)
                    left-=m
                h=history[at]
                digest=layer.hexdigest()
                require((h['name'],h['plane'],h['bytes'])==(r['name'],head,r['prefix']) and
                        h['stock']==baseline[at] and hashes[at]==digest,'loader or stock plane mismatch')
                if head:
                    require(h['stock']==h['historical'],'historical suffix not stock')
                    extra+=int(digest!=h['historical'])
                    new_heads+=1
                else:
                    require(h['historical']==digest,'historical first plane changed')
                    prefix+=int(digest!=h['stock'])
                restored+=int(h['stock']==digest)
                print(json.dumps({**h,'source_sha256':digest,'direct_sha256':hashes[at],
                                  'restored_stock':baseline[at]},sort_keys=True),file=planes)
                at+=1
            require(full.hexdigest()==pins['tensors'][r['name']]==hashes[4863+i],
                    'whole tensor DirectFile mismatch')
            print(json.dumps({**r,'source_sha256':full.hexdigest(),'direct_sha256':hashes[4863+i],
                              'stock_sha256':baseline[4863+i]},sort_keys=True),file=tensors)
        require(not flat.read(1) and packed.hexdigest()==TRUST['overlay.bin'],'packed file mismatch')
    require((at,new_heads,multiplane,prefix)==(4863,4524,84,339),'wrong comparison coverage')
    require(all(files[k]==fingerprint(Path(k)) for k in files),'input changed during audit')
    validate_sources(root,src)
    run=strict_json((proof/'native.json').read_bytes())
    metrics=dict(planes=at,full_rows=len(rows),multi_head_rows=multiplane,kv_heads=4608,
                 prefix_changed_from_stock=prefix,added_kv_heads=new_heads,
                 suffix_changed_from_historical=extra,unchanged_from_stock=restored,
                 bytes=N,source_revision=L.REV,source_shards=L.SHARDS,library=str(lib),files=files,
                 loader=LOADER,consumer=CONSUMER,probe_sha256=file_sha(proof/'probe.json'),
                 probe_seconds=(run['end']-run['start'])/1e9,source_check_ns=time.monotonic_ns()-start,
                 device_run=False,quality_measured=False,
                 evidence={p.name:file_sha(p) for p in sorted(out.iterdir())})
    dump(out/'proof.json',metrics)
    print('PASS CPU',len(rows),'full tensors,',at,'planes,',extra,'of',new_heads,
          'additional K/V heads differ from the historical loader')
    print('proof',file_sha(out/'proof.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('lib',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sources',type=Path,help='verify a completed CPU probe against these whole GGUF shards')
    a=p.parse_args()
    require(all(x.is_absolute() for x in (a.root,a.lib,a.out)), 'absolute input paths')
    os.umask(0o077)
    a.out.mkdir(mode=0o700,exist_ok=False)
    if a.sources is None:
        probe(a.root,a.lib,a.out)
    else:
        require(a.sources.is_absolute(), 'absolute source path')
        verify(a.root,a.sources,a.lib,a.out)
