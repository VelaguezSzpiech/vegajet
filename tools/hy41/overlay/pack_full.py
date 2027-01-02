#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Derive isolated Q08 QA packs and a symlink-only weight view. CPU only."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

HERE = Path(__file__).absolute().parent
sys.path.insert(0,str(HERE))
import verify_full as V
from verify_full import TRUST, L, sha, file_sha, require, strict_json, fingerprint, frozen

REL = Path('build/engines/hy41')
RUN, MAN = REL/'runtime.sha256', Path('live.sha256')
ASSETS = Path('assets.json')
SIZES = REL/'models.size'
ADAPTER = REL/'hy41_serve.py'
SO = REL/'overlay.so'
DELTA = {SIZES, ADAPTER, SO, RUN, MAN, ASSETS}
PARENTS = {
    'raw': ('live6n-readonly','c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c'),
    'numeric': ('tools/boot1511/num3-a/baseline',
                '33a994aa1301012249f5ae65c1efca5c43a785c6622e52cf68905bcd0eedfea1'),
}
HOST='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098'
GUARD='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
OLD_LOADER='405e2f8280f2a14b504e340be4fa08d0e519563a5a727eb4cae781782ed4d2ba'
RAW_TEXT='94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644'
NUM_TEXT='420be5379259db5c1dfd0469484cdaf064bda8a6d0e786f4e958e3d7c1581a55'
VERIFIED='eb608031ec44d3858b2f261b42d731e7b77571bf20a57545737799ee2822faa0'


def identity(work):
    folder=work/'verify/evidence'
    proof=strict_json(frozen(folder/'proof.json',VERIFIED))
    require(proof['full_rows']==339 and proof['kv_heads']==4608 and proof['planes']==4863
            and proof['bytes']==V.N and proof['loader']==V.LOADER and proof['source_revision']==L.REV
            and proof['source_shards']==L.SHARDS and proof['device_run'] is False
            and proof['quality_measured'] is False, 'unrecognized DirectFile proof')
    for key in ('tensors.jsonl','planes.jsonl','stock.stdout'):
        frozen(folder/key,proof['evidence'][key])
    frozen(work/'probe/direct/probe.json',proof['probe_sha256'])
    lib=Path(proof['library'])
    require(lib.is_absolute() and V.identify(lib)==proof['files'],'published overlay or base changed')
    tier=Path(os.readlink(lib)) if lib.is_symlink() else lib
    require(tier.is_absolute() and not tier.is_symlink() and tier.samefile(lib),'wrong library link')
    return lib,tier


def manifest(data):
    return ''.join(f'{sha(data[p])}  {p}\n' for p in sorted(data) if p!=MAN).encode()


def read_pack(root,pin):
    require(not root.is_symlink() and root.is_dir() and root.stat().st_uid==os.getuid()
            and root.stat().st_mode & 0o277 == 0,'pack not private and read-only')
    outer=root/MAN
    require(outer.is_file() and not outer.is_symlink() and outer.stat().st_size < 1<<20
            and file_sha(outer)==pin,'wrong pack digest')
    data={}
    for p in root.rglob('*'):
        st=p.lstat()
        require(st.st_uid==os.getuid() and not st.st_mode & 0o222 and
                (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)),'unsafe or mutable pack member')
        if stat.S_ISREG(st.st_mode):
            require(st.st_nlink==1 and st.st_size<=16<<20,'wrong object size or links')
            data[p.relative_to(root)]=p.read_bytes()
    require(manifest(data)==data[MAN],'outer inventory mismatch')
    inventory={}
    for line in data[RUN].decode().splitlines():
        digest,name=line.split('  ')
        path=REL/name
        require(not path.is_absolute() and '..' not in path.parts and path not in inventory and
                path in data and digest==sha(data[path]),'bad runtime inventory')
        inventory[path]=digest
    require(set(inventory)=={p for p in data if p.is_relative_to(REL)}-{RUN,REL/'BUILT'},
            'unlisted runtime member')
    require(len(data)==235 and len([p for p in data if p.suffix=='.hsaco'])==198
            and sha(data[REL/'hy41_flash'])==HOST and sha(data[REL/'guarded.py'])==GUARD,
            'unexpected engine or supervisor')
    return data


def model_view(lib,assets,create):
    # This directory contains no payload copy. resolve.py independently
    # verifies all seven files against their expected path identities.
    root=L.WORK/('hy41-q08-view-'+VERIFIED[:16])
    links={Path(folder)/Path(item['file']).name:Path(item['file']) for folder,item in
           zip(('','','engram','dfly2.1','dfly2.1'),assets['files'][:5],strict=True)}
    links[Path('overlay')]=lib
    if create:
        root.mkdir(mode=0o700)
        for folder in ('dfly2.1','engram'):
            (root/folder).mkdir(mode=0o700)
        for name,path in links.items():
            (root/name).symlink_to(path)
        for folder in (root/'dfly2.1',root/'engram',root):folder.chmod(0o500)
    for folder in (root,root/'dfly2.1',root/'engram'):
        st=folder.lstat()
        require(st.st_uid==os.getuid() and stat.S_ISDIR(st.st_mode) and not st.st_mode & 0o277,
                'wrong model view owner or mode')
    require(set(p.relative_to(root) for p in root.rglob('*'))==set(links)|{Path('dfly2.1'),Path('engram')},
            'wrong model view inventory')
    for name,path in links.items():
        target=root/name
        require(target.is_symlink() and os.readlink(target)==str(path) and target.samefile(path),
                'model view link changed')
    return root


def adapt(original, lib, tier):
    source=original.decode()
    prefix, part, suffix = L.BASE.name.rpartition('-00001-of-00002')
    require(part and suffix==L.BASE.suffix and source.count(f"X = W + '/{prefix}'\n")==1,
            'adapter does not match the pinned base')
    old=f"        if not a.stock: env.update(LD_PRELOAD=a.mod + '/overlay.so', HY41_OVERLAY_BASE=X + {part+suffix!r}, HY41_OVERLAY_DIR=W + '/overlay', HY41_OVERLAY_NEED='1')"
    health="                'weights': 'stock' if a.stock else 'uncensored', 'waiting': E.waiting,"
    require(source.count(old)==source.count(health)==1, 'unidentified parent adapter')
    # Preserve the unified endpoint and the pinned native command. Only the
    # native child gets the exact reader. Stock must receive no overlay keys.
    new=f"""        if 'LD_PRELOAD' in env or any(k.startswith('HY41_OVERLAY_') for k in env):
            raise SystemExit('unexpected inherited weight override')
        if not a.stock:
            library = {str(lib)!r}
            payload = {str(tier)!r}
            if (a.mod != H or a.engine != H + '/hy41_flash' or
                    os.path.islink(payload) or not os.path.samefile(library, payload) or
                    not os.path.samefile(W + '/overlay', payload)):
                raise SystemExit('unexpected quality pack identity')
            env.update(LD_PRELOAD=a.mod + '/overlay.so', HY41_OVERLAY_BASE=X + {part+suffix!r},
                       HY41_OVERLAY_DIR=payload, HY41_OVERLAY_NEED='1',
                       HY41_OVERLAY_TSV_SHA256={TRUST['overlay.tsv']!r},
                       HY41_OVERLAY_BIN_SHA256={TRUST['overlay.bin']!r})"""
    label=f"""
                'overlay_sha256': None if a.stock else {TRUST['overlay.bin']!r},"""
    text=source.replace(old,new).replace(health,health+label)
    compile(text,'hy41_serve.py','exec')
    return text.encode()


def prepare(before,work,lib,tier,view):
    require(sha(before[SO])==OLD_LOADER,'unknown parent reader')
    assets=strict_json(before[ASSETS])
    files=assets['files']
    require(len(files)==7 and [row['sha256'] for row in files[5:]]==[L.BIN_SHA,L.TSV_SHA]
            and Path(files[0]['file'])==L.BASE and files[0]['sha256']==L.BASE_SHA,
            'unrecognized parent weight layout')
    require(all(fingerprint(Path(row['file']))==row['stat'] for row in files),'stale parent file')
    files[5:]=[dict(file=str(lib/name),stat=fingerprint(lib/name),sha256=TRUST[name])
               for name in ('overlay.bin','overlay.tsv')]
    assets.update(model=str(view),quality=dict(experiment='Q08',revision=L.REV,rows=339,
        bytes=V.N,heads=4608,receipt=TRUST['receipt.json'],proof=VERIFIED,reader=V.LOADER))
    data=dict(before)
    data[ASSETS]=(json.dumps(assets,indent=2,sort_keys=True)+'\n').encode()
    data[SIZES]=''.join(f"{r['stat'][0]} {r['file']}\n" for r in files).encode()
    data[SO]=frozen(work/'build/exact.so',V.LOADER)
    data[ADAPTER]=adapt(before[ADAPTER],lib,tier)
    for p in (SIZES,SO,ADAPTER):
        old=f'{sha(before[p])}  {p.name}\n'.encode()
        require(data[RUN].count(old)==1,'missing parent load entry')
        data[RUN]=data[RUN].replace(old,f'{sha(data[p])}  {p.name}\n'.encode())
    data[MAN]=manifest(data)
    require(set(before)==set(data) and {p for p in data if data[p]!=before[p]}==DELTA,
            'unplanned changes')
    return data


def materialize(parent,out,data):
    out.mkdir(mode=0o700)
    for name,body in data.items():
        p=out/name
        p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        V.write(p,body)
        p.chmod(stat.S_IMODE((parent/name).stat().st_mode))
    for p in [*(p for p in out.rglob('*') if p.is_dir()),out]:
        p.chmod(0o500)
    require(read_pack(out,sha(data[MAN]))==data,'pack readback mismatch')


def staged_check(out,view):
    clean={'PATH':os.defpath,'PYTHONDONTWRITEBYTECODE':'1','VEGAJET_HOME':str(out)}
    p=subprocess.run([out/'serve.sh','check'],env=clean,stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE,timeout=45,check=True)
    require(p.stdout==b'OK sealed pack and pinned models\n' and not p.stderr,'resolver check')
    options=[]
    for n in (262144,524288,1048576):
        for stock in (False,True):
            cmd=[sys.executable,'-IB',str(out/'vegajet-run'),'serve','hy41','--dry-run','--model',
                 str(view),'--ctx',str(n),'--trace-committed','2','--reset-far-padding']
            if stock:cmd.append('--stock')
            p=subprocess.run(cmd,env=clean,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
            line=p.stdout.decode().split()
            require(p.returncode==0 and not p.stderr and line[2]==str(out/REL/'guarded.py')
                    and line[5]==str(out/ADAPTER) and ('--stock' in line)==stock and
                    line[line.index('--ctx')+1]==str(n) and line[line.index('--work-dir')+1]==str(view),
                    f'bad dry-run result {p.stderr[:220]!r}')
            options.append(dict(ctx=n,stock=stock,guarded=True))
    return options


def derive(root,out,create_view=False):
    work=root/'q08-eval'
    require(root.is_absolute() and root.parent.name=='hy41' and out.is_absolute() and
            out.parent==work and out.parent.resolve()==work.resolve() and
            out.name.startswith('qa-') and not os.path.lexists(out),'use a fresh QA build directory')
    lib,tier=identity(work)
    out.mkdir(mode=0o700)
    result={}
    for name,(subpath,pin) in PARENTS.items():
        parent=root/subpath
        before=read_pack(parent,pin)
        assets=strict_json(before[ASSETS])
        require(sha(before[REL/'hy41_text.py'])==(RAW_TEXT if name=='raw' else NUM_TEXT),
                'mismatched parent text handling')
        view=model_view(lib,assets,create_view and name=='raw')
        data=prepare(before,work,lib,tier,view)
        materialize(parent,out/name,data)
        checks=staged_check(out/name,view)
        require(before==read_pack(parent,pin) and identity(work)==(lib,tier),'source changed')
        result[name]=dict(parent=pin,seal=sha(data[MAN]),runtime=sha(data[RUN]),
                          host=HOST,guard=GUARD,model=str(view),assets=sha(data[ASSETS]),
                          adapter=sha(data[ADAPTER]),handler=sha(data[REL/'hy41_text.py']),
                          loader=sha(data[SO]),checks=checks,
                          changed=sorted(str(p) for p in DELTA))
    V.dump(out/'proof.json',dict(arms=result,validation_only=True,device_tested=False,
                                  full_overlay=TRUST,source_proof=VERIFIED,
                                  source_sha256=file_sha(Path(__file__))))
    (out/'proof.json').chmod(0o400)
    out.chmod(0o500)
    print(json.dumps({arm:record['seal'] for arm,record in result.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--create-view',action='store_true')
    args=parser.parse_args()
    if os.getenv('GPUQ_JOB_ID') or not os.getuid():raise SystemExit('offline user process only')
    os.umask(0o077)
    derive(args.root,args.out,args.create_view)
