#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble immutable private HY41 trials and verify stock, arm and loader dispatch on CPU."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'campaign'))
import activate
import seal

BASE='76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5'
FRAME='5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062'
SERVER='1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856'
D02='e2d41201f29f20fb53fb5cb765c428e232e6bcd47442523e3977e2f81cb49778'
SELECTORS=('control','D01','D02','D01_D02')
TRIALS=('D01','D02','D01_D02','D01_D02_AUDIT')

def require(expr,reason):
    if not expr:raise ValueError(reason)

def check(root,name):
    subprocess.run(['sha256sum','-c','--quiet',name],cwd=root,check=True)

def build(work,stage,kind,trials):
    src=work/'raw6g/build/engines/hy41'
    candidate=trials/kind
    require(seal.sha(src/'runtime.sha256')==BASE and (candidate/'candidate').read_text()==kind+'\n',
            'changed control or candidate')
    check(src,'runtime.sha256')
    check(candidate,'inputs.sha256')
    check(candidate,'output.sha256')
    check(candidate/'src','../thermal.sha256')
    require(seal.sha(candidate/'src/core/heat_frame.hpp')==FRAME
            and seal.sha(candidate/'guarded.py')==seal.sha(src/'guarded.py'),
            'trial requires the matching reviewed thermal pair')
    target=stage/kind/'build/engines/hy41'
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    names=[line.split(maxsplit=1)[1] for line in (src/'runtime.sha256').read_text().splitlines()]
    require(len(names)==len(set(names))==224,'unexpected reference package')
    for name in names+['BUILT']:
        p=candidate/'build/hy41_flash' if name=='hy41_flash' else src/name
        (target/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target/name)
        require(name=='hy41_flash' or seal.sha(src/name)==seal.sha(target/name),'control drift')
    if 'D02' in kind:
        module=candidate/'vj_hy41_d02.hsaco'
        require(module.stat().st_size==26656 and seal.sha(module)==D02,'missing D02 companion')
        inventory=target/'mod/d02'
        inventory.mkdir()
        shutil.copy2(module,inventory/module.name)
        (inventory/'SHA256SUMS').write_text(f'{D02} {module.stat().st_size} {module.name}\n')
        names+=['mod/d02/'+module.name,'mod/d02/SHA256SUMS']
    (target/'decode-trial').write_text(kind+'\n')
    names.append('decode-trial')
    (target/'runtime.sha256').write_text(''.join(f'{seal.sha(target/n)}  {n}\n' for n in names))
    check(target,'runtime.sha256')
    out=stage/(kind+'-candidate')
    seal.seal(SimpleNamespace(assets=work/'assets.json',runtime=target,output=out,launch_clock=True,paired=True))
    pin=seal.sha(out/'live.sha256')
    require(seal.sha(out/'server.py')==SERVER,'wrong observer supervisor')
    require(seal.sha(out/'build/engines/hy41/guarded.py')==
            'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6',
            'missing timed supervisor')
    activate.validate(out,pin)
    return out,pin

def verify(out,kind,model,loader):
    b=out/'build/engines/hy41'
    if 'D02' in kind:
        subprocess.run([loader,b/'mod/d02/vj_hy41_d02.hsaco'],check=True)
    env=dict(VEGAJET_HOME=str(out),VJ_HY41_COPY_INDEX='1',VJ_HY41_SCREEN_ROWS='1',
             VJ_GPU_DEVICES='0,1,2')
    with patch.dict(os.environ,env):
        cli=runpy.run_path(str(out/'vegajet-run'),run_name='offline_vega')
        def check_one(selector,expected,**override):
            args=dict(name='hy41',port=18330,ctx=1048576,chats=1,turbo=False,model=str(model),stock=True,
                      reset_far_padding=True,trace_committed=2,prefix_ram=False,session_slots=None,
                      session_mib=None,hy41_decode=selector)
            args.update(override)
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    command,clean=cli['command'](SimpleNamespace(**args))
            except SystemExit as exc:
                require(not expected and exc.code!=0,'unexpected rejection')
                return
            require(expected and clean.get('VJ_GPU_DEVICES')=='0,1,2' and clean.get('VJ_VA_SLIDE')=='1'
                    and clean.get('HY41_TRACE_COMMITTED')=='2' and clean.get('HY41_RESET_FAR_PADDING')=='1'
                    and '--stock' in command and 'guarded.py' in command[2],'wrong command or unsafe profile')
            for key,tag in [('VJ_HY41_COPY_INDEX','D01'),('VJ_HY41_SCREEN_ROWS','D02')]:
                require(clean.get(key)==('1' if tag in selector else None),'trial selector leak')
        check_one(None,False)
        for selector in SELECTORS:
            allowed=(selector=='control' or set(selector.split('_'))<=set(kind.split('_')))
            check_one(selector,allowed)
            if allowed:
                args=[sys.executable,'-IB',out/'vegajet-run','serve','hy41','--stock','--model',model,
                      '--ctx','1048576','--hy41-decode',selector,'--reset-far-padding',
                      '--trace-committed','2','--dry-run']
                proc=subprocess.run(args,capture_output=True,check=True)
                require(b'guarded.py' in proc.stdout,'dry run did not use guard')
        for change in (dict(ctx=262144),dict(stock=False),dict(prefix_ram=True),dict(trace_committed=1),
                       dict(reset_far_padding=False),dict(session_slots=8,session_mib=768)):
            check_one('control',False,**change)
    check(out,'live.sha256')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('stage',type=Path)
    parser.add_argument('--trials',type=Path)
    args=parser.parse_args()
    require(args.work.is_absolute() and args.work.resolve().parent==seal.ROOT.resolve()
            and args.stage.parent.resolve()==args.work.resolve(),'use a new campaign directory')
    os.umask(0o077)
    args.stage.mkdir(mode=0o700,exist_ok=False)
    loader=args.stage/'permit'
    trials=args.trials or args.work/'decode-v3'
    require(trials.resolve().parent==args.work.resolve(),'invalid build family')
    src=trials/'D01_D02/src'
    subprocess.run(['g++','-std=c++20','-O1','-I.','-Iinclude',HERE/'permit.cpp',
                    'core/hsaco_bundle.cpp','-o',loader],cwd=src,check=True,env=dict(os.environ,TMPDIR=str(args.stage)))
    model=Path(json.loads((args.work/'assets.json').read_text())['model'])
    packs={}
    for kind in TRIALS:
        out,pin=build(args.work,args.stage,kind,trials)
        verify(out,kind,model,loader)
        packs[kind]=dict(live=pin,host=seal.sha(out/'build/engines/hy41/hy41_flash'),
            modules=len(list((out/'build').rglob('*.hsaco'))),
            launch='diagnostic only',device_validation=False)
    (args.stage/'receipts.json').write_text(json.dumps(packs,indent=2)+'\n')
    print('PASS 4 isolated sealed hosts, 12 supported crossover selectors, 32 refused profiles, no device access')

if __name__=='__main__':main()
