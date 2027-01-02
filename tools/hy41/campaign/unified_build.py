#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Clean, CPU-only, reproducible C++20 Spine and HY41 campaign reference build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
PIN=Path('/srv/dev/opt/vegajet-hy41/bab54646-thermal90')
PARENT='f8b3fe9d2d4009708160c2f68f821644d76fe0bbe7ed38d3d3e0838234c1a5d4'
SEAL='0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf'
REF=ROOT/'ras-builds/raw6r-a'
HEAVY=Path('/srv/dev/projects/hy41-flash/heavy.sh')
TOOLCHAIN=Path('/srv/dev/opt/therock-7.12')
KERNEL='ops/kernels/spine/coarse_fine_indexer.hip'
OUTPUTS=('libvegajet_spine.a','test_spine','test_spine_v2','hsaco/coarse_fine_indexer.hsaco')
ARCHIVE=('build/engines/hy41/hy41_flash','build/engines/hy41/guarded.py',
         'build/engines/hy41/runtime.sha256','live.sha256')

def need(ok,why):
    if not ok:raise ValueError(why)

def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def members(root):
    paths={}
    for kind in ('mod','pmod'):
        for file in sorted((root/kind).rglob('*')):
            if file.is_dir():continue
            need(file.is_file() and not file.is_symlink(),'unexpected module alias')
            paths[str(file.relative_to(root))]=sha(file)
    need(bool(paths),'empty code inventory')
    return paths

def cmd(args,cwd,env,log):
    with log.open('xb') as f:
        run=subprocess.run(args,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f'exit {run.returncode}, see {log}')

def inputs():
    watched=['vegajet-run',KERNEL,'CMakeLists.txt','engines/engines.json',
             'engines/vegajet_profiles.json','core/spine/thermal_guard.cpp',
             'include/vegajet/spine/thermal_guard.hpp','core/spine/chat_format.cpp',
             'tools/hy41/compile_host.sh','tools/hy41/build_hy41.sh','tools/hy41/patch_heat.py',
             'tools/hy41/determinism/raw.patch','tools/hy41/thermal/dispatch.hpp',
             'tools/hy41/thermal/pulse.py','tools/hy41/thermal/launch.py',
             'tools/hy41/guarded.py','tools/hy41/heat_frame.hpp','tools/hy41/watch.cpp',
             'tools/hy41/campaign/unified_build.py','tools/hy41/campaign/seal.py',
             'tools/hy41/campaign/telemetry.py','tools/hy41/campaign/server.py','tools/hy41/campaign/serve.sh']
    return {f:sha(REPO/f) for f in watched}

def products(out):
    spine=out/'build/engines/spine'
    pack=out/'pack'
    runtime=pack/'build/engines/hy41'
    result={'spine/'+f:sha(spine/f) for f in OUTPUTS}
    need(sha(pack/'live.sha256')==SEAL==sha(REF/'live.sha256'),'different stock seal')
    result.update({'pack/'+f:sha(pack/f) for f in ARCHIVE})
    inventory=members(runtime)
    need(members(PIN)==inventory,'different tuned code objects')
    return dict(products=result,tuned_files=len(inventory),
                tuned_code_objects=sum(k.endswith('.hsaco') for k in inventory),modules=inventory)

def run(label):
    need(os.getuid()>0 and not os.getenv('GPUQ_JOB_ID') and not os.getenv('GPUQ_CARDS'),
         'compile offline as the workstation user')
    need(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,62}',label),'invalid build name')
    out=ROOT/('unified-'+label)
    out.mkdir(mode=0o700)
    need(sha(PIN/'live.sha256')==PARENT and sha(REF/'live.sha256')==SEAL,'wrong build parent')
    start=time.monotonic_ns()
    env=dict(os.environ,VEGAJET_HOME=str(out),VEGAJET_HY41_PIN=str(PIN),
             VEGAJET_ROCM_PATH=str(TOOLCHAIN),TMPDIR=str(out),HY41_WATCH_UID='a000000000000003',
             MEM='1500M',HY41_DIAGNOSTIC='1',HY41_HEAT_AUDIT='1',PYTHONDONTWRITEBYTECODE='1')
    for key in ('HIPCC_COMPILE_FLAGS_APPEND','HIPCC_LINK_FLAGS_APPEND','HIPCC_COMPILE_FLAGS',
                'HIPCC_LINK_FLAGS','HIP_PATH','HIP_DEVICE_LIB_PATH','CUDA_PATH','HIPCC_VERBOSE'):
        env.pop(key,None)
    before=inputs()
    cmd(['sha256sum','-c','--strict','--quiet','live.sha256'],REF,env,out/'parent.log')
    # The HIP default ID includes compiler arguments, including a new build
    # directory. Bind this one translation unit to its actual source instead.
    cuid=before[KERNEL][:16]
    flag='-cuid='+cuid
    for target in ('spine','hy41'):
        settings=(dict(env,HIPCC_COMPILE_FLAGS_APPEND=flag,HIPCC_LINK_FLAGS_APPEND=flag)
                  if target=='spine' else env)
        cmd([HEAVY,'/usr/bin/time','-v',REPO/'vegajet-run','build',target,'--jobs','1'],
            REPO,settings,out/(target+'.log'))
    cmd([sys.executable,'-IB',HERE/'seal.py','pack','--launch-clock','--paired',
         REF/'assets.json',out/'build/engines/hy41',out/'pack'],REPO,env,out/'seal.log')
    result=products(out)
    need(before==inputs(),'build inputs changed')
    record=dict(schema=1,scope='offline TP3 stock control',hardware=False,promotion=False,
                started_ns=start,finished_ns=time.monotonic_ns(),parent=PARENT,inputs=before,
                cuid=cuid,rocm=str(TOOLCHAIN),commit=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),**result)
    with (out/'reproduced.json').open('x') as f:
        json.dump(record,f,sort_keys=True,indent=2)
        print(file=f)
    print(json.dumps(dict(path=str(out),proof=sha(out/'reproduced.json'),
                          artifacts=result['products'],modules=result['tuned_code_objects'])))

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    run(parser.parse_args().label)
