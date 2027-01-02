#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Authenticate private C/T/C packages against the 6n paired supervisor."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from install import HERE,BASE,B,adapter,checked,require
from build import compose,sha,PIN,ROOT
from reseal import manifest,authenticate

CAMPAIGN=HERE.parents[1]/"campaign"
REFERENCE=B/"live6n-readonly"
PARENT="c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c"
PAIRED="ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6"
ADAPTER="630eb56a3879f6f6db823868b02c348f66a7cf08e1d2a134034aea4e7b435e65"
CONTROL="359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098"


def expected(host):
    checked(REFERENCE/"live.sha256",PARENT)
    full=manifest(REFERENCE,"live.sha256")
    root="build/engines/hy41/"
    require(full[root+"hy41_flash"]==CONTROL and full[root+"guarded.py"]==PAIRED,"parent drift")
    entries=manifest(REFERENCE/root,"runtime.sha256")
    entries.update({"hy41_serve.py":ADAPTER,"hy41_flash":host})
    runtime=hashlib.sha256("".join(f"{h}  {n}\n" for n,h in entries.items()).encode()).hexdigest()
    full.update({root+"hy41_flash":host,root+"hy41_serve.py":ADAPTER,root+"runtime.sha256":runtime,
                 "COMMIT":hashlib.sha256((host+"\n").encode()).hexdigest()})
    return full,runtime


def run(hostdir,pin,out):
    require(out.parent==hostdir.parent==ROOT and out.resolve()==out and not out.exists()
            and re.fullmatch("packages-[a-z0-9.-]{1,48}",out.name),"new private output required")
    require(hostdir.resolve()==hostdir and re.fullmatch("host-[a-z0-9.-]{1,48}",hostdir.name),
            "unrecognized source")
    inputs={hostdir/"result.json":pin,hostdir/"hy41_serve.py":ADAPTER,REFERENCE/"live.sha256":PARENT,
            CAMPAIGN/"seal.py":"83f821bdfc62c8acc534948edf2687f93fc64a05e7cd0d253396f3c95046fb8b",
            CAMPAIGN.parent/"thermal/launch.py":"c713b6ef5a43c1c358f40f0add9b8de865b981776dff6471ab549e731b1a5849",
            HERE.parents[1]/"reading/reseal.py":"ec639daef462753bd7094b2e3243e06fbba396ba5c174f399d9d669936020bea",
            HERE/"packages.py":sha(HERE/"packages.py")}
    result=json.loads(checked(hostdir/"result.json",pin))
    host=hostdir/"host/hy41_flash"
    require(result["parent"]==PIN and result["adapter"]==ADAPTER and result["host"]!=CONTROL and
            checked(hostdir/"hy41_serve.py",ADAPTER)==adapter() and
            b"HY41Q07 case=ask-" in checked(host,result["host"]),"host/adapter mismatch")
    for p,d in result["tools"].items():
        inputs[HERE/p]=d
    inputs[host]=result["host"]
    inputs[hostdir/"q07.patch"]=result["patch"]
    def verify():
        require(all(p.resolve()==p and sha(p)==h for p,h in inputs.items()),"changed input")
        subprocess.run(["sha256sum","-c","--quiet",hostdir/"inputs.sha256"],check=True)
    verify()
    out.mkdir(mode=0o700)
    receipts={}
    for role,engine in [("control",BASE/"hy41_flash"),("capture",host)]:
        src=out/("runtime-"+role)
        src.mkdir(mode=0o700)
        entries=compose.runtime(BASE,PIN)
        for k in entries:
            p=src/k
            p.parent.mkdir(parents=True,exist_ok=True)
            original={"hy41_flash":engine,"hy41_serve.py":hostdir/"hy41_serve.py"}.get(k,BASE/k)
            shutil.copy2(original,p)
            if k=="hy41_serve.py":
                shutil.copymode(BASE/k,p)
            entries[k]=sha(p)
        (src/"runtime.sha256").write_text("".join(f"{h}  {k}\n" for k,h in entries.items()))
        (src/"BUILT").write_text("ok\n")
        pack=out/role
        subprocess.run([sys.executable,"-B",CAMPAIGN/"seal.py","pack",REFERENCE/"assets.json",src,pack,
                        "--launch-clock","--paired"],check=True)
        for p in [*pack.rglob("*"),pack]:
            require(not p.is_symlink(),"unexpected link")
            p.chmod(stat.S_IMODE(p.stat().st_mode)&~0o222)
        full,runtime=expected(sha(engine))
        closing=authenticate(pack,full)
        receipts[role]=dict(pack=closing,runtime=runtime,host=sha(engine))
    verify()
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    proof=dict(receipts=receipts,parent=PARENT,adapter=ADAPTER,guard=PAIRED,source=pin,
               device_access=False,promoted=False)
    (out/"proof.json").write_text(json.dumps(proof,indent=2,sort_keys=True)+"\n")
    print("PASS private Q07 packages",sha(out/"proof.json"))
    for role,r in receipts.items():
        print(role,r["pack"])


if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument("hostdir",type=Path)
    ap.add_argument("pin")
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    run(args.hostdir,args.pin,args.out)
