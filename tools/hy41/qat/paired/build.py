#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only Q07 private diagnostic. Use the supervised heavy slot."""
import argparse
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

from install import HERE,BASE,B,A,PILOT,CORPUS,HEADER,PATCH,install,adapter,require

sys.path.insert(0,str(HERE.parents[1]/"reading"))
import compose
from compose import sha

PIN="76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5"
HEAT="5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062"
GENERATOR="e78e57ddf55a938f92252a29a3c81f0ada6861b11846db258bbca87cbf796b75"
DISPATCH="03c7471f6d2758e73cb257be17f36d8674487b710ec8900729598ec62887ba84"
SOURCE="0e1f491675dad3eef615c706e20be92d9dec814fe3a71c1f4822fb75757e1a0f"
ROOT=B/"qat_capture3"


def build(out):
    require(out.parent==ROOT and out.resolve()==out and not out.exists() and
            re.fullmatch("host-[a-z0-9.-]{1,48}",out.name),"fresh private path required")
    require(os.environ.get("HY41_HEAT_AUDIT")=="1","only heartbeat parent eligible")
    inputs={HERE.parents[1]/"reading/compose.py":"7ecfca0d45caa004c5dd34a68e1a9d01906d93aac635d87be902c81cf8129d3e",
            HERE.parent/"capture.hpp":HEADER,A/"tap.patch":PATCH,PILOT/"corpus.json":CORPUS,
            **{HERE/p:sha(HERE/p) for p in ("install.py","binding.hpp","build.py","policy.py")}}
    def verify():
        for path,h in inputs.items():
            require(not path.is_symlink() and path.is_file() and sha(path)==h,"changed input: "+str(path))
    verify()
    out.mkdir(mode=0o700)
    compose.build(SimpleNamespace(profile="baseline",base=BASE,pin=PIN,heat=HEAT,
                  generator=GENERATOR,dispatch=DISPATCH,output=out/"parent",prepare=True))
    ref=out/"parent/source"
    require(sha(out/"parent/staged.sha256")==SOURCE,"unexpected guarded source")
    src=out/"source"
    shutil.copytree(ref,src,symlinks=True)
    names=install(src)
    delta=[]
    for name in sorted(names):
        prior=ref/name
        before=prior.read_text().splitlines(keepends=True) if prior.exists() else []
        after=(src/name).read_text().splitlines(keepends=True)
        require(before!=after and (src/name).resolve()==src/name,"bad delta")
        delta.extend(difflib.unified_diff(before,after,"a/"+name if before else "/dev/null","b/"+name))
    (out/"q07.patch").write_text("".join(delta))
    subprocess.run(["patch","-p1","--fuzz=0","--batch","--dry-run","-R","-i",out/"q07.patch"],cwd=src,check=True)
    (out/"hy41_serve.py").write_bytes(adapter())
    tree={p:sha(src/p) for p in names}
    subprocess.run(["bash",compose.HY/"compile_host.sh",out/"host"],cwd=src,check=True)
    host=out/"host/hy41_flash"
    require(b"HY41Q07 case=ask-" in host.read_bytes(),"absent capture")
    verify()
    require(all(sha(src/p)==h for p,h in tree.items()) and (out/"hy41_serve.py").read_bytes()==adapter(),
            "private source mutated")
    subprocess.run(["sha256sum","-c","--quiet",out/"parent/staged.sha256"],cwd=ref,check=True)
    summary=dict(schema="hy41.q07.paired.native.1",parent=PIN,source=tree,patch=sha(out/"q07.patch"),
                 tools={p.name:inputs[p] for p in inputs if p.parent==HERE},
                 host=sha(host),adapter=sha(out/"hy41_serve.py"),device_access=False,promoted=False)
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    (out/"result.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("PASS offline Q07",sha(out/"result.json"),summary["host"])


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("out",type=Path)
    build(p.parse_args().out)
