#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare cold and replay native planner output byte by byte, never loading a driver."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from native import HERE, Z, CHECKED, require, sha

PREFILL="01843e6f454325ee1ff0fcc1ef1dd62b11fe7b7ac4ee6fac4ed9b1897493ee04"


def main(root,out):
    require(root.parent==Z and out.parent==Z and root.resolve()==root and
            out.resolve()==out and not out.exists() and re.fullmatch("replay-plans-[a-z0-9.-]+",out.name),
            "fresh private plans directory required")
    old=root/"parent/source"
    new=root/"source"
    cfg=root/"host/cmake/generated"
    require(old.is_dir() and new.is_dir() and cfg.is_dir(),"prepare both source trees first")
    require(all(sha(old/p)==h for p,h in CHECKED.items()),"changed cold reference")
    model_path=Path(os.environ["VEGAJET_HY41_PIN"])/"models.size"
    size,model=model_path.read_text().splitlines()[0].split(maxsplit=1)
    require(int(size)==72238177280 and Path(model).stat().st_size==int(size),"first GGUF shard changed")
    out.mkdir(mode=0o700)
    env=dict(os.environ,TMPDIR=str(out))
    shadow=out/"cpu"
    (shadow/"tools").mkdir(parents=True)
    inputs={p:sha(p) for p in (HERE/"plans.cpp",HERE/"plans.py",model_path,root/"replay.patch",
                               *[new/n for n in ("tools/hy41_prompt.cpp","core/hy41_prefix.hpp","core/hy41_replay.hpp")])}
    for path in (old,new):
        require(sha(path/"tools/hy41_prompt.hpp")==CHECKED["tools/hy41_prompt.hpp"] and
                sha(path/"tools/hy41_prefill_engine.cpp")==PREFILL,"planner hook changed")
    # CPU-only access to the actual reader. The original handler references
    # KFD teardown. Refuse an attached device and link no KFD object.
    h=(old/"tools/hy41_prompt.hpp").read_text()
    require(h.count("private:\n    struct Impl;")==1,"unknown reader definition")
    (shadow/"tools/hy41_prompt.hpp").write_text(
        h.replace("private:\n    struct Impl;","private:\n    friend struct ReplayPlanTest;\n    struct Impl;"))
    p=(old/"tools/hy41_prefill_engine.cpp").read_text()
    a=p.index("    if (kfd::Device* d = std::exchange(g_dev, nullptr)) {")
    b=p.index("    std::exit(asked ? 143 : 1);",a)
    require(p[a:b].count("\n")==6 and "d->shutdown()" in p[a:b],"unexpected fatal handler")
    (shadow/"tools/hy41_prefill_engine.cpp").write_text(p[:a]+"    if (g_dev) std::abort();\n"+p[b:])
    bins=[]
    for name,path in (("cold",old),("replay",new)):
        binary=out/name
        opts=["-DHY41_REPLAY_PLAN"] if name=="replay" else []
        subprocess.run(["g++","-std=c++20","-ffunction-sections","-fdata-sections","-fno-omit-frame-pointer",
                        "-isystem",str(shadow),"-isystem",".","-isystem",str(cfg),"-isystem","include",
                        "-isystem","/usr/include/libdrm","-Wall","-Wextra","-Werror",
                        "--param","ggc-min-expand=5","--param","ggc-min-heapsize=16384","-O1",
                        *opts,str(HERE/"plans.cpp"),"core/gguf_reader.cpp","-Wl,--gc-sections","-pthread","-o",binary],
                        cwd=path,env=env,check=True)
        symbols=subprocess.check_output(["nm","-C",binary],env=env)
        require(b"kfd::Device::" not in symbols,"unexpected driver dependency")
        (out/(name+".symbols")).write_bytes(symbols)
        bins.append(binary)
    stream=sha256()
    n=0
    workers=[]
    try:
        for binary in bins:
            with (out/(binary.name+".log")).open("xb") as err:
                workers.append(subprocess.Popen([binary,model],env=env,stdout=subprocess.PIPE,stderr=err))
        while True:
            x,y=[p.stdout.read(1<<18) for p in workers]
            if x!=y:
                at=next((k for k,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
                raise ValueError(f"descriptor mismatch at stream byte {n+at}")
            if not x:
                break
            stream.update(x)
            n+=len(x)
        require([p.wait() for p in workers]==[0,0],"planner failed")
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
            p.wait()
            p.stdout.close()
    logs=[(out/(b.name+".log")).read_text().splitlines()[-1] for b in bins]
    require(logs[0]==logs[1],"planner totals differ")
    match=re.fullmatch(r"PASS plans=(\d+) descriptors=(\d+) arguments=(\d+)",logs[0])
    require(match and n>0 and all(sha(p)==h for p,h in inputs.items()),"invalid proof or changed input")
    plans,descriptors,arguments=map(int,match.groups())
    require(plans>300 and descriptors>1000000 and arguments>descriptors,"undersized comparison")
    result=dict(cpu_only=True,device_opened=False,plans=plans,launches=descriptors,argument_bytes=arguments,
                stream_bytes=n,stream_sha256=stream.hexdigest(),binaries={p.name:sha(p) for p in bins},
                limitations=["Matched absolute relay tags isolate numerical kernel arguments.",
                             "GGUF metadata and simulated addresses only. No weights or kernels executed."])
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    (out/"proof.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("PASS CPU only",result)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    main(a.root,a.out)
