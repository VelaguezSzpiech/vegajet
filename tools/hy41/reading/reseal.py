#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline, private reseal from reproduced raw6g/h and raw7 runtimes.

The server digest must come from the independent channel review. No service
startup, GPU access, package activation, or changes to prior artifacts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
CAMPAIGN=HERE.parent/"campaign"
BASE=Path(os.environ["DEV_BULK"]).resolve()/"builds/hy41/cert-1229-1229"
BULK=BASE/"raw/boot1511"
ASSETS=BASE/"live5-readonly/assets.json"
JOBS={
    "baseline":(None,"76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5",
                "359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098"),
    "cancel":("cancel","963e19c4db4460ecc4e037d12f0294ca7c2b7ae0ed9027c4a4b208b73abbb580",
              "3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046"),
    "control":("r03","dcb4bfd5848a5e6902f1d35dba549aa37920434ff2b1eba93519255887a84992",
               "fb5b4b84c0d8d75891d62176b34fd242ec04aec90fcb60c6c86e27b8970d2288"),
    "cut":("r03","4ae7f49c58801e119e37c6f505a3b06b8663e2e15c6e2113cca38da1b501e41d",
           "fb5b4b84c0d8d75891d62176b34fd242ec04aec90fcb60c6c86e27b8970d2288"),
    "g":("g","01108e44eb4d2c33c47a56e86854d3629e905e912c540adcb895d1c538f45079",
         "e9430f7f760ddb4ed291ca742ebb87fc7ad431b3c4c29c64963f8b683c1907c8"),
}
PINS={
    "assets.json":"a90fa360bef547964a5bc814b8f01cd33d00505ecb7950414d5e8f9bbdae716a",
    "engines/engines.json":"f6e59d302239ffdaf3ebd4c4a55bac81aa59151df88e03dc18c02fe193c367dc",
    "engines/vegajet_profiles.json":"ba86535ca9e2e63ebd72ec0ccc8ba74ccf1a68fe8af16cf50caef70bf909b0e3",
    "serve.sh":"bc06b25b19c595a09dff1e74edfd081e595516719870842fcfc85a916ae4b3d0",
    "telemetry.py":"2b42410787401f398f88de6256018d16b487fcaef8cbfc579dfca61ec79fd1d1",
    "vegajet-run":"51ed8bced99a7e3971ec797bbed90f0105b7232f0811aa86de8f5a28598e24db",
}
SEAL="16340d0c422561b4a8ea80c63dd828df2205e3db3b5f245483054beea0131d9c"
LAUNCH="fec5448681b4c6ac3c27db2019002d661de32597e634f1456faf444d17caf9c7"
TIMED="90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def manifest(root,name):
    entries={}
    for line in (root/name).read_text().splitlines():
        h,key=line.split("  ",1)
        p=root/key
        require(key not in entries and p.is_relative_to(root) and not Path(key).is_absolute() and
                Path(key).as_posix()==key and ".." not in Path(key).parts and p.resolve()==p and
                p.is_file() and sha(p)==h,"foreign or changed member "+key)
        entries[key]=h
    return entries


def authenticate(path,expected):
    require(path.resolve()==path and path.stat().st_mode & 0o077==0,"private package required")
    require(manifest(path,"live.sha256")==expected,"unrecognized package manifest")
    names=set()
    for p in path.rglob("*"):
        s=p.lstat()
        require(s.st_uid==os.getuid() and (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode)) and
                not s.st_mode & 0o022 and (p.is_dir() or s.st_nlink==1),"insecure pack member")
        if p.is_file():
            names.add(str(p.relative_to(path)))
    require(names==expected.keys()|{"live.sha256"},"unexpected package dependency")
    return sha(path/"live.sha256")


def reseal(args):
    out=args.output
    require(out.parent==BULK and out.resolve()==out and not out.exists() and
            re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,80}",out.name),"new private channel output required")
    require(re.fullmatch(r"[a-f0-9]{64}",args.server),"independent server digest required")
    pins=dict(PINS,**{"server.py":args.server})
    inputs={CAMPAIGN/"seal.py":SEAL,Path(__file__).resolve():sha(Path(__file__))}
    extra=[]
    if args.launch_clock:
        inputs[HERE.parent/"thermal/launch.py"]=LAUNCH
        extra.append("--launch-clock")
    for name,pin in pins.items():
        src=ASSETS if name=="assets.json" else (CAMPAIGN if name in ("server.py","serve.sh","telemetry.py") else REPO)/name
        inputs[src]=pin
    require(all(p.resolve()==p and sha(p)==h for p,h in inputs.items()),"changed campaign inputs")
    require(b"HY41 channel " in (CAMPAIGN/"server.py").read_bytes(),"old merged observer rejected")
    out.mkdir(mode=0o700)
    receipts={}
    for role,(profile,runtime,host) in JOBS.items():
        if profile:
            parent=BULK/("r7-"+profile+"-"+args.which)
            require((parent/"composition.json").is_file(),"missing sealed composition "+profile)
            src=parent/role/"build/engines/hy41"
            data=json.loads((parent/"composition.json").read_bytes())
            require(data["host"]==host and data["runtime"][role]==runtime and
                    data["parent"]==JOBS["baseline"][1] and data["thermal"]==1,
                    "composition disagreement")
            inputs[parent/"composition.json"]=sha(parent/"composition.json")
        else:
            src=BASE/("raw6g" if args.which=="a" else "raw6h")/"build/engines/hy41"
        require(sha(src/"runtime.sha256")==runtime and (src/"BUILT").read_bytes()==b"ok\n",
                "unknown runtime "+role)
        inputs[src/"runtime.sha256"]=runtime
        entries=manifest(src,"runtime.sha256")
        require(entries["hy41_flash"]==host and
                entries["guarded.py"]=="cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798",
                "host or pulse supervisor changed")
        # Derive the new receipt independently of seal.py, before creation.
        if args.launch_clock:
            entries["guarded.py"]=TIMED
            expected_runtime="".join(f"{h}  {k}\n" for k,h in entries.items())
            runtime=hashlib.sha256(expected_runtime.encode()).hexdigest()
        expected={**pins,"COMMIT":hashlib.sha256((host+"\n").encode()).hexdigest()}
        entries.update({"runtime.sha256":runtime,"BUILT":sha(src/"BUILT")})
        expected.update({"build/engines/hy41/"+k:v for k,v in entries.items()})
        stage=out/("stage-"+role)
        fixed=out/role
        subprocess.run([sys.executable,"-B",CAMPAIGN/"seal.py","pack",ASSETS,src,stage,*extra],check=True)
        shutil.copytree(stage,fixed,symlinks=True)
        for p in [*fixed.rglob("*"),fixed]:
            require(not p.is_symlink(),"unexpected link")
            p.chmod(stat.S_IMODE(p.stat().st_mode)&~0o222)
        pin=authenticate(fixed,expected)
        if args.launch_clock and role=="baseline":
            require(pin=="1b549b9ef1877014a855568728276865d6fba61fcadf7521ca8116de3e54bd0c",
                    "timed baseline differs from independently sealed reference")
        require(pin==sha(stage/"live.sha256"),"read-only copy differs")
        receipts[role]=dict(pack=pin,runtime=runtime,host=host)
    require(all(sha(p)==h for p,h in inputs.items()),"changed inputs during reseal")
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    proof=json.dumps(dict(server=args.server,receipts=receipts),indent=2,sort_keys=True)+"\n"
    (out/"proof.json").write_text(proof)
    print("PASS offline only",sha(out/"proof.json"))
    for role,r in receipts.items():
        print(role,r["pack"])


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--server",required=True)
    parser.add_argument("--which",required=True,choices=["a","b"])
    parser.add_argument("--launch-clock",action="store_true")
    parser.add_argument("output",type=Path)
    reseal(parser.parse_args())
