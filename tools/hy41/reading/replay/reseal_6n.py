#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Private 6N paired watcher reseals with the separately built exact prefix replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from reseal import BASE, BULK, ASSETS, JOBS, CAMPAIGN, REPO, PINS, sha, require, manifest, authenticate

PARENT="c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c"
RUNTIME="352dbdda348d90dfb571760fdfdf089e669ec8ffa74a0e894b9b1c3ff5930c66"
PAIRED="ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6"
SERVER="1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856"
PINS6N={**PINS,"server.py":SERVER,
        "vegajet-run":"d846fc1134bf92eee704013ca7a91f4dc50d1c6fc3da5a320cf9461eb201dde0"}


def main(which,out):
    require(out.parent==BULK and out.resolve()==out and not out.exists() and
            out.name.startswith("channels5-"+which),"new private channel output required")
    inputs={
        HERE.parent/"reseal.py":"ec639daef462753bd7094b2e3243e06fbba396ba5c174f399d9d669936020bea",
        CAMPAIGN/"seal.py":"83f821bdfc62c8acc534948edf2687f93fc64a05e7cd0d253396f3c95046fb8b",
        CAMPAIGN.parent/"thermal/launch.py":"c713b6ef5a43c1c358f40f0add9b8de865b981776dff6471ab549e731b1a5849",
        Path(__file__).resolve():sha(Path(__file__)),
        BASE/"live6n-readonly/live.sha256":PARENT,
    }
    for name,pin in PINS6N.items():
        src=ASSETS if name=="assets.json" else (CAMPAIGN if name in ("server.py","serve.sh","telemetry.py") else REPO)/name
        inputs[src]=pin
    require(all(p.resolve()==p and sha(p)==h for p,h in inputs.items()),"changed campaign inputs")
    out.mkdir(mode=0o700)
    receipts={}
    jobs=dict(JOBS,replay=("replay","610e1efca9ec9d07fe92a9579503fc03d8807d459d5bb0badf40f22343932e56",
                           "b1e361a4925b1e59ca42e39d6ce2f173240ef40e80e26a10f3239be0045c3351"))
    for role,(profile,runtime,host) in jobs.items():
        if role=="replay":
            parent=BULK/("replay-build-"+which+"1")
            inputs[parent/"result.json"]="cca11b3527c9a98a492a15dd5c0ec603ae590ee4c88ed34bbe7c24b2e9d5bd7e"
            require(sha(parent/"result.json")==inputs[parent/"result.json"],"different native replay")
            src=parent/"baseline/build/engines/hy41"
            data=json.loads((parent/"result.json").read_bytes())
            require((data["host"],data["runtime"],data["parent"])==(host,runtime,JOBS["baseline"][1]),
                    "invalid prefix host")
        elif profile:
            parent=BULK/("r7-"+profile+"-"+which)
            src=parent/role/"build/engines/hy41"
            data=json.loads((parent/"composition.json").read_bytes())
            require(data["host"]==host and data["runtime"][role]==runtime and
                    data["parent"]==JOBS["baseline"][1] and data["thermal"]==1,
                    "composition disagreement")
            inputs[parent/"composition.json"]=sha(parent/"composition.json")
        else:
            src=BASE/("raw6g" if which=="a" else "raw6h")/"build/engines/hy41"
        require(sha(src/"runtime.sha256")==runtime and (src/"BUILT").read_bytes()==b"ok\n","unknown runtime")
        inputs[src/"runtime.sha256"]=runtime
        entries=manifest(src,"runtime.sha256")
        require(entries["hy41_flash"]==host and
                entries["guarded.py"]=="cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798",
                "host or pulse supervisor changed")
        entries["guarded.py"]=PAIRED
        runtime=hashlib.sha256("".join(f"{h}  {k}\n" for k,h in entries.items()).encode()).hexdigest()
        expected={**PINS6N,"COMMIT":hashlib.sha256((host+"\n").encode()).hexdigest()}
        entries.update({"runtime.sha256":runtime,"BUILT":sha(src/"BUILT")})
        expected.update({"build/engines/hy41/"+k:v for k,v in entries.items()})
        stage,fixed=out/("stage-"+role),out/role
        subprocess.run([sys.executable,"-B",CAMPAIGN/"seal.py","pack",ASSETS,src,stage,"--launch-clock","--paired"],check=True)
        shutil.copytree(stage,fixed,symlinks=True)
        for p in [*fixed.rglob("*"),fixed]:
            require(not p.is_symlink(),"unexpected link")
            p.chmod(stat.S_IMODE(p.stat().st_mode)&~0o222)
        pin=authenticate(fixed,expected)
        if role=="baseline":
            require(pin==PARENT and runtime==RUNTIME,"paired baseline differs from independent seal")
        require(pin==sha(stage/"live.sha256"),"read-only copy differs")
        receipts[role]=dict(pack=pin,runtime=runtime,host=host)
    require(all(sha(p)==h for p,h in inputs.items()),"changed inputs during reseal")
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    proof=json.dumps(dict(server=SERVER,guard=PAIRED,receipts=receipts),indent=2,sort_keys=True)+"\n"
    (out/"proof.json").write_text(proof)
    print("PASS offline only",sha(out/"proof.json"))
    for role,r in receipts.items():
        print(role,r["pack"])


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--which",required=True,choices=["a","b"])
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    main(a.which,a.output)
