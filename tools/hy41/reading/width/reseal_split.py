#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate 6L split-stderr proofs, preserving historical 6K builder and private packs."""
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

PARENT="75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74"
RUNTIME="ae8a73623b90ededa18c2626b52243bfeb806c6d241891ea72b33bc434ca9456"
SPLIT="bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9"
SERVER="1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856"
PINS6L={**PINS,"server.py":SERVER,
        "vegajet-run":"d846fc1134bf92eee704013ca7a91f4dc50d1c6fc3da5a320cf9461eb201dde0"}


def main(which,out):
    require(out.parent==BULK and out.resolve()==out and not out.exists() and
            out.name.startswith("channels3-"+which),"new private channel output required")
    inputs={
        HERE.parent/"reseal.py":"ec639daef462753bd7094b2e3243e06fbba396ba5c174f399d9d669936020bea",
        CAMPAIGN/"seal.py":"420268ec27ddd6f9e053c4e337df035fd3c9bbbb66f963119945b256b9b77ae0",
        CAMPAIGN.parent/"thermal/launch.py":"4cafe78ae187ca75dbf39c8dff8e05d55fced1c54a845b3703e0bd4cadd22122",
        Path(__file__).resolve():sha(Path(__file__)),
        BASE/"live6l-readonly/live.sha256":PARENT,
    }
    for name,pin in PINS6L.items():
        src=ASSETS if name=="assets.json" else (CAMPAIGN if name in ("server.py","serve.sh","telemetry.py") else REPO)/name
        inputs[src]=pin
    require(all(p.resolve()==p and sha(p)==h for p,h in inputs.items()),"changed campaign inputs")
    out.mkdir(mode=0o700)
    receipts={}
    for role,(profile,runtime,host) in JOBS.items():
        if profile:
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
        entries["guarded.py"]=SPLIT
        runtime=hashlib.sha256("".join(f"{h}  {k}\n" for k,h in entries.items()).encode()).hexdigest()
        expected={**PINS6L,"COMMIT":hashlib.sha256((host+"\n").encode()).hexdigest()}
        entries.update({"runtime.sha256":runtime,"BUILT":sha(src/"BUILT")})
        expected.update({"build/engines/hy41/"+k:v for k,v in entries.items()})
        stage,fixed=out/("stage-"+role),out/role
        subprocess.run([sys.executable,"-B",CAMPAIGN/"seal.py","pack",ASSETS,src,stage,"--launch-clock"],check=True)
        shutil.copytree(stage,fixed,symlinks=True)
        for p in [*fixed.rglob("*"),fixed]:
            require(not p.is_symlink(),"unexpected link")
            p.chmod(stat.S_IMODE(p.stat().st_mode)&~0o222)
        pin=authenticate(fixed,expected)
        if role=="baseline":
            require(pin==PARENT and runtime==RUNTIME,"split baseline differs from independent seal")
        require(pin==sha(stage/"live.sha256"),"read-only copy differs")
        receipts[role]=dict(pack=pin,runtime=runtime,host=host)
    require(all(sha(p)==h for p,h in inputs.items()),"changed inputs during reseal")
    (out/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p,h in inputs.items()))
    proof=json.dumps(dict(server=SERVER,guard=SPLIT,receipts=receipts),indent=2,sort_keys=True)+"\n"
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
