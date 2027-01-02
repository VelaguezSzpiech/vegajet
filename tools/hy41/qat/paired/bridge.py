#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Close the six real Q07 triplets for the existing TorchSpec exporter. CPU only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat

from teacher import (ARCHIVE,CORPUS,EXPORT,FILES,PILOT,PROOF,REFERENCE,ROLES,
                     checked,checked_rows,data_owner,dataset,digest,require,roster,sha,strict_json)
from retained import triplet
from install import B

WEIGHTS="2ebe20b51e3e5ec996cd66705e81f98f06468bbf39ea9286798b3eae45a934b2"


def index(raw):
    """Externally saved live.json digests, in control/capture/rollback order."""
    rows=strict_json(raw)
    require(type(rows) is dict and set(rows)==set(roster()),"incomplete pilot or forbidden split")
    paths=set()
    pins=set()
    for name,pairs in rows.items():
        require(type(pairs) is list and len(pairs)==len(ROLES),"one complete triplet per case")
        for pair in pairs:
            require(type(pair) is list and len(pair)==2 and all(type(x) is str for x in pair),
                    "bad lease evidence")
            folder,pin=pair
            path=Path(folder)
            require(path.parent==B and path.as_posix()==folder and
                    re.fullmatch("[a-z0-9][a-z0-9_-]{1,63}",path.name)
                    and re.fullmatch("[0-9a-f]{64}",pin) and folder not in paths and pin not in pins,
                    "invalid or repeated lease")
            paths.add(folder)
            pins.add(pin)
    return rows


def review(path,pin):
    records=index(checked(path,pin))
    results={}
    jobs=set()
    for name,pairs in sorted(records.items()):
        r=triplet(name,pairs)
        require(len(set(r["turns"]))==3 and not jobs.intersection(r["turns"]),"reused job")
        jobs.update(r["turns"])
        results[name]=r
    require(len(jobs)==18 and sha(path)==pin,"source matrix changed")
    return results


def audit(path,pin,subject):
    """The independent auditor must identify the exact matrix reviewed."""
    report=checked(path,pin).decode()
    verdicts=re.findall(r"^VERDICT:\s*(\S+)\s*$",report,re.M)
    require(verdicts==["PASS"] and report.rstrip().endswith("VERDICT: PASS")
            and re.search(r"(?<![a-f0-9])"+re.escape(subject)+r"(?![a-f0-9])",report),
            "missing independent pass for the exact external receipt index")


def immutable(path,contents):
    with path.open("xb") as f:
        f.write(contents)
        f.flush()
        os.fchmod(f.fileno(),0o400)
        os.fsync(f.fileno())
    pin=digest(contents)
    require(sha(path)==pin,"copy mismatch")
    return pin


def record(dest,name,corpus,proof,receipt_pin,audit_pin):
    """Only materialize after the authentic triplet and matrix review pass."""
    case=dest/name
    case.mkdir(mode=0o700)
    row=corpus[name]
    folder=PILOT/row["split"]/name
    copied={}
    for filename,key in (("request","request"),("turn.txt","turn")):
        copied[filename]=immutable(case/filename,checked(folder/filename,row[key]))
    for role,(path,pin),job in zip(ROLES,proof["inputs"],proof["turns"],strict=True):
        folder=Path(path)
        r=strict_json(checked(folder/"live.json",pin))
        require(r["role"]==role and r["job"]==job and r["case"]==name,"receipt role drift")
        copied[role+".log"]=immutable(case/(role+".log"),checked(folder/"server.log",r["server_sha256"]))
    capture=proof["teacher"]
    data_owner(FILES,capture["job"],"capture")
    buf=checked_rows(FILES/capture["job"]/"rows.hq07",capture["sha256"],capture["bytes"])
    copied["rows.hq07"]=immutable(case/"rows.hq07",buf)
    del buf
    receipt=dict(row,kind="HY41_Q07_REVIEWED",arm="stock",context=262144,
                 target_manifest=WEIGHTS,control_build=proof["control"],capture_build=proof["capture"],
                 rollback_build=proof["rollback"],jobs=proof["turns"],inputs=proof["inputs"],
                 packages_sha256=PROOF,corpus_sha256=CORPUS,reviewed_index_sha256=receipt_pin,
                 audit_sha256=audit_pin,exporter_sha256=EXPORT,sha256=copied)
    pin=immutable(case/"receipt.json",encoded(receipt))
    # Exercise the actual downstream loader on the copy, one case at a time.
    loaded=dataset.load(case,pin,corpus=corpus)
    require(loaded[1]==name and len(loaded[3])==capture["rows"],"exporter mapping mismatch")
    case.chmod(0o500)
    return [str(case),pin]


def encoded(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def publish(index_path,pin,independent,decision):
    audit(independent,decision,pin)
    rows=review(index_path,pin)
    require(FILES.resolve()==FILES and stat.S_IMODE(FILES.stat().st_mode)==0o700 and
            FILES.stat().st_uid==os.getuid(),"unsafe publication directory")
    assets=strict_json(checked(REFERENCE/"assets.json",sha(ARCHIVE/"capture/assets.json")))
    listing="".join(p["sha256"]+"  "+p["file"]+"\n" for p in assets["files"]).encode()
    require(digest(listing)==WEIGHTS,"different target assets")
    corpus=dataset.partition(strict_json(checked(PILOT/"corpus.json",CORPUS)))
    dest=FILES/("reviewed-"+pin)
    dest.mkdir(mode=0o700)
    cases=[record(dest,name,corpus,proof,pin,decision) for name,proof in rows.items()]
    audit(independent,decision,pin)
    immutable(dest/"audit.md",checked(independent,decision))
    immutable(dest/"receipts.json",checked(index_path,pin))
    final=dest/"reviewed-index.json"
    idx=dict(cases=cases,corpus_sha256=CORPUS,source_sha256=pin,audit_sha256=decision)
    # The reviewed index is the commit marker. Leave failed copies for diagnosis.
    result=immutable(dest/"index.partial",encoded(idx))
    os.link(dest/"index.partial",final)
    (dest/"index.partial").unlink()
    dest.chmod(0o500)
    print("TorchSpec capture index",result,final)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("index",type=Path)
    p.add_argument("sha256")
    p.add_argument("--review",nargs=2,metavar=("AUDIT_MD","AUDIT_SHA256"))
    args=p.parse_args()
    require(re.fullmatch("[0-9a-f]{64}",args.sha256),"invalid source digest")
    if args.review:
        path,pin=args.review
        publish(args.index,args.sha256,Path(path),pin)
    else:
        print(encoded(dict(receipt_sha256=args.sha256,results=review(args.index,args.sha256))).decode(),end="")


if __name__=="__main__":
    main()
