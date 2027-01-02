#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the complete D05 host-only repeated measurements. Never claims token throughput."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

LENGTHS={"code":294,"tool":194,"en":294,"unique":294}
CONTEXTS=(200000,980144)
ROUTES=("stock","indexed","suffix")
INPUT="d9d8c564d37efa7a503abcd1214da72ac5570386641217e15e22fa50d9bbaea6"
HEADER="text,n,edit,iteration,pass,route,rounds,offered,taken,queries,hits,sum_match_len,appended,bytes,states,chain_fallbacks,update_ns,query_ns,total_us".split(",")
PARITY=["rounds","offered","taken","queries","hits","sum_match_len"]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, repeats=3):
    check(repeats>=3 and repeats%3==0, "balanced three-way alternation required")
    check(sha(path/"input.txt")==INPUT,"changed replay traces")
    records={}
    with (path/"bench.csv").open(newline="") as stream:
        rows=csv.reader(stream,strict=True)
        check(next(rows)==HEADER,"unexpected CSV")
        for idx,cells in enumerate(rows):
            check(len(cells)==len(HEADER),"truncated row")
            text,n,edit,it,turn,route,*measurements=cells
            key=(text,int(n),int(edit),int(it),int(turn),route)
            check(key not in records,"duplicated case")
            check(route==ROUTES[(idx//2+int(it))%3],"unbalanced route order")
            d={field:int(x) for field,x in zip(HEADER[6:-1],measurements[:-1],strict=True)}
            d["total_us"]=float(measurements[-1])
            check(all(math.isfinite(x) and x>=0 for x in d.values()) and d["total_us"]>0,
                  "nonfinite or negative result")
            check(d["rounds"]+d["taken"]==LENGTHS[text]-1 and d["taken"]<=d["offered"]
                  and d["hits"]<=d["offered"]<=d["hits"]*3 and d["hits"]<=d["queries"]<=d["rounds"]
                  and d["hits"]*5<=d["sum_match_len"]<=d["hits"]*16,"invalid decision counts")
            check(d["update_ns"]+d["query_ns"]<=d["total_us"]*1000+51,"impossible subinterval")
            if route=="suffix":
                appended=(int(n) if int(turn)==0 else 4)+LENGTHS[text]
                check(d["appended"]==appended and d["bytes"] and d["states"]>int(n),"suffix reuse mismatch")
            else:
                check(not d["appended"] and not d["states"] and bool(d["bytes"])==(route=="indexed"),
                      "unexpected index memory")
            records[key]=d
    cases=set(product(LENGTHS,CONTEXTS,range(2),range(repeats),range(2),ROUTES))
    check(records.keys()==cases,"incomplete matrix")
    return records


def report(path,repeats=3):
    records=read(path,repeats)
    runs=[]
    for text,n,edit in product(LENGTHS,CONTEXTS,range(2)):
        result=dict(text=text,prior_ids=n,edited=bool(edit))
        for turn,kind in enumerate(("cold","resumed")):
            item=result[kind]={}
            parity=None
            for route in ROUTES:
                r=[records[text,n,edit,it,turn,route] for it in range(repeats)]
                counts=[{k:d[k] for k in PARITY} for d in r]
                if parity is None:
                    parity=counts[0]
                    item.update(parity)
                check(all(x==parity for x in counts),"copy proposal counts changed")
                for field in ("appended","bytes","states","chain_fallbacks"):
                    check(len({d[field] for d in r})==1,field+" unstable")
                elapsed=[d["total_us"] for d in r]
                item[route]=dict(total_us=median(elapsed),min_us=min(elapsed),max_us=max(elapsed),
                                 update_us=median(d["update_ns"] for d in r)/1000,
                                 query_us=median(d["query_ns"] for d in r)/1000,
                                 **{k:r[0][k] for k in ("bytes","states","appended","chain_fallbacks")})
        c=result["cold"]
        r=result["resumed"]
        cold_extra=c["suffix"]["total_us"]-c["indexed"]["total_us"]
        resume_saved=r["indexed"]["total_us"]-r["suffix"]["total_us"]
        result["sensitivity_additional_turns_to_amortize_suffix_vs_index"]=(
            math.ceil(max(0,cold_extra)/resume_saved) if resume_saved>0 else None)
        runs.append(result)
    return dict(schema="hy41.width.copy.cpu.1",cpu_only=True,throughput_claim=False,
                samples=len(records),repeats=repeats,sha256={p:sha(path/p) for p in ("bench","bench.csv","input.txt")},
                limitations=["Repeated host-only microbenchmarks with synthetic random prefixes and teacher-forced continuations.",
                             "No DFly fallback execution, GPU overlap, live session or model output measurements.",
                             "Full setup and per-request teardown included. Retained session destruction outside timer.",
                             "Memory counts vector capacities only. CPU load was shared.",
                             "The amortization count assumes all further turns look like the one observed continuation."],
                cases=runs)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("path",type=Path)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    print(json.dumps(report(a.path,a.repeats),indent=2,allow_nan=False))
