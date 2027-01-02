#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained prefix diagnostics only. This never launches or activates anything."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
HY=HERE.parents[1]
sys.path.insert(0,str(HY/"campaign"))
sys.path.insert(0,str(HY/"determinism"))
import live
from compare import compare, read_trace, require, RANKS
from canary import sha
import transcript
from transcript import same,strict_json

BASE=Path("/srv/dev-bulk/builds/hy41/cert-1229-1229")
OLD=BASE/"prefix6l1"
PREVIOUS="e6c30eb1db223b85527dd67977abbcd39666840d8b7a5f08602f5d7d7ac63a34"
ORIGINAL="75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74"
CANDIDATE="335c6adaadcbc4c1212abefca4beb7d3b2e04f11eaef92e6b67d27a6280a22de"
PACKAGE=BASE/"raw/boot1511/channels5-a/replay"
HOST="b1e361a4925b1e59ca42e39d6ce2f173240ef40e80e26a10f3239be0045c3351"
MODULES=dict(base="e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137",
             per_rank=197,d02=False)
TARGET=("d4817e9e401152a8","8c6a6c71c5539dc43d967cbde60895b874fc8c09a327e1fc60a0ac0b07ee13ec",2633)
OTHER=("e19db5aa84c6f1c7","c8cdce41f4a5ebde8451979cf97ca2b3031eee0b8f62c84304eac6ba1ae7e634",1024)
NAMES=["off","ram-save","displace","ram-hit","live-hit"]


def exact(row,**fields):
    for k,v in fields.items():
        require(k in row and same(row[k],v),"typed mismatch: "+k)


def verify_pack():
    require(sha(PACKAGE/"live.sha256")==CANDIDATE,"wrong replay package")
    seen=set()
    for line in (PACKAGE/"live.sha256").read_text().splitlines():
        h,name=line.split("  ",1)
        p=PACKAGE/name
        require(p.resolve()==p and p.is_relative_to(PACKAGE) and name not in seen and
                p.is_file() and sha(p)==h and not p.stat().st_mode&0o222,"wrong package member "+name)
        seen.add(name)
    require(not any(p.is_symlink() for p in PACKAGE.rglob("*")) and
            {str(p.relative_to(PACKAGE)) for p in PACKAGE.rglob("*") if p.is_file()}==seen|{"live.sha256"},
            "unexpected package member")
    require(sha(PACKAGE/"build/engines/hy41/hy41_flash")==HOST,"wrong replay host")


def collector_state(root,r,log):
    """Reconstruct the five bound dispatches from a retained candidate report."""
    exact(r,pack=CANDIDATE,weight_kind="stock")
    require(CANDIDATE==transcript.REPLAY_PIN and HOST==transcript.REPLAY_HOST,
            "prefix identity changed")
    cmd=r["command"]
    require(len(cmd)==13 and all(type(x) is str for x in cmd),"bad command")
    seconds,port=int(cmd[2]),int(cmd[6])
    require(180<=seconds<=21600 and 0<port<=65535,"invalid lease or port")
    require(cmd==[str(live.PROJECT/"card.sh"),"live",str(seconds),"30","--",str(live.PACK/"serve.sh"),
                  str(port),"262144","--stock","--reset-far-padding","--trace-committed","2","--prefix-ram"],
            "wrong prefix command")
    a=SimpleNamespace(out=root,pin=CANDIDATE,ctx=262144,seconds=seconds,stage="prefix",trace=2,reset=True,
                      stock=True,overlay=False,prefix_ram=True)
    require(transcript.prefix_scope(a,r),"unscoped prefix receipt")
    names=[s["native_case"] for s in r["attempts"]]
    require(len(names)==len(set(names))==5 and set(names)==set(r["event_sha256"]),
            "unbound prefix request names")
    return SimpleNamespace(a=a,port=port,report=deepcopy(r),frozen_files=r["receipt_sha256"],
                          _source_sha=live.SOURCE_SHA,started_ns=r["client_started_ns"],
                          started_epoch_ns=r["client_started_epoch_ns"],trace_count=5,prefix_sent=len(names),
                          frozen_events={n:r["event_sha256"][n] for n in names},
                          frozen_copy=live.proposals.parse(log))


def admission(root,r,log):
    """Reuse the campaign's actual post-drain checks on a copy of the receipt."""
    verify_pack()
    state=collector_state(root,r,log)
    source=live.attest.manifest(state,live.PROJECT,PACKAGE,live.HERE)
    original={str(live.PACK/Path(k).relative_to(PACKAGE)) if Path(k).is_relative_to(PACKAGE) else k:v
              for k,v in source.items()}
    require(original==r["input_hashes"],"source or sealed input changed since collection")
    transcript.snapshot(state,log,PACKAGE,live.HERE)
    live.attest.telemetry(state.report,log)
    transcript.replay(state,log,PACKAGE)
    require(same(state.report,r),"attested report differs from archived input")


def checkpoint_receipts(log,records):
    """Prove native progress and cache publication in their own request windows."""
    prefixes=("HY41V2 BEGIN ","HY41V2 READER ","PROMPT case ","MEASURED SWITCH ",
              "MEASURED PROMPT ","SERVE ","HY41V2 END ","PREFIX ","HY41 shutdown ")
    lines=[line for line in log.splitlines() if line.startswith(prefixes)]
    require(len(records)==5 and all(log.count(p)==sum(s.startswith(p) for s in lines)
                                   for p in prefixes),"partial or mixed checkpoint line")
    number=r"[0-9]+\.[0-9]"
    clock=" ".join([number]*3)
    remaining=iter(lines)
    def consume(pattern):
        require(re.fullmatch(pattern,next(remaining,"")),"wrong native checkpoint order or value")
    for i,(key,t) in enumerate(records.items()):
        require(re.fullmatch(r"ask-[a-f0-9]{12}",key),"unrecognized request id")
        n=1024 if i==2 else 2633
        reused=2560 if i>2 else 0
        boundary=0 if i in (0,2) else 2560
        source=("miss","miss","miss","ram","snapshot")[i]
        count=(n+127)//128-reused//128
        tag=key[4:]
        require(t["reader"] and t["rows"],"missing reader or committed target")
        consume(rf"HY41V2 BEGIN case={key} .+")
        consume(rf"HY41V2 READER case={key} .+")
        if n>2048:
            consume(rf"PROMPT case {key}: the prefill itself would go on with {t['reader']['id']}")
        consume(rf"PROMPT case {key}: {n} tokens, way 31, {count} batches: switch {number} ms, "
                rf"reading {number} ms \(waited for rows {number}\), switch back {number} ms")
        consume(rf"MEASURED SWITCH case {key}, clock of each card: to the order of the file "
                rf"{clock} ms, back {clock} ms")
        consume(rf"MEASURED PROMPT entry 0 case {key}: {n} tokens through the prefill, "
                rf"both switches included, {number} ms, first token {t['rows'][0]['id']}, "
                r"value -?[0-9]+\.[0-9]{4}")
        consume(rf"SERVE {tag}: {n} tokens, {reused} kept, exact reader checkpoint {boundary}, source {source}")
        consume(rf"HY41V2 END case={key} count=12 reason=length offered=0 taken=0")
        if i==1:
            consume(rf"PREFIX {tag}: saved 2560 rows after complete request")
    consume(r"HY41 shutdown [a-f0-9]{32} requested")
    require(next(remaining,None) is None,"trailing checkpoint records")


def delta(x,y):
    # The common trace comparator intentionally allows a missing reader in
    # some protocols. This experiment requires equal phase coverage too.
    v=compare(x,y)
    tiles=sorted(x["tiles"].keys() & y["tiles"].keys())
    groups=sorted(x["selections"].keys() & y["selections"].keys())
    v["compared_rank_pairs"]=len(RANKS)*len(x["rows"])
    v["unequal_rank_pairs"]=sum(a[k]!=b[k] for a,b in zip(x["rows"],y["rows"],strict=True) for k in RANKS)
    v["unequal_common_tiles"]=sum(x["tiles"][k]!=y["tiles"][k] for k in tiles)
    v["unequal_common_pools"]=sum(a!=b for key in groups for a,b in
                                zip(x["selections"][key],y["selections"][key],strict=True))
    v["exact"]=bool(x["reader"] and x["reader"]==y["reader"] and x["rows"]==y["rows"]
                    and x["tiles"]==y["tiles"] and x["selections"]==y["selections"]
                    and x["end"]==y["end"] and v["diagnostic_match"])
    return v


def inspect(root,receipt,*,old):
    require(root.resolve()==root and root.parent==BASE and
            re.fullmatch("[a-z0-9][a-z0-9_-]{1,63}",root.name) and
            (not old or (root==OLD and receipt==PREVIOUS)) and
            re.fullmatch("[a-f0-9]{64}",receipt) and sha(root/"live.json")==receipt,
            "wrong independently recorded report digest")
    r=strict_json((root/"live.json").read_bytes())
    exact(r,stage="prefix",drained=True,server_rc=0,context=262144,stock=True,trace=2,reset=True,
          expected_turns=5,native_count=5,require_pairs=True,loaded_modules=MODULES,
          status="HOLD_DRIFT" if old else "COLLECTED",pack=ORIGINAL if old else CANDIDATE,
          guard_sha256=live.attest.SPLIT_GUARD if old else live.attest.PAIRED_GUARD)
    require(not any(k in r for k in ("selector","decode_tag","synthetic_fixture","error",
                                      "shutdown_errors","shutdown_error")),"non-prefix receipt")
    files={"server.log","prequeue.json","ready.frame","plan.json","ready.json","job.json",
           *(f"turn-{i:03}.json" for i in range(5))}
    require({p.name for p in root.iterdir()}==files|{"live.json"} and
            all(p.is_file() and not p.is_symlink() for p in root.iterdir()),"wrong retained files")
    evidence={f:sha(root/f) for f in files}
    exact(r,evidence_sha256=evidence,server_sha256=evidence["server.log"],
          receipt_sha256={k:v for k,v in evidence.items() if k not in ("server.log","job.json")})
    log=(root/"server.log").read_bytes().decode()
    if not old:
        admission(root,r,log)
        exact(r["launch"],host=HOST)
    records=read_trace(log.splitlines(True))
    require(len(records)==len(r["attempts"])==5,"wrong case count")
    if not old:
        checkpoint_receipts(log,records)
    rows=list(records.values())
    tm=[]
    for i,((key,t),a) in enumerate(zip(records.items(),r["attempts"],strict=True)):
        source=("miss","miss","miss","ram","live" if old else "snapshot")[i]
        reused=(0,0,0,2624,2632)[i] if old else (0,0,0,2560,2560)[i]
        cache=("off","ram","off","ram","live")[i]
        digest,full,n=OTHER if i==2 else TARGET
        exact(a,label=NAMES[i],native_case=key,cache=cache,session="" if i in (0,2) else "p1",
              process="prefix",expected_miss=i==1,
              prompt=n,sha256=full,input=digest,drafts=False,budget=12,finish="length",
              ids=[x["id"] for x in t["rows"]])
        require(same(a,strict_json((root/f"turn-{i:03}.json").read_bytes())),"turn substitution")
        exact(a["timings"],prefix_source=source,reused_tokens=reused,drafts_offered=0,drafts_taken=0,rounds=11)
        exact(a["usage"],prompt_tokens=n,completion_tokens=12,total_tokens=n+12,
              prompt_tokens_details=dict(cached_tokens=reused))
        require(not any(k in a for k in ("native_stop","eos","tool_sha256","error")) and
                all(token not in (120000,120025) for token in a["ids"]),"invalid prefix response")
        require(type(a["timings"]["first_token_ms"]) in (int,float) and
                0<a["timings"]["first_token_ms"]<=1000*a["wall"],"invalid first token timing")
        exact(t["begin"],input=digest,prompt=n,context=262144,budget=12,kv=8,drafts=0,reset=1,
              detail=1,reused=reused,source=source,cache=cache)
        exact(t["end"],count=12,reason="length",offered=0,taken=0)
        reader=i<3 or not old
        require(bool(t["reader"])==reader,"reader phase omitted or unexpected")
        measured=re.findall(rf"^PROMPT case {re.escape(key)}: {n} tokens, way 31, ([0-9]+) batches:",log,re.M)
        require(measured==([str((n+127)//128-reused//128)] if reader else []),"wrong native batch count")
        tm.append(dict(label=NAMES[i],reader=reader,batches=int(measured[0]) if reader else 0,
                       source=source,reused=reused,first_token_ms=a["timings"]["first_token_ms"]))
    pairs={NAMES[i]+"_vs_"+NAMES[j]:delta(rows[i],rows[j]) for i,j in ((0,1),(0,3),(0,4),(3,4))}
    if old:
        require(pairs["off_vs_ram-save"]["exact"] and not pairs["off_vs_ram-hit"]["exact"] and
                not pairs["off_vs_live-hit"]["exact"],"historical failure changed")
    else:
        require(all(p["exact"] for p in pairs.values()),"candidate differs from its cold control")
    return dict(job=r["job"],receipt=receipt,collector_status=r["status"],pack=r["pack"],
                turns=tm,pairs=pairs),rows


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--receipt")
    a=parser.parse_args()
    require(bool(a.candidate)==bool(a.receipt),"supply candidate and independently captured receipt together")
    previous,ref=inspect(OLD,PREVIOUS,old=True)
    result=dict(historical=previous,certified=False)
    if a.candidate:
        candidate,test=inspect(a.candidate,a.receipt,old=False)
        require(len(ref)==len(test)==5,"incomplete prefix controls")
        comparisons=[delta(ref[0],test[i]) for i in (0,1,3,4)]
        require(all(p["exact"] for p in comparisons),"candidate differs from pinned historical cold reader")
        # A separate 1,024-token cache-off turn runs immediately after the RAM
        # save. A leak on that session boundary can leave all 2,633-token
        # comparisons unchanged, including the two subsequent hits.
        displacement=delta(ref[2],test[2])
        require(displacement["exact"],"candidate differs from pinned historical displacement")
        result.update(candidate=candidate,against_historical_cold=comparisons,
                      against_historical_displacement=displacement,exact_prefix_canary=True)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
