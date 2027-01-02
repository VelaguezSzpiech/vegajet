#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated second R02 arm. Give three interleaved tokens two T2 tasks."""
import argparse
import hashlib
import os
from pathlib import Path
import re

PIN="5118dfb08ee1c0c0c77aa72d6f96729642f57fcfa645463439e27fc945a69769"
BASE=Path(os.environ["DEV_BULK"]).resolve()/"builds/hy41/cert-1229-1229/raw/boot1511"
SOURCE=BASE/"source-v3-baseline/source/ops/kernels/vj_hy41_prefill_rows128.hip"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def transform(raw):
    require(hashlib.sha256(raw).hexdigest()==PIN,"wrong original planner")
    text=raw.decode()
    original=text
    changes=[]
    def change(old,new):
        nonlocal text
        require(text.count(old)==1,"stale planner substitution")
        text=text.replace(old,new)
        changes.append((old,new))
    # In CPU dual inclusion, the common helper definitions are already present.
    include='#define VJ_MOE_LIB\n#include "vj_hy41_prefill_moe.hip"'
    change(include,"#ifndef R02_COMPARE\n"+include+"\n#endif")
    change("pc[2] = two >> 1, pc[3] = two & 1u;",
           "pc[2] = two == 3u ? 2u : two >> 1, pc[3] = uint32_t(two == 1u);")
    change("c = kb < (two & ~1u) ? 2u : 3u,", "c = two > 1u ? 2u : 3u,")
    marker="    vj_st<VjU4>(a.bitmap"
    change(marker,"""    // The unused slot of an odd pair must never expose an old token.
    if constexpr (KEEP) if (pc[2] == 2u && first[2] + 1u < a.cap[2]) {
        const VjR128Split s = vj_r128_split(p.bits[e]);
        if (s.b[0] + s.b[1] == 3u)
            vj_st<uint32_t>(a.token[2] + ((uint64_t(first[2]) + 1u) * 2u + 1u) * 4u, kPreNone);
    }
"""+marker)
    # Keep the original module's plan_mix registration and all unrelated kernels.
    mix,=[line for line in text.splitlines(True) if " void vj_hy41_pre_plan_mix(" in line]
    change(mix,"// R02 leaves the stock plan_mix entry registered.\n")
    check=text
    for old,new in reversed(changes):
        require(check.count(new)==1,"nonunique inverse patch")
        check=check.replace(new,old)
    require(check==original,"planner rollback differs")
    return text


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    out=args.out
    require(out.parent==BASE and out.resolve()==out and not out.exists() and
            re.fullmatch("r02-three-[a-z0-9.-]{1,48}",out.name),"new private B3 output required")
    code=transform(SOURCE.read_bytes())
    out.mkdir(mode=0o700)
    path=out/"three.hip"
    path.write_text(code)
    print("B3 source only",hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    os.umask(0o077)
    main()
