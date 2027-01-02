#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual release arm list builder at all pilot widths, without devices."""
import argparse
from pathlib import Path
import subprocess

from install import BASE,checked,replace

TEST="62d773f58fc33f1824db0f43f76d644bc5a69522461a22bcbeea86d6da2e8780"
ARM="d5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6"

CHECK=r'''
            q07::Capture qat;
            qat.prompt=512;
            qat.width=k;
            unsigned hits=0;
            for (const RowLaunch& row:out) {
                const auto& x=row.x;
                qat.tap(x.layer,x.what,row.row,[&](unsigned m,size_t off) {
                    const auto b=rows[c].row(b0[c],m);
                    LinInKA one;
                    RmInKA many;
                    auto ptr=rows_get(x,one)?one.in.x:rows_get(x,many)?rm_row(many,m).in.x:0;
                    if(!m && !pos && !c)
                        std::printf("k=%u l=%u %s %s rows=%u layer_input=%llx expect=%llx\n",
                          k,x.layer,x.kernel,x.what,row.rows,(long long)ptr,(long long)b.cur);
                    CHECK(row.rows==k && ptr && ptr==b.cur && is_sparse(x.layer));
                    CHECK(off==(4*(hits/k)+m)*q07::stride);
                    ++hits;
                });
            }
            CHECK(hits==5*k && qat.seen==5);
            count+=hits;
        }
    };
    const Set options={"release",true,true,true,true,true,true,true,false};
    for (unsigned pos:{0u,121u,245u,433u}) for (unsigned k=1;k<=4;++k)
        pass_of(options,pos,k,1u);
    std::printf("PASS k=1,2,3,4 positions=4 cards=3 taps=%u\n",count);
}
'''


def source(src):
    text=checked(src/"tests/test_hy41_rows_wait.cpp",TEST).decode()
    base=text[text.index("struct Set {"):text.index("            for (const RowLaunch& r : out) p[c]")]
    text=text[:text.index("struct Res {")]+'#include "tools/hy41_q07.hpp"\n'+base+CHECK
    text=replace(text,"!on.engram2","on.engram2 && on.engram3")
    text=text[:text.index("    { std::string n; Res r;")]+"    unsigned count=0;\n"+text[text.index("    struct Lin {"):]
    text=replace(text,"        Pass p;","")
    text=replace(text,"core2_patch(v) == kLayers && ","")
    text=replace(text,'o.walk = std::getenv("WALK8") ? 8u : 16u',"o.walk = 16u")
    return text


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("src",type=Path)
    arg.add_argument("patch",type=Path)
    arg.add_argument("out",type=Path)
    a=arg.parse_args()
    a.out.mkdir(mode=0o700)
    arm=checked(BASE/"arm.txt",ARM).decode().split("@")[0]
    cpp=a.out/"probe.cpp"
    cpp.write_text(source(a.src))
    binary=a.out/"probe"
    subprocess.run(["g++","-std=c++20","-O0","-g0","-I",a.patch,"-I",a.src,
                    "-I",a.src/"include",cpp,"-o",binary],check=True)
    subprocess.run([binary,arm],check=True)


if __name__=="__main__":
    main()
