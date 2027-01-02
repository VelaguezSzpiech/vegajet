// SPDX-License-Identifier: AGPL-3.0-only
// Emit actual merged KA bytes for an independent little-endian decoder.
#include "core/hy41_rows_patch.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet::hy41;
using A = attn::IndexScanKA;
using B = attn::ScreenRowsKA;
static_assert(sizeof(A)==152 && alignof(A)==8 && offsetof(A,tmp)==96 && offsetof(A,n)==112 && offsetof(A,tag)==144);
static_assert(sizeof(B)==112 && alignof(B)==8 && offsetof(B,row)==8 && sizeof(B::Row)==24 && offsetof(B,rows)==104);
int main() {
    for (unsigned p : {655359u,655360u,655361u,980143u,980144u,1048572u})
    for (unsigned c=0;c<3;c++) for (unsigned m=1;m<=4;m++) {
        std::vector<Launch> input[4]; far::ScanRows rows;
        for (unsigned j=0;j<m;j++) {
            Launch x{}; x.kernel="vj_hy41_stripe_scan"; x.what="index scan";
            x.gx=60; x.gy=1; x.block=256; x.bytes=sizeof(A);
            A a{}; a.card=c; a.screen=0x100000000ull; a.tmp=0x200000000ull+j*0x1000000;
            a.sync=0x300000000ull+j*65536; a.list=a.sync+32768; a.keys=0x400000000ull; a.norm_max=16.f;
            const uint64_t inbox[]={0x500000000ull,0x600000000ull,0x700000000ull};
            far::move(a,p+j,j,65535,0,inbox); memcpy(x.ka,&a,sizeof a);
            input[j].push_back(x); rows.push_back(&input[j]);
        }
        std::vector<RowLaunch> out; std::string why;
        assert(rows_merge(rows,{1},{},out,&why));
        for (auto& packet:out) {
            auto& x=packet.x;
            auto valid=[](const Launch& y){return far::spans(y,[](auto,auto){return true;},[](auto,auto,auto){return true;});};
            assert(valid(x));
            auto bad=x; bad.gx++; assert(!valid(bad));
            bad=x; bad.bytes--; assert(!valid(bad));
            bad=x; bad.block=128; assert(!valid(bad));
            if (x.bytes==sizeof(B)) {
                B b; memcpy(&b,x.ka,sizeof b); bad=x;
                for (auto n:{0u,5u}) { b.rows=n; memcpy(bad.ka,&b,sizeof b); assert(!valid(bad)); }
            }
            printf("%u %u %u %s %u %u %u %u ",p,c,m,x.kernel,x.gx,x.gy,x.block,unsigned(packet.barrier));
            for (unsigned i=0;i<x.bytes;i++) printf("%02x",unsigned((unsigned char)x.ka[i]));
            puts("");
        }
    }
}
