// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU oracle: c++ -std=c++17 -O2 test_ds41_fitq_routed_pairs_cpu.cpp
#include "../ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace fitq_hdr;
struct Quad { U x,y,z,w; };
int original(const U* w,const Quad* x,U k,U row) {
    U start=48*row, first=window_start<12>(start>>5);
    int acc=0;
    for (U t=0;t<k/16;++t,w+=24) {
        Quad q;
        std::memcpy(&q,w+first,sizeof q);
        Row r=window_decode<12>(q,w[23],start);
        acc+=block(r,x[t].x,x[t].y,x[t].z,x[t].w);
    }
    return acc;
}
void simulate(const U* w,const Quad* x,U k,int (&out)[16],bool corrupt) {
    for (U wave=0;wave<4;++wave) {
        int acc[2][64]={};
        for (U first=8*wave;first<((k==768)?64u:320u);first+=32) {
            U lds[192]={};
            if (first<k/16) for (U l=0;l<48;++l)
                std::memcpy(lds+4*l,w+24*first+4*l,16);
            if (corrupt && first==0) lds[23]^=0xffffffffu;
            for (U l=0;l<64;++l) {
                U pair=l>>3, base=(l&7)*24, j=base+3*pair;
                Quad q=first<k/16 ? x[first+(l&7)] : Quad{};
                U p=lds[pair ? j-1 : base+23], a=lds[j], b=lds[j+1], c=lds[j+2];
                acc[0][l]+=block(even_row(p,a,b),q.x,q.y,q.z,q.w);
                acc[1][l]+=block(odd_row(a,b,c),q.x,q.y,q.z,q.w);
            }
        }
        for (U r=0;r<2;++r) {
            for (U mask : {1u,2u,7u}) {
                int tmp[64];
                for (U i=0;i<64;++i) tmp[i]=acc[r][i]+acc[r][i^mask];
                std::memcpy(acc[r],tmp,sizeof tmp);
            }
            for (U p=0;p<8;++p) out[2*p+r]+=acc[r][8*p];
        }
    }
}
bool check(U rows,U k,bool signs) {
    std::mt19937 rng(rows+k+signs);
    U stride=rows/16*k*6;
    std::vector<U> codes(4*stride/4), bits((rows+31)/32);
    std::vector<Quad> act(k/16);
    for (auto& v:codes) v=rng();
    for (auto& v:bits) v=rng();
    int ids[]={3,-1,1,4,0,2};
    unsigned mismatches=0, caught=0;
    for (U slot=0;slot<6;++slot) {
        if (k==768 || !slot) for (auto& q:act) q={U(rng()),U(rng()),U(rng()),U(rng())};
        int sum=0;
        for (U i=0;i<k;++i) sum+=reinterpret_cast<const int8_t*>(act.data())[i];
        Header h={0.00391f,sum};
        U id=U(ids[slot])<4 ? U(ids[slot]) : 0;
        for (U band=0;band<rows/16;++band) {
            auto w=codes.data()+(id*stride+band*k*6)/4;
            int got[16]={}, bad[16]={};
            simulate(w,act.data(),k,got,false);
            if (!band) simulate(w,act.data(),k,bad,true);
            for (U r=0;r<16;++r) {
                int ref=original(w,act.data(),k,r);
                float scale=float(1+rng()%1024)/512;
                auto finish=[&](int a) {
                    return sign(epilogue(a,h,0.008f,scale),signs?uint64_t(bits.data()):0,band*16+r);
                };
                float a=finish(ref), b=finish(got[r]);
                mismatches+=ref!=got[r] || std::memcmp(&a,&b,4)!=0;
                if (!band && finish(bad[r])!=a) ++caught;
            }
        }
    }
    std::printf("rows=%u k=%u signs=%d outputs=%u mismatches=%u corruption_detected=%u\n",
                rows,k,signs,6*rows,mismatches,caught);
    return !mismatches && caught;
}
}
int main() {
    for (bool signs : {false,true})
        if (!check(768,5120,signs) || !check(5120,768,signs)) return 1;
    return 0;
}
