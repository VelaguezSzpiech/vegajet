// SPDX-License-Identifier: AGPL-3.0-only
// c++ -std=c++17 -I. tests/test_ds41_fitq_coprune.cpp -o test_cp
#include "core/ds41_fitq_coprune.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>
using namespace fitq_verify;
namespace {
constexpr U E=128;
struct Rows {
    U id[72]{};
    float w[72]{};
};
Rows run(Rows x,U m,Policy policy,int layer=3) {
    if (!policy.active(layer,40)) return x;
    U seen[E]={};
    for (U t=1;t<m;++t) {
        U* id=x.id+t*slots;
        float* w=x.w+t*slots;
        for (int j=-6;j<0;++j) if (id[j]<E) seen[id[j]]=1;
        if (!standard_row(id,w,E)) continue;
        U mask=0;
        for (U j=0;j<slots;++j) if (admit(id,w,seen,j,E,policy.kmin)) mask|=1u<<j;
        for (U j=0;j<slots;++j) if (!(mask>>j&1)) id[j]=E;
        float tmp[slots];
        for (U j=0;j<slots;++j) tmp[j]=reweight(id,w,j,E);
        std::copy_n(tmp,slots,w);
    }
    return x;
}
// Independent stable-sort oracle. Also check the descriptors read by GU/Down.
bool check(const Rows& x,const Rows& y,U m,U k) {
    if (memcmp(x.id,y.id,24) || memcmp(x.w,y.w,24)) return false;
    std::set<U> seen;
    U groups=0;
    for (U t=0;t<m;++t) {
        U b=t*slots;
        std::vector<U> fresh;
        for (U j=b;j<b+slots;++j) if (!seen.count(x.id[j])) fresh.push_back(j);
        std::stable_sort(fresh.begin(),fresh.end(),[&](U i,U j){return x.w[i]>x.w[j];});
        fresh.resize(std::min<size_t>(fresh.size(),t?k:slots));
        for (U i:fresh) seen.insert(x.id[i]);
        double total=0,after=0,kept=0;
        for (U i=b;i<b+slots;++i) {
            bool live=seen.count(x.id[i]);
            if (y.id[i]!=(live?x.id[i]:E) || (!live && y.w[i]!=0)) return false;
            total+=x.w[i]; after+=y.w[i]; if (live) kept+=x.w[i];
            Group g{}; classify(y.id,i,m,E,&g);
            if (g.count) ++groups;
        }
        if (std::abs(total-after)>1e-5) return false;
        for (U i=b;i<b+slots;++i) if (y.id[i]<E && std::abs(y.w[i]-x.w[i]*total/kept)>1e-6) return false;
    }
    return groups==seen.size();
}
U count(const Rows& x,U m) {
    std::set<U> ids(x.id,x.id+6*m); ids.erase(E); return ids.size();
}
}
int main() {
    for (auto key:{"VJ_DS41_FITQ_COPRUNE","VJ_DS41_FITQ_ACCEPTMOE","VJ_DS41_FITQ_COPRUNE_KMIN","VJ_DS41_FITQ_COPRUNE_PROTECT"}) unsetenv(key);
    Policy off=read_policy(); assert(!off.kmin);
    setenv("VJ_DS41_FITQ_COPRUNE","1",1);
    auto on=read_policy(); assert(on.kmin==2 && on.protect==3);
    for (int l=-1;l<=40;++l) assert(on.active(l,40)==(l>=3 && l<=36));
    Rows x;
    for (U i=0;i<72;++i) { x.id[i]=i; x.w[i]=float(1+(i*3)%7)/16; }
    for (U m=2;m<=12;++m) {
        auto base=run(x,m,off); assert(!memcmp(&x,&base,sizeof x));
        for (int l:{0,1,2,37,38,39}) { auto z=run(x,m,on,l); assert(!memcmp(&x,&z,sizeof x)); }
        auto y=run(x,m,on); assert(check(x,y,m,2));
        if (m>=4) {
            double ratio=double(count(x,m))/count(y,m);
            assert(ratio>=2 && ratio<=3);
            printf("disjoint M=%u unique=%u -> %u (%.3fx)\n",m,count(x,m),count(y,m),ratio);
        }
        y.w[0]+=0.125f; assert(!check(x,y,m,2));
    }
    // A prior drop must compete again. Reusing an admitted low-weight ID
    // must not consume either fresh slot. Equal weights prefer earlier slots.
    std::fill_n(x.w,72,0.25f);
    x.id[12]=6; x.id[13]=8; x.id[14]=0;
    auto y=run(x,3,on);
    assert(check(x,y,3,2) && y.id[8]==E && y.id[13]==8 && y.id[15]==15 && y.id[16]==E);
    x.id[7]=x.id[6]; x.w[13]=0.f;
    auto fallback=run(x,3,on); assert(!memcmp(&x,&fallback,sizeof x));
    std::mt19937 rng(41);
    std::array<U,26> pool; std::iota(pool.begin(),pool.end(),0);
    for (U n=0;n<2000;++n) {
        for (U b=0;b<72;b+=6) {
            std::shuffle(pool.begin(),pool.end(),rng);
            std::copy_n(pool.begin(),6,x.id+b);
            for (U i=b;i<b+6;++i) x.w[i]=float(1+rng()%5)/13;
        }
        U m=2+rng()%11,k=1+rng()%6;
        assert(check(x,run(x,m,{k,3}),m,k));
    }
    setenv("VJ_DS41_FITQ_COPRUNE","0",1); assert(!read_policy().kmin);
    setenv("VJ_DS41_FITQ_ACCEPTMOE","1",1);
    setenv("VJ_DS41_FITQ_COPRUNE_KMIN","1",1);
    setenv("VJ_DS41_FITQ_COPRUNE_PROTECT","0",1);
    assert(read_policy().kmin==1 && read_policy().active(0,40));
    puts("PASS: root, OFF, boundaries, new-expert rank/ties, mass, union, corruption control");
}
