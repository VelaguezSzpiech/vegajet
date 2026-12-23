// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_domain.hpp"
#include <cassert>
#include <unistd.h>
using namespace vegajet;
using namespace ds41_iq1m;
namespace fs=std::filesystem;
int main() {
    char root[]="domain.XXXXXX";
    assert(mkdtemp(root));
    ram::Blocking io;
    ram::Cache cache(io,{});
    RamImage a;
    a.permanent.assign(15360,1);
    a.layout.resize(46080);
    RoutedRow rows[6]{};
    for (unsigned m=0;m<6;m++) for (unsigned j=0;j<6;j++) rows[m].ids[j]=m+j;
    int word=0;
    for (unsigned l=0;l<40;l++) for (unsigned e=0;e<11;e++) for (unsigned r=0;r<3;r++) {
        a.layout[(l*384+e)*3+r].total_bytes=4;
        assert(cache.add({l,e,r},&word,4,r)==ram::Result::ok);
    }
    auto submit=[](const IqPhase&){return true;};
    auto drain=[](){return true;};
    auto path=fs::path(root)/"heldout";
    Domain d,bad,again;
    assert(d.begin(path) && !again.begin(path) && !d.finish());
    for (unsigned m:{1,6}) for (unsigned l=0;l<40;l++) {
        assert(d.dispatch(cache,a,l,rows,m,submit,drain));
        if (l!=39) assert(!d.finish());
    }
    assert(!fs::exists(path) && d.finish() && !d.finish());
    Domain conflict;
    assert(!conflict.begin(path));
    std::ifstream trace(path/"routes.trace"),counts(path/"routes.counts");
    unsigned x,y,n;
    for (unsigned step=0;step<2;step++) for (unsigned l=0;l<40;l++) for (unsigned i=0;i<(step?6u:1u);i++) {
        assert(trace>>x>>y && x==step && y==l);
        for (auto id:rows[i].ids) assert(trace>>x && x==id);
    }
    assert(!(trace>>x));
    for (unsigned l=0;l<40;l++) for (unsigned e=0;e<384;e++) {
        assert(counts>>x>>y>>n && x==l && y==e);
        assert(n==(e<6?e+2:e<11?11-e:0));
    }
    assert(!(counts>>x));
    auto partial=fs::path(root)/"bad";
    assert(bad.begin(partial) && !bad.dispatch(cache,a,1,rows,1,submit,drain));
    assert(!bad.dispatch(cache,a,0,rows,1,submit,drain) && !bad.finish() && !fs::exists(partial));
    fs::remove_all(root);
}
