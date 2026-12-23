// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_cache.hpp"
#include <cassert>
using namespace vegajet::ram;
int main() {
    int a = 1, b = 2, dst = 0;
    Blocking io;
    Cache cache(io, {{1,&dst,sizeof dst}}), other(io, {});
    Tier& t = cache;
    Key x{1,2}, y{2,2};
    Lease u,v,w;
    constexpr auto ok = Result::ok;
    assert(t.add(x,&a,sizeof a)==ok && t.add(y,&b,sizeof b)==ok);
    assert(t.add(x,&b,sizeof b)==Result::invalid);
    assert(t.add({1,2,1},&b,sizeof b,0)==ok);
    assert(t.fetch({1,2,1},w,1)==Result::invalid);
    assert(t.fetch({1,2,1},w)==ok && t.wait(w)==ok && w.data==&b && t.release(w)==ok);
    assert(t.fetch(x,u)==ok && t.fetch(x,v,1)==ok);
    assert(t.release(u)==Result::invalid && other.wait(u)==Result::invalid);
    assert(t.wait(u)==ok && dst==a && t.release(u)==ok);
    assert(t.fetch(y,w)==Result::busy && t.wait(v)==ok && t.release(v)==ok);
    assert(t.fetch(y,w)==ok && t.wait(w)==ok && dst==b && w.rank==1);
    assert(t.wait(v)==Result::invalid && t.release(v)==Result::invalid);
    assert(t.release(w)==ok && t.stats().copies==2 && t.stats().hits==2);
}
