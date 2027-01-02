// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only receipt-table lifetime controls.
#include "tools/hy41/slots/serve/stream_tags.hpp"
#include <cassert>
#include <cstdio>

using vegajet::hy41::slots::StreamTags;
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::logic_error("accepted invalid private tag state");
}
static std::string challenge(unsigned i) {
    char text[33];
    if (std::snprintf(text,sizeof text,"%032x",i)!=32) throw std::runtime_error("tag formatter");
    return text;
}
int main() {
    StreamTags tags;
    static_assert(StreamTags::max_tags==48);
    assert(tags.idle());
    reject([&]{ tags.admit(1,std::string(32,'z')); });
    reject([&]{ tags.admit(1,std::string(32,'A')); });
    reject([&]{ tags.admit(1,std::string(31,'0')); });
    reject([&]{ tags.admit(1,std::string(33,'0')); });
    reject([&]{ tags.retire(1); });
    for (unsigned i=1;i<=StreamTags::max_tags;++i) {
        const auto token=challenge(i);
        tags.admit(i,token);
        assert(tags.suffix(i,false)==" "+token);
        reject([&]{ (void)tags.suffix(i,true); });
        reject([&]{ tags.admit(i,challenge(500)); });
        reject([&]{ tags.admit(1000+i,token); });
    }
    reject([&]{ tags.admit(49,challenge(49)); });
    reject([&]{ tags.cancel(1,challenge(1)); });
    reject([&]{ tags.cancel(1,challenge(2)); });
    reject([&]{ tags.cancel(49,challenge(49)); });
    for (unsigned i=1;i<=StreamTags::max_tags;++i) {
        const auto stop=challenge(i+100);
        tags.cancel(i,stop);
        tags.cancel(i,challenge(i+200));
        assert(tags.suffix(i,true)==" "+challenge(i)+" "+stop);
        tags.retire(i);
        reject([&]{ (void)tags.suffix(i,false); });
        reject([&]{ tags.retire(i); });
        reject([&]{ tags.cancel(i,stop); });
    }
    assert(tags.idle());
    for (unsigned i=0;i<10000;++i) {
        tags.admit(i,challenge(i));
        if (i%2) tags.cancel(i,challenge(i+1));
        tags.retire(i);
        assert(tags.idle());
    }
    std::puts("PASS CPU-only full 48-tag table, 10000 releases and stale acknowledgements");
}
