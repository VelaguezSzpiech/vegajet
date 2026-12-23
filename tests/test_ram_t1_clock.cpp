// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/ram_t1_clock.hpp"
#include <cassert>
#include <sstream>
#include <iostream>
using namespace vegajet;
using ds41_iq1m::T1Clock;
int main() {
    T1Clock c;
    std::ostringstream o;
    using Ns=std::chrono::nanoseconds;
    for (unsigned step=0;step<2;step++) {
        ram::Stats s;
        s.bytes=999;
        c.begin(s);
        auto t=c.start;
        assert(!c.save(o,step,t) && !c.read(0,t,t,s));
        for (auto& row:c.rows) {
            assert(c.dense(t,t+Ns(12),false,false));
            assert(c.dense(t+Ns(20),t+Ns(27),true,false));
            assert(c.dense(t+Ns(30),t+Ns(34),false,true));
            assert(!c.dense(t,t,false,true));
            s.bytes+=50; s.wait_ns+=5;
            assert(!c.read(1,t+Ns(40),t+Ns(41),s));
            for (int r=0;r<3;r++) assert(c.read(r,t+Ns(44+2*r),t+Ns(46+2*r),s));
            assert(row.prefix==30 && row.dense==12 && row.tp==7 && row.router==4);
            assert(row.submit==10 && row.drain==6 && row.total()==50 && row.bytes==50 && row.wait==5);
            t+=Ns(50);
        }
        assert(!c.dense(t,t,false,true) && c.dense(t,t,true,false));
        assert(c.save(o,step,t+Ns(11)));
    }
    assert(o.str().find("1 head 11 ")!=std::string::npos);
    std::cout<<o.str();
}
