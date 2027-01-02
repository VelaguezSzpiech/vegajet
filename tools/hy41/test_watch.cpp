// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/thermal_guard.hpp"
#include "heat_frame.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
using namespace vegajet::spine;
int main(int argc, char** argv) {
    assert(argc == 2);
    ThermalGuard guard;
    const std::string a(16,'a'), b(16,'b'), c(16,'c');
    const std::string devices = "100 "+b+"=41 "+a+"=39 "+c+"=";
    auto test = [&](int v, ThermalAction expected) {
        std::vector<CardThermalSample> cards(3, {"slot", 65, 53});
        assert(ThermalGuard::bind_watcher(cards,{a,c,b},c,std::to_string(v)+" 100",devices+std::to_string(v),100));
        assert(cards[1].vrmem1_c==v && cards[0].vrmem1_c==39 && cards[2].vrmem1_c==41);
        assert(guard.evaluate(cards).action==expected);
    };
    test(121,ThermalAction::kContinue);
    for(int v:{122,125,121,117}) test(v,ThermalAction::kSoftPause);
    test(116,ThermalAction::kContinue);
    for(int v:{126,128,130,132,133}) test(v,ThermalAction::kHardStop);
    // Observed after the host restart: a fresh scalar and a healthy-looking
    // pair of devices, but no Card 48. Reject even if sysfs shrank as well.
    for (bool reduced : {false,true}) {
        std::vector<std::string> ids{a,b,c};
        if (reduced) ids.pop_back();
        std::vector<CardThermalSample> missing(ids.size(), {"slot", 36, 33});
        assert(!ThermalGuard::bind_watcher(missing,ids,c,"33 100","100 "+b+"=33 "+a+"=33",100));
        assert(ThermalGuard{}.evaluate(missing).action==ThermalAction::kHardStop);
    }
    auto bad = [&](std::string scalar, std::string dev) {
        std::vector<CardThermalSample> cards(3, {"slot",65,53});
        assert(!ThermalGuard::bind_watcher(cards,{a,b,c},c,scalar,dev,100));
        assert(guard.evaluate(cards).action==ThermalAction::kHardStop);
    };
    for(auto raw:{"","112 97","112 102","112 100 junk","112.0 100","111 100","0 100","256 100"})
        bad(raw, devices+"112");
    for(auto dev:{std::string{},devices+"112 "+c+"=112",devices+"112junk","100 "+a+"=112",devices+"126","97 "+devices.substr(4)+"112"})
        bad("112 100",dev);
    std::vector<CardThermalSample> wrong(3, {"slot",65,53});
    assert(ThermalGuard::bind_watcher(wrong,{a,b,c},a,"39 100",devices+"128",100));
    assert(ThermalGuard{}.evaluate(wrong).action==ThermalAction::kHardStop);
    int m,j,v,p;
    auto frame = [&](std::string line, long long now) {
        std::ofstream(argv[1]) << line;
        assert(::chmod(argv[1],0600)==0);
        return hy41_heat::read(argv[1], now, m,j,v,p);
    };
    assert(frame("53 65 112 0 10",10));
    assert(frame("53 65 112 0 10\n",10));
    assert(::chmod(argv[1],0664)==0);
    assert(!hy41_heat::read(argv[1],10,m,j,v,p));
    assert(!frame("053 65 112 0 10",10));
    assert(!frame("53 65 112 0 10\n\n",10));
    assert(!frame("53 65 112 0 +10",10));
    assert(frame("74 94 125 0 10",10));
    assert(!frame("53 95 112 0 10",10));
    assert(!frame("53 65 112 0 10",750000011));
    for(auto s:{"","53 65","53 65 112 0 11","53 65 133 0 10","75 65 112 0 10","53 96 112 0 10","53 65 112 0 10 x"})
        assert(!frame(s,10));
    std::cout << "watcher binding, raw hysteresis, hard stops and frame faults PASS\n";
}
