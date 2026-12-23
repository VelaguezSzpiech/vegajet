// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/ram_t1_trace.hpp"
#include <cassert>
using namespace vegajet;
using namespace ds41_iq1m;
int main() {
    CpuTp3Backend cpu(true);
    AdoptedImage image;
    std::vector<uint16_t> gate(5120*384+40);
    for (unsigned l=0;l<40;l++) image.dense["blk."+std::to_string(l)+".ffn_gate_inp.weight"].handle[0]=uintptr_t(gate.data()+l);
    T1Trace t(cpu);
    assert(t.open(image,"router-test.f32"));
    std::vector<float> x(5120),y(384);
    auto submit=[&](unsigned l) {
        std::fill(x.begin(),x.end(),float(l));
        return t.run_dense_gemv(0,30,uintptr_t(gate.data()+l),384,5120,1,x.data(),false,y.data());
    };
    for (unsigned l=0;l<40;l++) assert(submit(l));
    assert(t.step(1) && !submit(1) && !t.step(1) && !t.close());
    std::ifstream in("router-test.f32",std::ios::binary);
    for (unsigned l=0;l<40;l++) {
        assert(in.read(reinterpret_cast<char*>(x.data()),5120*4));
        for (auto v:x) assert(v==l);
    }
    assert(in.peek()==EOF);
    std::remove("router-test.f32");
}
