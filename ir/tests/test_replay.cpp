// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/replay.hpp"
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>

using namespace universal;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void fails(const std::function<void()>& f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2); std::filesystem::path dir(argv[1]); std::filesystem::create_directories(dir);
        ValueDesc v{0,DType::F32,{2},Storage::Input,"sample"};
        auto a = CpuTensor::floats({2},{1,-0.f}), b = CpuTensor::floats({2},{1,0.f});
        CHECK(compare_tensor(v,a,b,{}).equal);
        CHECK(!compare_tensor(v,a,b,{true}).equal);
        b.f32[0] += .001f; auto c = compare_tensor(v,a,b,{}); CHECK(!c.equal && c.first_index == 0 && c.max_abs > 0);
        CHECK(compare_tensor(v,a,b,{false,.002,0}).equal);
        fails([&]{ compare_tensor(v,a,b,{false,-1,0}); });
        // norm_rtol: a cancelling element (expected ~0) passes against the row's magnitude, a real error does not.
        ValueDesc rv{0,DType::F32,{2,3},Storage::Input,"rows"};
        auto ra = CpuTensor::floats({2,3},{1.0f,2.5e-5f,-0.5f, 2.0f,1.0f,0.0f});
        auto re = CpuTensor::floats({2,3},{1.0f,0.0f,-0.5f, 2.0f,1.0f,0.0f});
        CHECK(!compare_tensor(rv,ra,re,{}).equal);
        CHECK(compare_tensor(rv,ra,re,{false,1e-5,1e-5,1e-3}).equal);
        ra.f32[1] = 2e-3f; CHECK(!compare_tensor(rv,ra,re,{false,1e-5,1e-5,1e-3}).equal);
        CHECK(!compare_tensor(rv,ra,re,{true,1e-5,1e-5,1e-3}).equal);
        fails([&]{ compare_tensor(rv,ra,re,{false,1e-5,1e-5,-1}); });
        save_tensor(v,a,dir/"sample.bin"); auto roundtrip = load_tensor(v,dir/"sample.bin");
        CHECK(compare_tensor(v,a,roundtrip,{true}).equal);
        std::ifstream bytes(dir/"sample.bin",std::ios::binary); unsigned char raw[8]; bytes.read(reinterpret_cast<char*>(raw),8);
        CHECK(raw[0] == 0 && raw[1] == 0 && raw[2] == 128 && raw[3] == 63 && raw[7] == 128); // LE 1 and -0
        std::ofstream(dir/"short.bin",std::ios::binary).put('x'); fails([&]{ load_tensor(v,dir/"short.bin"); });
        fails([&]{ load_tensor(v,dir/"absent.bin"); });
        { std::ofstream out(dir/"sample.bin",std::ios::binary|std::ios::app); out.put('x'); }
        fails([&]{ load_tensor(v,dir/"sample.bin"); });
        { std::ofstream out(dir/"nan.bin",std::ios::binary); const unsigned char nan[8] = {0,0,192,127,0,0,0,0}; out.write(reinterpret_cast<const char*>(nan),8); }
        fails([&]{ load_tensor(v,dir/"nan.bin"); });
        ValueDesc ids{1,DType::U32,{2},Storage::Input,"route_ids"};
        auto i = CpuTensor::integers({2},{UINT32_MAX,1}); save_tensor(ids,i,dir/"ids.bin");
        CHECK(load_tensor(ids,dir/"ids.bin").u32 == i.u32);
        auto j = i; j.u32[0]--; CHECK(!compare_tensor(ids,i,j,{false,1e10,1e10}).equal);
        GraphBuilder g; auto x = g.value("x",DType::F32,{1,2},Storage::Input);
        // Output value IDs intentionally differ from execution order.
        auto later = g.value("later",DType::F32,{1,2}), first = g.value("first",DType::F32,{1,2});
        g.node(OpKind::ResidualAdd,{x,x},{first},NoAttrs{},"first.add",7);
        g.node(OpKind::ResidualAdd,{first,x},{later}); auto graph = g.finish({later});
        CpuBindings inputs{{x,CpuTensor::floats({1,2},{1,2})}};
        CpuBindings golden{{first,CpuTensor::floats({1,2},{2,4})},{later,CpuTensor::floats({1,2},{3,6})}};
        CHECK(replay(graph,inputs,golden,{true}).equal);
        golden[first].f32[1] = 9; golden[later].f32[0] = 9;
        auto r = replay(graph,inputs,golden,{}); CHECK(!r.equal && r.compared == 1);
        CHECK(r.first_mismatch.find("tensor=first node=0 layer=7 role=first.add index=1") != std::string::npos);
        golden.erase(first); fails([&]{ replay(graph,inputs,golden,{}); });
        // A routed tuple is compared independently; integer IDs remain exact.
        GraphBuilder route; auto scores = route.value("scores",DType::F32,{1,2},Storage::Input);
        auto ri = route.value("ids",DType::U32,{1,1}), rp = route.value("probs",DType::F32,{1,1});
        route.node(OpKind::MoERouter,{scores},{ri,rp},RouterAttrs{1}); auto rg = route.finish({ri,rp});
        CpuBindings rb{{scores,CpuTensor::floats({1,2},{0,1})}}, gold{{ri,CpuTensor::integers({1,1},{1})},{rp,CpuTensor::floats({1,1},{1})}};
        CHECK(replay(rg,rb,gold,{true}).equal); gold[ri].u32[0] = 0;
        CHECK(replay(rg,rb,gold,{false,100,100}).first_mismatch.find("tensor=ids") != std::string::npos);
        std::cout << "PASS raw dumps, exact/tolerance, route IDs and first-divergence replay\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
