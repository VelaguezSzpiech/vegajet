// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/cpu.hpp"
#include "ir/layers.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace universal;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void near(float actual, double expected) { CHECK(std::abs(actual-expected) < 3e-6 * (1+std::abs(expected))); }
static void fails(const std::function<void()>& f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}
static void dense() {
    for (uint64_t m : {1u,3u}) {
        auto g = dense_ffn(m, 2, 3, 0.001f); CpuBindings b; CpuState state;
        std::vector<float> x(m*2); for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i)-2)*0.2f;
        const std::vector<float> scale{1.2f,0.7f}, gate{.1f,.2f,.3f,-.2f,.5f,-.4f}, up{-.3f,.6f,.2f,.3f,.1f,.4f}, down{.2f,.3f,-.1f,.5f,.2f,.6f};
        b[0] = CpuTensor::floats({m,2}, x); b[1] = CpuTensor::floats({2}, scale);
        b[2] = CpuTensor::floats({3,2}, gate); b[3] = CpuTensor::floats({3,2}, up); b[4] = CpuTensor::floats({2,3}, down);
        auto result = interpret(g,b,state);
        // Independent double reference, explicit scalar tiny FFN (no interpreter helpers).
        for (size_t t = 0; t < m; ++t) {
            double inv = 1/std::sqrt((double(x[t*2])*x[t*2]+double(x[t*2+1])*x[t*2+1])/2+.001);
            double n[2] = {x[t*2]*inv*scale[0],x[t*2+1]*inv*scale[1]}, a[3];
            for (size_t j = 0; j < 3; ++j) {
                double gg = n[0]*gate[j*2]+n[1]*gate[j*2+1], uu = n[0]*up[j*2]+n[1]*up[j*2+1];
                a[j] = gg/(1+std::exp(-gg))*uu;
                near(result.at(6).f32[t*3+j],gg); near(result.at(8).f32[t*3+j],a[j]);
            }
            for (size_t j = 0; j < 2; ++j) near(result.at(g.outputs[0]).f32[t*2+j],x[t*2+j]+a[0]*down[j*3]+a[1]*down[j*3+1]+a[2]*down[j*3+2]);
        }
        auto bad = b; bad[0].f32.pop_back(); fails([&]{ interpret(g,bad,state); });
        bad = b; bad[0].f32[0] = std::numeric_limits<float>::quiet_NaN(); fails([&]{ interpret(g,bad,state); });
        bad = b; bad[0].f32[0] = std::numeric_limits<float>::max(); fails([&]{ interpret(g,bad,state); });
        bad = b; bad[99] = b[0]; fails([&]{ interpret(g,bad,state); });
        bad = b; bad.erase(1); fails([&]{ interpret(g,bad,state); });
    }
}
static void moe() {
    GraphBuilder b; b.graph.family = Family::PureMoE;
    auto x = b.value("x",DType::F32,{2,2},Storage::Input);
    auto rw = b.weight("router_weight",{3,2}); auto gw = b.weight("gate_weight",{3,2,2});
    auto uw = b.weight("up_weight",{3,2,2}); auto dw = b.weight("down_weight",{3,2,2});
    auto logits = b.value("logits",DType::F32,{2,3});
    auto ids = b.value("route_ids",DType::U32,{2,2}), probs = b.value("route_probs",DType::F32,{2,2});
    auto gate = b.value("gate",DType::F32,{2,2,2}), up = b.value("up",DType::F32,{2,2,2});
    auto act = b.value("act",DType::F32,{2,2,2}), down = b.value("down",DType::F32,{2,2,2});
    auto combined = b.value("combined",DType::F32,{2,2}), out = b.value("out",DType::F32,{2,2});
    b.node(OpKind::Linear,{x,rw},{logits});
    b.node(OpKind::MoERouter,{logits},{ids,probs},RouterAttrs{2});
    b.node(OpKind::ExpertLinear,{x,ids,gw},{gate}); b.node(OpKind::ExpertLinear,{x,ids,uw},{up});
    b.node(OpKind::ActMul,{gate,up},{act}); b.node(OpKind::ExpertLinear,{act,ids,dw},{down});
    b.node(OpKind::ExpertCombine,{down,probs},{combined}); b.node(OpKind::ResidualAdd,{x,combined},{out});
    auto g = b.finish({out}); CpuBindings data; CpuState state;
    data[x] = CpuTensor::floats({2,2},{1,-.5f,-.5f,1});
    data[rw] = CpuTensor::floats({3,2},{1,0,1,0,0,1}); // tie: lower expert ID wins
    for (auto id : {gw,uw,dw}) {
        std::vector<float> w(12); for (size_t i = 0; i < w.size(); ++i) w[i] = .05f*(int(i)-3+int(id));
        data[id] = CpuTensor::floats({3,2,2},w);
    }
    auto result = interpret(g,data,state);
    CHECK(result.at(ids).u32 == std::vector<uint32_t>({0,1,2,0}));
    for (size_t t = 0; t < 2; ++t) {
        const unsigned expected_ids[2][2] = {{0,1},{2,0}};
        double p[2] = {.5,.5}; if (t == 1) { p[0] = 1/(1+std::exp(-1.5)); p[1] = 1-p[0]; }
        double ref[2] = {data[x].f32[t*2],data[x].f32[t*2+1]};
        for (size_t slot = 0; slot < 2; ++slot) {
            unsigned e = expected_ids[t][slot]; double a[2]; near(result.at(probs).f32[t*2+slot],p[slot]);
            for (size_t f = 0; f < 2; ++f) {
                double gg = 0, uu = 0;
                for (size_t c = 0; c < 2; ++c) { gg += double(data[x].f32[t*2+c])*data[gw].f32[e*4+f*2+c]; uu += double(data[x].f32[t*2+c])*data[uw].f32[e*4+f*2+c]; }
                a[f] = gg/(1+std::exp(-gg))*uu;
            }
            for (size_t c = 0; c < 2; ++c) ref[c] += p[slot]*(a[0]*data[dw].f32[e*4+c*2]+a[1]*data[dw].f32[e*4+c*2+1]);
        }
        for (size_t c = 0; c < 2; ++c) near(result.at(out).f32[t*2+c],ref[c]);
    }
    g.nodes[1].attrs = RouterAttrs{2,false}; result = interpret(g,data,state);
    near(result.at(probs).f32[0],std::exp(1)/(2*std::exp(1)+std::exp(-.5)));
    auto bad = g; bad.values[gw].shape = {3,2,3}; fails([&]{ validate_graph(bad); });
    // Runtime expert IDs come from external typed inputs too; range-check them.
    GraphBuilder r; auto a = r.value("x",DType::F32,{1,2},Storage::Input);
    auto i = r.value("ids",DType::U32,{1,1},Storage::Input); auto w = r.weight("w",{2,1,2});
    auto o = r.value("out",DType::F32,{1,1,1}); r.node(OpKind::ExpertLinear,{a,i,w},{o});
    auto rg = r.finish({o}); CpuBindings rb{{a,CpuTensor::floats({1,2},{1,2})},{i,CpuTensor::integers({1,1},{2})},{w,CpuTensor::floats({2,1,2},{1,2,3,4})}};
    fails([&]{ interpret(rg,rb,state); });
}
static void attention() {
    GraphBuilder b;
    auto q = b.value("q",DType::F32,{2,2,4},Storage::Input), k = b.value("k",DType::F32,{2,1,4},Storage::Input);
    auto v = b.value("v",DType::F32,{2,1,4},Storage::Input), pos = b.value("pos",DType::U32,{2},Storage::Input);
    auto qr = b.value("qr",DType::F32,{2,2,4}), kr = b.value("kr",DType::F32,{2,1,4}), out = b.value("out",DType::F32,{2,2,4});
    b.node(OpKind::RoPE,{q,pos},{qr},RopeAttrs{2}); b.node(OpKind::RoPE,{k,pos},{kr},RopeAttrs{2});
    b.node(OpKind::AttentionGQA,{qr,kr,v},{out},AttentionAttrs{.5f});
    auto g = b.finish({out}); CpuState state;
    CpuBindings data{{q,CpuTensor::floats({2,2,4},{1,0,2,3,0,1,4,5,1,0,6,7,0,1,8,9})},
        {k,CpuTensor::floats({2,1,4},{1,0,.2f,.3f,1,0,.4f,.5f})},
        {v,CpuTensor::floats({2,1,4},{1,2,3,4,5,6,7,8})},{pos,CpuTensor::integers({2},{0,1})}};
    for (bool causal : {true,false}) {
        g.nodes[2].attrs = AttentionAttrs{.5f,causal}; auto result = interpret(g,data,state);
        near(result.at(qr).f32[8],std::cos(1.)); near(result.at(qr).f32[9],std::sin(1.));
        CHECK(result.at(qr).f32[10] == 6); // partial rotary leaves tail unchanged
        for (size_t t = 0; t < 2; ++t) for (size_t h = 0; h < 2; ++h) {
            double scores[2] = {}, sum = 0;
            for (size_t s = 0; s < (causal ? t+1 : 2); ++s) {
                double angle = double(t)-double(s);
                double dot = h == 0 ? std::cos(angle) : -std::sin(angle);
                dot += double(data[q].f32[(t*2+h)*4+2])*data[k].f32[s*4+2]+double(data[q].f32[(t*2+h)*4+3])*data[k].f32[s*4+3];
                scores[s] = std::exp(dot*.5); sum += scores[s];
            }
            for (size_t c = 0; c < 4; ++c) near(result.at(out).f32[(t*2+h)*4+c],(scores[0]*data[v].f32[c]+scores[1]*data[v].f32[4+c])/sum);
        }
    }
    auto bad = g; bad.nodes[0].attrs = RopeAttrs{3}; fails([&]{ validate_graph(bad); });
    bad = g; bad.nodes[2].attrs = AttentionAttrs{.5f,true,2}; fails([&]{ validate_graph(bad); });
    g.nodes[0].attrs = RopeAttrs{4,10000,true}; auto result = interpret(g,data,state);
    near(result.at(qr).f32[8],std::cos(1.)-6*std::sin(1.));
}
static void state_and_unary() {
    GraphBuilder b; auto s = b.state("cache",{1,2}); auto initial = b.graph.states[s].initial_effect;
    auto x = b.value("x",DType::F32,{1,2},Storage::Input), effect = b.value("effect",DType::Effect,{1});
    auto read = b.value("read",DType::F32,{1,2}), act = b.value("silu",DType::F32,{1,2}), out = b.value("probs",DType::F32,{1,2});
    b.node(OpKind::StateWrite,{x,initial},{effect},StateAttrs{s}); b.node(OpKind::StateRead,{effect},{read},StateAttrs{s});
    b.node(OpKind::SiLU,{read},{act}); b.node(OpKind::Softmax,{act},{out}); auto g = b.finish({out});
    CpuBindings data{{initial,{DType::Effect,{1},{},{0}}},{x,CpuTensor::floats({1,2},{-1,2})}};
    CpuState state{{s,CpuTensor::floats({1,2},{0,0})}};
    auto result = interpret(g,data,state); CHECK(state.at(s).f32 == data[x].f32);
    double a = -1/(1+std::exp(1.)), c = 2/(1+std::exp(-2.));
    near(result.at(out).f32[0],1/(1+std::exp(c-a)));
    data[x].f32 = {2,-1}; result = interpret(g,data,state); CHECK(state.at(s).f32 == data[x].f32);
    // Overflow after a state write must not commit the write to caller state.
    g.nodes[2].kind = OpKind::ResidualAdd; g.nodes[2].inputs = {read,read};
    auto saved = state.at(s).f32; data[x].f32 = {std::numeric_limits<float>::max(),1};
    fails([&]{ interpret(g,data,state); }); CHECK(state.at(s).f32 == saved);
}
int main() {
    try { dense(); moe(); attention(); state_and_unary();
        std::cout << "PASS CPU dense GEMV/GEMM, MoE, RoPE/GQA, state and malformed bindings\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
