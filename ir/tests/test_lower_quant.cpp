// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/model.hpp"
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace universal;
using namespace universal::lower;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static void reject(const std::function<void()>& f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("malformed tensor/graph accepted");
}
int main() {
    try {
        TensorSource src{{32},39,std::vector<uint8_t>(17)};
        static constexpr double magnitudes[] = {0,.5,1,1.5,2,3,4,6};
        // Every nibble at every low/high-half location, including signed zeros.
        for (unsigned code = 0; code < 16; ++code) for (unsigned j = 0; j < 32; ++j) {
            src.bytes.assign(17,0); src.bytes[0] = 127;
            src.bytes[1+j%16] = static_cast<uint8_t>(code << (j < 16 ? 0 : 4));
            auto decoded = decode_tensor(src);
            auto expected = std::copysign(magnitudes[code&7],code&8 ? -1. : 1.);
            CHECK(decoded.f32[j] == expected);
            CHECK(std::signbit(decoded.f32[j]) == std::signbit(expected));
            for (unsigned k = 0; k < 32; ++k) if (k != j) CHECK(decoded.f32[k] == 0);
        }
        // All finite exponent encodings, including subnormal scale 0.
        for (unsigned exponent = 0; exponent < 255; ++exponent) {
            src.bytes.assign(17,0x11); src.bytes[0] = static_cast<uint8_t>(exponent);
            auto decoded = decode_tensor(src);
            const double expected = std::exp2(double(exponent)-128); // E2M1 .5
            for (float f : decoded.f32) CHECK(f == static_cast<float>(expected));
        }
        src.bytes[0] = 255; reject([&]{ decode_tensor(src); });
        src.bytes[0] = 254; src.bytes[1] = 0x77; reject([&]{ decode_tensor(src); }); // finite scale, overflowing product
        src.bytes[0] = 127; src.bytes.pop_back(); reject([&]{ decode_tensor(src); });
        src.bytes.push_back(0); src.bytes.push_back(0); reject([&]{ decode_tensor(src); });
        src.bytes.resize(17); src.shape = {31}; reject([&]{ decode_tensor(src); });
        src.shape = {2,16}; reject([&]{ decode_tensor(src); }); // aligned count, unaligned rows
        src.shape = {32}; src.type = 999; reject([&]{ decode_tensor(src); });
        // Existing lossless Q8_0 and Q4_K decoders are reused, not reimplemented.
        src = {{32},8,std::vector<uint8_t>(34)}; src.bytes[1] = 0x3c; // fp16 d=1
        for (unsigned i = 0; i < 32; ++i) src.bytes[i+2] = static_cast<uint8_t>(int(i)-16);
        auto q8 = decode_tensor(src); for (unsigned i = 0; i < 32; ++i) CHECK(q8.f32[i] == float(int(i)-16));
        src = {{256},12,std::vector<uint8_t>(144)}; src.bytes[1] = 0x3c;
        // d=1, dmin=0, all eight six-bit scales=1.
        for (unsigned i = 0; i < 4; ++i) src.bytes[4+i] = src.bytes[12+i] = 1;
        for (unsigned i = 0; i < 128; ++i) src.bytes[16+i] = 0x72;
        auto q4 = decode_tensor(src);
        for (unsigned i = 0; i < 256; ++i) CHECK(q4.f32[i] == (i%64 < 32 ? 2 : 7));
        src = {{1},0,{0,0,128,127}}; reject([&]{ decode_tensor(src); }); // Inf
        GraphBuilder b;
        auto gate = b.value("gate",DType::F32,{1,4},Storage::Input);
        auto up = b.value("up",DType::F32,{1,4},Storage::Input);
        auto out = b.value("act",DType::F32,{1,4});
        b.node(OpKind::ActMul,{gate,up},{out},ActivationAttrs{Activation::GptOss,1.702f,7});
        auto graph = b.finish({out}); CpuState state;
        CpuBindings bindings{{gate,CpuTensor::floats({1,4},{100,-100,2,-2})},{up,CpuTensor::floats({1,4},{100,-100,-2,2})}};
        auto act = interpret(graph,bindings,state).at(out);
        CHECK(std::abs(act.f32[0]-56) < .001); // gate clamps only at +7, up at +/-7
        CHECK(std::abs(act.f32[1]) < 1e-20);
        CHECK(act.f32[2] < 0 && act.f32[3] < 0); // (up+1), not ordinary SwiGLU
        auto invalid = graph; std::get<ActivationAttrs>(invalid.nodes[0].attrs).limit = -1;
        reject([&]{ validate_graph(invalid); });
        GraphBuilder v; auto a = v.value("x",DType::U32,{2},Storage::Input);
        auto reshaped = v.value("view",DType::U32,{1,2}); v.node(OpKind::View,{a},{reshaped});
        auto view = v.finish({reshaped});
        CHECK(interpret(view,{{a,CpuTensor::integers({2},{1,3})}},state).at(reshaped).u32 == std::vector<uint32_t>({1,3}));
        invalid = view; invalid.values[reshaped].shape = {3}; reject([&]{ validate_graph(invalid); });
        GraphBuilder att_builder;
        auto query = att_builder.value("q",DType::F32,{3,2,2},Storage::Input);
        auto key = att_builder.value("k",DType::F32,{3,1,2},Storage::Input);
        auto value = att_builder.value("v",DType::F32,{3,1,2},Storage::Input);
        auto sinks = att_builder.value("sinks",DType::F32,{2},Storage::Input);
        auto attention = att_builder.value("out",DType::F32,{3,2,2});
        att_builder.node(OpKind::AttentionGQA,{query,key,value,sinks},{attention},AttentionAttrs{1,true,0,2,true});
        auto ag = att_builder.finish({attention});
        CpuBindings ab{{query,CpuTensor::floats({3,2,2},std::vector<float>(12,0))},
                       {key,CpuTensor::floats({3,1,2},std::vector<float>(6,0))},
                       {value,CpuTensor::floats({3,1,2},{100,100,2,2,4,4})},
                       {sinks,CpuTensor::floats({2},{0,std::log(2.f)})}};
        auto av = interpret(ag,ab,state).at(attention);
        CHECK(std::abs(av.f32[8]-2) < 1e-6f); // last keys 2+4, denominator 2 keys + sink
        CHECK(std::abs(av.f32[10]-1.5f) < 1e-6f); // same GQA values, sink mass=2
        CHECK(std::abs(av.f32[0]-50) < 1e-6f); // first causal position: one key + sink
        invalid = ag; std::get<AttentionAttrs>(invalid.nodes[0].attrs).causal = false;
        reject([&]{ validate_graph(invalid); });
        invalid = ag; invalid.values[sinks].shape = {1}; reject([&]{ validate_graph(invalid); });
        GraphBuilder eb;
        auto ex = eb.value("x",DType::F32,{1,1,2},Storage::Input);
        auto bias = eb.value("bias",DType::F32,{2,2},Storage::Input);
        auto ids = eb.value("ids",DType::U32,{1,1},Storage::Input);
        auto ey = eb.value("y",DType::F32,{1,1,2}); eb.node(OpKind::Bias,{ex,bias,ids},{ey});
        auto bg = eb.finish({ey});
        CpuBindings bb{{ex,CpuTensor::floats({1,1,2},{1,2})},{bias,CpuTensor::floats({2,2},{10,20,30,40})},
                       {ids,CpuTensor::integers({1,1},{1})}};
        CHECK(interpret(bg,bb,state).at(ey).f32 == std::vector<float>({31,42}));
        bb.at(ids).u32[0] = 2; reject([&]{ interpret(bg,bb,state); });
        invalid = bg; invalid.values[ids].shape = {1,2}; reject([&]{ validate_graph(invalid); });
        std::cout << "PASS MXFP4 16 nibbles x 32 positions, 255 scales, signed zero, malformed bounds; Q8_0/Q4_K; GPT-OSS clamp, window/sinks, View/Bias\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
