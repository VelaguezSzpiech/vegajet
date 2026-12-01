// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cold_executor.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace vegajet;
using namespace vegajet::offload::cold;
static std::mt19937 rng(208);
static std::vector<uint8_t> weights(GgmlType type,size_t n) {
    auto t=ggml_type_traits(static_cast<uint32_t>(type));
    std::vector<uint8_t> w(n/t.block_elems*t.block_bytes);
    for(auto& v:w) v=uint8_t(rng());
    for(size_t b=0;b<w.size();b+=t.block_bytes) {
        uint16_t h=quant::f32_to_fp16(float(int(rng()%31)-15)/512);
        std::memcpy(w.data()+b,&h,2);
        if(type==GgmlType::Q4_K) { h=quant::f32_to_fp16(0.0005f); std::memcpy(w.data()+b+2,&h,2); }
    }
    return w;
}
template<class F> void invalid(F fn) {
    bool caught=false; try { fn(); } catch(const std::invalid_argument&) {caught=true;} assert(caught);
}
static void biased_gptoss() {
    constexpr size_t D = 32, F = 64;
    auto g = weights(GgmlType::Q8_0, D * F), u = weights(GgmlType::Q8_0, D * F), d = weights(GgmlType::Q8_0, F * D);
    Matrix gm{GgmlType::Q8_0, g.data(), g.size(), F, D}, um{GgmlType::Q8_0, u.data(), u.size(), F, D},
        dm{GgmlType::Q8_0, d.data(), d.size(), D, F};
    std::vector<float> x(D), gb(F), ub(F), db(D);
    for (size_t i = 0; i < D; ++i) {
        x[i] = .01f * (int(i % 9) - 4);
        db[i] = .07f * (int(i % 5) - 2);
    }
    for (size_t i = 0; i < F; ++i) {
        gb[i] = (i % 2 ? -9.f : 9.f);
        ub[i] = (i % 3 ? -4.f : 4.f);
    }
    auto view = [](const std::vector<float>& b) {
        return cut::BiasView{b.data(), b.size() * sizeof(float), b.size(), transport::DType::F32};
    };
    std::vector<float> gw(F * D), uw(F * D), dw(D * F);
    assert(quant::unpack_quantized(GgmlType::Q8_0, g.data(), g.size(), gw.data(), gw.size(), gw.size()));
    assert(quant::unpack_quantized(GgmlType::Q8_0, u.data(), u.size(), uw.data(), uw.size(), uw.size()));
    assert(quant::unpack_quantized(GgmlType::Q8_0, d.data(), d.size(), dw.data(), dw.size(), dw.size()));
    for (unsigned mask = 0; mask < 8; ++mask) {
        FfnOptions options{mask & 1 ? view(gb) : cut::BiasView{},
                           mask & 2 ? view(ub) : cut::BiasView{},
                           mask & 4 ? view(db) : cut::BiasView{},
                           {cut::ActivationKind::GptOss, .8f, 1.25f}};
        // Independent double reference, decoded weights; no cold activation helper.
        std::vector<double> act(F);
        for (size_t r = 0; r < F; ++r) {
            double gate = 0, up = 0;
            for (size_t c = 0; c < D; ++c) {
                gate += gw[r * D + c] * double(x[c]);
                up += uw[r * D + c] * double(x[c]);
            }
            if (mask & 1) gate += gb[r];
            if (mask & 2) up += ub[r];
            gate = std::min(gate, 1.25);
            up = std::clamp(up, -1.25, 1.25);
            act[r] = gate / (1 + std::exp(-.8 * gate)) * (up + 1);
        }
        for (auto isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512}) {
            if (!available(isa)) continue;
            auto got = ffn(gm, um, dm, x, isa, options);
            for (size_t r = 0; r < D; ++r) {
                double expected = 0;
                for (size_t c = 0; c < F; ++c)
                    expected += dw[r * F + c] * act[c];
                if (mask & 4) expected += db[r];
                assert(std::abs(got[r] - expected) < 1e-4 * (1 + std::abs(expected)));
            }
        }
    }
    auto rejects = [&](FfnOptions options) {
        try {
            (void)ffn(gm, um, dm, x, Isa::Scalar, options);
        } catch (const std::invalid_argument&) {
            return;
        }
        assert(false && "expected invalid cold FFN options");
    };
    FfnOptions bad;
    bad.gate_bias = view(gb);
    --bad.gate_bias.bytes;
    rejects(bad);
    bad = {};
    bad.up_bias = view(ub);
    --bad.up_bias.elements;
    rejects(bad);
    bad = {};
    bad.down_bias = view(db);
    bad.down_bias.data = nullptr;
    rejects(bad);
    bad = {};
    bad.gate_bias.dtype = transport::DType::F16;
    rejects(bad);
    bad = {};
    bad.activation.kind = static_cast<cut::ActivationKind>(255);
    rejects(bad);
    for (float value : {0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        bad = {};
        bad.activation = {cut::ActivationKind::GptOss, value, 1};
        rejects(bad);
        bad.activation = {cut::ActivationKind::GptOss, 1, value};
        rejects(bad);
    }
    // Omitted options preserve the original unbiased SwiGLU operation sequence.
    std::vector<float> gv(F), uv(F), legacy(D);
    gemv(gm, x.data(), gv.data(), Isa::Scalar);
    gemv(um, x.data(), uv.data(), Isa::Scalar);
    for (size_t i = 0; i < F; ++i) {
        float v = gv[i], s = v >= 0 ? 1 / (1 + std::exp(-v)) : std::exp(v) / (1 + std::exp(v));
        gv[i] = v * s * uv[i];
    }
    gemv(dm, gv.data(), legacy.data(), Isa::Scalar);
    auto default_result = ffn(gm, um, dm, x, Isa::Scalar);
    assert(std::memcmp(default_result.data(), legacy.data(), D * sizeof(float)) == 0);
    std::puts(
        "PASS GPT-OSS cold FFN: 8 bias masks/custom clamp/ISA parity; invalid options refused; default bit-exact");
}
int main() {
    biased_gptoss();
    rng.seed(208); // Keep the pre-existing unbiased fixture stream unchanged.
    for(auto type:{GgmlType::Q4_K,GgmlType::Q8_0,GgmlType::Q4_0}) {
        for(size_t n:{size_t(256),size_t(512),size_t(4096),size_t(1<<20)}) for(int rep=0;rep<(n>4096?1:30);++rep) {
            auto w=weights(type,n); std::vector<float> x(n),decoded(n);
            for(auto& v:x) v=float(int(rng()%2001)-1000)/1000;
            assert(quant::unpack_quantized(type,w.data(),w.size(),decoded.data(),n,n));
            double reference=0,absolute=0;
            for(size_t i=0;i<n;++i) { reference+=double(decoded[i])*x[i]; absolute+=std::abs(double(decoded[i])*x[i]); }
            for(auto isa:{Isa::Scalar,Isa::Avx2,Isa::Avx512,Isa::Auto}) if(available(isa)) {
                float result=dot(type,w.data(),w.size(),x.data(),n,isa);
                assert(std::abs(result-reference)<=2e-5*absolute+1e-8);
            }
        }
        // Independent FFN oracle uses unpacked rows, not dot/gemv under test.
        const size_t d=256,f=256;
        auto g=weights(type,d*f),u=weights(type,d*f),down=weights(type,d*f);
        Matrix gm{type,g.data(),g.size(),f,d},um{type,u.data(),u.size(),f,d},dm{type,down.data(),down.size(),d,f};
        std::vector<float> x(d,0.001f),ref(d),hidden(f),row(d);
        std::vector<double> hidden_error(f),output_error(d);
        for(size_t i=0;i<f;++i) {
            double a=0,b=0,aa=0,bb=0;
            quant::unpack_quantized(type,g.data()+i*g.size()/f,g.size()/f,row.data(),d,d);
            for(size_t j=0;j<d;++j) { a+=double(row[j])*x[j]; aa+=std::abs(double(row[j])*x[j]); }
            quant::unpack_quantized(type,u.data()+i*u.size()/f,u.size()/f,row.data(),d,d);
            for(size_t j=0;j<d;++j) { b+=double(row[j])*x[j]; bb+=std::abs(double(row[j])*x[j]); }
            double silu=a/(1+std::exp(-a));
            hidden[i]=float(silu*b);
            // Propagate the documented per-dot sum-absolute bound through
            // SwiGLU (silu is 1.1-Lipschitz), then the down projection.
            hidden_error[i]=1.1*2e-5*aa*(std::abs(b)+2e-5*bb)+std::abs(silu)*2e-5*bb+1e-8;
        }
        for(size_t i=0;i<d;++i) {
            quant::unpack_quantized(type,down.data()+i*down.size()/d,down.size()/d,row.data(),f,f);
            double a=0;
            for(size_t j=0;j<f;++j) {
                a+=double(row[j])*hidden[j];
                output_error[i]+=std::abs(row[j])*(hidden_error[j]+2e-5*std::abs(hidden[j]));
            }
            ref[i]=float(a);
        }
        for(auto isa:{Isa::Scalar,Isa::Avx2,Isa::Avx512,Isa::Auto}) if(available(isa)) {
            auto got=ffn(gm,um,dm,x,isa);
            for(size_t i=0;i<d;++i) {
                if (!(std::abs(got[i]-ref[i])<output_error[i]+1e-7))
                    std::cerr<<"FFN mismatch type="<<int(type)<<" isa="<<int(isa)<<" row="<<i<<" got="<<got[i]<<" ref="<<ref[i]<<"\n";
                assert(std::abs(got[i]-ref[i])<output_error[i]+1e-7);
            }
        }
        invalid([&]{dot(type,g.data(),1,x.data(),d);});
        invalid([&]{dot(type,g.data(),g.size(),x.data(),d-1);});
        invalid([&]{auto bad=dm;bad.rows--;ffn(gm,um,bad,x);});
        invalid([&]{auto bad=gm;bad.bytes--;gemv(bad,x.data(),ref.data());});
    }
    if(!available(Isa::Avx512)) std::cout<<"SKIP AVX512: CPU lacks avx512f (target compiled)\n";
    PinnedRing ring(2,4); assert(ring.pinned());
    float data[]={1,2,3,4};
    assert(!ring.return_one([](auto,auto,auto){return true;}));
    for(uint64_t batch=0;batch<100;++batch) {
        assert(ring.push(batch*2,data,4)); assert(ring.push(batch*2+1,data,3));
        assert(!ring.push(999,data,1));
        assert(!ring.return_one([](auto,auto,auto){return false;})); assert(ring.size()==2);
        try {ring.return_one([](auto,auto,auto)->bool{throw std::runtime_error("copy failed");});} catch(const std::runtime_error&) {}
        assert(ring.size()==2);
        for(uint64_t j=0;j<2;++j) assert(ring.return_one([&](uint64_t id,const float* p,size_t n) {
            assert(id==batch*2+j && n==4-j && p[0]==1 && p[n-1]==float(n));return true;
        }));
        assert(!ring.size());
    }
    invalid([&]{ring.push(0,data,5);});
    invalid([]{PinnedRing bad(0,1);});
    std::cout<<"PASS cold scalar/SIMD dots, FFN, pinned FIFO ordering/backpressure\n";
}
