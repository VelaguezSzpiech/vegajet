// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cold_executor.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
namespace vegajet::offload::cold {
namespace {
size_t row_bytes(GgmlType type, size_t cols) {
    if (type != GgmlType::Q4_K && type != GgmlType::Q8_0 && type != GgmlType::Q4_0)
        throw std::invalid_argument("unsupported cold tensor format");
    const auto t = ggml_type_traits(static_cast<uint32_t>(type));
    if (!cols || cols % t.block_elems || cols / t.block_elems > SIZE_MAX / t.block_bytes)
        throw std::invalid_argument("cold tensor columns");
    return cols / t.block_elems * t.block_bytes;
}
void validate(Matrix m) {
    size_t rb = row_bytes(m.type, m.cols);
    if (!m.data || !m.rows || m.rows > m.bytes / rb)
        throw std::invalid_argument("cold tensor bounds");
}
const float* validate_bias(cut::BiasView b, size_t width) {
    if (b.dtype != transport::DType::F32) throw std::invalid_argument("unsupported cold bias dtype");
    if (!b.data && !b.bytes && !b.elements) return nullptr;
    if (!b.data || b.elements != width || b.elements > b.bytes / sizeof(float) ||
        reinterpret_cast<uintptr_t>(b.data) % alignof(float))
        throw std::invalid_argument("cold bias bounds/alignment");
    return static_cast<const float*>(b.data);
}
float half(const uint8_t* p) { uint16_t h; std::memcpy(&h,p,2); return quant::fp16_to_f32(h); }
// Produce 32 integer values and their affine scale. For Q4_K, each group
// corresponds to one 6-bit scale/min and one low/high nibble plane.
void group(GgmlType type, const uint8_t* p, size_t g, int32_t* q, float& d, float& m) {
    m = 0;
    if (type == GgmlType::Q8_0) {
        p += g * 34; d = half(p);
        for (size_t i=0;i<32;++i) q[i]=static_cast<int8_t>(p[2+i]);
    } else if (type == GgmlType::Q4_0) {
        p += g * 18; d = half(p);
        for (size_t i=0;i<32;++i) q[i]=int((p[2+i%16] >> (i/16*4))&15)-8;
    } else {
        p += (g/8)*144; size_t j=g%8;
        const uint8_t* sc=p+4;
        unsigned scale=j<4 ? sc[j]&63 : (sc[j+4]&15)|((sc[j-4]>>6)<<4);
        unsigned min=j<4 ? sc[j+4]&63 : (sc[j+4]>>4)|((sc[j]>>6)<<4);
        d=half(p)*scale; m=half(p+2)*min;
        const uint8_t* codes=p+16+(j/2)*32;
        for(size_t i=0;i<32;++i) q[i]=(codes[i] >> ((j%2)*4))&15;
    }
}
float scalar(GgmlType type,const uint8_t* w,const float* x,size_t n) {
    const auto* fmt=quant::DecoderRegistry::instance().find(type);
    double sum=0; alignas(64) float decoded[256];
    for(size_t i=0;i<n;i+=fmt->block_elems) {
        fmt->decode(w,decoded,fmt->block_elems);
        for(size_t j=0;j<fmt->block_elems;++j) sum+=double(decoded[j])*x[i+j];
        w+=fmt->block_bytes;
    }
    return sum;
}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2")))
float avx2(GgmlType type,const uint8_t* w,const float* x,size_t n) {
    auto sum=_mm256_setzero_ps();
    double total=0; alignas(64) float lanes[8];
    alignas(64) int32_t q[32];
    for(size_t g=0;g<n/32;++g) {
        float d,m; group(type,w,g,q,d,m);
        for(size_t i=0;i<32;i+=8) {
            auto v=_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+i)));
            v=_mm256_sub_ps(_mm256_mul_ps(v,_mm256_set1_ps(d)),_mm256_set1_ps(m));
            sum=_mm256_add_ps(sum,_mm256_mul_ps(v,_mm256_loadu_ps(x+g*32+i)));
        }
        // Bound float reduction depth independently of tensor length.
        if ((g+1)%32==0 || g+1==n/32) {
            _mm256_store_ps(lanes,sum);
            for(float v:lanes) total+=v;
            sum=_mm256_setzero_ps();
        }
    }
    return static_cast<float>(total);
}
__attribute__((target("avx512f")))
float avx512(GgmlType type,const uint8_t* w,const float* x,size_t n) {
    auto sum=_mm512_setzero_ps();
    double total=0; alignas(64) float lanes[16];
    alignas(64) int32_t q[32];
    for(size_t g=0;g<n/32;++g) {
        float d,m; group(type,w,g,q,d,m);
        for(size_t i=0;i<32;i+=16) {
            auto v=_mm512_cvtepi32_ps(_mm512_loadu_si512(reinterpret_cast<const void*>(q+i)));
            v=_mm512_sub_ps(_mm512_mul_ps(v,_mm512_set1_ps(d)),_mm512_set1_ps(m));
            sum=_mm512_add_ps(sum,_mm512_mul_ps(v,_mm512_loadu_ps(x+g*32+i)));
        }
        // Bound float reduction depth independently of tensor length.
        if ((g+1)%32==0 || g+1==n/32) {
            _mm512_store_ps(lanes,sum);
            for(float v:lanes) total+=v;
            sum=_mm512_setzero_ps();
        }
    }
    return static_cast<float>(total);
}
#endif
} // namespace
bool available(Isa isa) {
    if(isa==Isa::Auto || isa==Isa::Scalar) return true;
#if defined(__x86_64__) || defined(__i386__)
    // Compiler builtin checks CPUID AND OS XSAVE support before using vector state.
    __builtin_cpu_init();
    if(isa==Isa::Avx2) return __builtin_cpu_supports("avx2");
    if(isa==Isa::Avx512) return __builtin_cpu_supports("avx512f");
#endif
    return false;
}
Isa dispatch() {
    if(available(Isa::Avx512)) return Isa::Avx512;
    return available(Isa::Avx2) ? Isa::Avx2 : Isa::Scalar;
}
float dot(GgmlType type,const void* weights,size_t bytes,const float* x,size_t n,Isa isa) {
    if(bytes<row_bytes(type,n) || !weights || !x) throw std::invalid_argument("cold dot bounds");
    if(isa==Isa::Auto) isa=dispatch();
    if(!available(isa)) throw std::invalid_argument("cold ISA unavailable");
    auto* w=static_cast<const uint8_t*>(weights);
#if defined(__x86_64__) || defined(__i386__)
    if(isa==Isa::Avx512) return avx512(type,w,x,n);
    if(isa==Isa::Avx2) return avx2(type,w,x,n);
#endif
    return scalar(type,w,x,n);
}
void gemv(Matrix m,const float* x,float* y,Isa isa) {
    validate(m);
    if(!x || !y) throw std::invalid_argument("cold gemv buffers");
    size_t rb=row_bytes(m.type,m.cols);
    for(size_t r=0;r<m.rows;++r) y[r]=dot(m.type,m.data+r*rb,rb,x,m.cols,isa);
}
std::vector<float> ffn(Matrix gate, Matrix up, Matrix down, const std::vector<float>& x, Isa isa,
                       const FfnOptions& options) {
    validate(gate); validate(up); validate(down);
    if(gate.cols!=x.size() || up.rows!=gate.rows || up.cols!=gate.cols ||
       down.cols!=gate.rows || down.rows!=gate.cols) throw std::invalid_argument("cold FFN shape");
    const auto* gb = validate_bias(options.gate_bias, gate.rows);
    const auto* ub = validate_bias(options.up_bias, up.rows);
    const auto* db = validate_bias(options.down_bias, down.rows);
    const auto& a = options.activation;
    if (a.kind != cut::ActivationKind::SwiGLU && a.kind != cut::ActivationKind::GptOss)
        throw std::invalid_argument("unsupported cold activation");
    if (a.kind == cut::ActivationKind::GptOss &&
        (!std::isfinite(a.alpha) || a.alpha <= 0 || !std::isfinite(a.limit) || a.limit <= 0))
        throw std::invalid_argument("cold activation parameters");
    std::vector<float> g(gate.rows),u(up.rows),y(down.rows);
    gemv(gate,x.data(),g.data(),isa); gemv(up,x.data(),u.data(),isa);
    for(size_t i=0;i<g.size();++i) {
        if (gb) g[i] += gb[i];
        if (ub) u[i] += ub[i];
        float v=g[i]; // Stable sigmoid for large negative inputs.
        if (a.kind == cut::ActivationKind::GptOss) {
            v = std::min(v, a.limit); // Deliberately no lower gate clamp.
            float up_value = std::clamp(u[i], -a.limit, a.limit);
            float sigmoid =
                v >= 0 ? 1 / (1 + std::exp(-a.alpha * v)) : std::exp(a.alpha * v) / (1 + std::exp(a.alpha * v));
            g[i] = v * sigmoid * (up_value + 1);
        } else {
            float sigmoid = v >= 0 ? 1 / (1 + std::exp(-v)) : std::exp(v) / (1 + std::exp(v));
            g[i] = v * sigmoid * u[i];
        }
    }
    gemv(down, g.data(), y.data(), isa);
    if (db)
        for (size_t i = 0; i < y.size(); ++i)
            y[i] += db[i];
    return y;
}
PinnedRing::PinnedRing(size_t slots,size_t elements):slots_(slots),elements_(elements),bytes_(0) {
    if(!slots || !elements || elements>SIZE_MAX/sizeof(float)/slots)
        throw std::invalid_argument("cold ring capacity");
    bytes_=slots*elements*sizeof(float);
    void* p=mmap(nullptr,bytes_,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED) throw std::runtime_error("cold ring mmap failed");
    if(mlock(p,bytes_)!=0) { munmap(p,bytes_); throw std::runtime_error("cold ring mlock failed"); }
    arena_=static_cast<float*>(p);
}
PinnedRing::~PinnedRing() { if(arena_) { munlock(arena_,bytes_); munmap(arena_,bytes_); } }
bool PinnedRing::push(uint64_t id,const float* data,size_t n) {
    if(n>elements_ || !data || !n) throw std::invalid_argument("cold ring payload");
    if(size_==slots_.size()) return false;
    size_t tail=(head_+size_)%slots_.size();
    std::memcpy(arena_+tail*elements_,data,n*sizeof(float)); slots_[tail]={id,n}; ++size_; return true;
}
bool PinnedRing::return_one(const Return& callback) {
    if(!size_) return false;
    if(!callback) throw std::invalid_argument("cold ring return callback");
    const auto& s=slots_[head_];
    if(!callback(s.id,arena_+head_*elements_,s.elements)) return false;
    head_=(head_+1)%slots_.size(); --size_; return true;
}
} // namespace vegajet::offload::cold
