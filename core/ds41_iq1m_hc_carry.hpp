// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace vegajet::ds41_iq1m {
// Byte offsets from status. Peer post must see the same post/comb on both
// sites. HC pre v2 mixes and collapses in parallel, so never alias pre_in
// with pre_out. Only the private peer stream slab survives the CSA/FFN.
struct HcCarry {
    static constexpr unsigned stream=81920, scratch=24576;
    static constexpr unsigned status=stream+16+scratch-4;
    bool resident, attention, consume;
    constexpr unsigned pre(bool attn) const { return resident && !attn ? 20 : 4; }
    constexpr unsigned post() const { return resident ? 36 : 20; }
    constexpr unsigned y() const { return post()+80; }
    constexpr unsigned output() const { return y()+20480; }
    constexpr unsigned input() const {
        return resident && consume ? status+pre(!attention) : stream;
    }
    constexpr unsigned skip() const { return consume ? stream : 0; }
    constexpr unsigned upload() const {
        // Clear both pre slots at a restart so even the first readback is initialized.
        return resident && consume ? 0 : status+(resident ? 36 : 4)-skip();
    }
    bool valid(const void* readback, const float* carry) const {
        return !resident || !consume || !std::memcmp(
            static_cast<const unsigned char*>(readback)+pre(!attention),carry,16);
    }
};
static_assert(HcCarry::status+116+20480+2816*4 <= 192*1024);

// Without resident carry the upload ends at pre. Append an unused pre
// slot and the previous 4 post + 16 comb values for rank zero's gather.
// Rank 2 retains its own identical coefficients across both kinds of site.
struct HcMirror {
    static constexpr unsigned coefficients=96, post_bytes=80;
    unsigned char previous[post_bytes]{};
    void append(unsigned char* stage) const {
        std::memset(stage+HcCarry::status+4,0,16);
        std::memcpy(stage+HcCarry::status+20,previous,post_bytes);
    }
    bool join(unsigned char* result,const unsigned char* peer,bool compare) {
        if (compare && std::memcmp(result,peer,HcCarry::stream)) return false;
        if (compare) { result+=HcCarry::status; peer+=HcCarry::status; }
        uint32_t status;
        std::memcpy(&status,peer,4);
        if (status) return false;
        std::memcpy(result+4,peer+4,coefficients);
        std::memcpy(previous,peer+20,post_bytes);
        return true;
    }
};
static_assert(HcCarry{false,false,true}.y()==100);

// The device grid with iters=0 already computed row softmax + eps.
// First normalize columns, then transpose between successive passes so
// the four ordered denominator sums are independent SIMD lanes.
struct HcBalance {
    static constexpr unsigned input=HcCarry::status+4-32;
    static constexpr unsigned bytes=32+HcMirror::coefficients;
    static_assert(input%16==0 && input>=HcCarry::stream+16+22548);
    static void pack(unsigned char* p,const HcMirror& state,const float* carry) {
        std::memcpy(p+input,carry,16);
        std::memset(p+input+16,0,16); // includes status
        state.append(p);
    }
#ifdef __SSE2__
    static void finish(float* c,unsigned iters,float eps) {
        __m128 a=_mm_loadu_ps(c), b=_mm_loadu_ps(c+4), d=_mm_loadu_ps(c+8), e=_mm_loadu_ps(c+12);
        auto normalize=[&] {
            const auto s=_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(a,b),d),e),_mm_set1_ps(eps));
            a=_mm_div_ps(a,s); b=_mm_div_ps(b,s); d=_mm_div_ps(d,s); e=_mm_div_ps(e,s);
        };
        for (unsigned i=0;i<iters;++i) {
            if (i) {
                _MM_TRANSPOSE4_PS(a,b,d,e);
                normalize();
                _MM_TRANSPOSE4_PS(a,b,d,e);
            }
            normalize();
        }
        _mm_storeu_ps(c,a); _mm_storeu_ps(c+4,b); _mm_storeu_ps(c+8,d); _mm_storeu_ps(c+12,e);
    }
#endif
};

// Rank 2 keeps the tail rows and the same normalization gamma, not mix
// weights. The offset in the returned host vector is independent of trim.
struct HcStripe {
    bool attention;
    static constexpr unsigned norm=20480, qa=896*5440, router=192*10240;
    static constexpr unsigned layer_bytes=qa+router+2*norm;
    static constexpr unsigned slab=192*1024;
    static constexpr unsigned bytes=slab+40*layer_bytes;
    constexpr unsigned offset(unsigned l) const { return slab+l*layer_bytes+(attention?0:qa+norm); }
    constexpr unsigned weights() const { return attention?qa:router; }
    constexpr unsigned rows() const { return attention?896:192; }
    constexpr unsigned tail() const { return rows()*4; }
    bool join(HcMirror& state,unsigned char* result,const unsigned char* peer,
              unsigned prefix,bool compare,unsigned out) const {
        if (compare && (!prefix || std::memcmp(result,peer,HcCarry::stream))) return false;
        if (compare) peer+=prefix;
        result+=prefix;
        uint32_t status;
        std::memcpy(&status,peer,4);
        if (status) return false;
        std::memcpy(state.previous,result+20,HcMirror::post_bytes);
        std::memcpy(result+out+tail(),peer+100,tail());
        return true;
    }
};
static_assert(HcStripe{false}.offset(39)+HcStripe::router+HcStripe::norm==HcStripe::bytes);
static_assert(HcStripe::bytes==275447808);

// A direct FFN never downloads its result to rank 0's staging buffer.
// Once HC's SYSTEM completion is observed, ranks 1 and 2 can use that
// readback as their immutable upload source until both FFN fences drain.
struct HcStage {
    const float* row=nullptr;
    uint64_t va=0;
    unsigned mask=0;
    void publish(const float* normalized,uint64_t address) {
        row=normalized; va=address; mask=1;
    }
    bool begin() {
        if (!mask) return true;
        if (mask!=1) return false;
        mask=6;
        return true;
    }
    bool take(unsigned rank,const float* x,uint64_t& src) {
        if (!mask || !rank || rank>2 || !(mask&(1u<<rank)) || x!=row) return false;
        mask&=~(1u<<rank);
        src=va;
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
