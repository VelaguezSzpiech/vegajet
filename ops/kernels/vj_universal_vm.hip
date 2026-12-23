// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_engram.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_kvstore.hpp"
#include "ops/kernels/vj_vm_ar.hpp"

namespace {
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
constexpr uint32_t kThreads = 256;
// Declared here because the op helpers below report an unusable descriptor through it; the definition
// sits after them, and every dispatch site (attn/ffn/aux) already relied on the same behaviour.
__device__ __forceinline__ void unknown(uint32_t* status,uint32_t tid);
// Selection check for an expert-indexed GEMV (VjExpertGemvDesc): k must be non-zero, both slab strides present and
// every id must name a real expert. Checked once per op, before the row loops, so a loop carries no validity branch
// (a loop-invariant branch makes LLVM emit a second copy of a GEMV body, and the FFN kernels have no code budget for
// that). Deliberately not inlined: three call sites would otherwise each carry the id loop; as one function it costs
// 456 B once and keeps ffn_block at 24056 B instead of 24816 B. It is a leaf with no scratch use, so the 0 B private
// segment requirement still holds.
__device__ __attribute__((noinline)) bool expert_ids_ok(const vegajet::vm::VjExpertGemvDesc& e,uint32_t* status,uint32_t tid){
    if(e.w_stride==0u||e.s_stride==0u||e.k==0u){unknown(status,tid);return false;}
    for(uint32_t i=0;i<e.k;++i) {
        const uint32_t id = reinterpret_cast<const uint32_t*>(e.ids)[i];
        if(id != 0xffffffffu && id >= e.experts){unknown(status,tid);return false;}
    }
    return true;
}


__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}
// Half-wave64 ds_swizzle reduction (32 lanes, zero LDS, zero lane-index VGPRs, zero intra-wave barrier).
template <int P> __device__ __forceinline__ float swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}
__device__ __forceinline__ float warp32_sum(float x) {
    x += swz32<0x401F>(x); x += swz32<0x201F>(x);
    x += swz32<0x101F>(x); x += swz32<0x081F>(x);
    return x + swz32<0x041F>(x);
}
__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, swz32<0x401F>(x)); x = fmaxf(x, swz32<0x201F>(x));
    x = fmaxf(x, swz32<0x101F>(x)); x = fmaxf(x, swz32<0x081F>(x));
    return fmaxf(x, swz32<0x041F>(x));
}
// Cached mode uses ordinary flat loads; streaming mode uses LLVM nontemporal loads so the compiler tracks vmcnt
// automatically with zero race conditions and optimal latency hiding.
__device__ __forceinline__ uint32_t load_u32(const uint32_t* p, bool stream) {
    return stream ? __builtin_nontemporal_load(p) : *p;
}
__device__ __forceinline__ uint4 load_u32x4(const void* p, bool stream) {
    const auto* q = reinterpret_cast<const uint4*>(p);
    if (stream) {
        using v4 = uint32_t __attribute__((ext_vector_type(4)));
        const v4 v = __builtin_nontemporal_load(reinterpret_cast<const v4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *q;
}
__device__ __forceinline__ uint32_t packed_load(const void* p, bool stream) {
    return load_u32(reinterpret_cast<const uint32_t*>(p), stream);
}
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c=0) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c=0) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }

#include "ops/kernels/vj_universal_vm_gemv.hiph"
__device__ float activation_f32(float g,uint32_t flags) {
    return (flags&GeGluActivation)?0.5f*g*(1.0f+tanhf(0.7978845608f*(g+0.044715f*g*g*g))):g/(1.0f+__expf(-g));
}
__device__ __attribute__((noinline)) void element_f32(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid) {
    const auto* a=reinterpret_cast<const float*>(op.ptr0);
    const auto* b=reinterpret_cast<const float*>(op.ptr1);
    for(uint64_t i=uint64_t(wg)*kThreads+tid;i<uint64_t(op.rows)*op.cols;i+=uint64_t(nwg)*kThreads) {
        if(op.opcode==ConvertF32ToF16)reinterpret_cast<uint16_t*>(op.ptr1)[i]=__half_as_ushort(__float2half_rn(a[i]));
        else if(op.opcode==ResidualAddF32)reinterpret_cast<float*>(op.ptr2)[i]=a[i]+b[i];
        else{float g=a[i],u=b[i];if(op.flags&SwigluClamp){g=fminf(g,op.eps);u=fmaxf(-op.eps,fminf(u,op.eps));}
             reinterpret_cast<float*>(op.ptr2)[i]=activation_f32(g,op.flags)*u;}
    }
}
// defined below with the activation producers; shared by quantize_f32, residual_rms_q8 and act_mul_q8
__device__ __attribute__((noinline)) void quant_block(bool s4,uint32_t b,uint32_t i,uint32_t cols,float v,int8_t* q,float* sc,uint32_t sub,float scale_mul=1.0f);
__device__ void quantize_f32(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid) {
    const uint64_t nb=(uint64_t(op.cols)+31u)/32u;const unsigned lane=tid&31u;
    const bool s4=(op.flags&Sub4Activation)!=0u;
    auto* qs=reinterpret_cast<int8_t*>(op.ptr1); auto* sc=reinterpret_cast<float*>(op.ptr2);
    for(uint64_t b=uint64_t(wg)*8u+(tid>>5);b<uint64_t(op.rows)*nb;b+=uint64_t(nwg)*8u) {
        const uint64_t blk=b%nb,row=b/nb,c=blk*32u+lane,i=row*op.cols+c;
        const float v=c<op.cols?reinterpret_cast<const float*>(op.ptr0)[i]:0;
        int8_t* qr=qs+(s4?row*nb*16u:row*op.cols);
        float* sr=sc+row*nb*(s4?2u:1u);
        if(s4){quant_block(true,static_cast<uint32_t>(blk),static_cast<uint32_t>(c),op.cols,v,qr,sr,lane);continue;}
        const float mx=warp32_max(fabsf(v)),scale=mx/127.0f,inverse=mx>0?127.0f/mx:0;
        if(c<op.cols){const float scaled=isfinite(inverse)?v*inverse:(v/mx)*127.0f;const int8_t q=static_cast<int8_t>(max(-127,min(127,__float2int_rn(scaled))));
            qr[c]=q;if(op.ptr3)reinterpret_cast<float*>(op.ptr3)[i]=q*scale;}
        if(lane==0)sr[blk]=scale;
    }
}
// Lossless FP32 router GEMV. The arithmetic is the serial per-row chain sum = bias; sum = fma(w[c], x[c], sum) for
// c = 0..cols-1, bit-identical to the CPU interpreter: any reordered sum (a 64-lane split with a __shfl_down tree, in
// FP32 or even FP64) flips a near-tie top-k on flint TP=3 (capital-of-france diverged at char 14 on the rig). The
// speed comes from the loads instead: the workgroup stages a kGemvRows x kGemvCols weight tile through LDS with fully
// coalesced row reads (each wave reads 64 consecutive floats of one row), then one thread per row runs its chain.
// 8 x 257 floats = 8.2 KB keeps 4 workgroups per CU (__launch_bounds__(kThreads,4)); a 16-row tile (16.4 KB) dropped
// occupancy to 3 and let the compiler spend 65-67 VGPRs, over the 64-VGPR gate.
// Lossless FP32 router GEMV:
// fast=true (VEGAJET_FAST_DOT8=1): 64-lane coalesced Wave64 float4 wave_sum (4 rows/WG, zero LDS, 64x fewer serial FMAs).
// fast=false: bit-identical serial per-row FMA chain, 8 rows/WG staged through 8.2 KB LDS.
constexpr uint32_t kGemvRows = 8u, kGemvCols = kThreads, kGemvPitch = kGemvCols + 1u;
__device__ __attribute__((noinline)) void gemv_bf16(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto* wb = reinterpret_cast<const uint8_t*>(op.ptr0);
    const auto* x4 = reinterpret_cast<const float4*>(op.ptr1);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    if ((op.cols & 7u) == 0u) {
        const uint32_t n8 = op.cols >> 3;
        const uint64_t rbytes = static_cast<uint64_t>(op.cols) * 2u;
        for (uint32_t r = wg * 4u + wave; r < op.rows; r += nwg * 4u) {
            const uint8_t* wr = wb + static_cast<uint64_t>(r) * rbytes;
            float a = 0.0f;
            for (uint32_t c = lane; c < n8; c += 64u) {
                const uint4 p = load_u32x4(wr + static_cast<uint64_t>(c) * 16u, true);
                const float4 x0 = x4[c * 2u], x1 = x4[c * 2u + 1u];
                a = fmaf(__uint_as_float(p.x << 16), x0.x, a);
                a = fmaf(__uint_as_float(p.x & 0xffff0000u), x0.y, a);
                a = fmaf(__uint_as_float(p.y << 16), x0.z, a);
                a = fmaf(__uint_as_float(p.y & 0xffff0000u), x0.w, a);
                a = fmaf(__uint_as_float(p.z << 16), x1.x, a);
                a = fmaf(__uint_as_float(p.z & 0xffff0000u), x1.y, a);
                a = fmaf(__uint_as_float(p.w << 16), x1.z, a);
                a = fmaf(__uint_as_float(p.w & 0xffff0000u), x1.w, a);
            }
            a = wave_sum(a);
            if (lane == 0u) reinterpret_cast<float*>(op.ptr2)[r] = a + (op.ptr3 ? reinterpret_cast<const float*>(op.ptr3)[r] : 0.0f);
        }
        return;
    }
    const auto* wb2 = reinterpret_cast<const uint32_t*>(op.ptr0);
    const auto* x2 = reinterpret_cast<const float2*>(op.ptr1);
    const uint32_t n2 = op.cols >> 1;
    for (uint32_t r = wg * 4u + wave; r < op.rows; r += nwg * 4u) {
        const uint32_t* w2 = wb2 + static_cast<uint64_t>(r) * n2;
        float a = 0.0f;
        for (uint32_t c = lane; c < n2; c += 64u) {
            const uint32_t p = w2[c];
            const float2 xv = x2[c];
            a = fmaf(__uint_as_float(p << 16), xv.x, a);
            a = fmaf(__uint_as_float(p & 0xffff0000u), xv.y, a);
        }
        a = wave_sum(a);
        if (lane == 0u) reinterpret_cast<float*>(op.ptr2)[r] = a + (op.ptr3 ? reinterpret_cast<const float*>(op.ptr3)[r] : 0.0f);
    }
}
// Dense (not expert-indexed) VJ_Q4_DOT8 GEMV: the non-expert, 4-bit-activation path of gemv_q4 above, arithmetic for
// arithmetic, without its expert table / split-activation branches. vj_vm_mla_block and vj_vm_index_block (the DS41
// W4 attention trunk, opcode GemvQ4Dot8) inline this one: the generic gemv_q4 does not fit vj_vm_mla_block's code
// ceiling, and calling it out of line costs 48 B of private segment (a gated violation).
__device__ __forceinline__ void gemv_q4_dot8_dense(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const uint32_t sub = tid & 31u, hw = tid >> 5, nb = (op.cols + 31u) >> 5, wrow = (op.cols + 7u) >> 3;
    if (nb == 0u || op.rows == 0u || (op.flags & ExpertIndexed)) return;
    const bool stream = (op.flags & (NonTemporalWeights | DynamicCacheBypass)) != 0;
    const uint32_t xd_mul = (op.flags & Sub4Activation) ? 2u : 1u;
    const auto* w = reinterpret_cast<const uint32_t*>(op.ptr0);
    const auto* wd = reinterpret_cast<const uint16_t*>(op.ptr1);
    const auto* x = reinterpret_cast<const uint32_t*>(op.ptr2);
    const auto* xd = reinterpret_cast<const float*>(op.ptr3);
    auto* y = reinterpret_cast<float*>(op.ptr4);
    for (uint32_t r = wg * 8u + hw; r < op.rows; r += nwg * 8u) {
        const uint32_t* wr = w + static_cast<uint64_t>(r) * wrow;
        const uint16_t* wdr = wd + static_cast<uint64_t>(r) * nb;
        float a = 0.0f;
        for (uint32_t b = sub; b < nb; b += 32u) {
            const uint4 wv = load_u32x4(wr + static_cast<uint64_t>(b) * 4u, stream);
            const uint4 xv = load_u32x4(x + static_cast<uint64_t>(b) * 4u, false);
            int32_t d = dot8(wv.x, xv.x);
            d = dot8(wv.y, xv.y, d);
            d = dot8(wv.z, xv.z, d);
            d = dot8(wv.w, xv.w, d);
            a = fmaf(static_cast<float>(d), f16(wdr[b]) * xd[b * xd_mul], a);
        }
        a = warp32_sum(a);
        if (sub == 0u) y[r] = a;
    }
}
__device__ __attribute__((noinline)) void gemv_f32(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid, bool fast) {
    // Genesis: dense W4 x A8 (GemvQ4A8) shares this outlined call site, so no block kernel grows by a call
    // (ops/kernels/vj_genesis_q4_dot4.hiph; vj_vm_mla_block has 12 B of code headroom).
    if (op.opcode == GemvQ4A8) { gemv_q4a8_dense(op, wg, nwg, tid); return; }
    // DS41 dense VJ_Q4_DOT8 projection (W4 trunk): force-inlined here so the outlined function stays leaf-level
    // (0 B private segment) while vj_vm_mla_block keeps its 24 KiB .text headroom.
    if (op.opcode == GemvQ4Dot8) { gemv_q4_dot8_dense(op, wg, nwg, tid); return; }
    const auto* w = reinterpret_cast<const float*>(op.ptr0);
    const auto* x = reinterpret_cast<const float*>(op.ptr1);
    if (fast && (op.cols & 3u) == 0u) {
        const uint32_t lane = tid & 63u, wave = tid >> 6;
        const uint32_t n4 = op.cols >> 2;
        const auto* x4 = reinterpret_cast<const float4*>(x);
        if (op.rows <= nwg * 2u && op.cols >= 256u) {
            __shared__ float sp[4];
            for (uint32_t r = wg; r < op.rows; r += nwg) {
                const auto* w4 = reinterpret_cast<const float4*>(w + static_cast<uint64_t>(r) * op.cols);
                float a = 0.0f;
                for (uint32_t c = tid; c < n4; c += kThreads) {
                    const float4 wv = w4[c], xv = x4[c];
                    a = fmaf(wv.x, xv.x, a);
                    a = fmaf(wv.y, xv.y, a);
                    a = fmaf(wv.z, xv.z, a);
                    a = fmaf(wv.w, xv.w, a);
                }
                a = wave_sum(a);
                if (lane == 0u) sp[wave] = a;
                __syncthreads();
                if (tid == 0u)
                    reinterpret_cast<float*>(op.ptr2)[r] =
                        (sp[0] + sp[1] + sp[2] + sp[3]) + (op.ptr3 ? reinterpret_cast<const float*>(op.ptr3)[r] : 0.0f);
                __syncthreads();
            }
            return;
        }
        const uint32_t n2 = op.cols >> 1;
        const auto* x2 = reinterpret_cast<const float2*>(x);
        for (uint32_t r = wg * 4u + wave; r < op.rows; r += nwg * 4u) {
            const auto* w2 = reinterpret_cast<const float2*>(w + static_cast<uint64_t>(r) * op.cols);
            float a = 0.0f;
            #pragma unroll 1
            for (uint32_t c = lane; c < n2; c += 64u) {
                const float2 wv = w2[c], xv = x2[c];
                a = fmaf(wv.x, xv.x, a);
                a = fmaf(wv.y, xv.y, a);
            }
            a = wave_sum(a);
            if (lane == 0u) reinterpret_cast<float*>(op.ptr2)[r] = a + (op.ptr3 ? reinterpret_cast<const float*>(op.ptr3)[r] : 0.0f);
        }
        return;
    }
    __shared__ float tile[kGemvRows * kGemvPitch];
    const uint32_t blocks = (op.rows + kGemvRows - 1u) / kGemvRows;
    for (uint32_t b = wg; b < blocks; b += nwg) {
        const uint32_t r0 = b * kGemvRows, nr = min(kGemvRows, op.rows - r0), r = r0 + tid;
        float sum = (tid < nr && op.ptr3) ? reinterpret_cast<const float*>(op.ptr3)[r] : 0.0f;
        for (uint32_t c0 = 0u; c0 < op.cols; c0 += kGemvCols) {
            const uint32_t nc = min(kGemvCols, op.cols - c0);
            if (tid < nc) {
                const float* src = w + static_cast<uint64_t>(r0) * op.cols + c0 + tid;
                #pragma unroll 2
                for (uint32_t i = 0u; i < nr; ++i, src += op.cols) tile[i * kGemvPitch + tid] = *src;
            }
            __syncthreads();
            if (tid < nr) {
                const float* xs = x + c0;
                const float* t = tile + tid * kGemvPitch;
                #pragma unroll 4
                for (uint32_t c = 0u; c < nc; ++c) sum = fmaf(t[c], xs[c], sum);
            }
            __syncthreads();
        }
        if (tid < nr) reinterpret_cast<float*>(op.ptr2)[r] = sum;
    }
}
__device__ void moe_gate_up_f32(const MoeF32Desc& m,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status) {
    const uint64_t matrix=uint64_t(m.hidden)*m.intermediate,slots=uint64_t(m.top_k)*m.intermediate;
    for(uint64_t i=uint64_t(wg)*kThreads+tid;i<slots;i+=uint64_t(nwg)*kThreads){
        const uint32_t e=reinterpret_cast<const uint32_t*>(m.ids)[i/m.intermediate];
        if(e>=m.experts){if(status)atomicOr(status,1u);continue;}
        const uint64_t base=uint64_t(e)*matrix+(i%m.intermediate)*m.hidden;float g=0,u=0;
        for(uint32_t h=0;h<m.hidden;++h){const float x=reinterpret_cast<const float*>(m.input)[h];
            g=fmaf(reinterpret_cast<const float*>(m.weights)[base+h],x,g);u=fmaf(reinterpret_cast<const float*>(m.up_weights)[base+h],x,u);}
        reinterpret_cast<float*>(m.output)[i]=g+(m.shared?reinterpret_cast<const float*>(m.shared)[i%m.intermediate]:0);
        reinterpret_cast<float*>(m.output)[slots+i]=u;
    }
}
__device__ void moe_down_f32(const MoeF32Desc& m,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status) {
    const uint64_t matrix=uint64_t(m.hidden)*m.intermediate;
    for(uint64_t h=uint64_t(wg)*kThreads+tid;h<m.hidden;h+=uint64_t(nwg)*kThreads){float sum=0;
        for(uint32_t j=0;j<m.top_k;++j){const uint32_t e=reinterpret_cast<const uint32_t*>(m.ids)[j];
            if(e>=m.experts){if(status)atomicOr(status,1u);continue;}float v=0;
            for(uint32_t c=0;c<m.intermediate;++c)v=fmaf(reinterpret_cast<const float*>(m.weights)[uint64_t(e)*matrix+h*m.intermediate+c],reinterpret_cast<const float*>(m.input)[uint64_t(j)*m.intermediate+c],v);
            sum=fmaf(v,reinterpret_cast<const float*>(m.mixture)[j],sum);}
        reinterpret_cast<float*>(m.output)[h]=sum;
    }
}
// Residual + RMS norm + per-block Q8 quantizer. Single workgroup owns the vector.
__device__ void rms_f32(const VjVmOpDesc& op,unsigned wg,unsigned nwg,unsigned tid){
    asm volatile("" : "+v"(tid), "+s"(wg), "+s"(nwg));
    const auto* input=reinterpret_cast<const float*>(op.ptr0);
    const auto* weights=reinterpret_cast<const float*>(op.ptr1);
    auto* output=reinterpret_cast<float*>(op.ptr2);
    auto* q=(op.flags&CanonicalQ8_1)?reinterpret_cast<int8_t*>(op.ptr3):nullptr;
    auto* sc=reinterpret_cast<float*>(op.ptr4);
    const unsigned lane=tid&63u, sub=lane&31u, nb=(op.cols+31u)/32u;
    const bool single = (op.rows == 1u);
    if (single && wg * 8u >= nb) return;
    const unsigned r_start = single ? 0u : (4u * wg + (tid >> 6));
    const unsigned r_step  = single ? 1u : (4u * nwg);
    const unsigned b_start = single ? (wg * 8u + (tid >> 5)) : (lane >> 5);
    const unsigned b_step  = single ? (nwg * 8u) : 2u;
    for(unsigned row=r_start;row<op.rows;row+=r_step){
        auto off=static_cast<uint64_t>(row)*op.cols;float ss=0;
        for(unsigned c=lane;c<op.cols;c+=64){float x=input[off+c];ss=fmaf(x,x,ss);}
        float inv=rsqrtf(wave_sum(ss)/op.cols+op.eps);
        for(unsigned b=b_start;b<nb;b+=b_step){
            const unsigned c=b*32u+sub;
            const bool collapse = (weights == nullptr && output == nullptr && q != nullptr);
            const float x = (c < op.cols) ? input[off+c] : 0.0f;
            const float v = collapse ? x : ((c < op.cols) ? x * inv * (weights ? weights[c] : 1.0f) : 0.0f);
            if(output&&c<op.cols)output[off+c]=v;
            if(q)quant_block(false,b,c,op.cols,v,q+off,sc+static_cast<uint64_t>(row)*nb,sub,collapse ? inv : 1.0f);
        }
    }
}
__device__ void residual_rms_q8(const VjVmOpDesc& op,uint32_t tid) {
    __shared__ float sums[4];
    const auto* x=reinterpret_cast<const float*>(op.ptr0); auto* residual=reinterpret_cast<float*>(op.ptr1);
    const auto* g=reinterpret_cast<const float*>(op.ptr2); auto* q=reinterpret_cast<int8_t*>(op.ptr3);
    auto* scales=reinterpret_cast<float*>(op.ptr4); const uint32_t D=op.cols, wave=tid>>6,lane=tid&63u;
    float ss=0;
    for(uint32_t i=tid;i<D;i+=kThreads){float v=x[i]+residual[i];residual[i]=v;ss=fmaf(v,v,ss);}
    ss=wave_sum(ss); if(lane==0)sums[wave]=ss; __syncthreads();
    const float inv=rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/static_cast<float>(D)+op.eps);
    const bool s4=(op.flags&Sub4Activation)!=0u;
    for(uint32_t b=tid>>5;b<(D+31u)/32u;b+=8u) {
        const uint32_t i=b*32u+(tid&31u);
        const float v=(i<D)?(g ? residual[i]*inv*g[i] : residual[i]):0.0f;
        quant_block(s4,b,i,D,v,q,scales,tid&31u,g ? 1.0f : inv);
    }
}

// QK norm + split-half RoPE; head vectors are FP32 and modified in place.
// ptr3 (optional): FP32 inverse-frequency table [head_dim/2] built by the binder exactly as the CPU IR reference
// does (1/pow(base, 2j/rotary_dim)), so any RoPE base works and angle = pos * inv[j] matches the reference bit for
// bit; it is evaluated with precise sincosf. ptr3 == 0 keeps the original base-10000 fast path.
__device__ void qk_norm_rope(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status) {
    const auto* v=reinterpret_cast<const float*>(op.ptr0); const auto* g=reinterpret_cast<const float*>(op.ptr1);
    const auto* invf=reinterpret_cast<const float*>(op.ptr3);
    auto* out=reinterpret_cast<float*>(op.ptr2?op.ptr2:op.ptr0);const bool skip=(op.flags&SkipRms)!=0;
    // ptr4 (optional, an integer): rotary dims; 0 = the whole head. Partial RoPE (indexer heads, MLA q_pe in a wider
    // head) rotates p against p + rot/2 for p < rot/2 and only normalises dims >= rot.
    const uint32_t wave=tid>>6,lane=tid&63u,hd=op.cols,rot=op.ptr4?static_cast<uint32_t>(op.ptr4):hd,half=rot>>1;
    // Split-half RoPE rotates element p against p+hd/2, so an odd head_dim drops the trailing element while
    // still writing a rotated-looking vector. Refuse it explicitly instead.
    if(rot<2u||(rot&1u)!=0u||rot>hd){if(tid==0u)unknown(status,tid);return;}
    for(uint32_t h=wg*4u+wave;h<op.rows;h+=nwg*4u) {
        const float* vh=v+static_cast<uint64_t>(h)*hd; float ss=0;
        for(uint32_t i=lane;i<hd;i+=64u)ss=fmaf(vh[i],vh[i],ss);
        const float inv=skip?1.0f:rsqrtf(wave_sum(ss)/static_cast<float>(hd)+op.eps);
        const float theta=static_cast<float>(op.aux0);
        for(uint32_t p=lane;p<half;p+=64u) {
            const float a=vh[p]*inv*(skip?1.0f:g[p]), b=vh[p+half]*inv*(skip?1.0f:g[p+half]);
            float s,c;
            if(invf){sincosf(theta*invf[p],&s,&c);}
            else{const float ang=theta*__powf(10000.0f,-2.0f*static_cast<float>(p)/rot);__sincosf(ang,&s,&c);}out[static_cast<uint64_t>(h)*hd+p]=a*c-b*s;out[static_cast<uint64_t>(h)*hd+p+half]=a*s+b*c;
        }
        for(uint32_t p=rot+lane;p<hd;p+=64u)out[static_cast<uint64_t>(h)*hd+p]=vh[p]*inv*(skip?1.0f:g[p]);
    }
}

// Streaming blockwise stable softmax over paged FP16 KV. One WG per Q head;
// pages are page_table[page] => physical page with [tokens,kv_heads,head_dim] K then V.
// float acc[kFlashAccs] holds one 64-lane group per accumulator, so the largest head_dim the kernel can
// carry is kFlashAccs*64 = 256. Stated as the derived bound rather than a bare 256, because that array is
// the actual reason for the limit.
constexpr uint32_t kFlashAccs = 4;
__device__ void flash_gqa(const VjVmFlashDesc& f,const AttnMaskDesc* mk,uint32_t tid,uint32_t* status) {
    const uint32_t lane=tid&63u, h=blockIdx.x*4u+(tid>>6);
    const uint32_t ng=(f.head_dim+63u)/64u;
    // Descriptor validity is checked once per workgroup and reported through status. Returning early on an
    // unusable geometry left the output untouched while the host read status 0 as success, so a model with
    // head_dim above the accumulator bound got a silently zeroed attention result. kv_heads > q_heads made
    // the quotient below zero (divide by zero), and the declared gqa_group is now honoured rather than
    // silently recomputed.
    // TP: a rank holds query heads [q0, q0 + q_heads) and the KV heads covering them; reserved = q0 - kv0 * group
    // (its first query head's offset inside its first KV group), so a KV head on a rank boundary is replicated
    // instead of the split being refused (24q / 2kv at TP=3). Without TP, reserved = 0 and gqa_group = q / kv.
    const uint32_t gq=f.gqa_group?f.gqa_group:(f.kv_heads?f.q_heads/f.kv_heads:0u);
    const bool geom = f.q_heads!=0u && f.kv_heads!=0u && f.head_dim!=0u && gq!=0u && ng!=0u && ng<=kFlashAccs &&
                      (f.reserved+f.q_heads-1u)/gq<f.kv_heads && (f.gqa_group!=0u || f.q_heads%f.kv_heads==0u);
    if(!geom){if(tid==0u)unknown(status,tid);return;}
    if(h>=f.q_heads)return;
    const auto* q=reinterpret_cast<const float*>(f.q)+static_cast<uint64_t>(h)*f.head_dim;
    const auto* table=reinterpret_cast<const uint32_t*>(f.page_table);
    const uint32_t kh=(h+f.reserved)/gq, groups=f.page_tokens*f.kv_heads*f.head_dim;
    float acc[kFlashAccs]={0,0,0,0};
    // Attention sinks (mk->sinks): one extra logit per head that only joins the softmax denominator, so the
    // running max starts at it with weight 1. Sliding window: keys before window_start are not visible. Indexer
    // selection: a key whose block bit is clear in mk->sel is skipped.
    const float* sinks=mk?reinterpret_cast<const float*>(mk->sinks):nullptr;
    const uint32_t* sel=mk?reinterpret_cast<const uint32_t*>(mk->sel):nullptr;
    const uint32_t ratio=(mk&&mk->ratio)?mk->ratio:1u;
    float m=sinks?sinks[h]:-INFINITY,l=sinks?1.0f:0.0f;
    for(uint32_t t=vmm::window_start(f.context_tokens,mk?mk->window:0u);t<f.context_tokens;++t) {
        if(sel){const uint32_t b=t/ratio;if(((sel[b>>5]>>(b&31u))&1u)==0u)continue;}
        const uint32_t p=t/f.page_tokens,pt=t%f.page_tokens;
        if(p>=f.page_count)break;
        const uint32_t phys=table[p]; const uint64_t base=(static_cast<uint64_t>(phys)*groups+static_cast<uint64_t>(pt)*f.kv_heads*f.head_dim+static_cast<uint64_t>(kh)*f.head_dim);
        const auto* k=reinterpret_cast<const uint16_t*>(f.k_cache)+base;
        const auto* v=reinterpret_cast<const uint16_t*>(f.v_cache)+base;
        float d=0; for(uint32_t g=0;g<ng;++g){uint32_t i=g*64u+lane;if(i<f.head_dim)d=fmaf(q[i],f16(k[i]),d);}
        d=wave_sum(d)*f.scale;
        const float mn=fmaxf(m,d), alpha=isinf(m)?0.0f:__expf(m-mn), beta=__expf(d-mn);
        l=l*alpha+beta;m=mn;
        for(uint32_t g=0;g<ng;++g){uint32_t i=g*64u+lane;if(i<f.head_dim)acc[g]=fmaf(beta,f16(v[i]),acc[g]*alpha);}
    }
    const uint64_t out=static_cast<uint64_t>(h)*f.head_dim;
    for(uint32_t g=0;g<ng;++g){uint32_t i=g*64u+lane;if(i<f.head_dim)reinterpret_cast<float*>(f.out)[out+i]=l>0?acc[g]/l:0.0f;}
    if(lane==0&&f.lse)reinterpret_cast<float*>(f.lse)[h]=l>0?m+__logf(l):-INFINITY;
}

// Parallel 256-thread LDS Router Top-K (SigmoidRouter + bias and Softmax), 4.03 KB LDS (keeps 4 WGs/CU):
// Evaluates sigmoid/logits across all 256 threads in parallel, then runs k parallel wave+LDS argmax reductions with
// deterministic tie-breaking (smaller expert id wins), bit-identical to the serial reference (300x faster on E=256/512).
__device__ __attribute__((noinline)) void dep_prune_topk(uint32_t* out_ids, float* out_w, uint32_t k, uint32_t dep_byte) {
    const float thresh = out_w[0] * (static_cast<float>(dep_byte) * (1.0f / 255.0f));
    float orig_sum = 0.0f, kept_sum = 0.0f;
    for (uint32_t j = 0u; j < k; ++j) {
        orig_sum += out_w[j];
        if (j > 0u && out_w[j] < thresh) { out_w[j] = 0.0f; out_ids[j] = 0xffffffffu; }
        else kept_sum += out_w[j];
    }
    if (kept_sum > 0.0f && kept_sum < orig_sum) {
        const float renorm = orig_sum / kept_sum;
        for (uint32_t j = 0u; j < k; ++j) out_w[j] *= renorm;
    }
}
__device__ __attribute__((noinline)) void router_topk(const VjVmOpDesc& op, uint32_t tid) {
    if (blockIdx.x >= op.rows) return;
    const auto* logits = reinterpret_cast<const float*>(op.ptr0);
    auto* ids = reinterpret_cast<uint32_t*>(op.ptr1);
    auto* weights = reinterpret_cast<float*>(op.ptr2);
    const uint32_t experts = op.cols, k = min(op.aux0, experts);
    const bool sig = (op.flags & SigmoidRouter) != 0u;
    const float* bias = sig ? reinterpret_cast<const float*>(op.ptr3) : nullptr;
    __shared__ float s_cv[64];
    __shared__ uint32_t s_ci[64];
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    for (uint32_t t = blockIdx.x; t < op.rows; t += gridDim.x) {
        const float* row = logits + static_cast<uint64_t>(t) * experts;
        uint32_t* out_ids = ids + static_cast<uint64_t>(t) * k;
        float* out_w = weights + static_cast<uint64_t>(t) * k;
        if (experts == 1u && k == 1u) {
            if (tid == 0u) {
                out_ids[0] = 0u;
                float w0 = sig ? vegajet::vmmath::router_sigmoid(row[0]) : 1.0f;
                if (sig && op.eps != 0.0f && op.eps != 1.0f) w0 *= op.eps;
                out_w[0] = w0;
            }
            continue;
        }
        if (experts <= 512u && k <= 16u) {
            const uint32_t e0 = wave * 128u + lane;
            const uint32_t e1 = e0 + 64u;
            float v0 = -INFINITY, v1 = -INFINITY;
            if (e0 < experts) {
                const float z = row[e0];
                v0 = sig ? (vegajet::vmmath::router_sigmoid(z) + (bias ? bias[e0] : 0.0f)) : z;
            }
            if (e1 < experts) {
                const float z = row[e1];
                v1 = sig ? (vegajet::vmmath::router_sigmoid(z) + (bias ? bias[e1] : 0.0f)) : z;
            }
            #pragma unroll 1
            for (uint32_t j = 0u; j < k; ++j) {
                float bv = v0;
                uint32_t bi = e0;
                if (v1 > bv) { bv = v1; bi = e1; }
                #pragma unroll
                for (uint32_t off = 32u; off > 0u; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 64);
                    const uint32_t oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) { s_cv[wave * k + j] = bv; s_ci[wave * k + j] = bi; }
                if (bi == e0) v0 = -INFINITY;
                else if (bi == e1) v1 = -INFINITY;
            }
            __syncthreads();
            if (wave == 0u) {
                const uint32_t total_c = 4u * k;
                float cv = (lane < total_c) ? s_cv[lane] : -INFINITY;
                uint32_t ci = (lane < total_c) ? s_ci[lane] : 0xffffffffu;
                float mx = -INFINITY;
                #pragma unroll 1
                for (uint32_t j = 0u; j < k; ++j) {
                    float bv = cv;
                    uint32_t bi = ci;
                    #pragma unroll
                    for (uint32_t off = 32u; off > 0u; off >>= 1) {
                        const float ov = __shfl_xor(bv, off, 64);
                        const uint32_t oi = __shfl_xor(bi, off, 64);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) {
                        if (j == 0u) mx = bv;
                        out_ids[j] = bi;
                    }
                    if (ci == bi) cv = -INFINITY;
                }
                if (lane == 0u) {
                    if (sig) {
                        float sum = 0.0f;
                        for (uint32_t j = 0u; j < k; ++j) {
                            const float p = vegajet::vmmath::router_sigmoid(row[out_ids[j]]);
                            out_w[j] = p;
                            sum += p;
                        }
                        if (op.flags & RouterNorm) {
                            const float d = sum < vegajet::vmmath::kRouterNormClamp ? vegajet::vmmath::kRouterNormClamp : sum;
                            for (uint32_t j = 0u; j < k; ++j) out_w[j] /= d;
                        }
                        if (op.eps != 0.0f && op.eps != 1.0f)
                            for (uint32_t j = 0u; j < k; ++j) out_w[j] *= op.eps;
                    } else {
                        float denom = 0.0f;
                        for (uint32_t j = 0u; j < k; ++j) {
                            const float ev = __expf(row[out_ids[j]] - mx);
                            out_w[j] = ev;
                            denom += ev;
                        }
                        for (uint32_t j = 0u; j < k; ++j) out_w[j] /= denom;
                    }
                }
            }
            if (op.rows > 1u) __syncthreads();
        }
    }
}

// SiLU/GELU gate*up followed by independent symmetric signed Q8 blocks.
// One 32-column block of a producer output. A warp owns the block, one column per lane (sub = column in the block),
// and the scale comes from a warp reduction with lane 0 storing it. Default layout: signed int8 at q[i] and the FP32
// scale at sc[b]. Flag::Sub4Activation: signed int4 codes two per byte at q[b*16 + c/2], low nibble first, plus the
// float2{scale, scale * sum(codes)} pair at sc[2b] -- exactly what GemvQ3Dot8 / GemvQ2Dot8 read, so no repack op is
// needed between the producer and the GEMV. The padded tail of a partial block contributes code 0, so such a plane
// must be zeroed once before the first launch (cols a multiple of 32 needs nothing).
// Not inlined: three producers call it, and one shared body keeps every kernel inside its code budget.
__device__ __attribute__((noinline)) void quant_block(bool s4,uint32_t b,uint32_t i,uint32_t cols,float v,
                                                     int8_t* q,float* sc,uint32_t sub,float scale_mul){
    const float mx=warp32_max(fabsf(v));
    if(!s4){
        const float d=mx*(1.0f/127.0f)*scale_mul,id=mx>0.0f?127.0f/mx:0.0f;
        if(i<cols)q[i]=static_cast<int8_t>(max(-127,min(127,__float2int_rn(v*id))));
        if(sub==0u)sc[b]=d;
        return;
    }
    const float d=mx*(1.0f/7.0f)*scale_mul,id=mx>0.0f?7.0f/mx:0.0f;
    int32_t code=0;
    if(i<cols)code=max(-8,min(7,__float2int_rn(v*id)));
    // The odd lane of a byte hands its code to the even lane, which writes the whole byte: a byte write per lane pair
    // avoids read-modify-write races between neighbouring columns.
    const uint32_t odd=__shfl_down(static_cast<uint32_t>(code)&0xFu,1u,32u);
    float sum=static_cast<float>(code);
    sum+=__shfl_xor(sum,16,32u);sum+=__shfl_xor(sum,8,32u);sum+=__shfl_xor(sum,4,32u);
    sum+=__shfl_xor(sum,2,32u);sum+=__shfl_xor(sum,1,32u);
    if((sub&1u)==0u)
        q[static_cast<uint64_t>(b)*16u+(sub>>1)]=static_cast<int8_t>((static_cast<uint32_t>(code)&0xFu)|(odd<<4));
    if(sub==0u){sc[2u*b]=d;sc[2u*b+1u]=d*sum;}
}
__device__ void act_mul_q8(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid) {
    const auto* gate=reinterpret_cast<const float*>(op.ptr0);const auto* up=reinterpret_cast<const float*>(op.ptr1);
    auto* q=reinterpret_cast<int8_t*>(op.ptr2);auto* ds=reinterpret_cast<float*>(op.ptr3);
    const uint32_t nb=(op.cols+31u)/32u, sub=tid&31u;
    const bool s4=(op.flags&Sub4Activation)!=0u;
    for(uint32_t b=wg*8u+(tid>>5);b<nb;b+=nwg*8u) {
        const uint32_t i=b*32u+sub;float v=0;
        if(i<op.cols){float g=gate[i],u=up[i];if(op.flags&SwigluClamp){g=fminf(g,op.eps);u=fmaxf(-op.eps,fminf(u,op.eps));}
            float act=(op.flags&GeGluActivation)?(0.5f*g*(1.0f+tanhf(0.7978845608f*(g+0.044715f*g*g*g)))):(g/(1.0f+__expf(-g)));
            // SiluClampPost (bailingmoe3, llama.cpp): min(silu(g), L) * clamp(u, -L, L), L = op.eps
            if(op.flags&SiluClampPost){act=fminf(act,op.eps);u=fmaxf(-op.eps,fminf(u,op.eps));}
            v=act*u;}
        quant_block(s4,b,i,op.cols,v,q,ds,sub);
    }
}

// Expert-combine: ptr0 expert output [token,top_k,hidden], ptr1 optional FP32 shared-expert output [token,hidden]
// added to the sum (0 = none), ptr2 routing weights, ptr3 output.
__device__ __attribute__((noinline)) void moe_combine(const VjVmOpDesc& op,uint32_t tid) {
    const auto* x=reinterpret_cast<const float*>(op.ptr0);const auto* w=reinterpret_cast<const float*>(op.ptr2);auto* y=reinterpret_cast<float*>(op.ptr3);
    const auto* sh=reinterpret_cast<const float*>(op.ptr1);
    const uint32_t hidden=op.cols,k=op.aux0;
    for(uint32_t i=blockIdx.x*kThreads+tid;i<op.rows*hidden;i+=gridDim.x*kThreads){uint32_t t=i/hidden,d=i%hidden;float a=sh?sh[i]:0.0f;
        for(uint32_t j=0;j<k;++j)a=fmaf(w[static_cast<uint64_t>(t)*k+j],x[(static_cast<uint64_t>(t)*k+j)*hidden+d],a);y[i]=a;}
}

__device__ __forceinline__ void unknown(uint32_t* status,uint32_t tid) { if(tid==0&&status)atomicOr(status,1u); }

// Shared by the attention block (so a GQA / MLA / GDN layer is one launch) and the aux block.
__device__ __attribute__((noinline)) void kv_store(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status){
const auto& s=*reinterpret_cast<const KvStoreDesc*>(op.ptr0);
            vegajet::vmmath::KvSlots sl;
            if(s.page_tokens&&s.position/s.page_tokens<s.pages&&
               vegajet::vmmath::kv_slots(s,reinterpret_cast<const unsigned*>(s.page_table)[s.position/s.page_tokens],&sl)){
                const bool f32=(op.flags&F32KvInput)!=0u;
                if(op.flags&F32Cache){  // FP32 planes: the indexer's [value | gate] rows
                    for(uint64_t i=uint64_t(wg)*blockDim.x+tid;i<sl.k_width;i+=uint64_t(nwg)*blockDim.x)
                        reinterpret_cast<float*>(s.k_cache)[sl.k_base+i]=reinterpret_cast<const float*>(s.k)[i];
                    for(uint64_t i=uint64_t(wg)*blockDim.x+tid;i<sl.v_width;i+=uint64_t(nwg)*blockDim.x)
                        reinterpret_cast<float*>(s.v_cache)[sl.v_base+i]=reinterpret_cast<const float*>(s.v)[i];
                    return;
                }
                for(uint64_t i=uint64_t(wg)*blockDim.x+tid;i<sl.k_width;i+=uint64_t(nwg)*blockDim.x)
                    reinterpret_cast<uint16_t*>(s.k_cache)[sl.k_base+i]=f32?__half_as_ushort(__float2half_rn(reinterpret_cast<const float*>(s.k)[i])):reinterpret_cast<const uint16_t*>(s.k)[i];
                for(uint64_t i=uint64_t(wg)*blockDim.x+tid;i<sl.v_width;i+=uint64_t(nwg)*blockDim.x)
                    reinterpret_cast<uint16_t*>(s.v_cache)[sl.v_base+i]=f32?__half_as_ushort(__float2half_rn(reinterpret_cast<const float*>(s.v)[i])):reinterpret_cast<const uint16_t*>(s.v)[i];
            }else unknown(status,tid);
}
// Absorbed MLA attention (latency-optimised, same math as the serial online-softmax kernel).
// Each 512-token chunk is split into: phase 1, the four physical waves each score a different token in parallel
// (one token per wave, all rank/rotary loads issued without the old per-load branch on the cache type, no barrier
// per token); phase 2, the online softmax over the chunk scores with no per-token barrier, accumulating the two
// weighted-latent elements each thread owns in registers. The value projection is unchanged.
// Limits refused through status bit 0 (fail closed, never truncated): rank % 64 == 0 and <= 512, rot_dim even
// and <= 64.
__device__ __forceinline__ float lat_word(uint64_t row, uint32_t boff, uint32_t sh, uint32_t hv) {
    using GU32 = const uint32_t __attribute__((address_space(1)))*;
    const uint32_t w = *reinterpret_cast<GU32>(row + boff);
    const float hf = f16(static_cast<uint16_t>(w >> sh));
    return hv != 0u ? hf : __uint_as_float(w);
}
__device__ __forceinline__ uint32_t lat_uni32(uint32_t x) { return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(x))); }
__device__ __forceinline__ uint64_t lat_uni64(uint64_t x) {
    return (static_cast<uint64_t>(lat_uni32(static_cast<uint32_t>(x >> 32))) << 32) | lat_uni32(static_cast<uint32_t>(x));
}
__device__ __forceinline__ uint64_t lat_v64(uint64_t x) { asm volatile("" : "+v"(x)); return x; }
__device__ __forceinline__ uint32_t lat_v32(uint32_t x) { asm volatile("" : "+v"(x)); return x; }
// Deterministic 7-WG Split-KV handoff (GFX906 ISA law): producers write partials with global_store_dword ... glc slc,
// drain with s_waitcnt vmcnt(0)/lgkmcnt(0), threadfence, then release a per-head barrier; the consumer phase
// executes buffer_wbinvl1 after the barrier before reading the partials in fixed split order.
using LatGPF = const float __attribute__((address_space(1)))*;
__device__ __forceinline__ void lat_st_u32_glc_slc(uint64_t p, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off glc slc" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void lat_st_f32_glc_slc(uint64_t p, float v) {
    lat_st_u32_glc_slc(p, __float_as_uint(v));
}
__device__ __forceinline__ uint32_t lat_ld_u32_glc_slc(uint64_t p) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n" : "=&v"(v) : "v"(p) : "memory");
    return v;
}
// Outlined value up-projection (fits in the callee-saved-free VGPR pool -> 0 B scratch, and leaves
// vj_vm_mla_block under the 24 KiB .text ceiling with the Split-KV attention inlined).
__device__ __attribute__((noinline)) void latent_value_proj(
    const VjVmOpDesc& op, uint32_t wgnh, uint32_t tid, float* s_at) {
    using GPFS = float __attribute__((address_space(1)))*;
    using GPF = const float __attribute__((address_space(1)))*;
    using GB8 = const uint8_t __attribute__((address_space(1)))*;
    const uint32_t wg = wgnh & 0xffu, nwg = (wgnh >> 8) & 0xffu, h = wgnh >> 16;
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    float* s_lat = s_at;
    float* s_lv = s_at + 512u;
    const LatentDesc& a0 = *reinterpret_cast<const LatentDesc __attribute__((address_space(4)))*>(lat_uni64(op.ptr0));
    const uint32_t rank_g = a0.rank, heads_g = a0.heads;
            uint32_t pseed;
            asm volatile("s_mov_b32 %0, 0" : "=s"(pseed));
            const LatentDesc* ap = reinterpret_cast<const LatentDesc*>(op.ptr0 + static_cast<uint64_t>(pseed));
            const uint32_t rank = rank_g + pseed;
            const uint32_t out_dim = ap->output_dim + pseed;
            const bool vq8_p = (op.aux0 + pseed) == 8u;
            const uint32_t wph = (heads_g > 0u && nwg >= heads_g) ? (nwg / heads_g) : 1u;
            const uint32_t sub_wg = wph > 1u ? (wg % wph) : 0u;
            const GB8 proj = reinterpret_cast<GB8>(ap->value_proj);
            uint32_t* s_lq = reinterpret_cast<uint32_t*>(s_lv);
            float* s_ld = s_lv + 128u;
            const bool vq8_512 = vq8_p && (rank == 512u);
            if (vq8_512) {
                if (tid < 128u) {
                    const uint32_t b32 = tid >> 3, s8 = tid & 7u;
                    const float4 v = reinterpret_cast<const float4*>(s_lat)[tid];
                    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    mx = fmaxf(mx, __shfl_xor(mx, 4, 64));
                    mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
                    mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
                    const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
                    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * id)))) & 0xffu;
                    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * id)))) & 0xffu;
                    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * id)))) & 0xffu;
                    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * id)))) & 0xffu;
                    s_lq[tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    if (s8 == 0u) s_ld[b32] = mx * (1.0f / 127.0f);
                }
                __syncthreads();
            }
            const uint32_t d_stride = wph * 4u;
            const uint64_t row_bytes = vq8_p ? static_cast<uint64_t>(rank >> 5) * 34u : static_cast<uint64_t>(rank) * 4u;
            for (uint32_t d = sub_wg * 4u + wave; d < out_dim; d += d_stride) {
                const uint64_t j = static_cast<uint64_t>(h) * out_dim + d;
                const GB8 pj = proj + j * row_bytes;
                float acc = 0.0f;
                if (vq8_512) {
                    using GU16 = const uint16_t __attribute__((address_space(1)))*;
                    const uint32_t blk = lane >> 2, sub4 = lane & 3u;
                    const GU16 bp = reinterpret_cast<GU16>(pj + blk * 34u);
                    const float wd = f16(bp[0]);
                    const uint32_t w0 = static_cast<uint32_t>(bp[1u + sub4 * 4u]) | (static_cast<uint32_t>(bp[2u + sub4 * 4u]) << 16);
                    const uint32_t w1 = static_cast<uint32_t>(bp[3u + sub4 * 4u]) | (static_cast<uint32_t>(bp[4u + sub4 * 4u]) << 16);
                    int32_t idot = dot4(w0, s_lq[blk * 8u + sub4 * 2u], 0);
                    idot = dot4(w1, s_lq[blk * 8u + sub4 * 2u + 1u], idot);
                    acc = (wd * s_ld[blk]) * static_cast<float>(idot);
                } else if (vq8_p) {
                    using GI8 = const int8_t __attribute__((address_space(1)))*;
                    using GU16 = const uint16_t __attribute__((address_space(1)))*;
                    #pragma unroll 1
                    for (uint32_t k = lane; k < rank; k += 64u) {
                        const GB8 b = pj + (k >> 5) * 34u;
                        const float v = static_cast<float>(reinterpret_cast<GI8>(b)[2u + (k & 31u)]) * f16(*reinterpret_cast<GU16>(b));
                        acc = fmaf(v, s_lat[k], acc);
                    }
                } else {
                    const GPF pjf = reinterpret_cast<GPF>(pj);
                    #pragma unroll 1
                    for (uint32_t k = lane; k < rank; k += 64u) acc = fmaf(pjf[k], s_lat[k], acc);
                }
                acc = wave_sum(acc);
                if (lane == 0u) reinterpret_cast<GPFS>(ap->out)[j] = acc;
            }
            __syncthreads();
}
template <bool kAllowSplit>
__device__ __attribute__((always_inline)) void latent_attention(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid, uint32_t* status) {
    using GPFS = float __attribute__((address_space(1)))*;
    using GPF = const float __attribute__((address_space(1)))*;
    using GU32 = const uint32_t __attribute__((address_space(1)))*;
    using GB8 = const uint8_t __attribute__((address_space(1)))*;
    const uint32_t flags_u = lat_uni32(op.flags);
    const bool h16 = (flags_u & F16LatentCache) != 0u;
    const bool vq8 = op.aux0 == 8u;
    uint32_t rank_g, heads_g;
    {
        const uint64_t d = lat_uni64(op.ptr0);
        const LatentDesc& a = *reinterpret_cast<const LatentDesc __attribute__((address_space(4)))*>(d);
        rank_g = a.rank;
        heads_g = a.heads;
        if (rank_g > 512u || (rank_g & 63u) != 0u || a.rot_dim > 64u || (a.rot_dim & 1u) != 0u ||
            (op.aux0 != 0u && (!vq8 || (rank_g & 31u) != 0u))) {
            unknown(status, tid);
            return;
        }
    }
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    __shared__ float s_at[1024];
    float* s_lat = s_at;
    float* s_lv = s_at + 512u;
    const uint32_t wph0 = (heads_g > 0u && nwg >= heads_g) ? (nwg / heads_g) : 1u;
    if (wg >= (wph0 > 1u ? heads_g * wph0 : nwg)) return;
    uint32_t h = wph0 > 1u ? (wg / wph0) : wg;
    for (;;) {
        {
            const uint64_t d = lat_uni64(op.ptr0);
            const LatentDesc& a = *reinterpret_cast<const LatentDesc __attribute__((address_space(4)))*>(d);
            const uint32_t rank = rank_g, rot = lat_v32(a.rot_dim);
            const uint32_t tokens = lat_v32(a.tokens);
            const float scale = __uint_as_float(lat_v32(__float_as_uint(a.scale)));
            const GPF qh = reinterpret_cast<GPF>(lat_v64(a.query)) + static_cast<uint64_t>(h) * rank;
            const GPF rqh = reinterpret_cast<GPF>(lat_v64(a.rot_query)) + static_cast<uint64_t>(h) * rot;
            const uint64_t rot_key_va = lat_v64(a.rot_key);
            const auto* mk = reinterpret_cast<const AttnMaskDesc*>(lat_v64(op.ptr1));
            const GPF sinks = mk ? reinterpret_cast<GPF>(lat_v64(mk->sinks)) : nullptr;
            const GU32 sel = mk ? reinterpret_cast<GU32>(lat_v64(mk->sel)) : nullptr;
            const uint32_t ratio = (mk && mk->ratio) ? mk->ratio : 1u;
            const uint32_t t0 = vmm::window_start(tokens, mk ? mk->window : 0u);
            const uint32_t h_v = lat_v32(h), wph_v = lat_v32(wph0);
            const bool split_kv = kAllowSplit && (op.ptr2 != 0ull) && (wph_v > 1u);
            uint32_t tok_lo = t0, tok_hi = tokens;
            const uint32_t nt = tokens > t0 ? (tokens - t0) : 0u;
            if constexpr (kAllowSplit) {
                if (split_kv) {
                    const uint32_t sp = wg % wph_v;
                    tok_lo = t0 + static_cast<uint32_t>((static_cast<uint64_t>(nt) * sp) / wph_v);
                    tok_hi = t0 + static_cast<uint32_t>((static_cast<uint64_t>(nt) * (sp + 1u)) / wph_v);
                }
            }
            for (uint32_t k = tid; k < 512u; k += kThreads) s_lat[k] = k < rank ? qh[k] : 0.0f;
            const float qr = (rot != 0u && lane < rot) ? rqh[lane] : 0.0f;
            __syncthreads();
            const uint32_t esh = h16 ? 1u : 2u;
            const uint32_t row_b = rank << esh, rot_b = rot << esh;
            uint32_t hv = h16 ? 1u : 0u, vds = h16 ? 128u : 256u;
            asm volatile("" : "+v"(hv), "+v"(vds));
            const uint32_t vo = h16 ? ((lane >> 1) << 2) : (lane << 2);
            const uint32_t sh = (lane & 1u) << 4;
            const uint32_t vor = lane < rot ? vo : 0u;
            const uint32_t o0 = vo + vds * ((wave * 64u < rank) ? wave : 0u);
            const uint32_t o1 = vo + vds * ((wave * 64u + 256u < rank) ? (wave + 4u) : 0u);
            const bool split_p = split_kv;
            float mx = split_p ? -INFINITY : (sinks ? sinks[h] : -INFINITY);
            float den = split_p ? 0.0f : (sinks ? 1.0f : 0.0f);
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint32_t c0 = tok_lo; c0 < tok_hi; c0 += 512u) {
                const uint32_t c1 = min(tok_hi, c0 + 512u);
                #pragma unroll 1
                for (uint32_t t = c0 + wave; t < c1; t += 4u) {
                    if (sel) {
                        const uint32_t b = t / ratio;
                        if (((sel[b >> 5] >> (b & 31u)) & 1u) == 0u) {
                            if (lane == 0u) s_lv[t - c0] = -INFINITY;
                            continue;
                        }
                    }
                    const uint64_t lrow = a.latent + static_cast<uint64_t>(t) * row_b;
                    const uint64_t rrow = rot ? rot_key_va + static_cast<uint64_t>(t) * rot_b : lrow;
                    float sc = 0.0f;
                    #pragma unroll 1
                    for (uint32_t w = 0; w < 4u; ++w) {
                        const uint32_t cw0 = (w * 64u < rank) ? w : 0u;
                        const uint32_t cw1 = (w * 64u + 256u < rank) ? (w + 4u) : 0u;
                        sc = fmaf(s_lat[w * 64u + lane], lat_word(lrow, vo + vds * cw0, sh, hv), sc);
                        sc = fmaf(s_lat[w * 64u + 256u + lane], lat_word(lrow, vo + vds * cw1, sh, hv), sc);
                    }
                    sc = fmaf(qr, lat_word(rrow, vor, sh, hv), sc);
                    const float total = wave_sum(sc);
                    if (lane == 0u) s_lv[t - c0] = total;
                }
                __syncthreads();
                #pragma unroll 1
                for (uint32_t t = c0; t < c1; ++t) {
                    const uint64_t lrow = a.latent + static_cast<uint64_t>(t) * row_b;
                    const float l0 = lat_word(lrow, o0, sh, hv);
                    const float l1 = lat_word(lrow, o1, sh, hv);
                    const float sum = s_lv[t - c0];
                    if (sum != -INFINITY) {
                        const float score = sum * scale;
                        const float next = fmaxf(mx, score);
                        const float keep = isinf(mx) ? 0.0f : __expf(mx - next);
                        const float w = __expf(score - next);
                        den = den * keep + w;
                        mx = next;
                        acc0 = fmaf(w, l0, acc0 * keep);
                        acc1 = fmaf(w, l1, acc1 * keep);
                    }
                }
                __syncthreads();
            }
            float out0, out1;
            if constexpr (kAllowSplit) {
                if (split_kv) {
                    // MlaSplitScore: publish this split's unnormalised partials with glc slc, drain, fence.
                    constexpr uint64_t kSlotBytes = 528ull * 4ull;
                    const uint64_t ws_va = lat_v64(static_cast<uint64_t>(op.ptr2));
                    const uint64_t slot = ws_va + static_cast<uint64_t>(wg) * kSlotBytes;
                    lat_st_f32_glc_slc(slot + static_cast<uint64_t>(tid) * 4ull, acc0);
                    lat_st_f32_glc_slc(slot + static_cast<uint64_t>(tid + 256u) * 4ull, acc1);
                    if (tid == 0u) {
                        lat_st_f32_glc_slc(slot + 512ull * 4ull, mx);
                        lat_st_f32_glc_slc(slot + 513ull * 4ull, den);
                    }
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
                    __syncthreads();
                    // Per-head barrier on isolated 128 B slots (counter at +0, toggling sense at +64).
                    const uint64_t hbar = ws_va + 240ull * kSlotBytes + static_cast<uint64_t>(h_v) * 128ull;
                    if (tid == 0u) {
                        __threadfence();
                        const uint32_t old_sense = lat_ld_u32_glc_slc(hbar + 64ull);
                        using LGPU32 = uint32_t __attribute__((address_space(1)))*;
                        LGPU32 hb = reinterpret_cast<LGPU32>(hbar);
                        const uint32_t arrived = __atomic_fetch_add(&hb[0], 1u, __ATOMIC_RELAXED) + 1u;
                        if (arrived == wph_v) {
                            lat_st_u32_glc_slc(hbar, 0u);
                            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
                            __threadfence();
                            lat_st_u32_glc_slc(hbar + 64ull, old_sense ^ 1u);
                        } else {
                            const uint64_t t0s = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
                            for (uint32_t spin = 0u;; ++spin) {
                                if (lat_ld_u32_glc_slc(hbar + 64ull) != old_sense) break;
                                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0s) >= kSpinTimeoutTicks ||
                                    vegajet::vmar::ar_spin_abort(status, spin)) {
                                    unknown(status, tid);
                                    break;
                                }
                                __builtin_amdgcn_s_sleep(1);
                            }
                        }
                    }
                    __syncthreads();
                    asm volatile("buffer_wbinvl1" ::: "memory");
                    __syncthreads();
                    // MlaSplitMerge: fixed split order 0..wph0-1, identical across every WG of the head.
                    const LatGPF hb_f = reinterpret_cast<LatGPF>(ws_va + static_cast<uint64_t>(h_v) * static_cast<uint64_t>(wph_v) * kSlotBytes);
                    const float sink = sinks ? sinks[h_v] : -INFINITY;
                    float M = sink;
                    for (uint32_t sp = 0u; sp < wph_v; ++sp) M = fmaxf(M, hb_f[static_cast<uint64_t>(sp) * 528ull + 512ull]);
                    float den_tot = 0.0f; out0 = 0.0f; out1 = 0.0f;
                    if (sinks && M != -INFINITY) den_tot = __expf(sink - M);
                    for (uint32_t sp = 0u; sp < wph_v; ++sp) {
                        const uint64_t off = static_cast<uint64_t>(sp) * 528ull;
                        const float ms = hb_f[off + 512ull];
                        if (ms == -INFINITY) continue;
                        const float w = __expf(ms - M);
                        den_tot = fmaf(hb_f[off + 513ull], w, den_tot);
                        out0 = fmaf(hb_f[off + static_cast<uint64_t>(tid)], w, out0);
                        out1 = fmaf(hb_f[off + static_cast<uint64_t>(tid + 256u)], w, out1);
                    }
                    const float inv = den_tot > 0.0f ? (1.0f / den_tot) : 0.0f;
                    out0 *= inv; out1 *= inv;
                } else {
                    const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
                    out0 = acc0 * inv_den; out1 = acc1 * inv_den;
                }
            } else {
                const float inv_den = den > 0.0f ? (1.0f / den) : 0.0f;
                out0 = acc0 * inv_den; out1 = acc1 * inv_den;
            }
            if (tid < rank) s_lat[tid] = out0;
            if (tid + 256u < rank) s_lat[tid + 256u] = out1;
            __syncthreads();
        }
        latent_value_proj(op, (wg & 0xffu) | ((nwg & 0xffu) << 8) | (h << 16), tid, s_at);
        if (nwg >= heads_g) break;
        h += nwg;
        if (h >= heads_g) break;
    }
}
__device__ void gated_delta(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
const auto& s=*reinterpret_cast<const DeltaDesc*>(op.ptr0);
            const auto* q=reinterpret_cast<const float*>(s.q);const auto* k=reinterpret_cast<const float*>(s.k);const auto* v=reinterpret_cast<const float*>(s.v);
            const auto* gates=reinterpret_cast<const float*>(s.gates);auto* state=reinterpret_cast<float*>(s.state);
            for(uint64_t c=uint64_t(wg)*blockDim.x+tid;c<s.value_dim;c+=uint64_t(nwg)*blockDim.x){float pred=0,sum=0;
                for(unsigned i=0;i<s.key_dim;++i)pred=fmaf(state[uint64_t(i)*s.value_dim+c],k[i],pred);
                float delta=gates[1]*(v[c]-gates[0]*pred);
                for(unsigned i=0;i<s.key_dim;++i){auto& x=state[uint64_t(i)*s.value_dim+c];x=fmaf(k[i],delta,gates[0]*x);sum=fmaf(x,q[i],sum);}reinterpret_cast<float*>(s.out)[c]=sum;}
}


// ---- model-family ops (opcodes 24..37). Per-element arithmetic lives in vj_vm_math.hpp, shared with the CPU oracle
// (tests/test_vm_ops.cpp); these wrappers only distribute work and do the reductions.
__device__ __forceinline__ float block_sum(float v,uint32_t tid){
    __shared__ float part[kThreads/64u];
    v=wave_sum(v); __syncthreads(); if((tid&63u)==0u)part[tid>>6]=v; __syncthreads();
    float s=0.0f; for(uint32_t i=0;i<kThreads/64u;++i)s+=part[i]; return s;
}
__device__ void hc_norm(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto* x=reinterpret_cast<const float*>(op.ptr0); const auto* g=reinterpret_cast<const float*>(op.ptr1);
    auto* o=reinterpret_cast<float*>(op.ptr2); const uint32_t R=op.rows,C=op.cols;
    if(op.flags&HcFlat){
        // w29 s4(c): ONE statistic per token over the whole flattened stream. Workgroup 0 alone reduces it and writes the
        // (n-element, 80 KB for a 4 x 5120 mHC stream) normalised copy; the other workgroups do nothing here and meet it
        // at the next GridBarrier. Before, every workgroup that owned an output slice re-read the full stream (80 x 80 KB of
        // L2 traffic for a 20,480-element statistic). Same per-thread accumulation order as before: bit-identical result.
        if(wg!=0u)return;
        const uint64_t n=uint64_t(R)*C;
        float ss=0.0f;
        for(uint64_t i=tid;i<n;i+=kThreads)ss=fmaf(x[i],x[i],ss);
        const float inv=vmm::rms_inv(block_sum(ss,tid),static_cast<uint32_t>(n),op.eps);
        for(uint64_t i=tid;i<n;i+=kThreads)o[i]=x[i]*inv;
        return;
    }
    auto* q=(op.flags&CanonicalQ8_1)?reinterpret_cast<int8_t*>(op.ptr3):nullptr; auto* sc=reinterpret_cast<float*>(op.ptr4);
    const uint32_t nb=(C+31u)/32u, sub=tid&31u, hw=tid>>5;
    for(uint32_t r=wg;r<R;r+=nwg){
        const uint64_t base=uint64_t(r)*C; float ss=0.0f;
        for(uint32_t i=tid;i<C;i+=kThreads)ss=fmaf(x[base+i],x[base+i],ss);
        const float inv=vmm::rms_inv(block_sum(ss,tid),C,op.eps);
        #pragma unroll 1
        for(uint32_t b=hw;b<nb;b+=8u){
            const uint32_t c=b*32u+sub;
            const float v=(c<C)?x[base+c]*inv*g[base+c]:0.0f;
            if(o&&c<C)o[base+c]=v;
            if(q)quant_block(false,b,c,C,v,q+base,sc+static_cast<uint64_t>(r)*nb,sub);
        }
    }
}
__device__ __attribute__((noinline)) void hc_post_op(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const uint32_t hc=op.rows,d=op.cols; const bool ind=(op.flags&HcIndependent)!=0u;
    const uint64_t stride=uint64_t(nwg)*kThreads,first=uint64_t(wg)*kThreads+tid;
    if (uint64_t(wg) * kThreads >= uint64_t(hc) * d) return;
    auto* r=reinterpret_cast<float*>(op.ptr0); const auto* out=reinterpret_cast<const float*>(op.ptr1);
    const auto* g=reinterpret_cast<const float*>(op.ptr2);
    const auto* base=reinterpret_cast<const float*>(op.ptr3); const auto* sc=reinterpret_cast<const float*>(op.ptr4);
    const float mag=__uint_as_float(op.aux0);
    if (hc <= 8u) {
        if (uint64_t(wg) * kThreads >= d) return;
        __shared__ float ws[8];
        if (tid < hc)
            ws[tid] = ind ? vmm::hc_post_weight_independent(g, base, sc, hc, tid, mag, op.eps)
                          : vmm::hc_post_weight_gated(g, hc, tid);
        // Wave zero computes the original rms_f32 reduction once per WG. Preserve
        // every lane result and publish it alongside the HC coefficients.
        __shared__ float inverse[64];
        // The binder proves both source vectors stay disjoint from the updated streams.
        const bool norm = op.opcode != HcPost;
        const float *x = out, *add = nullptr, *gamma = nullptr;
        if (norm) {
            const auto& in = *reinterpret_cast<const PostNormInputs*>(op.ptr1);
            x = reinterpret_cast<const float*>(in.x);
            add = reinterpret_cast<const float*>(in.add);
            gamma = reinterpret_cast<const float*>(in.gamma);
            if (tid < 64u) {
                float ss = 0.0f;
                for (uint32_t i = tid; i < d; i += 64u) {
                    const float v = add ? x[i] + add[i] : x[i];
                    ss = fmaf(v, v, ss);
                }
                inverse[tid] = rsqrtf(wave_sum(ss) / d + in.eps);
            }
        }
        __syncthreads();
        const float inv = norm ? inverse[tid & 63u] : 1.0f;
        for (uint64_t col = first; col < d; col += stride) {
            const float v = add ? x[col] + add[col] : x[col];
            const float ov = norm ? v * inv * gamma[col] : v;
            for (uint32_t c = 0u; c < hc; ++c) {
                const uint64_t idx = uint64_t(c) * d + col;
                r[idx] = fmaf(ov, ws[c], r[idx]);
            }
        }
    } else {
        for(uint64_t i=first;i<uint64_t(hc)*d;i+=stride){
            const uint32_t c=static_cast<uint32_t>(i/d);
            const float w=ind?vmm::hc_post_weight_independent(g,base,sc,hc,c,mag,op.eps):vmm::hc_post_weight_gated(g,hc,c);
            r[i]=fmaf(out[i%d],w,r[i]);
        }
    }
}
__device__ __attribute__((noinline)) void hc_reduce_ind(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const uint32_t hc=op.rows,d=op.cols,nb=(d+31u)/32u,sub=tid&31u,hw=tid>>5;
    if(wg*8u>=nb)return;
    const auto* x=reinterpret_cast<const float*>(op.ptr0); const auto* g=reinterpret_cast<const float*>(op.ptr1);
    auto* y=reinterpret_cast<float*>(op.ptr2);
    const auto* base=reinterpret_cast<const float*>(op.ptr3); const auto* sc=reinterpret_cast<const float*>(op.ptr4);
    __shared__ float pc[8];
    if(tid<hc)pc[tid]=vmm::hc_pre_coeff(g,base,sc,tid,op.eps);
    __syncthreads();
    for(uint32_t b=wg*8u+hw;b<nb;b+=nwg*8u){
        const uint32_t col=b*32u+sub;
        if(col<d&&y){
            float s=0.0f;
            for(uint32_t c=0u;c<hc;++c)s+=x[uint64_t(c)*d+col]*pc[c];
            y[col]=s;
        }
    }
}
__device__ void hc_elementwise(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const uint32_t hc=op.rows,d=op.cols; const bool ind=(op.flags&HcIndependent)!=0u;
    const uint32_t sub=tid&31u, hw=tid>>5;
    if(op.opcode==HcActScale){
        const auto* x=reinterpret_cast<const float*>(op.ptr0); auto* y=reinterpret_cast<float*>(op.ptr1);
        auto* q=(op.flags&CanonicalQ8_1)?reinterpret_cast<int8_t*>(op.ptr2):nullptr; auto* sc=reinterpret_cast<float*>(op.ptr3);
        const uint32_t nb=(op.cols+31u)/32u;
        for(uint32_t b=wg*8u+hw;b<nb;b+=nwg*8u){
            const uint32_t c=b*32u+sub;
            const float v=(c<op.cols)?vmm::hc_act_scale(x[c],op.aux0):0.0f;
            if(y&&c<op.cols)y[c]=v;
            if(q)quant_block(false,b,c,op.cols,v,q,sc,sub);
        }
    }else if(op.opcode==HcReduce){
        if(ind&&hc<=8u){hc_reduce_ind(op,wg,nwg,tid);return;}
        const auto* x=reinterpret_cast<const float*>(op.ptr0); const auto* g=reinterpret_cast<const float*>(op.ptr1);
        auto* y=reinterpret_cast<float*>(op.ptr2);
        const auto* base=reinterpret_cast<const float*>(op.ptr3); const auto* sc=reinterpret_cast<const float*>(op.ptr4);
        const bool fq=!ind&&((op.flags&CanonicalQ8_1)!=0u);
        const uint32_t nb=(d+31u)/32u;
        #pragma unroll 1
        for(uint32_t b=wg*8u+hw;b<nb;b+=nwg*8u){
            const uint32_t c=b*32u+sub;
            const float v=(c<d)?(ind?vmm::hc_weighted_sum(x,g,base,sc,hc,d,c,op.eps):vmm::hc_gated_mean(x,g,hc,d,c)):0.0f;
            if(y&&c<d)y[c]=v;
            if(fq)quant_block(false,b,c,d,v,reinterpret_cast<int8_t*>(op.ptr3),reinterpret_cast<float*>(op.ptr4),sub);
        }
    }else{
        hc_post_op(op,wg,nwg,tid);
    }
}
__device__ void gdn_conv(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto* x=reinterpret_cast<const float*>(op.ptr0); const auto* w=reinterpret_cast<const float*>(op.ptr1);
    auto* st=reinterpret_cast<float*>(op.ptr2); auto* o=reinterpret_cast<float*>(op.ptr3); const uint32_t K=op.cols;
    for(uint64_t c=uint64_t(wg)*kThreads+tid;c<op.rows;c+=uint64_t(nwg)*kThreads){
        float* s=st+c*(K-1u); const float xv=x[c];
        o[c]=vmm::gdn_conv_channel(s,w+c*K,xv,K); vmm::gdn_conv_shift(s,xv,K);
    }
}
// Coalesced Split-V Wave64 GDN delta recurrence: 1 Wave64 per (v-head, dv) row -> 4 rows/WG across all 240 WGs.
// Loads state[h, j, 0..dk-1] ONCE (100% coalesced across 64 lanes), updates in registers, stores ONCE.
__device__ void gdn_delta(const VjVmOpDesc& op, uint32_t wg, uint32_t nwg, uint32_t tid) {
    const auto& g = *reinterpret_cast<const GdnDesc*>(op.ptr0);
    const auto* conv = reinterpret_cast<const float*>(g.conv);
    const auto* alpha = reinterpret_cast<const float*>(g.alpha);
    const auto* beta_raw = reinterpret_cast<const float*>(g.beta);
    const auto* dt_bias = reinterpret_cast<const float*>(g.dt_bias);
    const auto* a_arr = reinterpret_cast<const float*>(g.a);
    auto* state = reinterpret_cast<float*>(g.state);
    auto* out = reinterpret_cast<float*>(g.out);
    const uint32_t lane = tid & 63u, wave = tid >> 6;
    const uint32_t total = g.nv * g.dv;
    if (g.dk <= 128u) {
        const float out_scale = 1.0f / sqrtf(static_cast<float>(g.dv));
        for (uint32_t e = wg * 4u + wave; e < total; e += nwg * 4u) {
            const uint32_t h = e / g.dv, j = e % g.dv, kh = h % g.nk;
            const float* q_ptr = conv + static_cast<uint64_t>(kh) * g.dk;
            const float* k_ptr = conv + static_cast<uint64_t>(g.nk) * g.dk + static_cast<uint64_t>(kh) * g.dk;
            const float v = conv[2ull * g.nk * g.dk + static_cast<uint64_t>(h) * g.dv + j];
            const float gv = __expf(vmm::softplus(alpha[h] + dt_bias[h]) * a_arr[h]);
            const float bv = vmm::sigmoid(beta_raw[h]);
            float* s_ptr = state + (static_cast<uint64_t>(h) * g.dv + j) * g.dk;
            const bool v0 = lane < g.dk, v1 = (lane + 64u) < g.dk;
            const float q0 = v0 ? q_ptr[lane] : 0.0f, q1 = v1 ? q_ptr[lane + 64u] : 0.0f;
            const float k0 = v0 ? k_ptr[lane] : 0.0f, k1 = v1 ? k_ptr[lane + 64u] : 0.0f;
            const float q_inv = vmm::l2_inv(wave_sum(fmaf(q0, q0, q1 * q1)), g.eps);
            const float k_inv = vmm::l2_inv(wave_sum(fmaf(k0, k0, k1 * k1)), g.eps);
            float s0 = v0 ? s_ptr[lane] * gv : 0.0f;
            float s1 = v1 ? s_ptr[lane + 64u] * gv : 0.0f;
            const float pred = wave_sum(fmaf(s0, k0 * k_inv, s1 * (k1 * k_inv)));
            const float delta = (v - pred) * bv;
            if (v0) { s0 = fmaf(k0 * k_inv, delta, s0); s_ptr[lane] = s0; }
            if (v1) { s1 = fmaf(k1 * k_inv, delta, s1); s_ptr[lane + 64u] = s1; }
            const float o = wave_sum(fmaf(s0, q0 * q_inv, s1 * (q1 * q_inv))) * out_scale;
            if (lane == 0u) out[e] = o;
        }
        return;
    }
    for (uint64_t e = uint64_t(wg) * kThreads + tid; e < uint64_t(g.nv) * g.dv; e += uint64_t(nwg) * kThreads) {
        const uint32_t h = static_cast<uint32_t>(e / g.dv), j = static_cast<uint32_t>(e % g.dv), kh = h % g.nk;
        float qs = 0.0f, ks = 0.0f;
        for (uint32_t i = 0; i < g.dk; ++i) {
            const float q = conv[uint64_t(kh) * g.dk + i], k = conv[uint64_t(g.nk) * g.dk + uint64_t(kh) * g.dk + i];
            qs = fmaf(q, q, qs); ks = fmaf(k, k, ks);
        }
        out[e] = vmm::gdn_column(conv, alpha, beta_raw, dt_bias, a_arr, state, g.nk, g.nv, g.dk, g.dv, h, j,
                                 vmm::l2_inv(qs, g.eps), vmm::l2_inv(ks, g.eps));
    }
}
// kRowGate: GateRowBroadcast (bailingmoe3 MLA, GateOnly) -- one gate per row (= head): element c reads z[c / cols].
// Only vj_vm_mla_block instantiates it, so every other block kernel keeps its code (and its 24 KiB headroom).
template<bool kRowGate=false>
__device__ void gated_norm(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    asm volatile("" : "+v"(tid), "+s"(wg), "+s"(nwg));
    const auto* x=reinterpret_cast<const float*>(op.ptr0); const auto* w=reinterpret_cast<const float*>(op.ptr1);
    const auto* z=reinterpret_cast<const float*>(op.ptr2);
    const uint32_t C=op.cols, sub=tid&31u, hw=tid>>5;
    const bool fq=(op.flags&CanonicalQ8_1)!=0u;
    if(op.flags&GateOnly){
        const uint32_t total=op.rows*C, nb=(total+31u)/32u;
        #pragma unroll 1
        for(uint32_t b=wg*8u+hw;b<nb;b+=nwg*8u){
            const uint32_t c=b*32u+sub;
            const uint32_t zi=(kRowGate&&(op.flags&GateRowBroadcast))?c/C:c;
            const float v=(c<total)?x[c]*vmm::sigmoid(z[zi]):0.0f;
            if(fq)quant_block(false,b,c,total,v,reinterpret_cast<int8_t*>(op.ptr3),reinterpret_cast<float*>(op.ptr4),sub);
            else if(c<total)reinterpret_cast<float*>(op.ptr3)[c]=v;
        }
        return;
    }
    const uint32_t nb=(C+31u)/32u;
    for(uint32_t r=wg;r<op.rows;r+=nwg){
        const uint64_t base=uint64_t(r)*C; float ss=0.0f;
        for(uint32_t i=tid;i<C;i+=kThreads)ss=fmaf(x[base+i],x[base+i],ss);
        const float inv=vmm::rms_inv(block_sum(ss,tid),C,op.eps);
        #pragma unroll 1
        for(uint32_t b=hw;b<nb;b+=8u){
            const uint32_t c=b*32u+sub;
            const bool collapse = (w == nullptr && fq);
            float v = 0.0f;
            if (c < C) {
                const float g = z[base+c];
                const float gv = (op.flags&SiluGate) ? (g / (1.0f + __expf(-g))) : (1.0f / (1.0f + __expf(-g)));
                v = collapse ? (x[base+c] * gv) : (x[base+c] * inv * (w ? w[c] : 1.0f) * gv);
            }
            if(fq)quant_block(false,b,c,C,v,reinterpret_cast<int8_t*>(op.ptr3)+base,reinterpret_cast<float*>(op.ptr4)+static_cast<uint64_t>(r)*nb,sub,collapse ? inv : 1.0f);
            else if(c<C)reinterpret_cast<float*>(op.ptr3)[base+c]=v;
        }
    }
}
// noinline: MLA-only, once per layer; outlining it (1.5 KB) is what leaves vj_vm_mla_block room for GemvQ4A8.
__device__ __attribute__((noinline)) void mla_absorb(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    struct Q8Block { uint16_t d; int8_t qs[32]; };
    const auto* q=reinterpret_cast<const float*>(op.ptr0); auto* o=reinterpret_cast<float*>(op.ptr2);
    const bool h16=(op.flags&F16Weights)!=0u;
    const bool q8=(op.ptr3!=0u);
    const auto* w32=(h16||q8)?nullptr:reinterpret_cast<const float*>(op.ptr1);
    const auto* w16=h16?reinterpret_cast<const uint16_t*>(op.ptr1):nullptr;
    const auto w8=reinterpret_cast<const Q8Block __attribute__((address_space(1)))*>(op.ptr3);
    const uint32_t nope=op.aux0&0xffffu,stride=op.aux0>>16,blocks=nope>>5;
    const uint32_t sub=tid&31u,hw=tid>>5;
    const uint64_t total=uint64_t(op.rows)*op.cols;
    for(uint64_t e=uint64_t(wg)*8u+hw;e<total;e+=uint64_t(nwg)*8u){
        const uint32_t h=static_cast<uint32_t>(e/op.cols);
        const uint64_t qb=uint64_t(h)*stride;
        float s=0.0f;
        if(q8){
            const auto qg=reinterpret_cast<const float __attribute__((address_space(1)))*>(op.ptr0);
            const auto wr=w8+e*blocks;
            for(uint32_t b=0;b<blocks;++b){
                const float wv=static_cast<float>(wr[b].qs[sub])*f16(wr[b].d);
                s=fmaf(wv,qg[qb+b*32u+sub],s);
            }
        }else{
            const uint64_t row=e*nope;
            for(uint32_t n=sub;n<nope;n+=32u){
                const float wv=h16?f16(w16[row+n]):w32[row+n];
                s=fmaf(wv,q[qb+n],s);
            }
        }
        s=warp32_sum(s);
        if(sub==0u)o[e]=s;
    }
}
__device__ void indexer_score(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& x=*reinterpret_cast<const IndexerDesc*>(op.ptr0);
    const auto* q=reinterpret_cast<const float*>(x.q); const auto* k=reinterpret_cast<const float*>(x.keys);
    const auto* w=reinterpret_cast<const float*>(x.weights); auto* sc=reinterpret_cast<float*>(x.scores);
    for(uint64_t b=uint64_t(wg)*kThreads+tid;b<x.blocks;b+=uint64_t(nwg)*kThreads)sc[b]=vmm::indexer_score(q,k+b*x.dim,w,x.heads,x.dim,x.scale);
}
// One workgroup: the keep-th largest 64-bit (score, index) key T by bisection, then sel = {key >= T} plus the tail.
__device__ void indexer_topk(const VjVmOpDesc& op,uint32_t wg,uint32_t tid){
    if(wg!=0u)return;
    const auto& x=*reinterpret_cast<const IndexerDesc*>(op.ptr0);
    const auto* sc=reinterpret_cast<const float*>(x.scores); auto* sel=reinterpret_cast<uint32_t*>(x.sel);
    const uint32_t complete=x.tail&&x.blocks?x.blocks-1u:x.blocks, words=(x.blocks+31u)/32u;
    for(uint32_t i=tid;i<words;i+=kThreads)sel[i]=0u;
    __syncthreads();
    uint64_t thr=0u;
    if(x.keep<complete){
        uint64_t lo=0u,hi=~0ull; // invariant: count(key >= lo) >= keep, count(key >= hi + 1) < keep
        while(lo<hi){
            const uint64_t mid=lo+(hi-lo)/2u+1u; float cnt=0.0f;
            for(uint32_t b=tid;b<complete;b+=kThreads)cnt+=vmm::topk_key(sc[b],b)>=mid?1.0f:0.0f;
            if(block_sum(cnt,tid)>=static_cast<float>(x.keep))lo=mid;else hi=mid-1u;
        }
        thr=lo;
    }
    for(uint32_t b=tid;b<complete;b+=kThreads)if(x.keep>=complete||vmm::topk_key(sc[b],b)>=thr)atomicOr(&sel[b>>5],1u<<(b&31u));
    if(tid==0u&&x.tail&&x.blocks)atomicOr(&sel[(x.blocks-1u)>>5],1u<<((x.blocks-1u)&31u));
}
// KPool: the mean of the `ratio` raw keys of block `block`, written to keys[block]. The RMS norm and the partial
// RoPE at position block * ratio follow as a QkNormRopeKv op on that row (ptr4 = rot_dim), as in the reference
// (pool, then norm, then rotate).
__device__ void kpool(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& x=*reinterpret_cast<const IndexerDesc*>(op.ptr0);
    const auto* raw=reinterpret_cast<const float*>(x.raw_keys); auto* out=reinterpret_cast<float*>(x.keys)+uint64_t(x.block)*x.dim;
    const uint64_t t0=uint64_t(x.block)*x.ratio;
    for(uint32_t i=wg*kThreads+tid;i<x.dim;i+=nwg*kThreads){float s=0.0f;for(uint32_t r=0;r<x.ratio;++r)s+=raw[(t0+r)*x.dim+i];out[i]=s/static_cast<float>(x.ratio);}
}
// KPoolGate (hy_v4_flash): gated-softmax pool of block `block` from the packed [value | gate] cache.
__device__ void kpool_gate(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& x=*reinterpret_cast<const IndexerDesc*>(op.ptr0);
    const auto* raw=reinterpret_cast<const float*>(x.raw_keys); const auto* ape=reinterpret_cast<const float*>(op.ptr1);
    auto* out=reinterpret_cast<float*>(x.keys)+uint64_t(x.block)*x.dim;
    const uint64_t first=uint64_t(x.block)*x.ratio;
    for(uint32_t c=wg*kThreads+tid;c<x.dim;c+=nwg*kThreads)out[c]=vmm::kpool_gate_channel(raw,ape,x.dim,x.ratio,first,c);
}
// Engram (hy_v4_flash): row norm, per-stream gate, masked delta. One workgroup per row / stream.
__device__ void engram_rows(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& e=*reinterpret_cast<const EngramDesc*>(op.ptr0);
    const auto* r=reinterpret_cast<const float*>(e.rows); const auto* ln=reinterpret_cast<const float*>(e.lookup_norm);
    const auto* v=reinterpret_cast<const float*>(e.valid); auto* o=reinterpret_cast<float*>(e.normed);
    for(uint32_t col=wg;col<e.n_cols;col+=nwg){
        const uint64_t b=uint64_t(col)*e.head_dim; float ss=0.0f;
        for(uint32_t i=tid;i<e.head_dim;i+=kThreads)ss=fmaf(r[b+i],r[b+i],ss);
        const float inv=vmm::rms_inv(block_sum(ss,tid),e.head_dim,e.eps);
        for(uint32_t i=tid;i<e.head_dim;i+=kThreads)o[b+i]=r[b+i]*inv*ln[b+i]*v[col];
    }
}
__device__ void engram_gate_op(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& e=*reinterpret_cast<const EngramDesc*>(op.ptr0);
    const auto* x=reinterpret_cast<const float*>(e.x); const auto* kv=reinterpret_cast<const float*>(e.kv);
    const auto* kb=reinterpret_cast<const float*>(e.kv_b); const auto* g=reinterpret_cast<const float*>(e.gate_w);
    auto* gate=reinterpret_cast<float*>(e.gate); const uint32_t d=e.d;
    for(uint32_t c=wg;c<=e.hc;c+=nwg){
        if(c==e.hc){  // any = step(sum valid)
            const auto* v=reinterpret_cast<const float*>(e.valid); float s=0.0f;
            for(uint32_t i=tid;i<e.n_cols;i+=kThreads)s+=v[i];
            const float t=block_sum(s,tid); if(tid==0u)gate[e.hc]=t>0.0f?1.0f:0.0f; continue;
        }
        const uint64_t b=uint64_t(c)*d; float xx=0.0f,kk=0.0f;
        for(uint32_t i=tid;i<d;i+=kThreads){const float k=kv[b+i]+kb[b+i];xx=fmaf(x[b+i],x[b+i],xx);kk=fmaf(k,k,kk);}
        const float rx=vmm::rms_inv(block_sum(xx,tid),d,e.eps),rk=vmm::rms_inv(block_sum(kk,tid),d,e.eps);
        float dot=0.0f;
        for(uint32_t i=tid;i<d;i+=kThreads)dot+=(x[b+i]*rx)*((kv[b+i]+kb[b+i])*rk)*g[b+i];
        const float s=block_sum(dot,tid)*(1.0f/sqrtf(static_cast<float>(d)));
        if(tid==0u)gate[c]=vmm::engram_gate(s);
    }
}
__device__ void engram_delta(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto& e=*reinterpret_cast<const EngramDesc*>(op.ptr0);
    auto* x=reinterpret_cast<float*>(e.x); const auto* kv=reinterpret_cast<const float*>(e.kv)+uint64_t(e.hc)*e.d;
    const auto* kb=reinterpret_cast<const float*>(e.kv_b)+uint64_t(e.hc)*e.d;
    const auto* pg=reinterpret_cast<const float*>(e.pre_gamma); const auto* hs=reinterpret_cast<const float*>(e.hc_scale);
    const auto* gate=reinterpret_cast<const float*>(e.gate); const uint32_t d=e.d;
    float vv=0.0f;
    for(uint32_t i=tid;i<d;i+=kThreads){const float v=kv[i]+kb[i];vv=fmaf(v,v,vv);}
    const float rv=vmm::rms_inv(block_sum(vv,tid),d,e.eps),any=gate[e.hc];
    for(uint64_t j=uint64_t(wg)*kThreads+tid;j<uint64_t(e.hc)*d;j+=uint64_t(nwg)*kThreads){
        const uint32_t c=static_cast<uint32_t>(j/d),i=static_cast<uint32_t>(j%d);
        x[j]+=(((kv[i]+kb[i])*rv)*pg[i]*(gate[c]+hs[j]))*any;
    }
}
__device__ void ple_gate(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto* key=reinterpret_cast<const float*>(op.ptr0); const auto* hid=reinterpret_cast<const float*>(op.ptr1);
    const auto* val=reinterpret_cast<const float*>(op.ptr2); const auto* nw=reinterpret_cast<const float*>(op.ptr3);
    auto* o=reinterpret_cast<float*>(op.ptr4); const uint32_t hc=op.rows,d=op.cols;
    for(uint32_t c=wg;c<hc;c+=nwg){
        const uint64_t b=uint64_t(c)*d; float kk=0.0f,qq=0.0f,kq=0.0f;
        for(uint32_t i=tid;i<d;i+=kThreads){const float k=key[b+i],q=hid[b+i];kk=fmaf(k,k,kk);qq=fmaf(q,q,qq);kq=fmaf(k*nw[b+i],q*nw[uint64_t(hc)*d+b+i],kq);}
        const float ik=vmm::rms_inv(block_sum(kk,tid),d,op.eps),iq=vmm::rms_inv(block_sum(qq,tid),d,op.eps);
        const float gate=vmm::ple_gate(block_sum(kq,tid)*ik*iq,d);
        for(uint32_t i=tid;i<d;i+=kThreads)o[b+i]=val[i]*gate;
    }
}
__device__ __attribute__((noinline)) void ple_conv(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    const auto* xn=reinterpret_cast<const float*>(op.ptr0); const auto* w=reinterpret_cast<const float*>(op.ptr1);
    auto* hist=reinterpret_cast<float*>(op.ptr2); const auto* gated=reinterpret_cast<const float*>(op.ptr3);
    auto* hid=reinterpret_cast<float*>(op.ptr4); const uint32_t K=op.cols,dil=op.aux0,H=(K-1u)*dil;
    for(uint64_t c=uint64_t(wg)*kThreads+tid;c<op.rows;c+=uint64_t(nwg)*kThreads){
        float* hh=hist+c*H; const float v=xn[c];
        hid[c]+=gated[c]+vmm::silu(vmm::ple_conv_channel(hh,w+c*K,v,K,dil)); vmm::ple_conv_shift(hh,v,K,dil);
    }
}
// One wave per row; lanes stride the columns and decode their weight straight from the VJ_IQ_PACKED planes. The
// format is a template parameter so each instantiation carries only its own decoder.
template<uint32_t T> __device__ void gemv_iq_t(const IqGemvDesc& g,uint32_t wg,uint32_t nwg,uint32_t tid){
    vmm::IqBlocks B; B.plane[vmm::kScale]=reinterpret_cast<const uint8_t*>(g.scale_plane);
    B.plane[vmm::kSign]=reinterpret_cast<const uint8_t*>(g.sign_plane); B.plane[vmm::kIndex]=reinterpret_cast<const uint8_t*>(g.index_plane);
    B.type=T; vmm::iq_dims(T,B.D);
    const auto* x=reinterpret_cast<const float*>(g.x); auto* y=reinterpret_cast<float*>(g.y);
    const uint32_t lane=tid&63u,E=T==20u?32u:(T==42u?64u:256u);
    for(uint32_t r=wg*4u+(tid>>6);r<g.rows;r+=nwg*4u){
        const uint64_t first=uint64_t(r)*(g.cols/E); float acc=0.0f;
        for(uint32_t k=lane;k<g.cols;k+=64u)acc=fmaf(vmm::iq_weight(B,T,first+k/E,k%E),x[k],acc);
        acc=wave_sum(acc); if(lane==0u)y[r]=acc;
    }
}
__device__ void gemv_iq_packed(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status){
    const auto& g=*reinterpret_cast<const IqGemvDesc*>(op.ptr0);
    vmm::IqDims D;
    if(!vmm::iq_dims(g.type,D)||g.cols%D.block_elems!=0u){unknown(status,tid);return;}
    // Expert-indexed GemvIqPacked would put four rebased planes and six decoder instantiations together, which the
    // compiler answers with 52 B of scratch; the gate requires 0 B, so this kernel refuses the flag instead of
    // silently running the dense GEMV (the routed IQ FFN keeps one dense IQ op per expert).
    if(op.flags&ExpertIndexed){unknown(status,tid);return;}
    switch(g.type){
        case 16u: gemv_iq_t<16u>(g,wg,nwg,tid); break;
        case 18u: gemv_iq_t<18u>(g,wg,nwg,tid); break;
        case 20u: gemv_iq_t<20u>(g,wg,nwg,tid); break;
        case 22u: gemv_iq_t<22u>(g,wg,nwg,tid); break;
        case 23u: gemv_iq_t<23u>(g,wg,nwg,tid); break;
        default:  gemv_iq_t<42u>(g,wg,nwg,tid); break;
    }
}
// VJ_Q3_DOT8 / VJ_Q2_DOT8 GEMV (docs/specs/VJQ_SUB4.md; same layout and arithmetic as ops/kernels/vj_sub4_dot8.hip).
__device__ __forceinline__ uint32_t s4_compact(uint32_t a,uint32_t b){
    a&=0x0f0f0f0fu; b&=0x0f0f0f0fu; a=(a|(a>>4))&0x00ff00ffu; b=(b|(b>>4))&0x00ff00ffu;
    return ((a|(a>>8))&65535u)|((b|(b>>8))<<16);
}
__device__ __forceinline__ uint32_t s4_merge(uint32_t m,uint32_t low){return (m&0x44444444u)|low;}
template<int Bits> __device__ __forceinline__ int s4_dot(uint4 w,uint4 a){
    uint32_t p=w.x&0x33333333u,q=(w.x>>2)&0x33333333u,r=w.y&0x33333333u,s=(w.y>>2)&0x33333333u;
    if constexpr(Bits==3){p=s4_merge(w.z<<2,p);q=s4_merge(w.z<<1,q);r=s4_merge(w.z,r);s=s4_merge(w.z>>1,s);}
    int v=dot8(p,s4_compact(a.x,a.y)); v=dot8(q,s4_compact(a.x>>4,a.y>>4),v);
    v=dot8(r,s4_compact(a.z,a.w),v); return dot8(s,s4_compact(a.z>>4,a.w>>4),v);
}
// Weights stream through untyped MUBUF buffer_load_dwordx4 (row base in an SGPR resource, only the byte offset per
// lane in a VGPR, no LDS) in a two-stage register pipeline: the loads of step i+1 are issued before step i is
// consumed and s_waitcnt vmcnt(4) waits only for the older group (each step issues 4 loads: weights, activations,
// metadata, scales). The block loop of row r starts at (r & 15) * 64 blocks (k_start stagger), so the waves of one
// launch begin on different DRAM channels instead of all hitting block 0. Q3 rows are 12 B per 32 weights, so the
// x4 load reads the next block's first word too; that word is ignored (as in vj_sub4_dot8.hip, guard words cover
// the last block).
using vrsrc_t = uint32_t __attribute__((ext_vector_type(4)));
// The base is wave-uniform (one row per wave); readfirstlane moves it into SGPRs as the resource requires.
__device__ __forceinline__ vrsrc_t vm_rsrc(uint64_t base){
    const uint32_t lo=__builtin_amdgcn_readfirstlane(uint32_t(base)),hi=__builtin_amdgcn_readfirstlane(uint32_t(base>>32));
    return vrsrc_t{lo,hi,0x7fffffffu,0x00027000u};
}
template<int Bits> __device__ __forceinline__ void sub4_issue(vrsrc_t wr,vrsrc_t ar,vrsrc_t mr,vrsrc_t dr,uint32_t b,uint4& w,uint4& a,uint32_t& m,float2& x){
    using v4=uint32_t __attribute__((ext_vector_type(4))); using v2=uint32_t __attribute__((ext_vector_type(2)));
    v4 wv,av; uint32_t mv; v2 xv;
    asm volatile("buffer_load_dwordx4 %0, %4, %5, 0 offen\n"
                 "buffer_load_dwordx4 %1, %6, %7, 0 offen\n"
                 "buffer_load_dword %2, %8, %9, 0 offen\n"
                 "buffer_load_dwordx2 %3, %10, %11, 0 offen"
                 : "=&v"(wv),"=&v"(av),"=&v"(mv),"=&v"(xv)
                 : "v"(b*Bits*4u),"s"(wr),"v"(b*16u),"s"(ar),"v"((b/2u)*4u),"s"(mr),"v"(b*8u),"s"(dr) : "memory");
    w=make_uint4(wv[0],wv[1],wv[2],wv[3]); a=make_uint4(av[0],av[1],av[2],av[3]); m=mv; x=make_float2(__uint_as_float(xv[0]),__uint_as_float(xv[1]));
}
// Expert-indexed form of the sub-4-bit GEMV: half-wave64 (32 lanes/row, 8 rows/WG) with flat (expert, row)
// across all 240 WGs, coalesced 128-bit loads, k_start TCC stagger, and 2-stage register prefetch.
template<int Bits> __device__ void gemv_sub4(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status){
    const bool ex=(op.flags&ExpertIndexed)!=0u,split=ex&&(op.flags&ExpertSplitAct)!=0u;
    const auto* e=reinterpret_cast<const VjExpertGemvDesc*>(op.ptr3);
    const uint32_t sub=tid&31u,hw=tid>>5,nb=op.cols/32u,k=ex?e->k:1u;
    const uint64_t wsz=ex?e->w_stride:1u,ssz=ex?e->s_stride:1u;
    if(ex&&!expert_ids_ok(*e,status,tid))return;
    const uint32_t total = k * op.rows;
    if (total == 0u || nb == 0u) return;
    const bool stream = (op.flags & (NonTemporalWeights | DynamicCacheBypass)) != 0;
    const uint32_t steps = (nb + 31u) >> 5;
    const uint64_t w_row_b = uint64_t(nb) * Bits * 4u;
    const uint64_t m_row_b = uint64_t(op.cols / 64u) * 4u;
    for(uint32_t gr=wg*8u+hw;gr<total;gr+=nwg*8u){
        const uint32_t j=ex?(gr/op.rows):0u, r=ex?(gr%op.rows):gr;
        const uint32_t id=ex?reinterpret_cast<const uint32_t*>(e->ids)[j]:0u;
        const uint8_t* ab=reinterpret_cast<const uint8_t*>(op.ptr2)+(split?uint64_t(j)*(op.cols/2u):0u);
        const float2* db=reinterpret_cast<const float2*>(ex?e->x_scales+(split?uint64_t(j)*nb*8u:0u):op.ptr3);
        const uint8_t* wb=reinterpret_cast<const uint8_t*>(op.ptr0+uint64_t(id)*wsz)+uint64_t(r)*w_row_b;
        const uint32_t* mb=reinterpret_cast<const uint32_t*>(op.ptr1+uint64_t(id)*ssz+uint64_t(r)*m_row_b);
        float* yb=reinterpret_cast<float*>(op.ptr4)+uint64_t(j)*op.rows;
        uint32_t cur = (r & 15u) % steps;
        float acc = 0.0f;
        uint32_t b0 = (cur << 5) + sub;
        if (++cur == steps) cur = 0u;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u), a0 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t m0 = 0u; float2 x0 = make_float2(0.0f, 0.0f);
        if (b0 < nb) {
            w0 = load_u32x4(wb + uint64_t(b0) * (Bits * 4u), stream);
            a0 = load_u32x4(ab + uint64_t(b0) * 16u, false);
            m0 = mb[b0 >> 1];
            x0 = db[b0];
        }
        #pragma unroll 1
        for (uint32_t s = 0u; s < steps; ++s) {
            const uint32_t b1 = (cur << 5) + sub;
            if (++cur == steps) cur = 0u;
            uint4 w1=make_uint4(0u,0u,0u,0u), a1=make_uint4(0u,0u,0u,0u);
            uint32_t m1=0u; float2 x1=make_float2(0.0f,0.0f);
            if(s+1u<steps && b1<nb){
                w1=load_u32x4(wb+uint64_t(b1)*(Bits*4u),stream);
                a1=load_u32x4(ab+uint64_t(b1)*16u,false);
                m1=mb[b1>>1];
                x1=db[b1];
            }
            if(b0<nb){
                const int v=s4_dot<Bits>(make_uint4(w0.x,w0.y,Bits==3?w0.z:0u,0u),a0);
                acc=fmaf(f16(m0&65535u),x0.x*static_cast<float>(v)-f16(m0>>16)*x0.y,acc);
            }
            w0=w1; a0=a1; m0=m1; x0=x1; b0=b1;
        }
        acc=warp32_sum(acc);
        if(sub==0u)yb[r]=acc;
    }
}
// Tile-pipelined push-only AllReduce (vj_vm_ar.hpp): each workgroup pushes its tiles to every card and posts the
// flags, then reduces each of its tiles in card order as soon as all cards' copies of it arrived. A peer that never
// arrives sets status bit 1 after the bounded wait instead of hanging.
__device__ __attribute__((noinline)) void ar_tiles_op(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status){
    const auto& d=*reinterpret_cast<const vegajet::vmar::ArTileDesc*>(op.ptr0);
    const uint32_t tiles=vegajet::vmar::ar_tiles(d);
    for(uint32_t t=wg;t<tiles;t+=nwg){
        vegajet::vmar::ar_push_tile(d,t,tid,kThreads); __syncthreads();
        if(tid==0u)vegajet::vmar::ar_post_flags(d,t);
    }
    __shared__ uint32_t ar_ok;
    for(uint32_t t=wg;t<tiles;t+=nwg){
        if(tid==0u)ar_ok=vegajet::vmar::ar_wait_tile(d,t,status)?1u:0u;
        __syncthreads();
        if(!ar_ok){if(tid==0u&&status)atomicOr(status,2u);return;}
        vegajet::vmar::ar_reduce_tile(d,t,tid,kThreads);
        __syncthreads();
    }
}
// Shared by every block kernel: the hyper-connection ops and the FP32 -> Q8 quantiser that feeds their GEMVs.
__device__ __forceinline__ bool hc_op(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid){
    if(op.opcode==RmsF32){rms_f32(op,wg,nwg,tid);return true;}
    if(op.opcode==HcNorm){hc_norm(op,wg,nwg,tid);return true;}
    if(op.opcode==HcActScale||op.opcode==HcReduce||op.opcode==HcPost){hc_elementwise(op,wg,nwg,tid);return true;}
    if(op.opcode==QuantizeF32){quantize_f32(op,wg,nwg,tid);return true;}
    return false;
}
__device__ __forceinline__ bool hc_ar_op(const VjVmOpDesc& op,uint32_t wg,uint32_t nwg,uint32_t tid,uint32_t* status){
    if(hc_op(op,wg,nwg,tid))return true;
    if(op.opcode==ArTile){ar_tiles_op(op,wg,nwg,tid,status);return true;}
    return false;
}

// Distributed 8-byte (max_val, global_vocab_idx) ReduceArgmax (Opcode::ReduceArgmax):
// wg == 0 reduces local logits -> ArgmaxPair, pushes 8 bytes to every peer's BAR0 mailbox, waits with
// s_memrealtime() timeout, and writes global winning token id into *out_next.
__device__ __attribute__((noinline)) void reduce_argmax_op(const VjVmOpDesc& op, uint32_t wg, uint32_t tid, uint32_t* status) {
    if (wg != 0u) return;
    const auto& d = *reinterpret_cast<const ArgmaxDesc*>(op.ptr0);
    const auto* logits = reinterpret_cast<const float*>(d.logits);
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < d.rows; i += kThreads) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && (d.row_offset + i) < best_i)) {
            best_v = v;
            best_i = d.row_offset + i;
        }
    }
    __shared__ float sv[kThreads];
    __shared__ uint32_t si[kThreads];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = kThreads >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            const float ov = sv[tid + s];
            const uint32_t oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (d.n <= 1u) {
            *reinterpret_cast<int32_t*>(d.out_next) = static_cast<int32_t>(si[0]);
            // Store local max logit in IoBlock::reserved[11] (byte +52 from IoBlock::next) for TP-sharded host max-reduce.
            reinterpret_cast<float*>(d.out_next)[13] = sv[0];
            return;
        }
        const uint32_t bank = (d.epoch & 1u) * d.n;
        const ArgmaxPair mine{sv[0], si[0]};
        for (uint32_t c = 0u; c < d.n; ++c) {
            auto* dst = reinterpret_cast<ArgmaxPair*>(d.peer_pair[c]) + bank + d.me;
            *dst = mine;
        }
        __threadfence_system();
        for (uint32_t c = 0u; c < d.n; ++c)
            __atomic_store_n(reinterpret_cast<uint32_t*>(d.peer_flag[c]) + d.me, d.epoch, __ATOMIC_RELEASE);
        const uint64_t t0 = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
        for (uint32_t c = 0u; c < d.n; ++c) {
            const uint32_t* f = reinterpret_cast<const uint32_t*>(d.peer_flag[d.me]) + c;
            for (uint32_t spin = 0u; static_cast<int32_t>(__atomic_load_n(f, __ATOMIC_ACQUIRE) - d.epoch) < 0; ++spin) {
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0) >= kSpinTimeoutTicks ||
                    vegajet::vmar::ar_spin_abort(status, spin)) {
                    vegajet::vmar::ar_note_timeout(status, vegajet::vmar::kSiteVmArgmax, c, d.epoch, __atomic_load_n(f, __ATOMIC_ACQUIRE));
                    return;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __threadfence_system();
        float gv = -3.402823466e+38f;
        uint32_t gi = 0u;
        const auto* rx = reinterpret_cast<const ArgmaxPair*>(d.peer_pair[d.me]) + bank;
        for (uint32_t c = 0u; c < d.n; ++c) {
            const ArgmaxPair p = rx[c];
            if (p.max_val > gv || (p.max_val == gv && p.global_vocab_idx < gi)) { gv = p.max_val; gi = p.global_vocab_idx; }
        }
        *reinterpret_cast<int32_t*>(d.out_next) = static_cast<int32_t>(gi);
    }
}

// In-kernel grid barrier (GridBarrier with ptr0 != 0): bounded s_memrealtime() timeout (kSpinTimeoutTicks = 2.0 s).
// Bit 31 of sense_flags (0x80000000u) requests buffer_wbinvl1 (only set on phases with in-place/aliased writes;
// disjoint non-aliased intra-launch scratch handoffs stay L1D-warm for weights/scales/Q8_1 activations).
constexpr uint32_t kStatusBarrierTimeout = 2u;
__device__ __forceinline__ bool grid_barrier(uint32_t* bar, uint32_t n_wgs, uint32_t sense_flags, uint32_t* status) {
    const bool flush_l1 = (sense_flags & 0x80000000u) != 0u;
    const uint32_t sense = sense_flags & 0x7fffffffu;
    __shared__ uint32_t timed_out;
    __syncthreads();
    if (threadIdx.x == 0u) {
        timed_out = 0u;
        __threadfence();
        const uint32_t arrived = atomicAdd(&bar[0], 1u) + 1u;
        if (arrived == n_wgs) {
            __atomic_store_n(&bar[0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&bar[16], sense, __ATOMIC_RELEASE);
        } else {
            const uint64_t t0 = static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
            for (uint32_t spin = 0u; __atomic_load_n(&bar[16], __ATOMIC_ACQUIRE) != sense; ++spin) {
                if ((static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t0) >= kSpinTimeoutTicks ||
                    vegajet::vmar::ar_spin_abort(status, spin)) {
                    timed_out = 1u;
                    vegajet::vmar::ar_note_timeout(status, vegajet::vmar::kSiteGridBarrier, 0u, sense,
                                                   __atomic_load_n(&bar[16], __ATOMIC_ACQUIRE));
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    // Surgical L1D coherency: launch entry flushes stale lines from prior launches/tokens; inside a launch,
    // only phases touching in-place or reused-offset scratch ranges (bit 31) need buffer_wbinvl1.
    if (flush_l1) asm volatile("buffer_wbinvl1" ::: "memory");
    return timed_out == 0u;
}
__constant__ ProfBucketLut kProfBucketLut = make_prof_bucket_lut();
// prof_bucket_focus via the table (one scalar byte load; opcodes past the 6-bit field count as Other)
__device__ __forceinline__ uint32_t prof_bucket(uint32_t opc, uint32_t cache_policy) {
    const uint32_t focus = (cache_policy >> kProfFocusShift) & kProfFocusMask;
    const uint32_t b = opc <= kProfFocusMask ? kProfBucketLut.b[opc] : 9u;
    return (focus != 0u && opc == focus) ? 9u : (focus != 0u && b == 9u) ? 5u : b;
}
// GridBarrier: ptr0 == 0 ends the launch (the host orders the next one, the original behaviour); ptr0 != 0 is
// an in-kernel barrier on that scratch line with aux0 as this barrier's sense value, so one launch can run every
// dependent op of a block. Returns true when the launch must end.
__device__ __forceinline__ bool barrier_op(const VjVmOpDesc& op, uint32_t sense_override, uint32_t* status) {
    if (op.ptr0 == 0u) { __syncthreads(); return true; }
    const uint32_t sf = (op.aux0 & 0x80000000u) | (sense_override ? sense_override : (op.aux0 & 0x7fffffffu));
    return !grid_barrier(reinterpret_cast<uint32_t*>(op.ptr0), gridDim.x, sf, status);
}
} // namespace

// Inter-workgroup visibility: either ordered launches (BarrierAfter / GridBarrier with ptr0 == 0) or, inside one
// persistent launch, GridBarrier with a scratch line (see barrier_op). One block kernel per mixer family keeps each
// kernel's register allocation to its own ops (the tiled ceiling is 64 VGPRs): attention (GQA / QSA), gated delta
// net, latent attention (MLA), FFN, and the single-op aux kernel.
// tid / wg / nwg are re-materialised through an empty volatile asm at the top of every op, so values derived from
// them (lane, wave, row bases) cannot be hoisted out of the program loop and stay live across every op: without this
// the hoisted invariants of all ops add up and the kernel spills to scratch at the 64-VGPR tiled ceiling.
#define VJ_VM_LOOP_BEGIN \
    const bool fast_mode = (cache_policy & 0x40000000u) != 0u; \
    const bool prof_mode = (cache_policy & 0x80000000u) != 0u; \
    const uint32_t tid0=threadIdx.x,wg0=blockIdx.x,nwg0=gridDim.x; \
    asm volatile("buffer_wbinvl1" ::: "memory"); \
    for(uint32_t pc=0;pc<num_ops;++pc){const VjVmOpDesc& op=program[pc]; \
        const uint64_t t_prof0 = (prof_mode && wg0==0u && tid0==0u) ? static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) : 0ull; \
        uint32_t tid=tid0,wg=wg0,nwg=nwg0; asm volatile("" : "+v"(tid), "+s"(wg), "+s"(nwg)); \
        if(op.opcode==GridBarrier){const bool stop=barrier_op(op,cache_policy&3u,status); \
            if(prof_mode && wg0==0u && tid0==0u && status) atomicAdd(&status[1u], static_cast<uint32_t>(static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t_prof0)); \
            if(stop)return;continue;} \
        if(op.opcode==ArResRmsQ8){if(wg==0)residual_rms_q8(op,tid);} \
        else if(hc_ar_op(op,wg,nwg,tid,status)){}
#define VJ_VM_LOOP_END \
        else unknown(status,tid); \
        __syncthreads(); \
        if(prof_mode && wg0==0u && tid0==0u && status) atomicAdd(&status[1u + prof_bucket(op.opcode, cache_policy)], static_cast<uint32_t>(static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime()) - t_prof0)); \
        if(op.flags&BarrierAfter)return; }

// Attention-family kernels come in a plain and a "+ sparse indexer" variant (same launch count: a layer uses the one
// its capabilities need), which keeps every kernel under the 24 KiB code ceiling.
#define VJ_VM_GQA_OPS \
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode); \
        else if(op.opcode==GemvF32||op.opcode==GemvQ4A8)gemv_f32(op,wg,nwg,tid,fast_mode); \
        else if(op.opcode==ReduceArgmax)reduce_argmax_op(op,wg,tid,status); \
        else if(op.opcode==QkNormRopeKv)qk_norm_rope(op,wg,nwg,tid,status); \
        else if(op.opcode==FlashDecodeGqa){const auto& f=*reinterpret_cast<const VjVmFlashDesc*>(op.ptr0);flash_gqa(f,reinterpret_cast<const AttnMaskDesc*>(op.ptr1),tid,status);} \
        else if(op.opcode==PagedKvStore)kv_store(op,wg,nwg,tid,status); \
        else if(op.opcode==GatedNorm)gated_norm(op,wg,nwg,tid);
#define VJ_VM_MLA_OPS \
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode); \
        else if(op.opcode==GemvF32||op.opcode==GemvQ4A8||op.opcode==GemvQ4Dot8)gemv_f32(op,wg,nwg,tid,fast_mode); \
        else if(op.opcode==QkNormRopeKv)qk_norm_rope(op,wg,nwg,tid,status); \
        else if(op.opcode==MlaAbsorb)mla_absorb(op,wg,nwg,tid); \
        else if(op.opcode==LatentAttention)latent_attention<true>(op,wg,nwg,tid,status); \
        else if(op.opcode==PagedKvStore)kv_store(op,wg,nwg,tid,status); \
        else if(op.opcode==GatedNorm)gated_norm<true>(op,wg,nwg,tid);
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_attn_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
    VJ_VM_GQA_OPS
    VJ_VM_LOOP_END
}
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_qsa_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
    VJ_VM_GQA_OPS
        else if(op.opcode==IndexerScore)indexer_score(op,wg,nwg,tid);
        else if(op.opcode==IndexerTopK)indexer_topk(op,wg,tid);
        else if(op.opcode==KPool)kpool(op,wg,nwg,tid);
    VJ_VM_LOOP_END
}
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_gdn_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode);
        else if(op.opcode==GdnConv)gdn_conv(op,wg,nwg,tid);
        else if(op.opcode==GdnDelta)gdn_delta(op,wg,nwg,tid);
        else if(op.opcode==GatedDelta)gated_delta(op,wg,nwg,tid);
        else if(op.opcode==GatedNorm)gated_norm(op,wg,nwg,tid);
        else if(op.opcode==PleGate)ple_gate(op,wg,nwg,tid);
        else if(op.opcode==PleConv)ple_conv(op,wg,nwg,tid);
    VJ_VM_LOOP_END
}
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_mla_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==PostNormHcPost||op.opcode==ResidualPostNormHcPost)hc_post_op(op,wg,nwg,tid);
    VJ_VM_MLA_OPS
    VJ_VM_LOOP_END
}
// Sparse-indexer selection as its own launch, ahead of the attention launch of a sparse MLA layer: the MLA kernel
// plus the indexer does not fit the 24 KiB code ceiling. One extra launch on those layers only.
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_index_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode);
        else if(op.opcode==GemvQ4Dot8)gemv_q4_dot8_dense(op,wg,nwg,tid);
        else if(op.opcode==QkNormRopeKv)qk_norm_rope(op,wg,nwg,tid,status);
        else if(op.opcode==IndexerScore)indexer_score(op,wg,nwg,tid);
        else if(op.opcode==IndexerTopK)indexer_topk(op,wg,tid);
        else if(op.opcode==KPool)kpool(op,wg,nwg,tid);
        else if(op.opcode==KPoolGate)kpool_gate(op,wg,nwg,tid);
    VJ_VM_LOOP_END
}
// Engram injection (hy_v4_flash) as its own launch ahead of the layer's mixer: row norm, the engram_kv GEMV, the
// per-stream gate and the masked delta into the hyper-connection streams.
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_engram_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode);
        else if(op.opcode==GemvQ4A8)gemv_f32(op,wg,nwg,tid,fast_mode);  // Genesis W4 engram_kv (VEGAJET_GENESIS_ENGRAM_W4)
        else if(op.opcode==EngramRows)engram_rows(op,wg,nwg,tid);
        else if(op.opcode==EngramGate)engram_gate_op(op,wg,nwg,tid);
        else if(op.opcode==EngramDelta)engram_delta(op,wg,nwg,tid);
    VJ_VM_LOOP_END
}
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_ffn_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==PostNormHcPost||op.opcode==ResidualPostNormHcPost)hc_post_op(op,wg,nwg,tid);
        // Routed experts (Flag::ExpertIndexed) are an FFN-only shape: the FFN GEMVs carry their own expert loop and
        // write y[j * rows + r], while the attention kernels keep the dense GEMV and their code size.
        else if(op.opcode==GemvQ4A8&&!(op.flags&ExpertIndexed))gemv_f32(op,wg,nwg,tid,fast_mode);  // dense W4 (Genesis)
        else if(op.opcode==GemvQ4A8||op.opcode==GemvQ4Dot8)gemv_q4(op,wg,nwg,tid,op.opcode==GemvQ4Dot8,status);
        else if(op.opcode==GemvQ8Dp4a)gemv_q8_experts(op,wg,nwg,tid,status,fast_mode);
        else if(op.opcode==GemvQ3Dot8)gemv_sub4<3>(op,wg,nwg,tid,status);
        else if(op.opcode==GemvQ2Dot8)gemv_sub4<2>(op,wg,nwg,tid,status);
        else if(op.opcode==GemvF32){if(op.flags&Bf16Weights)gemv_bf16(op,wg,nwg,tid);else gemv_f32(op,wg,nwg,tid,fast_mode);}
        else if(op.opcode==ResidualAddF32||op.opcode==ActMulF32)element_f32(op,wg,nwg,tid);
        else if(op.opcode==MoeRouterTopK){router_topk(op,tid);const uint32_t db=(cache_policy>>16)&0xffu;if(db&&wg==0u&&tid==0u&&op.aux0>1u)dep_prune_topk(reinterpret_cast<uint32_t*>(op.ptr1),reinterpret_cast<float*>(op.ptr2),op.aux0,db);}
        else if(op.opcode==ActMulQ8)act_mul_q8(op,wg,nwg,tid);
        else if(op.opcode==MoeExpertCombine)moe_combine(op,tid);
    VJ_VM_LOOP_END
}
// The FFN block for experts kept lossless at their disk bits (VJ_IQ_PACKED): the six IQ decoders are a separate
// kernel so neither FFN variant outgrows the 24 KiB code ceiling. Same launch count: the layer uses one or the other.
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_ffn_iq_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    VJ_VM_LOOP_BEGIN
        else if(op.opcode==PostNormHcPost||op.opcode==ResidualPostNormHcPost)hc_post_op(op,wg,nwg,tid);
        // No expert mode in this kernel: its code budget is the six IQ decoders, and an expert-indexed GemvQ8Dp4a or
        // GemvIqPacked would need a second decoder set plus 52 B of scratch. Both are refused through status bit 0
        // instead of running dense and writing the wrong rows (in a VJ_IQ_PACKED FFN the routed GEMVs are GemvIqPacked).
        else if(op.opcode==GemvQ8Dp4a)gemv_q8(op,wg,nwg,tid,fast_mode);
        else if(op.opcode==GemvF32){if(op.flags&Bf16Weights)gemv_bf16(op,wg,nwg,tid);else gemv_f32(op,wg,nwg,tid,fast_mode);}
        else if(op.opcode==GemvIqPacked)gemv_iq_packed(op,wg,nwg,tid,status);
        else if(op.opcode==MoeRouterTopK){router_topk(op,tid);const uint32_t db=(cache_policy>>16)&0xffu;if(db&&wg==0u&&tid==0u&&op.aux0>1u)dep_prune_topk(reinterpret_cast<uint32_t*>(op.ptr1),reinterpret_cast<float*>(op.ptr2),op.aux0,db);}
        else if(op.opcode==ActMulQ8)act_mul_q8(op,wg,nwg,tid);
        else if(op.opcode==MoeExpertCombine)moe_combine(op,tid);
    VJ_VM_LOOP_END
}
extern "C" __global__ __launch_bounds__(kThreads,4)
void vj_vm_aux_block(const VjVmOpDesc* __restrict__ program,uint32_t num_ops,uint32_t cache_policy,uint32_t* __restrict__ status){
    const bool fast_mode = (cache_policy & 0x40000000u) != 0u;
    const uint32_t tid=threadIdx.x,wg=blockIdx.x,nwg=gridDim.x;
    if(num_ops!=1){unknown(status,tid);return;}
    {const VjVmOpDesc& op=program[0];
        if(op.opcode==RmsF32)rms_f32(op,wg,nwg,tid);
        else if(op.opcode==ResidualAddF32||op.opcode==ActMulF32||op.opcode==ConvertF32ToF16)element_f32(op,wg,nwg,tid);
        else if(op.opcode==QuantizeF32)quantize_f32(op,wg,nwg,tid);
        else if(op.opcode==GemvF32)gemv_f32(op,wg,nwg,tid,fast_mode);
        else if(op.opcode==PagedKvStore)kv_store(op,wg,nwg,tid,status);
        else if(op.opcode==MoeGateUpF32)moe_gate_up_f32(*reinterpret_cast<const MoeF32Desc*>(op.ptr0),wg,nwg,tid,status);
        else if(op.opcode==MoeDownF32)moe_down_f32(*reinterpret_cast<const MoeF32Desc*>(op.ptr0),wg,nwg,tid,status);
        else if(op.opcode==LatentAttention)latent_attention<false>(op,wg,nwg,tid,status);
        else if(op.opcode==GatedDelta)gated_delta(op,wg,nwg,tid);
        else if(op.opcode==MoeExpertCombine)moe_combine(op,tid);
        else if(op.opcode==ReduceArgmax)reduce_argmax_op(op,wg,tid,status);
        else if(op.opcode==GridBarrier){__syncthreads();return;}
        else unknown(status,tid);

    }
}
