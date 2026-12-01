// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/ornith_capture.hpp"
#include "core/quant_unpackers.hpp"
#include "core/q4_dot8_repack.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace universal::ornith {
namespace {
namespace quant = vegajet::quant;
using Bytes = std::vector<uint8_t>;
uint32_t number(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("invalid unsigned manifest integer: " + s);
    auto n = std::stoull(s);
    if (n > UINT32_MAX) throw std::invalid_argument("manifest integer overflow");
    return static_cast<uint32_t>(n);
}
void require(bool ok, const std::string& what) {
    if (!ok) throw std::invalid_argument(what);
}
uint16_t u16(const uint8_t* b) { return uint16_t(b[0]) | uint16_t(b[1]) << 8; }
uint32_t u32(const uint8_t* b) { return uint32_t(u16(b)) | uint32_t(u16(b+2)) << 16; }
float f32(const uint8_t* b) {
    auto u = u32(b); float f; std::memcpy(&f, &u, 4);
    require(std::isfinite(f), "nonfinite packed F32"); return f;
}
float half(const uint8_t* b) {
    float f = quant::fp16_to_f32(u16(b));
    require(std::isfinite(f), "nonfinite packed F16"); return f;
}
Bytes bytes(const std::filesystem::path& p, uint64_t total, uint64_t offset = 0, uint64_t count = 0) {
    std::error_code ec; auto size = std::filesystem::file_size(p, ec);
    require(!ec && size == total, "missing/wrong-sized plane: " + p.filename().string());
    if (!count) count = total;
    require(offset <= total && count <= total-offset && count <= (1ULL<<30), "plane slice exceeds CPU budget");
    Bytes b(count); std::ifstream in(p, std::ios::binary); in.seekg(offset);
    require(bool(in.read(reinterpret_cast<char*>(b.data()), count)), "truncated plane: " + p.filename().string());
    return b;
}
std::filesystem::path weight_path(const Capture& c, const std::string& tag) {
    return c.directory / "weights" / (tag + ".bin");
}
std::filesystem::path data_path(const Capture& c, uint32_t m, const std::string& tag) {
    return c.directory / ("m" + std::to_string(m) + "_" + tag + ".bin");
}
CpuTensor floats(const std::filesystem::path& p, Dims dims) {
    return load_tensor({0,DType::F32,std::move(dims),Storage::Input,p.filename().string()}, p);
}
CpuTensor data(const Capture& c, uint32_t m, const std::string& tag, uint32_t width) {
    return floats(data_path(c,m,tag), {m,width});
}
CpuTensor quantized(const Capture& c, uint32_t m, const std::string& qtag,
                    const std::string& stag, uint32_t width, uint32_t captured_width) {
    require(width && width%32 == 0 && width <= captured_width, "invalid Q8 activation width");
    auto q = bytes(data_path(c,m,qtag), uint64_t(m)*captured_width);
    auto s = bytes(data_path(c,m,stag), uint64_t(m)*(captured_width/32)*8);
    // The writer dumps a fixed *extent*, not a padded row stride. Active rows
    // are contiguous even for reduced synthetic projection dimensions.
    std::vector<float> out(uint64_t(m)*width);
    for (size_t i=0; i<out.size(); ++i) {
        float scale = f32(s.data()+(i/32)*8);
        (void)f32(s.data()+(i/32)*8+4); // validate original (pre-quantization) sum too
        require(scale >= 0, "negative Q8 scale");
        int v = q[i] < 128 ? q[i] : int(q[i])-256;
        out[i] = v*scale;
    }
    return CpuTensor::floats({m,width},std::move(out));
}
CpuTensor prefix(CpuTensor x, Dims shape) {
    require(element_count(shape) <= x.f32.size(), "capture extent too short");
    x.f32.resize(element_count(shape)); x.shape = std::move(shape); return x;
}
ValueId bind(Subgraph& s, const CpuTensor& t, Storage storage, const std::string& name) {
    ValueId id = s.graph.values.size();
    s.graph.values.push_back({id,t.dtype,t.shape,storage,name});
    if (storage == Storage::Input) s.graph.inputs.push_back(id);
    else { auto n=byte_count(s.graph.values.back()); s.graph.weights.push_back({static_cast<WeightId>(s.graph.weights.size()),id,name,0,n,n}); }
    s.bindings.emplace(id,t); return id;
}
ValueId node(Subgraph& s, OpKind op, std::vector<ValueId> inputs, Dims shape,
             int32_t layer, const std::string& role, OpAttrs attrs = {}) {
    ValueId id = s.graph.values.size();
    s.graph.values.push_back({id,DType::F32,std::move(shape),Storage::Temporary,role});
    s.graph.nodes.push_back({static_cast<NodeId>(s.graph.nodes.size()),layer,op,
                            std::move(inputs),{id},std::move(attrs),role});
    s.output = id; s.graph.outputs = {id}; return id;
}
CpuTensor act(const CpuTensor& gate, const CpuTensor& up) {
    Subgraph s; auto a=bind(s,gate,Storage::Input,"gate"), b=bind(s,up,Storage::Input,"up");
    node(s,OpKind::ActMul,{a,b},gate.shape,0,"moe.act"); return run(s);
}
CpuTensor add(const CpuTensor& a, const CpuTensor& b) {
    Subgraph s; auto x=bind(s,a,Storage::Input,"routed"), y=bind(s,b,Storage::Input,"shared");
    node(s,OpKind::ResidualAdd,{x,y},a.shape,0,"moe.partial_out"); return run(s);
}
// Explicit host quantization barrier. Arithmetic remains F32 semantic reference,
// not an emulation of GPU reduction/FMA order. Half cache scales round via the
// existing helper; int8 rounding uses ties-to-even independently of host fenv.
void round_q8(CpuTensor& t, bool half_scale = false) {
    require(t.f32.size()%32 == 0, "unaligned quantization barrier");
    for (size_t b=0;b<t.f32.size();b+=32) {
        float max=0; for (size_t j=0;j<32;++j) max=std::max(max,std::abs(t.f32[b+j]));
        float scale=max/127, inv=max ? 127/max : 0;
        if (half_scale) scale=quant::fp16_to_f32(quant::f32_to_fp16(scale));
        require(std::isfinite(scale), "Q8 scale overflow");
        for (size_t j=0;j<32;++j) {
            float v=t.f32[b+j]*inv, lo=std::floor(v), frac=v-lo;
            float q=lo + ((frac>0.5f || (frac==0.5f && std::fmod(lo,2)!=0)) ? 1 : 0);
            t.f32[b+j]=std::clamp(q,-127.0f,127.0f)*scale;
        }
    }
}
float sigmoid(float x) { return x>=0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x)); }
std::vector<float> sums(const CpuTensor& t) {
    std::vector<float> out(t.f32.size()/32);
    for(size_t i=0;i<t.f32.size();++i) out[i/32]+=t.f32[i];
    return out;
}
std::vector<float> captured_sums(const Capture& c,uint32_t m,const std::string& tag,uint32_t width,uint32_t extent) {
    auto b=bytes(data_path(c,m,tag),uint64_t(m)*(extent/32)*8);
    std::vector<float> out(uint64_t(m)*(width/32));
    for(size_t i=0;i<out.size();++i) out[i]=f32(b.data()+i*8+4);
    return out;
}
CpuTensor affine_project(const Capture& c,const CpuTensor& x,const std::string& file,
                         const std::string& dims,const std::vector<float>& original_sums,int layer) {
    auto out=run(linear_subgraph(x,q4_weight(c,file,dims),layer,file));
    auto decoded_sums=sums(x); size_t nb=x.shape[1]/32, rows=out.shape[1];
    require(original_sums.size()==decoded_sums.size(),"affine sum shape");
    auto dm=bytes(weight_path(c,file+"_dm"),rows*nb*4);
    CpuTensor correction=CpuTensor::floats(out.shape,std::vector<float>(out.f32.size()));
    for(size_t t=0;t<x.shape[0];++t) for(size_t r=0;r<rows;++r) for(size_t b=0;b<nb;++b)
        correction.f32[t*rows+r]+=half(dm.data()+(r*nb+b)*4+2)*(original_sums[t*nb+b]-decoded_sums[t*nb+b]);
    // Q4 affine offsets multiply the original float2 sum, not sum(d*q8).
    Subgraph s; auto a=bind(s,out,Storage::Input,"projection"), b=bind(s,correction,Storage::Input,"affine_sum_correction");
    node(s,OpKind::ResidualAdd,{a,b},out.shape,layer,file+".affine_sum"); return run(s);
}

bool compare(Result& r, const CpuTensor& actual, const CpuTensor& expected,
             CompareOptions options, int layer, const std::string& name) {
    auto c=compare_tensor({0,actual.dtype,actual.shape,Storage::Input,name},actual,expected,options);
    ++r.replay.compared;
    if (c.equal) return true;
    r.replay.equal=false; std::ostringstream s;
    s<<std::setprecision(9)<<"first mismatch: tensor="<<name<<" layer="<<layer
     <<" index="<<c.first_index<<" actual="<<c.actual<<" expected="<<c.expected
     <<" max_abs="<<c.max_abs<<" max_relative="<<c.max_relative<<" rms="<<c.rms;
    r.replay.first_mismatch=s.str(); return false;
}
// A locally re-quantized boundary (CPU round_q8 of a CPU-computed float vs the GPU's own q8 of its float) is compared
// as what q8 stores: per 32-block scale and int8 codes. CPU and GPU reduce attention in different orders, so a value
// that straddles a rounding edge lands one code apart, and the block max (hence the scale) moves by float noise
// (J6 2026-12-01: 0.1 % of elements one code apart at M=128/512, one element at M=16). Pass when every scale agrees
// within 5e-3 relative (plus 1e-5 of the row's largest scale for near-empty blocks; a 1 % block error fails) and
// every code within one, and at most 1 % of codes differ; any 2-code step, scale drift or
// mass disagreement fails. bit_exact demands identical codes and scales.
bool compare_q8(Result& r, const CpuTensor& actual, const CpuTensor& expected, const std::vector<float>& block_scale,
                size_t row_width, CompareOptions options, int layer, const std::string& name) {
    require(actual.f32.size() == expected.f32.size() && block_scale.size()*32 == actual.f32.size(), "q8 compare shape");
    require(row_width && row_width%32 == 0 && actual.f32.size()%row_width == 0, "q8 compare row width");
    ++r.replay.compared;
    size_t flips = 0, bad = SIZE_MAX; std::string why;
    const size_t blocks_per_row = row_width/32;
    for (size_t blk = 0; blk < block_scale.size() && bad == SIZE_MAX; ++blk) {
        const float* av = actual.f32.data() + blk*32; const float* ev = expected.f32.data() + blk*32;
        float amax = 0; for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(av[j]));
        const double s_cpu = amax/127.0, s_gpu = block_scale[blk];
        // Scale noise is float noise of the row's values: bound it relative to the row's largest scale, so a block
        // whose max is tiny is not judged on its own (noise-dominated) relative error.
        double row_max = 0; const size_t row0 = (blk/blocks_per_row)*blocks_per_row;
        for (size_t k = row0; k < row0 + blocks_per_row; ++k) row_max = std::max<double>(row_max, block_scale[k]);
        const double scale_tol = options.bit_exact ? 0.0 : 5e-3*std::max(s_cpu, s_gpu) + 1e-5*row_max + 1e-30;
        if (!std::isfinite(s_cpu) || !std::isfinite(s_gpu) || std::abs(s_cpu - s_gpu) > scale_tol) {
            bad = blk*32; why = "block scale cpu " + std::to_string(s_cpu) + " vs captured " + std::to_string(s_gpu); break;
        }
        for (int j = 0; j < 32; ++j) {
            const long qa = s_cpu > 0 ? std::lround(av[j]/s_cpu) : 0, qe = s_gpu > 0 ? std::lround(ev[j]/s_gpu) : 0;
            const long dq = std::labs(qa - qe);
            if (dq == 0) continue;
            if (dq == 1 && !options.bit_exact) { ++flips; continue; }
            bad = blk*32 + j; why = "codes " + std::to_string(qa) + " vs " + std::to_string(qe); break;
        }
    }
    const size_t limit = actual.f32.size()/100;
    std::ostringstream note;
    note << name << ": " << flips << " of " << actual.f32.size() << " q8 codes one apart (limit " << limit << ")";
    if (bad == SIZE_MAX && flips <= limit) {
        if (flips) r.diagnostic += (r.diagnostic.empty() ? "" : "; ") + note.str();
        return true;
    }
    if (bad == SIZE_MAX) { bad = 0; why = "too many one-code flips"; }
    r.replay.equal = false; std::ostringstream o;
    o << std::setprecision(9) << "first mismatch: tensor=" << name << " layer=" << layer << " index=" << bad
      << " actual=" << actual.f32[bad] << " expected=" << expected.f32[bad] << " " << why << " (" << note.str() << ")";
    r.replay.first_mismatch = o.str(); return false;
}
// Float block sums of a re-computed attention output: bound |cpu - gpu| by 1e-3 of the block's absolute mass
// (sum |x|) plus the absolute tolerance - a fixed 1e-5 cannot hold across reduction orders for blocks whose terms
// cancel (J6 M=128: 5.8e-5 on -0.155). bit_exact demands equality.
bool compare_block_sums(Result& r, const CpuTensor& actual, const CpuTensor& expected, const std::vector<float>& abs_mass,
                        CompareOptions options, int layer, const std::string& name) {
    require(actual.f32.size() == expected.f32.size() && abs_mass.size() == actual.f32.size(), "block sum shape");
    ++r.replay.compared;
    for (size_t i = 0; i < actual.f32.size(); ++i) {
        const double d = std::abs(double(actual.f32[i]) - double(expected.f32[i]));
        const double tol = options.bit_exact ? 0.0 : options.atol + 1e-3*abs_mass[i];
        if (std::isfinite(actual.f32[i]) && std::isfinite(expected.f32[i]) && d <= tol) continue;
        r.replay.equal = false; std::ostringstream o;
        o << std::setprecision(9) << "first mismatch: tensor=" << name << " layer=" << layer << " index=" << i
          << " actual=" << actual.f32[i] << " expected=" << expected.f32[i] << " |d|=" << d << " > " << tol
          << " (1e-3 of block |x| mass " << abs_mass[i] << ")";
        r.replay.first_mismatch = o.str(); return false;
    }
    return true;
}
std::vector<float> captured_scales(const Capture& c,uint32_t m,const std::string& tag,uint32_t width,uint32_t extent) {
    auto b=bytes(data_path(c,m,tag),uint64_t(m)*(extent/32)*8);
    std::vector<float> out(uint64_t(m)*(width/32));
    for (size_t j=0;j<out.size();++j) out[j]=f32(b.data()+j*8);  // same block order as quantized()
    return out;
}
CpuTensor row(const CpuTensor& t, uint32_t m) {
    size_t width=element_count(t.shape)/t.shape[0];
    return CpuTensor::floats({1,width},{t.f32.begin()+m*width,t.f32.begin()+(m+1)*width});
}
CpuTensor norm_rope(const Capture& c, const CpuTensor& x, const std::string& norm, uint32_t m) {
    Subgraph s; auto a=bind(s,x,Storage::Input,"head"), w=bind(s,floats(weight_path(c,norm),{256}),Storage::Weight,norm);
    auto n=node(s,OpKind::RMSNorm,{a,w},x.shape,3,"gqa.head_norm",NormAttrs{c.real("eps")});
    std::vector<uint32_t> pos(m); for (uint32_t i=0;i<m;++i) pos[i]=c.integer("pos0")+i;
    auto p=bind(s,CpuTensor::integers({m},std::move(pos)),Storage::Input,"positions");
    node(s,OpKind::RoPE,{n,p},x.shape,3,"gqa.rope",RopeAttrs{c.integer("gqa_rot_dim"),c.real("rope_base"),true});
    return run(s);
}
CpuTensor cache(const Capture& c, uint32_t m, const std::string& tag, CpuTensor current) {
    uint32_t pos=c.integer("pos0"); std::vector<float> full(uint64_t(pos)*256);
    if (pos) {
        auto packed=bytes(data_path(c,m,tag),uint64_t(pos)*272);
        // Cache rows are [8 FP16 scales][256 signed bytes], not disk Q8_0 blocks.
        for (uint32_t t=0;t<pos;++t) {
            uint8_t disk[8*34]; const auto* src=packed.data()+size_t(t)*272;
            for (size_t b=0;b<8;++b) {
                std::copy_n(src+b*2,2,disk+b*34); std::copy_n(src+16+b*32,32,disk+b*34+2);
            }
            require(quant::unpack_quantized(quant::DiskQuantType::Q8_0,disk,sizeof(disk),full.data()+size_t(t)*256,256,256),"Q8 cache decode failed");
        }
    }
    round_q8(current,true); full.insert(full.end(),current.f32.begin(),current.f32.end());
    return CpuTensor::floats({pos+m,1,256},std::move(full));
}
Result attention(const Capture& c, uint32_t m, CompareOptions o) {
    Result r; uint32_t d=c.integer("D"), nq=c.integer("gqa_n_q_local"), nk=c.integer("gqa_n_kv_local");
    if (nk!=1 || nq>16 || c.integer("gqa_head_dim")!=256 || c.integer("gqa_rot_dim")!=64) {
        r.supported=false; r.diagnostic="unsupported: attention capture fixes 256-D heads, 64-D RoPE, one 272-byte KV row/token and at most 16 Q heads"; return r;
    }
    require(nq && c.integer("gqa_qkv_rows")==512*(nq+nk) && c.integer("gqa_qkv_cols")==d &&
            c.integer("gqa_o_cols")==nq*256 && c.integer("gqa_o_rows")==d,"inconsistent GQA projection dimensions");
    auto x=quantized(c,m,"gqa_xq8","gqa_xds",d,d);
    auto expected=prefix(data(c,m,"gqa_qkv",8704),{m,512*(nq+nk)});
    {
        auto actual=affine_project(c,x,"l3_gqa_qkv","gqa_qkv",captured_sums(c,m,"gqa_xds",d,d),3);
        if (!compare(r,actual,expected,o,3,"gqa_qkv")) return r;
    }
    // Restart at captured QKV to isolate the next boundary, not hide an error.
    // The previous boundary must have passed before any downstream comparison.
    CpuTensor q=CpuTensor::floats({m,nq,256},std::vector<float>(size_t(m)*nq*256));
    CpuTensor k=CpuTensor::floats({m,1,256},std::vector<float>(size_t(m)*256)), v=k;
    std::vector<float> gates(q.f32.size()); size_t stride=512*(nq+nk);
    for (size_t t=0;t<m;++t) {
        for (size_t h=0;h<nq;++h) for (size_t j=0;j<256;++j) {
            q.f32[(t*nq+h)*256+j]=expected.f32[t*stride+h*512+j];
            gates[(t*nq+h)*256+j]=expected.f32[t*stride+h*512+256+j];
        }
        std::copy_n(expected.f32.data()+t*stride+nq*512,256,k.f32.data()+t*256);
        std::copy_n(expected.f32.data()+t*stride+nq*512+256,256,v.f32.data()+t*256);
    }
    q=norm_rope(c,q,"l3_q_norm",m); k=norm_rope(c,k,"l3_k_norm",m);
    k=cache(c,m,"gqa_k_cache",std::move(k)); v=cache(c,m,"gqa_v_cache",std::move(v));
    Subgraph s; auto qi=bind(s,q,Storage::Input,"Q"), ki=bind(s,k,Storage::Input,"K"), vi=bind(s,v,Storage::Input,"V");
    node(s,OpKind::AttentionGQA,{qi,ki,vi},q.shape,3,"gqa.attention",AttentionAttrs{0.0625f,true,c.integer("pos0")});
    auto mid=run(s); for (size_t i=0;i<mid.f32.size();++i) mid.f32[i]*=sigmoid(gates[i]);
    auto mid_sums=CpuTensor::floats({m,nq*8},sums(mid));
    std::vector<float> mid_abs_mass(mid_sums.f32.size());
    for (size_t b=0;b<mid_abs_mass.size();++b) for (size_t j=0;j<32;++j) mid_abs_mass[b]+=std::abs(mid.f32[b*32+j]);
    auto expected_sums=CpuTensor::floats({m,nq*8},captured_sums(c,m,"gqa_mid_ds",nq*256,4096));
    round_q8(mid); mid.shape={m,nq*256};
    auto captured_mid=quantized(c,m,"gqa_mid_q8","gqa_mid_ds",nq*256,4096);
    if (!compare_q8(r,mid,captured_mid,captured_scales(c,m,"gqa_mid_ds",nq*256,4096),nq*256,o,3,"gqa_mid_dequant") ||
        !compare_block_sums(r,mid_sums,expected_sums,mid_abs_mass,o,3,"gqa_mid_sum")) return r;
    auto out=affine_project(c,captured_mid,"l3_gqa_o","gqa_o",captured_sums(c,m,"gqa_mid_ds",nq*256,4096),3);
    compare(r,out,data(c,m,"gqa_partial_out",d),o,3,"gqa_partial_out"); return r;
}
Result moe(const Capture& c, uint32_t m, CompareOptions o) {
    Result r; uint32_t d=c.integer("D"), ff=c.integer("local_ff");
    if (d!=3072) { r.supported=false; r.diagnostic="unsupported: merged IQ2 gate/up requires D=3072 (123 uint4/row)"; return r; }
    require(ff && ff<=4096 && ff%32==0,"invalid local_ff");
    auto xn=data(c,m,"moe_xnorm",d), x=quantized(c,m,"moe_xq8","moe_xds",d,d);
    auto wr=bytes(weight_path(c,"l0_router_f16"),256ULL*3200*2);
    std::vector<float> wf(256ULL*d);
    for (size_t e=0;e<256;++e) for(size_t j=0;j<d;++j) wf[e*d+j]=half(wr.data()+(e*3200+j)*2);
    // The engine's prefill router (vj_prefill_router_fp16_tiled_kernel; the captured M=16 dump still used the fp32
    // router, M=128/512 the tiled one - vegajet_layer_test launches it at M >= 32) rounds the
    // normed activations to fp16 (__float22half2_rn) before the fp16 x fp16 dot; model that so the replay compares
    // like with like (J6 2026-12-01: fp32 reference 4.5e-4 relative off at M=128/512).
    if (m > 16) for (auto& v : xn.f32) v = quant::fp16_to_f32(quant::f32_to_fp16(v));
    auto logits=run(linear_subgraph(xn,CpuTensor::floats({256,d},std::move(wf)),0,"moe.router_logits"));
    if (!compare(r,logits,data(c,m,"moe_router_logits",256),o,0,"moe_router_logits")) return r;
    Subgraph router; auto l=bind(router,logits,Storage::Input,"logits");
    ValueId ids=router.graph.values.size(), probs=ids+1;
    router.graph.values.push_back({ids,DType::U32,{m,8},Storage::Temporary,"moe_top_ids"});
    router.graph.values.push_back({probs,DType::F32,{m,8},Storage::Temporary,"moe_top_w"});
    router.graph.nodes.push_back({0,0,OpKind::MoERouter,{l},{ids,probs},RouterAttrs{8,true},"moe.router"});
    router.graph.outputs={ids,probs}; CpuState state; auto routed=interpret(router.graph,router.bindings,state);
    auto gold_ids=load_tensor({0,DType::U32,{m,8},Storage::Input,"moe_top_ids"},data_path(c,m,"moe_top_ids"));
    if (!compare(r,routed.at(ids),gold_ids,o,0,"moe_top_ids") ||
        !compare(r,routed.at(probs),data(c,m,"moe_top_w",8),o,0,"moe_top_w")) return r;
    uint32_t sf=c.integer("sh_dn_cols");
    require(sf && sf<=4096 && sf%32==0 && c.integer("sh_gu_rows")==2*sf &&
            c.integer("sh_gu_cols")==d && c.integer("sh_dn_rows")==d,"inconsistent shared expert dimensions");
    auto gu=affine_project(c,x,"l0_sh_gu","sh_gu",captured_sums(c,m,"moe_xds",d,d),0);
    CpuTensor g=CpuTensor::floats({m,sf},std::vector<float>(size_t(m)*sf)), u=g;
    for(size_t t=0;t<m;++t) {
        std::copy_n(gu.f32.data()+t*2*sf,sf,g.f32.data()+t*sf);
        std::copy_n(gu.f32.data()+t*2*sf+sf,sf,u.f32.data()+t*sf);
    }
    auto sh=act(g,u);
    auto gate_weight=floats(weight_path(c,"l0_sh_gate"),{1,d});
    auto gate=run(linear_subgraph(xn,gate_weight,0,"shared.router"));
    for(size_t t=0;t<m;++t) for(size_t j=0;j<sf;++j) sh.f32[t*sf+j]*=sigmoid(gate.f32[t]);
    auto shs=sums(sh); round_q8(sh); sh=affine_project(c,sh,"l0_sh_dn","sh_dn",shs,0);
    CpuTensor combined=CpuTensor::floats({m,d},std::vector<float>(size_t(m)*d));
    // Stream one token's selected experts. Never allocate 256 dequantized experts
    // (several GiB at production dimensions) merely to replay eight routes.
    for (uint32_t t=0;t<m;++t) {
        auto xt=row(x,t); std::vector<float> outputs(8ULL*d);
        for(uint32_t slot=0;slot<8;++slot) {
            uint32_t e=routed.at(ids).u32[t*8+slot];
            auto h=act(run(linear_subgraph(xt,iq2_weight(c,e,false),0,"expert.gate")),
                       run(linear_subgraph(xt,iq2_weight(c,e,true),0,"expert.up")));
            round_q8(h); auto out=run(linear_subgraph(h,dot8_weight(c,e),0,"expert.down"));
            std::copy(out.f32.begin(),out.f32.end(),outputs.begin()+slot*d);
        }
        Subgraph comb; auto a=bind(comb,CpuTensor::floats({1,8,d},std::move(outputs)),Storage::Input,"experts");
        auto p=bind(comb,row(routed.at(probs),t),Storage::Input,"probabilities");
        node(comb,OpKind::ExpertCombine,{a,p},{1,d},0,"moe.combine"); auto out=run(comb);
        std::copy(out.f32.begin(),out.f32.end(),combined.f32.begin()+size_t(t)*d);
    }
    compare(r,add(combined,sh),data(c,m,"moe_partial_out",d),o,0,"moe_partial_out"); return r;
}
} // namespace
uint32_t Capture::integer(const std::string& key) const { return number(manifest.at(key)); }
float Capture::real(const std::string& key) const {
    size_t used=0; float f=std::stof(manifest.at(key),&used);
    require(used==manifest.at(key).size() && std::isfinite(f) && f>0,"invalid positive manifest float: "+key); return f;
}
std::vector<uint32_t> Capture::batches() const {
    std::vector<uint32_t> out; std::set<uint32_t> seen; std::string part;
    const auto& text=manifest.at("m_list"); require(!text.empty() && text.back()!=',',"invalid m_list");
    std::istringstream in(text);
    while(std::getline(in,part,',')) { auto m=number(part); require(m && m<=512 && seen.insert(m).second,"invalid m_list"); out.push_back(m); }
    return out;
}
Capture open_capture(const std::filesystem::path& directory) {
    Capture c; c.directory=directory; std::ifstream in(directory/"manifest.txt"); require(bool(in),"missing manifest.txt");
    std::string line; size_t total=0;
    while(std::getline(in,line)) {
        total+=line.size(); require(total<65536,"manifest too large");
        if(!line.empty() && line.back()=='\r') line.pop_back();
        auto eq=line.find('='); require(eq!=std::string::npos && eq>0 && eq+1<line.size(),"malformed manifest line");
        require(c.manifest.emplace(line.substr(0,eq),line.substr(eq+1)).second,"duplicate manifest key");
    }
    require(in.eof(),"manifest read failed");
    for(const auto* key:{"D","local_ff","gqa_il","pos0","gdn_qkv_rows","gdn_qkv_cols","gdn_qkv_stride",
                        "ssm_out_rows","ssm_out_cols","ssm_out_stride","gqa_qkv_rows","gqa_qkv_cols","gqa_qkv_stride",
                        "gqa_o_rows","gqa_o_cols","gqa_o_stride","sh_gu_rows","sh_gu_cols","sh_gu_stride",
                        "sh_dn_rows","sh_dn_cols","sh_dn_stride","dn_d8_w_stride","dn_d8_s_stride",
                        "gqa_n_q_local","gqa_n_kv_local","gqa_head_dim","gqa_rot_dim"})
        require(c.integer(key)<=1048576,"manifest dimension exceeds CPU diagnostic bound");
    require(c.integer("D") && c.integer("D")<=3072 && c.integer("D")%32==0,"invalid capture D");
    require(c.integer("gqa_il")==3,"unsupported captured GQA layer (expected L3)");
    (void)c.real("eps"); (void)c.real("rope_base"); (void)c.batches(); return c;
}
Subgraph linear_subgraph(const CpuTensor& x, const CpuTensor& weight, int32_t layer, const std::string& role) {
    require(x.shape.size()==2 && weight.shape.size()==2,"linear requires matrices");
    Subgraph s; auto a=bind(s,x,Storage::Input,"x"), w=bind(s,weight,Storage::Weight,"weight");
    node(s,OpKind::Linear,{a,w},{x.shape[0],weight.shape[0]},layer,role); validate_graph(s.graph); return s;
}
CpuTensor run(const Subgraph& s) { CpuState state; return interpret(s.graph,s.bindings,state).at(s.output); }
CpuTensor q4_weight(const Capture& c, const std::string& file, const std::string& dimensions) {
    quant::PackedVjQ4A8 p; p.rows=c.integer(dimensions+"_rows"); p.cols=c.integer(dimensions+"_cols");
    p.qs_row_stride_bytes=c.integer(dimensions+"_stride"); p.dm_row_stride_u32=p.cols/32;
    require(p.rows && p.cols && p.cols%32==0 && p.qs_row_stride_bytes>=p.cols/2 &&
            uint64_t(p.rows)*p.cols<=1ULL<<27,"invalid Q4_A8 dimensions/stride");
    p.qs=bytes(weight_path(c,file+"_qs"),uint64_t(p.rows)*p.qs_row_stride_bytes);
    auto dm=bytes(weight_path(c,file+"_dm"),uint64_t(p.rows)*p.dm_row_stride_u32*4);
    p.dm.resize(dm.size()/4);
    for(size_t i=0;i<p.dm.size();++i) { (void)half(dm.data()+i*4); (void)half(dm.data()+i*4+2); p.dm[i]=u32(dm.data()+i*4); }
    std::vector<float> out(uint64_t(p.rows)*p.cols); quant::dequantize_vj_q4_a8(p,out.data());
    return CpuTensor::floats({p.rows,p.cols},std::move(out));
}
CpuTensor iq2_weight(const Capture& c, uint32_t expert, bool up) {
    uint32_t ff=c.integer("local_ff");
    require(c.integer("D")==3072 && expert<256 && ff && ff<=4096 && ff%32==0,"invalid merged IQ2 dimensions");
    auto b=bytes(weight_path(c,"l0_gu_iq2s"),256ULL*ff*1968,uint64_t(expert)*ff*1968,uint64_t(ff)*1968);
    std::vector<float> out(uint64_t(ff)*3072);
    // Invert the frozen pack_row into 12 ordinary 82-byte IQ2_S blocks.
    for(size_t row=0;row<ff;++row) {
        uint8_t disk[12*82]{}; auto src=b.data()+row*1968;
        for(size_t sb=0;sb<12;++sb) {
            auto dst=disk+sb*82; std::copy_n(src+1920+sb*4+(up?2:0),2,dst);
            for(size_t j=0;j<8;++j) {
                size_t block=sb*8+j; auto q=src+block*16+(up?8:0);
                for(size_t k=0;k<4;++k) { dst[2+j*4+k]=q[k*2]; dst[34+j*4+k]=q[k*2+1]; }
                dst[66+j]=src[1536+block*4+(up?2:0)]; dst[74+j]=src[1536+block*4+(up?3:1)];
            }
        }
        require(quant::unpack_quantized(quant::DiskQuantType::IQ2_S,disk,sizeof(disk),out.data()+row*3072,3072,3072),"IQ2 decode failed");
    }
    return CpuTensor::floats({ff,3072},std::move(out));
}
CpuTensor dot8_weight(const Capture& c, uint32_t expert) {
    uint32_t d=c.integer("D"), ff=c.integer("local_ff"), ws=c.integer("dn_d8_w_stride"), ss=c.integer("dn_d8_s_stride");
    require(expert<256 && ff && ff<=4096 && ff%32==0,"invalid DOT8 dimensions");
    // Frozen writer uses superblock scales only for ff=512; otherwise sub32
    // precomputed F32 gdb. The s dump begins at the scale pointer even when it
    // aliases w+offset; thus row scales always begin at offset zero in s.bin.
    bool sub32=ff!=512; uint32_t scale_bytes=sub32 ? ff/32*4 : ff/256*8;
    require(ws>=ff/2 && ss>=scale_bytes,"invalid DOT8 plane strides");
    auto w=bytes(weight_path(c,"l0_dn_d8_w"),256ULL*d*ws,uint64_t(expert)*d*ws,uint64_t(d)*ws);
    auto s=bytes(weight_path(c,"l0_dn_d8_s"),256ULL*d*ss,uint64_t(expert)*d*ss,uint64_t(d)*ss);
    std::vector<float> out(uint64_t(d)*ff); std::vector<int8_t> levels(ff);
    for(size_t row=0;row<d;++row) {
        vegajet::dot8_decode_row_iq3_int(w.data()+row*ws,ff,levels.data());
        for(size_t j=0;j<ff;++j) {
            auto sp=s.data()+row*ss; float scale;
            if(sub32) scale=f32(sp+(j/32)*4);
            else { sp+=(j/256)*8; uint32_t nib=(u32(sp)>>(4*((j/32)%8)))&15;
                   scale=f32(sp+4)*(0.5f+float(nib))*0.5f; }
            out[row*ff+j]=levels[j]*scale;
        }
    }
    return CpuTensor::floats({d,ff},std::move(out));
}
Result replay_capture(const Capture& c, const std::string& stage, uint32_t m, CompareOptions options) {
    if(stage=="ffn" || stage=="gdn") {
        Result r; r.supported=false;
        r.diagnostic=stage=="ffn" ? "unsupported: frozen writer does not capture L3 FFN/MoE weights or boundaries"
                                : "unsupported: GDN recurrence/post-state and full-layer residual/TP boundaries are not captured for IR parity";
        return r;
    }
    require(stage=="attention" || stage=="moe","unknown Ornith stage");
    auto batches=c.batches(); require(std::find(batches.begin(),batches.end(),m)!=batches.end(),"M is not in capture m_list");
    return stage=="attention" ? attention(c,m,options) : moe(c,m,options);
}
} // namespace universal::ornith
