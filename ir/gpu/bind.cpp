// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/gpu/bind.hpp"
#include "core/eq2_moe_dispatch.hpp"
#include "core/eq2_moe_union.hpp"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace universal::gpu {
namespace {
using namespace vegajet::vm;
void require(bool ok, const std::string& msg) {
    if (!ok) throw std::invalid_argument("IR GPU: " + msg);
}
uint64_t add(uint64_t a, uint64_t b) {
    require(a <= UINT64_MAX-b, "size/offset overflow"); return a+b;
}
uint64_t aligned(uint64_t x) { return add(x,255)&~uint64_t(255); }
uint32_t u32(uint64_t x) {
    require(x && x <= UINT32_MAX-256, "unsupported shape: VM dimension/loop counter exceeds u32 bound");
    return static_cast<uint32_t>(x);
}
void supported(const Graph& g, const Node& n, const BindOptions& options) {
    auto in = [&](size_t i) -> const ValueDesc& { return g.values.at(n.inputs.at(i)); };
    switch (n.kind) {
    case OpKind::Linear: case OpKind::RMSNorm: case OpKind::ResidualAdd:
    case OpKind::ExpertLinear:
        // Opt-in MoE expert union (VEGAJET_EQ2_MOE_UNION=1): a graph whose expert geometry the union kernels cannot
        // serve fails closed here, at bind time, instead of being launched down a path that would silently fall back
        // after the weights are uploaded. With the toggle off this branch is a no-op.
        if (vegajet::eq2::moe_union_enabled()) {
            const auto& w = g.values.at(n.inputs.at(2));
            require(w.shape.size() == 3, "unsupported ExpertLinear weight rank");
            const vegajet::eq2::UnionGeometry geom{u32(w.shape[0]), u32(w.shape[1]), u32(w.shape[2]),
                                                   u32(g.values.at(n.inputs.at(1)).shape[1]), 1u};
            const char* why = vegajet::eq2::union_geometry_violation(geom);
            require(why == nullptr, why ? why : "moe union geometry");
            // Watchpoint C, structural half. A VJ_Q3_DOT8 plane packs 32 weights into a 12 B block that shares one
            // FP16 scale, and a VJ_Q4_DOT8 plane needs the same 32-column group, so both formats are only decodable
            // on widths that are whole 32-column groups. A graph whose expert width breaks that cannot carry a 3-bit
            // plane at all and is refused here rather than being requantized silently at upload time. The
            // format-aware half of the guard -- VJ_Q3_DOT8 may not be requested for an LM head, router, shared
            // expert, dense mixer or MTP draft tensor -- is enforced where a plane format is requested
            // (eq2_plane_layout / eq2_repack_plane), because bind sees only a packed blob and cannot tell 3-bit from
            // 4-bit; eq2_union_role_violation() applies the same rule to every dispatch request.
            require(w.shape[1] % vegajet::eq2::kQuantumCols == 0,
                    "moe union: expert width is not a whole number of 32-column scale groups");
            require(w.shape[2] % vegajet::eq2::kQuantumCols == 0,
                    "moe union: model width is not a whole number of 32-column scale groups");
        }
        break;
    case OpKind::View: break;
    case OpKind::ExpertCombine:
        u32(element_count(g.values[n.outputs[0]].shape)); break;
    case OpKind::Embed:
        require(in(0).storage == Storage::Input && in(1).storage == Storage::Weight,
                "unsupported Embed: requires external tokens and immutable weights"); break;
    case OpKind::Bias:
        require(n.inputs.size() == 2, "unsupported routed Bias"); break;
    case OpKind::RoPE: {
        const auto& a = std::get<RopeAttrs>(n.attrs);
        require(a.split_half && a.rotary_dim == in(0).shape[2] && std::isfinite(a.base) && a.base > 1 &&
                a.scaling.type == RopeScalingType::None,
                "unsupported RoPE: VM requires full split-half, a finite base > 1, no scaling");
        const auto dim=in(0).shape[2];
        require(dim<=256 && (dim&(dim-1))==0,"unsupported RoPE head dimension: VM requires power-of-two <=256");
        require(in(1).storage == Storage::Input, "unsupported RoPE: positions must be external"); break;
    }
    case OpKind::AttentionGQA: {
        const auto& a = std::get<AttentionAttrs>(n.attrs);
        require(!a.sinks, "unsupported AttentionGQA sinks");
        require(!a.window, "unsupported AttentionGQA sliding window");
        require(in(0).shape[2] <= 256, "unsupported AttentionGQA head dimension >256");
        require(element_count(in(1).shape) <= UINT32_MAX,
                "unsupported AttentionGQA shape: page stride exceeds u32");
        require(options.allow_f16_kv, "AttentionGQA requires explicit allow_f16_kv (VM cache is FP16)"); break;
    }
    case OpKind::MoERouter: break;
    case OpKind::ActMul: {
        const auto* a = std::get_if<ActivationAttrs>(&n.attrs);
        require(!a || a->kind == Activation::SwiGLU, "unsupported ActMul: GPT-OSS clamp/activation"); break;
    }
    case OpKind::Softmax: require(false,"unsupported op Softmax standalone"); break;
    case OpKind::SiLU: require(false,"unsupported op SiLU standalone"); break;
    case OpKind::Quantize:
        require(false,"unsupported op Quantize: schema-2 has no packed dtype/quant attributes"); break;
    case OpKind::QKNorm:
        require(false,"unsupported op QKNorm: schema-2 represents QK norm with RMSNorm"); break;
    case OpKind::AllReduce: case OpKind::PagedKVWrite: case OpKind::AttentionMLA:
    case OpKind::SSMRecurrence: case OpKind::MoEFFN: case OpKind::GridBarrier:
    case OpKind::StateRead: case OpKind::StateWrite:
        require(false,"unsupported op/state: no schema-2 VM binding"); break;
    default: require(false,"unsupported op ordinal");
    }
}
class Builder {
public:
    Program p;
    explicit Builder(const Graph& g) { p.graph = g; }
    uint64_t reserve(uint64_t bytes) {
        uint64_t off = aligned(p.arena_bytes); p.arena_bytes = add(off,aligned(bytes)); return off;
    }
    template<class T> uint64_t constant(const T& value, std::initializer_list<size_t> pointers = {}) {
        auto off = reserve(sizeof(T)); Constant c{off,std::vector<uint8_t>(sizeof(T))};
        std::memcpy(c.bytes.data(),&value,sizeof(T));
        for (auto field : pointers) {
            uint64_t target; std::memcpy(&target,c.bytes.data()+field,8);
            p.relocations.push_back({off+field,target});
        }
        p.constants.push_back(std::move(c)); return off;
    }
    uint64_t blob(const void* data, size_t bytes) {
        auto off=reserve(bytes); Constant c{off,std::vector<uint8_t>(bytes)};
        std::memcpy(c.bytes.data(),data,bytes); p.constants.push_back(std::move(c)); return off;
    }
    void op(NodeId node, const VjVmOpDesc& d, unsigned mask) {
        p.origins.push_back(node); p.ops.push_back(d); masks.push_back(mask);
    }
    void memory() {
        const auto& g = p.graph; const size_t end = g.nodes.size();
        p.values.resize(g.values.size());
        for (const auto& v : g.values) {
            auto& a = p.values[v.id]; a.root = v.id; a.bytes = byte_count(v); a.reserved = a.bytes;
            a.first = 0; a.last = v.storage == Storage::Temporary ? 0 : end;
        }
        for (const auto& n : g.nodes) {
            for (auto id : n.outputs) p.values[id].first = p.values[id].last = n.id+1;
            if (n.kind == OpKind::View) p.values[n.outputs[0]].root = p.values[n.inputs[0]].root;
            if (n.kind == OpKind::Embed) { // host-baked gathers must survive pre-upload
                auto& a = p.values[n.outputs[0]]; a.first = 0; a.last = end;
            }
            if (n.kind == OpKind::MoERouter && !std::get<RouterAttrs>(n.attrs).renormalize)
                for (auto id:n.outputs) {
                    auto& a=p.values[id]; a.reserved=add(a.bytes,g.values[n.inputs[0]].shape[1]*4);
                }
            if (n.kind == OpKind::ExpertLinear && g.values[n.inputs[0]].shape.size() == 2) {
                auto& a = p.values[n.outputs[0]]; a.reserved = add(a.bytes,a.bytes);
            }
            for (auto id : n.inputs) {
                auto& a = p.values[id]; a.last = std::max(a.last,size_t(n.id)+1);
            }
        }
        for (auto id : g.outputs) p.values[id].last = end;
        for (const auto& a : p.values) {
            auto& root = p.values[a.root]; root.first = std::min(root.first,a.first);
            root.last = std::max(root.last,a.last);
        }
        std::vector<ValueId> roots;
        for (const auto& v : g.values) if (p.values[v.id].root == v.id) roots.push_back(v.id);
        std::stable_sort(roots.begin(),roots.end(),[&](ValueId a,ValueId b) { return p.values[a].first < p.values[b].first; });
        struct Slot { uint64_t off, bytes; size_t last; };
        std::vector<Slot> slots;
        for (auto id : roots) {
            auto& a = p.values[id]; auto bytes = aligned(a.reserved);
            auto it = std::find_if(slots.begin(),slots.end(),[&](const Slot& s) { return s.last < a.first && s.bytes >= bytes; });
            if (it == slots.end()) { a.offset = reserve(bytes); slots.push_back({a.offset,bytes,a.last}); }
            else { a.offset = it->off; it->last = a.last; }
        }
        for (auto& a : p.values) if (size_t(a.root) != size_t(&a-p.values.data())) {
            const auto& root = p.values[a.root]; a.offset = root.offset; a.first = root.first; a.last = root.last;
        }
    }
    void node(const Node& n) {
        const auto& g = p.graph;
        auto v = [&](size_t i) -> const ValueDesc& { return g.values[n.inputs[i]]; };
        auto x = [&](size_t i) { return p.values[n.inputs[i]].offset; };
        uint64_t y = p.values[n.outputs[0]].offset;
        VjVmOpDesc d{};
        d.rows = u32(element_count(v(0).shape)/v(0).shape.back()); d.cols = u32(v(0).shape.back());
        switch (n.kind) {
        case OpKind::View: case OpKind::Embed: break;
        case OpKind::Linear: {
            d.opcode = GemvF32; d.rows = u32(v(1).shape[0]);
            auto packed=p.packed_weights.find(n.inputs[1]);
            if (packed==p.packed_weights.end()) {
                for (uint64_t t=0;t<v(0).shape[0];++t) {
                    d.ptr0=x(1); d.ptr1=x(0)+t*d.cols*4; d.ptr2=y+t*d.rows*4; op(n.id,d,7);
                }
            } else {
                const auto& w=packed->second;
                const auto data=blob(w.data.data(),w.data.size());
                const auto scales=blob(w.scales.data(),w.scales.size()*2);
                const auto activation=reserve(d.cols), activation_scales=reserve((d.cols/32)*4);
                for (uint64_t t=0;t<v(0).shape[0];++t) {
                    VjVmOpDesc q{}; q.opcode=QuantizeF32; q.rows=1; q.cols=d.cols;
                    q.ptr0=x(0)+t*d.cols*4; q.ptr1=activation; q.ptr2=activation_scales;
                    op(n.id,q,7);
                    d.opcode=w.opcode; d.ptr0=data; d.ptr1=scales; d.ptr2=activation;
                    d.ptr3=activation_scales; d.ptr4=y+t*d.rows*4; op(n.id,d,31);
                }
            } break;
        }
        case OpKind::RMSNorm:
            d.opcode=RmsF32; d.eps=std::get<NormAttrs>(n.attrs).epsilon;
            d.ptr0=x(0); d.ptr1=x(1); d.ptr2=y; op(n.id,d,7); break;
        case OpKind::ResidualAdd: case OpKind::ActMul:
            d.opcode=n.kind==OpKind::ResidualAdd?ResidualAddF32:ActMulF32;
            d.ptr0=x(0); d.ptr1=x(1); d.ptr2=y; op(n.id,d,7); break;
        case OpKind::Bias: {
            const auto rows=d.rows; d.rows=1; d.opcode=ResidualAddF32;
            for (uint64_t t=0;t<rows;++t) {
                d.ptr0=x(0)+t*d.cols*4; d.ptr1=x(1); d.ptr2=y+t*d.cols*4; op(n.id,d,7);
            } break;
        }
        case OpKind::RoPE:
        {
            d.opcode=QkNormRopeKv; d.flags=SkipRms; d.rows=u32(v(0).shape[1]);
            // Inverse-frequency table computed exactly as ir/cpu.cpp's RoPE (float pow, RopeScalingType::None),
            // so the VM's angle pos*inv[j] is the reference's; ptr3 is otherwise unused by QkNormRopeKv.
            const auto& ra=std::get<RopeAttrs>(n.attrs);
            std::vector<float> inv(ra.rotary_dim/2);
            for (size_t j=0;j<inv.size();++j) inv[j]=1/std::pow(ra.base,float(2*j)/ra.rotary_dim);
            d.ptr3=blob(inv.data(),inv.size()*sizeof(float));
            for (uint64_t t=0;t<v(0).shape[0];++t) {
                d.ptr0=x(0)+t*d.rows*d.cols*4; d.ptr2=y+t*d.rows*d.cols*4;
                p.positions.push_back({p.ops.size(),n.inputs[1],size_t(t)}); op(n.id,d,13);
            }
        } break;
        case OpKind::MoERouter: {
            d.opcode=MoeRouterTopK; const auto& a=std::get<RouterAttrs>(n.attrs);
            d.aux0=a.renormalize?a.top_k:d.cols;
            if (a.renormalize) {
                d.ptr0=x(0); d.ptr1=y; d.ptr2=p.values[n.outputs[1]].offset; op(n.id,d,7);
            } else {
                // Full top-E softmax has the exact full-softmax denominator. Write
                // each token in order; extra sorted slots are reserved scratch.
                const auto tokens=d.rows; d.rows=1;
                for (uint64_t t=0;t<tokens;++t) {
                    d.ptr0=x(0)+t*d.cols*4; d.ptr1=y+t*a.top_k*4;
                    d.ptr2=p.values[n.outputs[1]].offset+t*a.top_k*4; op(n.id,d,7);
                }
            } break;
        }
        case OpKind::ExpertCombine:
            d.opcode=MoeExpertCombine; d.rows=u32(v(0).shape[0]); d.aux0=u32(v(0).shape[1]);
            d.ptr0=x(0); d.ptr2=x(1); d.ptr3=y; op(n.id,d,13); break;
        case OpKind::ExpertLinear: {
            const uint64_t slots=v(1).shape[1], rows=v(2).shape[1], cols=v(2).shape[2];
            const auto one=constant(1.f);
            for (uint64_t t=0;t<v(0).shape[0];++t) {
                if (v(0).shape.size()==2) {
                    // Existing fused kernel computes the same projection twice. The second
                    // plane is explicit scratch; next token overwrites it before consumption.
                    MoeF32Desc m{x(2),x(2),x(0)+t*cols*4,x(1)+t*slots*4,0,y+t*slots*rows*4,
                                 u32(v(2).shape[0]),u32(cols),u32(rows),u32(slots),0};
                    d.opcode=MoeGateUpF32;
                    d.ptr0=constant(m,{offsetof(MoeF32Desc,weights),offsetof(MoeF32Desc,up_weights),
                        offsetof(MoeF32Desc,input),offsetof(MoeF32Desc,ids),offsetof(MoeF32Desc,output)});
                    op(n.id,d,1);
                } else for (uint64_t j=0;j<slots;++j) {
                    // top_k=1 with unit mixture preserves each unweighted semantic slot;
                    // ExpertCombine alone applies the real router probabilities.
                    MoeF32Desc m{x(2),0,x(0)+(t*slots+j)*cols*4,x(1)+(t*slots+j)*4,one,
                                 y+(t*slots+j)*rows*4,u32(v(2).shape[0]),u32(rows),u32(cols),1,0};
                    d.opcode=MoeDownF32;
                    d.ptr0=constant(m,{offsetof(MoeF32Desc,weights),offsetof(MoeF32Desc,input),
                        offsetof(MoeF32Desc,ids),offsetof(MoeF32Desc,mixture),offsetof(MoeF32Desc,output)});
                    op(n.id,d,1);
                }
            } break;
        }
        case OpKind::AttentionGQA: {
            const auto& a=std::get<AttentionAttrs>(n.attrs);
            const auto kh=u32(v(1).shape[1]), heads=u32(v(0).shape[1]), dim=d.cols;
            const auto tokens=u32(v(1).shape[0]);
            const auto k=reserve(byte_count(v(1))/2), cache_v=reserve(byte_count(v(2))/2);
            const auto table=constant(uint32_t(0));
            VjVmOpDesc cv{}; cv.opcode=ConvertF32ToF16;
            cv.rows=u32(uint64_t(tokens)*kh); cv.cols=dim; cv.ptr0=x(1); cv.ptr1=k; op(n.id,cv,3);
            cv.ptr0=x(2); cv.ptr1=cache_v; op(n.id,cv,3);
            for (uint64_t t=0;t<v(0).shape[0];++t) {
                VjVmFlashDesc f{x(0)+t*heads*dim*4,k,cache_v,y+t*heads*dim*4,0,
                               heads,kh,dim,tokens,a.causal?u32(t+a.position_offset+1):tokens,1,heads/kh,0,table,a.scale};
                d.opcode=FlashDecodeGqa; d.rows=heads;
                d.ptr0=constant(f,{offsetof(VjVmFlashDesc,q),offsetof(VjVmFlashDesc,k_cache),
                    offsetof(VjVmFlashDesc,v_cache),offsetof(VjVmFlashDesc,out),offsetof(VjVmFlashDesc,page_table)});
                op(n.id,d,1);
            } break;
        }
        default: require(false,"internal unsupported dispatch");
        }
    }
    Program finish() {
        p.descriptors_offset=reserve(p.ops.size()*sizeof(VjVmOpDesc));
        p.status_offset=reserve(4);
        for (size_t i=0;i<p.ops.size();++i) for (unsigned j=0;j<5;++j) if (masks[i]&(1u<<j)) {
            const auto field=offsetof(VjVmOpDesc,ptr0)+j*8;
            uint64_t target; std::memcpy(&target,reinterpret_cast<const uint8_t*>(&p.ops[i])+field,8);
            p.relocations.push_back({p.descriptors_offset+i*sizeof(VjVmOpDesc)+field,target});
        }
        std::string error; require(plan_device_segments(p.ops,p.segments,&error),error);
        validate_plan(p); return std::move(p);
    }
private:
    std::vector<unsigned> masks;
};
void store(std::vector<uint8_t>& image, uint64_t offset, const CpuTensor& t) {
    const void* src=t.dtype==DType::F32?static_cast<const void*>(t.f32.data()):t.u32.data();
    const auto bytes=element_count(t.shape)*4;
    require(offset<=image.size() && bytes<=image.size()-offset,"tensor store out of range");
    std::memcpy(image.data()+offset,src,bytes);
}
} // namespace
Program bind(const Graph& g, BindOptions options) {
    require(g.schema_version==2,"unsupported graph schema");
    // Diagnose legacy-only operations before the semantic validator rejects them.
    for (const auto& n:g.nodes) {
        if (n.kind==OpKind::Quantize || n.kind==OpKind::QKNorm) supported(g,n,options);
    }
    for (const auto& v:g.values)
        require(v.dtype==DType::F32 || v.dtype==DType::U32,"unsupported dtype: effects/packed Q8/Q4/MXFP4");
    validate_graph(g);
    require(g.states.empty(),"unsupported persistent state");
    for (const auto& v:g.values) {
        for (auto dim:v.shape) u32(dim);
    }
    for (const auto& n:g.nodes) {
        try { supported(g,n,options); }
        catch (const std::invalid_argument& e) { throw std::invalid_argument("node "+std::to_string(n.id)+" ("+n.role+"): "+e.what()); }
    }
    for (const auto& entry:options.packed_weights) {
        require(entry.first<g.values.size(),"packed weight ID out of range");
        const auto& v=g.values[entry.first]; const auto& w=entry.second;
        require(v.storage==Storage::Weight && v.dtype==DType::F32 && v.shape.size()==2,
                "unsupported packed weight: expected logical F32 matrix weight");
        require(w.opcode==GemvQ8Dp4a || w.opcode==GemvQ4A8,
                "unsupported packed opcode: MXFP4/Q4DOT8 have no activation binding");
        require(v.shape[1]%32==0,"unsupported packed shape: columns must be a multiple of 32");
        const auto count=element_count(v.shape);
        require(w.data.size()==count/(w.opcode==GemvQ4A8?2:1) && w.scales.size()==count/32,
                "packed weight payload extent");
        for (auto h:w.scales) require(!(h&0x8000) && (h&0x7c00)!=0x7c00 && h!=0,
                                     "packed weight scale must be finite positive FP16");
        bool used=false;
        for (const auto& n:g.nodes) for (size_t i=0;i<n.inputs.size();++i) if(n.inputs[i]==entry.first) {
            require(n.kind==OpKind::Linear && i==1,"packed weight used outside Linear"); used=true;
        }
        require(used,"unused packed weight override");
    }
    Builder b(g); b.p.packed_weights=options.packed_weights; b.memory();
    for (const auto& n:g.nodes) b.node(n);
    auto p=b.finish(); require(p.arena_bytes<=options.max_arena_bytes,"memory budget exceeded"); return p;
}
void validate_plan(const Program& p) {
    validate_graph(p.graph);
    require(p.values.size()==p.graph.values.size(),"allocation table size");
    require(p.arena_bytes && p.arena_bytes%256==0 && p.arena_bytes<=SIZE_MAX,"arena size/alignment");
    for (size_t i=0;i<p.values.size();++i) {
        const auto& a=p.values[i];
        require(a.root<p.values.size() && p.values[a.root].root==a.root,"invalid alias root");
        require(a.bytes==byte_count(p.graph.values[i]) && a.reserved>=a.bytes,"allocation extent");
        require(a.offset%256==0 && a.offset<=p.arena_bytes && a.reserved<=p.arena_bytes-a.offset,"allocation range/alignment");
        require(a.first<=a.last && a.last<=p.graph.nodes.size(),"allocation lifetime");
        const auto& root=p.values[a.root];
        require(a.offset==root.offset && a.bytes<=root.bytes && a.first==root.first && a.last==root.last,"alias range/lifetime");
        for (size_t j=0;j<i;++j) {
            const auto& b=p.values[j];
            if (a.root==b.root || a.last<b.first || b.last<a.first) continue;
            require(a.offset>=b.offset+b.reserved || b.offset>=a.offset+a.reserved,"overlap of live buffers");
        }
    }
    require(p.descriptors_offset%256==0 && p.descriptors_offset<=p.arena_bytes &&
            p.ops.size()<=(p.arena_bytes-p.descriptors_offset)/sizeof(VjVmOpDesc),"descriptor range/alignment");
    require(p.origins.size()==p.ops.size(),"descriptor origin count");
    require(p.status_offset<=p.arena_bytes && 4<=p.arena_bytes-p.status_offset,"status range");
    for (auto n:p.origins) require(n<p.graph.nodes.size(),"descriptor origin");
    for (const auto& r:p.relocations)
        require(r.field%8==0 && r.field<=p.arena_bytes && 8<=p.arena_bytes-r.field && r.target<p.arena_bytes,"relocation range/alignment");
    for (const auto& c:p.constants)
        require(c.offset<=p.arena_bytes && c.bytes.size()<=p.arena_bytes-c.offset,"constant range");
    std::vector<DeviceSegment> expected; std::string error;
    require(plan_device_segments(p.ops,expected,&error),error);
    require(expected.size()==p.segments.size(),"dispatch segment count");
    for (size_t i=0;i<expected.size();++i)
        require(expected[i].begin==p.segments[i].begin && expected[i].count==p.segments[i].count &&
                expected[i].kernel==p.segments[i].kernel,"dispatch segment mismatch");
}
void relocate(const Program& p, std::vector<uint8_t>& image, uint64_t base) {
    require(image.size()==p.arena_bytes && base<=UINT64_MAX-p.arena_bytes,"relocation arena overflow");
    for (const auto& r:p.relocations) {
        const auto address=add(base,r.target); std::memcpy(image.data()+r.field,&address,8);
    }
}
std::vector<uint8_t> prepare(const Program& p, const CpuBindings& bindings, uint64_t base) {
    validate_plan(p);
    require(bindings.size()==p.graph.inputs.size()+p.graph.weights.size(),"missing/extra bindings");
    std::vector<uint8_t> image(p.arena_bytes,0);
    for (const auto& v:p.graph.values) if (v.storage!=Storage::Temporary) {
        auto it=bindings.find(v.id); require(it!=bindings.end(),"missing binding "+v.debug_name);
        validate_tensor(v,it->second); store(image,p.values[v.id].offset,it->second);
    }
    for (const auto& entry:p.packed_weights) {
        const auto& w=entry.second; const auto& logical=bindings.at(entry.first).f32;
        for (size_t i=0;i<logical.size();++i) {
            int q;
            if (w.opcode==GemvQ8Dp4a) q=w.data[i]<128?w.data[i]:int(w.data[i])-256;
            else { q=(w.data[i/2]>>((i%2)*4))&15; if(q>=8) q-=16; }
            const auto h=w.scales[i/32]; const int exponent=(h>>10)&31;
            const float scale=std::ldexp(float((h&1023)+(exponent?1024:0)),exponent?exponent-25:-24);
            require(logical[i]==q*scale,"packed weight disagrees with logical F32 binding");
        }
    }
    for (const auto& c:p.constants) std::memcpy(image.data()+c.offset,c.bytes.data(),c.bytes.size());
    if (!p.ops.empty()) std::memcpy(image.data()+p.descriptors_offset,p.ops.data(),p.ops.size()*sizeof(VjVmOpDesc));
    for (const auto& patch:p.positions) {
        auto pos=bindings.at(patch.input).u32.at(patch.token);
        std::memcpy(image.data()+p.descriptors_offset+patch.descriptor*sizeof(VjVmOpDesc)+offsetof(VjVmOpDesc,aux0),&pos,4);
    }
    for (const auto& n:p.graph.nodes) if (n.kind==OpKind::Embed) {
        const auto& ids=bindings.at(n.inputs[0]).u32;
        const auto& w=bindings.at(n.inputs[1]); const auto width=w.shape[1];
        for (size_t t=0;t<ids.size();++t) {
            require(ids[t]<w.shape[0],"embedding token out of range");
            std::memcpy(image.data()+p.values[n.outputs[0]].offset+t*width*4,w.f32.data()+ids[t]*width,width*4);
        }
    }
    // External expert IDs are checked before any dispatch; GPU-produced IDs are
    // range-checked by the existing MoE kernels and their status is checked per op.
    for (const auto& n:p.graph.nodes) if (n.kind==OpKind::ExpertLinear && bindings.count(n.inputs[1]))
        for (auto id:bindings.at(n.inputs[1]).u32)
            require(id<p.graph.values[n.inputs[2]].shape[0],"expert ID out of range");
    relocate(p,image,base); return image;
}
CpuTensor read_value(const Program& p, const std::vector<uint8_t>& image, ValueId id) {
    const auto& v=p.graph.values.at(id); const auto count=element_count(v.shape);
    const auto off=p.values.at(id).offset;
    require(off<=image.size() && count*4<=image.size()-off,"read out of range");
    CpuTensor t; t.dtype=v.dtype; t.shape=v.shape;
    if (v.dtype==DType::F32) { t.f32.resize(count); std::memcpy(t.f32.data(),image.data()+off,count*4); }
    else { t.u32.resize(count); std::memcpy(t.u32.data(),image.data()+off,count*4); }
    return t;
}
CpuBindings emulate_semantics(const Program& p, const CpuBindings& bindings) {
    auto image=prepare(p,bindings,0);
    for (const auto& n:p.graph.nodes) {
        GraphBuilder b; CpuBindings inputs; std::map<ValueId,ValueId> remap;
        for (auto id:n.inputs) if (!remap.count(id)) {
            const auto& v=p.graph.values[id]; auto local=b.value(v.debug_name,v.dtype,v.shape,Storage::Input);
            remap[id]=local; inputs.emplace(local,read_value(p,image,id));
        }
        std::vector<ValueId> ins,outs;
        for (auto id:n.inputs) ins.push_back(remap.at(id));
        for (auto id:n.outputs) {
            const auto& v=p.graph.values[id]; outs.push_back(b.value(v.debug_name,v.dtype,v.shape));
        }
        b.node(n.kind,ins,outs,n.attrs,n.role); auto g=b.finish(outs); CpuState state;
        auto result=interpret(g,inputs,state);
        for (size_t i=0;i<outs.size();++i) store(image,p.values[n.outputs[i]].offset,result.at(outs[i]));
    }
    CpuBindings result;
    for (auto id:p.graph.outputs) result.emplace(id,read_value(p,image,id));
    return result;
}
} // namespace universal::gpu
