// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/gpu/bind.hpp"
#include "ir/tests/ref_fixture.hpp"
#include "tests/ir_gpu_fixture.hpp"
#include "universal_draft/ops/vj_vm_cpu.hpp"
#include "core/quant_repacker.hpp"
#include <cstring>
#include <functional>
#include <limits>
#include <iostream>
#include <set>
using namespace universal;
using namespace universal::gpu;
using namespace vegajet::vm;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x); } while(false)
namespace {
void rejects(const std::function<void()>& f,const std::string& part) {
    try { f(); } catch(const std::invalid_argument& e) {
        if(std::string(e.what()).find(part)==std::string::npos)
            throw std::runtime_error("expected refusal '"+part+"', got: "+e.what());
        return;
    }
    throw std::runtime_error("expected refusal: "+part);
}
CpuBindings vm(const Program& p,const CpuBindings& b) {
    auto image=prepare(p,b,0); relocate(p,image,reinterpret_cast<uint64_t>(image.data()));
    std::vector<VjVmOpDesc> ops(p.ops.size());
    if(!ops.empty()) std::memcpy(ops.data(),image.data()+p.descriptors_offset,ops.size()*sizeof(VjVmOpDesc));
    std::string error; CHECK(run_cpu(ops,&error));
    CpuBindings out; for(auto id:p.graph.outputs) out.emplace(id,read_value(p,image,id)); return out;
}
// Independent SSA interpreter with explicitly rounded K/V. This isolates
// descriptor correctness from the disclosed FP16-cache drift versus all-F32.
CpuBindings half_kv_reference(const Graph& graph,CpuBindings values) {
    for(const auto& n:graph.nodes) {
        GraphBuilder b; CpuBindings inputs; std::map<ValueId,ValueId> map;
        for(auto id:n.inputs) if(!map.count(id)) {
            const auto& v=graph.values[id]; auto local=b.value(v.debug_name,v.dtype,v.shape,Storage::Input);
            map[id]=local; inputs.emplace(local,values.at(id));
        }
        if(n.kind==OpKind::AttentionGQA) for(size_t i:{size_t(1),size_t(2)})
            for(auto& x:inputs.at(map.at(n.inputs[i])).f32)
                x=vegajet::quant::fp16_to_f32(vegajet::quant::f32_to_fp16(x));
        std::vector<ValueId> ins,outs;
        for(auto id:n.inputs) ins.push_back(map.at(id));
        for(auto id:n.outputs) { const auto& v=graph.values[id]; outs.push_back(b.value(v.debug_name,v.dtype,v.shape)); }
        b.node(n.kind,ins,outs,n.attrs,n.role); auto g=b.finish(outs); CpuState state;
        auto result=interpret(g,inputs,state);
        for(size_t i=0;i<outs.size();++i) values[n.outputs[i]]=result.at(outs[i]);
    }
    return values;
}
void inspect(const Program& p) {
    validate_plan(p); CHECK(p.ops.size()==p.segments.size());
    bool reuse=false;
    for(size_t i=0;i<p.values.size();++i) {
        const auto& a=p.values[i]; CHECK(a.offset%256==0); CHECK(a.offset+a.reserved<=p.arena_bytes);
        for(size_t j=0;j<i;++j) {
            const auto& b=p.values[j];
            if(a.root==b.root) { CHECK(a.offset==b.offset); continue; }
            const bool memory=a.offset<b.offset+b.reserved && b.offset<a.offset+a.reserved;
            const bool live=a.first<=b.last && b.first<=a.last;
            CHECK(!(memory && live)); reuse|=memory;
        }
    }
    CHECK(reuse); // fixtures exercise recycling, not just distinct never-reused allocations
    std::set<uint32_t> seen;
    for(size_t i=0;i<p.ops.size();++i) {
        const auto& d=p.ops[i]; const auto kind=p.graph.nodes[p.origins[i]].kind; seen.insert(d.opcode);
        switch(kind) {
        case OpKind::Linear: CHECK(d.opcode==GemvF32); break;
        case OpKind::RMSNorm: CHECK(d.opcode==RmsF32); break;
        case OpKind::RoPE: CHECK(d.opcode==QkNormRopeKv && d.flags==SkipRms); break;
        case OpKind::AttentionGQA: CHECK(d.opcode==ConvertF32ToF16 || d.opcode==FlashDecodeGqa); break;
        case OpKind::MoERouter: CHECK(d.opcode==MoeRouterTopK); break;
        case OpKind::ExpertLinear: CHECK(d.opcode==MoeGateUpF32 || d.opcode==MoeDownF32); break;
        case OpKind::ExpertCombine: CHECK(d.opcode==MoeExpertCombine); break;
        case OpKind::ResidualAdd: case OpKind::Bias: CHECK(d.opcode==ResidualAddF32); break;
        case OpKind::ActMul: CHECK(d.opcode==ActMulF32); break;
        default: throw std::runtime_error("unexpected descriptor origin");
        }
        CHECK(p.segments[i].begin==i && p.segments[i].count==1);
    }
    CHECK(seen.count(GemvF32) && seen.count(RmsF32) && seen.count(QkNormRopeKv) && seen.count(FlashDecodeGqa));
    for(const auto& n:p.graph.nodes) {
        bool dispatched=false; for(auto id:p.origins) dispatched|=id==n.id;
        CHECK(dispatched || n.kind==OpKind::Embed || n.kind==OpKind::View);
    }
    for(const auto& r:p.relocations) CHECK(r.target<p.arena_bytes && r.field+8<=p.arena_bytes && r.field%8==0);
}
void compare(const lower::Lowered& l,const std::string& label) {
    BindOptions options; options.allow_f16_kv=true; auto p=bind(l.graph,options); inspect(p);
    auto b=test::inputs(l); CpuState state; const auto ref=interpret(l.graph,b,state);
    auto planned=emulate_semantics(p,b), actual=vm(p,b);
    double worst=0;
    for(auto id:l.graph.outputs) {
        CHECK(test::error(ref.at(id),planned.at(id))==0);
        worst=std::max(worst,test::error(ref.at(id),actual.at(id)));
    }
    auto half_ref=half_kv_reference(l.graph,b);
    const auto descriptor_error=test::error(half_ref.at(l.logits),actual.at(l.logits));
    CHECK(descriptor_error<=1e-3);
    if(label=="synthetic-dense") CHECK(worst<=1e-3);
    // Reuse a program with changed tokens and positions (no stale host gather/patch).
    for(auto& t:b.at(l.tokens).u32) t=(t+1)%l.graph.values[l.logits].shape[1];
    for(auto& t:b.at(l.positions).u32) t+=7;
    auto ref2=half_kv_reference(l.graph,b); auto actual2=vm(p,b);
    CHECK(test::error(ref2.at(l.logits),actual2.at(l.logits))<=1e-3);
    auto broken=p; broken.values[l.logits].offset=p.arena_bytes;
    rejects([&]{validate_plan(broken);},"allocation range");
    broken=p; broken.values[l.graph.weights[1].value].offset=broken.values[l.graph.weights[0].value].offset;
    rejects([&]{validate_plan(broken);},"overlap of live");
    std::cout<<label<<": memory-plan exact; VM max_abs="<<worst<<" mixed_reference_err="<<descriptor_error<<" descriptors="<<p.ops.size()<<" arena="<<p.arena_bytes<<'\n';
}
void refusal_tests(const lower::Lowered& l) {
    rejects([&]{bind(l.graph);},"allow_f16_kv");
    BindOptions o; o.allow_f16_kv=true; o.max_arena_bytes=1;
    rejects([&]{bind(l.graph,o);},"budget"); o.max_arena_bytes=UINT64_MAX;
    auto modify=[&](OpKind kind,const std::function<void(Node&)>& f,const std::string& reason) {
        auto g=l.graph; for(auto& n:g.nodes) if(n.kind==kind) { f(n); break; }
        rejects([&]{bind(g,o);},reason);
    };
    modify(OpKind::AttentionGQA,[](Node& n){std::get<AttentionAttrs>(n.attrs).window=2;},"sliding window");
    // Any finite base > 1 binds (the binder builds the inverse-frequency table); degenerate bases are refused
    // (base 1 by the binder; a non-finite base already by graph validation, "rope base").
    modify(OpKind::RoPE,[](Node& n){std::get<RopeAttrs>(n.attrs).base=1.0f;},"unsupported RoPE");
    modify(OpKind::RoPE,[](Node& n){std::get<RopeAttrs>(n.attrs).base=std::numeric_limits<float>::quiet_NaN();},"rope base");
    modify(OpKind::RoPE,[](Node& n){std::get<RopeAttrs>(n.attrs).split_half=false;},"unsupported RoPE");
    modify(OpKind::ActMul,[](Node& n){std::get<ActivationAttrs>(n.attrs).kind=Activation::GptOss;},"GPT-OSS");
    GraphBuilder b; auto x=b.value("x",DType::F32,{2,4},Storage::Input), y=b.value("y",DType::F32,{2,4});
    b.node(OpKind::Softmax,{x},{y}); auto soft=b.finish({y});
    rejects([&]{bind(soft);},"Softmax standalone"); soft.nodes[0].kind=OpKind::SiLU;
    rejects([&]{bind(soft);},"SiLU standalone"); soft.nodes[0].kind=OpKind::Quantize;
    rejects([&]{bind(soft);},"Quantize"); soft.nodes[0].kind=OpKind::QKNorm;
    rejects([&]{bind(soft);},"QKNorm");
    auto g=l.graph; g.schema_version=1; rejects([&]{bind(g,o);},"schema");
    auto p=bind(l.graph,o); auto bindings=test::inputs(l);
    bindings.at(l.tokens).u32[0]=UINT32_MAX; rejects([&]{prepare(p,bindings,0);},"embedding token");
    bindings=test::inputs(l); bindings.erase(l.tokens); rejects([&]{prepare(p,bindings,0);},"bindings");
    auto image=prepare(p,test::inputs(l),0); rejects([&]{relocate(p,image,UINT64_MAX);},"overflow");
}
void edge_tests() {
    GraphBuilder b; auto x=b.value("x",DType::F32,{2,5},Storage::Input);
    auto t=b.value("t",DType::F32,{2,5}), alias=b.value("alias",DType::F32,{10});
    auto y=b.value("y",DType::F32,{2,5}), z=b.value("z",DType::F32,{2,5});
    b.node(OpKind::ResidualAdd,{x,x},{t}); b.node(OpKind::View,{t},{alias});
    b.node(OpKind::ResidualAdd,{t,x},{y}); b.node(OpKind::ResidualAdd,{y,x},{z});
    auto g=b.finish({alias,z}); auto p=bind(g);
    CHECK(p.values[t].offset==p.values[alias].offset && p.values[t].last==g.nodes.size());
    CHECK(p.values[t].offset!=p.values[z].offset);
    CpuBindings inputs{{x,CpuTensor::floats({2,5},{1,2,3,4,5,6,7,8,9,10})}};
    CpuState state; auto ref=interpret(g,inputs,state); auto actual=vm(p,inputs); auto planned=emulate_semantics(p,inputs);
    for(auto id:g.outputs) { CHECK(test::error(ref.at(id),actual.at(id))==0); CHECK(test::error(ref.at(id),planned.at(id))==0); }
    auto bad=g; bad.values[x].dtype=static_cast<DType>(99);
    rejects([&]{bind(bad);},"unsupported dtype");
    bad=g; bad.values[x].shape[0]=0; rejects([&]{bind(bad);},"zero");
    GraphBuilder huge; auto h=huge.value("huge",DType::F32,{uint64_t(UINT32_MAX)+1},Storage::Input);
    auto hv=huge.value("huge_view",DType::F32,{uint64_t(UINT32_MAX)+1});
    huge.node(OpKind::View,{h},{hv}); auto hg=huge.finish({hv});
    rejects([&]{bind(hg);},"unsupported shape");
    GraphBuilder rope; auto r=rope.value("r",DType::F32,{1,1,6},Storage::Input);
    auto pos=rope.value("pos",DType::U32,{1},Storage::Input), out=rope.value("out",DType::F32,{1,1,6});
    rope.node(OpKind::RoPE,{r,pos},{out},RopeAttrs{6,10000,true}); auto rg=rope.finish({out});
    rejects([&]{bind(rg);},"power-of-two");
    GraphBuilder view; auto a=view.value("a",DType::F32,{2,5},Storage::Input), v=view.value("v",DType::F32,{10});
    view.node(OpKind::View,{a},{v}); auto vg=view.finish({v}); auto vp=bind(vg);
    CHECK(vp.ops.empty()); CHECK(vm(vp,{{a,inputs.at(x)}}).at(v).f32==inputs.at(x).f32);
}
void router_tests() {
    for(bool renormalize:{false,true}) {
        GraphBuilder b; auto x=b.value("logits",DType::F32,{3,17},Storage::Input);
        auto ids=b.value("ids",DType::U32,{3,1}), weights=b.value("weights",DType::F32,{3,1});
        b.node(OpKind::MoERouter,{x},{ids,weights},RouterAttrs{1,renormalize}); auto g=b.finish({ids,weights});
        auto p=bind(g); std::vector<float> logits(51,0); // ties must choose original ID zero
        logits[17+13]=3; logits[34+2]=2;
        CpuBindings inputs{{x,CpuTensor::floats({3,17},logits)}}; CpuState state;
        auto expected=interpret(g,inputs,state), got=vm(p,inputs);
        CHECK(got.at(ids).u32==std::vector<uint32_t>({0,13,2}));
        CHECK(test::error(expected.at(weights),got.at(weights))<1e-6);
        if(!renormalize) CHECK(got.at(weights).f32[0]<.1f);
    }
}
void packed_tests() {
    for(auto opcode:{GemvQ8Dp4a,GemvQ4A8}) {
        GraphBuilder b; auto x=b.value("x",DType::F32,{2,64},Storage::Input);
        auto w=b.weight("w",{3,64}), y=b.value("y",DType::F32,{2,3});
        b.node(OpKind::Linear,{x,w},{y}); auto g=b.finish({y});
        PackedMatrix packed; packed.opcode=opcode; packed.scales.assign(6,0x3800); // exactly .5
        packed.data.assign(opcode==GemvQ8Dp4a?192:96,0);
        std::vector<float> wf(192),xf(128);
        for(size_t i=0;i<wf.size();++i) {
            int q=int(i%15)-7; wf[i]=q*.5f;
            if(opcode==GemvQ8Dp4a) packed.data[i]=uint8_t(q);
            else packed.data[i/2]|=uint8_t((q&15)<<((i%2)*4));
        }
        // Independent expected projection uses the same specified Q8 rounding,
        // not run_cpu's GEMV. Values exercise partial dynamic range and ties.
        for(size_t i=0;i<xf.size();++i) xf[i]=float(int(i%17)-8)*.13f;
        CpuBindings inputs{{x,CpuTensor::floats({2,64},xf)},{w,CpuTensor::floats({3,64},wf)}};
        BindOptions options; options.packed_weights.emplace(w,packed); auto p=bind(g,options);
        CHECK(p.ops.size()==4 && p.ops[0].opcode==QuantizeF32 && p.ops[1].opcode==opcode);
        auto qinputs=inputs;
        for(size_t block=0;block<4;++block) {
            float max=0; for(size_t j=0;j<32;++j) max=std::max(max,std::abs(xf[block*32+j]));
            float scale=max==0?1.f:max/127.f;
            for(size_t j=0;j<32;++j) qinputs.at(x).f32[block*32+j]=std::nearbyint(xf[block*32+j]/scale)*scale;
        }
        CpuState state; auto ref=interpret(g,qinputs,state); auto got=vm(p,inputs);
        CHECK(test::error(ref.at(y),got.at(y))<2e-5);
        inputs.at(w).f32[0]+=.01f;
        rejects([&]{prepare(p,inputs,0);},"disagrees");
        options.packed_weights.at(w).opcode=GemvQ4Dot8;
        rejects([&]{bind(g,options);},"unsupported packed opcode");
        options.packed_weights.at(w)=packed; options.packed_weights.at(w).data.pop_back();
        rejects([&]{bind(g,options);},"payload extent");
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        CHECK(argc==2);
        auto fp32=test::fp32_dense(); auto fp32_program=bind(fp32.graph); CpuState fp32_state;
        auto fp32_ref=interpret(fp32.graph,fp32.bindings,fp32_state);
        auto fp32_plan=emulate_semantics(fp32_program,fp32.bindings), fp32_vm=vm(fp32_program,fp32.bindings);
        CHECK(test::error(fp32_ref.at(fp32.logits),fp32_plan.at(fp32.logits))==0);
        const auto fp32_error=test::error(fp32_ref.at(fp32.logits),fp32_vm.at(fp32.logits));
        CHECK(fp32_error<=1e-3);
        std::cout<<"all-FP32 dense: memory-plan exact; VM max_abs="<<fp32_error<<'\n';
        auto tiny=test::dense(); compare(tiny,"synthetic-dense");
        {
            // Qwen2.5/Qwen3 use RoPE base 1e6: the VM must bind it and match the CPU IR, with the table in ptr3.
            auto wide=test::dense();
            for(auto& n:wide.graph.nodes) if(n.kind==OpKind::RoPE) std::get<RopeAttrs>(n.attrs).base=1000000.0f;
            BindOptions wo; wo.allow_f16_kv=true; const auto bp=bind(wide.graph,wo); size_t tables=0;
            for(const auto& d:bp.ops) if(d.opcode==QkNormRopeKv) { CHECK(d.ptr3!=0); ++tables; }
            CHECK(tables>0);
            compare(wide,"synthetic-dense rope-base-1e6");
        } refusal_tests(tiny); edge_tests(); router_tests(); packed_tests();
        for(const auto* name:{"dense","qwen","qwen3moe","mixtral"}) {
            uint32_t sequence=0; auto model=lower::read_model(std::filesystem::path(argv[1])/name,sequence);
            auto l=lower::lower_model(model,sequence); compare(l,name);
        }
        uint32_t sequence=0; auto model=lower::read_model(std::filesystem::path(argv[1])/"gptoss",sequence);
        auto l=lower::lower_model(model,sequence); BindOptions options; options.allow_f16_kv=true;
        // Its RoPE (base 150000) now binds through the inverse-frequency table; attention sinks are still refused.
        rejects([&]{bind(l.graph,options);},"sinks");
        std::cout<<"ir_gpu_bind_cpu PASS: dense/MoE descriptors, live ranges, exact semantic memory oracle, VM emulation, packed GEMV, refusals\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"ir_gpu_bind_cpu FAIL: "<<e.what()<<'\n';return 1;}
}
