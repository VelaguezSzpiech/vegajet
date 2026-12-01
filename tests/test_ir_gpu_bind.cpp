// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/gpu/exec.hpp"
#include "tests/ir_gpu_fixture.hpp"
#include <iostream>
#include <unistd.h>
int main(int argc,char** argv) {
    if(argc!=3) {std::cerr<<"usage: test_ir_gpu_bind universal.hsaco base.hsaco\n";return 2;}
    if(access("/dev/kfd",R_OK|W_OK)!=0) {std::cout<<"SKIP: no KFD device\n";return 77;}
    try {
        using namespace universal;
        auto l=gpu::test::dense(); auto b=gpu::test::inputs(l); CpuState state;
        auto expected=interpret(l.graph,b,state);
        gpu::BindOptions options; options.allow_f16_kv=true;
        auto p=gpu::bind(l.graph,options);
        vegajet::kfd::Runtime runtime;
        if(!runtime.init(0.5,16)) throw std::runtime_error("KFD initialization failed");
        if(!runtime.load_hsaco(0,argv[2]) || !runtime.load_hsaco(0,argv[1]))
            throw std::runtime_error("base/VM module load or resource gate failed");
        auto fp32=gpu::test::fp32_dense();
        gpu::Executor fp32_executor(runtime,0,gpu::bind(fp32.graph));
        double fp32_error=0;
        for(unsigned iteration=0;iteration<2;++iteration) {
            auto reference=interpret(fp32.graph,fp32.bindings,state);
            auto got=fp32_executor.run(fp32.bindings);
            fp32_error=std::max(fp32_error,gpu::test::error(reference.at(fp32.logits),got.at(fp32.logits)));
            for(auto& x:fp32.bindings.at(fp32.graph.inputs[0]).f32) x=-x*.75f;
        }
        if(fp32_error>1e-3) throw std::runtime_error("all-FP32 dense parity threshold exceeded");
        std::cout<<"ir_gpu_bind FP32 dense max_abs_err="<<fp32_error<<" <= 0.001\n";
        gpu::Executor executor(runtime,0,std::move(p));
        double max_abs=0;
        for(unsigned iteration=0;iteration<2;++iteration) {
            if(iteration) {
                for(auto& t:b.at(l.tokens).u32) t=(t+2)%7;
                for(auto& t:b.at(l.positions).u32) t+=3;
                state={}; expected=interpret(l.graph,b,state);
            }
            auto got=executor.run(b);
            max_abs=std::max(max_abs,gpu::test::error(expected.at(l.logits),got.at(l.logits)));
        }
        if(max_abs>1e-3) throw std::runtime_error("FP32-logit parity threshold exceeded: "+std::to_string(max_abs));
        std::cout<<"ir_gpu_bind PASS: synthetic dense FP32 logits max_abs_err="<<max_abs
                 <<" <= 0.001 (explicit FP16 KV; two invocations)\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"ir_gpu_bind FAIL: "<<e.what()<<'\n';return 1;}
}
