// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/gguf_adapter.hpp"
#include "ir/replay.hpp"
#include <charconv>
#include <iostream>
#include <numeric>
#include <set>

namespace {
uint64_t number(const std::string& s) {
    uint64_t n=0; auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if (r.ec!=std::errc{} || r.ptr!=s.data()+s.size()) throw std::runtime_error("invalid unsigned integer: "+s);
    return n;
}
std::vector<uint32_t> ids(const std::string& s) {
    std::vector<uint32_t> out; size_t p=0;
    while (p<s.size()) {
        const auto end=s.find(',',p); const auto n=number(s.substr(p,end==std::string::npos ? end : end-p));
        if (n>UINT32_MAX) throw std::runtime_error("token/position exceeds U32");
        out.push_back(static_cast<uint32_t>(n));
        if (end==std::string::npos) break;
        p=end+1; if (p==s.size()) throw std::runtime_error("trailing comma");
    }
    if (out.empty() || out.size()>4096) throw std::runtime_error("CPU reference sequence must contain 1..4096 tokens");
    return out;
}
void usage() {
    std::cout << "vj_ir_run --model model.GGUF --tokens 1,2,3 [--positions 0,1,2] --output logits.bin\n"
                 "  [--expect reference.bin] [--backend cpu]\n"
                 "  [--max-tensor-bytes N] [--max-total-bytes N]\n"
                 "CPU stateless prefill only; raw LE F32 [tokens,vocab] output. No tokenizer, KV cache or GPU.\n";
}
}
int main(int argc,char** argv) {
    using namespace universal;
    try {
        std::string path,tokens,positions,output,expected; lower::GgufLoadOptions options;
        std::set<std::string> seen;
        for (int i=1;i<argc;++i) {
            const std::string a=argv[i];
            if (a=="--help") { usage(); return 0; }
            if (!seen.insert(a).second) throw std::runtime_error("duplicate option: "+a);
            if (i+1==argc) throw std::runtime_error("missing option value: "+a);
            const std::string v=argv[++i];
            if (a=="--model") path=v;
            else if (a=="--tokens") tokens=v;
            else if (a=="--positions") positions=v;
            else if (a=="--output") output=v;
            else if (a=="--expect") expected=v;
            else if (a=="--backend") { if (v!="cpu") throw std::runtime_error("only CPU backend is implemented"); }
            else if (a=="--max-tensor-bytes") options.max_tensor_bytes=number(v);
            else if (a=="--max-total-bytes") options.max_total_bytes=number(v);
            else throw std::runtime_error("unknown option: "+a);
        }
        if (path.empty() || tokens.empty() || output.empty()) { usage(); return 2; }
        const auto tok=ids(tokens); auto pos=positions.empty() ? std::vector<uint32_t>(tok.size()) : ids(positions);
        if (positions.empty()) std::iota(pos.begin(),pos.end(),0);
        if (pos.size()!=tok.size()) throw std::runtime_error("tokens/positions length mismatch");
        const auto model=lower::load_gguf(path,options);
        const auto lm=lower::lower_model(model,static_cast<uint32_t>(tok.size()));
        auto bindings=lm.weights;
        bindings[lm.tokens]=CpuTensor::integers({tok.size()},tok); bindings[lm.positions]=CpuTensor::integers({pos.size()},pos);
        CpuState state;
        const auto result=interpret(lm.graph,bindings,state).at(lm.logits);
        const auto& desc=lm.graph.values[lm.logits];
        if (!expected.empty()) {
            const auto c=compare_tensor(desc,result,load_tensor(desc,expected),{false,1e-4,0});
            std::cout << (c.equal ? "PASS" : "FAIL") << " independent full-logit max_abs=" << c.max_abs << " <= 1e-4\n";
            if (!c.equal) return 1;
        }
        save_tensor(desc,result,output);
        std::cout << "CPU GGUF prefill tokens=" << tok.size() << " vocab=" << model.config.vocab_size
                  << " logits=" << result.f32.size() << " written\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "vj_ir_run: " << e.what() << '\n'; return 1; }
}
