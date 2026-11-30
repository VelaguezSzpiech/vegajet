// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/reference_plan.hpp"
#include "core/autopack/cache.hpp"
#include "core/autopack/placement.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "vegajet/autocut.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>

namespace vegajet::cli {
namespace {
[[noreturn]] void usage(const std::string& msg) { throw Error(ErrorCode::Usage, msg); }
[[noreturn]] void metadata(const std::string& msg) { throw Error(ErrorCode::Config, "Planner metadata: " + msg); }
uint32_t integer(const std::string& text) {
    uint32_t v=0;
    auto r=std::from_chars(text.data(),text.data()+text.size(),v);
    if(r.ec!=std::errc() || r.ptr!=text.data()+text.size() || !v) usage("Expected a positive integer");
    return v;
}
uint32_t arch_integer(const GgufFile& f, const std::string& key, bool optional=false) {
    uint64_t v=0;
    if(!f.get_arch_u64(key,v)) {
        if(optional && !f.find(f.architecture()+"."+key)) return 0;
        metadata("missing/invalid " + key);
    }
    if(v>UINT32_MAX || (!optional && !v)) metadata("out-of-range " + key);
    return uint32_t(v);
}
planning::ModelBudget model_budget(const GgufFile& f) {
    planning::ModelBudget m;
    if(f.architecture().empty() || f.tensors().empty()) metadata("architecture and tensor table are required");
    m.name="GGUF metadata estimate";
    m.layers=arch_integer(f,"block_count");
    m.experts=arch_integer(f,"expert_count",true);
    m.topk=arch_integer(f,"expert_used_count",true);
    if ((m.experts==0)!=(m.topk==0) || m.topk>m.experts) metadata("invalid routed expert count/top-k");
    const auto embedding=arch_integer(f,"embedding_length");
    const auto heads=arch_integer(f,"attention.head_count");
    const auto kv_heads=f.find(f.architecture()+".attention.head_count_kv") ? arch_integer(f,"attention.head_count_kv") : heads;
    if(kv_heads>heads || heads%kv_heads || embedding%heads) metadata("invalid GQA head geometry");
    const auto key_dim=f.find(f.architecture()+".attention.key_length") ? arch_integer(f,"attention.key_length") : embedding/heads;
    const auto value_dim=f.find(f.architecture()+".attention.value_length") ? arch_integer(f,"attention.value_length") : embedding/heads;
    // Standard full-attention, FP16 KV estimate. Hybrid/MLA/SSM needs an IR adapter.
    if(f.find(f.architecture()+".ssm.state_size") || f.find(f.architecture()+".attention.kv_lora_rank") ||
       f.find(f.architecture()+".full_attention_interval")) metadata("hybrid/MLA KV needs the IR budget adapter");
    m.kv_kib_per_token=double(m.layers)*kv_heads*(double(key_dim)+value_dim)*2.0/1024;
    uint64_t total=0,routed=0;
    m.source_max_bpw=99;
    for(const auto& t:f.tensors()) {
        const uint64_t n=t.n_elems(); const auto traits=ggml_type_traits(t.type);
        if(!n || !t.n_bytes() || !traits.block_elems || n>UINT64_MAX-total) metadata("invalid/unknown tensor geometry or parameter overflow");
        total+=n;
        // Integer auxiliary tensors and uncalibrated exotic quant families are not a precision budget.
        if((t.type>=16 && t.type!=30) || (t.type>=4 && t.type<=5)) metadata("source type has no calibrated reference quality ceiling");
        m.source_max_bpw=std::min(m.source_max_bpw,8.0*traits.block_bytes/traits.block_elems);
        if(t.name.find("_exps.")!=std::string::npos || t.name.find(".experts.")!=std::string::npos) {
            if(!m.experts || t.n_dims<3 || t.ne[t.n_dims-1]!=m.experts) metadata("unsupported routed tensor layout");
            routed+=n;
        }
    }
    if(m.experts && !routed) metadata("expert tensors not recognized; refusing to guess active parameters");
    m.total_billion=double(total)/1e9;
    m.expert_fraction=double(routed)/double(total);
    m.active_billion=double(total-routed)/1e9 + (m.experts ? double(routed)/1e9*m.topk/m.experts : 0);
    return m;
}
const char* code(status::ErrorCode e) {
    switch(e) {
    case status::ErrorCode::None:return "None";
    case status::ErrorCode::InvalidInput:return "InvalidInput";
    case status::ErrorCode::Unsupported:return "Unsupported";
    case status::ErrorCode::NoPlan:return "NoPlan";
    case status::ErrorCode::SpeedFloor:return "SpeedFloor";
    case status::ErrorCode::Unmeasured:return "Unmeasured";
    case status::ErrorCode::Busy:return "Busy";
    case status::ErrorCode::Timeout:return "Timeout";
    case status::ErrorCode::ExecutionFailed:return "ExecutionFailed";
    }
    return "Unknown";
}
std::string plan_json(const planning::Plan& p) {
    std::ostringstream s; s.precision(17);
    s << "{\"estimated\":true,\"quality_measured\":false,\"placement_ready\":false,\"meets_estimated_targets\":"
      << (p.meets_estimated_targets()?"true":"false") << ",\"error\":" << json::quote(code(p.error.code))
      << ",\"message\":" << json::quote(p.error.message) << ",\"explanation\":" << json::quote(p.explain())
      << ",\"usable_vram_gb\":" << p.usable_vram_gb << ",\"aggregate_bw_gbs\":" << p.aggregate_bw_gbs << ",\"rank_share\":[";
    for(size_t r=0;r<p.rank_share.size();++r) { if(r) s<<','; s<<p.rank_share[r]; }
    s<<"],\"prediction\":";
    if(!p.prediction) s<<"null";
    else {
        const auto& v=*p.prediction;
        s<<"{\"quant\":"<<json::quote(v.quant)<<",\"bpw\":"<<v.bpw<<",\"prune\":"<<v.prune
         <<",\"quality\":"<<v.quality<<",\"size\":"<<v.size<<",\"vram_used\":"<<v.vram_used
         <<",\"offload\":"<<v.offload<<",\"miss\":"<<v.miss<<",\"tok_s\":"<<v.tok_s<<",\"speed\":"<<v.speed<<",\"kv_gb\":"<<v.kv_gb<<'}';
    }
    s<<'}'; return s.str();
}
} // namespace
bool reference_plan_args(const std::vector<std::string>& args) {
    // Retain legacy dry-run/rig modes; the plain positional-model path is the CPU solver.
    for(const auto& a:args) {
        if(a=="--cards" || a=="--json" || a=="--context" || a=="--write-pack" || a=="--batch" || a=="--kv-type") return true;
    }
    for(const auto& a:args) {
        if(!a.empty() && a[0]=='-') return false;
    }
    return true;
}
int run_reference_plan(const std::string& command,const std::vector<std::string>& args) {
    bool cut=command=="autocut", explain=false, as_json=false;
    std::string model,catalog,cards="mi50-32:3",write_pack;
    pack::PlacementOptions placement_options;
    planning::Options options;
    for(size_t j=0;j<args.size();++j) {
        const auto& a=args[j];
        auto value=[&]() { if(++j==args.size() || args[j].empty() || args[j][0]=='-') usage("Missing value for "+a); return args[j]; };
        if(a=="--help" || a=="-h") {
            std::cout<<"vegajet plan <model> [--cards mi50-32:3] [--json] [--context N] [--batch N] [--kv-type f16|q8_0|q4_0|tq3] [--write-pack FILE]\n"
                     <<"vegajet autocut --explain [<model> | --model catalog-key] [--cards SKU:count] [--json]\n"
                     <<"CPU metadata/reference estimate only; default cards are estimated, not probed.\n"
                     <<"AutoCut without a model uses the explicitly labelled ornith-122b catalog example.\n";
            return 0;
        }
        if(a=="--cards") cards=value();
        else if(a=="--context") options.context_tokens=integer(value());
        else if(a=="--batch") placement_options.batch=integer(value());
        else if(a=="--kv-type") {
            const auto v=value();
            if(v=="f16") placement_options.kv_type=kv::KvTier::F16;
            else if(v=="q8_0") placement_options.kv_type=kv::KvTier::Q8_0;
            else if(v=="q4_0") placement_options.kv_type=kv::KvTier::Q4_0;
            else if(v=="tq3") placement_options.kv_type=kv::KvTier::TQ3;
            else usage("Unknown KV type");
        }
        else if(a=="--write-pack" && !cut) write_pack=value();
        else if(a=="--model" && cut) catalog=value();
        else if(a=="--json") as_json=true;
        else if(a=="--explain" && cut) explain=true;
        else if(!a.empty() && a[0]!='-' && model.empty()) model=a;
        else usage("Unknown planner argument: "+a);
    }
    if(cut && !explain) usage("autocut currently requires --explain; no pruning or offload backend is enabled");
    if(!catalog.empty() && !model.empty()) usage("Choose a model file or a catalog model, not both");
    GgufFile file;
    planning::ModelBudget budget;
    std::string model_hash;
    if(!model.empty()) {
        if(!file.open(model)) throw Error(ErrorCode::Io,"Cannot read model metadata: "+file.error());
        budget=model_budget(file);
        model_hash=pack::cache::model_identity(file);
    } else if(cut) {
        if(catalog.empty()) catalog="ornith-122b";
        const auto m=planning::catalog_model(catalog);
        if(!m) usage("Unknown planner catalog model: "+catalog);
        budget=*m;
    } else usage("plan requires a model file (metadata only)");
    HwProfile hw;
    if(auto error=planning::inventory(cards,hw)) usage(error.message);
    const auto result=cut ? cut::estimate(budget,hw,options) : planning::solve(budget,hw,options);
    placement_options.context=options.context_tokens;
    pack::Placement placement;
    const bool materialize=!cut && !model.empty();
    if(materialize) placement=pack::place(file,hw,result,placement_options);
    if(!write_pack.empty()) {
        if(!placement.fits) throw Error(ErrorCode::Config,"Cannot write pack: "+placement.error);
        pack::cache::Pack envelope;
        envelope.placement_json=placement.to_json();
        envelope.identity={model_hash,pack::cache::hardware_identity(hw),plan_json(result),pack::cache::kPlannerVersion,pack::cache::digest(envelope.placement_json)};
        for(size_t r=0;r<hw.gpus.size();++r) {
            hw::Profile card; card.arch=hw.arch; card.gpus={hw.gpus[r]};
            envelope.ranks.push_back({pack::cache::hardware_identity(card),hw.arch,{}});
        }
        pack::cache::write(write_pack,envelope);
        pack::cache::Pack check; std::string why;
        if(pack::cache::read(write_pack,envelope.identity,check,why)!=pack::cache::Lookup::Hit)
            throw Error(ErrorCode::Io,"Pack read-back failed: "+why);
    }
    if(as_json) {
        std::cout<<"{\"planner_version\":"<<pack::cache::kPlannerVersion<<",\"model_identity_kind\":"
          <<json::quote(model.empty()?"catalog-example":"metadata-and-tensor-table-not-content")
          <<",\"model_hash\":"<<json::quote(model_hash)<<",\"catalog\":"<<json::quote(catalog)
          <<",\"hardware_hash\":"<<json::quote(pack::cache::hardware_identity(hw))<<",\"cards_estimated\":true,\"plan\":"<<plan_json(result)<<",\"placement\":"<<(materialize?placement.to_json():"null")<<"}\n";
    } else {
        if(model.empty()) std::cout<<"Catalog example: "<<catalog<<'\n';
        std::cout<<"CPU-only reference estimate; estimated card inventory; solver uses FP16 KV, placement uses selected KV type.\n"<<result.explain()<<'\n';
        if(materialize) std::cout<<placement.table();
        if(!write_pack.empty()) std::cout<<"Wrote metadata-only placement envelope: "<<write_pack<<'\n';
    }
    return result.meets_estimated_targets() && (!materialize || placement.fits)?0:1;
}
} // namespace vegajet::cli
