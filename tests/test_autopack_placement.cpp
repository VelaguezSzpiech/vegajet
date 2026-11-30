// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/placement.hpp"
#include "core/autopack/cache.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "cli/reference_plan.hpp"
#include "tests/test_common.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

namespace v=vegajet;
namespace c=v::pack::cache;
void save(const std::string& path, const std::string& bytes) {
    std::ofstream out(path,std::ios::binary); out.write(bytes.data(),bytes.size()); VJ_CHECK(out.good());
}
std::string load(const std::string& path) {
    std::ifstream in(path,std::ios::binary); return {std::istreambuf_iterator<char>(in),{}};
}
int main() {
    const auto dir=std::filesystem::current_path()/("vj201-"+std::to_string(getpid()));
    VJ_CHECK(std::filesystem::create_directory(dir));
    const auto model=(dir/"model.GGUF").string(), cache=(dir/"model.vjpack").string();
    vjtest::GgufWriter w;
    w.kv_str("general.architecture","llama"); w.kv_u32("llama.block_count",1);
    w.kv_u32("llama.embedding_length",32); w.kv_u32("llama.attention.head_count",8);
    w.kv_u32("llama.attention.head_count_kv",4); w.kv_u32("llama.expert_count",4);
    w.kv_u32("llama.expert_used_count",1);
    w.tensor("token_embd.weight",{32,128},1,std::vector<uint8_t>(8192));
    w.tensor("blk.0.attn_q.weight",{32,128},8,std::vector<uint8_t>(4352));
    w.tensor("blk.0.ffn_up.weight",{32,128},1,std::vector<uint8_t>(8192));
    w.tensor("blk.0.ffn_down_exps.weight",{32,128,4},1,std::vector<uint8_t>(32768));
    w.tensor("blk.0.attn_norm.weight",{32},0,std::vector<uint8_t>(128));
    w.tensor("output.weight",{32,128},1,std::vector<uint8_t>(8192));
    auto bytes=w.build(); save(model,{reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    v::GgufFile f; VJ_CHECK(f.open(model));
    v::HwProfile hw; VJ_CHECK(!v::planning::inventory("mi50-16,mi50-32",hw));
    hw.gpus[1].bw_gbs=3*hw.gpus[0].bw_gbs;
    v::planning::Plan decision; decision.prediction=v::planning::Prediction{};
    v::pack::PlacementOptions o; o.context=257; o.batch=2;
    auto p=v::pack::place(f,hw,decision,o);
    VJ_CHECK(p.fits && p.cards.size()==2 && !p.ram_bytes);
    // 1:3 BW, 128 rows -> 32/96; vector norm replicated on both cards.
    VJ_CHECK(p.cards[0].weights==15552 && p.cards[1].weights==46400);
    VJ_CHECK(p.slices[0].rows.begin==0 && p.slices[0].rows.end==32);
    VJ_CHECK(p.slices[1].rows.begin==32 && p.slices[1].rows.end==128);
    VJ_CHECK(p.slices[2].bytes==1088 && p.slices[3].bytes==3264);
    const auto attn=v::shard::plan_attention(8,4,{1,3});
    for(size_t r=0;r<2;++r) {
        const v::kv::KvGeometry geom{1,uint32_t(attn.gpus[r].kv_heads.size()),4,4};
        VJ_CHECK(p.cards[r].kv==2*v::kv::kv_bytes(geom,257,v::kv::KvTier::F16));
        VJ_CHECK(p.cards[r].activations==8192);
        VJ_CHECK(p.cards[r].total==p.cards[r].weights+p.cards[r].kv+8192+o.reserve+o.workspace);
    }
    auto q=o; q.kv_type=v::kv::KvTier::Q8_0;
    VJ_CHECK(v::pack::place(f,hw,decision,q).cards[0].kv<p.cards[0].kv);
    // Aggregate capacity is ample, but one card is short by exactly 17 bytes.
    auto small=hw; small.gpus[0].vram_bytes=1600000001;
    auto overflow_options=o;
    overflow_options.reserve=small.gpus[0].vram_bytes-p.cards[0].total+o.reserve+17;
    auto overflow=v::pack::place(f,small,decision,overflow_options);
    VJ_CHECK(!overflow.fits && overflow.error.find("card rank 0 (index 0) overflow 17 bytes")!=std::string::npos);
    decision.cut_experts={{0,1}}; decision.host_experts={{0,3}};
    p=v::pack::place(f,hw,decision,o);
    VJ_CHECK(p.fits && p.ram_bytes==16384);
    unsigned ram=0,cut=0;
    for(const auto& s:p.slices) if(s.rank<0) {
        ++ram; cut+=s.cut; VJ_CHECK(s.bytes==8192 && s.rows.begin==0 && s.rows.end==128);
        VJ_CHECK(s.source_offset==f.tensor(s.source.name)->offset+s.expert*8192);
    }
    VJ_CHECK(ram==2 && cut==1 && p.cards[0].weights==11456 && p.cards[1].weights==34112);
    for(const auto& tensor:f.tensors()) {
        uint64_t covered=0;
        for(const auto& s:p.slices) if(s.source.name==tensor.name) {
            covered+=s.bytes;
            VJ_CHECK(s.source_offset>=tensor.offset && s.bytes<=tensor.n_bytes()-(s.source_offset-tensor.offset));
        }
        VJ_CHECK(covered==tensor.n_bytes()*(tensor.name.find("norm")!=std::string::npos?2:1));
    }
    const auto text=p.to_json(), hash=c::digest(text);
    VJ_CHECK(hash==c::digest(v::pack::place(f,hw,decision,o).to_json()));
    q=o; ++q.batch; VJ_CHECK(hash!=c::digest(v::pack::place(f,hw,decision,q).to_json()));
    v::json::Value doc; VJ_CHECK(v::json::parse(text,doc));
    VJ_CHECK(doc.get("slices")->arr.size()==p.slices.size());
    c::Pack pack; pack.placement_json=text;
    pack.identity={c::model_identity(f),c::hardware_identity(hw),"{}",c::kPlannerVersion,hash};
    for(size_t r=0;r<2;++r) pack.ranks.push_back({c::digest("rank"+std::to_string(r)),"gfx906",{}});
    c::write(cache,pack); c::Pack out; std::string why;
    VJ_CHECK(c::read(cache,pack.identity,out,why)==c::Lookup::Hit && out.placement_json==text);
    VJ_CHECK(out.ranks.size()==2 && out.ranks[0].bytes.empty());
    const auto original=load(cache); c::write(cache,pack); VJ_CHECK(load(cache)==original);
    auto stale=pack.identity; stale.placement_hash=c::digest("changed placement");
    VJ_CHECK(c::read(cache,stale,out,why)==c::Lookup::Stale);
    auto old=original; old[8]=1;
    const auto seal=v::bundle::sha256(reinterpret_cast<const uint8_t*>(old.data()),old.size()-32);
    std::memcpy(old.data()+old.size()-32,seal.data(),32); save(cache,old);
    VJ_CHECK(c::read(cache,pack.identity,out,why)==c::Lookup::Stale);
    auto invalid=decision; invalid.host_experts={{0,9}};
    VJ_CHECK(!v::pack::place(f,hw,invalid,o).fits);
    invalid=decision; invalid.prediction->prune=.1; invalid.cut_experts.clear();
    VJ_CHECK(v::pack::place(f,hw,invalid,o).error.find("explicit")!=std::string::npos);
    // Exercise the real metadata CLI adapter, including write/read-back, without devices.
    std::ostringstream capture; auto* previous=std::cout.rdbuf(capture.rdbuf());
    auto rc=v::cli::run_reference_plan("plan",{model,"--cards","mi50-16,mi50-32","--context","257","--batch","2","--kv-type","q8_0","--write-pack",cache,"--json"});
    std::cout.rdbuf(previous); VJ_CHECK(rc==0);
    VJ_CHECK(v::json::parse(capture.str(),doc) && doc.get("placement")->get("fits")->b);
    // The adapter itself reads the exact written target back before returning success.
    VJ_CHECK(load(cache)!=original && load(cache).find("placement_json")!=std::string::npos);
    capture.str(""); previous=std::cout.rdbuf(capture.rdbuf());
    rc=v::cli::run_reference_plan("plan",{model,"--cards","mi50-16,mi50-32","--context","257"});
    std::cout.rdbuf(previous); VJ_CHECK(rc==0 && capture.str().find("Per-card capacity")!=std::string::npos);
    const auto before_refusal=load(cache);
    bool refused=false;
    try {
        v::cli::run_reference_plan("plan",{model,"--cards","mi50-16,mi50-32","--context","257","--batch","4294967295","--write-pack",cache});
    } catch(const v::Error& e) { refused=std::string(e.what()).find("overflow")!=std::string::npos; }
    VJ_CHECK(refused && load(cache)==before_refusal);
    std::filesystem::remove_all(dir);
    std::cout<<"autopack placement: mixed cards, capacity overflow, RAM experts, cache roundtrip/version, deterministic hash, CLI passed\n";
}
