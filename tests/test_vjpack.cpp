// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/cache.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/vj_error.hpp"
#include "tests/test_common.hpp"
#include <filesystem>
#include <fstream>
#include <iterator>

namespace c = vegajet::pack::cache;
std::string load(const std::string& p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
void save(const std::string& p, const std::string& s) { std::ofstream f(p, std::ios::binary); f.write(s.data(), s.size()); VJ_CHECK(f.good()); }
void seal(std::string& s) {
    auto d = vegajet::bundle::sha256(reinterpret_cast<const uint8_t*>(s.data()), s.size()-32);
    std::memcpy(s.data()+s.size()-32, d.data(), 32);
}
int main() {
    auto dir = std::filesystem::current_path() / ("vjpack-test-" + std::to_string(getpid()));
    VJ_CHECK(std::filesystem::create_directory(dir));
    std::string file = (dir / "synthetic.vjpack").string();
    c::Identity i{c::digest("metadata"), c::digest("ordered hardware"), "{\"estimated\":true}"};
    c::Pack p{i, {{c::digest("synthetic rank 0"), "gfx906", {1,2,3}}, {c::digest("synthetic rank 1"), "gfx906", {4,5}}}};
    c::Pack out; std::string why;
    VJ_CHECK(c::read(file,i,out,why) == c::Lookup::Miss);
    c::write(file,p);
    VJ_CHECK(c::read(file,i,out,why) == c::Lookup::Hit);
    VJ_CHECK(c::validate(file,i,why)==c::Lookup::Hit);
    VJ_CHECK(out.ranks.size()==2 && out.ranks[0].bytes==p.ranks[0].bytes && out.ranks[1].bytes==p.ranks[1].bytes);
    auto original=load(file);
    // Every header class, manifest, padding and payload must be covered by checksum.
    for (size_t pos : {size_t(0),size_t(8),size_t(12),size_t(16),size_t(24),size_t(1024),original.size()-33,original.size()-1}) {
        auto bad=original; bad[pos]^=1; save(file,bad);
        VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Corrupt);
        VJ_CHECK(out.ranks.size()==2); // failed reads leave caller state unchanged
    }
    for (size_t pos : {size_t(8),size_t(12)}) {
        auto bad=original; bad[pos]^=1; seal(bad); save(file,bad);
        VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Stale);
    }
    for (size_t n : {size_t(0),size_t(20),original.size()-1}) {
        save(file,original.substr(0,n)); VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Corrupt);
    }
    // A valid checksum is not enough: reject overlapping/misaligned extents.
    auto bad=original;
    auto pos=bad.find("\"offset\":6291456"); VJ_CHECK(pos!=std::string::npos);
    bad.replace(pos,16,"\"offset\":0000000"); seal(bad); save(file,bad);
    VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Corrupt);
    for (const auto& change : std::vector<std::pair<std::string,std::string>>{
        {"\"offset\":6291456", "\"offset\":6291457"},
        {"\"offset\":8388608", "\"offset\":6291456"},
        {"\"bytes\":3", "\"bytes\":0"}}) {
        bad=original; pos=bad.find(change.first); VJ_CHECK(pos!=std::string::npos);
        bad.replace(pos,change.first.size(),change.second); seal(bad); save(file,bad);
        VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Corrupt);
    }
    bad=original; bad[16]=char(255); bad[23]=char(255); seal(bad); save(file,bad);
    VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Corrupt);
    save(file,original);
    for (int field=0;field<3;++field) {
        auto changed=i;
        if(field==0) changed.model_hash=c::digest("different model");
        if(field==1) changed.hardware_hash=c::digest("rank permutation");
        if(field==2) changed.plan_json="{}";
        VJ_CHECK(c::key(changed)!=c::key(i));
        VJ_CHECK(c::read(file,changed,out,why)==c::Lookup::Stale);
    }
    auto invalid=p; invalid.identity.plan_json="not JSON";
    try { c::write(file,invalid); VJ_CHECK(false); } catch (const vegajet::Error&) {}
    VJ_CHECK(load(file)==original);
    invalid=p; invalid.identity.plan_json="{\"deep\":"+std::string(80,'[')+"0"+std::string(80,']')+"}";
    try { c::write(file,invalid); VJ_CHECK(false); } catch (const vegajet::Error&) {}
    VJ_CHECK(load(file)==original);
    // Atomic overwrite and failure cleanup.
    p.ranks[0].bytes={9}; c::write(file,p);
    VJ_CHECK(c::read(file,i,out,why)==c::Lookup::Hit && out.ranks[0].bytes==p.ranks[0].bytes);
    for (const auto& entry : std::filesystem::directory_iterator(dir)) VJ_CHECK(entry.path().extension()==".vjpack");
    std::filesystem::create_directory(dir / "blocked");
    try { c::write((dir/"blocked").string(),p); VJ_CHECK(false); } catch (const vegajet::Error&) {}
    for (const auto& entry : std::filesystem::directory_iterator(dir)) VJ_CHECK(entry.path().filename().string().find(".tmp.")==std::string::npos);
    std::filesystem::create_symlink("synthetic.vjpack", dir/"link.vjpack");
    VJ_CHECK(c::validate((dir/"link.vjpack").string(),i,why)==c::Lookup::IoError);
    save((dir/"oversized.vjpack").string(),"x");
    std::filesystem::resize_file(dir/"oversized.vjpack",c::kMaxFileBytes+1);
    VJ_CHECK(c::validate((dir/"oversized.vjpack").string(),i,why)==c::Lookup::Corrupt);
    setenv("VEGAJET_CACHE_DIR", "explicit-env", 1); setenv("XDG_CACHE_HOME", "xdg", 1);
    VJ_CHECK(c::directory("override")=="override" && c::directory()=="explicit-env");
    unsetenv("VEGAJET_CACHE_DIR"); VJ_CHECK(c::directory()=="xdg/vegajet/packs");
    VJ_CHECK(std::filesystem::path(c::path(i,"override")).filename()==c::key(i)+".vjpack");
    vegajet::hw::Profile hw;
    vegajet::hw::Gpu a,b; a.unique_id="synthetic-a"; b.unique_id="synthetic-b";
    hw.gpus={a,b}; auto h=c::hardware_identity(hw); std::swap(hw.gpus[0],hw.gpus[1]);
    VJ_CHECK(h!=c::hardware_identity(hw));
    hw.gpus[0].bw_gbs+=1; auto h2=c::hardware_identity(hw); hw.gpus[0].p2p.push_back({});
    VJ_CHECK(h2!=c::hardware_identity(hw));
    // Reuse the existing synthetic writer. Hash skipped arrays and tensor table, not weights.
    auto model=(dir/"synthetic.GGUF").string();
    auto write_model=[&](const std::string& token, const std::string& name, uint8_t payload) {
        vjtest::GgufWriter w; w.kv_str("general.architecture","llama"); w.kv_arr_str("tokenizer.ggml.tokens",std::vector<std::string>(300,token));
        w.tensor(name,{2,2},0,std::vector<uint8_t>(16,payload));
        auto bytes=w.build(); save(model,{reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    };
    auto identity=[&] { vegajet::GgufFile f; VJ_CHECK(f.open(model)); VJ_CHECK(f.find("tokenizer.ggml.tokens")->arr_truncated); return c::model_identity(f); };
    write_model("A","weight",0); auto model_hash=identity();
    write_model("B","weight",0); VJ_CHECK(identity()!=model_hash);
    write_model("A","other_",0); VJ_CHECK(identity()!=model_hash);
    write_model("A","weight",1); VJ_CHECK(identity()==model_hash);
    std::filesystem::remove_all(dir);
    std::puts("vjpack: roundtrip, corruption, stale, atomic, key, metadata and hardware tests passed");
}
